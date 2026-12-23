#!/usr/bin/env python3
"""P2-AB0 offline device gate / check-only preflight.

This module intentionally has NO device path: no adb, no push, no run.
It validates the frozen AB0 artifact directory against exact SHA-256
pins, re-builds from the isolated generator, checks the ELF/plan/recipe,
and optionally invokes the guard's strict plan precheck.  It is the
precondition check before a lead-approved single device window and must
not register guard entries itself.

Usage:
    tools/mlvenv/bin/python tools/xmnpu_p2_gemm_ab_device.py --check
    tools/mlvenv/bin/python tools/xmnpu_p2_gemm_ab_device.py --check --skip-guard
    tools/mlvenv/bin/python tools/xmnpu_p2_gemm_ab_device.py --review
    tools/mlvenv/bin/python tools/xmnpu_p2_gemm_ab_device.py --check --json

--check exits 0 only when every pin/recipe check passes and (unless
--skip-guard) the guard strict summary reports PASS with errors=0.  For AB0
before exact registration the guard is expected to FAIL; --skip-guard is an
offline-only way to check the artifact/recipe part without claiming the
window precondition is satisfied.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import xmnpu_elf as E  # noqa: E402
import xmnpu_p2_gemm_ab as AB  # noqa: E402

ART_DIR_DEFAULT = os.path.join(ROOT, "artifacts", "xmnpu", "p2gemm_static",
                               "ab0")
GUARD = os.path.join(HERE, "xmnpu_guard.py")

# Exact frozen AB0 pins.  Changing the candidate must re-emit, re-test, and
# update these pins together with notes/xmnpu-p2-gemm-ab.md.
PINNED = {
    "elf": "30b9ed37007321ec4c75e4049c321a0872f89b00ddf5e254e21bc82215897235",
    "plan": "070012066df3340af3100b14c3b7d7604b1b0991787514c34bb3625881f5e226",
    "input": "d9a8b8d80a57e278df8962f12f7b1c101a84bcd57261ee460d79ed6684bbbb33",
    "expected": "c49be9999e9014c81078f25b3885ee892dfa007986fded3c8b02b7e6aa04bd59",
    "meta": "3ad4c29ffae83e3e1960aad4a8afe61d55de38c847657d4ecd7b8b4149365b68",
    "sha256sums": "4ba7aa87d5c2d8d559ad4c887450222a21b641c19a2ba0074c7246d40d7ee7a5",
}
PINNED_FILES = {
    "probe_ProbeGemmAb0M3K2N512F32_30b9ed3700.elf": "elf",
    "gemm_ab0_m3k2n512.xkg": "plan",
    "gemm_ab0_m3k2n512.input.bin": "input",
    "gemm_ab0_m3k2n512.expected.bin": "expected",
    "meta.json": "meta",
    "SHA256SUMS": "sha256sums",
}
# Known old S1i hashes: the new AB0 bytes must not silently reuse them.
DENY_S1I = {
    "69dc52d4201420cf186337b54ca09fef45370fbef7127b2971215fd4acd83515",
    "cba8309f90cedbe647b5c1f831f4830308d408f47851e30a9d92cd6e0e1b28aa",
    "c2ecafa38dd459103b0d0b10faf29391010c5ccbc32880e83f803eaac3ca81ff",
    "ff0d658117e6f77e4377a37f4ebd8163ba0325e9ec0b80ae63c9711fc127fb0e",
}
GUARD_PASS_RE = re.compile(r": PASS \(strict=True errors=0\b")
REVIEW_TEXT = """AB0 single-window preconditions (this script does not open a window):
1. kc-guard3/lead exact-register this AB0 ELF and plan; this task/script must
   not edit tools/xmnpu_guard.py and must not register by itself.
2. `guard plan --summary --elf-root <ab0> <plan>` must report
   `PASS (strict=True errors=0)`.  The new SHA is expected to be rejected until
   that registration happens.
3. Lead explicitly approves one window for AB0; device lock is held; no
   concurrent device task (including an S1i window) is running.
4. Re-run `--check` immediately before the window and require PASS.  Keep the
   fixed input seed 20261227 and compare only out[0:6144] (rows 0..2);
   output rows 3..7 are undefined.
5. Execute exactly one minimal run with a timeout.  On FAIL stop, freeze this
   candidate/SHAs, collect evidence, and triage offline: no retry and no blind
   variant sweep.  First new risk is the repeated 2xa00 + sync4 low=0 wait
   ordering / accumulator reuse.
6. Follow AGENTS.md: no system-partition writes, no system library changes, no
   reboot/root recovery attempts; preserve device root state.
"""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_bytes(path: str) -> bytes:
    with open(path, "rb") as fh:
        return fh.read()


def guard_summary_ok(output: str, rc: int) -> bool:
    """Parse the guard plan --summary result strictly (rc and PASS/errors=0)."""
    if rc != 0:
        return False
    return any(GUARD_PASS_RE.search(line) for line in output.splitlines())


def guard_error_lines(output: str) -> list[str]:
    lines = [line.strip() for line in output.splitlines()
             if "ERROR" in line or line.startswith("== PLAN")]
    # The gate retries the guard without --summary on failure, so the plan
    # header can appear twice; keep the review output deduplicated.
    return list(dict.fromkeys(lines))


def check_artifacts(art_dir: str) -> tuple[list[str], dict | None]:
    """Return (issues, meta).  Never raises for malformed user files."""
    issues: list[str] = []
    if not os.path.isdir(art_dir):
        return ["artifact directory missing: %s" % art_dir], None
    present = set(os.listdir(art_dir))
    expected = set(PINNED_FILES)
    missing = sorted(expected - present)
    extra = sorted(present - expected)
    if missing:
        issues.append("missing artifact files: %s" % ", ".join(missing))
    if extra:
        issues.append("unexpected artifact files: %s" % ", ".join(extra))
    if missing:
        return issues, None

    # Exact SHA pins first: every artifact must be byte-identical to the
    # approved emission before any semantic check is trusted.
    disk: dict[str, bytes] = {}
    for name, key in PINNED_FILES.items():
        data = _read_bytes(os.path.join(art_dir, name))
        disk[name] = data
        got = _sha256_bytes(data)
        if got != PINNED[key]:
            issues.append("sha256 %s mismatch: got %s want %s"
                          % (name, got, PINNED[key]))
        if got in DENY_S1I:
            issues.append("artifact %s reuses a known S1i SHA" % name)

    sums_names = set(PINNED_FILES) - {"SHA256SUMS"}
    listed: dict[str, str] = {}
    try:
        for line in disk["SHA256SUMS"].decode().splitlines():
            if not line.strip():
                continue
            digest, name = line.split("  ", 1)
            listed[name] = digest
    except Exception as e:  # noqa: BLE001
        issues.append("cannot parse SHA256SUMS: %s" % e)
    if set(listed) != sums_names:
        issues.append("SHA256SUMS file list mismatch: %s" % sorted(listed))
    for name, digest in listed.items():
        name_path = os.path.join(art_dir, name)
        if not os.path.isfile(name_path):
            continue
        if _sha256_bytes(_read_bytes(name_path)) != digest:
            issues.append("SHA256SUMS digest mismatch for %s" % name)

    try:
        meta = json.loads(disk["meta.json"].decode())
    except Exception as e:  # noqa: BLE001
        return issues + ["meta.json is not valid JSON: %s" % e], None
    if not isinstance(meta, dict):
        return issues + ["meta.json root is not an object"], None

    # Rebuild in memory from the isolated generator and require exact equality
    # with the pinned/on-disk artifacts.
    try:
        elfb, xb, yb, plan, meta_now = AB.build_ab0_variant()
    except Exception as e:  # noqa: BLE001
        return issues + ["generator rebuild failed: %s" % e], meta
    if elfb != disk["probe_ProbeGemmAb0M3K2N512F32_30b9ed3700.elf"]:
        issues.append("on-disk ELF differs from in-memory rebuild")
    if xb != disk["gemm_ab0_m3k2n512.input.bin"]:
        issues.append("on-disk input differs from in-memory rebuild")
    if yb != disk["gemm_ab0_m3k2n512.expected.bin"]:
        issues.append("on-disk expected differs from in-memory rebuild")
    if plan.encode() != disk["gemm_ab0_m3k2n512.xkg"]:
        issues.append("on-disk plan differs from in-memory rebuild")
    if json.loads(json.dumps(meta_now)) != meta:
        issues.append("meta.json differs from in-memory generator metadata")

    # Re-check the word construction and plan independently of SHA pins.
    words = AB.build_ab0_words()
    issues.extend("words: " + s for s in AB.check_ab0_words(words))
    issues.extend("plan: " + s for s in AB.check_ab0_plan(plan, meta_now["elf_name"]))
    if any(a.startswith("tma:b:") for a in meta_now["plan"]["args"]):
        issues.append("plan uses a forbidden tma:b descriptor")
    if any(a.startswith("u64:") for a in meta_now["plan"]["args"]):
        issues.append("plan uses a forbidden u64 count")
    if meta_now.get("device_verified") is not False:
        issues.append("device_verified must remain false until a real window")
    if meta_now["compare"]["bytes"] != AB.AB0_EXPECTED_BYTES:
        issues.append("meta compare bytes != %d" % AB.AB0_EXPECTED_BYTES)
    if meta_now["geometry"]["output_bytes"] != AB.AB0_OUTPUT_BYTES:
        issues.append("meta output bytes != %d" % AB.AB0_OUTPUT_BYTES)
    if meta_now["expected_sha256"] != PINNED["expected"]:
        issues.append("meta expected SHA does not match pin")
    if meta_now["input_sha256"] != PINNED["input"]:
        issues.append("meta input SHA does not match pin")
    if meta_now["plan_sha256"] != PINNED["plan"]:
        issues.append("meta plan SHA does not match pin")
    if meta_now["sha256"] != PINNED["elf"]:
        issues.append("meta ELF SHA does not match pin")

    # Parse the on-disk ELF (not only the rebuild) for kernel/ABI shape.
    try:
        m = E.MidaElf.parse(disk["probe_ProbeGemmAb0M3K2N512F32_30b9ed3700.elf"])
        if len(m.kernels) != 1:
            issues.append("ELF kernel count %d != 1" % len(m.kernels))
        else:
            k = m.kernels[0]
            if k.name != AB.AB0_KERNEL:
                issues.append("ELF kernel name %r != %r"
                              % (k.name, AB.AB0_KERNEL))
            if len(k.text) // 8 != 144:
                issues.append("ELF text words %d != 144"
                              % (len(k.text) // 8))
            if k.arg != AB.AB0_KERNEL_ARG or k.abi != AB.AB0_ABI:
                issues.append("ELF ABI/arg bytes mismatch")
            if k.dsmem != AB.AB0_DSMEM_BYTES:
                issues.append("ELF dsmem bytes mismatch")
    except Exception as e:  # noqa: BLE001
        issues.append("cannot parse on-disk ELF: %s" % e)
    return issues, meta


def run_guard(art_dir: str, plan_name: str) -> tuple[bool, str]:
    """Run the read-only guard plan summary.  No registration, no device."""
    plan_path = os.path.join(art_dir, plan_name)
    cmd = [sys.executable, GUARD, "plan", "--summary", "--elf-root",
           art_dir, plan_path]
    try:
        cp = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                            timeout=120, check=False)
    except Exception as e:  # noqa: BLE001
        return False, "guard invocation failed: %s" % e
    output = (cp.stdout or "") + (cp.stderr or "")
    if guard_summary_ok(output, cp.returncode):
        return True, output
    # --summary prints only the header.  Re-run the same read-only plan check
    # without --summary so the gate can show which static errors block it.
    try:
        cp2 = subprocess.run(
            [sys.executable, GUARD, "plan", "--elf-root", art_dir,
             plan_path],
            cwd=ROOT, capture_output=True, text=True, timeout=120,
            check=False)
        detail = (cp2.stdout or "") + (cp2.stderr or "")
        if detail:
            output = output + "\n" + detail
    except Exception as e:  # noqa: BLE001
        output = output + "\nguard detail invocation failed: %s" % e
    return False, output


def _print_issue(issue: str) -> None:
    print("ISSUE: %s" % issue)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="P2-AB0 offline device gate (check-only; no adb/device)")
    ap.add_argument("--check", action="store_true",
                    help="check pinned artifacts/recipe (and guard by default)")
    ap.add_argument("--review", action="store_true",
                    help="print the single-window precondition checklist")
    ap.add_argument("--skip-guard", action="store_true",
                    help="offline check only; do not claim guard/window readiness")
    ap.add_argument("--artifacts-dir", default=ART_DIR_DEFAULT,
                    help="artifact directory (default: %s)" % ART_DIR_DEFAULT)
    ap.add_argument("--json", action="store_true",
                    help="emit machine-readable check result")
    args = ap.parse_args(argv)

    if args.review:
        if args.json:
            print(json.dumps({"review": REVIEW_TEXT}))
        else:
            print(REVIEW_TEXT)
        return 0
    if not args.check:
        ap.print_help()
        return 2

    artifact_issues, _meta = check_artifacts(args.artifacts_dir)
    artifact_ok = not artifact_issues
    issues = list(artifact_issues)
    guard_checked = not args.skip_guard
    guard_ok = None
    guard_output = ""
    if guard_checked:
        if artifact_issues:
            guard_ok = False
            guard_output = ""
        else:
            plan_name = "gemm_ab0_m3k2n512.xkg"
            guard_ok, guard_output = run_guard(args.artifacts_dir, plan_name)
            if not guard_ok:
                errors = guard_error_lines(guard_output)
                issues.append("guard strict precheck did not report "
                              "PASS (strict=True errors=0)")
                issues.extend("guard: " + line for line in errors[:30])

    ok = not issues and (not guard_checked or guard_ok is True)
    result = {
        "ok": ok,
        "artifacts_dir": args.artifacts_dir,
        "artifacts_ok": artifact_ok,
        "guard_checked": guard_checked,
        "guard_ok": guard_ok,
        "issues": issues,
    }
    if args.json:
        print(json.dumps(result, sort_keys=True))
    else:
        for issue in issues:
            _print_issue(issue)
        if guard_checked and guard_ok is False and guard_output:
            print("GUARD: FAIL (strict precheck; exact registration/window "
                  "approval still required)")
        if ok:
            print("AB0 GATE: PASS%s"
                  % ("" if guard_checked else " (artifacts/recipe only; "
                                              "guard skipped)"))
        else:
            print("AB0 GATE: FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
