#!/usr/bin/env python3
"""Offline tests for the P2-AB0 device gate (check-only, no adb).

Run:
    tools/mlvenv/bin/python tools/test_xmnpu_p2_gemm_ab_device.py

Covers: pinned artifact check + JSON output, review/help (no --run/device),
guard-summary parser, failure on tampered/missing/extra artifacts, and the
gate's isolated check-only implementation.  The actual guard-registration
state is not asserted here (it changes when kc-guard3/lead register AB0).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import xmnpu_p2_gemm_ab as AB  # noqa: E402
import xmnpu_p2_gemm_ab_device as GD  # noqa: E402

GATE = os.path.join(HERE, "xmnpu_p2_gemm_ab_device.py")
ART_DIR = os.path.join(ROOT, "artifacts", "xmnpu", "p2gemm_static", "ab0")


class _T:
    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0
        self.failures: list[str] = []

    def check(self, name: str, cond: bool, detail: str = "") -> None:
        if cond:
            self.passed += 1
        else:
            self.failed += 1
            self.failures.append(name + (": " + detail if detail else ""))
            print("FAIL  %s%s" % (name, ("  [%s]" % detail) if detail else ""))

    def eq(self, name: str, got, want) -> None:
        self.check(name, got == want, "got %r want %r" % (got, want))


def _run(args: list[str], cwd: str = ROOT):
    return subprocess.run([sys.executable, GATE] + args, cwd=cwd,
                          capture_output=True, text=True, timeout=180)


def _copy_artifacts(td: str) -> str:
    dst = os.path.join(td, "ab0")
    shutil.copytree(ART_DIR, dst)
    return dst


def test_check(t: _T) -> None:
    cp = _run(["--check", "--skip-guard"])
    t.eq("check rc", cp.returncode, 0)
    t.check("check PASS message", "AB0 GATE: PASS" in cp.stdout,
            cp.stdout + cp.stderr)
    t.check("check guard skipped", "guard skipped" in cp.stdout,
            cp.stdout + cp.stderr)
    t.check("check no FAIL token", "AB0 GATE: FAIL" not in cp.stdout,
            cp.stdout + cp.stderr)
    cp2 = _run(["--check", "--skip-guard", "--json"])
    t.eq("json check rc", cp2.returncode, 0)
    try:
        data = json.loads(cp2.stdout)
    except Exception as e:  # noqa: BLE001
        data = {}
        t.check("json parses", False, str(e))
    t.check("json ok", data.get("ok") is True)
    t.check("json artifacts_ok", data.get("artifacts_ok") is True)
    t.check("json guard_checked false", data.get("guard_checked") is False)
    t.eq("json issues empty", data.get("issues"), [])
    # The default artifact path is absolute and works from another cwd.
    cp3 = _run(["--check", "--skip-guard"], cwd=tempfile.gettempdir())
    t.eq("check from other cwd rc", cp3.returncode, 0)
    # help/review expose no run path and state the guard precondition.
    h = _run(["--help"])
    t.eq("help rc", h.returncode, 0)
    t.check("help has --check", "--check" in h.stdout)
    t.check("help has no --run", "--run" not in h.stdout)
    rv = _run(["--review"])
    t.eq("review rc", rv.returncode, 0)
    t.check("review guard registration", "kc-guard3/lead exact-register" in rv.stdout)
    t.check("review guard strict", "PASS (strict=True errors=0)" in rv.stdout)
    t.check("review compare bytes", "out[0:6144]" in rv.stdout)
    t.check("review no retry", "no retry" in rv.stdout)
    t.check("review rows 3..7 undefined", "rows 3..7 are undefined" in rv.stdout)


def test_pins(t: _T) -> None:
    _, _, _, _, meta = AB.build_ab0_variant()
    t.eq("pin elf", GD.PINNED["elf"], meta["sha256"])
    t.eq("pin plan", GD.PINNED["plan"], meta["plan_sha256"])
    t.eq("pin input", GD.PINNED["input"], meta["input_sha256"])
    t.eq("pin expected", GD.PINNED["expected"], meta["expected_sha256"])
    for name, key in (("probe_ProbeGemmAb0M3K2N512F32_30b9ed3700.elf", "elf"),
                      ("gemm_ab0_m3k2n512.xkg", "plan"),
                      ("gemm_ab0_m3k2n512.input.bin", "input"),
                      ("gemm_ab0_m3k2n512.expected.bin", "expected"),
                      ("meta.json", "meta"),
                      ("SHA256SUMS", "sha256sums")):
        with open(os.path.join(ART_DIR, name), "rb") as fh:
            sha = hashlib.sha256(fh.read()).hexdigest()
        t.eq("pin file %s" % name, GD.PINNED[key], sha)
        t.check("pin file name %s listed" % name, name in GD.PINNED_FILES)
    t.eq("pinned file set", set(GD.PINNED_FILES), {
        "probe_ProbeGemmAb0M3K2N512F32_30b9ed3700.elf",
        "gemm_ab0_m3k2n512.xkg",
        "gemm_ab0_m3k2n512.input.bin",
        "gemm_ab0_m3k2n512.expected.bin",
        "meta.json", "SHA256SUMS"})
    t.check("S1i deny list has 4", len(GD.DENY_S1I) == 4)
    t.check("AB0 hashes not denied",
            all(GD.PINNED[k] not in GD.DENY_S1I for k in
                ("elf", "plan", "input", "expected")))
    t.check("pins not equal S1i",
            GD.PINNED["expected"] not in GD.DENY_S1I
            and GD.PINNED["input"] not in GD.DENY_S1I)


def test_guard_parser(t: _T) -> None:
    good = ("== PLAN x : PASS (strict=True errors=0 warnings=0 "
            "infos=0 waived=0) ==\n")
    bad = ("== PLAN x : FAIL (strict=True errors=19 warnings=0 "
           "infos=0 waived=0) ==\n  ERROR ISA_SYNC_UNVERIFIED ...\n")
    t.check("guard pass parsed", GD.guard_summary_ok(good, 0))
    t.check("guard pass requires rc=0", not GD.guard_summary_ok(good, 1))
    t.check("guard fail not pass", not GD.guard_summary_ok(bad, 1))
    t.check("guard error line extracted",
            any("ISA_SYNC_UNVERIFIED" in line
                for line in GD.guard_error_lines(bad)))
    t.check("guard errors keyword line extracted",
            any("ERROR" in line for line in GD.guard_error_lines(bad)))
    t.check("guard empty output is not pass",
            not GD.guard_summary_ok("", 0))


def test_negatives(t: _T) -> None:
    with tempfile.TemporaryDirectory() as td:
        d = _copy_artifacts(td)
        t.check("copied check passes",
                _run(["--check", "--skip-guard", "--artifacts-dir", d]).returncode
                == 0)
        # Tamper expected byte.
        p = os.path.join(d, "gemm_ab0_m3k2n512.expected.bin")
        with open(p, "rb") as fh:
            data = bytearray(fh.read())
        data[-1] ^= 0x01
        with open(p, "wb") as fh:
            fh.write(data)
        cp = _run(["--check", "--skip-guard", "--json", "--artifacts-dir", d])
        t.check("tampered expected rc nonzero", cp.returncode != 0)
        try:
            info = json.loads(cp.stdout)
        except Exception:
            info = {}
        t.check("tampered expected ok false", info.get("ok") is False)
        t.check("tampered expected artifacts_ok false",
                info.get("artifacts_ok") is False)
        t.check("tampered expected names mismatch",
                any("expected" in s and "sha256" in s
                    for s in info.get("issues", [])),
                str(info.get("issues")))
        # Tamper only the plan with a harmless comment: SHA pin must catch it.
        d2 = _copy_artifacts(os.path.join(td, "b"))
        p2 = os.path.join(d2, "gemm_ab0_m3k2n512.xkg")
        with open(p2, "a") as fh:
            fh.write("# tampered\n")
        cp2 = _run(["--check", "--skip-guard", "--artifacts-dir", d2])
        t.check("tampered plan rc nonzero", cp2.returncode != 0)
        t.check("tampered plan detected",
                "plan" in cp2.stdout and "FAIL" in cp2.stdout,
                cp2.stdout + cp2.stderr)
        # Extra file must fail closed.
        d3 = _copy_artifacts(os.path.join(td, "c"))
        with open(os.path.join(d3, "extra.txt"), "w") as fh:
            fh.write("x\n")
        cp3 = _run(["--check", "--skip-guard", "--artifacts-dir", d3])
        t.check("extra file rc nonzero", cp3.returncode != 0)
        t.check("extra file detected", "unexpected artifact" in cp3.stdout,
                cp3.stdout + cp3.stderr)
        # Missing meta.json must fail.
        d4 = _copy_artifacts(os.path.join(td, "d"))
        os.unlink(os.path.join(d4, "meta.json"))
        cp4 = _run(["--check", "--skip-guard", "--artifacts-dir", d4])
        t.check("missing meta rc nonzero", cp4.returncode != 0)
        t.check("missing meta detected", "missing artifact" in cp4.stdout,
                cp4.stdout + cp4.stderr)
        # Wrong directory must fail.
        cp5 = _run(["--check", "--skip-guard", "--artifacts-dir",
                    os.path.join(td, "nope")])
        t.check("missing dir rc nonzero", cp5.returncode != 0)
        t.check("missing dir detected", "directory missing" in cp5.stdout,
                cp5.stdout + cp5.stderr)


def test_source_isolation(t: _T) -> None:
    with open(GATE) as fh:
        src = fh.read()
    t.check("gate does not import S1 device runner",
            "import xmnpu_p2_gemm_static_device" not in src
            and "from xmnpu_p2_gemm_static_device" not in src)
    t.check("gate does not import S1 generator",
            "import xmnpu_p2_gemm_static\n" not in src
            and "from xmnpu_p2_gemm_static" not in src)
    t.check("gate has no --run option", '"--run"' not in src)
    t.check("gate only calls the guard subprocess",
            "run_guard" in src and "xmnpu_guard.py" in src)
    # No adb/push command string is used by this gate (the docstring may say
    # that it avoids adb; inspect actual executable invocation tokens).
    t.check("gate has no adb executable call",
            '"adb"' not in src and "'adb'" not in src)
    t.check("gate is offline-only", "offline" in src.lower())
    # Artifacts must remain accessible and self-consistent with the bundle.
    _, _, _, _, meta = AB.build_ab0_variant()
    t.eq("gate module kernel name", AB.AB0_KERNEL,
         "ProbeGemmAb0M3K2N512F32")
    t.check("candidate not device_verified",
            meta.get("device_verified") is False)


def main() -> int:
    t = _T()
    test_check(t)
    test_pins(t)
    test_guard_parser(t)
    test_negatives(t)
    test_source_isolation(t)
    print("AB0 DEVICE TEST: passed=%d failed=%d" % (t.passed, t.failed))
    for f in t.failures:
        print("  - " + f)
    return 1 if t.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
