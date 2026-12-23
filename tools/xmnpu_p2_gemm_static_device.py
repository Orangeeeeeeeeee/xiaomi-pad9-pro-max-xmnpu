#!/usr/bin/env python3
"""P-G1-S1/S1b/S2 gemm static-expansion single-window device runner.

Default ``--check`` is host-only and never touches adb:
  * verifies the pinned SHA-256 of the four pinned artifact sets
    (s1: K=1; k2: K=2; k4: K=4; s1b: K=1b), their meta.json, plan binding and
    expected; S1b is the geometry-matched control, pinned separately and
    compared only on output row 0;
  * verifies the plan text is exactly xmnpu_p2_gemm_static.s_gen_plan() for
    s1/k2/k4 and xmnpu_p2_gemm_static.s1b_gen_plan() for s1b;
  * requires ``xmnpu_guard plan --summary`` (default waiver) to report
    ``PASS (strict=True errors=0 ...)``; after the §9.49 freeze this check
    intentionally fails, together with the frozen-SHA gate below.

STATUS 2026-12-23 13:26: the lead's single window ran S1 and the output was
wrong (runner rc=0; got sha 53f99e62… want ecf96604…).  The lead then froze
S1/K2/K4 ELF+plan in DEVICE_FAILED (guard §9.49).  Therefore S1/K2/K4 are
EXPECTED to fail closed now, and their ``--run`` must refuse without touching
adb.  The frozen SHAs are pinned below as a second, guard-independent gate.
S1b is NOT frozen: it is offline-delivered and pending lead/kc-guard3 review.
Before registration ``--check --variant s1b`` is EXPECTED to fail on guard
strict; after registration it must PASS before any window may be requested.

``--run --confirm-window --variant s1|s1b|k2|k4``:
  * re-runs the local preflight with guard strict required;
  * checks device health (adb devices, boot_id == approved window, uptime,
    ``su -c id`` uid=0);
  * pushes the pinned ELF/plan/input plus a generated run script to the
    independent remote directory
    /data/local/tmp/fsr4_npu/xmnpu/p2gemm_static_<variant>_<timestamp>;
  * executes exactly one run under .devlock flock with timeout 30:
        ../xmnpu_kgraph_run --plan <plan>.xkg --elf-dir . \
            --in-file inp:<input> --out-file out:<out>
    All plans use buffers named ``inp`` and ``out`` (verified in meta/plan);
    the runner syntax is NAME:PATH, so the older v4 ``a``/``c`` buffer names
    do not apply here.  S1b's plan declares an 8-row (16384 B) output buffer but
    exactly like the artifact contract only out[0:2048] is compared; the full
    pulled output must still be 16384 B.
  * pulls the output, compares it bytewise and by SHA-256 with expected;
  * writes evidence to
    artifacts/xmnpu/p2gemm_static/evidence_<variant>_<timestamp>/
    (result.json, runner.txt, health_before.json, health_after.json,
    sha256sums.txt, out.bin, run_<variant>.sh);
  * checks boot_id unchanged, uptime monotonic and uid=0 after the run;
  * removes the remote run directory on both success and failure;
  * any nonzero/timeout/mismatch/health anomaly stops immediately: no retry
    and no switch to another variant.

This script does not modify tools/xmnpu_guard.py and does not run any device
window unless ``--run --confirm-window`` is given explicitly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import xmnpu_p2_gemm_static as G  # noqa: E402

DEVICE = "192.168.233.158:5555"
DEV_ROOT = "/data/local/tmp/fsr4_npu"
DEV_LOCK = DEV_ROOT + "/.devlock"
LIB_PATH = DEV_ROOT + ":/vendor/lib64:/system/lib64"
ART = os.path.join(ROOT, "artifacts", "xmnpu", "p2gemm_static")
EXPECTED_BOOT_ID = "26dedf3e-08ea-45fa-84f7-a615a0c1101a"
TIMEOUT_S = 30
ORDER = ("s1", "k2", "k4", "s1b")
TEMPLATE = "gemm_probe_static_f32"

# Pinned artifacts registered by lead (guard §9.48).  Do not replace these
# with directory scans: a guard-registered SHA must match byte-for-byte.
VARIANTS = {
    "s1": {
        "kind": "s1",
        "k": 1,
        "dir": "s1",
        "probe": "P-G1-S1",
        "elf": "probe_ProbeGemmOuterStaticK1F32_a1d1ffc016.elf",
        "plan": "gemm_static_s1.xkg",
        "input": "gemm_static_s1.input.bin",
        "expected": "gemm_static_s1.expected.bin",
        "meta": "meta.json",
        "elf_sha": "a1d1ffc016dba54758da73963bc216679724ff6a880684dbd7a8188ecb32f663",
        "plan_sha": "7bb675104ba5f723c8167281d2d229f37896240a7876f8337d307a23601a475b",
        "input_sha": "ff2f8304bf966831b1330f5fa030d98edcae5bc7eb22aa183b6dd3f6a00d2a5d",
        "expected_sha": "ecf96604bf3b26f17668581564f3b578be78744fd537601fbbdccd0bb96d1456",
        "meta_sha": "a82032772307f9a4c56658b2da7ef2cf5a78995a9d39a6fd1b3201d7ae83a22a",
        "kernel": "ProbeGemmOuterStaticK1F32",
        "words": 80,
        "input_bytes": 8192,
        "expected_bytes": 2048,
        "elf_bytes": 2096,
        "box_rows": 4,
        "out_box_rows": 1,
    },
    "k2": {
        "kind": "s2",
        "k": 2,
        "dir": "s2",
        "probe": "P-G1-S2",
        "elf": "probe_ProbeGemmOuterStaticK2F32_a0b307e57d.elf",
        "plan": "gemm_static_s2.xkg",
        "input": "gemm_static_s2.input.bin",
        "expected": "gemm_static_s2.expected.bin",
        "meta": "meta.json",
        "elf_sha": "a0b307e57d695bfa009be89986b51082033fd38c3c54808e6c668bbb4852360e",
        "plan_sha": "e990533872bd2d0dfa06d0955e538781e959486ba5285a9533b91e9a931c16ee",
        "input_sha": "ff2f8304bf966831b1330f5fa030d98edcae5bc7eb22aa183b6dd3f6a00d2a5d",
        "expected_sha": "65a308335c41f1347902bf27ec910d58cbf7a23aeacef66589f3a57dbf95a281",
        "meta_sha": "a3f129298c3d9ba7fb67ca1a4295ad804866d9a9c73e8b29cc90893154429689",
        "kernel": "ProbeGemmOuterStaticK2F32",
        "words": 96,
        "input_bytes": 8192,
        "expected_bytes": 2048,
        "elf_bytes": 2608,
        "box_rows": 4,
        "out_box_rows": 1,
    },
    "k4": {
        "kind": "s2",
        "k": 4,
        "dir": "s2",
        "probe": "P-G1-S2",
        "elf": "probe_ProbeGemmOuterStaticK4F32_111d70b229.elf",
        "plan": "gemm_static_s4.xkg",
        "input": "gemm_static_s4.input.bin",
        "expected": "gemm_static_s4.expected.bin",
        "meta": "meta.json",
        "elf_sha": "111d70b2290cb0734deaee25ac879c45174e1d31a48aca901bf97753945fd4ec",
        "plan_sha": "a409a7042f2c39c2988e64c5797a48c2211db329698243537228830db36e439a",
        "input_sha": "a762ff428d8372fd410489a761b601fa37a1bba8e663164c87d8d744aee00a8b",
        "expected_sha": "c75a99d34e467e957bf54b94cbcd195b4b0ccc56fa037547f3e16cf40116cde9",
        "meta_sha": "a3f129298c3d9ba7fb67ca1a4295ad804866d9a9c73e8b29cc90893154429689",
        "kernel": "ProbeGemmOuterStaticK4F32",
        "words": 112,
        "input_bytes": 10240,
        "expected_bytes": 2048,
        "elf_bytes": 2608,
        "box_rows": 5,
        "out_box_rows": 1,
    },
    "s1b": {
        "kind": "s1b",
        "k": 1,
        "dir": "s1b",
        "probe": "P-G1-S1b",
        "template": "gemm_probe_static_s1b_f32",
        "elf": "probe_ProbeGemmOuterStaticK1bF32_b9c8850e50.elf",
        "plan": "gemm_static_s1b.xkg",
        "input": "gemm_static_s1b.input.bin",
        "expected": "gemm_static_s1b.expected.bin",
        "meta": "meta.json",
        "elf_sha": "b9c8850e5060463022b9866e01b52f06fa2c373b452e4d164a6b6ba8b00cc233",
        "plan_sha": "1d0d0f7d5cf87d85408448dda6b69b6f93ca148db7342bdb60cea831ac476ce3",
        "input_sha": "a25dab543f73171a4241f0f341390e3b30f9546e40bc317f55ae9ad5ce572130",
        "expected_sha": "6d7cef740ecc2365f28781f299c443cfa8b6c6e5fd45207694c4a3b09b48c181",
        "meta_sha": "1701668add276a59c200cdd6f3f9b1d970e625c2be70e83e67667dfa3d761f2a",
        "kernel": "ProbeGemmOuterStaticK1bF32",
        "words": 80,
        "input_bytes": 16384,
        "output_bytes": 16384,
        "expected_bytes": 2048,
        "compare_bytes": 2048,
        "elf_bytes": 2104,
        "box_rows": 8,
        "out_box_rows": 8,
    },
}

# guard §9.49: S1/K2/K4 device-output FAIL 2026-12-23 13:26, frozen.  This
# duplicate pin makes --check/--run fail closed even if the guard registry
# is edited; it is deliberately not derived from the guard module.
FROZEN_DEVICE_FAILED_SHA256 = {
    "a1d1ffc016dba54758da73963bc216679724ff6a880684dbd7a8188ecb32f663":
        "P-G1-S1 K1 ELF, device output FAIL 2026-12-23 13:26 (guard §9.49)",
    "a0b307e57d695bfa009be89986b51082033fd38c3c54808e6c668bbb4852360e":
        "P-G1-S2 K2 ELF, NOT executed; frozen with device-FAILED K1 (guard §9.49)",
    "111d70b2290cb0734deaee25ac879c45174e1d31a48aca901bf97753945fd4ec":
        "P-G1-S2 K4 ELF, NOT executed; frozen with device-FAILED K1 (guard §9.49)",
    "7bb675104ba5f723c8167281d2d229f37896240a7876f8337d307a23601a475b":
        "P-G1-S1 K1 plan, device output FAIL 2026-12-23 13:26 (guard §9.49)",
    "e990533872bd2d0dfa06d0955e538781e959486ba5285a9533b91e9a931c16ee":
        "P-G1-S2 K2 plan, NOT executed; frozen with device-FAILED K1 (guard §9.49)",
    "a409a7042f2c39c2988e64c5797a48c2211db329698243537228830db36e439a":
        "P-G1-S2 K4 plan, NOT executed; frozen with device-FAILED K1 (guard §9.49)",
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: str) -> str:
    with open(path, "rb") as fh:
        return _sha256_bytes(fh.read())


def _run(cmd, timeout=30):
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, timeout=timeout)
        return p.returncode, p.stdout
    except subprocess.TimeoutExpired as e:
        out = e.stdout or ""
        if isinstance(out, bytes):
            out = out.decode("utf-8", "replace")
        return 124, "TIMEOUT: %s\n%s" % (cmd, out)


def adb(*args, timeout=30):
    return _run(["adb", "-s", DEVICE] + list(args), timeout=timeout)


def _sha_check(problems, label, path, want):
    if not os.path.exists(path):
        problems.append("missing %s: %s" % (label, path))
        return None
    with open(path, "rb") as fh:
        data = fh.read()
    got = _sha256_bytes(data)
    if got != want:
        problems.append("%s sha256 mismatch: %s != %s" % (label, got, want))
    return data


def _artifact_paths(variant):
    spec = VARIANTS[variant]
    d = os.path.join(ART, spec["dir"])
    return {
        "dir": d,
        "elf": os.path.join(d, spec["elf"]),
        "plan": os.path.join(d, spec["plan"]),
        "input": os.path.join(d, spec["input"]),
        "expected": os.path.join(d, spec["expected"]),
        "meta": os.path.join(d, spec["meta"]),
    }


def _guard_summary_ok(out: str) -> bool:
    """True only for a plan line: PASS, strict=True, errors=0 (waivers ok)."""
    for line in out.splitlines():
        if line.startswith("== PLAN "):
            return bool(re.search(r": PASS \(strict=True errors=0\b", line))
    return False


def _guard_plan_strict(plan_path):
    guard = os.path.join(HERE, "xmnpu_guard.py")
    rc, out = _run([sys.executable, guard, "plan", "--summary", "--elf-root",
                    os.path.dirname(os.path.abspath(plan_path)), plan_path],
                   timeout=180)
    return rc == 0 and _guard_summary_ok(out), out.strip()


def _plan_problems(k: int, plan_bytes: bytes, spec: dict):
    problems = []
    try:
        text = plan_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return ["plan is not UTF-8"]
    if spec.get("kind") == "s1b":
        want = G.s1b_gen_plan(spec["elf"])
        if text != want:
            problems.append("plan text != xmnpu_p2_gemm_static.s1b_gen_plan(%s)"
                            % spec["elf"])
        try:
            problems.extend(G.s1b_check_plan(text, spec["elf"]))
        except Exception as e:
            problems.append("s1b plan check failed: %s" % e)
        rows = spec["box_rows"]
        geom = "512,%d,1:512,%d,1,1:512,%d,1,1" % (rows, rows, rows)
        needles = (
            "buf inp %d zero" % spec["input_bytes"],
            "buf out %d zero" % spec["output_bytes"],
            "arg=tma:inp:3:0:%s arg=tma:out:3:1:%s arg=u64:%d "
            % (geom, geom, k),
            "block=512 dispatch=1 traversal=0 shared=0x20000",
            spec["elf"],
            spec["kernel"],
        )
        for needle in needles:
            if needle not in text:
                problems.append("plan missing %r" % needle)
        return problems
    want = G.s_gen_plan(k, spec["elf"])
    if text != want:
        problems.append("plan text != xmnpu_p2_gemm_static.s_gen_plan(%d, %s)"
                        % (k, spec["elf"]))
    rows = spec["box_rows"]
    needles = (
        "buf inp %d zero" % spec["input_bytes"],
        "buf out 2048 zero",
        "arg=u64:%d" % k,
        "block=512 dispatch=1 traversal=0 shared=0x20000",
        spec["elf"],
        spec["kernel"],
        "arg=tma:inp:3:0:512,%d,1:512,%d,1,1:512,%d,1,1" % (rows, rows, rows),
    )
    for needle in needles:
        if needle not in text:
            problems.append("plan missing %r" % needle)
    return problems


def _meta_problems(meta: dict, spec: dict):
    problems = []

    def chk(label, got, want):
        if got != want:
            problems.append("%s meta %s: %r != %r"
                            % (spec["k"], label, got, want))

    template = spec.get("template", TEMPLATE)
    kind = spec.get("kind", "s1" if spec.get("k") == 1 else "s2")
    output_bytes = spec.get("output_bytes", spec["expected_bytes"])
    chk("template", meta.get("template"), template)
    chk("probe", meta.get("probe"), spec["probe"])
    chk("kernel", meta.get("kernel"), spec["kernel"])
    chk("k", meta.get("k"), spec["k"])
    chk("words", meta.get("words"), spec["words"])
    chk("device_verified", meta.get("device_verified"), False)
    chk("elf_name", meta.get("elf_name"), spec["elf"])
    chk("plan_name", meta.get("plan_name"), spec["plan"])
    chk("input_name", meta.get("input_name"), spec["input"])
    chk("expected_name", meta.get("expected_name"), spec["expected"])
    chk("sha256", meta.get("sha256"), spec["elf_sha"])
    chk("plan_sha256", meta.get("plan_sha256"), spec["plan_sha"])
    chk("input_sha256", meta.get("input_sha256"), spec["input_sha"])
    chk("expected_sha256", meta.get("expected_sha256"), spec["expected_sha"])
    chk("elf_bytes", meta.get("elf_bytes"), spec["elf_bytes"])
    chk("input_bytes", meta.get("input_bytes"), spec["input_bytes"])
    chk("expected_bytes", meta.get("expected_bytes"), spec["expected_bytes"])
    abi = meta.get("abi") or {}
    chk("abi.bss_bytes", abi.get("bss_bytes"), 0x20000)
    chk("abi.arg_raw", abi.get("arg_raw"), [0x0300, 0x0302, 0x0304])
    chk("abi.info_word2", abi.get("info_word2"), 7)
    chk("abi.abi_bytes", abi.get("abi_bytes"), "1c0a00012026000018000000")
    chk("abi.arg_bytes", abi.get("arg_bytes"), "000302030403")
    chk("abi.info_bytes", abi.get("info_bytes"), "000000000000000007000000")
    plan = meta.get("plan") or {}
    rows = spec["box_rows"]
    out_rows = spec.get("out_box_rows", 1)
    chk("plan.buffers", plan.get("buffers"),
        ["inp %d zero" % spec["input_bytes"],
         "out %d zero" % output_bytes])
    chk("plan.nodes", plan.get("nodes"), 1)
    chk("plan.args", plan.get("args"), [
        "tma:inp:3:0:512,%d,1:512,%d,1,1:512,%d,1,1" % (rows, rows, rows),
        "tma:out:3:1:512,%d,1:512,%d,1,1:512,%d,1,1"
        % (out_rows, out_rows, out_rows),
        "u64:%d" % spec["k"],
    ])
    chk("plan.launch", plan.get("launch"),
        "block=512 dispatch=1 traversal=0 shared=0x20000")
    contract = meta.get("contract") or {}
    chk("contract.template", contract.get("template"), template)
    chk("contract.probe", contract.get("probe"), spec["probe"])
    chk("contract.kernel", contract.get("kernel"), spec["kernel"])
    chk("contract.words", contract.get("words"), spec["words"])
    chk("contract.sha256", contract.get("sha256"), {
        "elf": spec["elf_sha"],
        "plan": spec["plan_sha"],
        "input": spec["input_sha"],
        "expected": spec["expected_sha"],
    })
    if kind == "s1b":
        geom = meta.get("geometry") or {}
        chk("geometry.input_rows", geom.get("input_rows"), 8)
        chk("geometry.output_rows", geom.get("output_rows"), 8)
        chk("geometry.input_bytes", geom.get("input_bytes"), 16384)
        chk("geometry.output_bytes", geom.get("output_bytes"), 16384)
        chk("geometry.expected_bytes", geom.get("expected_bytes"), 2048)
        chk("geometry.computed_output_rows",
            geom.get("computed_output_rows"), [0])
        chk("geometry.compared_output_rows",
            geom.get("compared_output_rows"), [0])
        chk("geometry.undefined_output_rows",
            geom.get("undefined_output_rows"), list(range(1, 8)))
        chk("geometry.tma_store_rows", geom.get("tma_store_rows"), 8)
        chk("geometry.A_box", geom.get("A_box"), "512x8 f32")
        chk("geometry.C_box", geom.get("C_box"), "512x8 f32")
        compare = meta.get("compare") or {}
        chk("compare.bytes", compare.get("bytes"), spec["compare_bytes"])
        chk("compare.rows", compare.get("rows"), [0])
        semantics = meta.get("semantics")
        if not (isinstance(semantics, str)
                and "elementwise" in semantics
                and "not scalar broadcast" in semantics
                and "rows 1..7 undefined" in semantics):
            problems.append(
                "%s meta semantics does not bind the S1b row0-only "
                "elementwise contract: %r" % (spec["k"], semantics))
        chk("contract.geometry", contract.get("geometry"), geom)
        chk("contract.compare", contract.get("compare"), compare)
        chk("contract.semantics", contract.get("semantics"), semantics)
        chk("tma.A.box", (meta.get("tma") or {}).get("A", {}).get("box"),
            "512x8 f32")
        chk("tma.C.box", (meta.get("tma") or {}).get("C", {}).get("box"),
            "512x8 f32")
    return problems


def local_preflight(variants, require_guard_strict=True):
    """Return (problems, guard_report). Never touches adb."""
    problems = []
    guard_report = {}
    for v in variants:
        spec = VARIANTS[v]
        paths = _artifact_paths(v)
        for label, key in (("ELF", "elf_sha"), ("plan", "plan_sha")):
            sha = spec[key]
            if sha in FROZEN_DEVICE_FAILED_SHA256:
                problems.append(
                    "%s %s frozen by guard §9.49 DEVICE_FAILED: %s"
                    % (v, label, FROZEN_DEVICE_FAILED_SHA256[sha]))
        eb = _sha_check(problems, v + " ELF", paths["elf"], spec["elf_sha"])
        pb = _sha_check(problems, v + " plan", paths["plan"], spec["plan_sha"])
        ib = _sha_check(problems, v + " input", paths["input"], spec["input_sha"])
        xb = _sha_check(problems, v + " expected", paths["expected"], spec["expected_sha"])
        mb = _sha_check(problems, v + " meta", paths["meta"], spec["meta_sha"])

        meta = None
        top = None
        if mb is not None:
            try:
                top = json.loads(mb)
            except Exception as e:
                problems.append("%s meta JSON parse failed: %s" % (v, e))
            else:
                if v == "s1":
                    meta = top
                elif spec.get("kind") == "s1b":
                    if top.get("probe") != spec["probe"]:
                        problems.append("%s top meta probe != %s"
                                        % (v, spec["probe"]))
                    if top.get("template") != spec.get("template", TEMPLATE):
                        problems.append("%s top meta template != %s"
                                        % (v, spec.get("template", TEMPLATE)))
                    if top.get("device_verified") is not False:
                        problems.append("%s top meta device_verified != false" % v)
                    meta = top
                else:
                    if top.get("probe") != "P-G1-S2":
                        problems.append("%s top meta probe != P-G1-S2" % v)
                    if top.get("template") != TEMPLATE:
                        problems.append("%s top meta template != %s" % (v, TEMPLATE))
                    if top.get("device_verified") is not False:
                        problems.append("%s top meta device_verified != false" % v)
                    if set((top.get("variants") or {}).keys()) != {"2", "4"}:
                        problems.append("%s top meta variants keys != {2,4}" % v)
                    meta = (top.get("variants") or {}).get(str(spec["k"]))
                    if meta is None:
                        problems.append("%s meta variant %d missing" % (v, spec["k"]))
        if meta is not None:
            problems.extend(_meta_problems(meta, spec))
            try:
                if spec.get("kind") == "s1b":
                    elfb, xb_f, yb_f, plan_f, fresh_meta = G.build_s1b_variant()
                else:
                    elfb, xb_f, yb_f, plan_f, fresh_meta = G.build_s_variant(spec["k"])
            except Exception as e:
                problems.append("%s generator failed: %s" % (v, e))
            else:
                if eb is not None and eb != elfb:
                    problems.append("%s ELF bytes != generator" % v)
                if ib is not None and ib != xb_f:
                    problems.append("%s input bytes != generator" % v)
                if xb is not None and xb != yb_f:
                    problems.append("%s expected bytes != generator" % v)
                if pb is not None and pb != plan_f.encode():
                    problems.append("%s plan bytes != generator" % v)
                if meta != fresh_meta:
                    problems.append("%s meta != generator meta" % v)

        if pb is not None:
            problems.extend(_plan_problems(spec["k"], pb, spec))

        if pb is not None:
            ok, out = _guard_plan_strict(paths["plan"])
        else:
            ok, out = False, "plan missing"
        summary = ""
        if out:
            summary = next((ln for ln in out.splitlines() if ln.startswith("== PLAN ")),
                           out.splitlines()[-1])
        guard_report[v] = {"strict_ok": ok, "summary": summary}
        if require_guard_strict and not ok:
            problems.append("%s guard strict not PASS: %s" % (v, summary or out))
    return problems, guard_report


def device_health():
    """Read boot_id/uptime/root.  Returns a dict with ok/problems (never raises)."""
    problems = []
    rc, devs = adb("devices")
    if rc != 0 or DEVICE not in devs:
        problems.append("adb devices did not list %s: %r" % (DEVICE, devs.strip()))
    rc1, boot = adb("shell", "cat /proc/sys/kernel/random/boot_id")
    rc2, up = adb("shell", "cat /proc/uptime")
    rc3, root = adb("shell", "su -c id")
    b = boot.strip().splitlines()[-1] if boot.strip() else ""
    if rc1 != 0:
        problems.append("boot_id read failed rc=%d" % rc1)
    if b != EXPECTED_BOOT_ID:
        problems.append("boot_id %r != approved window boot_id %r"
                        % (b, EXPECTED_BOOT_ID))
    if rc2 != 0 or _uptime_seconds(up) is None:
        problems.append("uptime read/parse failed: %r" % up)
    if rc3 != 0 or "uid=0" not in root:
        problems.append("root uid=0 missing: %r" % root)
    return {"ok": not problems, "boot_id": b, "uptime": up.strip(),
            "id": root.strip(), "problems": problems}


def _uptime_seconds(s):
    try:
        return float(s.split()[0])
    except Exception:
        return None


def _check_transition(h0, h1):
    """Return problems for boot_id change, uptime regression or root loss."""
    problems = []
    if h0.get("boot_id") != h1.get("boot_id"):
        problems.append("boot_id changed: %r -> %r"
                        % (h0.get("boot_id"), h1.get("boot_id")))
    u0 = _uptime_seconds(h0.get("uptime", ""))
    u1 = _uptime_seconds(h1.get("uptime", ""))
    if u0 is None or u1 is None:
        problems.append("uptime not parseable: %r -> %r"
                        % (h0.get("uptime"), h1.get("uptime")))
    elif u1 < u0:
        problems.append("uptime not monotonic: %r -> %r"
                        % (h0.get("uptime"), h1.get("uptime")))
    if "uid=0" not in h1.get("id", ""):
        problems.append("root lost after run: id=%r" % h1.get("id"))
    return problems


def remote_dir_for(variant, timestamp):
    if variant not in VARIANTS:
        raise ValueError("unknown variant: %r" % (variant,))
    if not re.fullmatch(r"\d{8}_\d{6}", timestamp or ""):
        raise ValueError("bad timestamp: %r" % (timestamp,))
    return "%s/xmnpu/p2gemm_static_%s_%s" % (DEV_ROOT, variant, timestamp)


def _now_stamp():
    return time.strftime("%Y%m%d_%H%M%S")


def _run_script(variant, remote_dir):
    spec = VARIANTS[variant]
    out_name = "out_%s.bin" % variant
    return (
        "#!/system/bin/sh\n"
        "exec 0< %s || exit 91\n"
        "flock -x 0 || exit 92\n"
        "cd %s || exit 93\n"
        "export LD_LIBRARY_PATH=%s\n"
        "timeout %d ../xmnpu_kgraph_run --plan %s --elf-dir . "
        "--in-file inp:%s --out-file out:%s\n"
        "rc=$?\n"
        "echo RUNNER_RC=$rc\n"
        "exit $rc\n"
    ) % (shlex.quote(DEV_LOCK), shlex.quote(remote_dir), shlex.quote(LIB_PATH),
         TIMEOUT_S, shlex.quote(spec["plan"]), shlex.quote(spec["input"]),
         shlex.quote(out_name))


def _write_json(path, obj):
    with open(path, "w") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)


def _write_sha256sums(evidence_dir, variant, spec):
    """Manifest of the pinned artifacts plus every evidence file."""
    lines = []
    for name, sha in (
        (spec["elf"], spec["elf_sha"]),
        (spec["plan"], spec["plan_sha"]),
        (spec["input"], spec["input_sha"]),
        (spec["expected"], spec["expected_sha"]),
        ("meta.json", spec["meta_sha"]),
    ):
        lines.append("%s  %s" % (sha, name))
    for name in sorted(os.listdir(evidence_dir)):
        if name == "sha256sums.txt":
            continue
        path = os.path.join(evidence_dir, name)
        if os.path.isfile(path):
            lines.append("%s  %s" % (_sha256_file(path), name))
    with open(os.path.join(evidence_dir, "sha256sums.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


def run_once(variant, timestamp=None, evidence_dir=None, evidence_parent=None):
    """Execute exactly one variant once.  Never retries or switches variants."""
    if variant not in VARIANTS:
        raise ValueError("unknown variant: %r" % (variant,))
    problems, guard_report = local_preflight([variant], require_guard_strict=True)
    if problems:
        raise RuntimeError("preflight failed: " + "; ".join(problems))
    spec = VARIANTS[variant]
    k = spec["k"]
    output_bytes = spec.get("output_bytes", spec["expected_bytes"])
    compare_bytes = spec.get("compare_bytes", spec["expected_bytes"])
    ts = timestamp or _now_stamp()
    remote_dir = remote_dir_for(variant, ts)
    if evidence_dir is None:
        parent = evidence_parent or ART
        evidence_dir = os.path.join(parent, "evidence_%s_%s" % (variant, ts))
    if os.path.exists(evidence_dir):
        raise RuntimeError("evidence directory already exists: " + evidence_dir)
    os.makedirs(evidence_dir)

    result = {
        "ok": False,
        "variant": variant,
        "k": k,
        "probe": spec["probe"],
        "template": spec.get("template", TEMPLATE),
        "timestamp": ts,
        "remote_dir": remote_dir,
        "evidence_dir": evidence_dir,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "finished": None,
        "attempts": 0,
        "retry": False,
        "variant_switch": False,
        "guard_strict_required": True,
        "guard": guard_report.get(variant),
        "pins": {
            "elf": spec["elf_sha"],
            "plan": spec["plan_sha"],
            "input": spec["input_sha"],
            "expected": spec["expected_sha"],
            "meta": spec["meta_sha"],
        },
        "health_before": None,
        "health_after": None,
        "transition_problems": [],
        "runner": None,
        "pull": None,
        "match": False,
        "out_sha256": None,
        "out_full_sha256": None,
        "output_size_ok": None,
        "output_bytes": output_bytes,
        "compare_bytes": compare_bytes,
        "expected_sha256": spec["expected_sha"],
        "out_bytes": None,
        "cleanup": {"skipped": True, "ok": None, "rc": None},
        "failed_at": None,
        "error": None,
    }
    cleanup_needed = False
    stage = "init"
    health_before = None

    try:
        stage = "health_before"
        health_before = device_health()
        result["health_before"] = health_before
        _write_json(os.path.join(evidence_dir, "health_before.json"), health_before)
        if not health_before["ok"]:
            result["failed_at"] = "health_before"
            result["error"] = "health_before failed: " + "; ".join(
                health_before["problems"])
            return result

        cleanup_needed = True
        result["cleanup"] = {"skipped": False, "ok": None, "rc": None}
        stage = "mkdir"
        rc, out = adb("shell", "mkdir -p " + shlex.quote(remote_dir))
        if rc != 0:
            raise RuntimeError("mkdir failed rc=%d: %s" % (rc, out.strip()))

        stage = "push"
        paths = _artifact_paths(variant)
        sh_local = os.path.join(evidence_dir, "run_%s.sh" % variant)
        with open(sh_local, "w") as fh:
            fh.write(_run_script(variant, remote_dir))
        chk = subprocess.run(["sh", "-n", sh_local], stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, timeout=10)
        if chk.returncode != 0:
            raise RuntimeError("sh -n failed: " + chk.stdout.strip())
        for src, name in ((paths["elf"], spec["elf"]),
                          (paths["plan"], spec["plan"]),
                          (paths["input"], spec["input"]),
                          (sh_local, "run_%s.sh" % variant)):
            rc, out = adb("push", src, remote_dir + "/" + name, timeout=60)
            if rc != 0:
                raise RuntimeError("push %s failed rc=%d: %s" % (name, rc, out.strip()))

        stage = "runner"
        out_name = "out_%s.bin" % variant
        t0 = time.time()
        result["attempts"] = 1
        adb_rc, runner_out = adb(
            "shell", 'su -c "sh %s"' % (remote_dir + "/run_%s.sh" % variant),
            timeout=TIMEOUT_S + 20)
        elapsed = round(time.time() - t0, 3)
        with open(os.path.join(evidence_dir, "runner.txt"), "w") as fh:
            fh.write(runner_out)
        m = re.search(r"RUNNER_RC=(\d+)", runner_out)
        runner_rc = int(m.group(1)) if m else None
        runner_ok = (adb_rc == 0 and runner_rc == 0)
        result["runner"] = {
            "adb_rc": adb_rc,
            "rc": runner_rc,
            "elapsed_s": elapsed,
            "ok": runner_ok,
            "output": runner_out,
        }

        stage = "pull"
        pull_ok = False
        got = None
        if runner_ok:
            out_local = os.path.join(evidence_dir, "out.bin")
            prc, pout = adb("pull", remote_dir + "/" + out_name, out_local,
                            timeout=60)
            if prc == 0 and os.path.exists(out_local):
                with open(out_local, "rb") as fh:
                    got = fh.read()
                pull_ok = True
                result["out_bytes"] = len(got)
                result["out_full_sha256"] = _sha256_bytes(got)
                result["pull"] = {"rc": prc, "ok": True,
                                  "bytes": len(got),
                                  "sha256": result["out_full_sha256"]}
            else:
                result["pull"] = {"rc": prc, "ok": False, "error": pout.strip()}
        else:
            result["pull"] = {"ok": False, "skipped": True}

        stage = "compare"
        with open(paths["expected"], "rb") as fh:
            expected_bytes = fh.read()
        match = False
        if got is not None:
            got_cmp = got[:compare_bytes]
            result["out_sha256"] = _sha256_bytes(got_cmp)
            result["output_size_ok"] = (len(got) == output_bytes)
            match = (result["output_size_ok"]
                     and len(got_cmp) == compare_bytes
                     and got_cmp == expected_bytes
                     and _sha256_bytes(got_cmp) == spec["expected_sha"])
        result["match"] = match

        stage = "health_after"
        health_after = device_health()
        result["health_after"] = health_after
        _write_json(os.path.join(evidence_dir, "health_after.json"), health_after)
        transition = _check_transition(health_before, health_after)
        result["transition_problems"] = transition
        health_after_ok = bool(health_after["ok"]) and not transition

        if not health_after_ok:
            result["failed_at"] = "health_after"
            result["error"] = "health_after failed: " + "; ".join(
                health_after["problems"] + transition)
        elif not runner_ok:
            result["failed_at"] = "runner"
            result["error"] = "runner failed: adb_rc=%r runner_rc=%r" % (
                adb_rc, runner_rc)
        elif not pull_ok:
            result["failed_at"] = "pull"
            result["error"] = "pull failed: %s" % (
                (result["pull"] or {}).get("error", ""))
        elif not match:
            result["failed_at"] = "compare"
            result["error"] = (
                "output mismatch: got sha %s (%s B), want %s; compared first "
                "%s B of output %s B (output_size_ok=%r)"
                % (result["out_sha256"], result["out_bytes"],
                   spec["expected_sha"], compare_bytes, output_bytes,
                   result["output_size_ok"]))
        else:
            result["ok"] = True
    except Exception as e:
        if result["failed_at"] is None:
            result["failed_at"] = stage
            result["error"] = "%s: %s" % (stage, e)
    finally:
        if cleanup_needed:
            try:
                crc, cout = adb("shell", "rm -rf " + shlex.quote(remote_dir),
                                timeout=60)
                result["cleanup"] = {"skipped": False, "ok": crc == 0,
                                     "rc": crc, "output": cout.strip()}
                if crc != 0:
                    if result["ok"]:
                        result["ok"] = False
                        result["failed_at"] = "cleanup"
                        result["error"] = "cleanup failed rc=%d: %s" % (
                            crc, cout.strip())
                    else:
                        result["cleanup"]["error"] = "cleanup failed rc=%d: %s" % (
                            crc, cout.strip())
            except Exception as e:
                result["cleanup"] = {"skipped": False, "ok": False, "error": str(e)}
                if result["ok"]:
                    result["ok"] = False
                    result["failed_at"] = "cleanup"
                    result["error"] = "cleanup failed: %s" % e
        result["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        _write_json(os.path.join(evidence_dir, "result.json"), result)
        _write_sha256sums(evidence_dir, variant, spec)
    return result


def _print_guard_report(guard_report):
    for v, r in guard_report.items():
        print("GUARD STRICT %-3s %s | %s"
              % (v, "PASS" if r["strict_ok"] else "FAIL/PENDING", r["summary"]))


def _print_pins(variants):
    for v in variants:
        s = VARIANTS[v]
        print("PIN %-3s ELF %s plan %s input %s expected %s meta %s"
              % (v, s["elf_sha"], s["plan_sha"], s["input_sha"],
                 s["expected_sha"], s["meta_sha"]))


def main(argv=None, timestamp=None):
    ap = argparse.ArgumentParser(
        description="P-G1-S1/S1b/S2 gemm static single-window device runner "
                    "(default --check is host-only)")
    ap.add_argument("--check", action="store_true",
                    help="host-only preflight (default)")
    ap.add_argument("--run", action="store_true",
                    help="execute exactly one variant once on device")
    ap.add_argument("--confirm-window", action="store_true",
                    help="confirm lead-approved window (required for --run)")
    ap.add_argument("--variant", default="all",
                    help="s1|s1b|k2|k4|all (all is only for --check; "
                         "--run needs one)")
    ap.add_argument("--evidence-parent", default=ART,
                    help="evidence parent directory (default artifacts/xmnpu/p2gemm_static)")
    a = ap.parse_args(argv)

    if a.check and a.run:
        print("REFUSED: --check and --run are mutually exclusive", file=sys.stderr)
        return 2

    if a.run:
        if not a.confirm_window:
            print("REFUSED: --run requires --confirm-window", file=sys.stderr)
            return 3
        if a.variant not in VARIANTS:
            print("REFUSED: --run requires exactly one --variant "
                  "s1|s1b|k2|k4",
                  file=sys.stderr)
            return 4
        variant = a.variant
        problems, guard_report = local_preflight([variant],
                                                 require_guard_strict=True)
        _print_guard_report(guard_report)
        if problems:
            print("REFUSED: --run not executed; local preflight failed; "
                  "no adb touched")
            for p in problems:
                print(" -", p)
            return 1
        try:
            res = run_once(variant, timestamp=timestamp,
                           evidence_parent=a.evidence_parent)
        except Exception as e:
            print("RUN REFUSED/ERROR: %s" % e, file=sys.stderr)
            return 2
        print("SINGLE-WINDOW %s: variant=%s remote=%s evidence=%s"
              % ("PASS" if res["ok"] else "FAIL", variant,
                 res.get("remote_dir"), res.get("evidence_dir")))
        print(json.dumps({k: v for k, v in res.items()
                          if k not in ("guard", "runner")},
                         ensure_ascii=False, indent=2))
        return 0 if res.get("ok") else 2

    if a.variant not in ("all",) + ORDER:
        print("REFUSED: unknown --variant %r" % a.variant, file=sys.stderr)
        return 4
    variants = list(ORDER) if a.variant == "all" else [a.variant]
    problems, guard_report = local_preflight(variants,
                                             require_guard_strict=True)
    _print_pins(variants)
    _print_guard_report(guard_report)
    if problems:
        print("LOCAL CHECK FAIL:")
        for p in problems:
            print(" -", p)
        return 1
    print("LOCAL CHECK PASS (%s; pinned SHA/meta/plan binding/guard strict; "
          "no adb)" % ",".join(variants))
    return 0


if __name__ == "__main__":
    sys.exit(main())
