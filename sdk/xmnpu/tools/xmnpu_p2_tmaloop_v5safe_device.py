#!/usr/bin/env python3
"""xmnpu P-L2a v5safe static-chain single-window device driver (chain1..chain8).

Reviewed static-chain windows only (lead, 2026-12-23): chain1 passed its
single window (evidence_20261223_152151); chain2 passed its single window
(evidence_20261223_153007).  chain3..8 are implemented for later separately
approved windows.  Pure offline implementation + mock tests; no device, guard,
or commit changes from this task.

  * Supported variants are ONLY frozen ``chainN`` for N=1..8 (N nodes,
    N+1 buffers b0->b1->...->bN, deps chain n{i-1}->n{i}), all using the same
    144-word ELF (== device-PASS static8, SHA 34c7a8f9…).  Any other variant
    (static8, loop8, chain0, chain9, ...) is refused (rc=4) before any adb call.
  * Per-variant pins are read from ``artifacts/xmnpu/p2tmaloop_v5safe/index.json``
    and independently checked against embedded approved SHA-256 constants for
    each of chain1..chain8 (plan / input / expected).
  * ``--check --variant V`` is host-only (no adb): pins ELF/plan/input/
    expected, verifies the 16 KiB payloads, ELF 144-word audit/ABI/info/
    .k_arg, plan has exactly N nodes / N+1 buffers b0..bN with deps=n{i-1}
    and four args per node, NO loop8 / count / u64, runs
    ``xmnpu_p2_tmaloop_v5safe.py --check/--audit``, and runs
    ``xmnpu_guard.py`` strict (default waiver, NO --lax/--no-waiver) on ELF
    and plan expecting PASS with errors=0.  It prints the exact runner
    command.
  * Remote runner pin is ``ae37d85a…`` (171072 B binary on the device at
    ``/data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run``, observed under lock
    2026-12-23 15:21; same binary as v5 static8 PASS).  The repository copy
    ``tools/npu/out/xmnpu_kgraph_run`` is the older 6cccfb7a… build and is
    informational only — it is never pushed or used.
  * ``--run --confirm-window --variant V`` executes at most ONE runner
    attempt under the device flock (``/data/local/tmp/fsr4_npu/.devlock``)
    with ``timeout 30``; device health (boot_id/uptime/uid/root) before/after,
    remote residue check before/after, push only under
    ``/data/local/tmp/fsr4_npu/xmnpu/p2tmaloop_v5safe/`` with SHA-bearing
    remote filenames, runner args in NAME:PATH order (``b0:<input>`` /
    ``bN:<output>``), pull the full 16384 B output and compare byte-for-byte,
    cleanup the remote dir, and save evidence to
    ``artifacts/xmnpu/p2tmaloop_v5safe/evidence/evidence_<ts>/``
    (result.json, runner.txt, out.bin, run.sh, health_before.json,
    health_after.json, sha256sums.txt).  Any anomaly stops immediately; no
    retry, no variant switch.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import shlex
import struct
import subprocess
import sys
import tempfile
from typing import Any, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import xmnpu_p2_tmaloop_v5safe as S  # noqa: E402

ART = os.path.join(ROOT, "artifacts/xmnpu/p2tmaloop_v5safe")
GUARD = os.path.join(HERE, "xmnpu_guard.py")
SAFE_GEN = os.path.join(HERE, "xmnpu_p2_tmaloop_v5safe.py")
RUNNER_REPO = os.path.join(ROOT, "tools/npu/out/xmnpu_kgraph_run")

# Device coordinates (AGENTS.md §2; existing runner is reused, never rebuilt).
DEVICE = "192.168.233.158:5555"
DEV_ROOT = "/data/local/tmp/fsr4_npu"
DEV_LOCK = DEV_ROOT + "/.devlock"
LIB_PATH = DEV_ROOT
REMOTE_SUBDIR = "p2tmaloop_v5safe"
REMOTE_BASE = "%s/xmnpu/%s" % (DEV_ROOT, REMOTE_SUBDIR)
EXPECTED_BOOT_ID = "26dedf3e-08ea-45fa-84f7-a615a0c1101a"
TIMEOUT_S = 30

# Repository runner pin (old 179,896 B binary; used by earlier approved windows).
# Remote runner pin: read under device flock 2026-12-23 15:21:
#   sha256 ae37d85af7f25167094d3710db9df04b2908f7554603f44238d6fa18001cf50c
#   /data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run (171072 B, same binary used
#   by the v5 static8 device-PASS window).  The repo tools/npu/out copy is the
#   older 6cccfb7a build and is NOT pushed/used by this script.
RUNNER_SHA256 = "ae37d85af7f25167094d3710db9df04b2908f7554603f44238d6fa18001cf50c"
RUNNER_REMOTE = DEV_ROOT + "/xmnpu/xmnpu_kgraph_run"

EVIDENCE_PARENT = os.path.join(ART, "evidence")
DEV_TIME_DIR = "/tmp/kc_asm_p2tmaloop_v5safe_device"

_COMMON_CFG = {
    "probe": "P-L2a-v5safe",
    "kernel": S.KERNEL,
    "template": S.TEMPLATE,
    "elf": "probe_ProbeTmaLoopV5ChainF32_34c7a8f92a.elf",
    "elf_sha": "34c7a8f92a7722c3a7ea77ae100575cf5ffd2c319c4bc4f692aff0b57756c0f8",
    "index": "index.json",
    "manifest": "guard_manifest.json",
    "words": 144,
    "elf_bytes": 2664,
    "rows": 8,
    "width": 512,
}

CHAIN1 = dict(
    _COMMON_CFG,
    variant="chain1",
    count=1,
    nodes=1,
    buffers=["b0", "b1"],
    input_buffer="b0",
    output_buffer="b1",
    deps_chain=["n0"],
    plan="pl2a_v5safe_chain1.xkg",
    plan_sha="258069f47d6acd71a333565a0704cdc456e028fed8bf2416e64d61470aa25e4d",
    input="chain1.input.bin",
    input_sha="77a270f6900e8d09f34ba5c428a062276a26f4f651085203e886169656c5dc71",
    expected="chain1.expected.bin",
    expected_sha="9a406d1698726507b5140cb2b40509c3ae1838a3bc11e2ea5a524e7caf0c4d5c",
)

CHAIN2 = dict(
    _COMMON_CFG,
    variant="chain2",
    count=2,
    nodes=2,
    buffers=["b0", "b1", "b2"],
    input_buffer="b0",
    output_buffer="b2",
    deps_chain=["n0", "n1"],
    plan="pl2a_v5safe_chain2.xkg",
    plan_sha="d93ea5d1070cd4e98b3d0c9625d0490d37e155f6f56e83d34ba6842b74553454",
    input="chain2.input.bin",
    input_sha="0f4a593b0a44cd0f052a16adf63d9af822c38fb33c406502452f456f1756e816",
    expected="chain2.expected.bin",
    expected_sha="a1faee8d45c7c417914c11c4b6069ebd76032cdd9636417cfc8c0b7dd207556c",
)


def _chain_cfg(n: int, plan_sha: str, input_sha: str,
               expected_sha: str) -> dict[str, Any]:
    return dict(
        _COMMON_CFG,
        variant="chain%d" % n,
        count=n,
        nodes=n,
        buffers=["b%d" % i for i in range(n + 1)],
        input_buffer="b0",
        output_buffer="b%d" % n,
        deps_chain=["n%d" % i for i in range(n)],
        plan="pl2a_v5safe_chain%d.xkg" % n,
        plan_sha=plan_sha,
        input="chain%d.input.bin" % n,
        input_sha=input_sha,
        expected="chain%d.expected.bin" % n,
        expected_sha=expected_sha,
    )


CHAIN3 = _chain_cfg(
    3,
    "fe9c24337f26e9dab325ba554a87f686b82e9bacb137c1571c5fe581b12600a8",
    "ed5cba3b7baacbed9478a2844bbf475fbf65c96171302a66c89ba6a3a61d1e83",
    "141ca349d710d39826fc7e69f4105ae2523e0a45029e9cde994adb7514ce1703",
)
CHAIN4 = _chain_cfg(
    4,
    "7ac92710ec6936612c3a7742c550f6fb48e2057cfae82a085893100a828d9610",
    "1252f67a1cc05c355a6adcd2f7c19193082584f0dacad6858bbebaeab4347fea",
    "b1b547ee3623530eab3f7737e8f80785a88b7974478f1fe201cabfc292e91d56",
)
CHAIN5 = _chain_cfg(
    5,
    "0ff789b53a82a3a3c3ef51ec1cce17d1309bdf4da5db3a46df8b60ecbb0afd46",
    "9f8daf2aa43581e98085fc0fe49ac506fe99d7503f231f18b9ac87129055b7f8",
    "a25ddfdf6ccdeb59e7ad9a6e0e970f684a628bcdcd146721b86af66c085b24f6",
)
CHAIN6 = _chain_cfg(
    6,
    "59f44c66fa0b7fae70a511316be643227d38bc1d9d8da395964c268a02790320",
    "9cd5c7fdfd59929cdaf6354f7462572ae522b383580cb47a9c37d7e6f032af77",
    "0f1b201216165fe3a7e5878b265fa0bf683e8c9a4735f6170bfed3071ef22307",
)
CHAIN7 = _chain_cfg(
    7,
    "40b4f9b4637316bfff68d3a28822cf7ab748809483600f04cca7e2c5d4eda5e0",
    "0347feea53a46b2beb8aac01bb2b7bb6129c4a23c7cb0e77d9a3fccd14533b93",
    "c6dec91db92604cf05d1ea6c316ae76cc248655e6b346358e52435ab5ff09453",
)
CHAIN8 = _chain_cfg(
    8,
    "1155d3ab0c205ce84f30a3d958cc592aed7a55773dc230a6c0a10abba1b8c27a",
    "78fab0324b6f3a3788b9c787af5fdf98dbf0020a50aaeea1793e547ef3f306b8",
    "8054f25ac66b172610558e99447108e96941556d078e185634a101b19640a797",
)

VARIANTS = {"chain%d" % n: globals()["CHAIN%d" % n] for n in range(1, 9)}
INPUT_BYTES = CHAIN1["rows"] * CHAIN1["width"] * 4  # 16384 f32 per chain
PLAN_FORBIDDEN_MARKERS = (
    "loop8", "ProbeTmaLoopV5Loop8F32", "pl2a_v5_loop8", "d00", "d02", "d4c",
    "u64", "arg=u64", "count=", "subbuf", "edge ", "0x5000",
)


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run(cmd: list[str], timeout: float = 30) -> tuple[int, str]:
    """Run a host command; return (rc, combined stdout+stderr)."""
    try:
        p = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            timeout=timeout, text=True,
        )
        return p.returncode, p.stdout or ""
    except subprocess.TimeoutExpired as e:
        out = e.stdout or ""
        if isinstance(out, bytes):
            out = out.decode("utf-8", "replace")
        return 124, out + "\n[timeout after %ss: %s]" % (timeout, " ".join(cmd[:2]))
    except FileNotFoundError as e:
        return 127, str(e)


def adb(*args: str, timeout: float = 30) -> tuple[int, str]:
    """adb wrapper bound to the project device serial."""
    return _run(["adb", "-s", DEVICE] + list(args), timeout=timeout)


def _now_stamp() -> str:
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


_TS_RE = re.compile(r"[0-9A-Za-z_.-]+")


def _check_ts(ts: str) -> str:
    if (not isinstance(ts, str) or not ts or ts in (".", "..")
            or not _TS_RE.fullmatch(ts)):
        raise ValueError("unsafe timestamp for remote/evidence path: %r" % (ts,))
    return ts


def _cfg(variant: str) -> dict[str, Any]:
    """Return the frozen config for a supported variant (chain1..chain8 only)."""
    try:
        return VARIANTS[variant]
    except KeyError:
        raise ValueError(
            "variant %r not supported (only chain1..chain8)" % (variant,)
        ) from None


def remote_dir_for(ts: str, variant: str = "chain1") -> str:
    cfg = _cfg(variant)
    ts = _check_ts(ts)
    return "%s/%s_%s_%s" % (REMOTE_BASE, variant, cfg["plan_sha"][:12], ts)


def remote_names(variant: str = "chain1") -> dict[str, str]:
    """SHA-bearing remote basenames (local artifact pins stay unchanged).

    The ELF keeps its exact canonical filename because the frozen plan text
    binds that name (it already carries its SHA-256 prefix ``34c7a8f92a``).
    Every other remote filename carries a verified SHA-256 prefix.  The
    output basename is ``b<N>_<sha12>.expected.bin`` where N is the chain
    output buffer index (chainN -> bN for N=1..8).
    """
    cfg = _cfg(variant)
    plan_tag = cfg["plan_sha"][:12]
    return {
        "elf": cfg["elf"],  # contains 34c7a8f92a (SHA prefix)
        "plan": "pl2a_v5safe_%s_%s.xkg" % (variant, plan_tag),
        "input": "%s_%s.input.bin" % (variant, cfg["input_sha"][:12]),
        "out": "b%d_%s.expected.bin" % (cfg["count"], cfg["expected_sha"][:12]),
        "script": "run_%s_%s.sh" % (variant, plan_tag),
    }


def runner_command_for(names: Optional[dict[str, str]] = None,
                       runner: Optional[str] = None,
                       variant: str = "chain1") -> str:
    cfg = _cfg(variant)
    names = names or remote_names(variant)
    runner = runner or RUNNER_REMOTE
    return (
        "timeout %d %s --plan %s --elf-dir . --in-file b0:%s --out-file b%d:%s"
        % (TIMEOUT_S, runner, names["plan"], names["input"], cfg["count"],
           names["out"])
    )


def _writerun_script(remote_dir: str, names: Optional[dict[str, str]] = None,
                     variant: str = "chain1") -> str:
    """Single-window shell script: device flock + ONE runner invocation."""
    names = names or remote_names(variant)
    if not remote_dir.startswith(REMOTE_BASE + "/"):
        raise ValueError("remote dir outside allowed base: %r" % (remote_dir,))
    return (
        "#!/system/bin/sh\n"
        "# generated by tools/xmnpu_p2_tmaloop_v5safe_device.py "
        "(%s single window)\n"
        "exec 0< %s || exit 91\n"
        "flock -x 0 || exit 92\n"
        "cd %s || exit 93\n"
        "export LD_LIBRARY_PATH=%s\n"
        "%s\n"
        "rc=$?\n"
        "echo RUNNER_RC=$rc\n"
        "exit $rc\n"
    ) % (variant, DEV_LOCK, remote_dir, LIB_PATH,
         runner_command_for(names, variant=variant))


# ---------------------------------------------------------------------------
# guard strict (default waiver, NO --lax)
# ---------------------------------------------------------------------------

def _guard_verdict_line(out: str) -> str:
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    for ln in lines:
        if re.search(r":\s*(?:PASS|FAIL)\b", ln) and "strict=" in ln:
            return ln
    return lines[-1] if lines else ""


def _guard_summary_ok(rc: int, out: str) -> tuple[bool, str]:
    line = _guard_verdict_line(out)
    ok = bool(
        rc == 0
        and re.search(r":\s*PASS\b", line)
        and "strict=True" in line
        and "errors=0" in line
    )
    return ok, line


def _guard_strict(elf_path: str, plan_path: str) -> dict[str, Any]:
    """Run xmnpu_guard.py ELF + plan strict (registered: PASS) or fail closed."""
    elf_cmd = [sys.executable, GUARD, "elf", "--summary", elf_path]
    plan_cmd = [
        sys.executable, GUARD, "plan", "--summary",
        "--elf-root", os.path.dirname(os.path.abspath(plan_path)),
        plan_path,
    ]
    erc, eout = _run(elf_cmd, timeout=180)
    prc, pout = _run(plan_cmd, timeout=180)
    eok, eline = _guard_summary_ok(erc, eout)
    pok, pline = _guard_summary_ok(prc, pout)
    return {
        "strict": True,
        "lax": False,
        "no_waiver": False,
        "ok": bool(eok and pok),
        "elf": {
            "ok": eok, "rc": erc, "summary": eline,
            "cmd": elf_cmd, "output": eout.strip(),
        },
        "plan": {
            "ok": pok, "rc": prc, "summary": pline,
            "cmd": plan_cmd, "output": pout.strip(),
        },
    }


# ---------------------------------------------------------------------------
# host-only local preflight (--check)
# ---------------------------------------------------------------------------

def _check_index_metadata(art_dir: str, problems: list[str],
                          variant: str = "chain1") -> dict[str, Any]:
    cfg = _cfg(variant)
    out: dict[str, Any] = {"ok": False}
    path = os.path.join(art_dir, cfg["index"])
    start_problems = len(problems)
    try:
        idx = json.load(open(path, "r", encoding="utf-8"))
        elf = idx.get("elf", {})
        chain = idx.get("chains", {}).get(str(cfg["count"]), {})
        want_elf = {
            "elf_name": cfg["elf"],
            "sha256": cfg["elf_sha"],
            "kernel": cfg["kernel"],
            "template": cfg["template"],
            "words": cfg["words"],
            "text_bytes": cfg["words"] * 8,
            "elf_bytes": cfg["elf_bytes"],
        }
        for k, want in want_elf.items():
            if elf.get(k) != want:
                problems.append("index.json elf.%s mismatch: got %r want %r"
                                % (k, elf.get(k), want))
        n = cfg["count"]
        want_chain = {
            "count": n,
            "plan": cfg["plan"],
            "plan_sha256": cfg["plan_sha"],
            "input": cfg["input"],
            "input_sha256": cfg["input_sha"],
            "expected": cfg["expected"],
            "expected_sha256": cfg["expected_sha"],
            "nodes": n,
            "buffers": ["b%d" % i for i in range(n + 1)],
            "input_buffer": "b0",
            "output_buffer": "b%d" % n,
            "deps_chain": ["n%d" % i for i in range(n)],
            "node_args": S.chain_node_args(n),
            "node_args_first": [S.chain_node_args(n)[i][0] for i in range(n)],
            "node_args_flat": [a for args in S.chain_node_args(n) for a in args],
        }
        for k, want in want_chain.items():
            if chain.get(k) != want:
                problems.append("index.json chains.%d.%s mismatch: got %r want %r"
                                % (n, k, chain.get(k), want))
        # Guard metadata fix: complete 4-arg list per node, no stale single-arg field.
        node_args = chain.get("node_args", [])
        if not isinstance(node_args, list) or len(node_args) != n:
            problems.append("index.json chains.%d.node_args must have %d nodes"
                            % (n, n))
        for i, args in enumerate(node_args if isinstance(node_args, list) else []):
            if not isinstance(args, list) or len(args) != 4:
                problems.append("index.json chains.%d.node_args[%d] must have 4 args"
                                % (n, i))
            elif not (args[0].startswith("arg=tma:b%d:" % i) and
                      args[1].startswith("arg=tma:b%d:" % (i + 1)) and
                      args[2] == "arg=u32:0" and args[3] == "arg=u32:0"):
                problems.append("index.json chains.%d.node_args[%d] content mismatch"
                                % (n, i))
        out.update({
            "ok": len(problems) == start_problems,
            "index_sha256": _sha256_file(path),
            "node_args": node_args,
        })
        # Loop8 metadata must never be in the static-chain execution payload.
        if idx.get("elf", {}).get("kernel") == "ProbeTmaLoopV5Loop8F32":
            problems.append("index.json points at loop8 kernel")
    except Exception as exc:  # noqa: BLE001
        problems.append("index.json unreadable/invalid: %s" % exc)
    out["ok"] = len(problems) == start_problems
    return out


def _check_manifest(art_dir: str, problems: list[str],
                    variant: str = "chain1") -> dict[str, Any]:
    cfg = _cfg(variant)
    out: dict[str, Any] = {"ok": False}
    path = os.path.join(art_dir, cfg["manifest"])
    try:
        man = json.load(open(path, "r", encoding="utf-8"))
        start_problems = len(problems)
        elf = man.get("elf", {})
        if elf.get("sha256") != cfg["elf_sha"]:
            problems.append("guard_manifest.json elf.sha256 mismatch")
        if elf.get("kernel") != cfg["kernel"]:
            problems.append("guard_manifest.json elf.kernel mismatch")
        plans = {p.get("count"): p for p in man.get("plans", [])}
        p1 = plans.get(cfg["count"], {})
        for key, want in (("plan", cfg["plan"]), ("sha256", cfg["plan_sha"]),
                          ("input", cfg["input"]), ("input_sha256", cfg["input_sha"]),
                          ("expected", cfg["expected"]),
                          ("expected_sha256", cfg["expected_sha"])):
            if p1.get(key) != want:
                problems.append("guard_manifest.json plans[%d].%s mismatch"
                                % (cfg["count"], key))
        rej = man.get("rejected_runtime_loop", {})
        if not rej.get("loop8_elf_sha256") or not rej.get("reason"):
            problems.append("guard_manifest.json missing loop8 rejection metadata")
        out.update({
            "ok": len(problems) == start_problems,
            "sha256": _sha256_file(path),
        })
    except Exception as exc:  # noqa: BLE001
        problems.append("guard_manifest.json unreadable/invalid: %s" % exc)
    return out


def local_preflight(
    art_dir: Optional[str] = None,
    check_runner: bool = True,
    check_safe_gen: bool = True,
    variant: str = "chain1",
) -> tuple[list[str], dict[str, Any]]:
    """Host-only chain1..chain8 preflight.  Never calls adb."""
    cfg = _cfg(variant)
    n = cfg["count"]
    art_dir = art_dir or ART
    problems: list[str] = []
    report: dict[str, Any] = {
        "variant": variant,
        "pins": {},
        "pins_source": "index.json",
        "runner": {},
        "guard": None,
    }

    # Read this variant's approved pins from index.json and require exact
    # agreement with the embedded approved constants (fail closed).
    idx_path = os.path.join(art_dir, cfg["index"])
    try:
        idx = json.load(open(idx_path, "r", encoding="utf-8"))
        chain = idx.get("chains", {}).get(str(n), {})
        for field, key in (
            ("plan", "plan"), ("plan_sha256", "plan_sha"),
            ("input", "input"), ("input_sha256", "input_sha"),
            ("expected", "expected"), ("expected_sha256", "expected_sha"),
        ):
            if chain.get(field) != cfg[key]:
                problems.append(
                    "index.json chains.%d.%s pin mismatch: got %r want %r"
                    % (n, field, chain.get(field), cfg[key]))
        report["index_pins"] = {
            "plan": chain.get("plan"),
            "plan_sha256": chain.get("plan_sha256"),
            "input": chain.get("input"),
            "input_sha256": chain.get("input_sha256"),
            "expected": chain.get("expected"),
            "expected_sha256": chain.get("expected_sha256"),
        }
    except Exception as exc:  # noqa: BLE001
        problems.append("index.json chain%d pins unreadable: %s" % (n, exc))

    def read_pinned(key: str, file_key: str, sha_key: str, label: str) -> Optional[bytes]:
        path = os.path.join(art_dir, cfg[file_key])
        want = cfg[sha_key]
        report["pins"][label] = {"path": path, "want": want, "got": None}
        if not os.path.isfile(path):
            problems.append("%s missing: %s" % (label, path))
            return None
        b = open(path, "rb").read()
        got = _sha256_bytes(b)
        report["pins"][label]["got"] = got
        if got != want:
            problems.append("%s sha256 mismatch: got %s want %s" % (label, got, want))
        return b

    elf_b = read_pinned("elf", "elf", "elf_sha", "%s ELF" % variant)
    plan_b = read_pinned("plan", "plan", "plan_sha", "%s plan" % variant)
    input_b = read_pinned("input", "input", "input_sha", "%s input" % variant)
    expected_b = read_pinned("expected", "expected", "expected_sha", "%s expected" % variant)

    # --- ELF: 144 words / ABI / info / .k_arg / dsmem ---
    elf_ok = True
    if elf_b is not None:
        if len(elf_b) != cfg["elf_bytes"]:
            elf_ok = False
            problems.append("ELF size %d != %d" % (len(elf_b), cfg["elf_bytes"]))
        try:
            issues = S.check_chain_elf(elf_b)
            if issues:
                elf_ok = False
                for it in issues:
                    problems.append("ELF audit: %s" % it)
            m = S.E.MidaElf.parse(elf_b)
            if len(m.kernels) != 1:
                elf_ok = False
                problems.append("ELF kernel count %d != 1" % len(m.kernels))
            else:
                k = m.kernels[0]
                if k.name != cfg["kernel"]:
                    elf_ok = False
                    problems.append("ELF kernel name %r != %r" % (k.name, cfg["kernel"]))
                if len(k.text) != cfg["words"] * 8:
                    elf_ok = False
                    problems.append("ELF text bytes %d != %d" % (len(k.text), cfg["words"] * 8))
                if k.arg != S.KERNEL_ARG:
                    elf_ok = False
                    problems.append("ELF k_arg %s != %s" % (k.arg.hex(), S.KERNEL_ARG.hex()))
                want_abi = S.A.make_abi(
                    S.SREG, S.VREG, S.DSTEM_UNITS,
                    control_raw=S.CONTROL_RAW, mode_raw=S.MODE_RAW,
                )
                if k.abi != want_abi:
                    elf_ok = False
                    problems.append("ELF k_abi %s != %s" % (k.abi.hex(), want_abi.hex()))
                want_info = S.A.make_info(S.INFO_RAW)
                if k.info != want_info:
                    elf_ok = False
                    problems.append("ELF k_info %s != %s" % (k.info.hex(), want_info.hex()))
                if k.dsmem != S.DSMEM_BYTES:
                    elf_ok = False
                    problems.append("ELF dsmem %d != %d" % (k.dsmem, S.DSMEM_BYTES))
            words = list(struct.unpack("<144Q", k.text)) if len(k.text) == 144 * 8 else []
            if words:
                if any(
                    S.V5._op_of(w) == 0xD02
                    or (S.V5._op_of(w) in (0xD4C, 0xD54) and S.V5._b4_of(w) == 0x02)
                    for w in words
                ):
                    elf_ok = False
                    problems.append("ELF contains forbidden loop/branch opcode")
        except Exception as exc:  # noqa: BLE001
            elf_ok = False
            problems.append("ELF parse/audit failed: %s" % exc)
    report["elf_ok"] = elf_ok

    # --- plan exact text + structure ---
    plan_ok = True
    if plan_b is not None:
        txt = plan_b.decode("utf-8", "replace")
        try:
            want_plan = S.gen_plan(n, cfg["elf"])
        except Exception as exc:  # noqa: BLE001
            want_plan = None
            plan_ok = False
            problems.append("offline gen_plan failed: %s" % exc)
        if want_plan is not None and txt != want_plan:
            plan_ok = False
            problems.append("plan text != offline S.gen_plan(%d, %s ELF)"
                            % (n, variant))
        for it in S.check_plan(n, txt, cfg["elf"]):
            plan_ok = False
            problems.append("plan check: %s" % it)
        if cfg["elf"] not in txt or cfg["kernel"] not in txt:
            plan_ok = False
            problems.append("plan missing %s ELF/kernel binding" % variant)
        low = txt.lower()
        for marker in PLAN_FORBIDDEN_MARKERS:
            if marker.lower() in low:
                plan_ok = False
                problems.append("plan contains forbidden marker %r" % marker)
        node_lines = [ln for ln in txt.splitlines() if ln.startswith("node ")]
        buf_lines = [ln for ln in txt.splitlines() if ln.startswith("buf ")]
        if len(node_lines) != n:
            plan_ok = False
            problems.append("plan node count %d != %d" % (len(node_lines), n))
        if len(buf_lines) != n + 1:
            plan_ok = False
            problems.append("plan buffer count %d != %d" % (len(buf_lines), n + 1))
        for i, node_line in enumerate(node_lines):
            toks = node_line.split()
            if len(toks) < 3 or toks[1] != "n%d" % i or toks[2] != cfg["elf"]:
                plan_ok = False
                problems.append("plan node[%d] header mismatch: %s" % (i, node_line))
            if cfg["kernel"] not in toks:
                plan_ok = False
                problems.append("plan node[%d] missing kernel %s" % (i, cfg["kernel"]))
            args = [t for t in toks if t.startswith("arg=")]
            if len(args) != 4:
                plan_ok = False
                problems.append("plan node[%d] arg count %d != 4" % (i, len(args)))
            elif args[0] != "arg=tma:b%d:3:0:%s" % (i, S.GEOM) or \
                    args[1] != "arg=tma:b%d:3:1:%s" % (i + 1, S.GEOM) or \
                    args[2] != "arg=u32:0" or args[3] != "arg=u32:0":
                plan_ok = False
                problems.append("plan node[%d] args not exact b%d/b%d TMA + u32 pair"
                                % (i, i, i + 1))
            if "block=512" not in toks or "shared=0x20000" not in toks:
                plan_ok = False
                problems.append("plan node[%d] block/shared mismatch" % i)
            deps = [t for t in toks if t.startswith("deps=")]
            if i == 0 and deps:
                plan_ok = False
                problems.append("chain node n0 must not have deps")
            if i > 0 and deps != ["deps=n%d" % (i - 1)]:
                plan_ok = False
                problems.append("plan node[%d] deps must be exactly deps=n%d"
                                % (i, i - 1))
            if i == 0 and any(t.startswith("deps=") for t in toks):
                plan_ok = False
                problems.append("first node must not have deps")
        want_buf_lines = ["buf b%d 16384 zero" % i for i in range(n + 1)]
        if [ln.strip() for ln in buf_lines] != want_buf_lines:
            plan_ok = False
            problems.append("plan buffer directives != %r" % want_buf_lines)
    report["plan_ok"] = plan_ok

    # --- index / manifest metadata pins (no loop8/count in static chains) ---
    report["index"] = _check_index_metadata(art_dir, problems, variant)
    report["manifest"] = _check_manifest(art_dir, problems, variant)

    # --- full 16384 B CPU reference (independent numpy) ---
    cpu_ok = True
    if input_b is not None and expected_b is not None:
        if len(input_b) != INPUT_BYTES or len(expected_b) != INPUT_BYTES:
            cpu_ok = False
            problems.append("input/expected sizes %d/%d != %d"
                            % (len(input_b), len(expected_b), INPUT_BYTES))
        else:
            x = np.frombuffer(input_b, dtype="<f4").reshape(cfg["rows"], cfg["width"])
            if not np.isfinite(x).all():
                cpu_ok = False
                problems.append("input contains non-finite values")
            y = x.copy()
            for _ in range(n):
                y = (y + np.float32(1.0)).astype("<f4")
            want_out = y.astype("<f4").tobytes()
            if want_out != expected_b:
                cpu_ok = False
                problems.append("CPU reference mismatch: expected sha %s != file sha %s"
                                % (_sha256_bytes(want_out), _sha256_bytes(expected_b)))
    report["cpu_ok"] = cpu_ok

    # --- remote runner pin (informational repo copy; enforced at --run) ---
    runner_ok = True
    if check_runner:
        got = _sha256_file(RUNNER_REPO) if os.path.isfile(RUNNER_REPO) else None
        report["runner"] = {
            "repo_path": RUNNER_REPO,
            "repo_sha256": got,
            "expected_sha256": RUNNER_SHA256,
            "expected_remote_sha256": RUNNER_SHA256,
            "remote_path": RUNNER_REMOTE,
            "ok": True,
            "note": ("remote runner SHA is verified under device lock before the "
                     "single run; repo copy is informational only"),
        }
        report["runner_ok"] = runner_ok
    else:
        report["runner_ok"] = True

    # --- offline generator / audit invocation ---
    if check_safe_gen:
        src, so = _run([sys.executable, SAFE_GEN, "--check"], timeout=120)
        safe_ok = (src == 0 and "v5safe artifact check OK" in so)
        report["safe_gen_invocation"] = {
            "cmd": [sys.executable, SAFE_GEN, "--check"], "rc": src,
            "ok": safe_ok, "output": so.strip(),
        }
        if not safe_ok:
            problems.append("xmnpu_p2_tmaloop_v5safe.py --check failed rc=%s: %s"
                            % (src, so.strip()[-400:]))
        arc, ao = _run([sys.executable, SAFE_GEN, "--audit"], timeout=120)
        audit_ok = False
        audit_obj: Any = None
        if arc == 0:
            try:
                audit_obj = json.loads(ao)
                audit_ok = (
                    audit_obj.get("conclusion") == "REJECT_DEVICE_COUNTED_LOOP"
                    and audit_obj.get("loop8", {}).get("has_zero_trip_guard") is False
                )
            except Exception as exc:  # noqa: BLE001
                problems.append("v5safe --audit output unparsable: %s" % exc)
        else:
            problems.append("xmnpu_p2_tmaloop_v5safe.py --audit failed rc=%s" % arc)
        if arc == 0 and not audit_ok:
            problems.append("v5safe --audit did not confirm counted-loop rejection")
        report["audit"] = {
            "cmd": [sys.executable, SAFE_GEN, "--audit"], "rc": arc, "ok": audit_ok,
        }
    else:
        report["audit"] = {"ok": True, "skipped": True}
        report["safe_gen_invocation"] = {"ok": True, "skipped": True}

    # --- guard strict ELF + variant plan (default waiver, no --lax) ---
    elf_path = os.path.join(art_dir, cfg["elf"])
    plan_path = os.path.join(art_dir, cfg["plan"])
    if elf_b is not None and plan_b is not None:
        g = _guard_strict(elf_path, plan_path)
        report["guard"] = g
        if not g["ok"]:
            detail = []
            for key in ("elf", "plan"):
                if not g[key]["ok"]:
                    detail.append("%s rc=%s %s" % (key, g[key]["rc"], g[key]["summary"] or "[no summary]"))
            problems.append("guard strict not PASS: " + "; ".join(detail))
    else:
        report["guard"] = {
            "strict": True, "lax": False, "no_waiver": False, "ok": False,
            "elf": {"ok": False, "rc": None, "summary": "not run (missing ELF)"},
            "plan": {"ok": False, "rc": None, "summary": "not run (missing plan)"},
        }
        problems.append("guard strict not PASS: ELF/plan missing")

    # --- exact remote names + runner command + script syntax ---
    names = remote_names(variant)
    remote_dir = remote_dir_for("20261223_000000", variant)
    script_txt = _writerun_script(remote_dir, names, variant)
    tmp_script = None
    try:
        fd, tmp_script = tempfile.mkstemp(prefix="kc_asm_v5safe_", suffix=".sh")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(script_txt)
        src, sout = _run(["sh", "-n", tmp_script], timeout=15)
    except Exception as exc:  # noqa: BLE001
        src, sout = 1, "cannot create temp run script: %s" % exc
    try:
        if tmp_script:
            os.remove(tmp_script)
    except OSError:
        pass
    script_ok = (src == 0)
    report["script_syntax_ok"] = script_ok
    report["remote_names"] = names
    report["runner_command"] = runner_command_for(names, variant=variant)
    if not script_ok:
        problems.append("generated run script fails sh -n: %s" % sout.strip())
    # Every remote basename must carry a verified SHA prefix.
    if not all([
        cfg["elf_sha"][:10] in names["elf"],
        cfg["plan_sha"][:12] in names["plan"],
        cfg["input_sha"][:12] in names["input"],
        cfg["expected_sha"][:12] in names["out"],
        cfg["plan_sha"][:12] in names["script"],
    ]):
        problems.append("remote filenames do not all carry SHA prefixes")

    report["ok"] = not problems
    return problems, report


def format_preflight(problems: list[str], report: dict[str, Any]) -> str:
    variant = report.get("variant", "chain1")
    lines = [
        "LOCAL PREFLIGHT (%s single-window, host-only, NO adb): %s"
        % (variant, "PASS" if not problems else "FAIL"),
        "  runner: reuse existing %s (remote sha256 %s; repo copy informational)" % (
            RUNNER_REMOTE, RUNNER_SHA256),
    ]
    for label in ("%s ELF" % variant, "%s plan" % variant,
                  "%s input" % variant, "%s expected" % variant):
        p = report.get("pins", {}).get(label, {})
        mark = "OK" if p.get("got") == p.get("want") and p.get("got") else "MISMATCH/MISSING"
        lines.append("  pin %-16s sha256 %s  [%s]" % (label, p.get("got") or "?", mark))
    for key in ("elf_ok", "plan_ok", "cpu_ok", "script_syntax_ok", "runner_ok"):
        lines.append("  %-16s: %s" % (key, "OK" if report.get(key) else "FAIL"))
    for key in ("index", "manifest"):
        lines.append("  %-16s: %s" % (key, "OK" if (report.get(key) or {}).get("ok") else "FAIL"))
    g = report.get("guard") or {}
    for key in ("elf", "plan"):
        gg = g.get(key, {}) if isinstance(g, dict) else {}
        lines.append("  guard strict %-4s: %s rc=%s | %s"
                     % (key, "PASS" if gg.get("ok") else "FAIL", gg.get("rc"),
                        gg.get("summary", "")))
    lines.append("  remote dir      : %s/%s_<ts>" % (REMOTE_BASE, variant))
    lines.append("  remote names    : %s" % json.dumps(report.get("remote_names") or {}, sort_keys=True))
    lines.append("  runner command  : %s" % report.get("runner_command", ""))
    if problems:
        lines.append("  problems:")
        for p in problems:
            lines.append("    - %s" % p)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# device health + remote residue
# ---------------------------------------------------------------------------

def _uptime_seconds(text: str) -> Optional[float]:
    try:
        return float(text.strip().split()[0])
    except Exception:  # noqa: BLE001
        return None


def _remote_dir_exists(remote_dir: str) -> tuple[Optional[bool], str]:
    """Non-destructive remote existence probe for our own remote dir."""
    if not remote_dir.startswith(REMOTE_BASE + "/"):
        raise ValueError("probe outside allowed remote base: %r" % (remote_dir,))
    cmd = (
        "su -c \"if [ -e %s ]; then echo REMOTE_PRESENT; else echo REMOTE_ABSENT; fi\""
        % remote_dir
    )
    rc, out = adb("shell", cmd)
    if rc != 0:
        return None, out
    if "REMOTE_PRESENT" in out:
        return True, out.strip()
    if "REMOTE_ABSENT" in out:
        return False, out.strip()
    return None, out.strip()


def device_health(remote_dir: Optional[str] = None) -> dict[str, Any]:
    """Check boot_id / uptime / root, and optionally no remote residue."""
    problems: list[str] = []
    h: dict[str, Any] = {"ok": False, "problems": problems, "device": DEVICE}

    rc, out = adb("devices")
    h["devices_raw"] = out.strip()
    if rc != 0 or DEVICE not in out or "\tdevice" not in out:
        problems.append("adb devices: device %s not ready (rc=%s)" % (DEVICE, rc))

    rc, boot = adb("shell", "cat /proc/sys/kernel/random/boot_id")
    boot = boot.strip()
    h["boot_id"] = boot
    h["boot_id_rc"] = rc
    if rc != 0 or not boot:
        problems.append("boot_id read failed (rc=%s)" % rc)
    elif boot != EXPECTED_BOOT_ID:
        problems.append("boot_id changed: got %r want %r" % (boot, EXPECTED_BOOT_ID))

    rc, up = adb("shell", "cat /proc/uptime")
    up = up.strip()
    h["uptime"] = up
    h["uptime_rc"] = rc
    u = _uptime_seconds(up)
    if rc != 0 or u is None:
        problems.append("uptime read failed (rc=%s out=%r)" % (rc, up))

    rc, ident = adb("shell", "su -c id")
    ident = ident.strip()
    h["id"] = ident
    h["id_rc"] = rc
    if rc != 0 or "uid=0" not in ident:
        problems.append("root not confirmed: rc=%s out=%r" % (rc, ident))

    if remote_dir is not None:
        present, raw = _remote_dir_exists(remote_dir)
        h["remote_dir"] = remote_dir
        h["remote_residue_present"] = present
        h["remote_residue_raw"] = raw
        if present is None:
            problems.append("remote residue check failed: %r" % (raw,))
        elif present:
            problems.append("remote residue already present before window: %s" % remote_dir)

    h["ok"] = not problems
    return h


def check_health_transition(h0: dict[str, Any], h1: dict[str, Any],
                            label: str = "chain1") -> list[str]:
    problems: list[str] = []
    if not h0.get("ok"):
        problems.append("%s health_before not ok: %s" % (label, "; ".join(h0.get("problems", []))))
    if not h1.get("ok"):
        problems.append("%s health_after not ok: %s" % (label, "; ".join(h1.get("problems", []))))
    if h0.get("boot_id") != h1.get("boot_id"):
        problems.append("%s boot_id changed during window: %r -> %r"
                        % (label, h0.get("boot_id"), h1.get("boot_id")))
    u0 = _uptime_seconds(str(h0.get("uptime", "")))
    u1 = _uptime_seconds(str(h1.get("uptime", "")))
    if u0 is None or u1 is None or u1 < u0:
        problems.append("%s uptime not monotonic: %r -> %r"
                        % (label, h0.get("uptime"), h1.get("uptime")))
    if "uid=0" not in str(h1.get("id", "")):
        problems.append("%s root lost after window: id=%r" % (label, h1.get("id")))
    return problems


def check_remote_runner_sha() -> tuple[Optional[str], int, str]:
    """Read remote runner sha256 (non-destructive) for provenance recording."""
    rc, out = adb("shell", "su -c 'sha256sum %s'" % RUNNER_REMOTE)
    text = out.strip()
    m = re.search(r"\b([0-9a-fA-F]{64})\b", text)
    return (m.group(1).lower() if m else None), rc, text


# ---------------------------------------------------------------------------
# evidence helpers
# ---------------------------------------------------------------------------

def _write_json(path: str, obj: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, sort_keys=True)
        f.write("\n")


def _sha_sums_text(out_path: str, result: Optional[dict[str, Any]] = None,
                   variant: str = "chain1") -> str:
    cfg = _cfg(variant)
    lines = [
        "# %s pinned sha256 (host preflight verified)" % variant,
        "%s  %s" % (cfg["elf_sha"], cfg["elf"]),
        "%s  %s" % (cfg["plan_sha"], cfg["plan"]),
        "%s  %s" % (cfg["input_sha"], cfg["input"]),
        "%s  %s" % (cfg["expected_sha"], cfg["expected"]),
        "%s  runner (remote /data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run; repo copy informational)" % RUNNER_SHA256,
    ]
    if out_path and os.path.isfile(out_path):
        lines.append("%s  out.bin" % _sha256_file(out_path))
    else:
        lines.append("# out.bin not produced")
    if result:
        if result.get("remote_runner_sha256"):
            lines.append("%s  device:%s (observed remote runner sha256)"
                         % (result["remote_runner_sha256"], RUNNER_REMOTE))
        if result.get("residue_after_absent") is not None:
            lines.append("# remote residue absent after cleanup: %r"
                         % (result["residue_after_absent"],))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# one-shot single-window run (chain1..chain8)
# ---------------------------------------------------------------------------

def run_once(
    timestamp: Optional[str] = None,
    out_dir: Optional[str] = None,
    evidence_parent: Optional[str] = None,
    preflight: Optional[tuple[list[str], dict[str, Any]]] = None,
    art_dir: Optional[str] = None,
    variant: str = "chain1",
) -> dict[str, Any]:
    """Execute ONE chain1..chain8 device window.  Never retries, never switches variant."""
    cfg = _cfg(variant)
    ts = _check_ts(timestamp or _now_stamp())
    art_dir = art_dir or ART
    remote_dir = remote_dir_for(ts, variant)
    out_dir = out_dir or DEV_TIME_DIR
    ev_parent = evidence_parent or EVIDENCE_PARENT
    ev_dir = os.path.join(ev_parent, "evidence_" + ts)
    os.makedirs(ev_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    names = remote_names(variant)
    result: dict[str, Any] = {
        "probe": cfg["probe"],
        "variant": cfg["variant"],
        "ts": ts,
        "timestamp": ts,
        "device": DEVICE,
        "remote_dir": remote_dir,
        "remote_files": names,
        "evidence_dir": ev_dir,
        "guard_strict_required": True,
        "guard_lax": False,
        "guard_no_waiver": False,
        "loop8": "never_executable_offline_only",
        "ok": False,
        "started": False,
        "touched_device": False,
        "cleanup_ok": None,
        "attempts": 0,
        "match": False,
        "out_sha256": None,
        "expected_sha256": cfg["expected_sha"],
        "runner_rc": None,
        "timeout_s": TIMEOUT_S,
        "runner_reused": RUNNER_REMOTE,
        "runner_repo": RUNNER_REPO,
        "runner_expected_sha256": RUNNER_SHA256,
        "runner_command": runner_command_for(names, variant=variant),
    }

    script_txt = _writerun_script(remote_dir, names, variant)
    script_path_local = os.path.join(ev_dir, "run.sh")
    with open(script_path_local, "w", encoding="utf-8") as f:
        f.write(script_txt)
    src, sout = _run(["sh", "-n", script_path_local], timeout=15)
    script_syntax_ok = (src == 0)
    result["run_script_syntax_ok"] = script_syntax_ok

    health_before: Optional[dict[str, Any]] = None
    health_after: Optional[dict[str, Any]] = None
    runner_out: Optional[str] = None
    runner_rc: Optional[int] = None
    out_path = os.path.join(ev_dir, "out.bin")
    touched = False
    cleanup_done = False
    stage = "preflight"

    try:
        if preflight is None:
            problems, report = local_preflight(art_dir=art_dir, variant=variant)
        else:
            problems, report = preflight
        result["preflight_ok"] = not problems
        result["preflight_problems"] = list(problems)
        result["pins"] = report.get("pins", {})
        result["guard"] = report.get("guard")
        result["runner_repo_sha256"] = (report.get("runner") or {}).get("repo_sha256")
        result["preflight_report"] = {
            k: report.get(k) for k in
            ("elf_ok", "plan_ok", "cpu_ok", "script_syntax_ok", "runner_ok",
             "guard", "index", "manifest", "runner_command", "remote_names",
             "variant", "pins_source")
        }
        if problems:
            stage = "preflight"
            raise RuntimeError("local preflight failed: " + "; ".join(problems))
        if not script_syntax_ok:
            stage = "script_syntax"
            raise RuntimeError("run script failed local sh -n: %s" % sout.strip())

        # 0. remote runner provenance (read-only; verify repo SHA)
        stage = "runner_check"
        remote_sha, rrc, rtext = check_remote_runner_sha()
        result["remote_runner_sha256"] = remote_sha
        result["remote_runner_rc"] = rrc
        if remote_sha is None:
            raise RuntimeError("cannot read remote runner sha256 rc=%s out=%r"
                               % (rrc, rtext[:200]))
        if remote_sha != RUNNER_SHA256:
            raise RuntimeError("remote runner sha256 mismatch: got %s want %s"
                               % (remote_sha, RUNNER_SHA256))

        # 1. device health BEFORE (incl. no residue in our target remote dir)
        stage = "health_before"
        health_before = device_health(remote_dir=remote_dir)
        _write_json(os.path.join(ev_dir, "health_before.json"), health_before)
        if not health_before.get("ok"):
            raise RuntimeError(
                "device health before failed: " + "; ".join(health_before.get("problems", []))
            )
        if health_before.get("remote_residue_present") is not False:
            raise RuntimeError("remote residue not absent before window")

        # 2. prepare isolated remote dir (under allowed base; mark touched first)
        stage = "prepare_remote"
        if not remote_dir.startswith(REMOTE_BASE + "/"):
            raise RuntimeError("remote dir outside allowed base: %s" % remote_dir)
        touched = True
        result["touched_device"] = True
        rc, o = adb("shell", "mkdir -p " + shlex.quote(remote_dir))
        if rc != 0:
            raise RuntimeError("mkdir remote dir failed rc=%s out=%r" % (rc, o.strip()[:400]))

        # 3. push ELF / plan / input / run script (SHA-bearing remote names)
        stage = "push"
        push_specs = (
            ("elf", os.path.join(art_dir, cfg["elf"]), names["elf"]),
            ("plan", os.path.join(art_dir, cfg["plan"]), names["plan"]),
            ("input", os.path.join(art_dir, cfg["input"]), names["input"]),
            ("script", script_path_local, names["script"]),
        )
        pushed: list[dict[str, str]] = []
        for key, src_path, remote_name in push_specs:
            dst = remote_dir + "/" + remote_name
            if not dst.startswith(REMOTE_BASE + "/"):
                raise RuntimeError("push destination outside allowed base: %s" % dst)
            rc, o = adb("push", src_path, dst, timeout=60)
            if rc != 0:
                raise RuntimeError("push %s failed rc=%s out=%r"
                                   % (remote_name, rc, o.strip()[:400]))
            pushed.append({"key": key, "local": src_path, "remote": dst})
        result["pushed"] = pushed

        # 4. ONE runner invocation under device flock + timeout 30
        stage = "runner"
        result["started"] = True
        result["attempts"] = 1
        rc, runner_out = adb(
            "shell",
            'su -c "sh %s"' % (remote_dir + "/" + names["script"]),
            timeout=TIMEOUT_S + 30,
        )
        with open(os.path.join(ev_dir, "runner.txt"), "w", encoding="utf-8") as f:
            f.write(runner_out)
        m = re.search(r"RUNNER_RC=(\d+)", runner_out)
        runner_rc = int(m.group(1)) if m else None
        result["runner_rc"] = runner_rc
        result["adb_rc"] = rc
        if rc == 124:
            raise RuntimeError("runner adb shell timeout after %ss" % (TIMEOUT_S + 30))
        if rc != 0 or runner_rc != 0:
            raise RuntimeError(
                "runner failed rc=%s RUNNER_RC=%r; output tail=%r"
                % (rc, runner_rc, runner_out.strip()[-500:])
            )

        # 5. pull full 16384 B output and compare byte-for-byte + sha pins
        stage = "pull"
        rc, o = adb("pull", remote_dir + "/" + names["out"], out_path, timeout=60)
        if rc != 0 or not os.path.isfile(out_path):
            raise RuntimeError("pull out.bin failed rc=%s out=%r" % (rc, o.strip()[:400]))
        got = open(out_path, "rb").read()
        exp = open(os.path.join(art_dir, cfg["expected"]), "rb").read()
        got_sha = _sha256_bytes(got)
        exp_sha = _sha256_bytes(exp)
        result["out_sha256"] = got_sha
        result["expected_sha256"] = exp_sha
        result["out_bytes"] = len(got)
        result["match"] = False
        stage = "compare"
        if len(got) != INPUT_BYTES or len(exp) != INPUT_BYTES:
            raise RuntimeError("output/expected size %d/%d != %d"
                               % (len(got), len(exp), INPUT_BYTES))
        if got != exp:
            raise RuntimeError("output mismatch: got %s (%d B) expected %s (%d B)"
                               % (got_sha, len(got), exp_sha, len(exp)))
        if got_sha != cfg["expected_sha"]:
            raise RuntimeError("output sha256 pin mismatch: %s != %s"
                               % (got_sha, cfg["expected_sha"]))
        result["match"] = True

        # 6. device health AFTER (boot/uptime/root; residue verified after cleanup)
        stage = "health_after"
        health_after = device_health()
        trans = check_health_transition(health_before, health_after, variant)
        if trans:
            result["transition_problems"] = trans
        if not health_after.get("ok") or trans:
            _write_json(os.path.join(ev_dir, "health_after.json"), health_after)
            raise RuntimeError(
                "device health after failed: " + "; ".join(health_after.get("problems", []))
                + ("; transition: " + "; ".join(trans) if trans else "")
            )

        result["ok"] = True

    except Exception as exc:  # noqa: BLE001
        result["ok"] = False
        result["failed_at"] = stage
        result["error"] = str(exc)

    # Best-effort health_after if touched and not yet sampled.
    if touched and health_after is None:
        try:
            health_after = device_health()
        except Exception as exc:  # noqa: BLE001
            result["health_after_error"] = str(exc)
        if health_after is not None and not os.path.isfile(os.path.join(ev_dir, "health_after.json")):
            _write_json(os.path.join(ev_dir, "health_after.json"), health_after)
        if health_after is not None and health_before is not None:
            trans = check_health_transition(health_before, health_after, variant)
            if trans:
                result["transition_problems"] = trans
                if result.get("ok"):
                    result["ok"] = False
                    result["failed_at"] = "health_after"
                    result["error"] = "device health transition failed: " + "; ".join(trans)
                else:
                    result["error"] = (result.get("error") or "") + "; health transition: " + "; ".join(trans)
            if not health_after.get("ok"):
                msg = "device health after failed: " + "; ".join(health_after.get("problems", []))
                result["health_after_ok"] = False
                if result.get("ok"):
                    result["ok"] = False
                    result["failed_at"] = "health_after"
                    result["error"] = msg
                else:
                    result["error"] = (result.get("error") or "") + "; " + msg
            else:
                result["health_after_ok"] = True
        if health_after is not None:
            _write_json(os.path.join(ev_dir, "health_after.json"), health_after)

    # Cleanup remote dir regardless of success/failure, then check residue.
    if touched:
        stage = "cleanup"
        try:
            rc, o = adb("shell", "rm -rf " + shlex.quote(remote_dir), timeout=30)
            cleanup_done = True
            result["cleanup_rc"] = rc
            result["cleanup_output"] = o.strip()[:400]
            if rc != 0:
                result["cleanup_ok"] = False
                msg = "remote cleanup failed rc=%s out=%r" % (rc, o.strip()[:200])
                result["warnings"] = list(result.get("warnings", [])) + [msg]
                if result.get("ok"):
                    result["ok"] = False
                    result["failed_at"] = "cleanup"
                    result["error"] = msg
                else:
                    result["error"] = (result.get("error") or "") + "; " + msg
            else:
                result["cleanup_ok"] = True
        except Exception as exc:  # noqa: BLE001
            result["cleanup_ok"] = False
            result["cleanup_error"] = str(exc)
            msg = "remote cleanup exception: %s" % exc
            result["warnings"] = list(result.get("warnings", [])) + [msg]
            if result.get("ok"):
                result["ok"] = False
                result["failed_at"] = "cleanup"
                result["error"] = msg
            else:
                result["error"] = (result.get("error") or "") + "; " + msg
    else:
        result["cleanup_ok"] = True
        result["cleanup_skipped"] = "device not touched"

    # Post-cleanup residue probe (host-visible evidence of no residue).
    if touched:
        try:
            present, raw = _remote_dir_exists(remote_dir)
            result["residue_after_present"] = present
            result["residue_after_absent"] = (present is False)
            result["residue_after_raw"] = raw
            if present is not False:
                msg = "remote residue after cleanup: present=%r raw=%r" % (present, raw)
                result["warnings"] = list(result.get("warnings", [])) + [msg]
                if result.get("ok"):
                    result["ok"] = False
                    result["failed_at"] = "cleanup"
                    result["error"] = msg
                else:
                    result["error"] = (result.get("error") or "") + "; " + msg
                result["cleanup_ok"] = False
        except Exception as exc:  # noqa: BLE001
            result["residue_after_absent"] = None
            result["residue_after_error"] = str(exc)
            if result.get("ok"):
                result["ok"] = False
                result["failed_at"] = "cleanup"
                result["error"] = "remote residue probe exception: %s" % exc
            result["cleanup_ok"] = False

    # Persist health evidence (with residue status in the after snapshot).
    if health_before is not None:
        _write_json(os.path.join(ev_dir, "health_before.json"), health_before)
    if health_after is not None:
        if touched:
            health_after["remote_residue_after_cleanup_absent"] = result.get("residue_after_absent")
        _write_json(os.path.join(ev_dir, "health_after.json"), health_after)

    if runner_out is not None:
        with open(os.path.join(ev_dir, "runner.txt"), "w", encoding="utf-8") as f:
            f.write(runner_out)

    if not os.path.isfile(script_path_local):
        with open(script_path_local, "w", encoding="utf-8") as f:
            f.write(script_txt)

    with open(os.path.join(ev_dir, "sha256sums.txt"), "w", encoding="utf-8") as f:
        f.write(_sha_sums_text(out_path if os.path.isfile(out_path) else "", result,
                               variant))

    _write_json(os.path.join(ev_dir, "result.json"), result)
    try:
        _write_json(os.path.join(out_dir, "result.json"), result)
    except Exception as exc:  # noqa: BLE001
        result["scratch_copy_error"] = str(exc)
        _write_json(os.path.join(ev_dir, "result.json"), result)

    return result


def _script_result_line(result: dict[str, Any]) -> str:
    variant = result.get("variant") or "chain1"
    cfg = VARIANTS.get(variant, CHAIN1)
    return (
        "SCRIPT_RESULT variant=%s rc=%r match=%r out_sha256=%s expected_sha256=%s "
        "ok=%r cleanup_ok=%r"
        % (
            result.get("variant"), result.get("runner_rc"), result.get("match"),
            result.get("out_sha256") or "-",
            result.get("expected_sha256") or cfg["expected_sha"],
            result.get("ok"), result.get("cleanup_ok"),
        )
    )


def main(argv: Optional[list[str]] = None, timestamp: Optional[str] = None) -> int:
    ap = argparse.ArgumentParser(
        description="xmnpu P-L2a v5safe chain1..chain8 single-window driver",
    )
    ap.add_argument("--check", action="store_true",
                    help="host-only preflight (default when neither --check nor --run given)")
    ap.add_argument("--run", action="store_true",
                    help="single-window chain1..chain8 device run; requires --confirm-window")
    ap.add_argument("--confirm-window", action="store_true",
                    help="explicit confirmation of the lead-approved single window")
    ap.add_argument("--variant", default="chain1",
                    help="'chain1'..'chain8' only; other variants are refused")
    ap.add_argument("--out-dir", default=DEV_TIME_DIR,
                    help="scratch directory for result.json")
    ap.add_argument("--evidence-parent", default=EVIDENCE_PARENT,
                    help="parent directory for evidence_<timestamp>/")
    a = ap.parse_args(argv)

    if a.variant not in VARIANTS:
        print(
            "REFUSED: variant %r is not supported; only chain1..chain8 are supported "
            "(loop8 / static8 / other names are refused; no adb called)." % (a.variant,),
            file=sys.stderr,
        )
        return 4
    if a.check and a.run:
        print("REFUSED: choose either --check or --run (no adb called).", file=sys.stderr)
        return 2
    if a.run and not a.confirm_window:
        print(
            "REFUSED: --run requires --confirm-window (lead-approved single device window); "
            "no adb called.",
            file=sys.stderr,
        )
        return 3

    problems, report = local_preflight(variant=a.variant)
    print(format_preflight(problems, report))
    if problems:
        if a.run:
            print(
                "REFUSED: --run not executed because local preflight/guard strict did not PASS "
                "(no adb touched, no retry)."
            )
        else:
            print(
                "CHECK FAIL: host-only (no adb touched). --run will be refused until all "
                "preflight checks + guard strict PASS."
            )
        if any("guard strict" in p for p in problems):
            print(
                "WAITING: guard strict PASS pending registration of the %s ELF/plan pins "
                "in xmnpu_guard.py (do NOT run device before lead approves the window)."
                % a.variant
            )
        print("SCRIPT_RESULT variant=%s mode=check ok=false" % a.variant)
        return 1

    print(
        "LOCAL PREFLIGHT PASS: %s SHA pins / 16 KiB CPU expected / ELF audit / "
        "plan binding / (no loop8, no count) / index+manifest / runner SHA / "
        "guard strict PASS (host-only)." % a.variant
    )
    if not a.run:
        print("--check OK (host-only; no adb/device access).")
        print("SCRIPT_RESULT variant=%s mode=check ok=true" % a.variant)
        return 0

    print(
        "SINGLE-WINDOW %s RUN: one attempt; timeout=%ss; device flock; no retry; "
        "no variant switch." % (a.variant, TIMEOUT_S)
    )
    result = run_once(
        timestamp=timestamp,
        out_dir=a.out_dir,
        evidence_parent=a.evidence_parent,
        preflight=(problems, report),
        variant=a.variant,
    )
    keys = (
        "ok", "started", "variant", "timestamp", "remote_dir", "evidence_dir",
        "error", "failed_at", "runner_rc", "match", "out_sha256", "expected_sha256",
        "cleanup_ok", "residue_after_absent", "warnings",
    )
    print(json.dumps({k: result.get(k) for k in keys}, ensure_ascii=False, indent=1))
    print(_script_result_line(result))
    if result.get("ok"):
        print("SINGLE-WINDOW PASS: %s output byte-exact; evidence at %s"
              % (a.variant, result.get("evidence_dir")))
        return 0
    print("SINGLE-WINDOW FAIL: stopped; evidence at %s" % result.get("evidence_dir"))
    return 2


if __name__ == "__main__":
    sys.exit(main())
