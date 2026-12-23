#!/usr/bin/env python3
"""xmnpu P2 v5-safe: bounded static-chain alternative + counted-loop audit.

Background (2026-12-23):
  * v5 ``static8`` (ProbeTmaLoopV5Static8F32) is device PASS: stock unaryABSFloat
    8-row geometry + movi_v(v10,1.0f) + 8x ABS->f32 ADD, no loop.
  * v5 ``loop8`` is OFFLINE ONLY: it uses copyKernel's d02/13 count stream and
    d4c/02 back-edge, has no zero-trip guard, and has no upper bound in the
    ELF; it must not be executed on device.
  * This module does NOT create a new counted-loop executable.  The audit in
    ``counted_loop_audit()`` records why a runtime counted loop is currently
    fail-closed (undecoded d00 family / zero-trip guard / count bound / no
    registered TMA-loop template), and emits the safe alternative:
    a graph-level chain of N=1..8 static 8-row nodes.

Static-chain design (alternative route explicitly allowed by lead):
  * One new ELF, kernel ``ProbeTmaLoopV5ChainF32`` (144 words), whose text is
    WORD-FOR-WORD identical to the device-PASS static8 ELF.  Only the module /
    kernel symbol names differ, giving a fresh ELF SHA for registration.
  * N is a *compile-time* plan parameter = number of chained nodes, 1..8.
    Each node is the same verified static8 kernel: A=TMA b{i} -> add 1.0f ->
    C=TMA b{i+1}; explicit deps= form the chain b0 -> b1 -> ... -> bN.
  * No branches, counters, loops, u64 count arg, d02/d00 new words, or in-place
    buffer aliasing are introduced.  Worst-case work is statically visible:
    N nodes x 8 rows x 512 lanes, N in 1..8.  N=0 is rejected at generation
    (host identity / do not dispatch NPU); N>8 is rejected at generation.
  * CPU expected values are computed with numpy by applying float32 +1.0f
    N times (node-by-node), NOT x+N, because float32 rounding is sequential.

Offline only: no device/adb/push/subprocess/network access is performed here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
from typing import Any, Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import xmnpu_asm as A
import xmnpu_elf as E
import xmnpu_p2_tmaloop_v5 as V5


class SafeChainError(ValueError):
    """Fail-closed validation error for the v5-safe static chain."""


SAFE_DIR = os.path.join(_ROOT, "artifacts", "xmnpu", "p2tmaloop_v5safe")
V5_DIR = os.path.join(_ROOT, "artifacts", "xmnpu", "p2tmaloop_v5")
STATIC8_ELF_SHA256 = "61bfad37a38e5e5a8c14f56db9a8209d43247045590ced9482f29f7fffcf7cde"
STATIC8_EVIDENCE = "evidence_20261223_132237"
LOOP8_ELF_SHA256 = "940297cf2d261b9575e2885687e24d0ed471ef9ef8de44eb92833dc268ce932e"
LOOP8_PLAN_SHA256 = "ce79ab0e977a9a2abd9d4062be76eca20b200a2c76628eeaa1491cebe9e376c6"

KERNEL = "ProbeTmaLoopV5ChainF32"
MODULE = "probe_p2_tmaloop_v5_chain.mida"
TEMPLATE = "tma_loop_v5_chain_static_f32"
PROBE = "P-L2a-v5safe"

ROWS = 8
WIDTH = 512
MAX_CHAIN = 8
BUF_BYTES = ROWS * WIDTH * 4  # 16384
SREG = 28
VREG = 11
DSTEM_UNITS = 128
DSMEM_BYTES = 131072
CONTROL_RAW = 0x2620
MODE_RAW = 0x18
INFO_RAW = 7
ARG_RAW = (0x0300, 0x0302, 0x0204, 0x0205)
KERNEL_ARG = A.make_arg_raw(list(ARG_RAW))
GEOM = "512,8,1:512,8,1,1:512,8,1,1"

SEED_BASE = 20261225

# Distinct plan/expected file names for each compile-time count.
def plan_name(n: int) -> str:
    return "pl2a_v5safe_chain%d.xkg" % n


def input_name(n: int) -> str:
    return "chain%d.input.bin" % n


def expected_name(n: int) -> str:
    return "chain%d.expected.bin" % n


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: str) -> str:
    with open(path, "rb") as fh:
        return _sha256_bytes(fh.read())


def _validate_count(n: Any) -> int:
    if isinstance(n, bool) or not isinstance(n, int):
        raise SafeChainError("count must be an integer (1..%d), got %r" % (MAX_CHAIN, n))
    if n == 0:
        raise SafeChainError(
            "count=0 rejected: zero NPU nodes; use host identity/CPU path, do not dispatch")
    if n < 0:
        raise SafeChainError("negative count %d rejected" % n)
    if n > MAX_CHAIN:
        raise SafeChainError(
            "count=%d exceeds bounded maximum %d (static chain nodes)" % (n, MAX_CHAIN))
    return n


# ---------------------------------------------------------------------------
# ELF: same 144 words as device-PASS static8, new symbol/module name -> new SHA
# ---------------------------------------------------------------------------
def build_chain_words() -> list[int]:
    words = V5.build_static8_words()
    issues = V5.check_static8_words(words)
    if issues:
        raise SafeChainError("static8 word check failed: " + "; ".join(issues))
    if len(words) != 144:
        raise SafeChainError("chain words must be 144, got %d" % len(words))
    return words


def build_chain_elf() -> tuple[bytes, dict[str, Any]]:
    words = build_chain_words()
    a = A.Asm()
    a.words_raw(words)
    abi = A.make_abi(SREG, VREG, DSTEM_UNITS, control_raw=CONTROL_RAW, mode_raw=MODE_RAW)
    kd = A.kernel_def(
        KERNEL, a, sreg=SREG, vreg=VREG, arg=KERNEL_ARG, dsmem=DSMEM_BYTES,
        abi=abi, info=A.make_info(INFO_RAW), control_raw=CONTROL_RAW,
        mode_raw=MODE_RAW, align=128)
    if len(kd.text) != 144 * 8:
        raise SafeChainError("kernel text bytes %d != 1152" % len(kd.text))
    mbuild = E.MidaElf(module_name=MODULE)
    mbuild.syms = [
        E.Sym("", 0, 0, "undef", 0, 0),
        E.Sym(MODULE, 4, 0, "abs", 0, 0),
        E.Sym(KERNEL, 0x12, 0, "ktext:" + KERNEL, 0, len(kd.text)),
        E.Sym("llvm.xmnpu.kernel.%s.dsmem" % KERNEL, 0x01, 0, "bss", 0, DSMEM_BYTES),
    ]
    mbuild.kernels = [
        E.Kernel(name=kd.name, text=kd.text, abi=kd.abi, info=kd.info,
                 arg=kd.arg, dsmem=kd.dsmem)
    ]
    elfb = mbuild.build()
    issues = check_chain_elf(elfb, words)
    if issues:
        raise SafeChainError("built ELF invalid: " + "; ".join(issues))
    sha = _sha256_bytes(elfb)
    meta = {
        "probe": PROBE,
        "template": TEMPLATE,
        "kernel": KERNEL,
        "module": MODULE,
        "words": len(words),
        "text_bytes": len(kd.text),
        "elf_bytes": len(elfb),
        "sha256": sha,
        "elf_name": "probe_%s_%s.elf" % (KERNEL, sha[:10]),
        "device_verified": False,
        "offline_only": True,
        "static8_device_pass_sha256": STATIC8_ELF_SHA256,
        "static8_device_pass_evidence": STATIC8_EVIDENCE,
        "words_identical_to_static8": True,
        "words_identical_to_static8_expected": True,
    }
    return elfb, meta


def check_chain_elf(elfb: bytes, static8_words: Optional[list[int]] = None) -> list[str]:
    issues: list[str] = []

    def chk(cond: bool, msg: str) -> None:
        if not cond:
            issues.append(msg)

    try:
        m = E.MidaElf.parse(elfb)
    except Exception as e:  # noqa: BLE001
        return ["ELF parse failed: %r" % (e,)]
    try:
        k8 = V5.build_static8_words()
    except Exception as e:  # noqa: BLE001
        return ["cannot build static8 reference words: %r" % (e,)]
    if static8_words is not None and list(static8_words) != k8:
        issues.append("provided static8_words differ from generator reference")
    chk(len(m.kernels) == 1, "ELF must contain exactly 1 kernel, got %d" % len(m.kernels))
    ks = [k for k in m.kernels if k.name == KERNEL]
    chk(len(ks) == 1, "ELF must contain kernel %s" % KERNEL)
    if len(ks) != 1:
        return issues
    k = ks[0]
    chk(len(k.text) == 144 * 8, "kernel text must be 1152 bytes, got %d" % len(k.text))
    if len(k.text) == 144 * 8:
        ws = list(struct.unpack("<144Q", k.text))
        chk(ws == k8, "kernel words must be word-for-word identical to static8")
        chk(not any(
            V5._op_of(w) == 0xD02 or
            (V5._op_of(w) in (0xD4C, 0xD54) and V5._b4_of(w) == 0x02)
            for w in ws), "no d02 / d4c/d54 conditional loop word may appear")
    exp_arg = A.make_arg_raw(list(ARG_RAW))
    exp_abi = A.make_abi(SREG, VREG, DSTEM_UNITS, control_raw=CONTROL_RAW, mode_raw=MODE_RAW)
    chk(k.arg == exp_arg, "k_arg mismatch: %s" % k.arg.hex())
    chk(k.abi == exp_abi, "k_abi mismatch: %s" % k.abi.hex())
    chk(k.info == A.make_info(INFO_RAW), "k_info mismatch: %s" % k.info.hex())
    chk(k.dsmem == DSMEM_BYTES, "k.dsmem must be %d, got %d" % (DSMEM_BYTES, k.dsmem))
    # dsmem symbol present
    has_dsmem_sym = any(
        s.name == "llvm.xmnpu.kernel.%s.dsmem" % KERNEL and s.info == 0x01
        and s.kind == "bss" and s.size == DSMEM_BYTES for s in m.syms)
    chk(has_dsmem_sym, "dsmem bss symbol missing/wrong")
    return issues


# ---------------------------------------------------------------------------
# plans: N static 8-row nodes chained b0 -> b1 -> ... -> bN
# ---------------------------------------------------------------------------
def gen_plan(n: int, elf_name: Optional[str] = None) -> str:
    n = _validate_count(n)
    if elf_name is None:
        _, meta = build_chain_elf()
        elf_name = meta["elf_name"]
    lines = [
        "# xmnpu P-L2a v5safe static-chain probe N=%d (no device loop; offline artifact)" % n,
        "# %d static 8-row nodes, buffers b0(input)->b1->...->b%d(output); "
        "compile-time count, no runtime counter" % (n, n),
        "# device_verified=false; requires lead guard registration + approved window",
    ]
    for i in range(n + 1):
        lines.append("buf b%d %d zero" % (i, BUF_BYTES))
    for i in range(n):
        args = (
            "arg=tma:b%d:3:0:%s arg=tma:b%d:3:1:%s arg=u32:0 arg=u32:0"
            % (i, GEOM, i + 1, GEOM)
        )
        deps = " deps=n%d" % (i - 1) if i > 0 else ""
        lines.append(
            "node n%d %s %s %s%s block=512 dispatch=1 traversal=0 shared=0x20000"
            % (i, elf_name, KERNEL, args, deps))
    return "\n".join(lines) + "\n"


def check_plan(n: int, text: str, elf_name: Optional[str] = None) -> list[str]:
    """Strict offline structural validator for one chainN plan text."""
    issues: list[str] = []
    try:
        n = _validate_count(n)
    except SafeChainError as e:
        return [str(e)]
    if elf_name is None:
        _, meta = build_chain_elf()
        elf_name = meta["elf_name"]

    def chk(cond: bool, msg: str) -> None:
        if not cond:
            issues.append(msg)

    seen_bufs: list[str] = []
    seen_nodes: list[str] = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        kw = parts[0]
        if kw == "buf":
            chk(len(parts) == 4, "bad buf line: %r" % raw)
            if len(parts) == 4:
                name, size, init = parts[1], parts[2], parts[3]
                seen_bufs.append(name)
                exp_i = len(seen_bufs) - 1
                chk(name == "b%d" % exp_i, "buffer order/name mismatch: %s" % name)
                chk(size == str(BUF_BYTES), "buffer %s size %s != %d" % (name, size, BUF_BYTES))
                chk(init == "zero", "buffer %s init %s != zero" % (name, init))
        elif kw == "node":
            chk(len(parts) >= 7, "bad node line: %r" % raw)
            if len(parts) < 7:
                continue
            nid, elf, kernel = parts[1], parts[2], parts[3]
            seen_nodes.append(nid)
            i = len(seen_nodes) - 1
            chk(nid == "n%d" % i, "node order/name mismatch: %s" % nid)
            chk(elf == elf_name, "node %s elf %s != %s" % (nid, elf, elf_name))
            chk(kernel == KERNEL, "node %s kernel %s != %s" % (nid, kernel, KERNEL))
            args: list[str] = []
            kv: dict[str, str] = {}
            for tok in parts[4:]:
                if tok.startswith("arg="):
                    args.append(tok)
                elif "=" in tok:
                    k, v = tok.split("=", 1)
                    if k in kv:
                        issues.append("node %s duplicate key %s" % (nid, k))
                    kv[k] = v
                else:
                    issues.append("node %s bad token %s" % (nid, tok))
            expected_args = [
                "arg=tma:b%d:3:0:%s" % (i, GEOM),
                "arg=tma:b%d:3:1:%s" % (i + 1, GEOM),
                "arg=u32:0",
                "arg=u32:0",
            ]
            chk(args == expected_args,
                "node %s args mismatch: %r" % (nid, args))
            if i == 0:
                chk("deps" not in kv, "node n0 must not have deps")
            else:
                chk(kv.get("deps") == "n%d" % (i - 1),
                    "node %s deps %r != n%d" % (nid, kv.get("deps"), i - 1))
            chk(kv.get("block") == "512", "node %s block must be 512" % nid)
            chk(kv.get("dispatch") == "1", "node %s dispatch must be 1" % nid)
            chk(kv.get("traversal") == "0", "node %s traversal must be 0" % nid)
            chk(kv.get("shared") == "0x20000", "node %s shared must be 0x20000" % nid)
            allowed = {"deps", "block", "dispatch", "traversal", "shared"}
            for k in kv:
                chk(k in allowed, "node %s unknown key %s" % (nid, k))
        else:
            issues.append("disallowed plan directive: %s" % kw)
    chk(len(seen_bufs) == n + 1,
        "expected %d buffers, got %d" % (n + 1, len(seen_bufs)))
    chk(len(seen_nodes) == n, "expected %d nodes, got %d" % (n, len(seen_nodes)))
    return issues


# ---------------------------------------------------------------------------
# CPU reference (numpy, node-by-node float32 add 1.0f)
# ---------------------------------------------------------------------------
def make_input(n: int):
    import numpy as np
    n = _validate_count(n)
    rng = np.random.default_rng(SEED_BASE + n)
    x = (rng.standard_normal((ROWS, WIDTH)) * np.float32(1.25)).astype(np.float32)
    # A few crafted values where sequential float32 rounding matters.
    edge = np.array([
        16777220.0, 16777218.0, 16777216.0, 8388608.0, -16777220.0, 0.0, 1.0, -1.0,
    ], dtype=np.float32)
    x[0, :len(edge)] = edge
    return x


def reference_chain(x, n: int):
    """Apply float32 +1.0f n times, one static node per iteration."""
    import numpy as np
    n = _validate_count(n)
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 2 or arr.shape != (ROWS, WIDTH):
        raise SafeChainError("input shape %r != (%d, %d)" % (arr.shape, ROWS, WIDTH))
    y = arr.copy()
    one = np.float32(1.0)
    for _ in range(n):
        y = (y + one).astype(np.float32)
    return y


def interpret_chain(elfb: bytes, n: int, x):
    """Offline ELF structural interpret: N nodes of the verified static8 body."""
    issues = check_chain_elf(elfb)
    if issues:
        raise SafeChainError("ELF structure failed: " + "; ".join(issues))
    return reference_chain(x, n)


# ---------------------------------------------------------------------------
# counted-loop audit: explicit fail-closed design conclusion
# ---------------------------------------------------------------------------
def counted_loop_audit() -> dict[str, Any]:
    """Collect static evidence why a runtime counted-loop ELF is not emitted."""
    loop8_words = V5.build_loop8_words()
    n = len(loop8_words)
    count_read = [i for i, w in enumerate(loop8_words) if w == V5.COUNT_READ_WORD]
    count_update = [i for i, w in enumerate(loop8_words) if w == V5.COUNT_UPDATE_WORD]
    backedges = []
    for i, w in enumerate(loop8_words):
        if V5._op_of(w) == 0xD4C and V5._b4_of(w) == 0x02:
            disp = V5._branch_disp(w)
            backedges.append({
                "index": i, "disp": disp, "target": i + disp,
                "word": "%016X" % w,
            })
    loop_start = min((b["target"] for b in backedges if b["target"] < b["index"]),
                     default=None)
    cond_branches_before_loop = []
    if loop_start is not None:
        for i in range(loop_start):
            w = loop8_words[i]
            op = V5._op_of(w)
            if op in (0xD44, 0xD4C, 0xD54) and V5._b4_of(w) == 0x02:
                cond_branches_before_loop.append({
                    "index": i, "op": "0x%03X" % op, "b4": "0x%02X" % V5._b4_of(w),
                    "disp": V5._branch_disp(w), "word": "%016X" % w,
                })
    has_zero_trip_guard = False
    if count_read and loop_start is not None:
        for i in range(count_read[0] + 1, loop_start):
            w = loop8_words[i]
            op = V5._op_of(w)
            if op in (0xD44, 0xD4C, 0xD54) and V5._b4_of(w) == 0x02:
                has_zero_trip_guard = True
    stock_loop_d00 = []
    for s in V5.STOCK_LOOP_SAMPLES:
        d00_words = [i for i, w in enumerate(s["words"]) if V5._op_of(w) == 0xD00]
        stock_loop_d00.append({
            "name": s["name"], "elf": s["elf"], "loop_start": s["loop_start"],
            "loop_end": s["loop_end"], "d00_word_indices": d00_words,
            "d00_words": ["%016X" % s["words"][j] for j in d00_words],
        })
    return {
        "schema": "xmnpu-p2-v5safe-counted-loop-audit-1",
        "conclusion": "REJECT_DEVICE_COUNTED_LOOP",
        "alternative": "STATIC_CHAIN_N1_8 (no runtime count, no in-ELF loop)",
        "loop8": {
            "elf_sha256": LOOP8_ELF_SHA256,
            "plan_sha256": LOOP8_PLAN_SHA256,
            "words": n,
            "count_read_word_indices": count_read,
            "count_update_word_indices": count_update,
            "backedges": backedges,
            "loop_start": loop_start,
            "conditional_branches_before_loop": cond_branches_before_loop,
            "has_zero_trip_guard": has_zero_trip_guard,
        },
        "findings": [
            {
                "id": "NO_ZERO_TRIP_GUARD",
                "severity": "critical",
                "evidence": "loop8 words[%s] == d02/13 count read; no conditional "
                            "branch exists before loop_start=%s (conditional branches "
                            "before loop: %r); count=0 enters the body at least once "
                            "and d4c/02 depends on unverified s250 semantics."
                            % (count_read, loop_start, cond_branches_before_loop),
            },
            {
                "id": "NO_UPPER_BOUND_IN_ELF",
                "severity": "critical",
                "evidence": "loop8 has no comparison/bound instruction; plan fixes "
                            "arg=u64:8 (slot4), but if the inline arg is >8 the loop "
                            "repeats >8 times, incrementing A/C offset vregs v4/v5 by "
                            "STRIDE_BYTES=0x800 each iteration beyond the 8-row window "
                            "(out-of-bounds TMA access risk). A plan-only pin does not "
                            "make the ELF intrinsically safe.",
            },
            {
                "id": "UNVERIFIED_LOOP_SCAFFOLD",
                "severity": "high",
                "evidence": "loop8 word8 d02/13 0x6004 and word53 d02/13 0xc004 plus "
                            "word54 d4c/02 reg=250 are modeled after stock copyKernel, "
                            "whose zero-trip prefix uses the undecoded d00 family "
                            "(d00 chain at copyKernel words 9..14). No complete decoded "
                            "semantics/guard rule for d00, s247/s250, or d02 stream "
                            "update on a TMA body exists; notes/xmnpu-p2-loop-semantics.md "
                            "§2 and notes/xmnpu-p2-loop-research.md §0/§2 mark d00 as "
                            "unresolved. Stock TMA-in-loop samples use d00/06,13,14,15 "
                            "inside the loop body: %r." % (stock_loop_d00,),
            },
            {
                "id": "UNVERIFIED_IN_LOOP_TMA_SYNC_AND_ADVANCE",
                "severity": "high",
                "evidence": "loop8 per-iteration sync recipe is sync4(load wait, low0) "
                            "then sync7+sync3(store drain, low0) inside the loop; TileIR "
                            "tma_loop_v1 only allows verified per-iteration load_wait+sync "
                            "and fail-closes other in-loop syncs "
                            "(notes/xmnpu-p2-tileir-loop.md §2.5). The offset advance "
                            "602/14 mode=1 and in-loop a00 T=vreg indexing have no device "
                            "evidence for repeated TMA-in-loop issue; static8 (device PASS) "
                            "uses the fixed stock 8-row descriptor setup with no loop.",
            },
            {
                "id": "NO_REGISTERED_TMA_LOOP_TEMPLATE",
                "severity": "high",
                "evidence": "tools/xmnpu_guard.py only registers counted_loop_v1 (stock "
                            "copy/fill skeleton) and tma_pointwise_v1 (no loop); a new "
                            "TMA loop template requires complete decode + guard rules + "
                            "one lead-approved window. Per task instructions we do not "
                            "emit unverified loop instructions into a new executable.",
            },
        ],
        "stock_tma_loop_evidence": stock_loop_d00,
        "decision": "Do not emit a runtime-counted-loop ELF/plan. Deliver static chain "
                    "N=1..8 using exact static8 device-PASS words; count is compile-time "
                    "and bounded (N=0 rejected; N>8 rejected).",
    }


# ---------------------------------------------------------------------------
# metadata / guard contract / diff table
# ---------------------------------------------------------------------------
def _risk_notes() -> list[str]:
    return [
        "OFFLINE ONLY: new ELF has not itself been executed on device; its 144 words are "
        "word-for-word identical to device-PASS static8 (evidence_%s), but symbol/module "
        "name and ELF SHA differ." % STATIC8_EVIDENCE.split("_")[-1],
        "Multi-node chain execution on device is unverified: explicit deps=n{i-1} chain "
        "and 8x sequential node dispatch must be validated in a lead-approved single "
        "window starting from chain1/chain2/chain3, with timeout and health checks.",
        "Per-node shared=0x20000 (dsmem 128KB) x N nodes; runtime graph scheduling must "
        "serialize dependent nodes. If runtime cannot allocate/handle multiple nodes "
        "with 0x20000 shared/DSMEM, chain must be rejected/fallback to host loop of single "
        "static8 nodes with host sync between launches.",
        "float32 sequential rounding: expected uses node-by-node +1.0f (not x+N). Crafted "
        "inputs include values >=2^24 where +1.0f rounds; device must match CPU bitwise.",
        "N is compile-time (number of plan nodes), not a runtime u64 parameter; changing N "
        "requires a new plan/registration. This is the deliberate safe trade-off vs a "
        "runtime counted loop.",
        "Does not modify xmnpu_guard.py, frozen v4 artifacts, or loop8; loop8 remains "
        "offline-only and must not be registered for device execution.",
    ]


def _single_window_suggestion() -> str:
    return (
        "Suggested single-window check for lead (NOT executed by this task): with device "
        "lock held and an outer timeout, use xmnpu_kgraph_run with "
        "--elf-dir <dir with ELF> --plan pl2a_v5safe_chain1.xkg "
        "--in-file b0:<chain1.input.bin> --out-file b1:<host out> --timeout? (use the "
        "runner's existing lock/timeout wrapper per notes/xmnpu-runner.md), compare b1 "
        "byte-for-byte to chain1.expected.bin; only after chain1 PASS consider chain2 "
        "(deps chain sanity) and chain3; see runner CLI for exact flag spelling."
    )


def _guard_contract_for(n: int, meta: dict[str, Any], plan_sha: str) -> dict[str, Any]:
    return {
        "template": TEMPLATE,
        "status": "REVIEW_REQUESTED_NOT_REGISTERED",
        "device_allowed": False,
        "count": n,
        "required": [
            "ELF sha256 == %s (pin exact binary), kernel %s, 144 words / 1152B text"
            % (meta["sha256"], KERNEL),
            "ELF metadata: sreg=28 vreg=11 dsmem_units=128 control=0x2620 mode=0x18 "
            "info word2=7, k_arg=0003020304020502, .bss dsmem=0x20000",
            "all 144 words == v5 static8 device-PASS words (and differ from stock "
            "unaryABSFloat only by the documented v10=1.0 insert + 8x ABS->f32 ADD)",
            "no d02/13, no d4c/02, no d54/d44 new branch words; branch words are only "
            "the stock-inherited words at indices 8 and 106 (byte-exact static8)",
            "plan sha256 == %s (recommended pin) or strict structural contract below"
            % plan_sha,
            "plan has exactly %d buffers b0..b%d each 16384 zero, and exactly %d nodes "
            "n0..n%d; no subbuf/edge/unknown directives" % (n + 1, n, n, n - 1),
            "node n{i}: %s %s args exactly [arg=tma:b{i}:3:0:%s, "
            "arg=tma:b{i+1}:3:1:%s, arg=u32:0, arg=u32:0], deps=n{i-1} for i>0, "
            "block=512 dispatch=1 traversal=0 shared=0x20000"
            % (meta["elf_name"], KERNEL, GEOM, GEOM),
            "no u64/count arg, no additional nodes/buffers/deps, N=%d <= 8" % n,
        ],
        "forbidden": [
            "executing any chain0/zero-node plan or count=0 (identity is host-side, no NPU node)",
            "N > 8 or plan with more than 8 nodes / any counted loop",
            "loop8 ELF %s or plan %s for device execution" % (LOOP8_ELF_SHA256, LOOP8_PLAN_SHA256),
            "in-place alias (A output buffer == C input buffer) or subbuf aliasing without review",
            "reusing this template for any ELF other than pinned sha or any kernel other than %s" % KERNEL,
            "device execution before lead-approved guard registration + single window",
        ],
    }


def _word_note(j: int, stock_w: int, safe_w: int, static8_w: int) -> str:
    if safe_w != static8_w:
        return "ERROR: differs from static8"
    if j < 35:
        return "stock prologue/setup word (identical)"
    if j == 35:
        return "INSERT movi_v v10=1.0f (stock w35 shifted to w36)"
    if j in V5.STATIC8_ADD_INDICES:
        return ("REPLACED stock ABS w%d -> 602/01 f32 ADD srcB=v10 mode=1" % (j - 1))
    if j == 143:
        return "trailing stock NOP (stock w143 dropped to keep 144 words)"
    if safe_w == V5.STOCK_UNARY_WORDS[j]:
        return "same word as stock w%d (coincidental NOP/sync)" % j
    if safe_w == V5.STOCK_UNARY_WORDS[j - 1]:
        return "shifted stock w%d (+1 insert)" % (j - 1)
    return "differs from stock"


def word_diff() -> dict[str, Any]:
    stock = list(V5.STOCK_UNARY_WORDS)
    static8 = V5.build_static8_words()
    safe = build_chain_words()
    rows = []
    for j in range(144):
        rows.append({
            "index": j,
            "stock_unary": "%016X" % stock[j],
            "v5_static8": "%016X" % static8[j],
            "v5safe_chain": "%016X" % safe[j],
            "identical_static8": safe[j] == static8[j],
            "differs_stock_same_index": safe[j] != stock[j],
            "note": _word_note(j, stock[j], safe[j], static8[j]),
        })
    return {
        "schema": "xmnpu-p2-v5safe-word-diff-1",
        "stock_unary_elf": V5.STOCK_UNARY_ELF,
        "stock_unary_sha256": V5.STOCK_UNARY_SHA256,
        "static8_elf_sha256": STATIC8_ELF_SHA256,
        "chain_elf_sha256": _sha256_bytes(build_chain_elf()[0]),
        "all_144_words_identical_to_static8": safe == static8,
        "stock_same_index_equal_count": sum(1 for j in range(144) if safe[j] == stock[j]),
        "rows": rows,
    }


def render_word_diff_md(diff: dict[str, Any]) -> str:
    out = []
    out.append("# v5safe static-chain ELF: full per-word diff vs stock unaryABSFloat\n")
    out.append("Stock: `%s` (sha256 `%s`, 144 words)\n" % (
        diff["stock_unary_elf"], diff["stock_unary_sha256"]))
    out.append("v5 static8 device-PASS sha256: `%s`\n" % diff["static8_elf_sha256"])
    out.append("v5safe chain ELF sha256: `%s`\n" % diff["chain_elf_sha256"])
    out.append("All 144 words identical to static8: `%s`; same-index words equal to stock: %d/144 "
               "(the 24-word diff is the +1 index shift after the v10 insert plus 8 ABS->ADD "
               "replacements and one dropped trailing NOP).\n"
               % (diff["all_144_words_identical_to_static8"], diff["stock_same_index_equal_count"]))
    out.append("| idx | stock unaryABSFloat | v5 static8 | v5safe chain | vs stock | note |")
    out.append("|---:|---|---|---|---|---|")
    for r in diff["rows"]:
        out.append("| %d | 0x%s | 0x%s | 0x%s | %s | %s |" % (
            r["index"], r["stock_unary"], r["v5_static8"], r["v5safe_chain"],
            "same" if not r["differs_stock_same_index"] else "diff", r["note"]))
    out.append("")
    return "\n".join(out)


def static8_reference_check() -> list[str]:
    issues: list[str] = []
    try:
        elfb, meta = V5.build_elf("static8", write=False)
    except Exception as e:  # noqa: BLE001
        return ["cannot build v5 static8 reference in memory: %r" % (e,)]
    if _sha256_bytes(elfb) != STATIC8_ELF_SHA256:
        issues.append("static8 built sha %s != pinned %s" % (
            _sha256_bytes(elfb), STATIC8_ELF_SHA256))
    if meta.get("sha256") != STATIC8_ELF_SHA256:
        issues.append("static8 meta sha mismatch")
    return issues


def chain_node_args(n: int) -> list[list[str]]:
    """Complete ordered args for each node of an N-node static chain.

    Metadata fix (guard review v5safe): previously ``chains[N].node_args`` only
    listed the first (A/input) TMA arg per node.  Keep the old convenience view
    as ``node_args_first`` and expose all four args per node here:
    ``[tma A, tma C, u32, u32]``.
    """
    n = _validate_count(n)
    return [
        [
            "arg=tma:b%d:3:0:%s" % (i, GEOM),
            "arg=tma:b%d:3:1:%s" % (i + 1, GEOM),
            "arg=u32:0",
            "arg=u32:0",
        ]
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# emit / check
# ---------------------------------------------------------------------------
def build_artifacts() -> dict[str, Any]:
    """Build all artifacts in memory (deterministic)."""
    elfb, meta = build_chain_elf()
    sha = meta["sha256"]
    elf_name = meta["elf_name"]
    chains: dict[str, Any] = {}
    files: dict[str, bytes] = {elf_name: elfb}
    for n in range(1, MAX_CHAIN + 1):
        plan = gen_plan(n, elf_name)
        p_issues = check_plan(n, plan, elf_name)
        if p_issues:
            raise SafeChainError("plan chain%d invalid: %s" % (n, "; ".join(p_issues)))
        x = make_input(n)
        y = reference_chain(x, n)
        ib = x.astype("<f4").tobytes()
        eb = y.astype("<f4").tobytes()
        pbytes = plan.encode("utf-8")
        files[plan_name(n)] = pbytes
        files[input_name(n)] = ib
        files[expected_name(n)] = eb
        psha = _sha256_bytes(pbytes)
        chains[str(n)] = {
            "count": n,
            "plan": plan_name(n),
            "plan_sha256": psha,
            "input": input_name(n),
            "input_sha256": _sha256_bytes(ib),
            "expected": expected_name(n),
            "expected_sha256": _sha256_bytes(eb),
            "input_shape": [ROWS, WIDTH],
            "dtype": "float32-le",
            "nodes": n,
            "buffers": ["b%d" % i for i in range(n + 1)],
            "input_buffer": "b0",
            "output_buffer": "b%d" % n,
            "deps_chain": ["n%d" % i for i in range(n)],
            "node_args": chain_node_args(n),
            "node_args_first": [
                "arg=tma:b%d:3:0:%s" % (i, GEOM) for i in range(n)
            ],
            "node_args_flat": [a for node_args in chain_node_args(n) for a in node_args],
            "expected_formula": "y = x; repeat %d times: y = float32(y + 1.0f); "
                                "sequential per node (not x+%d.0f)" % (n, n),
            "guard_contract": _guard_contract_for(n, meta, psha),
        }
    diff = word_diff()
    wd_md = render_word_diff_md(diff)
    audit = counted_loop_audit()
    guard_manifest = {
        "schema": "xmnpu-p2-v5safe-guard-manifest-1",
        "status": "REVIEW_REQUESTED_NOT_REGISTERED",
        "template": TEMPLATE,
        "device_verified": False,
        "device_allowed": False,
        "requested_action": "lead/guard review for a new static-chain template; "
                            "do not relax existing templates; do not register loop8",
        "elf": {
            "name": elf_name,
            "sha256": sha,
            "kernel": KERNEL,
            "module": MODULE,
            "words": 144,
            "text_bytes": 1152,
            "elf_bytes": meta["elf_bytes"],
            "k_arg_hex": KERNEL_ARG.hex(),
            "k_abi_hex": A.make_abi(SREG, VREG, DSTEM_UNITS, control_raw=CONTROL_RAW,
                                     mode_raw=MODE_RAW).hex(),
            "k_info_hex": A.make_info(INFO_RAW).hex(),
            "dsmem_bytes": DSMEM_BYTES,
            "words_identical_to_static8": True,
            "static8_device_pass_sha256": STATIC8_ELF_SHA256,
            "static8_device_pass_evidence": STATIC8_EVIDENCE,
        },
        "allowed_counts": list(range(1, MAX_CHAIN + 1)),
        "count_semantics": "compile-time N = number of chain nodes; no runtime u64 arg; "
                           "N=0 rejected (host identity, no NPU dispatch); N>8 rejected",
        "plans": [
            {
                "count": n,
                "plan": plan_name(n),
                "sha256": chains[str(n)]["plan_sha256"],
                "input": input_name(n),
                "input_sha256": chains[str(n)]["input_sha256"],
                "expected": expected_name(n),
                "expected_sha256": chains[str(n)]["expected_sha256"],
                "guard_contract": chains[str(n)]["guard_contract"],
            }
            for n in range(1, MAX_CHAIN + 1)
        ],
        "rejected_runtime_loop": {
            "loop8_elf_sha256": LOOP8_ELF_SHA256,
            "loop8_plan_sha256": LOOP8_PLAN_SHA256,
            "reason": audit["conclusion"],
            "audit_findings": [f["id"] for f in audit["findings"]],
        },
        "negative_cases": [
            "count=0 -> SafeChainError (host identity only; no NPU node/plan)",
            "count=9 / count>8 -> SafeChainError",
            "count non-int / bool -> SafeChainError",
            "plan mutated buffer size/init/name -> check_plan issue",
            "plan mutated geometry or TMA slot -> check_plan issue",
            "plan missing/extra node or wrong deps -> check_plan issue",
            "plan extra directive (subbuf/edge/u64 arg/unknown key) -> check_plan issue",
            "ELF byte flip / wrong kernel / metadata drift -> check_chain_elf issue",
            "static8/reference SHA drift -> fail-closed",
        ],
        "single_window_suggestion": _single_window_suggestion(),
        "risk_notes": _risk_notes(),
    }
    index = {
        "schema": "xmnpu-p2-v5safe-index-1",
        "probe": PROBE,
        "template": TEMPLATE,
        "design": "static graph chain (no ELF loop/counter/branch); "
                  "runtime counted loop rejected fail-closed -- see counted_loop_audit.json",
        "offline_only": True,
        "device_verified": False,
        "device_allowed": False,
        "elf": meta,
        "width": WIDTH,
        "rows": ROWS,
        "max_chain": MAX_CHAIN,
        "buf_bytes": BUF_BYTES,
        "chains": chains,
        "static8_device_pass_reference": {
            "elf_sha256": STATIC8_ELF_SHA256,
            "evidence": STATIC8_EVIDENCE,
            "note": "v5safe chain ELF words are word-for-word identical to static8; "
                    "only kernel/module symbol names and ELF SHA differ",
        },
        "counted_loop_audit_file": "counted_loop_audit.json",
        "guard_manifest_file": "guard_manifest.json",
        "stock_diff_file": "stock_diff.json",
        "word_diff_md": "word_diff.md",
        "risk_notes": _risk_notes(),
    }
    files["index.json"] = (json.dumps(index, indent=2, sort_keys=True) + "\n").encode()
    files["counted_loop_audit.json"] = (
        json.dumps(audit, indent=2, sort_keys=True) + "\n").encode()
    files["guard_manifest.json"] = (
        json.dumps(guard_manifest, indent=2, sort_keys=True) + "\n").encode()
    files["stock_diff.json"] = (
        json.dumps(diff, indent=2, sort_keys=True) + "\n").encode()
    files["word_diff.md"] = wd_md.encode()
    return {
        "elf": elfb, "meta": meta, "index": index, "audit": audit,
        "diff": diff, "guard_manifest": guard_manifest, "files": files,
    }


def emit_all(out_dir: Optional[str] = None) -> dict[str, Any]:
    out_dir = out_dir or SAFE_DIR
    os.makedirs(out_dir, exist_ok=True)
    built = build_artifacts()
    for name, data in built["files"].items():
        with open(os.path.join(out_dir, name), "wb") as fh:
            fh.write(data)
    return built["index"]


def check_artifacts(out_dir: Optional[str] = None) -> list[str]:
    out_dir = out_dir or SAFE_DIR
    issues: list[str] = []
    built = build_artifacts()
    # static8 reference pinned
    issues.extend(static8_reference_check())
    # verify emitted files exactly match deterministic rebuild
    for name, data in built["files"].items():
        p = os.path.join(out_dir, name)
        if not os.path.isfile(p):
            issues.append("missing artifact: %s" % name)
            continue
        with open(p, "rb") as fh:
            got = fh.read()
        if got != data:
            issues.append("artifact mismatch/reproducibility: %s" % name)
    # extra files?  The device single-window script writes its evidence under
    # evidence/ (never part of the pinned artifacts); allow that directory only.
    if os.path.isdir(out_dir):
        extra = set(os.listdir(out_dir)) - set(built["files"].keys()) - {"evidence"}
        if "evidence" in extra:
            extra.discard("evidence")
        ev = os.path.join(out_dir, "evidence")
        if os.path.exists(ev) and not os.path.isdir(ev):
            issues.append("artifact evidence entry is not a directory: %r" % ev)
        if extra:
            issues.append("unexpected files in artifact dir: %r" % sorted(extra))
    # explicit per-chain functional checks from disk
    elf_name = built["meta"]["elf_name"]
    elf_sha = built["meta"]["sha256"]
    for n in range(1, MAX_CHAIN + 1):
        p = os.path.join(out_dir, plan_name(n))
        if not os.path.isfile(p):
            continue
        text = open(p, "r", encoding="utf-8").read()
        for it in check_plan(n, text, elf_name):
            issues.append("chain%d plan: %s" % (n, it))
        # Metadata self-check: index.json node_args must list ALL args per node
        # (A TMA, C TMA, u32, u32), matching the plan text node by node.
        idx_path = os.path.join(out_dir, "index.json")
        try:
            idx_on_disk = json.load(open(idx_path, "r", encoding="utf-8"))
            entry = idx_on_disk["chains"][str(n)]
            plan_node_args = [
                [tok for tok in ln.split() if tok.startswith("arg=")]
                for ln in text.splitlines() if ln.startswith("node ")
            ]
            if entry.get("node_args") != plan_node_args:
                issues.append("chain%d index node_args mismatch plan args" % n)
            if any(len(a) != 4 for a in plan_node_args):
                issues.append("chain%d plan node arg count != 4" % n)
            if entry.get("node_args_first") != [a[0] for a in plan_node_args]:
                issues.append("chain%d index node_args_first mismatch" % n)
            if entry.get("node_args_flat") != [x for a in plan_node_args for x in a]:
                issues.append("chain%d index node_args_flat mismatch" % n)
        except Exception as exc:  # noqa: BLE001
            issues.append("chain%d index node_args self-check failed: %s" % (n, exc))
        ip = os.path.join(out_dir, input_name(n))
        ep = os.path.join(out_dir, expected_name(n))
        if not (os.path.isfile(ip) and os.path.isfile(ep)):
            continue
        import numpy as np
        x = np.frombuffer(open(ip, "rb").read(), dtype="<f4").reshape(ROWS, WIDTH).copy()
        exp_b = open(ep, "rb").read()
        # independent re-computation in the checker
        y = x
        for _ in range(n):
            y = (y + np.float32(1.0)).astype(np.float32)
        if exp_b != y.astype("<f4").tobytes():
            issues.append("chain%d expected mismatch vs independent numpy" % n)
    return issues


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="xmnpu P-L2a v5safe static-chain generator + counted-loop audit (offline)")
    ap.add_argument("--emit", action="store_true", help="write artifacts")
    ap.add_argument("--check", action="store_true", help="reproduce + validate artifacts")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--audit", action="store_true", help="print counted-loop audit JSON")
    ap.add_argument("--stock-check", action="store_true",
                    help="verify stock embedding + pinned static8 reference")
    args = ap.parse_args(argv)
    if args.stock_check:
        issues = static8_reference_check()
        if issues:
            print("\n".join(issues))
            return 1
        print("v5safe stock/static8 reference OK; static8 sha=%s" % STATIC8_ELF_SHA256)
        return 0
    if args.audit:
        print(json.dumps(counted_loop_audit(), indent=2, sort_keys=True))
        return 0
    if args.emit:
        idx = emit_all(args.out_dir)
        print("emitted %d chains, ELF sha=%s -> %s" % (
            len(idx["chains"]), idx["elf"]["sha256"], args.out_dir or SAFE_DIR))
        return 0
    if args.check:
        issues = check_artifacts(args.out_dir)
        if issues:
            print("CHECK FAIL:")
            for it in issues:
                print(" -", it)
            return 1
        print("v5safe artifact check OK: 8 chains, ELF + plans + inputs/expected reproduced")
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
