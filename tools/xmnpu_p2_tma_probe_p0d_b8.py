#!/usr/bin/env python3
"""P2-AB2b-P0D-B8: safe plan-only B box 2 -> 8 variant on the W4b-lite ELF.

Design source (offline spec, not device approval):
  notes/xmnpu-p2-ab2b-p0-design-pack.md, ``P0-D-safe`` (commit 43c3cb8):
  the W4b-lite K=2 ELF already stores B window base 0x8000 in word[48] and
  the body B bases ``movi_v(v2, 0x8000 + 0x800*k)``; 0x9000 was only the
  box2-derived window end, not an ELF immediate.  Changing B's TMA box
  rows 2 -> 8 in the PLAN therefore needs NO new ELF word (word[48] stays
  0x8000, body unchanged), and the exact W4b-lite ELF SHA 9bda4e7d... is
  reused.  A/C geometry, windows, f00/f10, input and oracle are unchanged.

  * A: box1 / tensor rows 8, window [0x0000,0x0800)
  * B: box8 / tensor rows 8, window [0x8000,0xC000) (0x4000 B), TMA
       ``512,8,1:512,8,1,1:512,8,1,1``; dispatch=2, K=2: block d reads
       B rows d..d+1 under H1; max consumed base 0x9000 + 0x800 = 0x9800
       < 0xC000, every read inside the declared window and allocation
  * C: box1 / tensor rows 8, window [0x4000,0x4800), compare out[0:4096]
  * launch: block=512 dispatch=2 traversal=0 shared=0x20000; plan buffers
       identical to W4b-lite (ab 32768 zero / a 16384 / b 16384 / c 16384)
  * H1 oracle identical to W4b-lite (acc init 1.0f, T=9, two-step f32
    rounding, k=0/1, block d offset d); input is W4b-lite's 32768 B input
    and expected rows 0..1 are W4b-lite's 4096 B expected.

Offline only: this module never touches the device and never runs the
device runner.  All PLAN_AB2B_P0D_B8_* guard codes are non-waivable; the
shared W4b-lite ELF policy findings keep the existing exact-SHA reviewed
P1 waiver (12).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import xmnpu_p2_tma_probe_w4b_lite as W4B


class ProbeP0DError(Exception):
    """P0-D-B8 recipe or artifact error."""


P0D_DIR_DEFAULT = os.path.join("artifacts", "xmnpu", "p2gemm_static",
                               "ab2b_p0d_b8")
P0D_PROBE = "P2-AB2b-P0D-B8"
P0D_STAGE = "P2-AB2b-P0D-B8"
P0D_MARKER = "P2-AB2b-P0D-B8"
P0D_CONTRACT_NAME = "tma_probe_ab2b_p0d_b8_f32_plan"
P0D_CONTRACT = "tma_probe_ab2b_p0d_b8_f32"
P0D_TEMPLATE = W4B.W4B_TEMPLATE
P0D_KERNEL = W4B.W4B_KERNEL
P0D_MODULE = W4B.W4B_MODULE
P0D_STEM = "tma_ab2b_p0d_b8_d2k2n512"

# Reused W4b-lite ELF/input/expected SHAs (must not change).
P0D_ELF_SHA256 = W4B.W4B_ELF_SHA256
P0D_ELF_TOKEN = W4B.elf_name_for_sha(W4B.W4B_ELF_SHA256)
P0D_INPUT_SHA256 = W4B.W4B_INPUT_SHA256
P0D_EXPECTED_SHA256 = W4B.W4B_EXPECTED_SHA256

P0D_PLAN_SHA256 = (
    "b1ac99dee0e07c891909b0a6a1599f97c54684dc89df971118714caeacec3d20")

P0D_WAIVED_COUNT = 12  # same ELF bytes as W4b-lite: 2x d4c/06 + 10x d60

P0D_WIDTH = W4B.W4B_WIDTH
P0D_ROWS = W4B.W4B_ROWS
P0D_K = W4B.W4B_K
P0D_DISPATCH = W4B.W4B_DISPATCH
P0D_BLOCK = W4B.W4B_BLOCK
P0D_TRAVERSAL = W4B.W4B_TRAVERSAL
P0D_SHARED = W4B.W4B_SHARED

P0D_A_BOX_ROWS = W4B.W4B_A_BOX_ROWS
P0D_B_BOX_ROWS = 8
P0D_C_BOX_ROWS = W4B.W4B_C_BOX_ROWS
P0D_A_TENSOR_ROWS = W4B.W4B_A_TENSOR_ROWS
P0D_B_TENSOR_ROWS = W4B.W4B_B_TENSOR_ROWS
P0D_C_TENSOR_ROWS = W4B.W4B_C_TENSOR_ROWS

P0D_A_WINDOW_START = W4B.W4B_A_WINDOW_START
P0D_A_WINDOW_END = W4B.W4B_A_WINDOW_END
P0D_C_WINDOW_START = W4B.W4B_C_WINDOW_START
P0D_C_WINDOW_END = W4B.W4B_C_WINDOW_END
P0D_B_WINDOW_START = W4B.W4B_B_WINDOW_START
P0D_B_WINDOW_END = 0xC000
P0D_B_TENSOR_END = P0D_B_WINDOW_START + P0D_B_TENSOR_ROWS * P0D_WIDTH * 4

P0D_ROW_BYTES = W4B.W4B_ROW_BYTES
P0D_A_BOX_BYTES = P0D_A_BOX_ROWS * P0D_ROW_BYTES
P0D_B_BOX_BYTES = P0D_B_BOX_ROWS * P0D_ROW_BYTES
P0D_C_BOX_BYTES = P0D_C_BOX_ROWS * P0D_ROW_BYTES
P0D_B_BYTES = P0D_B_TENSOR_ROWS * P0D_ROW_BYTES
P0D_INPUT_BYTES = W4B.W4B_INPUT_BYTES
P0D_OUTPUT_BYTES = W4B.W4B_OUTPUT_BYTES
P0D_COMPARE_ROWS = W4B.W4B_COMPARE_ROWS
P0D_COMPARE_BYTES = W4B.W4B_COMPARE_BYTES
P0D_EXPECTED_BYTES = W4B.W4B_EXPECTED_BYTES
P0D_COMPARE_RANGE = W4B.W4B_COMPARE_RANGE
P0D_UNDEFINED_ROWS = W4B.W4B_UNDEFINED_ROWS

P0D_H1_MAX_CONSUMED_ROW = (P0D_DISPATCH - 1) + (P0D_K - 1)   # 2
P0D_H1_MAX_READ_END = (P0D_B_WINDOW_START
                       + P0D_H1_MAX_CONSUMED_ROW * P0D_ROW_BYTES
                       + P0D_ROW_BYTES)                       # 0x9800

P0D_TMA_GEOMETRY = {
    "a": "512,1,1:512,8,1,1:512,1,1,1",
    "b": "512,8,1:512,8,1,1:512,8,1,1",
    "c": "512,1,1:512,8,1,1:512,1,1,1",
}
P0D_PLAN_ARGS = (
    "tma:a:3:0:512,1,1:512,8,1,1:512,1,1,1",
    "tma:b:3:1:512,8,1:512,8,1,1:512,8,1,1",
    "tma:c:3:2:512,1,1:512,8,1,1:512,1,1,1",
    "u32:0",
    "u32:0",
    "u32:0",
)
P0D_LAUNCH = ("block=%d dispatch=%d traversal=%d shared=0x%x"
              % (P0D_BLOCK, P0D_DISPATCH, P0D_TRAVERSAL, P0D_SHARED))
P0D_PLAN_BUFFER_LINES = W4B.W4B_PLAN_BUFFER_LINES

P0D_COMMENT_LINES = (
    "# xmnpu P2-AB2b-P0D-B8 D2 K=2 B-box8 N=512 f32 two-round offset/order "
    "probe (device_verified=false)",
    "# reuses the exact 128-word K=2 W4b-lite ELF byte-for-byte (same "
    "kernel/windows/f00/f10); plan-only change: B TMA box rows 2 -> 8",
    "# A box1/tensor8 f00=0x1b010 window [0x0000,0x0800); B box8/tensor8 "
    "f00=0x10 window [0x8000,0xC000); C box1/tensor8 f10=0x1006 window "
    "[0x4000,0x4800)",
    "# per round k: movi_v(v9,4k)+a00 T=9 A[d,k]; movi_v(v2,0x8000+0x800k) + "
    "B_CFG B vector; 24-word body; dispatch=2",
    "# baseline H1: C[d,i] = rn_f32(rn_f32(1.0 + rn_f32(A[d,0]*B[d,i])) + "
    "rn_f32(A[d,1]*B[d+1,i]))",
    "# device NOT RUN; rows 0..1 compared (out[0:4096]); rows 2..7 undefined; "
    "declared B window [0x8000,0xC000) not overlapped; single window only "
    "after lead approval",
)

# Reuse the W4b-lite oracle/classification constants (same H1/input).
P0D_HYPOTHESES = W4B.W4B_HYPOTHESES
P0D_CLASSIFICATIONS = W4B.W4B_CLASSIFICATIONS
P0D_RESULT_MATRIX = W4B.W4B_RESULT_MATRIX


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def gen_probe_p0d_plan(elf_name: str) -> str:
    args = " ".join("arg=" + a for a in P0D_PLAN_ARGS)
    return "\n".join([
        *P0D_COMMENT_LINES,
        *P0D_PLAN_BUFFER_LINES,
        "node n0 %s %s %s %s" % (elf_name, P0D_KERNEL, args, P0D_LAUNCH),
    ]) + "\n"


def check_probe_p0d_plan(plan: str, elf_name: str | None = None) -> list[str]:
    issues: list[str] = []
    if elf_name is None:
        m = re.search(r"node n0 (\S+) %s " % re.escape(P0D_KERNEL), plan)
        if not m:
            return ["plan has no node line for kernel %s" % P0D_KERNEL]
        expected = gen_probe_p0d_plan(m.group(1))
    else:
        expected = gen_probe_p0d_plan(elf_name)
    if P0D_MARKER not in plan:
        issues.append("plan missing P0-D marker %s" % P0D_MARKER)
    for bad_marker in ("P2-AB2b-W2", "P2-AB2b-W3", "P2-AB2b-B8",
                       "P2-AB2b-W4a", "P2-AB2b-W4bLite", "P2-AB2b-P0A",
                       "P2-AB2b-P0B", "P2-AB2b-M8N", "P2-TMA-Probe-A"):
        if bad_marker in plan:
            issues.append("plan must not contain foreign marker %s"
                          % bad_marker)
    if plan != expected:
        n = min(len(plan), len(expected))
        pos = next((i for i in range(n) if plan[i] != expected[i]), n)
        issues.append("plan text differs from exact recipe at byte %d: "
                      "%r != %r" % (pos, plan[max(0, pos - 16):pos + 16],
                                    expected[max(0, pos - 16):pos + 16]))
    return issues


def check_probe_p0d_geometry() -> list[str]:
    issues: list[str] = []
    if P0D_B_BOX_ROWS != 8 or P0D_B_BOX_BYTES != 0x4000:
        issues.append("B box is not rows=8 / 0x4000 B")
    if (P0D_B_WINDOW_START, P0D_B_WINDOW_END) != (0x8000, 0xC000):
        issues.append("B window is not [0x8000,0xC000)")
    if P0D_B_TENSOR_END != P0D_B_WINDOW_END:
        issues.append("B tensor end 0x%x != declared window end 0x%x"
                      % (P0D_B_TENSOR_END, P0D_B_WINDOW_END))
    if P0D_H1_MAX_READ_END > P0D_B_WINDOW_END:
        issues.append("H1 max read end 0x%x exceeds B window 0x%x"
                      % (P0D_H1_MAX_READ_END, P0D_B_WINDOW_END))
    if P0D_H1_MAX_READ_END > P0D_B_TENSOR_END:
        issues.append("H1 max read end 0x%x exceeds B tensor 0x%x"
                      % (P0D_H1_MAX_READ_END, P0D_B_TENSOR_END))
    if P0D_B_WINDOW_END >= P0D_SHARED:
        issues.append("B window end not below shared")
    if (P0D_B_WINDOW_START < P0D_C_WINDOW_END
            and P0D_C_WINDOW_START < P0D_B_WINDOW_END):
        issues.append("B window overlaps C window")
    if not (P0D_A_WINDOW_END <= P0D_C_WINDOW_START
            and P0D_A_WINDOW_END <= P0D_B_WINDOW_START):
        issues.append("A window overlaps B/C")
    if P0D_A_BOX_BYTES != 0x800 or P0D_C_BOX_BYTES != 0x800:
        issues.append("A/C box bytes changed")
    if (P0D_A_WINDOW_START, P0D_A_WINDOW_END) != (0x0000, 0x0800):
        issues.append("A window changed")
    if (P0D_C_WINDOW_START, P0D_C_WINDOW_END) != (0x4000, 0x4800):
        issues.append("C window changed")
    if P0D_K != 2 or P0D_DISPATCH != 2:
        issues.append("K/dispatch not 2/2")
    return issues


def _plan_fields() -> dict[str, Any]:
    return {
        "dispatch": P0D_DISPATCH,
        "block": P0D_BLOCK,
        "shared": "0x%x" % P0D_SHARED,
        "traversal": P0D_TRAVERSAL,
        "launch": P0D_LAUNCH,
        "geometry": dict(P0D_TMA_GEOMETRY),
        "box_rows": {"a": P0D_A_BOX_ROWS, "b": P0D_B_BOX_ROWS,
                     "c": P0D_C_BOX_ROWS},
        "tensor_rows": {"a": P0D_A_TENSOR_ROWS,
                        "b": P0D_B_TENSOR_ROWS, "c": P0D_C_TENSOR_ROWS},
        "K": P0D_K,
        "args": list(P0D_PLAN_ARGS),
        "buffer_lines": list(P0D_PLAN_BUFFER_LINES),
    }


def _geometry_fields() -> dict[str, Any]:
    return {
        "A": {"box_bytes": P0D_A_BOX_BYTES,
              "window_start": "0x%04x" % P0D_A_WINDOW_START,
              "window_end": "0x%04x" % P0D_A_WINDOW_END},
        "B": {"box_bytes": P0D_B_BOX_BYTES,
              "window_start": "0x%04x" % P0D_B_WINDOW_START,
              "window_end": "0x%04x" % P0D_B_WINDOW_END,
              "tensor_rows": P0D_B_TENSOR_ROWS,
              "tensor_end": "0x%04x" % P0D_B_TENSOR_END},
        "C": {"box_bytes": P0D_C_BOX_BYTES,
              "window_start": "0x%04x" % P0D_C_WINDOW_START,
              "window_end": "0x%04x" % P0D_C_WINDOW_END},
        "shared": "0x%x" % P0D_SHARED,
        "h1_max_consumed_b_row": P0D_H1_MAX_CONSUMED_ROW,
        "h1_max_read_end": "0x%04x" % P0D_H1_MAX_READ_END,
        "b_reads_within_declared_window": P0D_H1_MAX_READ_END
                                          <= P0D_B_WINDOW_END,
        "windows_pairwise_disjoint": not check_probe_p0d_geometry(),
    }


def make_probe_p0d_input() -> bytes:
    return W4B.make_probe_w4b_input()


def simulate_probe_p0d(x) -> np.ndarray:
    return W4B.simulate_probe_w4b(x)


def probe_p0d_expected() -> bytes:
    xb = make_probe_p0d_input()
    yb = simulate_probe_p0d(xb).astype("<f4").tobytes()
    if len(yb) != P0D_EXPECTED_BYTES:
        raise ProbeP0DError("expected bytes %d != %d"
                            % (len(yb), P0D_EXPECTED_BYTES))
    if _sha(yb) != P0D_EXPECTED_SHA256:
        raise ProbeP0DError("expected sha %s != W4b %s"
                            % (_sha(yb), P0D_EXPECTED_SHA256))
    return yb


def _probe_p0d_meta(elfb: bytes, xb: bytes, yb: bytes,
                    plan: str) -> dict[str, Any]:
    return {
        "probe": P0D_MARKER,
        "stage": P0D_STAGE,
        "marker": P0D_MARKER,
        "kernel": P0D_KERNEL,
        "module": P0D_MODULE,
        "contract": P0D_CONTRACT_NAME,
        "template_contract": P0D_TEMPLATE,
        "plan_contract": P0D_CONTRACT_NAME,
        "elf_name": P0D_ELF_TOKEN,
        "elf_sha256": _sha(elfb),
        "elf_bytes": len(elfb),
        "elf_reuse_note": (
            "exact W4b-lite ELF reused: word[48] B window base stays 0x8000 "
            "and body movi_v(2,0x8000+0x800*k) is unchanged; 0x9000 was only "
            "the box2-derived window end, not an ELF immediate"),
        "plan_name": P0D_STEM + ".xkg",
        "plan_sha256": _sha(plan.encode()),
        "input_name": P0D_STEM + ".input.bin",
        "input_sha256": _sha(xb),
        "input_bytes": len(xb),
        "input_basis": "W4b-lite 32768 B input reused byte-for-byte",
        "expected_name": P0D_STEM + ".expected.bin",
        "expected_sha256": _sha(yb),
        "expected_bytes": len(yb),
        "expected_basis": "W4b-lite H1 4096 B expected (rows 0..1) reused",
        "compare_rows": list(P0D_COMPARE_ROWS),
        "compare_bytes": P0D_COMPARE_BYTES,
        "compare_range": P0D_COMPARE_RANGE,
        "output_bytes": P0D_OUTPUT_BYTES,
        "undefined_rows": list(P0D_UNDEFINED_ROWS),
        "plan": _plan_fields(),
        "geometry": _geometry_fields(),
        "same_elf_as_w4b_lite": _sha(elfb) == W4B.W4B_ELF_SHA256,
        "device_verified": False,
        "device_window_approved": False,
        "risk": ("low-medium: all H1 reads inside B tensor and declared "
                 "window; B box8 may still change TMA window/copy semantics"),
    }


def probe_p0d_contract(meta: dict) -> dict[str, Any]:
    keys = ("probe", "marker", "kernel", "contract", "template_contract",
            "elf_name", "elf_sha256", "plan_name", "plan_sha256",
            "input_name", "input_sha256", "expected_name",
            "expected_sha256", "compare_rows", "compare_bytes",
            "compare_range", "plan", "geometry", "same_elf_as_w4b_lite",
            "device_verified")
    out = {k: meta[k] for k in keys}
    out["elf_reuse_note"] = meta["elf_reuse_note"]
    return out


def probe_p0d_check_contract_meta(meta: dict) -> list[str]:
    issues: list[str] = []

    def need(cond: bool, msg: str) -> None:
        if not cond:
            issues.append(msg)

    need(meta["probe"] == P0D_MARKER, "probe marker")
    need(meta["marker"] == P0D_MARKER, "marker")
    need(meta["kernel"] == P0D_KERNEL, "kernel")
    need(meta["contract"] == P0D_CONTRACT_NAME, "contract")
    need(meta["template_contract"] == P0D_TEMPLATE, "template contract")
    need(meta["elf_name"] == P0D_ELF_TOKEN, "elf name")
    need(meta["elf_sha256"] == P0D_ELF_SHA256, "elf sha")
    need(meta["elf_sha256"] == W4B.W4B_ELF_SHA256,
         "elf sha must equal W4b-lite")
    need(meta["plan_name"] == P0D_STEM + ".xkg", "plan name")
    need(meta["plan_sha256"] == P0D_PLAN_SHA256, "plan sha")
    need(meta["input_sha256"] == P0D_INPUT_SHA256, "input sha")
    need(meta["expected_sha256"] == P0D_EXPECTED_SHA256, "expected sha")
    need(meta["input_bytes"] == 32768, "input bytes")
    need(meta["expected_bytes"] == 4096, "expected bytes")
    need(meta["compare_bytes"] == 4096, "compare bytes")
    need(meta["compare_range"] == "out[0:4096]", "compare range")
    need(meta["output_bytes"] == 16384, "output bytes")
    need(meta["plan"] == _plan_fields(), "plan fields")
    need(meta["geometry"] == _geometry_fields(), "geometry fields")
    need(meta["same_elf_as_w4b_lite"] is True, "ELF reuse flag")
    need(meta["device_verified"] is False, "device_verified")
    need(not check_probe_p0d_geometry(), "geometry check")
    return issues


def build_probe_p0d_variant() -> tuple[bytes, bytes, bytes, str, dict]:
    elfb, words = W4B.build_probe_w4b_elf()
    if _sha(elfb) != P0D_ELF_SHA256:
        raise ProbeP0DError("P0-D ELF sha %s != W4b %s"
                            % (_sha(elfb), P0D_ELF_SHA256))
    word_issues = W4B.check_probe_w4b_words(words)
    if word_issues:
        raise ProbeP0DError("P0-D ELF word check failed: "
                            + "; ".join(word_issues))
    if words[48] != W4B.W4B_W_B_WINDOW:
        raise ProbeP0DError("word[48] B window base is not 0x8000")
    xb = make_probe_p0d_input()
    yb = probe_p0d_expected()
    plan = gen_probe_p0d_plan(P0D_ELF_TOKEN)
    plan_issues = check_probe_p0d_plan(plan, P0D_ELF_TOKEN)
    if plan_issues:
        raise ProbeP0DError("P0-D plan check failed: "
                            + "; ".join(plan_issues))
    if _sha(plan.encode()) != P0D_PLAN_SHA256:
        raise ProbeP0DError("P0-D plan sha %s != pinned %s"
                            % (_sha(plan.encode()), P0D_PLAN_SHA256))
    meta = _probe_p0d_meta(elfb, xb, yb, plan)
    meta_issues = probe_p0d_check_contract_meta(meta)
    if meta_issues:
        raise ProbeP0DError("P0-D meta check failed: "
                            + "; ".join(meta_issues))
    before = json.loads(json.dumps(meta))
    meta["contract"] = probe_p0d_contract(before)
    return elfb, xb, yb, plan, meta


def _artifact_payloads(meta: dict, elfb: bytes, xb: bytes, yb: bytes,
                       plan: str) -> dict[str, bytes]:
    return {
        meta["elf_name"]: elfb,
        meta["plan_name"]: plan.encode(),
        meta["input_name"]: xb,
        meta["expected_name"]: yb,
        "meta.json": json.dumps(meta, indent=2, sort_keys=True).encode(),
    }


def _artifact_names(meta: dict) -> list[str]:
    return sorted([
        meta["elf_name"], meta["plan_name"], meta["input_name"],
        meta["expected_name"], "meta.json", "SHA256SUMS",
    ])


def _write_probe_p0d_files(out_dir: str, meta: dict, elfb: bytes,
                           xb: bytes, yb: bytes, plan: str) -> None:
    for name, data in _artifact_payloads(meta, elfb, xb, yb, plan).items():
        with open(os.path.join(out_dir, name), "wb") as fh:
            fh.write(data)


def check_probe_p0d_artifacts(out_dir: str | None = None) -> list[str]:
    out_dir = out_dir or P0D_DIR_DEFAULT
    issues: list[str] = []
    if not os.path.isdir(out_dir):
        return ["artifact directory missing: %s" % out_dir]
    try:
        elfb, xb, yb, plan, meta = build_probe_p0d_variant()
    except ProbeP0DError as e:
        return ["P0-D build failed: %s" % e]
    names = _artifact_names(meta)
    actual = sorted(os.listdir(out_dir))
    if actual != names:
        issues.append("artifact file set %r != %r" % (actual, names))
    payloads = _artifact_payloads(meta, elfb, xb, yb, plan)
    for name, data in payloads.items():
        path = os.path.join(out_dir, name)
        if not os.path.isfile(path):
            issues.append("missing artifact %s" % name)
            continue
        with open(path, "rb") as fh:
            got = fh.read()
        if got != data:
            issues.append("artifact %s differs from fresh build" % name)
    sums_path = os.path.join(out_dir, "SHA256SUMS")
    if not os.path.isfile(sums_path):
        issues.append("missing artifact SHA256SUMS")
    else:
        listed_names = sorted(payloads)
        sums_expected = "".join(
            "%s  %s\n" % (_sha(payloads[n]), n) for n in listed_names
        ).encode()
        with open(sums_path, "rb") as fh:
            sums_got = fh.read()
        if sums_got != sums_expected:
            issues.append("SHA256SUMS differs from fresh build")
        listed: dict[str, str] = {}
        for line in sums_got.decode(errors="replace").splitlines():
            if not line.strip():
                continue
            if "  " not in line:
                issues.append("malformed SHA256SUMS line %r" % line)
                continue
            digest, name = line.split("  ", 1)
            listed[name] = digest
        if sorted(listed) != listed_names:
            issues.append("SHA256SUMS lists %r != %r"
                          % (sorted(listed), listed_names))
        for name, digest in sorted(listed.items()):
            path = os.path.join(out_dir, name)
            if not os.path.isfile(path):
                issues.append("SHA256SUMS lists missing file %s" % name)
                continue
            with open(path, "rb") as fh:
                got = fh.read()
            if _sha(got) != digest:
                issues.append("SHA256SUMS digest mismatch for %s" % name)
    return issues


def emit_probe_p0d(out_dir: str | None = None) -> dict:
    out_dir = out_dir or P0D_DIR_DEFAULT
    os.makedirs(out_dir, exist_ok=True)
    elfb, xb, yb, plan, meta = build_probe_p0d_variant()
    _write_probe_p0d_files(out_dir, meta, elfb, xb, yb, plan)
    payloads = _artifact_payloads(meta, elfb, xb, yb, plan)
    names = sorted(payloads)
    lines = ["%s  %s" % (_sha(payloads[n]), n) for n in names]
    with open(os.path.join(out_dir, "SHA256SUMS"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return meta


def load_probe_p0d_meta(out_dir: str | None = None) -> dict:
    path = os.path.join(out_dir or P0D_DIR_DEFAULT, "meta.json")
    with open(path) as fh:
        return json.load(fh)


def _summary(meta: dict) -> str:
    return (
        "AB2bP0D-B8 marker=%s kernel=%s elf=%s sha256=%s (reused W4b-lite) "
        "plan=%s plan_sha256=%s input_sha256=%s expected_sha256=%s "
        "B_window=[%s,%s) B_box=0x%x compare=%s dispatch=%d K=%d"
        % (meta["marker"], meta["kernel"], meta["elf_name"],
           meta["elf_sha256"], meta["plan_name"], meta["plan_sha256"],
           meta["input_sha256"], meta["expected_sha256"],
           meta["geometry"]["B"]["window_start"],
           meta["geometry"]["B"]["window_end"],
           meta["geometry"]["B"]["box_bytes"], meta["compare_range"],
           meta["plan"]["dispatch"], meta["plan"]["K"]))


def _run_guard(out_dir: str, meta: dict,
               no_waiver: bool = False) -> tuple[int, str]:
    guard = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "xmnpu_guard.py")
    plan_path = os.path.join(out_dir, meta["plan_name"])
    cmd = [sys.executable, guard, "plan", "--summary"]
    if no_waiver:
        cmd.append("--no-waiver")
    cmd += ["--elf-root", out_dir, plan_path]
    cp = subprocess.run(cmd, capture_output=True, text=True)
    out = cp.stdout
    if cp.stderr:
        out += cp.stderr
    return cp.returncode, out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="P2-AB2b-P0D-B8: plan-only B box 2 -> 8 safe variant on "
                    "the exact W4b-lite K=2 ELF (offline, device NOT RUN)")
    ap.add_argument("--emit", action="store_true",
                    help="write ELF/plan/input/expected/meta/SHA256SUMS "
                         "(artifacts dir is gitignored)")
    ap.add_argument("--build", action="store_true", help="alias of --emit")
    ap.add_argument("--check", action="store_true",
                    help="verify existing artifacts against a fresh build "
                         "and run the strict guard precheck (writes nothing)")
    ap.add_argument("--dry-run", action="store_true",
                    help="build in memory and print the contract without "
                         "writing any file or invoking adb")
    ap.add_argument("--out-dir", default=None,
                    help="output directory (default: %s)" % P0D_DIR_DEFAULT)
    ap.add_argument("--list", action="store_true",
                    help="print metadata/sha of the current output directory")
    args = ap.parse_args(argv)
    modes = sum(1 for x in (args.emit or args.build, args.check,
                            args.dry_run, args.list) if x)
    if modes > 1:
        print("REFUSED: choose one of --emit/--check/--dry-run/--list",
              file=sys.stderr)
        return 2
    try:
        if args.emit or args.build:
            meta = emit_probe_p0d(args.out_dir)
        elif args.check:
            out_dir = args.out_dir or P0D_DIR_DEFAULT
            issues = check_probe_p0d_artifacts(out_dir)
            if issues:
                print("AB2bP0D-B8 CHECK: FAIL (%d issues)" % len(issues))
                for issue in issues:
                    print("  - " + issue)
                return 1
            meta = load_probe_p0d_meta(out_dir)
            print("AB2bP0D-B8 CHECK: OK (artifacts/recipe)")
            rc, guard_out = _run_guard(out_dir, meta)
            if guard_out:
                print(guard_out, end="" if guard_out.endswith("\n") else "\n")
            ok = (rc == 0
                  and re.search(r"PASS \(strict=True errors=0\b",
                                guard_out) is not None)
            if not ok:
                print("AB2bP0D-B8 GUARD: FAIL (strict precheck)")
                return 1
            rc_neg, neg_out = _run_guard(out_dir, meta, no_waiver=True)
            neg_ok = (rc_neg != 0
                      and re.search(r"FAIL \(strict=True errors=%d\b"
                                    % P0D_WAIVED_COUNT,
                                    neg_out) is not None)
            if neg_out:
                print(neg_out, end="" if neg_out.endswith("\n") else "\n")
            if not neg_ok:
                print("AB2bP0D-B8 GUARD: FAIL (--no-waiver negative != %d)"
                      % P0D_WAIVED_COUNT)
                return 1
            print("AB2bP0D-B8 GUARD: PASS (strict precheck; --no-waiver "
                  "negative=%d FAIL; contract=%s)"
                  % (P0D_WAIVED_COUNT, P0D_CONTRACT_NAME))
        elif args.dry_run:
            _, _, _, _, meta = build_probe_p0d_variant()
            print("AB2bP0D-B8 DRY-RUN: OK (built in memory; no files "
                  "written, no adb)")
        elif args.list:
            meta = load_probe_p0d_meta(args.out_dir)
        else:
            _, _, _, _, meta = build_probe_p0d_variant()
    except (ProbeP0DError, OSError, ValueError) as e:
        print("AB2bP0D-B8 ERROR: %s" % e, file=sys.stderr)
        return 1
    print(_summary(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
