#!/usr/bin/env python3
"""P2-AB2b-P0B: C TMA box rows=2 plan-only probe (offline only).

This is the minimal P0-B probe from the AB2b design pack: reuse the exact
P2-AB2b-B8 192-word ELF byte-for-byte (same kernel, same windows, same
f00/f10, same C_SETUP word) and change only the C TMA geometry in a new
plan: ``512,1,1:512,8,1,1:512,1,1,1`` -> ``512,2,1:512,8,1,1:512,2,1,1``.
A and B TMA arguments, the buffers, the launch line, the input and the
expected row0 are unchanged.  The ELF file is copied unchanged into this
probe's artifact directory, and its SHA256 is the B8 SHA256.

The C TMA box is 512*2*4 = 0x1000 bytes, so the inferred hardware range is
[0x4000,0x5000).  The ELF C window immediate is NOT modified and remains
[0x4000,0x4800), and C f10 remains 0x1006; whether the hardware ignores or
honors P3[1]=2 for C is exactly what this single plan-only probe tests.
The contract compares only C row0 (2048 B).  Rows 1..7 are outside the
contract compare range and are expected to stay zero/unwritten; they are
recorded (and checked for zero) as probe evidence, never silently folded
into the contract comparison.

The plan is the distinct exact-SHA contract
``tma_probe_ab2b_p0b_cbox2_f32_plan`` (template contract
``tma_probe_ab2b_p0b_cbox2_f32``); the shared ELF SHA stays mapped uniquely
to the B8 template contract and the plan SHA + ``P2-AB2b-P0B`` marker
select P0-B.  Device NOT RUN.  ``--emit`` writes the gitignored artifacts
deterministically; ``--check`` validates a fresh build and runs
``xmnpu_guard.py`` strictly (waived=18) plus the ``--no-waiver`` negative
(FAIL 18).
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

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import xmnpu_p2_tma_probe_ab2b as B8  # noqa: E402

P0B_DIR_DEFAULT = os.path.join("artifacts", "xmnpu", "p2gemm_static",
                               "ab2b_p0b_cbox2")
P0B_PROBE = "P2-AB2b-P0B"
P0B_STAGE = "P2-AB2b-P0B"
P0B_TEMPLATE = "tma_probe_ab2b_p0b_cbox2_f32"
P0B_CONTRACT_NAME = "tma_probe_ab2b_p0b_cbox2_f32_plan"
P0B_MARKER = "P2-AB2b-P0B"
P0B_KERNEL = B8.AB2B_KERNEL
P0B_MODULE = B8.AB2B_MODULE
P0B_STEM = "tma_ab2b_p0b_cbox2_m8k8n512"

# The P0-B ELF is the B8 ELF byte-for-byte; the SHA is shared/pinned once.
P0B_ELF_SHA256 = B8.AB2B_ELF_SHA256
B8_ELF_TOKEN = B8.elf_name_for_sha(B8.AB2B_ELF_SHA256)
P0B_ELF_TOKEN = B8.elf_name_for_sha(P0B_ELF_SHA256)
# Input/expected are byte-identical to B8 (row0 only).
P0B_INPUT_SHA256 = (
    "b1e6cee6d7284a089a82b41896b34fd351e2f2af513752c9bf73343051d613b0")
P0B_EXPECTED_SHA256 = (
    "0f858de63d1e6c7cd0c4294899d6afb66ebd4ce7bfd36e3b058c5d39871173f2")
# Frozen by this generator on 2026-12-29 (plan text is P0-B-specific).
P0B_PLAN_SHA256 = (
    "610d21f88cbad3f79978d5d6be8f1f9188e136488bdcc361e92e47069826993e")

P0B_WIDTH = B8.AB2B_WIDTH
P0B_K = B8.AB2B_K
P0B_ROW_BYTES = B8.AB2B_ROW_BYTES
P0B_C_TENSOR_ROWS = B8.AB2B_C_TENSOR_ROWS
P0B_C_BOX_ROWS = 2
P0B_C_BOX_BYTES = P0B_WIDTH * P0B_C_BOX_ROWS * B8.AB2B_ELEM_BYTES  # 0x1000
P0B_C_WINDOW_START = B8.AB2B_C_WINDOW_START                 # 0x4000
P0B_C_WINDOW_END = B8.AB2B_C_WINDOW_END                     # 0x4800 (ELF)
P0B_C_BOX_END = P0B_C_WINDOW_START + P0B_C_BOX_BYTES        # 0x5000
P0B_C_F10 = 0x1006
P0B_C_WINDOW_WORD = 0xD2001F0100004000
P0B_C_F10_WORD = 0xF100000000001006
P0B_SHARED = B8.AB2B_SHARED
P0B_DISPATCH = B8.AB2B_DISPATCH
P0B_BLOCK = B8.AB2B_BLOCK
P0B_LAUNCH = B8.AB2B_LAUNCH
P0B_A_TENSOR_ROWS = B8.AB2B_A_TENSOR_ROWS
P0B_A_BOX_ROWS = B8.AB2B_A_BOX_ROWS
P0B_B_TENSOR_ROWS = B8.AB2B_B_TENSOR_ROWS
P0B_B_BOX_ROWS = B8.AB2B_B_BOX_ROWS
P0B_A_WINDOW_START = B8.AB2B_A_WINDOW_START
P0B_A_WINDOW_END = B8.AB2B_A_WINDOW_END
P0B_B_WINDOW_START = B8.AB2B_B_WINDOW_START
P0B_B_WINDOW_END = B8.AB2B_B_WINDOW_END
P0B_INPUT_BYTES = B8.AB2B_INPUT_BYTES
P0B_EXPECTED_BYTES = B8.AB2B_EXPECTED_BYTES
P0B_COMPARE_BYTES = P0B_EXPECTED_BYTES
P0B_VALID_OUTPUT_BYTES = B8.AB2B_VALID_OUTPUT_BYTES
P0B_OUTPUT_BYTES = B8.AB2B_C_BYTES
P0B_CONTRACT_ROWS = (0,)
P0B_UNDEFINED_ROWS = tuple(range(1, 8))
P0B_EXPECTED_ZERO_ROWS = tuple(range(1, 8))
P0B_WORDS = B8.AB2B_TOTAL_WORDS

P0B_TMA_GEOMETRY = dict(B8.AB2B_TMA_GEOMETRY)
P0B_TMA_GEOMETRY["c"] = "512,2,1:512,8,1,1:512,2,1,1"
P0B_PLAN_ARGS = tuple(
    "tma:c:3:2:" + P0B_TMA_GEOMETRY["c"] if a.startswith("tma:c:")
    else a for a in B8.AB2B_PLAN_ARGS)
P0B_PLAN_BUFFER_LINES = B8.AB2B_PLAN_BUFFER_LINES

# New P0-B header comments; no B8/W2/W3/W4a/M8N/probe-A marker string may
# appear here (guard marker rules would otherwise claim the plan).
P0B_COMMENT_LINES = (
    "# xmnpu P2-AB2b-P0B: C box rows=2 minimal probe on the exact B8 "
    "192-word ELF (plan-only, device_verified=false)",
    "# reuses the B8 ELF byte-for-byte; only the C TMA geometry in the plan "
    "changes 512,1,1 -> 512,2,1 (P1[1] and P3[1])",
    "# A [0x0000,0x0800) and B [0x8000,0xC000) TMA/windows/f00 unchanged; "
    "A/C P2 tensor rows=8, launch block=512 dispatch=1",
    "# C box bytes 512*2*4=0x1000 -> inferred [0x4000,0x5000); ELF C window "
    "immediate stays [0x4000,0x4800) and C f10 stays 0x1006 (ELF unchanged)",
    "# contract compare C row0 2048 B exact; rows1..7 expected zero/"
    "unwritten (outside contract compare range, recorded as probe evidence)",
    "# device NOT RUN; single window only after lead approval; notes/"
    "xmnpu-p2-ab2b-p0b-cbox2.md",
)

FORBIDDEN_MARKERS = (
    "P2-AB2b-B8", "P2-AB2b-M8N", "P2-AB2b-W2", "P2-AB2b-W3",
    "P2-AB2b-W4a", "P2-TMA-Probe-A",
)


class ProbeP0BError(Exception):
    pass


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def gen_probe_p0b_plan(elf_name: str) -> str:
    args = " ".join("arg=" + a for a in P0B_PLAN_ARGS)
    return "\n".join([
        *P0B_COMMENT_LINES,
        *P0B_PLAN_BUFFER_LINES,
        "node n0 %s %s %s %s"
        % (elf_name, P0B_KERNEL, args, P0B_LAUNCH),
    ]) + "\n"


def derive_probe_p0b_plan(b8_plan: str) -> str:
    """Derive the P0-B plan from the exact B8 plan text.

    The five semantic lines are taken from the B8 plan; only the C TMA arg
    changes.  The B8 header comments are replaced with P0-B header comments
    so the P0-B marker/plan SHA can identify the plan without leaving the
    B8 marker string in it.
    """
    if b8_plan != B8.gen_probe_ab2b_plan(B8_ELF_TOKEN):
        raise ProbeP0BError("source plan is not the exact reviewed B8 plan")
    b8_lines = b8_plan.splitlines()
    semantic = [ln for ln in b8_lines if ln.strip()
                and not ln.lstrip().startswith("#")]
    old_arg = "arg=tma:c:3:2:" + B8.AB2B_TMA_GEOMETRY["c"]
    new_arg = "arg=tma:c:3:2:" + P0B_TMA_GEOMETRY["c"]
    changed = [ln.replace(old_arg, new_arg) for ln in semantic]
    if len(semantic) != 5 or any(
            a != b and (a.count(old_arg) != 1 or b.count(new_arg) != 1
                        or a.replace(old_arg, new_arg) != b)
            for a, b in zip(semantic, changed)):
        raise ProbeP0BError("B8 semantic plan lines do not have exactly one "
                            "C TMA arg to replace")
    if sum(a != b for a, b in zip(semantic, changed)) != 1:
        raise ProbeP0BError("P0-B derivation must change exactly one semantic "
                            "line")
    expected_semantic = [
        *P0B_PLAN_BUFFER_LINES,
        "node n0 %s %s %s %s"
        % (P0B_ELF_TOKEN, P0B_KERNEL,
           " ".join("arg=" + a for a in P0B_PLAN_ARGS), P0B_LAUNCH),
    ]
    if changed != expected_semantic:
        raise ProbeP0BError("B8-derived P0-B semantic lines != fresh recipe")
    return "\n".join([*P0B_COMMENT_LINES, *changed]) + "\n"


def check_probe_p0b_plan(plan: str, elf_name: str | None = None) -> list[str]:
    issues: list[str] = []
    if elf_name is None:
        m = re.search(r"node n0 (\S+) %s " % re.escape(P0B_KERNEL), plan)
        if not m:
            return ["plan has no node line for kernel %s" % P0B_KERNEL]
        expected = gen_probe_p0b_plan(m.group(1))
    else:
        expected = gen_probe_p0b_plan(elf_name)
    if P0B_MARKER not in plan:
        issues.append("plan missing P0-B marker %s" % P0B_MARKER)
    for bad_marker in FORBIDDEN_MARKERS:
        if bad_marker in plan:
            issues.append("plan must not contain foreign marker %s"
                          % bad_marker)
    if plan != expected:
        n = min(len(plan), len(expected))
        pos = next((i for i in range(n) if plan[i] != expected[i]), n)
        issues.append("plan text differs from exact P0-B recipe at byte %d: "
                      "%r != %r" % (pos, plan[max(0, pos - 16):pos + 16],
                                    expected[max(0, pos - 16):pos + 16]))
    return issues


def check_probe_p0b_geometry() -> list[str]:
    """P0-B geometry: exact B8 base except C box rows=2 / 0x1000."""
    issues: list[str] = []
    if P0B_ELF_SHA256 != B8.AB2B_ELF_SHA256:
        issues.append("P0-B must reuse the exact B8 ELF SHA")
    if P0B_ELF_TOKEN != B8.elf_name_for_sha(B8.AB2B_ELF_SHA256):
        issues.append("P0-B ELF token must be the B8 token")
    if P0B_WIDTH != 512 or P0B_K != 8 or P0B_ROW_BYTES != 0x800:
        issues.append("P0-B width/K/row bytes must be 512/8/0x800")
    if P0B_C_BOX_ROWS != 2 or P0B_C_TENSOR_ROWS != 8:
        issues.append("P0-B C box/tensor rows must be 2/8")
    if P0B_C_BOX_BYTES != 0x1000:
        issues.append("P0-B C box bytes must be 0x1000")
    if (P0B_C_WINDOW_START, P0B_C_WINDOW_END) != (0x4000, 0x4800):
        issues.append("P0-B ELF C window immediates must stay 0x4000/0x4800")
    if P0B_C_BOX_END != 0x5000:
        issues.append("P0-B C box end must be 0x5000")
    if P0B_C_WINDOW_START + P0B_C_BOX_BYTES > P0B_B_WINDOW_START:
        issues.append("P0-B C box2 range overlaps B window")
    if P0B_C_BOX_END >= P0B_SHARED:
        issues.append("P0-B C box2 end reaches shared")
    if P0B_C_WINDOW_START % 4 or P0B_C_BOX_END % 4:
        issues.append("P0-B C box range must be 4-byte aligned")
    if not (P0B_A_WINDOW_START == 0 and P0B_A_WINDOW_END == 0x0800):
        issues.append("P0-B A window must stay [0x0,0x800)")
    if (P0B_B_WINDOW_START, P0B_B_WINDOW_END) != (0x8000, 0xC000):
        issues.append("P0-B B window must stay [0x8000,0xC000)")
    if P0B_B_WINDOW_END >= P0B_SHARED:
        issues.append("P0-B B window reaches shared")
    if P0B_A_WINDOW_END > P0B_C_WINDOW_START:
        issues.append("P0-B A/C windows overlap")
    if P0B_DISPATCH != 1 or P0B_BLOCK != 512:
        issues.append("P0-B dispatch/block must be 1/512")
    if P0B_LAUNCH != B8.AB2B_LAUNCH:
        issues.append("P0-B launch must equal B8 launch")
    if P0B_TMA_GEOMETRY["a"] != B8.AB2B_TMA_GEOMETRY["a"]:
        issues.append("P0-B A TMA geometry must equal B8")
    if P0B_TMA_GEOMETRY["b"] != B8.AB2B_TMA_GEOMETRY["b"]:
        issues.append("P0-B B TMA geometry must equal B8")
    if P0B_TMA_GEOMETRY["c"] != "512,2,1:512,8,1,1:512,2,1,1":
        issues.append("P0-B C TMA geometry must be 512,2,1:512,8,1,1:"
                      "512,2,1,1")
    if P0B_INPUT_BYTES != 32768 or P0B_EXPECTED_BYTES != 2048:
        issues.append("P0-B input/expected sizes must be 32768/2048")
    if P0B_OUTPUT_BYTES != 16384:
        issues.append("P0-B full C output must be 16384 B")
    if P0B_COMPARE_BYTES != 2048:
        issues.append("P0-B contract compare must be row0 2048 B only")
    if P0B_CONTRACT_ROWS != (0,) or \
            P0B_UNDEFINED_ROWS != tuple(range(1, 8)) or \
            P0B_EXPECTED_ZERO_ROWS != tuple(range(1, 8)):
        issues.append("P0-B row partition mismatch")
    for bad in FORBIDDEN_MARKERS:
        if bad in "\n".join(P0B_COMMENT_LINES):
            issues.append("P0-B comment lines contain foreign marker %s"
                          % bad)
    return issues


def _b8_source_meta() -> dict[str, Any]:
    """Load/validate the exact B8 source metadata (ELF/plan/input/expected)."""
    elfb, xb, yb, plan, meta = B8.build_probe_ab2b_variant()
    if _sha(elfb) != B8.AB2B_ELF_SHA256:
        raise ProbeP0BError("B8 source ELF sha mismatch")
    if _sha(xb) != P0B_INPUT_SHA256:
        raise ProbeP0BError("B8 source input sha mismatch")
    if _sha(yb) != P0B_EXPECTED_SHA256:
        raise ProbeP0BError("B8 source expected sha mismatch")
    if _sha(plan.encode()) != B8.AB2B_PLAN_SHA256:
        raise ProbeP0BError("B8 source plan sha mismatch")
    if meta.get("sha256") != B8.AB2B_ELF_SHA256:
        raise ProbeP0BError("B8 source meta ELF sha mismatch")
    return {"elfb": elfb, "xb": xb, "yb": yb, "plan": plan, "meta": meta}


def _probe_p0b_geometry_fields() -> dict[str, Any]:
    return {
        "A": {"box_rows": P0B_A_BOX_ROWS,
              "box_bytes": B8.AB2B_A_BOX_BYTES,
              "window_start": "0x%04x" % P0B_A_WINDOW_START,
              "window_end": "0x%04x" % P0B_A_WINDOW_END},
        "B": {"box_rows": P0B_B_BOX_ROWS,
              "box_bytes": B8.AB2B_B_BOX_BYTES,
              "window_start": "0x%04x" % P0B_B_WINDOW_START,
              "window_end": "0x%04x" % P0B_B_WINDOW_END},
        "C": {"box_rows": P0B_C_BOX_ROWS,
              "tensor_rows": P0B_C_TENSOR_ROWS,
              "box_bytes": P0B_C_BOX_BYTES,
              "window_start": "0x%04x" % P0B_C_WINDOW_START,
              "window_end": "0x%04x" % P0B_C_WINDOW_END,
              "inferred_box_end": "0x%04x" % P0B_C_BOX_END,
              "f10": "0x%x" % P0B_C_F10,
              "c_setup_unchanged": True},
        "shared": "0x%x" % P0B_SHARED,
        "dispatch": P0B_DISPATCH,
        "K": P0B_K,
        "assertions": {
            "B_box_0x4000": B8.AB2B_B_BOX_BYTES == 0x4000,
            "B_window_moved_to_0x8000": P0B_B_WINDOW_START == 0x8000,
            "B_end_below_shared": P0B_B_WINDOW_END < P0B_SHARED,
            "A_C_windows_unchanged": (
                P0B_A_WINDOW_START == 0 and P0B_A_WINDOW_END == 0x800
                and P0B_C_WINDOW_START == 0x4000
                and P0B_C_WINDOW_END == 0x4800),
            "C_box2_0x1000": P0B_C_BOX_BYTES == 0x1000,
            "C_box2_end_0x5000": P0B_C_BOX_END == 0x5000,
            "C_box2_below_B": P0B_C_BOX_END <= P0B_B_WINDOW_START,
            "C_box2_beyond_declared_window": (
                P0B_C_BOX_END > P0B_C_WINDOW_END),
            "windows_pairwise_disjoint": not check_probe_p0b_geometry(),
            "dispatch_1": P0B_DISPATCH == 1,
            "K_8_static_unroll": P0B_K == 8,
        },
    }


def _probe_p0b_plan_fields() -> dict[str, Any]:
    return {
        "dispatch": P0B_DISPATCH,
        "block": P0B_BLOCK,
        "shared": "0x%x" % P0B_SHARED,
        "traversal": 0,
        "geometry": dict(P0B_TMA_GEOMETRY),
        "box_rows": {"a": P0B_A_BOX_ROWS, "b": P0B_B_BOX_ROWS,
                     "c": P0B_C_BOX_ROWS},
        "tensor_rows": {"a": P0B_A_TENSOR_ROWS, "b": P0B_B_TENSOR_ROWS,
                        "c": P0B_C_TENSOR_ROWS},
        "args": list(P0B_PLAN_ARGS),
        "buffer_lines": list(P0B_PLAN_BUFFER_LINES),
        "launch": P0B_LAUNCH,
    }


def _probe_p0b_meta(b8: dict[str, Any], plan: str) -> dict[str, Any]:
    elfb = b8["elfb"]
    xb = b8["xb"]
    yb = b8["yb"]
    b8_meta = b8["meta"]
    elf_sha = _sha(elfb)
    plan_sha = _sha(plan.encode())
    return {
        "probe": P0B_PROBE,
        "stage": P0B_STAGE,
        "template": P0B_TEMPLATE,
        "contract_name": P0B_CONTRACT_NAME,
        "device_verified": False,
        "elf_name": P0B_ELF_TOKEN,
        "kernel": P0B_KERNEL,
        "module": P0B_MODULE,
        "sha256": elf_sha,
        "plan_name": P0B_STEM + ".xkg",
        "plan_sha256": plan_sha,
        "input_name": P0B_STEM + ".input.bin",
        "input_sha256": _sha(xb),
        "input_bytes": len(xb),
        "expected_name": P0B_STEM + ".expected.bin",
        "expected_sha256": _sha(yb),
        "expected_bytes": len(yb),
        "compare_bytes": P0B_COMPARE_BYTES,
        "compare_range": "out[0:2048]",
        "valid_output_bytes": P0B_VALID_OUTPUT_BYTES,
        "output_bytes": P0B_OUTPUT_BYTES,
        "contract_rows": list(P0B_CONTRACT_ROWS),
        "undefined_rows": list(P0B_UNDEFINED_ROWS),
        "expected_zero_rows": list(P0B_EXPECTED_ZERO_ROWS),
        "words": P0B_WORDS,
        "word_bytes": P0B_WORDS * 8,
        "reuses": {
            "elf": "P2-AB2b-B8",
            "elf_sha256": B8.AB2B_ELF_SHA256,
            "elf_bytes": len(elfb),
            "elf_identical_bytes": bool(
                _sha(elfb) == B8.AB2B_ELF_SHA256),
            "input": "P2-AB2b-B8",
            "input_sha256": P0B_INPUT_SHA256,
            "input_identical_bytes": bool(
                _sha(xb) == P0B_INPUT_SHA256),
            "expected": "P2-AB2b-B8",
            "expected_sha256": P0B_EXPECTED_SHA256,
            "expected_identical_bytes": bool(
                _sha(yb) == P0B_EXPECTED_SHA256),
            "b8_plan_sha256": B8.AB2B_PLAN_SHA256,
            "plan_derived_from": "P2-AB2b-B8 plan",
            "semantic_plan_diff": "only C TMA arg "
                                  "512,1,1:512,8,1,1:512,1,1,1 -> "
                                  "512,2,1:512,8,1,1:512,2,1,1",
            "comments": "P0-B header/marker newly authored; no B8 marker "
                        "string retained",
        },
        "geometry": _probe_p0b_geometry_fields(),
        "window_change": {
            "B_stock_start": "0x%04x" % B8.AB2B_STOCK_B_WINDOW_START,
            "B_new_start": "0x%04x" % B8.AB2B_B_WINDOW_START,
            "B_window_word": "0xd2000f0100008000",
            "A_window_word_unchanged": "0xf00000000001b010",
            "B_f00_unchanged": "0xf000000000000010",
            "C_window_unchanged": "0x%016x" % P0B_C_WINDOW_WORD,
            "C_f10_unchanged": "0x%016x" % P0B_C_F10_WORD,
            "C_window_start": "0x%04x" % P0B_C_WINDOW_START,
            "C_window_end_declared_elf": "0x%04x" % P0B_C_WINDOW_END,
            "C_box2_inferred_end": "0x%04x" % P0B_C_BOX_END,
            "c_setup_unchanged": True,
        },
        "plan": _probe_p0b_plan_fields(),
        "word_binding": b8_meta.get("word_binding"),
        "abi": b8_meta.get("abi"),
        "semantics": (
            "same kernel semantics as B8: C[0,i] = sequential k=0..7 f32 "
            "accumulate of A[0,k]*B[k,i]; MUL then ADD (two roundings, no "
            "FMA); A[0,k]=2^k; B[k,i]=(k+1)*B0[i]; only C row0 is in the "
            "contract compare range (2048 B)"),
        "oracle": (
            "row0: acc=+0.0f; for k in 0..7: prod=rn_f32(2^k * B[k,i]); "
            "acc=rn_f32(acc+prod); expected=C row0 512 f32 little-endian "
            "(2048 B); rows1..7 are expected zero/unwritten and are "
            "recorded outside the contract compare range"),
        "input_seed": B8.AB2B_INPUT_SEED,
        "input_layout": {
            "A": "bytes [0,16384) = 8x512 f32; A[0,k]=2^k (k=0..7); "
                 "other A entries +0.0f",
            "B": "bytes [16384,32768) = 8x512 f32; B[k,i]=f32((k+1)*B0[i]); "
                 "B0 from seed 20261230 with edge lanes",
        },
        "changes_from_b8": {
            "elf_sha_unchanged": _sha(elfb) == B8.AB2B_ELF_SHA256,
            "input_sha_unchanged": _sha(xb) == P0B_INPUT_SHA256,
            "expected_sha_unchanged": _sha(yb) == P0B_EXPECTED_SHA256,
            "semantic_lines_only_c_tma_arg_changed": True,
            "c_tma_old": B8.AB2B_TMA_GEOMETRY["c"],
            "c_tma_new": P0B_TMA_GEOMETRY["c"],
            "a_tma_unchanged": P0B_TMA_GEOMETRY["a"]
                               == B8.AB2B_TMA_GEOMETRY["a"],
            "b_tma_unchanged": P0B_TMA_GEOMETRY["b"]
                               == B8.AB2B_TMA_GEOMETRY["b"],
            "launch_unchanged": P0B_LAUNCH == B8.AB2B_LAUNCH,
            "elf_window_and_f10_unchanged": True,
        },
        "guard": {
            "status": "registered_exact_plan",
            "contract": P0B_CONTRACT_NAME,
            "template": P0B_TEMPLATE,
            "marker": P0B_MARKER,
            "plan_sha256": plan_sha,
            "elf_sha256": elf_sha,
            "waiver": "reuses B8 exact-SHA reviewed P1 waiver (waived=18; "
                      "--no-waiver FAIL 18)",
        },
        "contract_uniqueness": {
            "elf_sha_to_template_contract": {
                B8.AB2B_ELF_SHA256: B8.AB2B_TEMPLATE,
            },
            "plan_sha_to_plan_contract": {
                plan_sha: P0B_CONTRACT_NAME,
            },
            "p0b_template_contract": P0B_TEMPLATE,
            "p0b_marker": P0B_MARKER,
            "note": "shared B8 ELF SHA maps uniquely to the B8 template "
                    "contract; P0-B is selected by exact plan SHA + marker "
                    "and has its own non-waivable PLAN_AB2B_P0B_* checks",
        },
        "deviations_from_design": [
            "P0-B header comments and marker P2-AB2b-P0B are newly authored "
            "(the B8 marker string must not remain in the P0-B plan); the "
            "five semantic plan lines are derived from the B8 plan with "
            "exactly the C TMA arg changed",
            "C box rows=2 makes the inferred C range [0x4000,0x5000) while "
            "the unchanged ELF C window immediate stays [0x4000,0x4800) and "
            "C f10 stays 0x1006; this mismatch is the probe variable",
            "rows1..7 are outside the contract compare range but are checked "
            "for zero/unwritten as probe evidence; a nonzero injected row "
            "fails closed for contract revision",
        ],
        "risks": [
            "P3[1]=2 for C is only an inference from Q55/Q88 family "
            "behavior; Q88 records no stock C box>1 static template and "
            "f10 bits 3:1 are the setup mode; Q89 is still in progress",
            "C_SETUP/f10 (0x1006) and the C window immediate (0x4000/"
            "0x4800) are deliberately unchanged; if the hardware honors "
            "box2 the C write range may reach 0x5000 inside the 16384 B C "
            "buffer but beyond the declared C window",
            "row0 mismatch or hang/timeout would mean the plan-only C box2 "
            "hypothesis is unsupported; rows1..7 nonzero would mean a "
            "write appeared outside the expected zero rows and requires "
            "contract revision",
            "any failure is fail-closed and never retried; no device "
            "execution in this offline phase (single window requires "
            "separate lead approval)",
        ],
    }


def probe_p0b_check_contract_meta(meta: dict) -> list[str]:
    issues: list[str] = []

    def need(cond: bool, msg: str) -> None:
        if not cond:
            issues.append(msg)

    need(meta.get("probe") == P0B_PROBE, "probe field")
    need(meta.get("stage") == P0B_STAGE, "stage field")
    need(meta.get("template") == P0B_TEMPLATE, "template field")
    need(meta.get("contract_name") == P0B_CONTRACT_NAME, "contract_name")
    need(meta.get("device_verified") is False, "device_verified must be false")
    need(meta.get("kernel") == P0B_KERNEL, "kernel name")
    need(meta.get("elf_name") == P0B_ELF_TOKEN, "elf token")
    need(meta.get("words") == P0B_WORDS, "word count != 192")
    need(meta.get("word_bytes") == P0B_WORDS * 8, "word bytes")
    need(meta.get("sha256") == P0B_ELF_SHA256, "ELF sha mismatch")
    need(meta.get("plan_sha256") == P0B_PLAN_SHA256, "plan sha mismatch")
    need(meta.get("input_sha256") == P0B_INPUT_SHA256,
         "input sha must match B8")
    need(meta.get("expected_sha256") == P0B_EXPECTED_SHA256,
         "expected sha must match B8")
    need(meta.get("input_bytes") == P0B_INPUT_BYTES, "input bytes")
    need(meta.get("expected_bytes") == P0B_EXPECTED_BYTES, "expected bytes")
    need(meta.get("compare_bytes") == P0B_COMPARE_BYTES, "compare bytes")
    need(meta.get("compare_range") == "out[0:2048]", "compare range")
    need(meta.get("valid_output_bytes") == P0B_VALID_OUTPUT_BYTES,
         "valid output bytes")
    need(meta.get("output_bytes") == P0B_OUTPUT_BYTES, "output bytes")
    need(meta.get("contract_rows") == [0], "contract rows must be [0]")
    need(meta.get("undefined_rows") == [1, 2, 3, 4, 5, 6, 7],
         "rows1..7 must be outside contract compare range")
    need(meta.get("expected_zero_rows") == [1, 2, 3, 4, 5, 6, 7],
         "rows1..7 must be expected zero/unwritten")
    need(meta.get("input_seed") == B8.AB2B_INPUT_SEED,
         "input seed must match B8")
    reuses = meta.get("reuses", {})
    need(reuses.get("elf_sha256") == B8.AB2B_ELF_SHA256,
         "reused ELF sha")
    need(reuses.get("elf_identical_bytes") is True,
         "reused ELF must be byte-identical")
    need(reuses.get("input_sha256") == P0B_INPUT_SHA256,
         "reused input sha")
    need(reuses.get("input_identical_bytes") is True,
         "reused input must be byte-identical")
    need(reuses.get("expected_sha256") == P0B_EXPECTED_SHA256,
         "reused expected sha")
    need(reuses.get("expected_identical_bytes") is True,
         "reused expected must be byte-identical")
    need(reuses.get("b8_plan_sha256") == B8.AB2B_PLAN_SHA256,
         "source B8 plan sha")
    geo = meta.get("geometry", {})
    need(geo.get("B", {}).get("box_bytes") == 0x4000, "B box bytes")
    need(geo.get("B", {}).get("window_start") == "0x8000", "B window start")
    need(geo.get("B", {}).get("window_end") == "0xc000", "B window end")
    need(geo.get("A", {}).get("window_start") == "0x0000",
         "A window start unchanged")
    need(geo.get("A", {}).get("window_end") == "0x0800",
         "A window end unchanged")
    need(geo.get("C", {}).get("window_start") == "0x4000",
         "C window start unchanged")
    need(geo.get("C", {}).get("window_end") == "0x4800",
         "C window end declared unchanged")
    need(geo.get("C", {}).get("box_rows") == 2, "C box rows=2")
    need(geo.get("C", {}).get("box_bytes") == 0x1000,
         "C box bytes 0x1000")
    need(geo.get("C", {}).get("inferred_box_end") == "0x5000",
         "C inferred box end 0x5000")
    need(geo.get("C", {}).get("f10") == "0x1006", "C f10 unchanged")
    need(geo.get("dispatch") == 1, "geometry dispatch")
    need(geo.get("K") == 8, "geometry K")
    for key in ("B_end_below_shared", "A_C_windows_unchanged",
                "C_box2_0x1000", "C_box2_end_0x5000", "C_box2_below_B",
                "C_box2_beyond_declared_window",
                "windows_pairwise_disjoint", "dispatch_1",
                "K_8_static_unroll"):
        need(geo.get("assertions", {}).get(key) is True,
             "geometry assertion %s" % key)
    pw = meta.get("plan", {})
    need(pw.get("dispatch") == 1, "parse dispatch")
    need(pw.get("block") == 512, "parse block")
    need(pw.get("shared") == "0x20000", "parse shared")
    need(pw.get("traversal") == 0, "parse traversal")
    need(pw.get("launch") == P0B_LAUNCH, "parse launch")
    for key in ("a", "b", "c"):
        need(pw.get("geometry", {}).get(key) == P0B_TMA_GEOMETRY[key],
             "plan geometry %s" % key)
    wb = meta.get("word_binding", {})
    need(wb.get("word_count") == P0B_WORDS, "word_binding count")
    need(wb.get("prefix_words") == 55, "prefix words")
    need(wb.get("body_words") == 72, "body words")
    need(wb.get("suffix_words") == 44, "suffix words")
    need(wb.get("pad_words") == 21, "pad words")
    need(all(k["matches"] for k in wb.get("key_words", {}).values()),
         "key words binding")
    need(wb.get("B_window_moved_in_kernel") is True, "B window kernel")
    need(wb.get("C_window_unchanged_in_kernel") is True, "C window kernel")
    need(wb.get("check_probe_ab2b_words_clean") is True, "words clean")
    changes = meta.get("changes_from_b8", {})
    need(changes.get("elf_sha_unchanged") is True, "ELF unchanged")
    need(changes.get("input_sha_unchanged") is True, "input unchanged")
    need(changes.get("expected_sha_unchanged") is True, "expected unchanged")
    need(changes.get("semantic_lines_only_c_tma_arg_changed") is True,
         "only C TMA arg changed")
    need(changes.get("c_tma_old") == B8.AB2B_TMA_GEOMETRY["c"],
         "C TMA old")
    need(changes.get("c_tma_new") == P0B_TMA_GEOMETRY["c"], "C TMA new")
    need(changes.get("a_tma_unchanged") is True, "A TMA unchanged")
    need(changes.get("b_tma_unchanged") is True, "B TMA unchanged")
    need(changes.get("launch_unchanged") is True, "launch unchanged")
    need(changes.get("elf_window_and_f10_unchanged") is True,
         "ELF window/f10 unchanged")
    uniq = meta.get("contract_uniqueness", {})
    need(uniq.get("p0b_template_contract") == P0B_TEMPLATE,
         "contract uniqueness P0-B template")
    need(uniq.get("p0b_marker") == P0B_MARKER, "contract uniqueness marker")
    need((uniq.get("elf_sha_to_template_contract") or {}).get(
        B8.AB2B_ELF_SHA256) == B8.AB2B_TEMPLATE,
        "B8 ELF SHA must map uniquely to the B8 template contract")
    need((uniq.get("plan_sha_to_plan_contract") or {}).get(
        meta.get("plan_sha256")) == P0B_CONTRACT_NAME,
        "P0-B plan SHA must map uniquely to P0-B plan")
    need(P0B_PLAN_SHA256 != B8.AB2B_PLAN_SHA256,
         "P0-B plan SHA must differ from B8 plan SHA")
    return issues


def probe_p0b_contract(meta: dict) -> dict[str, Any]:
    return {
        "name": P0B_CONTRACT_NAME,
        "template": P0B_TEMPLATE,
        "probe": P0B_PROBE,
        "device_verified": False,
        "validator": "tools/xmnpu_guard.py plan --summary --elf-root",
        "elf_sha256": P0B_ELF_SHA256,
        "reuses_elf_of": B8.AB2B_CONTRACT_NAME,
        "reuses_input_of": B8.AB2B_CONTRACT_NAME,
        "reuses_expected_of": B8.AB2B_CONTRACT_NAME,
        "plan_sha256": P0B_PLAN_SHA256,
        "marker": P0B_MARKER,
        "input_seed": B8.AB2B_INPUT_SEED,
        "input_bytes": P0B_INPUT_BYTES,
        "expected_bytes": P0B_EXPECTED_BYTES,
        "compare_bytes": P0B_COMPARE_BYTES,
        "compare_range": "out[0:2048]",
        "valid_output_bytes": P0B_VALID_OUTPUT_BYTES,
        "output_bytes": P0B_OUTPUT_BYTES,
        "contract_rows": list(P0B_CONTRACT_ROWS),
        "undefined_rows": list(P0B_UNDEFINED_ROWS),
        "expected_zero_rows": list(P0B_EXPECTED_ZERO_ROWS),
        "word_count": P0B_WORDS,
        "word_bytes": P0B_WORDS * 8,
        "semantics": meta.get("semantics"),
        "oracle": meta.get("oracle"),
        "geometry": meta.get("geometry"),
        "changes_from_b8": meta.get("changes_from_b8"),
        "risks": meta.get("risks"),
        "deviations_from_design": meta.get("deviations_from_design"),
        "contract_uniqueness": meta.get("contract_uniqueness"),
        "guard": meta.get("guard"),
        "sha256": {
            "elf": meta.get("sha256"),
            "plan": meta.get("plan_sha256"),
            "input": meta.get("input_sha256"),
            "expected": meta.get("expected_sha256"),
            "meta": _sha(json.dumps(meta, indent=2, sort_keys=True).encode()),
        },
    }


def build_probe_p0b_variant() -> tuple[bytes, bytes, bytes, str, dict]:
    b8 = _b8_source_meta()
    elfb, xb, yb = b8["elfb"], b8["xb"], b8["yb"]
    if _sha(elfb) != P0B_ELF_SHA256:
        raise ProbeP0BError("P0-B ELF sha256 %s != pinned B8 %s"
                            % (_sha(elfb), P0B_ELF_SHA256))
    plan = derive_probe_p0b_plan(b8["plan"])
    plan_issues = check_probe_p0b_plan(plan, P0B_ELF_TOKEN)
    if plan_issues:
        raise ProbeP0BError("P0-B plan check failed: "
                            + "; ".join(plan_issues))
    plan_sha = _sha(plan.encode())
    if not P0B_PLAN_SHA256 or P0B_PLAN_SHA256 == "PLACEHOLDER_SET_AFTER_FIRST_DERIVE":
        raise ProbeP0BError("P0B_PLAN_SHA256 is not pinned yet")
    if plan_sha != P0B_PLAN_SHA256:
        raise ProbeP0BError("P0-B plan sha256 %s != pinned reviewed %s"
                            % (plan_sha, P0B_PLAN_SHA256))
    geo_issues = check_probe_p0b_geometry()
    if geo_issues:
        raise ProbeP0BError("P0-B geometry check failed: "
                            + "; ".join(geo_issues))
    meta = _probe_p0b_meta(b8, plan)
    meta_issues = probe_p0b_check_contract_meta(meta)
    if meta_issues:
        raise ProbeP0BError("P0-B meta check failed: "
                            + "; ".join(meta_issues))
    before = json.loads(json.dumps(meta))
    meta["contract"] = probe_p0b_contract(meta)
    after = json.loads(json.dumps(meta))
    if before["sha256"] != after["sha256"] or \
            before["plan_sha256"] != after["plan_sha256"]:
        raise ProbeP0BError("contract digest changed on round trip")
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


def _write_probe_p0b_files(out_dir: str, meta: dict, elfb: bytes,
                           xb: bytes, yb: bytes, plan: str) -> None:
    payloads = _artifact_payloads(meta, elfb, xb, yb, plan)
    for name, data in payloads.items():
        with open(os.path.join(out_dir, name), "wb") as fh:
            fh.write(data)


def check_probe_p0b_artifacts(out_dir: str | None = None) -> list[str]:
    out_dir = out_dir or P0B_DIR_DEFAULT
    issues: list[str] = []
    if not os.path.isdir(out_dir):
        return ["artifact directory missing: %s" % out_dir]
    try:
        elfb, xb, yb, plan, meta = build_probe_p0b_variant()
    except ProbeP0BError as e:
        return ["P0-B build failed: %s" % e]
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
        if _sha(got) != _sha(data):
            issues.append("artifact %s SHA-256 differs from fresh build"
                          % name)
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


def emit_probe_p0b(out_dir: str | None = None) -> dict:
    out_dir = out_dir or P0B_DIR_DEFAULT
    os.makedirs(out_dir, exist_ok=True)
    elfb, xb, yb, plan, meta = build_probe_p0b_variant()
    _write_probe_p0b_files(out_dir, meta, elfb, xb, yb, plan)
    payloads = _artifact_payloads(meta, elfb, xb, yb, plan)
    names = sorted(payloads)
    lines = ["%s  %s" % (_sha(payloads[n]), n) for n in names]
    with open(os.path.join(out_dir, "SHA256SUMS"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return meta


def load_probe_p0b_meta(out_dir: str | None = None) -> dict:
    path = os.path.join(out_dir or P0B_DIR_DEFAULT, "meta.json")
    with open(path) as fh:
        return json.load(fh)


def _summary(meta: dict) -> str:
    return (
        "AB2bP0B words=%d word_bytes=%d kernel=%s elf=%s sha256=%s plan=%s "
        "plan_sha256=%s input_sha256=%s expected_sha256=%s input_bytes=%d "
        "expected_bytes=%d compare_bytes=%d output_bytes=%d dispatch=%d "
        "C_window=[%s,%s) C_box=0x%x C_inferred_box_end=%s rows=1+7(zero-"
        "check)"
        % (meta["words"], meta["word_bytes"], meta["kernel"],
           meta["elf_name"], meta["sha256"], meta["plan_name"],
           meta["plan_sha256"], meta["input_sha256"],
           meta["expected_sha256"], meta["input_bytes"],
           meta["expected_bytes"], meta["compare_bytes"],
           meta["output_bytes"], meta["plan"]["dispatch"],
           meta["geometry"]["C"]["window_start"],
           meta["geometry"]["C"]["window_end"],
           meta["geometry"]["C"]["box_bytes"],
           meta["geometry"]["C"]["inferred_box_end"]))


def _run_guard(out_dir: str, meta: dict,
               no_waiver: bool = False) -> tuple[int, str]:
    """Run guard's plan summary check strictly; read-only, never registers."""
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
        description="P2-AB2b-P0B: C box rows=2 plan-only probe on the reused "
                    "B8 192-word ELF (offline, device NOT RUN)")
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
                    help="output directory (default: %s)" % P0B_DIR_DEFAULT)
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
            meta = emit_probe_p0b(args.out_dir)
        elif args.check:
            out_dir = args.out_dir or P0B_DIR_DEFAULT
            issues = check_probe_p0b_artifacts(out_dir)
            if issues:
                print("AB2bP0B CHECK: FAIL (%d issues)" % len(issues))
                for issue in issues:
                    print("  - " + issue)
                return 1
            meta = load_probe_p0b_meta(out_dir)
            print("AB2bP0B CHECK: OK (artifacts/recipe)")
            rc, guard_out = _run_guard(out_dir, meta)
            if guard_out:
                print(guard_out, end="" if guard_out.endswith("\n") else "\n")
            ok = (rc == 0
                  and re.search(r"PASS \(strict=True errors=0 .*waived=18\b",
                                guard_out) is not None)
            if not ok:
                print("AB2bP0B GUARD: FAIL (strict precheck)")
                return 1
            rc_neg, neg_out = _run_guard(out_dir, meta, no_waiver=True)
            neg_ok = (rc_neg != 0
                      and re.search(r"FAIL \(strict=True errors=18\b",
                                    neg_out) is not None)
            if neg_out:
                print(neg_out, end="" if neg_out.endswith("\n") else "\n")
            if not neg_ok:
                print("AB2bP0B GUARD: FAIL (--no-waiver negative != 18)")
                return 1
            print("AB2bP0B GUARD: PASS (strict precheck; --no-waiver "
                  "negative=18 FAIL; contract=%s)" % P0B_CONTRACT_NAME)
        elif args.dry_run:
            _, _, _, _, meta = build_probe_p0b_variant()
            print("AB2bP0B DRY-RUN: OK (built in memory; no files written, "
                  "no adb)")
        elif args.list:
            meta = load_probe_p0b_meta(args.out_dir)
        else:
            _, _, _, _, meta = build_probe_p0b_variant()
    except (ProbeP0BError, OSError, ValueError) as e:
        print("AB2bP0B ERROR: %s" % e, file=sys.stderr)
        return 1
    print(_summary(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
