#!/usr/bin/env python3
"""P2-AB2b-P0A V1/V3/V2: single-word f00/f10 differential probes.

Design source (offline spec, not device approval):
  notes/xmnpu-p2-ab2b-p0-design-pack.md, ``实现级补丁`` (commit 43c3cb8):
    V1: B f00 word[49] 0xF000000000000010 -> 0xF00000000001B010
    V3: A f00 word[34] 0xF00000000001B010 -> 0xF000000000000010
    V2: C f10 word[154] 0xF100000000001006 -> 0xF10000000000100C

Every variant is the exact 192-word B8 ELF with ONE descriptor control word
changed.  Geometry, VMEM windows, input and expected row0 are unchanged from
B8, but each new ELF has a new SHA and therefore a new ELF filename.  A plan
binds the ELF filename, kernel and marker, so each variant generates its own
new plan (new ELF filename token + new P0-A marker + new plan contract); the
B8 plan is NOT reused.  The new ELF bytes carry an independent SHA-256; the
guard selects the variant by that ELF SHA / marker and binds it to a new
per-variant template contract and new per-variant plan SHA.

V2 (C f10 word[154] bits3:1 3 -> 6, C_SETUP mode 3 -> 6) is kept offline
but marked DEFERRED / NOT SCHEDULABLE: mode 6 may use a 24-word C_SETUP
instead of 23 words and its f10 semantics remain inferred, so it must not be
scheduled for a device window until a separate safety review approves it.
V1/V3 remain schedulable only after lead approval of one window each.

The expected C row0 (2048 B) is the B8 oracle output.  For V2 the f10
mode switch is a declared pending hypothesis, not a fabricated expectation.

Offline only: this module never touches the device and never runs the
device runner.  All PLAN_AB2B_P0A_* guard codes are non-waivable.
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

import xmnpu_asm as A
import xmnpu_elf as E
import xmnpu_p2_gemm_ab2 as AB2
import xmnpu_p2_tma_probe_ab2b as B8


class ProbeP0AError(Exception):
    """P0-A recipe or artifact error."""


P0A_STAGE = "P2-AB2b-P0A"

# Per-variant identity.  word index/value pairs come from the design pack.
P0A_VARIANTS: dict[str, dict[str, Any]] = {
    "V1": {
        "dir": "ab2b_p0a_v1",
        "marker": "P2-AB2b-P0A-V1",
        "contract": "tma_probe_ab2b_p0a_v1_f32",
        "plan_contract": "tma_probe_ab2b_p0a_v1_f32_plan",
        "word": 49,
        "old": 0xF000000000000010,
        "new": 0xF00000000001B010,
        "field": "B f00 (bits17:16 etc. role/type encoding)",
        "elf_sha256":
            "71789d7c80abd8c792375f9365d161472fd8b300e9703fd032def86fd7108f4e",
        "plan_name": "tma_ab2b_p0a_v1_m8k8n512.xkg",
        "plan_sha256": "20c0c45d74cf8f8f8ffe6fb31579076db6ef3f5f109f5d7e17c5de7ab4024bdd",
        "deferred": False,
        "status": "offline_only_pending_lead_approval",
    },
    "V3": {
        "dir": "ab2b_p0a_v3",
        "marker": "P2-AB2b-P0A-V3",
        "contract": "tma_probe_ab2b_p0a_v3_f32",
        "plan_contract": "tma_probe_ab2b_p0a_v3_f32_plan",
        "word": 34,
        "old": 0xF00000000001B010,
        "new": 0xF000000000000010,
        "field": "A f00 (H1 reverse arm)",
        "elf_sha256":
            "1e813f8274ffdd5315de0597b2445cab089e6073e0aa20e3114db4542de39592",
        "plan_name": "tma_ab2b_p0a_v3_m8k8n512.xkg",
        "plan_sha256": "13ca7a42b396e6ac1f7cc0f5b13ce38a1ca594bb2b7dc52285dac7b5b7337e26",
        "deferred": False,
        "status": "offline_only_pending_lead_approval",
    },
    "V2": {
        "dir": "ab2b_p0a_v2",
        "marker": "P2-AB2b-P0A-V2",
        "contract": "tma_probe_ab2b_p0a_v2_f32",
        "plan_contract": "tma_probe_ab2b_p0a_v2_f32_plan",
        "word": 154,
        "old": 0xF100000000001006,
        "new": 0xF10000000000100C,
        "field": "C f10 bits3:1 3 -> 6 (C_SETUP mode 3 -> 6, Q88)",
        "elf_sha256":
            "5a6cbdfc8e168309505d26bc37665c640a6367c3e2c734a6afd6d1431b8afcb4",
        "plan_name": "tma_ab2b_p0a_v2_m8k8n512.xkg",
        "plan_sha256": "141f160943dad4caf6cf735f2799fab1ce94e5cdf8cc9cabc6d0a079db5d2c20",
        "deferred": True,
        "status": "DEFERRED_NOT_SCHEDULABLE",
    },
}
P0A_VARIANT_ORDER = ("V1", "V3", "V2")


def variant_dir(variant: str, out_dir: str | None = None) -> str:
    return out_dir or os.path.join("artifacts", "xmnpu", "p2gemm_static",
                                   P0A_VARIANTS[variant]["dir"])


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def p0a_elf_shas() -> dict[str, str]:
    return {v: P0A_VARIANTS[v]["elf_sha256"] for v in P0A_VARIANT_ORDER}


def p0a_elf_token(variant: str) -> str:
    """New ELF filename for this variant (B8 kernel + prefix of new SHA)."""
    return B8.elf_name_for_sha(P0A_VARIANTS[variant]["elf_sha256"])


def p0a_b8_elf_token() -> str:
    """Original B8 ELF filename token (B8 cross-checks only; each P0-A plan
    binds the variant's own NEW ELF filename)."""
    return B8.elf_name_for_sha(B8.AB2B_ELF_SHA256)


def p0a_plan_name(variant: str) -> str:
    return P0A_VARIANTS[variant]["plan_name"]


def p0a_plan_sha256(variant: str) -> str:
    pin = P0A_VARIANTS[variant]["plan_sha256"]
    if pin == "TO_BE_PINNED":
        raise ProbeP0AError("%s plan SHA is not pinned yet" % variant)
    return pin


def check_probe_p0a_geometry() -> list[str]:
    """P0-A reuses the B8 geometry/windows unchanged."""
    issues = list(B8.check_probe_ab2b_geometry())
    if B8.AB2B_K != 8 or B8.AB2B_C_BOX_ROWS != 1:
        issues.append("B8 geometry is not the expected B box8/C box1 baseline")
    return issues


def check_probe_p0a_words(variant: str, words) -> list[str]:
    """Exactly one word differs from B8; everything else is the B8 recipe."""
    spec = P0A_VARIANTS[variant]
    issues: list[str] = []
    if len(words) != B8.AB2B_TOTAL_WORDS:
        issues.append("word count %d != %d"
                      % (len(words), B8.AB2B_TOTAL_WORDS))
        return issues
    idx = spec["word"]
    if words[idx] != spec["new"]:
        issues.append("%s word[%d]=%#x != target %#x"
                      % (variant, idx, words[idx], spec["new"]))
    restored = list(words)
    restored[idx] = spec["old"]
    b8_words = B8.build_probe_ab2b_words()
    if restored != b8_words:
        first = next(i for i, (x, y) in enumerate(zip(restored, b8_words))
                     if x != y)
        issues.append("%s word[%d] restores to %#x != B8 word %#x "
                      "(not a single-word B8 delta)"
                      % (variant, first, restored[first], b8_words[first]))
    return issues


def build_probe_p0a_words(variant: str) -> list[int]:
    spec = P0A_VARIANTS[variant]
    words = list(B8.build_probe_ab2b_words())
    if words[spec["word"]] != spec["old"]:
        raise ProbeP0AError("%s base word[%d]=%#x != expected %#x"
                            % (variant, spec["word"],
                               words[spec["word"]], spec["old"]))
    words[spec["word"]] = spec["new"]
    issues = check_probe_p0a_words(variant, words)
    if issues:
        raise ProbeP0AError("%s word check failed: %s"
                            % (variant, "; ".join(issues)))
    return words


def build_probe_p0a_elf(variant: str) -> tuple[bytes, list[int]]:
    spec = P0A_VARIANTS[variant]
    words = build_probe_p0a_words(variant)
    asm = A.Asm()
    asm.words_raw(words)
    kd = A.kernel_def(
        B8.AB2B_KERNEL, asm, sreg=AB2.AB2_SREG, vreg=AB2.AB2_VREG,
        arg=AB2.AB2_KERNEL_ARG, dsmem=AB2.AB2_DSMEM_BYTES,
        abi=AB2.AB2_ABI, info=AB2.AB2_KERNEL_INFO,
        control_raw=AB2.AB2_CONTROL_RAW, mode_raw=AB2.AB2_MODE_RAW,
        align=128,
    )
    if len(kd.text) != B8.AB2B_TOTAL_WORDS * 8:
        raise ProbeP0AError("%s kernel text length %d != %d"
                            % (variant, len(kd.text),
                               B8.AB2B_TOTAL_WORDS * 8))
    mbuild = E.MidaElf(module_name=B8.AB2B_MODULE)
    mbuild.syms = [
        E.Sym("", 0, 0, "undef", 0, 0),
        E.Sym(B8.AB2B_MODULE, 4, 0, "abs", 0, 0),
        E.Sym(B8.AB2B_KERNEL, 0x12, 0, "ktext:" + B8.AB2B_KERNEL, 0,
              len(kd.text)),
        E.Sym("llvm.xmnpu.kernel.%s.dsmem" % B8.AB2B_KERNEL, 0x01, 0,
              "bss", 0, AB2.AB2_DSMEM_BYTES),
    ]
    mbuild.kernels = [
        E.Kernel(name=kd.name, text=kd.text, abi=kd.abi, info=kd.info,
                 arg=kd.arg, dsmem=kd.dsmem)
    ]
    elfb = mbuild.build()
    m = E.MidaElf.parse(elfb)
    if len(m.kernels) != 1 or m.kernels[0].name != B8.AB2B_KERNEL:
        raise ProbeP0AError("%s ELF kernel name mismatch" % variant)
    pk = m.kernels[0]
    if (pk.arg != AB2.AB2_KERNEL_ARG or pk.abi != AB2.AB2_ABI
            or pk.info != AB2.AB2_KERNEL_INFO
            or pk.dsmem != AB2.AB2_DSMEM_BYTES):
        raise ProbeP0AError("%s ELF metadata mismatch" % variant)
    if pk.text != b"".join(int(w).to_bytes(8, "little") for w in words):
        raise ProbeP0AError("%s parsed kernel text mismatch" % variant)
    if _sha(elfb) != spec["elf_sha256"]:
        raise ProbeP0AError("%s ELF sha256 %s != pinned %s"
                            % (variant, _sha(elfb), spec["elf_sha256"]))
    return elfb, words


def p0a_plan(variant: str) -> str:
    """New per-variant plan: new ELF filename + P0-A marker + plan contract.

    B8 geometry/args/launch/buffers are unchanged, but the node line binds the
    variant's new ELF filename (new SHA prefix), and the header carries the
    P0-A marker + plan contract.  This plan is NOT the B8 plan and has its
    own pinned SHA-256.
    """
    spec = P0A_VARIANTS[variant]
    elf_name = p0a_elf_token(variant)
    args = " ".join("arg=" + a for a in B8.AB2B_PLAN_ARGS)
    lines = [
        "# xmnpu %s: P0-A single-word differential on the B8 192-word ELF; "
        "B box rows=8 (0x4000 B), K=8 static unroll, single block "
        "(device_verified=false)" % spec["marker"],
        "# variant %s: word[%d] 0x%016x -> 0x%016x; B8 geometry/windows/"
        "input/expected unchanged; plan contract %s"
        % (variant, spec["word"], spec["old"], spec["new"],
           spec["plan_contract"]),
        "# ELF %s sha256=%s; B window [0x8000,0xC000), A [0x0000,0x0800), "
        "C [0x4000,0x4800); device NOT RUN"
        % (elf_name, spec["elf_sha256"]),
    ]
    if spec["deferred"]:
        lines.append(
            "# status: V2 DEFERRED / NOT SCHEDULABLE - C f10 mode bits "
            "3->6 (C_SETUP 23->24 words) pending separate safety review; "
            "do not schedule --run")
    else:
        lines.append(
            "# status: offline only; one device window requires separate "
            "lead + safety approval")
    lines.append(
        "# launch: block=512 dispatch=1 traversal=0 shared=0x20000; "
        "device NOT RUN")
    lines.extend(B8.AB2B_PLAN_BUFFER_LINES)
    lines.append("node n0 %s %s %s %s"
                 % (elf_name, B8.AB2B_KERNEL, args, B8.AB2B_LAUNCH))
    return "\n".join(lines) + "\n"


def p0a_input() -> bytes:
    return B8.make_probe_ab2b_input()


def p0a_expected() -> bytes:
    """B8 row0 2048 B expected oracle, reused unchanged."""
    xb = p0a_input()
    yb = B8.simulate_probe_ab2b(xb).astype("<f4").tobytes()
    if len(yb) != B8.AB2B_EXPECTED_BYTES:
        raise ProbeP0AError("expected bytes %d != %d"
                            % (len(yb), B8.AB2B_EXPECTED_BYTES))
    return yb


def _plan_fields() -> dict[str, Any]:
    return {
        "dispatch": B8.AB2B_DISPATCH,
        "block": B8.AB2B_BLOCK,
        "shared": "0x%x" % B8.AB2B_SHARED,
        "traversal": 0,
        "geometry": dict(B8.AB2B_TMA_GEOMETRY),
        "box_rows": {"a": B8.AB2B_A_BOX_ROWS, "b": B8.AB2B_B_BOX_ROWS,
                     "c": B8.AB2B_C_BOX_ROWS},
        "tensor_rows": {"a": B8.AB2B_A_TENSOR_ROWS,
                        "b": B8.AB2B_B_TENSOR_ROWS,
                        "c": B8.AB2B_C_TENSOR_ROWS},
        "args": list(B8.AB2B_PLAN_ARGS),
        "buffer_lines": list(B8.AB2B_PLAN_BUFFER_LINES),
    }


def _geometry_fields() -> dict[str, Any]:
    return {
        "A": {"box_bytes": B8.AB2B_A_BOX_BYTES,
              "window_start": "0x%04x" % B8.AB2B_A_WINDOW_START,
              "window_end": "0x%04x" % B8.AB2B_A_WINDOW_END},
        "B": {"box_bytes": B8.AB2B_B_BOX_BYTES,
              "window_start": "0x%04x" % B8.AB2B_B_WINDOW_START,
              "window_end": "0x%04x" % B8.AB2B_B_WINDOW_END},
        "C": {"box_bytes": B8.AB2B_C_BOX_BYTES,
              "window_start": "0x%04x" % B8.AB2B_C_WINDOW_START,
              "window_end": "0x%04x" % B8.AB2B_C_WINDOW_END},
        "shared": "0x%x" % B8.AB2B_SHARED,
        "windows_pairwise_disjoint": not check_probe_p0a_geometry(),
    }


def _probe_p0a_meta(variant: str, elfb: bytes, xb: bytes, yb: bytes,
                    plan: str, words: list[int]) -> dict[str, Any]:
    spec = P0A_VARIANTS[variant]
    return {
        "probe": spec["marker"],
        "stage": P0A_STAGE,
        "marker": spec["marker"],
        "variant": variant,
        "kernel": B8.AB2B_KERNEL,
        "module": B8.AB2B_MODULE,
        "contract": spec["plan_contract"],
        "template_contract": spec["contract"],
        "plan_contract": spec["plan_contract"],
        "elf_name": p0a_elf_token(variant),
        "elf_sha256": _sha(elfb),
        "elf_bytes": len(elfb),
        "elf_token_note": (
            "new per-variant ELF filename (B8 kernel + new SHA prefix; Q93: "
            "the plan node binds the ELF filename, so the B8 plan cannot be "
            "reused); ELF bytes are the B8 192-word kernel with one word "
            "changed"),
        "plan_name": p0a_plan_name(variant),
        "plan_sha256": _sha(plan.encode()),
        "plan_basis": (
            "new per-variant plan (Q93): B8 geometry/args/launch/buffers "
            "unchanged, but new ELF filename token + P0-A marker + plan "
            "contract; not the B8 plan"),
        "input_name": B8.AB2B_STEM + ".input.bin",
        "input_sha256": _sha(xb),
        "input_bytes": len(xb),
        "input_basis": "B8 input reused byte-for-byte (32768 B, seed 20261230)",
        "expected_name": B8.AB2B_STEM + ".expected.bin",
        "expected_sha256": _sha(yb),
        "expected_bytes": len(yb),
        "expected_basis": (
            "B8 row0 2048 B oracle reused; V2 f10 mode switch is declared "
            "pending-window (may differ if modes are not interchangeable), "
            "not fabricated"),
        "compare_bytes": B8.AB2B_COMPARE_BYTES,
        "compare_range": "out[0:2048]",
        "diagnostic_bytes": B8.AB2B_C_BYTES,
        "diagnostic_range": "out[0:16384] (rows 0..7 NaN/Inf/zero diagnostics)",
        "output_bytes": B8.AB2B_C_BYTES,
        "words": len(words),
        "word_bytes": len(words) * 8,
        "word_change": {
            "index": spec["word"],
            "old": "0x%016x" % spec["old"],
            "new": "0x%016x" % spec["new"],
            "field": spec["field"],
            "single_variable": True,
        },
        "plan": _plan_fields(),
        "geometry": _geometry_fields(),
        "device_verified": False,
        "device_window_approved": False,
        "deferred": bool(spec["deferred"]),
        "device_schedulable": not bool(spec["deferred"]),
        "status": spec["status"],
        "risk": ("V1/V3: medium, in-bounds unknown f00 high-field semantics; "
                 "V2: medium-high, C_SETUP mode 3 -> 6; V2 deferred/not "
                 "schedulable pending separate safety review"),
    }


def probe_p0a_contract(meta: dict) -> dict[str, Any]:
    keys = ("probe", "marker", "variant", "kernel", "contract",
            "template_contract", "elf_name", "elf_sha256", "plan_name",
            "plan_sha256", "input_name", "input_sha256", "expected_name",
            "expected_sha256", "compare_bytes", "compare_range",
            "diagnostic_bytes", "word_change", "plan", "geometry",
            "device_verified", "deferred", "device_schedulable", "status")
    out = {k: meta[k] for k in keys}
    out["elf_sha_note"] = meta["elf_token_note"]
    return out


def probe_p0a_check_contract_meta(variant: str, meta: dict) -> list[str]:
    spec = P0A_VARIANTS[variant]
    issues: list[str] = []

    def need(cond: bool, msg: str) -> None:
        if not cond:
            issues.append(msg)

    need(meta["probe"] == spec["marker"], "probe marker mismatch")
    need(meta["marker"] == spec["marker"], "marker mismatch")
    need(meta["variant"] == variant, "variant mismatch")
    need(meta["kernel"] == B8.AB2B_KERNEL, "kernel mismatch")
    need(meta["contract"] == spec["plan_contract"], "contract mismatch")
    need(meta["template_contract"] == spec["contract"],
         "template contract mismatch")
    need(meta["elf_name"] == p0a_elf_token(variant), "elf name mismatch")
    need(meta["elf_sha256"] == spec["elf_sha256"], "elf sha mismatch")
    need(meta["plan_name"] == p0a_plan_name(variant), "plan name mismatch")
    need(meta["plan_sha256"] == p0a_plan_sha256(variant),
         "plan sha mismatch")
    need(meta["input_sha256"] ==
         "b1e6cee6d7284a089a82b41896b34fd351e2f2af513752c9bf73343051d613b0",
         "input sha mismatch")
    need(meta["expected_sha256"] ==
         "0f858de63d1e6c7cd0c4294899d6afb66ebd4ce7bfd36e3b058c5d39871173f2",
         "expected sha mismatch")
    need(meta["input_bytes"] == 32768, "input bytes")
    need(meta["expected_bytes"] == 2048, "expected bytes")
    need(meta["compare_bytes"] == 2048, "compare bytes")
    need(meta["diagnostic_bytes"] == 16384, "diagnostic bytes")
    need(meta["word_change"]["index"] == spec["word"], "word index")
    need(meta["word_change"]["old"] == "0x%016x" % spec["old"],
         "word old value")
    need(meta["word_change"]["new"] == "0x%016x" % spec["new"],
         "word new value")
    need(meta["words"] == 192, "word count")
    need(meta["plan"] == _plan_fields(), "plan fields")
    need(meta["geometry"] == _geometry_fields(), "geometry fields")
    need(meta["device_verified"] is False, "device_verified must be false")
    need(meta["device_window_approved"] is False,
         "device_window_approved must be false")
    need(meta["deferred"] is bool(spec["deferred"]), "deferred mismatch")
    need(meta["device_schedulable"] is (not bool(spec["deferred"])),
         "device_schedulable mismatch")
    need(meta["status"] == spec["status"], "status mismatch")
    plan = meta.get("plan_text")
    if plan is not None:
        need(plan == p0a_plan(variant), "plan text differs from recipe")
        need(spec["marker"] in plan, "plan missing marker")
        need(p0a_elf_token(variant) in plan, "plan missing ELF filename")
        need(spec["plan_contract"] in plan, "plan missing plan contract")
        need(B8.AB2B_MARKER not in plan, "plan still carries B8 marker")
    return issues


def build_probe_p0a_variant(variant: str) -> tuple[bytes, bytes, bytes, str,
                                                    dict]:
    if variant not in P0A_VARIANTS:
        raise ProbeP0AError("unknown variant %r" % variant)
    spec = P0A_VARIANTS[variant]
    elfb, words = build_probe_p0a_elf(variant)
    xb = p0a_input()
    yb = p0a_expected()
    plan = p0a_plan(variant)
    if plan != p0a_plan(variant):
        raise ProbeP0AError("P0-A plan recipe is not deterministic")
    for needle, what in ((spec["marker"], "marker"),
                         (p0a_elf_token(variant), "ELF filename"),
                         (spec["plan_contract"], "plan contract")):
        if needle not in plan:
            raise ProbeP0AError("P0-A plan missing %s %r"
                                % (what, needle))
    if B8.AB2B_MARKER in plan:
        raise ProbeP0AError("P0-A plan still carries the B8 marker")
    if _sha(plan.encode()) != p0a_plan_sha256(variant):
        raise ProbeP0AError("P0-A %s plan sha %s != pinned %s"
                            % (variant, _sha(plan.encode()),
                               p0a_plan_sha256(variant)))
    meta_issues = check_probe_p0a_geometry()
    if meta_issues:
        raise ProbeP0AError("P0-A geometry check failed: "
                            + "; ".join(meta_issues))
    meta = _probe_p0a_meta(variant, elfb, xb, yb, plan, words)
    meta_issues = probe_p0a_check_contract_meta(variant, meta)
    if meta_issues:
        raise ProbeP0AError("P0-A meta check failed: "
                            + "; ".join(meta_issues))
    before = json.loads(json.dumps(meta))
    built_contract = probe_p0a_contract(before)
    if json.loads(json.dumps(built_contract)) != built_contract:
        raise ProbeP0AError("contract digest not JSON round-trip stable")
    meta["contract"] = built_contract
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


def _write_probe_p0a_files(out_dir: str, meta: dict, elfb: bytes,
                           xb: bytes, yb: bytes, plan: str) -> None:
    payloads = _artifact_payloads(meta, elfb, xb, yb, plan)
    for name, data in payloads.items():
        with open(os.path.join(out_dir, name), "wb") as fh:
            fh.write(data)


def check_probe_p0a_artifacts(variant: str,
                              out_dir: str | None = None) -> list[str]:
    out_dir = variant_dir(variant, out_dir)
    issues: list[str] = []
    if not os.path.isdir(out_dir):
        return ["artifact directory missing: %s" % out_dir]
    try:
        elfb, xb, yb, plan, meta = build_probe_p0a_variant(variant)
    except ProbeP0AError as e:
        return ["P0-A build failed: %s" % e]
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
    return issues


def emit_probe_p0a(variant: str, out_dir: str | None = None) -> dict:
    out_dir = variant_dir(variant, out_dir)
    os.makedirs(out_dir, exist_ok=True)
    elfb, xb, yb, plan, meta = build_probe_p0a_variant(variant)
    _write_probe_p0a_files(out_dir, meta, elfb, xb, yb, plan)
    payloads = _artifact_payloads(meta, elfb, xb, yb, plan)
    names = sorted(payloads)
    lines = ["%s  %s" % (_sha(payloads[n]), n) for n in names]
    with open(os.path.join(out_dir, "SHA256SUMS"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return meta


def load_probe_p0a_meta(variant: str, out_dir: str | None = None) -> dict:
    path = os.path.join(variant_dir(variant, out_dir), "meta.json")
    with open(path) as fh:
        return json.load(fh)


def _summary(meta: dict) -> str:
    return (
        "AB2bP0A-%s marker=%s word[%d] %s->%s kernel=%s elf=%s "
        "sha256=%s plan=%s plan_sha256=%s input_sha256=%s "
        "expected_sha256=%s compare=%s words=%d deferred=%s "
        "device_schedulable=%s status=%s"
        % (meta["variant"], meta["marker"],
           meta["word_change"]["index"], meta["word_change"]["old"],
           meta["word_change"]["new"], meta["kernel"], meta["elf_name"],
           meta["elf_sha256"], meta["plan_name"], meta["plan_sha256"],
           meta["input_sha256"], meta["expected_sha256"],
           meta["compare_range"], meta["words"], meta["deferred"],
           meta["device_schedulable"], meta["status"]))


def _run_guard(plan_dir: str, meta: dict,
               no_waiver: bool = False) -> tuple[int, str]:
    guard = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "xmnpu_guard.py")
    plan_path = os.path.join(plan_dir, meta["plan_name"])
    cmd = [sys.executable, guard, "plan", "--summary"]
    if no_waiver:
        cmd.append("--no-waiver")
    cmd += ["--elf-root", plan_dir, plan_path]
    cp = subprocess.run(cmd, capture_output=True, text=True)
    out = cp.stdout
    if cp.stderr:
        out += cp.stderr
    return cp.returncode, out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="P2-AB2b-P0A V1/V3/V2 single-word f00/f10 differential "
                    "probes on the B8 ELF/plan/input/expected (offline, "
                    "device NOT RUN)")
    ap.add_argument("--variant", required=True,
                    choices=sorted(P0A_VARIANTS),
                    help="V1 (B f00 0x10->0x1b010), V3 (A f00 ->0x10), "
                         "V2 (C f10 0x1006->0x100c)")
    ap.add_argument("--emit", action="store_true",
                    help="write ELF/plan/input/expected/meta/SHA256SUMS "
                         "(artifacts dir is gitignored)")
    ap.add_argument("--check", action="store_true",
                    help="verify existing artifacts against a fresh build "
                         "and run the strict guard precheck (writes nothing)")
    ap.add_argument("--dry-run", action="store_true",
                    help="build in memory and print the contract without "
                         "writing any file or invoking adb")
    ap.add_argument("--out-dir", default=None,
                    help="output directory (default per variant: "
                         "artifacts/xmnpu/p2gemm_static/ab2b_p0a_v{1,3,2})")
    ap.add_argument("--list", action="store_true",
                    help="print metadata/sha of the current output directory")
    args = ap.parse_args(argv)
    variant = args.variant
    modes = sum(1 for x in (args.emit, args.check, args.dry_run,
                            args.list) if x)
    if modes > 1:
        print("REFUSED: choose one of --emit/--check/--dry-run/--list",
              file=sys.stderr)
        return 2
    try:
        if args.emit:
            meta = emit_probe_p0a(variant, args.out_dir)
        elif args.check:
            out_dir = variant_dir(variant, args.out_dir)
            issues = check_probe_p0a_artifacts(variant, out_dir)
            if issues:
                print("AB2bP0A-%s CHECK: FAIL (%d issues)"
                      % (variant, len(issues)))
                for issue in issues:
                    print("  - " + issue)
                return 1
            meta = load_probe_p0a_meta(variant, out_dir)
            print("AB2bP0A-%s CHECK: OK (artifacts/recipe)" % variant)
            rc, guard_out = _run_guard(out_dir, meta)
            if guard_out:
                print(guard_out, end="" if guard_out.endswith("\n") else "\n")
            ok = (rc == 0
                  and re.search(r"PASS \(strict=True errors=0\b",
                                guard_out) is not None)
            if not ok:
                print("AB2bP0A-%s GUARD: FAIL (strict precheck)" % variant)
                return 1
            rc_neg, neg_out = _run_guard(out_dir, meta, no_waiver=True)
            m = re.search(r"FAIL \(strict=True errors=(\d+)\b", neg_out)
            if neg_out:
                print(neg_out, end="" if neg_out.endswith("\n") else "\n")
            if rc_neg == 0 or m is None:
                print("AB2bP0A-%s GUARD: FAIL (--no-waiver negative not "
                      "strict FAIL)" % variant)
                return 1
            print("AB2bP0A-%s GUARD: PASS (strict precheck; --no-waiver "
                  "negative=%s FAIL; contract=%s)"
                  % (variant, m.group(1), meta["contract"]))
        elif args.dry_run:
            _, _, _, _, meta = build_probe_p0a_variant(variant)
            print("AB2bP0A-%s DRY-RUN: OK (built in memory; no files "
                  "written, no adb)" % variant)
        elif args.list:
            meta = load_probe_p0a_meta(variant, args.out_dir)
        else:
            _, _, _, _, meta = build_probe_p0a_variant(variant)
    except (ProbeP0AError, OSError, ValueError) as e:
        print("AB2bP0A-%s ERROR: %s" % (variant, e), file=sys.stderr)
        return 1
    print(_summary(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
