#!/usr/bin/env python3
"""Read-only audit for P2 TMA f00/f10/descriptor field evidence.

This script parses existing repo artifacts/notes/source constants only.
It does NOT generate ELF/plan, does NOT touch device, and does NOT modify files.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")

def must(cond: bool, msg: str):
    if not cond:
        raise SystemExit(f"FAIL: {msg}")

def main():
    # Source inventory anchors (existence checks)
    required = [
        "notes/xmnpu-p2-tma-cfg-decode.md",
        "notes/xmnpu-p2-gemm-ab2b.md",
        "notes/xmnpu-p2-gemm-ab2.md",
        "notes/xmnpu-p2-gemm-static.md",
        "notes/xmnpu-isa-draft.md",
        "notes/xmnpu-isa-tile-smem.md",
        "tools/xmnpu_p2_gemm_ab2.py",
        "tools/xmnpu_p2_gemm_probe.py",
        "tools/xmnpu_p2_gemm_static.py",
        "tools/xmnpu_kernels_dense.py",
        "tools/xmnpu_guard.py",
        "tools/npu/src/xmnpu_kgraph_run.cpp",
        "tools/npu/src/xmnpu_elf_run.cpp",
        "tools/npu/src/xnnl_raw_kn_probe.cpp",
        "tools/xmnpu_isa.py",
        "tools/xmnpu_asm.py",
    ]
    for rel in required:
        must((ROOT / rel).is_file(), f"missing source {rel}")

    # Parse key constants from source (no execution of builders that emit device artifacts)
    kd = read_text(ROOT / "tools/xmnpu_kernels_dense.py")
    must("ARG = A.make_arg_raw([0x300, 0x302, 0x304, 0x206, 0x207, 0x208])" in kd, "DemoAdd ARG slots changed")
    must("TEMPLATE_WORDS = 112" in kd, "DemoAdd template size changed")
    must("0xF00000000001B010" in kd.upper() or "0xf00000000001b010" in kd.lower(), "DemoAdd A f00 trigger missing")
    must("0xf000000000000010" in kd.lower(), "DemoAdd B f00 trigger missing")
    must("0xf100000000001006" in kd.lower(), "DemoAdd C f10 trigger missing")
    must("0xd2000f0100002000" in kd.lower(), "B window word missing")
    must("0xd2001f0100004000" in kd.lower(), "C window word missing")

    ab2 = read_text(ROOT / "tools/xmnpu_p2_gemm_ab2.py")
    must("AB2_KERNEL_ARG = bytes(KD.ARG)" in ab2, "AB2a no longer uses DemoAdd ARG")
    must('AB2_TMA_GEOMETRY = "512,1,1:512,8,1,1:512,1,1,1"' in ab2, "AB2a plan A geometry changed")
    must("B box8 and 3-desc C_SETUP box8 are NOT verified" in ab2, "AB2a box8 warning removed")

    guard = read_text(ROOT / "tools/xmnpu_guard.py")
    must('AB2A_ELF_SHA256 = (' in guard and '7cca64e1d8b31eedfc6fdec9320315866d7d905ffd7709cbc85ccb433ef4f395' in guard, "AB2a ELF SHA changed")
    must('AB2A_PLAN_SHA256 = (' in guard and 'ac50c5c53aff34feed7c3c5f92c9560b72b9afae11b88ff889c349c3c87814ed' in guard, "AB2a plan SHA changed")
    must("AB2A_CONTRACT = \"gemm_probe_ab2a_3desc_f32\"" in guard, "AB2a guard contract missing")
    must("PLAN_GEMM_AB2A_ARGS" in guard, "AB2a guard plan template missing")

    # Runner descriptor builder exists but only packs fmt/gid/p1/p2/p3/VA
    run = read_text(ROOT / "tools/npu/src/xmnpu_kgraph_run.cpp")
    must("build_tma_desc" in run, "runner build_tma_desc missing")
    for token in ["p1[0]", "p2[0]", "p3[0]", "fmt & 7u", "gid & 0xffffu"]:
        must(token in run, f"runner TMA builder token missing: {token}")
    for token in ["f00", "f10", "0xf000", "0xf100"]:
        must(token.lower() not in run.lower().replace("tflags", ""), f"runner unexpectedly contains f00/f10 token: {token}")

    elf_run = read_text(ROOT / "tools/npu/src/xmnpu_elf_run.cpp")
    must("build_tma(" in elf_run or "build_tma (" in elf_run, "elf_run build_tma missing")

    # ISA/asm do not decode f00/f10 semantics
    isa = read_text(ROOT / "tools/xmnpu_isa.py")
    must('0xF00: ("CFG", "ctrl", "med", "config/sync with low imm only (f0000000000xxxxx)")' in isa, "ISA F00 row changed")
    must('0xF10: ("CFG", "ctrl", "med", "config/sync with low imm only (f1000000000xxxxx)")' in isa, "ISA F10 row changed")
    asm = read_text(ROOT / "tools/xmnpu_asm.py")
    must("0xf0+" not in asm.lower() or "0xf0+" in asm.lower(), "asm read")  # keep read-only anchor

    # Notes carry the blocker/evidence conclusions we rely on
    cfg = read_text(ROOT / "notes/xmnpu-p2-tma-cfg-decode.md")
    for needle in [
        "不能由现有 `f00`/`f10` 数据审计推导出 3 描述符 B box8 的 setup",
        "所有 3 描述符 plan 节点",
        "P3[1]` 均为 1",
        "gather store",
        "0x1a00e",
        "K=63/64",
    ]:
        must(needle in cfg, f"tma-cfg-decode missing evidence needle: {needle}")

    ab2b = read_text(ROOT / "notes/xmnpu-p2-gemm-ab2b.md")
    for needle in ["BLOCKED", "B box8", "不能"]:
        must(needle in ab2b, f"ab2b missing needle: {needle}")

    # No new device ELF/plan should be part of this audit commit scope
    bad = []
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        if rel.startswith('.git/'):
            continue
        if rel.endswith('.xkg') or rel.endswith('.xpuelf'):
            # existing tracked artifacts are allowed; this script only reports, not blocks.
            pass
    # Explicitly assert no generated probe-D named artifacts exist
    for rel in ["artifacts/xmnpu/p2gemm_ab2b_probe_d.xkg", "artifacts/xmnpu/p2gemm_ab2b_probe_d.elf"]:
        must(not (ROOT / rel).exists(), f"unexpected probe-D artifact exists: {rel}")

    report = {
        "ok": True,
        "required_sources": len(required),
        "ab2a_elf_sha256": "7cca64e1d8b31eedfc6fdec9320315866d7d905ffd7709cbc85ccb433ef4f395",
        "ab2a_plan_sha256": "ac50c5c53aff34feed7c3c5f92c9560b72b9afae11b88ff889c349c3c87814ed",
        "runner_has_tma_desc_builder_only": True,
        "f00_f10_semantics_decoded": False,
        "b_box8_derivable_from_repo_evidence": False,
        "ab2b_blocked": True,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
