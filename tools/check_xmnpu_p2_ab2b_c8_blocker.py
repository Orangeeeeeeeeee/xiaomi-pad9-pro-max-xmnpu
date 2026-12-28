#!/usr/bin/env python3
"""Read-only blocker audit for P2-AB2b-C8 (3-descriptor C_SETUP 8 rows).

Collects the static evidence behind notes/xmnpu-p2-ab2b-c8.md:

- the 3-descriptor DemoAdd C_SETUP is 23 words with f10=0x1006 and C window
  0x4000, identical in DemoAdd stock / AB2a / AB2b-B8;
- the only verified 8-row C_SETUP sample (2-descriptor unary stock / AB1b)
  is 24 words with f10=0x100c and C window 0x10000; it differs in all 21
  aligned pre-tail words (register allocation, c00 slots, d20/d00 constants,
  one extra d60003), so it cannot be transferred to the 3-descriptor family;
- every 3-descriptor sample (DemoAdd, AB2a, AB2b-B8) has C box rows = 1;
  there is no verified C box8 C_SETUP / f10 for 3 descriptors;
- AB2b-B8 ELF/plan SHAs and the guard contract are unchanged, and no C8
  contract exists;
- the pending C box8 window [0x4000, 0x8000) is only a geometric fit.

This script does NOT emit ELF/plan files, does NOT touch the device, and does
NOT modify any file.  It exits non-zero on any failed assertion.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import xmnpu_p2_gemm_ab1 as ab1  # noqa: E402
import xmnpu_p2_gemm_ab2 as ab2  # noqa: E402
import xmnpu_p2_tma_probe_ab2b as ab2b  # noqa: E402


def must(cond: bool, msg: str) -> None:
    if not cond:
        raise SystemExit("FAIL: " + msg)


def main() -> None:
    # 1. 3-descriptor C_SETUP (DemoAdd stock, shared by AB2a/AB2b-B8).
    demo = list(ab2.AB2_STOCK_WORDS)
    must(len(demo) == 112, "DemoAdd stock word count changed")
    demo_c = demo[73:96]
    must(len(demo_c) == 23, "3-descriptor C_SETUP is no longer 23 words")
    must(demo_c[0] == 0xD0001F070040800E, "3-descriptor C_SETUP start changed")
    must(demo_c[-2] == 0xD2001F0100004000, "3-descriptor C window changed")
    must(demo_c[-1] == 0xF100000000001006, "3-descriptor C f10 changed")
    must(demo[96] == 0xD00F7F21000000F7, "3-descriptor C_SETUP tail changed")

    # 2. 2-descriptor unary C_SETUP (the only verified 8-row C sample).
    unary = list(ab1.AB1_STOCK_WORDS)
    must(len(unary) == 144, "unary stock word count changed")
    unary_c = unary[106:130]
    must(len(unary_c) == 24, "2-descriptor C_SETUP is no longer 24 words")
    must(
        unary_c[-4:] == [0xD2001F0100010000, 0xF10000000000100C,
                         0xD600030000000000, 0xD00F7F21000000F7],
        "2-descriptor C_SETUP tail changed (window / f10 / sync / d00)",
    )

    # 3. The two recipes share only the tail shape; 21/21 aligned words differ.
    aligned = 21
    diff = [i for i in range(aligned) if demo_c[i] != unary_c[i]]
    must(len(diff) == aligned,
         "2-descriptor C_SETUP unexpectedly aligns with 3-descriptor")

    # 4. AB2a and AB2b-B8 carry the same 3-descriptor C_SETUP.
    ab2_words = ab2.build_ab2_words()
    must(len(ab2_words) == 128, "AB2a word count changed")
    must(ab2_words[76:99] == demo_c, "AB2a C_SETUP differs from DemoAdd stock")
    ab2b_words = ab2b.build_probe_ab2b_words()
    must(len(ab2b_words) == 192, "AB2b-B8 word count changed")
    must(ab2b_words[132:155] == demo_c,
         "AB2b-B8 C_SETUP differs from DemoAdd stock")
    must(ab2b_words[153] == 0xD2001F0100004000, "AB2b-B8 C window changed")
    must(ab2b_words[154] == 0xF100000000001006, "AB2b-B8 C f10 changed")
    must(ab2b.AB2B_C_BOX_ROWS == 1, "AB2b-B8 C box is no longer 1")
    must(ab2b.AB2B_A_BOX_ROWS == 1 and ab2b.AB2B_B_BOX_ROWS == 8,
         "AB2b-B8 A/B box geometry changed")

    # 5. AB2b-B8 ELF/plan remain byte-identical (in memory only).
    elf, _ = ab2b.build_probe_ab2b_elf()
    elf_sha = hashlib.sha256(elf).hexdigest()
    must(elf_sha == ab2b.AB2B_ELF_SHA256, "AB2b-B8 ELF SHA changed")
    elf_name = ab2b.elf_name_for_sha(ab2b.AB2B_ELF_SHA256)
    plan_sha = hashlib.sha256(ab2b.gen_probe_ab2b_plan(elf_name).encode()).hexdigest()
    must(plan_sha == ab2b.AB2B_PLAN_SHA256, "AB2b-B8 plan SHA changed")
    must("dispatch=1" in ab2b.AB2B_LAUNCH, "AB2b-B8 dispatch changed")

    # 6. Guard still exposes only the AB2b-B8 contract; no C8 contract.
    guard_text = (ROOT / "tools/xmnpu_guard.py").read_text(encoding="utf-8")
    must('AB2B_B8_CONTRACT = "tma_probe_ab2b_b8_f32"' in guard_text,
         "guard AB2B_B8_CONTRACT changed")
    m = re.search(r'AB2B_B8_ELF_SHA256\s*=\s*\(\s*"([0-9a-f]{64})"', guard_text)
    must(m is not None and m.group(1) == ab2b.AB2B_ELF_SHA256,
         "guard AB2B_B8_ELF_SHA256 mismatch")
    m = re.search(r'AB2B_B8_PLAN_SHA256\s*=\s*\(\s*"([0-9a-f]{64})"', guard_text)
    must(m is not None and m.group(1) == ab2b.AB2B_PLAN_SHA256,
         "guard AB2B_B8_PLAN_SHA256 mismatch")
    must("ab2b_c8" not in guard_text.lower(), "guard already has a C8 contract")
    must("AB2B_C8_" not in guard_text, "guard already has AB2B_C8_ constants")

    # 7. Candidate C box8 window: geometry only (not hardware verified).
    c8_start = ab2b.AB2B_C_WINDOW_START
    c8_end = c8_start + 8 * 0x800
    b_start, b_end = ab2b.AB2B_B_WINDOW_START, ab2b.AB2B_B_WINDOW_END
    a_start, a_end = ab2b.AB2B_A_WINDOW_START, ab2b.AB2B_A_WINDOW_END
    must(c8_start == 0x4000 and c8_end == 0x8000,
         "candidate C box8 window is not [0x4000, 0x8000)")
    must(c8_end <= b_start or b_end <= c8_start, "candidate C box8 overlaps B")
    must(c8_end <= a_start or a_end <= c8_start, "candidate C box8 overlaps A")
    must(max(c8_end, b_end, a_end) <= ab2b.AB2B_SHARED,
         "candidate windows exceed shared memory")

    # 8. No C8 device artifacts were produced (blocked task).
    must(not (ROOT / "artifacts/xmnpu/p2gemm_static/ab2b_c8").exists(),
         "unexpected C8 artifact directory exists")

    report = {
        "ok": True,
        "demo_add_c_setup_words": len(demo_c),
        "demo_add_c_f10": "0x1006",
        "demo_add_c_window": "0x4000",
        "unary_c_setup_words": len(unary_c),
        "unary_c_f10": "0x100c",
        "unary_c_window": "0x10000",
        "aligned_pre_tail_words": aligned,
        "aligned_pre_tail_differing": len(diff),
        "c8_setup_derivable": False,
        "c8_blocked": True,
        "ab2b_b8_elf_sha256": elf_sha,
        "ab2b_b8_plan_sha256": plan_sha,
        "guard_c8_contract_present": False,
        "candidate_c8_window": "[0x4000,0x8000) geometry only",
        "evidence": "notes/xmnpu-p2-ab2b-c8.md",
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
