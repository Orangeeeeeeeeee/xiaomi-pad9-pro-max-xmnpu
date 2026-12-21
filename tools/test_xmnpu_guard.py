#!/usr/bin/env python3
"""test_xmnpu_guard.py -- self-test for tools/xmnpu_guard.py (P0-GUARD).

Run with the project venv (stdlib only, no device / adb / NPU access):

    tools/mlvenv/bin/python tools/test_xmnpu_guard.py
    tools/mlvenv/bin/python tools/test_xmnpu_guard.py --plans
    tools/mlvenv/bin/python tools/test_xmnpu_guard.py --json /tmp/guard_test.json

The test validates:
  * existing artifacts corpus ELFs (copyKernel, tile, exactconv, quant, ...)
    pass under strict+waiver, and fail strict without the baseline exemption;
  * synthetic malformed ELFs (truncated, bad magic, bad section bounds,
    unknown ISA word, out-of-range branch, self-loop, fall-off, ABI slot
    overlap, unsupported dtype, short .k_info, lost .k_info) are rejected;
  * existing plans (p_zero_a5, p_cycle, demo, ct2d, fsr402_e2e missing-ELF)
    pass strict+waiver, p_cycle fails strict without waiver and passes lax;
  * synthetic bad plans (parse error, dup node, dep order, cycle, arg count,
    undeclared buffer, subbuf range, type=2, TMA policy) are rejected;
  * CLI return codes (strict/non-strict, waiver/no-waiver, --json, scan).
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from typing import Any, Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import xmnpu_guard as G  # noqa: E402


def P(*parts: str) -> str:
    return os.path.join(ROOT, *parts)


COPY_ELF = P("artifacts", "mac-analysis", "kernels", "elf07_copyKernel.elf")
ASM_KERNELS = P("artifacts", "xmnpu", "kernels", "asm_kernels.elf")
ASM_COPY = P("artifacts", "xmnpu", "kernels", "asm_copyKernel.elf")
EXACTCONV = P("artifacts", "xmnpu", "kernels", "exactconv.elf")
QUANT = P("artifacts", "xmnpu", "kernels", "quant.elf")
DEMOADD_ELF = P("artifacts", "xmnpu", "tile", "elfs", "demo_add_f32_add.elf")
DEMOADD22 = P("artifacts", "mac-analysis", "kernels", "elf22_DemoAddKernel.elf")
TILE_DIR = P("artifacts", "xmnpu", "tile", "elfs")
BAD_SHDR_ELF = P("artifacts", "mac-analysis", "kernels", "xnumd_elf_rel.elf")
NOKERNEL_ELF = P("artifacts", "mac-analysis", "kernels", "elf00_nokernel.elf")

P_ZERO = P("artifacts", "xmnpu", "kgraph", "plans", "p_zero_a5.plan")
P_CYCLE = P("artifacts", "xmnpu", "kgraph", "plans", "p_cycle.plan")
P_DEMO = P("artifacts", "xmnpu", "onnx_demo", "demo.plan")
P_CT2D = P("artifacts", "xmnpu", "fsr402_ct2d_probe", "ct2d.plan")
P_E2E_MISSING = P("artifacts", "xmnpu", "fsr402_e2e", "tmp", "e2e_64x40",
                  "npu", "plan.xkg")


# ---------------------------------------------------------------------------
# Helpers: raw ELF patching (independent of guard internals where possible)
# ---------------------------------------------------------------------------

def _sections(path: str) -> Dict[str, Dict[str, Any]]:
    with open(path, "rb") as fh:
        data = fh.read()
    raw = G._parse_elf_raw(data, path)
    out: Dict[str, Dict[str, Any]] = {}
    for s in raw.sections:
        if s.name:
            out[s.name] = {"index": s.index, "offset": s.offset,
                           "size": s.size, "type": s.type, "data": s.data}
    out["__shoff__"] = {"offset": raw.e_shoff, "entsize": raw.e_shentsize}
    return out


def _copy_patch(src: str, dst: str, patches: List[Tuple[int, bytes]]) -> str:
    with open(src, "rb") as fh:
        buf = bytearray(fh.read())
    for off, blob in patches:
        if off < 0 or off + len(blob) > len(buf):
            raise AssertionError("patch %#x+%d outside %s (%d B)"
                                 % (off, len(blob), src, len(buf)))
        buf[off:off + len(blob)] = blob
    with open(dst, "wb") as fh:
        fh.write(bytes(buf))
    return dst


def _ktext_word_off(secs: Dict[str, Dict[str, Any]], kernel: str, idx: int) -> int:
    s = secs[".k_text." + kernel]
    return s["offset"] + idx * 8


def _find_word(secs: Dict[str, Dict[str, Any]], kernel: str,
               hi_bytes: Tuple[int, ...]) -> Tuple[int, int]:
    """Return (word_index, file_offset) of a word whose b7/b6/b5 bytes match."""
    s = secs[".k_text." + kernel]
    data = s["data"]
    n = len(data) // 8
    words = struct.unpack("<%dQ" % n, data[:n * 8])
    for i, w in enumerate(words):
        b7 = (w >> 56) & 0xFF
        b6 = (w >> 48) & 0xFF
        b5 = (w >> 40) & 0xFF
        b4 = (w >> 32) & 0xFF
        if len(hi_bytes) == 4 and (b7, b6, b5, b4) == hi_bytes:
            return i, s["offset"] + i * 8
    raise AssertionError("pattern %r not found in %s" % (hi_bytes, kernel))


class _TmpMixin:
    def setUp(self) -> None:  # type: ignore[override]
        self.tmp = tempfile.mkdtemp(prefix="xmnpu_guard_test_")

    def tearDown(self) -> None:  # type: ignore[override]
        shutil.rmtree(self.tmp, ignore_errors=True)

    def tmpfile(self, name: str, data: Optional[bytes] = None) -> str:
        p = os.path.join(self.tmp, name)
        if data is not None:
            with open(p, "wb") as fh:
                fh.write(data)
        return p


# ---------------------------------------------------------------------------
# 1. Existing artifacts corpus
# ---------------------------------------------------------------------------

class TestBaselineElves(unittest.TestCase):
    def test_existing_elfs_strict_with_waiver_pass(self) -> None:
        for p in (COPY_ELF, ASM_KERNELS, ASM_COPY, EXACTCONV, QUANT,
                  DEMOADD_ELF, DEMOADD22):
            self.assertTrue(os.path.isfile(p), p)
            r = G.validate_elf(p, strict=True, waiver=True)
            self.assertTrue(r.ok, "%s failed: %s" % (p, r.text()))
            self.assertEqual(r.errors, [], "%s: %s" % (p, r.text()))

    def test_tile_elfs_pass(self) -> None:
        names = sorted(fn for fn in os.listdir(TILE_DIR) if fn.endswith(".elf"))
        self.assertGreaterEqual(len(names), 6, "tile elf corpus unexpectedly small")
        for fn in names:
            p = os.path.join(TILE_DIR, fn)
            r = G.validate_elf(p, strict=True, waiver=True)
            self.assertTrue(r.ok, "%s failed: %s" % (fn, r.text()))

    def test_copykernel_waiver_needed_for_policy(self) -> None:
        r = G.validate_elf(COPY_ELF, strict=True, waiver=True)
        self.assertTrue(r.ok)
        self.assertGreater(r.waived_count, 0)
        # Without exemption strict fails; lax passes.
        r2 = G.validate_elf(COPY_ELF, strict=True, waiver=False)
        self.assertFalse(r2.ok)
        self.assertTrue(r2.has_code("ISA_CTRL_UNCONFIRMED", "ERROR")
                        or r2.has_code("ISA_CTRL_UNVERIFIED", "ERROR"))
        self.assertFalse(r2.has_code(waived=True))
        r3 = G.validate_elf(COPY_ELF, strict=False, waiver=False)
        self.assertTrue(r3.ok)
        self.assertEqual(r3.errors, [])
        self.assertGreater(sum(f.count for f in r3.warnings), 0)

    def test_exactconv_waiver_and_strict(self) -> None:
        r = G.validate_elf(EXACTCONV, strict=True, waiver=True)
        self.assertTrue(r.ok)
        self.assertGreater(r.waived_count, 0)
        r2 = G.validate_elf(EXACTCONV, strict=True, waiver=False)
        self.assertFalse(r2.ok)
        self.assertTrue(r2.has_code("ISA_CTRL_UNVERIFIED", "ERROR")
                        or r2.has_code("ISA_SYNC_UNVERIFIED", "ERROR"))

    def test_known_invalid_stock_files(self) -> None:
        for p in (BAD_SHDR_ELF, NOKERNEL_ELF):
            self.assertTrue(os.path.isfile(p), p)
            r = G.validate_elf(p, strict=True, waiver=True)
            self.assertTrue(r.ok, "%s should be INFO-waived: %s" % (p, r.text()))
            self.assertTrue(r.has_code("KNOWN_INVALID_ELF_BASELINE", "INFO"))
            r2 = G.validate_elf(p, strict=True, waiver=False)
            self.assertFalse(r2.ok, "%s should fail strict without waiver" % p)

    def test_sha_is_reported(self) -> None:
        r = G.validate_elf(COPY_ELF, strict=True, waiver=True)
        h = hashlib.sha256(open(COPY_ELF, "rb").read()).hexdigest()
        self.assertEqual(r.sha256, h)
        self.assertIn("PASS", r.text())
        # Waiver reason carries the first 16 hex digits of the hash.
        self.assertIn(r.sha256[:16], r.text())


class TestBaselinePlans(unittest.TestCase):
    def test_plans_strict_with_waiver_pass(self) -> None:
        for p in (P_ZERO, P_CYCLE, P_DEMO, P_CT2D, P_E2E_MISSING):
            self.assertTrue(os.path.isfile(p), p)
            r = G.validate_plan(p, strict=True, waiver=True)
            self.assertTrue(r.ok, "%s failed: %s" % (p, r.text()))
            self.assertEqual(r.errors, [], "%s: %s" % (p, r.text()))

    def test_cycle_plan_policy(self) -> None:
        r = G.validate_plan(P_CYCLE, strict=True, waiver=True)
        self.assertTrue(r.ok)
        self.assertTrue(r.has_code("PLAN_CYCLE", "WARN", waived=True))
        self.assertTrue(r.has_code("PLAN_KNOWN_NEGATIVE_FIXTURE", "INFO"))
        self.assertGreaterEqual(r.waived_count, 1)
        r2 = G.validate_plan(P_CYCLE, strict=True, waiver=False)
        self.assertFalse(r2.ok)
        self.assertTrue(r2.has_code("PLAN_CYCLE", "ERROR"))
        r3 = G.validate_plan(P_CYCLE, strict=False, waiver=False)
        self.assertTrue(r3.ok)
        self.assertTrue(r3.has_code("PLAN_CYCLE", "WARN"))

    def test_missing_elf_in_baseline_plan_is_waived(self) -> None:
        r = G.validate_plan(P_E2E_MISSING, strict=True, waiver=True)
        self.assertTrue(r.ok)
        self.assertTrue(r.has_code("PLAN_ELF_UNRESOLVED", "WARN", waived=True),
                        r.text())
        self.assertGreater(r.waived_count, 0)
        r2 = G.validate_plan(P_E2E_MISSING, strict=True, waiver=False)
        self.assertFalse(r2.ok)
        self.assertTrue(r2.has_code("PLAN_ELF_UNRESOLVED", "ERROR"))

    def test_ct2d_quota_policy(self) -> None:
        r = G.validate_plan(P_CT2D, strict=True, waiver=True)
        self.assertTrue(r.ok)
        self.assertTrue(r.has_code("ABI_QUOTA_PU1", "WARN", waived=True),
                        r.text())


# ---------------------------------------------------------------------------
# 2. Synthetic malformed ELFs
# ---------------------------------------------------------------------------

class TestSyntheticElves(_TmpMixin, unittest.TestCase):
    def test_missing_file(self) -> None:
        r = G.validate_elf(os.path.join(self.tmp, "nope.elf"), strict=False)
        self.assertFalse(r.ok)
        self.assertTrue(r.has_code("GUARD_IO_ERROR", "ERROR"))

    def test_truncated_header(self) -> None:
        data = open(COPY_ELF, "rb").read()[:40]
        p = self.tmpfile("trunc.elf", data)
        r = G.validate_elf(p, strict=False)
        self.assertFalse(r.ok)
        self.assertTrue(r.has_code("ELF_TRUNCATED_HEADER", "ERROR"))

    def test_bad_magic(self) -> None:
        data = bytearray(open(COPY_ELF, "rb").read())
        data[:4] = b"NOPE"
        p = self.tmpfile("magic.elf", bytes(data))
        r = G.validate_elf(p, strict=False)
        self.assertFalse(r.ok)
        self.assertTrue(r.has_code("ELF_BAD_IDENT", "ERROR"))

    def test_section_bounds_patch(self) -> None:
        secs = _sections(COPY_ELF)
        idx = secs[".k_text.copyKernel"]["index"]
        shoff = secs["__shoff__"]["offset"]
        ent = secs["__shoff__"]["entsize"]
        # sh_offset is at +24; point it far beyond the file.
        off = shoff + idx * ent + 24
        data = bytearray(open(COPY_ELF, "rb").read())
        struct.pack_into("<Q", data, off, len(data) + 0x1000)
        p = self.tmpfile("bounds.elf", bytes(data))
        r = G.validate_elf(p, strict=False)
        self.assertFalse(r.ok)
        self.assertTrue(r.has_code("ELF_SECTION_BOUNDS", "ERROR"))

    def test_unknown_opcode(self) -> None:
        secs = _sections(COPY_ELF)
        off = _ktext_word_off(secs, "copyKernel", 0)
        # op=0xaa (b7), b4=0x00 -> unknown family
        p = _copy_patch(COPY_ELF, self.tmpfile("unknown_op.elf"),
                        [(off, struct.pack("<Q", 0xAA00000000000000))])
        r = G.validate_elf(p, strict=True, waiver=False)
        self.assertFalse(r.ok)
        self.assertTrue(r.has_code("ISA_UNKNOWN_OP", "ERROR"), r.text())

    def test_branch_out_of_range(self) -> None:
        secs = _sections(COPY_ELF)
        idx, off = _find_word(secs, "copyKernel", (0xD4, 0x4F, 0x7F, 0x02))
        # keep opcode/family bytes, set signed-20 imm to +0x70000 (OOB)
        w = struct.unpack_from("<Q", secs[".k_text.copyKernel"]["data"], idx * 8)[0]
        nw = (w & ~0xFFFFF) | 0x70000
        p = _copy_patch(COPY_ELF, self.tmpfile("branch_oob.elf"),
                        [(off, struct.pack("<Q", nw))])
        r = G.validate_elf(p, strict=False)
        self.assertFalse(r.ok)
        self.assertTrue(r.has_code("CFG_BRANCH_OOB", "ERROR"), r.text())

    def test_self_loop(self) -> None:
        secs = _sections(ASM_KERNELS)
        idx, off = _find_word(secs, "branchKernel", (0xD5, 0x40, 0x0F, 0x02))
        w = struct.unpack_from("<Q", secs[".k_text.branchKernel"]["data"], idx * 8)[0]
        nw = (w & ~0xFFFFF) | 0           # d54 imm=0 -> target = self
        p = _copy_patch(ASM_KERNELS, self.tmpfile("self_loop.elf"),
                        [(off, struct.pack("<Q", nw))])
        r = G.validate_elf(p, strict=False)
        self.assertFalse(r.ok)
        self.assertTrue(r.has_code("CFG_SELF_LOOP", "ERROR"), r.text())

    def test_falloff_without_exit(self) -> None:
        secs = _sections(COPY_ELF)
        # NOP the reachable EXIT (d40/01 at word 29); remaining tail falls off.
        idx, off = _find_word(secs, "copyKernel", (0xD4, 0x00, 0x00, 0x01))
        p = _copy_patch(COPY_ELF, self.tmpfile("falloff.elf"),
                        [(off, struct.pack("<Q", G.NOP_WORD))])
        r = G.validate_elf(p, strict=False)
        self.assertFalse(r.ok)
        self.assertTrue(r.has_code("CFG_FALLOFF", "ERROR")
                        or r.has_code("CFG_NO_EXIT", "WARN"), r.text())

    def test_abi_slot_overlap(self) -> None:
        secs = _sections(COPY_ELF)
        s = secs[".k_arg.copyKernel"]
        # args become two inline u8 at slot 0 -> [0,1) overlaps [0,1)
        blob = struct.pack("<HHH", 0x0000, 0x0000, 0x0000)
        p = _copy_patch(COPY_ELF, self.tmpfile("slot_overlap.elf"),
                        [(s["offset"], blob)])
        r = G.validate_elf(p, strict=False)
        self.assertFalse(r.ok)
        self.assertTrue(r.has_code("ABI_SLOT_OVERLAP", "ERROR"), r.text())

    def test_abi_unsupported_dtype(self) -> None:
        secs = _sections(COPY_ELF)
        s = secs[".k_arg.copyKernel"]
        blob = struct.pack("<H", 0x0900)   # dtype=9
        p = _copy_patch(COPY_ELF, self.tmpfile("bad_dtype.elf"),
                        [(s["offset"], blob)])
        r = G.validate_elf(p, strict=False)
        self.assertFalse(r.ok)
        self.assertTrue(r.has_code("ABI_DTYPE_UNSUPPORTED", "ERROR"), r.text())

    def test_info_size_8_policy(self) -> None:
        secs = _sections(COPY_ELF)
        idx = secs[".k_info.copyKernel"]["index"]
        shoff = secs["__shoff__"]["offset"]
        ent = secs["__shoff__"]["entsize"]
        data = bytearray(open(COPY_ELF, "rb").read())
        struct.pack_into("<Q", data, shoff + idx * ent + 32, 8)
        p = self.tmpfile("info8.elf", bytes(data))
        r = G.validate_elf(p, strict=True, waiver=False)
        self.assertFalse(r.ok)
        self.assertTrue(r.has_code("ELF_INFO_SIZE_8", "ERROR"), r.text())

    def test_missing_info_section(self) -> None:
        secs = _sections(COPY_ELF)
        idx = secs[".k_info.copyKernel"]["index"]
        shoff = secs["__shoff__"]["offset"]
        ent = secs["__shoff__"]["entsize"]
        data = bytearray(open(COPY_ELF, "rb").read())
        # sh_type is at shdr+4; SHT_PROGBITS=1 instead of SHT_K_INFO
        struct.pack_into("<I", data, shoff + idx * ent + 4, 1)
        p = self.tmpfile("noinfo.elf", bytes(data))
        r = G.validate_elf(p, strict=True, waiver=False)
        self.assertFalse(r.ok)
        self.assertTrue(r.has_code("ELF_SECTION_TYPE", "ERROR"), r.text())
        self.assertTrue(r.has_code("ELF_KERNEL_SECTION_MISSING", "ERROR"), r.text())

    def test_bad_header_fields_policy(self) -> None:
        data = bytearray(open(COPY_ELF, "rb").read())
        # e_machine at 18 (2 bytes), e_entry at 24 (8 bytes)
        struct.pack_into("<H", data, 18, 0x1234)
        struct.pack_into("<Q", data, 24, 0x100)
        p = self.tmpfile("hdr.elf", bytes(data))
        r = G.validate_elf(p, strict=True, waiver=False)
        self.assertFalse(r.ok)
        self.assertTrue(r.has_code("ELF_HEADER_FIELD", "ERROR"), r.text())

    def test_report_grades_and_json(self) -> None:
        r = G.validate_elf(COPY_ELF, strict=True, waiver=True)
        d = r.to_dict()
        self.assertTrue(d["ok"])
        self.assertIn("findings", d)
        self.assertIn("waivers", d)
        self.assertEqual(d["counts"]["errors"], 0)
        self.assertGreater(d["counts"]["waived"], 0)
        r_hard = G.validate_elf(self.tmpfile("x.elf", b"x"), strict=False)
        self.assertFalse(r_hard.ok)
        self.assertTrue(r_hard.errors)


# ---------------------------------------------------------------------------
# 3. Synthetic plans
# ---------------------------------------------------------------------------

GOOD_PLAN = """\
# synthetic guard test plan (mirrors artifacts/xmnpu/kgraph/plans/p_zero_a5.plan)
buf in 4096 in
buf zout 4096 out
node z1 asm_kernels.elf zeroKernel arg=ptr:zout arg=ptr:in arg=u64:300
node z2 asm_kernels.elf fillKernelA5 arg=ptr:zout arg=ptr:in arg=u64:300
edge z1 z2
"""


class TestSyntheticPlans(_TmpMixin, unittest.TestCase):
    def _plan(self, text: str, name: str = "p.plan") -> str:
        p = self.tmpfile(name, text.encode())
        return p

    def test_good_synthetic_plan(self) -> None:
        p = self._plan(GOOD_PLAN)
        r = G.validate_plan(p, strict=True, waiver=True)
        self.assertTrue(r.ok, r.text())
        r2 = G.validate_plan(p, strict=False, waiver=False)
        self.assertTrue(r2.ok, r2.text())

    def test_parse_error(self) -> None:
        p = self._plan("buf a 4096\nbogus x y\n")
        r = G.validate_plan(p, strict=False)
        self.assertFalse(r.ok)
        self.assertTrue(r.has_code("PLAN_PARSE", "ERROR"), r.text())

    def test_dup_node(self) -> None:
        txt = GOOD_PLAN + "node z1 asm_kernels.elf zeroKernel arg=ptr:zout arg=ptr:in arg=u64:300\n"
        r = G.validate_plan(self._plan(txt), strict=False)
        self.assertFalse(r.ok)
        self.assertTrue(r.has_code("PLAN_DUP_NODE_ID", "ERROR"), r.text())

    def test_bad_dep_and_edge(self) -> None:
        txt = ("buf a 4096\n"
               "node n1 asm_kernels.elf zeroKernel deps=n2 arg=ptr:a arg=u64:4 arg=u64:4\n"
               "node n2 asm_kernels.elf zeroKernel deps=n9 arg=ptr:a arg=u64:4 arg=u64:4\n"
               "edge n1 zz\n")
        r = G.validate_plan(self._plan(txt), strict=False)
        self.assertFalse(r.ok)
        self.assertTrue(r.has_code("PLAN_DEP", "ERROR"), r.text())
        self.assertTrue(r.has_code("PLAN_EDGE", "ERROR"), r.text())

    def test_cycle(self) -> None:
        txt = ("buf a 4096\n"
               "node n1 asm_kernels.elf zeroKernel arg=ptr:a arg=u64:4 arg=u64:4\n"
               "node n2 asm_kernels.elf fillKernelA5 arg=ptr:a arg=u64:4 arg=u64:4\n"
               "edge n1 n2\nedge n2 n1\n")
        r = G.validate_plan(self._plan(txt), strict=True, waiver=False)
        self.assertFalse(r.ok)
        self.assertTrue(r.has_code("PLAN_CYCLE", "ERROR"), r.text())
        r2 = G.validate_plan(self._plan(txt, "cycle2.plan"), strict=False, waiver=False)
        self.assertTrue(r2.ok, r2.text())
        self.assertTrue(r2.has_code("PLAN_CYCLE", "WARN"))

    def test_arg_count_short_and_extra(self) -> None:
        txt = ("buf a 4096\n"
               "node n1 asm_kernels.elf zeroKernel arg=ptr:a arg=u64:4\n"
               "node n2 asm_kernels.elf fillKernelA5 arg=ptr:a arg=u64:4 arg=u64:4 arg=u64:4\n")
        r = G.validate_plan(self._plan(txt), strict=True, waiver=False)
        self.assertFalse(r.ok)
        self.assertTrue(r.has_code("ABI_ARG_COUNT_SHORT", "ERROR"), r.text())
        self.assertTrue(r.has_code("ABI_ARG_COUNT_EXTRA", "ERROR"), r.text())

    def test_unresolved_elf_and_kernel(self) -> None:
        txt = ("buf a 4096\n"
               "node n1 no_such.elf zeroKernel arg=ptr:a arg=u64:4 arg=u64:4\n"
               "node n2 asm_kernels.elf noSuchKernel arg=ptr:a arg=u64:4 arg=u64:4\n"
               "node n3 asm_kernels.elf bogusKernel arg=ptr:a arg=u64:4 arg=u64:4\n")
        r = G.validate_plan(self._plan(txt), strict=True, waiver=False)
        self.assertFalse(r.ok)
        self.assertTrue(r.has_code("PLAN_ELF_UNRESOLVED", "ERROR"), r.text())
        self.assertTrue(r.has_code("PLAN_KERNEL_MISSING", "ERROR"), r.text())

    def test_undeclared_buffer_and_subbuf(self) -> None:
        txt = ("buf a 4096\n"
               "subbuf s a 4096 16\n"
               "node n1 asm_kernels.elf zeroKernel arg=ptr:missing arg=u64:4 arg=u64:4\n")
        r = G.validate_plan(self._plan(txt), strict=False)
        self.assertFalse(r.ok)
        self.assertTrue(r.has_code("PLAN_SUBBUF_RANGE", "ERROR"), r.text())
        self.assertTrue(r.has_code("PLAN_NO_BUFFER", "ERROR"), r.text())

    def test_type2_and_tma_policy(self) -> None:
        txt = ("buf a 4096\n"
               "node n1 asm_kernels.elf zeroKernel arg=raw:0000000000000000:2 arg=u64:4 arg=u64:4\n")
        r = G.validate_plan(self._plan(txt), strict=False)
        self.assertFalse(r.ok)
        self.assertTrue(r.has_code("ABI_PARAM_TYPE2", "ERROR"), r.text())
        # TMA policy: bad fmt + gid + WxR shorthand (strict/no-waiver => ERROR)
        txt2 = ("buf a 4096\n"
                "node n1 demo_add_f32_add.elf DemoAddKernel "
                "arg=tma:a:9:70000:64x1 "
                "arg=u32:0 arg=u32:0 arg=u32:0\n")
        r2 = G.validate_plan(self._plan(txt2, "tma.plan"), strict=True, waiver=False)
        self.assertFalse(r2.ok)
        self.assertTrue(r2.has_code("PLAN_TMA_FMT_UNVERIFIED", "ERROR"), r2.text())
        self.assertTrue(r2.has_code("PLAN_TMA_GID_RANGE", "ERROR"), r2.text())
        self.assertTrue(r2.has_code("PLAN_TMA_WXR_UNVERIFIED", "ERROR"), r2.text())

    def test_cli_plan_exit_codes(self) -> None:
        p = self._plan("buf a 4096\nbogus x y\n")
        # Run through subprocess to test real CLI behavior.
        cmd = [sys.executable, os.path.join(HERE, "xmnpu_guard.py"),
               "plan", p, "--lax", "--summary"]
        cp = subprocess.run(cmd, capture_output=True, text=True)
        # PLAN_PARSE is a hard error, stays ERROR even in lax mode.
        self.assertNotEqual(cp.returncode, 0, cp.stdout + cp.stderr)
        self.assertIn("FAIL", cp.stdout)
        cmd_ok = [sys.executable, os.path.join(HERE, "xmnpu_guard.py"),
                  "plan", self._plan(GOOD_PLAN, "ok2.plan"), "--summary"]
        cp2 = subprocess.run(cmd_ok, capture_output=True, text=True)
        self.assertEqual(cp2.returncode, 0, cp2.stdout + cp2.stderr)
        self.assertIn("PASS", cp2.stdout)


# ---------------------------------------------------------------------------
# 4. CLI / scan
# ---------------------------------------------------------------------------

class TestCli(unittest.TestCase):
    def _run(self, args: List[str]) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, os.path.join(HERE, "xmnpu_guard.py")] + args,
            capture_output=True, text=True)

    def test_elf_cli_strict_and_waiver(self) -> None:
        cp = self._run(["elf", COPY_ELF, "--summary"])
        self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
        self.assertIn("PASS", cp.stdout)
        cp2 = self._run(["elf", COPY_ELF, "--no-waiver", "--summary"])
        self.assertNotEqual(cp2.returncode, 0, cp2.stdout + cp2.stderr)
        self.assertIn("FAIL", cp2.stdout)
        cp3 = self._run(["elf", COPY_ELF, "--lax", "--no-waiver", "--summary"])
        self.assertEqual(cp3.returncode, 0, cp3.stdout + cp3.stderr)

    def test_plan_cli(self) -> None:
        cp = self._run(["plan", P_CYCLE, "--summary"])
        self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
        cp2 = self._run(["plan", P_CYCLE, "--no-waiver"])
        self.assertNotEqual(cp2.returncode, 0, cp2.stdout + cp2.stderr)
        self.assertIn("PLAN_CYCLE", cp2.stdout)
        self.assertIn("FAIL", cp2.stdout)

    def test_json_output(self) -> None:
        cp = self._run(["elf", ASM_COPY, "--json", "--show-info"])
        self.assertEqual(cp.returncode, 0, cp.stderr)
        obj = json.loads(cp.stdout)
        self.assertEqual(obj["tool"], "xmnpu_guard")
        self.assertTrue(obj["ok"])
        self.assertEqual(obj["n_errors"], 0)
        self.assertEqual(obj["n_reports"], 1)
        self.assertEqual(len(obj["reports"]), 1)

    def test_scan_subset(self) -> None:
        sub = P("artifacts", "xmnpu", "kgraph", "plans")
        cp = self._run(["scan", sub, "--summary"])
        self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
        self.assertIn("TOTAL:", cp.stdout)
        self.assertIn("PASS", cp.stdout)
        # scan a mixed dir with ELFs and plans
        cp2 = self._run(["scan", P("artifacts", "xmnpu", "tile", "elfs"),
                         "--summary"])
        self.assertEqual(cp2.returncode, 0, cp2.stdout + cp2.stderr)

    def test_lax_json_summary_fields(self) -> None:
        cp = self._run(["scan", P("artifacts", "xmnpu", "kgraph", "plans"),
                        "--json"])
        self.assertEqual(cp.returncode, 0, cp.stderr)
        obj = json.loads(cp.stdout)
        self.assertGreaterEqual(obj["n_reports"], 10)
        self.assertEqual(obj["n_errors"], 0)


# ---------------------------------------------------------------------------
# 5. Waiver/plan report listing helper (--plans)
# ---------------------------------------------------------------------------

def print_plan_report(json_out: Optional[str] = None) -> int:
    """Validate all existing plans and list non-clean plans (warnings/waivers)."""
    plans: List[str] = []
    for dirpath, dirnames, filenames in os.walk(P("artifacts")):
        dirnames.sort()
        for fn in sorted(filenames):
            if fn.endswith((".plan", ".xkg")):
                plans.append(os.path.join(dirpath, fn))
    plans.sort()
    n_err = n_warn = n_waived = 0
    rows: List[Dict[str, Any]] = []
    for p in plans:
        r = G.validate_plan(p, strict=True, waiver=True)
        e = sum(f.count for f in r.errors)
        w = sum(f.count for f in r.warnings)
        n_err += e
        n_warn += w
        n_waived += r.waived_count
        rows.append({
            "path": os.path.relpath(p, ROOT),
            "sha256": r.sha256,
            "ok": r.ok,
            "errors": e,
            "warnings": w,
            "waived": r.waived_count,
            "codes": r.codes(),
            "waiver_codes": {k: v["count"]
                             for k, v in sorted(r.waivers.items())},
        })
    interesting = [row for row in rows
                   if row["warnings"] or row["waived"] or not row["ok"]]
    for row in interesting:
        print("%s errors=%d warnings=%d waived=%d codes=%s" % (
            row["path"], row["errors"], row["warnings"], row["waived"],
            ",".join("%s:%d" % (k, v) for k, v in sorted(row["codes"].items()))))
        for code, cnt in row["waiver_codes"].items():
            print("    waiver %s x%d" % (code, cnt))
    clean = len(rows) - len(interesting)
    print("PLANS: %d total, %d ERROR, %d WARN, %d waived, %d with notes, "
          "%d clean -> %s"
          % (len(rows), n_err, n_warn, n_waived, len(interesting), clean,
             "PASS" if n_err == 0 else "FAIL"))
    if json_out:
        with open(json_out, "w") as fh:
            json.dump({
                "tool": "xmnpu_guard", "version": G.VERSION,
                "n_plans": len(rows), "n_errors": n_err,
                "n_warnings": n_warn, "n_waived": n_waived,
                "plans": rows,
            }, fh, ensure_ascii=False, indent=2)
    return 0 if n_err == 0 else 1


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    json_out: Optional[str] = None
    if "--json" in argv:
        i = argv.index("--json")
        if i + 1 < len(argv) and not argv[i + 1].startswith("-"):
            json_out = argv[i + 1]
    if "--plans" in argv:
        return print_plan_report(json_out)
    # unittest runner; write a machine-readable result when requested.
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    stream = io.StringIO()
    runner = unittest.TextTestRunner(stream=stream, verbosity=2)
    result = runner.run(suite)
    print(stream.getvalue())
    print("GUARD TEST: ran=%d failures=%d errors=%d skipped=%d -> %s"
          % (result.testsRun, len(result.failures), len(result.errors),
             len(result.skipped),
             "PASS" if result.wasSuccessful() else "FAIL"))
    if json_out:
        obj = {
            "tool": "test_xmnpu_guard",
            "version": G.VERSION,
            "ran": result.testsRun,
            "failures": len(result.failures),
            "errors": len(result.errors),
            "skipped": len(result.skipped),
            "ok": result.wasSuccessful(),
            "failure_ids": [str(t) for t, _ in result.failures],
            "error_ids": [str(t) for t, _ in result.errors],
        }
        with open(json_out, "w") as fh:
            json.dump(obj, fh, ensure_ascii=False, indent=2)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
