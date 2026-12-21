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
import glob
from contextlib import redirect_stdout
from typing import Any, Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import xmnpu_guard as G  # noqa: E402
import xmnpu_conv_geometry as CG  # noqa: E402
import xmnpu_conv_ops as CO  # noqa: E402
import xmnpu_kernels_elem as KE  # noqa: E402
import xmnpu_tileir as T  # noqa: E402
import xmnpu_tileir_provenance as TP  # noqa: E402


def P(*parts: str) -> str:
    return os.path.join(ROOT, *parts)


COPY_ELF = P("artifacts", "mac-analysis", "kernels", "elf07_copyKernel.elf")
ASM_KERNELS = P("artifacts", "xmnpu", "kernels", "asm_kernels.elf")
ASM_COPY = P("artifacts", "xmnpu", "kernels", "asm_copyKernel.elf")
EXACTCONV = P("artifacts", "xmnpu", "kernels", "exactconv.elf")
QUANT = P("artifacts", "xmnpu", "kernels", "quant.elf")
DEMOADD_ELF = P("artifacts", "xmnpu", "tile", "elfs", "demo_add_f32_add.elf")
DEMOADD22 = P("artifacts", "mac-analysis", "kernels", "elf22_DemoAddKernel.elf")
BCAST_ELF = P("artifacts", "xmnpu", "kernels", "bcast_f16.elf")
VECPOINT_ELF = P("artifacts", "xmnpu", "kernels", "tile_pointwise_f32.elf")
VECPOINT_ELF_DIR = P("artifacts", "xmnpu", "kernels")
TILEIR_DIR = P("artifacts", "xmnpu", "tileir")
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

    def test_reviewed_p1_bcast_elf(self) -> None:
        self.assertTrue(os.path.isfile(BCAST_ELF), BCAST_ELF)
        sha = hashlib.sha256(open(BCAST_ELF, "rb").read()).hexdigest()
        self.assertEqual(
            sha, "5b6e4d8716639b80f82175ed87b7053b02f7722eed84237cf4ba732136d8fa7f")
        # The pre-fix ELF (scalar pre_prologue without s6/s7 restore) was
        # replaced: its digest must not remain whitelisted.
        self.assertNotIn(
            "44155f20474f10bd70d00b3c5cf58bf16bfa35cccf1ac46ed43a9a83dab993fa",
            G.REVIEWED_P1_ELF_SHA256)
        self.assertNotIn(
            "44155f20474f10bd70d00b3c5cf58bf16bfa35cccf1ac46ed43a9a83dab993fa",
            G.BASELINE_ELF_SHA256)
        self.assertIn(sha, G.REVIEWED_P1_ELF_SHA256)
        self.assertIn(sha, G.BASELINE_ELF_SHA256)
        r = G.validate_elf(BCAST_ELF, strict=True, waiver=True)
        self.assertTrue(r.ok, r.text())
        self.assertEqual(r.errors, [])
        self.assertEqual(r.waived_count, 33)
        self.assertTrue(r.has_code("ISA_CTRL_UNVERIFIED", "WARN", waived=True))
        self.assertTrue(r.has_code("ISA_SYNC_UNVERIFIED", "WARN", waived=True))
        self.assertTrue(r.has_code("CFG_SEMANTICS_ASSUMPTION", "INFO"))
        self.assertIn("reviewed P1 addition", r.waiver_reason or "")
        # No wildcard/name exemption: without waiver strict rejects exactly
        # the documented policy classes, and no hard CFG/ELF/ABI error fires.
        r2 = G.validate_elf(BCAST_ELF, strict=True, waiver=False)
        self.assertFalse(r2.ok)
        self.assertFalse(r2.has_code(waived=True))
        self.assertEqual(sorted(f.code for f in r2.errors),
                         ["ISA_CTRL_UNVERIFIED", "ISA_SYNC_UNVERIFIED"], r2.text())
        self.assertFalse(r2.has_code("CFG_", "ERROR"))

    def test_reviewed_p1_tileir_elfs(self) -> None:
        """kc-elem task-45: exact-SHA reviewed Tile IR v0 ELFs (27 = 23 t_ + 4 perf_).

        No generic stock-word inheritance waiver: each artifact needs its own
        device-verified digest.  Policy findings only; hard hazards never waive.
        """
        files = sorted(
            glob.glob(os.path.join(TILEIR_DIR, "t_*.elf"))
            + glob.glob(os.path.join(TILEIR_DIR, "perf_*.elf")))
        self.assertEqual(len(files), 27, files)
        total_waived = 0
        total_sync = 0
        total_ctrl = 0
        for p in files:
            self.assertTrue(os.path.isfile(p), p)
            sha = hashlib.sha256(open(p, "rb").read()).hexdigest()
            self.assertIn(sha, G.REVIEWED_P1_ELF_SHA256, p)
            self.assertIn(sha, G.BASELINE_ELF_SHA256, p)
            r = G.validate_elf(p, strict=True, waiver=True)
            self.assertTrue(r.ok, "%s: %s" % (p, r.text()))
            self.assertEqual(r.errors, [], "%s: %s" % (p, r.text()))
            self.assertIn("reviewed P1 addition", r.waiver_reason or "", p)
            sync = sum(f.count for f in r.findings
                       if f.code == "ISA_SYNC_UNVERIFIED")
            ctrl = sum(f.count for f in r.findings
                       if f.code == "ISA_CTRL_UNVERIFIED")
            self.assertIn(sync, (9, 10, 27), "%s sync=%d" % (p, sync))
            self.assertEqual(ctrl, 2, "%s ctrl=%d" % (p, ctrl))
            self.assertEqual(r.waived_count, sync + ctrl, p)
            self.assertTrue(r.has_code("CFG_SEMANTICS_ASSUMPTION", "INFO"), p)
            self.assertFalse(any(
                f.code not in ("ISA_SYNC_UNVERIFIED", "ISA_CTRL_UNVERIFIED",
                               "CFG_SEMANTICS_ASSUMPTION")
                for f in r.findings), "%s: %s" % (p, r.text()))
            total_waived += r.waived_count
            total_sync += sync
            total_ctrl += ctrl
            # Without waiver: strict rejects only the documented policy
            # classes; no ELF/ABI/CFG hard error and nothing waived.
            r2 = G.validate_elf(p, strict=True, waiver=False)
            self.assertFalse(r2.ok, p)
            self.assertEqual(
                sorted(set(f.code for f in r2.errors)),
                ["ISA_CTRL_UNVERIFIED", "ISA_SYNC_UNVERIFIED"], r2.text())
            self.assertFalse(r2.has_code("CFG_", "ERROR"), p)
            self.assertEqual(r2.waived_count, 0, p)
        self.assertEqual((total_sync, total_ctrl), (389, 54))
        self.assertEqual(total_waived, 443)

    def test_reviewed_p1_tileir_v1_elfs(self) -> None:
        """kc-elem task-48: exact-SHA reviewed Tile IR v1 ELFs (15 files).

        Each digest was re-emitted byte-identically and statically checked;
        only the documented policy classes (stock d4c/06 + sync recipe forms)
        are waived, never hard hazards, and no generic stock-inheritance rule.
        """
        files = sorted(glob.glob(os.path.join(TILEIR_DIR, "v1", "tile_*.elf")))
        self.assertEqual(len(files), 15, files)
        total_sync = 0
        total_ctrl = 0
        total_waived = 0
        for p in files:
            self.assertTrue(os.path.isfile(p), p)
            sha = hashlib.sha256(open(p, "rb").read()).hexdigest()
            self.assertIn(sha, G.REVIEWED_P1_ELF_SHA256, p)
            self.assertIn(sha, G.BASELINE_ELF_SHA256, p)
            r = G.validate_elf(p, strict=True, waiver=True)
            self.assertTrue(r.ok, "%s: %s" % (p, r.text()))
            self.assertEqual(r.errors, [], "%s: %s" % (p, r.text()))
            self.assertIn("reviewed P1 addition", r.waiver_reason or "", p)
            sync = sum(f.count for f in r.findings
                       if f.code == "ISA_SYNC_UNVERIFIED")
            ctrl = sum(f.count for f in r.findings
                       if f.code == "ISA_CTRL_UNVERIFIED")
            if os.path.basename(p) == "tile_fa062fe6a714.elf":
                self.assertEqual((sync, ctrl), (19, 4), p)
            else:
                self.assertIn(sync, (8, 9, 10), "%s sync=%d" % (p, sync))
                self.assertEqual(ctrl, 2, "%s ctrl=%d" % (p, ctrl))
            self.assertEqual(r.waived_count, sync + ctrl, p)
            self.assertTrue(r.has_code("CFG_SEMANTICS_ASSUMPTION", "INFO"), p)
            self.assertFalse(any(
                f.code not in ("ISA_SYNC_UNVERIFIED", "ISA_CTRL_UNVERIFIED",
                               "CFG_SEMANTICS_ASSUMPTION")
                for f in r.findings), "%s: %s" % (p, r.text()))
            total_sync += sync
            total_ctrl += ctrl
            total_waived += r.waived_count
            # Without waiver: strict rejects only the two documented policy
            # classes; no hard/CFG/ABI error and nothing waived.
            r2 = G.validate_elf(p, strict=True, waiver=False)
            self.assertFalse(r2.ok, p)
            self.assertEqual(sorted(set(f.code for f in r2.errors)),
                             ["ISA_CTRL_UNVERIFIED", "ISA_SYNC_UNVERIFIED"],
                             r2.text())
            self.assertFalse(r2.has_code("CFG_", "ERROR"), p)
            self.assertEqual(r2.waived_count, 0, p)
        self.assertEqual((total_sync, total_ctrl), (146, 32))
        self.assertEqual(total_waived, 178)

    def test_reviewed_p1_tileir_reduce_elfs(self) -> None:
        """kc-elem task-56: exact-SHA reviewed TileIR reduce ELFs (14 files).

        kc-elem reported 15/15 bit-exact device PASS x3 + 80/80 stress after
        the SYNC7+SYNC3 RAW-visibility fix.  Only d4c/06 and sync policy
        findings are waived; each digest is independently re-emitted.
        """
        d = os.path.join(TILEIR_DIR, "reduce")
        files = sorted(glob.glob(os.path.join(d, "tile_*.elf")))
        self.assertEqual(len(files), 14, files)
        manifest = json.load(open(os.path.join(d, "manifest.json")))
        self.assertEqual(manifest.get("count"), 14)
        by_name = {e["elf"]: e for e in manifest["elfs"]}
        self.assertEqual(sorted(by_name), [os.path.basename(f) for f in files])
        total_sync = 0
        total_ctrl = 0
        total_waived = 0
        for p in files:
            data = open(p, "rb").read()
            sha = hashlib.sha256(data).hexdigest()
            me = by_name[os.path.basename(p)]
            self.assertEqual(sha, me["sha256"], p)
            self.assertEqual(len(data), me["bytes"], p)
            self.assertIn(sha, G.REVIEWED_P1_ELF_SHA256, p)
            self.assertIn(sha, G.BASELINE_ELF_SHA256, p)
            r = G.validate_elf(p, strict=True, waiver=True)
            self.assertTrue(r.ok, "%s: %s" % (p, r.text()))
            self.assertEqual(r.errors, [], "%s: %s" % (p, r.text()))
            self.assertIn("reviewed P1 addition", r.waiver_reason or "", p)
            sync = sum(f.count for f in r.findings
                       if f.code == "ISA_SYNC_UNVERIFIED")
            ctrl = sum(f.count for f in r.findings
                       if f.code == "ISA_CTRL_UNVERIFIED")
            if os.path.basename(p) == "tile_54eac1a0e5f7.elf":
                self.assertEqual((sync, ctrl), (45, 4), p)  # 2 kernels
                self.assertEqual(len(me.get("funcs", [])), 2, p)
            else:
                self.assertEqual((sync, ctrl), (36, 2), p)
                self.assertEqual(len(me.get("funcs", [])), 1, p)
            self.assertEqual(r.waived_count, sync + ctrl, p)
            self.assertTrue(r.has_code("CFG_SEMANTICS_ASSUMPTION", "INFO"), p)
            self.assertFalse(any(
                f.code not in ("ISA_SYNC_UNVERIFIED", "ISA_CTRL_UNVERIFIED",
                               "CFG_SEMANTICS_ASSUMPTION")
                for f in r.findings), "%s: %s" % (p, r.text()))
            total_sync += sync
            total_ctrl += ctrl
            total_waived += r.waived_count
            r2 = G.validate_elf(p, strict=True, waiver=False)
            self.assertFalse(r2.ok, p)
            self.assertEqual(sorted(set(f.code for f in r2.errors)),
                             ["ISA_CTRL_UNVERIFIED", "ISA_SYNC_UNVERIFIED"],
                             r2.text())
            self.assertFalse(r2.has_code("CFG_", "ERROR"), p)
            self.assertEqual(r2.waived_count, 0, p)
        self.assertEqual((total_sync, total_ctrl), (513, 30))
        self.assertEqual(total_waived, 543)

    def test_reviewed_p1_tileir_v2_elfs(self) -> None:
        """kc-elem task-56: exact-SHA reviewed TileIR v2 ELFs (6 files).

        kc-elem reported local 32/32 PASS and device 21/21 bit-exact PASS
        x3.  Only stock d4c/06 and stock/TMA sync policy findings are waived;
        every digest is independently re-emitted byte-identically.
        """
        d = os.path.join(TILEIR_DIR, "v2")
        files = sorted(glob.glob(os.path.join(d, "tile_*.elf")))
        self.assertEqual(len(files), 6, files)
        manifest = json.load(open(os.path.join(d, "manifest.json")))
        self.assertEqual(manifest.get("count"), 6)
        by_name = {e["elf"]: e for e in manifest["elfs"]}
        self.assertEqual(sorted(by_name), [os.path.basename(f) for f in files])
        expected = {
            "tile_7d8639a40d74.elf": (
                2344, "ebed72d31de727400c1978d08a4b745ddb8b86fd64d55dc7ca81c5f61974c6be",
                "tile_7d8639a40d", "c15_rowparam_affine_f32", 11, 2),
            "tile_bbc427602f07.elf": (
                2344, "3e98da64288c44a329b5db1b8624dfca276ad0356aedb8724528c7771e922684",
                "tile_bbc427602f", "c16_rowparam_only_f32", 9, 2),
            "tile_f780e4860d63.elf": (
                2344, "bee919763a12394855c80109b805fd629733d0ea066e3829b0fc30d769743ec3",
                "tile_f780e4860d", "c17_f32_to_u8_sat", 9, 2),
            "tile_5340051c83d0.elf": (
                2344, "1e093ca333ee4fa4fe2dc0cc52a8671bf42772b3b3a0f3bbe11d005fca7add4c",
                "tile_5340051c83", "c18_f32_to_i8_sat", 9, 2),
            "tile_8c9df4b10957.elf": (
                2472, "6cb5e7335ade5fcda98ef30d341defad2c1b966184d50c1ae4d3ff51ca2142eb",
                "tile_8c9df4b109", "c19_u8_f32_u8", 9, 2),
            "tile_bea3653ee316.elf": (
                2472, "d8895a22c11db57eed5cf3240b6e4757b3e056835b8864a8db7209890b5c455a",
                "tile_bea3653ee3", "c20_rowparam_u8_out", 11, 2),
        }
        self.assertEqual(sorted(expected), [os.path.basename(f) for f in files])
        total_sync = 0
        total_ctrl = 0
        total_waived = 0
        for name in sorted(expected):
            p = os.path.join(d, name)
            size, sha_exp, func, case, sync_exp, ctrl_exp = expected[name]
            data = open(p, "rb").read()
            sha = hashlib.sha256(data).hexdigest()
            me = by_name[name]
            self.assertEqual(sha, sha_exp, p)
            self.assertEqual(sha, me["sha256"], p)
            self.assertEqual(len(data), size, p)
            self.assertEqual(len(data), me["bytes"], p)
            self.assertEqual(me.get("funcs"), [func], p)
            self.assertEqual(sorted(G._extract_kernel_raws(p).keys()), [func], p)
            self.assertEqual(me.get("cases"), [case], p)
            self.assertIn(sha, G.REVIEWED_P1_ELF_SHA256, p)
            self.assertIn(sha, G.BASELINE_ELF_SHA256, p)
            r = G.validate_elf(p, strict=True, waiver=True)
            self.assertTrue(r.ok, "%s: %s" % (p, r.text()))
            self.assertEqual(r.errors, [], "%s: %s" % (p, r.text()))
            self.assertIn("reviewed P1 addition", r.waiver_reason or "", p)
            sync = sum(f.count for f in r.findings
                       if f.code == "ISA_SYNC_UNVERIFIED")
            ctrl = sum(f.count for f in r.findings
                       if f.code == "ISA_CTRL_UNVERIFIED")
            self.assertEqual((sync, ctrl), (sync_exp, ctrl_exp), p)
            self.assertEqual(r.waived_count, sync + ctrl, p)
            self.assertTrue(r.has_code("CFG_SEMANTICS_ASSUMPTION", "INFO"), p)
            self.assertFalse(any(
                f.code not in ("ISA_SYNC_UNVERIFIED", "ISA_CTRL_UNVERIFIED",
                               "CFG_SEMANTICS_ASSUMPTION")
                for f in r.findings), "%s: %s" % (p, r.text()))
            total_sync += sync
            total_ctrl += ctrl
            total_waived += r.waived_count
            r2 = G.validate_elf(p, strict=True, waiver=False)
            self.assertFalse(r2.ok, p)
            self.assertEqual(sorted(set(f.code for f in r2.errors)),
                             ["ISA_CTRL_UNVERIFIED", "ISA_SYNC_UNVERIFIED"],
                             r2.text())
            self.assertFalse(r2.has_code("CFG_", "ERROR"), p)
            self.assertEqual(r2.waived_count, 0, p)
        self.assertEqual((total_sync, total_ctrl), (58, 12))
        self.assertEqual(total_waived, 70)

    def test_reviewed_p1_tileir_v2b_elfs(self) -> None:
        """kc-elem task-59: exact-SHA reviewed TileIR v2b ELFs (8 files).

        Guard review task-62.  kc-elem reported local --local-only 41/41 PASS;
        subsequent lead-approved device evidence (2026-12-21 22:04-22:06):
        --device-only --include-v2b 8/8 bit-exact PASS.  Only stock d4c/06
        and stock/TMA sync policy findings are waived; every digest is
        independently re-emitted byte-identically.  The manifest's device
        field is the historical pre-device record (not modified by this
        guard task).
        """
        d = os.path.join(TILEIR_DIR, "v2b")
        files = sorted(glob.glob(os.path.join(d, "tile_*.elf")))
        self.assertEqual(len(files), 8, files)
        manifest = json.load(open(os.path.join(d, "manifest.json")))
        self.assertEqual(manifest.get("count"), 8)
        self.assertIn("v2b", manifest.get("task", ""))
        self.assertIn("41/41 PASS", manifest.get("checks", {}).get("local", ""))
        self.assertIn("NOT RUN", manifest.get("checks", {}).get("device", ""))
        by_name = {e["elf"]: e for e in manifest["elfs"]}
        self.assertEqual(sorted(by_name), [os.path.basename(f) for f in files])
        expected = {
            "tile_6eead0bf960c.elf": (
                2344, "a2656f04fa9f8c00cb132b197bd48e401e11afa7d570476f621c01b20aa42741",
                "tile_6eead0bf96", "v2b_c21_f16_to_u8", 9, 2),
            "tile_e45fe64b0c76.elf": (
                2344, "5a10f61304a7517ef93710ad017c8ea3a5c6917335a049ab85ef91f2d58967cf",
                "tile_e45fe64b0c", "v2b_c22_f16_to_i8", 9, 2),
            "tile_3821ef177868.elf": (
                2344, "975d9a9353a8697f8552c61de6f0a965afe5c231a6780df9b330134f55eb55f4",
                "tile_3821ef1778", "v2b_c23_f16_to_f32", 9, 2),
            "tile_0f8e967ecae7.elf": (
                2472, "218c102c38fd685daf563203b2cea2a7b011d6a6aff14ff4a959beb34a3af334",
                "tile_0f8e967eca", "v2b_c24_i8_int_max", 9, 2),
            "tile_e5b82269f5ab.elf": (
                2472, "0eb1c3c94c0b9c1d6edee353cedbd89e3e9dde26537d0ccc9ff3a7325a91e1d5",
                "tile_e5b82269f5", "v2b_c25_i8_min_wrap", 9, 2),
            "tile_cf19b38dbbf9.elf": (
                2344, "a8d59d61ea53d7a9beb1f08e6166d554b8b7c681ceb9025360050c4813ef9879",
                "tile_cf19b38dbb", "v2b_c26_i8_int_relu", 9, 2),
            "tile_91b958a5e350.elf": (
                2472, "9c5c8a60fc3bd186ef8cba504b4546bf5b996652887c30126870dbded00a8357",
                "tile_91b958a5e3", "v2b_c27_i8_clamp_neg", 9, 2),
            "tile_26662edf7169.elf": (
                2472, "297ef535d402eac02bb1e6d4182e865ac7216dbbe17db1a58f71f187c0138fa9",
                "tile_26662edf71", "v2b_c28_i8_tree", 10, 2),
        }
        self.assertEqual(sorted(expected), [os.path.basename(f) for f in files])
        total_sync = 0
        total_ctrl = 0
        total_waived = 0
        for name in sorted(expected):
            p = os.path.join(d, name)
            size, sha_exp, func, case, sync_exp, ctrl_exp = expected[name]
            data = open(p, "rb").read()
            sha = hashlib.sha256(data).hexdigest()
            me = by_name[name]
            self.assertEqual(sha, sha_exp, p)
            self.assertEqual(sha, me["sha256"], p)
            self.assertEqual(len(data), size, p)
            self.assertEqual(len(data), me["bytes"], p)
            self.assertEqual(me.get("funcs"), [func], p)
            self.assertEqual(sorted(G._extract_kernel_raws(p).keys()), [func], p)
            self.assertEqual(me.get("cases"), [case], p)
            self.assertIn(sha, G.REVIEWED_P1_ELF_SHA256, p)
            self.assertIn(sha, G.BASELINE_ELF_SHA256, p)
            # The whitelist reason records the later device evidence (task-68
            # sync per lead), while the manifest device field remains the
            # historical pre-device record.
            reason = G.REVIEWED_P1_ELF_SHA256[sha]
            for token in ("task-59", "task-62",
                          "local --local-only 41/41 PASS",
                          "device --device-only --include-v2b 8/8 bit-exact PASS",
                          "22:04-22:06"):
                self.assertIn(token, reason, p)
            r = G.validate_elf(p, strict=True, waiver=True)
            self.assertTrue(r.ok, "%s: %s" % (p, r.text()))
            self.assertEqual(r.errors, [], "%s: %s" % (p, r.text()))
            self.assertIn("reviewed P1 addition", r.waiver_reason or "", p)
            sync = sum(f.count for f in r.findings
                       if f.code == "ISA_SYNC_UNVERIFIED")
            ctrl = sum(f.count for f in r.findings
                       if f.code == "ISA_CTRL_UNVERIFIED")
            self.assertEqual((sync, ctrl), (sync_exp, ctrl_exp), p)
            self.assertEqual(r.waived_count, sync + ctrl, p)
            self.assertTrue(r.has_code("CFG_SEMANTICS_ASSUMPTION", "INFO"), p)
            self.assertFalse(any(
                f.code not in ("ISA_SYNC_UNVERIFIED", "ISA_CTRL_UNVERIFIED",
                               "CFG_SEMANTICS_ASSUMPTION")
                for f in r.findings), "%s: %s" % (p, r.text()))
            total_sync += sync
            total_ctrl += ctrl
            total_waived += r.waived_count
            r2 = G.validate_elf(p, strict=True, waiver=False)
            self.assertFalse(r2.ok, p)
            self.assertEqual(sorted(set(f.code for f in r2.errors)),
                             ["ISA_CTRL_UNVERIFIED", "ISA_SYNC_UNVERIFIED"],
                             r2.text())
            self.assertFalse(r2.has_code("CFG_", "ERROR"), p)
            self.assertEqual(r2.waived_count, 0, p)
        self.assertEqual((total_sync, total_ctrl), (73, 16))
        self.assertEqual(total_waived, 89)

    def test_reviewed_p1_tileir_v2c_elfs_withdrawn(self) -> None:
        """task-66: v2c row_tiles whitelist revoked after device failure.

        kc-elem's single device run of c29 failed: rows 0..4 matched but rows
        5..7 were not written.  Root cause: TMA multi-row box semantics cannot
        express non-overlapping multi-row tiles (row start advances in
        blockIdx units; box rows=2 overlaps).  row_tiles is withdrawn and the
        three v2c ELFs were deleted; their SHAs must never be re-added to the
        exact-SHA whitelist.  If frozen copies still exist locally they must
        fail closed under strict validation.
        """
        revoked = {
            "43c70a0ae95be0038f747c7dadf7a0734a6323214c786ab924cbc1cd9b6cb987",
            "e58e9ef775bcedba381d4ce52f902bf6b045dbeee82a3189bdf7868267735e14",
            "9974499486b2746e8d849fc1bdbe789fb2d2b21e87fa643d1df16d0431c57c60",
        }
        self.assertFalse(revoked & set(G.REVIEWED_P1_ELF_SHA256))
        self.assertFalse(revoked & set(G.BASELINE_ELF_SHA256))
        self.assertFalse(any("tileir/v2c" in str(v)
                             for v in G.REVIEWED_P1_ELF_SHA256.values()))
        self.assertFalse(any("tileir/v2c" in str(v)
                             for v in G.KNOWN_ELF_ALIASES.values()))
        d = os.path.join(TILEIR_DIR, "v2c")
        for name in ("tile_ad6e261e3fdf.elf", "tile_1f269c71ea9f.elf",
                     "tile_a1edf812b6a7.elf"):
            p = os.path.join(d, name)
            if not os.path.exists(p):
                continue
            sha = hashlib.sha256(open(p, "rb").read()).hexdigest()
            self.assertIn(sha, revoked, p)
            r = G.validate_elf(p, strict=True, waiver=True)
            self.assertFalse(r.ok, "%s: revoked v2c must fail closed" % p)
            codes = {f.code for f in r.errors}
            self.assertIn("ISA_SYNC_UNVERIFIED", codes, r.text())
            self.assertIn("ISA_CTRL_UNVERIFIED", codes, r.text())
            self.assertEqual(r.waived_count, 0, p)

    def test_reviewed_p1_tileir_wide_elfs(self) -> None:
        """task-59 wide row_tiles: exact-SHA reviewed ELFs (2 files, offline).

        Guard review task-68.  kc-elem reported local --local-only 51/51 PASS;
        device NOT RUN yet (pending lead approval).  Both ELFs are
        re-emitted byte-identically.  Plain --allow-waiver passes after this
        enrollment (policy-only findings); c30 additionally passes the
        --template-policy structural contract, while c31's f16-in +
        f32-rowparam + u8-out recipe is outside the v1 template grammar and
        still reports TEMPLATE_* under --template-policy.
        """
        d = os.path.join(TILEIR_DIR, "wide")
        files = sorted(glob.glob(os.path.join(d, "tile_*.elf")))
        self.assertEqual(len(files), 2, files)
        manifest = json.load(open(os.path.join(d, "manifest.json")))
        self.assertEqual(manifest.get("count"), 2)
        self.assertIn("task-59", manifest.get("task", ""))
        self.assertIn("51/51 PASS", manifest.get("checks", {}).get("local", ""))
        self.assertIn("NOT RUN", manifest.get("checks", {}).get("device", ""))
        by_name = {e["elf"]: e for e in manifest["elfs"]}
        self.assertEqual(sorted(by_name), [os.path.basename(f) for f in files])
        expected = {
            "tile_dbd4f042642e.elf": (
                2472, "71256a94120dd74027b562e73681a788f3e5f2e0be1551038e170abb5765d961",
                "tile_dbd4f04264", "wide_c30_f32_affine_relu_800", 9, 2, 9),
            "tile_755d2fda1724.elf": (
                2472, "4d0c1f0029ee6a1e8780ac2467fee0287b032d4ff8b8b5f36fce00e0ddfe6969",
                "tile_755d2fda17", "wide_c31_rowparam_f16_u8_1100", 11, 2, 0),
        }
        self.assertEqual(sorted(expected), [os.path.basename(f) for f in files])
        total_waived = 0
        for name in sorted(expected):
            p = os.path.join(d, name)
            size, sha_exp, func, case, sync_exp, ctrl_exp, ps_exp = expected[name]
            data = open(p, "rb").read()
            sha = hashlib.sha256(data).hexdigest()
            me = by_name[name]
            self.assertEqual(sha, sha_exp, p)
            self.assertEqual(sha, me["sha256"], p)
            self.assertEqual(len(data), size, p)
            self.assertEqual(len(data), me["bytes"], p)
            self.assertEqual(me.get("funcs"), [func], p)
            self.assertEqual(sorted(G._extract_kernel_raws(p).keys()), [func], p)
            self.assertEqual(me.get("cases"), [case], p)
            self.assertIn(sha, G.REVIEWED_P1_ELF_SHA256, p)
            self.assertIn(sha, G.BASELINE_ELF_SHA256, p)
            reason = G.REVIEWED_P1_ELF_SHA256[sha]
            for token in ("task-59", "task-68", "device NOT RUN",
                          "pending lead approval",
                          "local --local-only 51/51 PASS",
                          "presave %d" % ps_exp):
                self.assertIn(token, reason, p)
            if name == "tile_dbd4f042642e.elf":
                self.assertIn("template-policy passes", reason, p)
            else:
                self.assertIn("--template-policy still TEMPLATE_*", reason, p)
            r = G.validate_elf(p, strict=True, waiver=True)
            self.assertTrue(r.ok, "%s: %s" % (p, r.text()))
            self.assertEqual(r.errors, [], "%s: %s" % (p, r.text()))
            self.assertIn("reviewed P1 addition", r.waiver_reason or "", p)
            sync = sum(f.count for f in r.findings
                       if f.code == "ISA_SYNC_UNVERIFIED")
            ctrl = sum(f.count for f in r.findings
                       if f.code == "ISA_CTRL_UNVERIFIED")
            self.assertEqual((sync, ctrl), (sync_exp, ctrl_exp), p)
            self.assertEqual(r.waived_count, sync + ctrl, p)
            self.assertTrue(r.has_code("CFG_SEMANTICS_ASSUMPTION", "INFO"), p)
            self.assertFalse(any(
                f.code not in ("ISA_SYNC_UNVERIFIED", "ISA_CTRL_UNVERIFIED",
                               "CFG_SEMANTICS_ASSUMPTION")
                for f in r.findings), "%s: %s" % (p, r.text()))
            r2 = G.validate_elf(p, strict=True, waiver=False)
            self.assertFalse(r2.ok, p)
            self.assertEqual(sorted(set(f.code for f in r2.errors)),
                             ["ISA_CTRL_UNVERIFIED", "ISA_SYNC_UNVERIFIED"],
                             r2.text())
            self.assertEqual(r2.waived_count, 0, p)
            total_waived += r.waived_count
        self.assertEqual(total_waived, 24)
        # Template-policy boundary: c30 is covered by the audited pointwise
        # skeleton; c31 is a new wide/rowparam/f16->u8 recipe not in the v1
        # grammar (756/0c, d40/00 NOP, mixed load b4).  This is a documented
        # limitation, not a regression: plain --allow-waiver accepts c31 via
        # the exact-SHA review above.
        p30 = os.path.join(d, "tile_dbd4f042642e.elf")
        r30 = G.validate_elf(p30, strict=True, waiver=True, template_policy=True)
        self.assertTrue(r30.ok, r30.text())
        self.assertEqual(r30.errors, [], r30.text())
        self.assertEqual(r30.waived_count, 11, r30.text())
        self.assertFalse(any(f.code.startswith("TEMPLATE_")
                             for f in r30.findings), r30.text())
        p31 = os.path.join(d, "tile_755d2fda1724.elf")
        r31 = G.validate_elf(p31, strict=True, waiver=True, template_policy=True)
        self.assertFalse(r31.ok, r31.text())
        self.assertEqual(sorted(set(f.code for f in r31.errors)),
                         ["TEMPLATE_BODY", "TEMPLATE_CONTROL", "TEMPLATE_OP",
                          "TEMPLATE_SYNC"], r31.text())
        # Base policy findings are still waived by the SHA review; only the
        # opt-in template contract reports unwaived errors.
        self.assertEqual(r31.waived_count, 13, r31.text())
        self.assertFalse(any(f.code in ("ISA_SYNC_UNVERIFIED",
                                        "ISA_CTRL_UNVERIFIED")
                             for f in r31.errors), r31.text())
        for case, waived_exp in (
                ("wide_c30_f32_affine_relu_800", 11),
                ("wide_c31_rowparam_f16_u8_1100", 13)):
            plan = os.path.join(d, "device", case, "plan.xkg")
            rp = G.validate_plan(plan, strict=True, waiver=True)
            self.assertTrue(rp.ok, "%s: %s" % (plan, rp.text()))
            self.assertEqual(rp.errors, [], rp.text())
            self.assertEqual(rp.waived_count, waived_exp, rp.text())


class TestBaselinePlans(unittest.TestCase):
    def test_plans_strict_with_waiver_pass(self) -> None:
        # P_CT2D is a known negative gather probe (K=128 > 64) since task-71;
        # it is asserted separately in TestGatherThreadGuard.
        for p in (P_ZERO, P_CYCLE, P_DEMO, P_E2E_MISSING):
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

    def test_known_elf_alias_resolves_convSplitHW(self) -> None:
        # The stock e2e plan references convSplitHW.elf, the device push name
        # of conv_16x16_c16_oc16_3x3_f16.elf.  Default validation stays
        # tolerant (alias not applied unless requested); passing
        # KNOWN_ELF_ALIASES resolves it and validates the resolved image.
        r = G.validate_plan(P_E2E_MISSING, strict=True, waiver=True,
                            elf_aliases=G.KNOWN_ELF_ALIASES)
        self.assertTrue(r.ok, r.text())
        self.assertFalse(r.has_code("PLAN_ELF_UNRESOLVED"))
        # Strict no-waiver mode still flags baseline ISA policy findings,
        # never an unresolved-ELF error.
        r2 = G.validate_plan(P_E2E_MISSING, strict=True, waiver=False,
                             elf_aliases=G.KNOWN_ELF_ALIASES)
        self.assertFalse(r2.ok)
        self.assertFalse(r2.has_code("PLAN_ELF_UNRESOLVED"))
        codes = {f.code for f in r2.findings
                 if f.severity == "ERROR" or
                 (f.severity == "WARN" and not getattr(f, "waived", False))}
        self.assertTrue(codes.issubset({
            "ISA_CTRL_UNVERIFIED", "ISA_CTRL_UNCONFIRMED",
            "ISA_SYNC_UNVERIFIED"}), sorted(codes))

    def test_ct2d_quota_policy(self) -> None:
        r = G.validate_plan(P_CT2D, strict=True, waiver=True)
        # task-71: the baseline ct2d probe is K=128 (>64), so the plan is now
        # rejected by the non-waivable gather thread guard; its quota policy
        # finding remains waived as before.
        self.assertFalse(r.ok)
        self.assertTrue(r.has_code("E_GATHER_THREADS", "ERROR"), r.text())
        self.assertFalse(r.has_code("E_GATHER_THREADS", "WARN", waived=True))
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
# 3a. Stock gather*TmaSt thread/K envelope guard (task-71)
# ---------------------------------------------------------------------------

GATHER_K64_PLAN = P("artifacts", "xmnpu", "fsr402_gather_kprobe", "k64",
                    "plan.xkg")
GATHER_PROBE_DIR = P("artifacts", "xmnpu", "fsr402_gather_kprobe")


class TestGatherThreadGuard(_TmpMixin, unittest.TestCase):
    """Fail-closed guard for gather*TmaSt (K<=64, block threads<=2048)."""

    def _gather_plan(self, K=64, block=(32, 64, 1),
                     kernel="gatherInt8TmaSt", u32=None,
                     name="gather.plan"):
        if u32 is None:
            u32 = [1, 16, K, K, 16, K, 1, 1]
        # Honour a caller-supplied one-arg u32 override for malformed cases.
        if u32 and isinstance(u32[0], str):
            uargs = " ".join(u32)
        else:
            uargs = " ".join("arg=u32:%d" % v for v in u32)
        txt = (
            "buf d 5120 in\n"
            "buf o 5120 out\n"
            "buf idx 4352 in\n"
            "node n0 elf30_gatherFloat.elf %s "
            "arg=tma:o:1:0:16,%d,1:16,%d,1,1:16,%d,1,1 "
            "arg=va:d arg=va:idx %s "
            "block=%d,%d,%d dispatch=1,1,1 grid=1,1,1 shared=0x20000 "
            "interleave=1 traversal=0\n"
            % (kernel, K, K, K, uargs, block[0], block[1], block[2]))
        return self.tmpfile(name, txt.encode())

    def test_stock_k64_passes_plan_and_host(self) -> None:
        self.assertTrue(os.path.isfile(GATHER_K64_PLAN), GATHER_K64_PLAN)
        r = G.validate_plan(GATHER_K64_PLAN, strict=True, waiver=True)
        self.assertTrue(r.ok, r.text())
        self.assertFalse(r.has_code("E_GATHER_THREADS"))
        h = G.host_constraints(GATHER_K64_PLAN)
        self.assertTrue(h["ok"], h)
        self.assertFalse(any(v["code"] == "HOST_GATHER_THREADS"
                             for v in h["violations"]), h)
        # k63 is also safe.
        p63 = P(GATHER_PROBE_DIR, "k63", "plan.xkg")
        r63 = G.validate_plan(p63, strict=True, waiver=True)
        self.assertTrue(r63.ok, r63.text())

    def test_known_overlimit_probes_rejected(self) -> None:
        # K=65/K=66 fail on device; split-block variants (by=64, K>64) also
        # fail because the stock kernel has no K-block loop and K>64 is
        # rejected at runtime (notes/xmnpu-mvs-probe.md §2.1).
        cases = [("k65", "K=65"), ("k66", "K=66"), ("k65_by64", "K=65"),
                 ("k66_by64", "K=66"), ("k80_by64", "K=80"),
                 ("k128_by64", "K=128"), ("k128_by32", "K=128")]
        for name, needle in cases:
            p = P(GATHER_PROBE_DIR, name, "plan.xkg")
            self.assertTrue(os.path.isfile(p), p)
            r = G.validate_plan(p, strict=True, waiver=True)
            self.assertFalse(r.ok, (name, r.text()))
            self.assertTrue(r.has_code("E_GATHER_THREADS", "ERROR"),
                            (name, r.text()))
            self.assertFalse(r.has_code("E_GATHER_THREADS", "WARN",
                                        waived=True), name)
            msgs = [f.message for f in r.findings
                    if f.code == "E_GATHER_THREADS"]
            self.assertTrue(any(needle in m for m in msgs), (name, msgs))
            self.assertIn("§9.25", msgs[0])

    def test_tinyyolov2_like_k112_and_split_block_rejected(self) -> None:
        # mi12 (tinyyolov2) hit the device hang/failure with
        # block={32,112,1}, K=112 (3584 threads) -- the case that motivated
        # task-71 (notes/xmnpu-lowering.md §12).
        p = self._gather_plan(K=112, block=(32, 112, 1), name="ty2.plan")
        r = G.validate_plan(p, strict=True, waiver=True)
        self.assertFalse(r.ok, r.text())
        self.assertTrue(r.has_code("E_GATHER_THREADS", "ERROR"), r.text())
        msg = [f.message for f in r.findings
               if f.code == "E_GATHER_THREADS"][0]
        self.assertIn("3584 threads > 2048", msg)
        self.assertIn("K=112 > 64", msg)
        self.assertIn("safe: block={32,K,1} with K<=64", msg)
        # K=65 with block_y clamped to 64 (split-block lowering attempt):
        # threads are 2048 but the K argument is still >64.
        p2 = self._gather_plan(K=65, block=(32, 64, 1), name="ty2_split.plan")
        r2 = G.validate_plan(p2, strict=True, waiver=True)
        self.assertFalse(r2.ok, r2.text())
        self.assertTrue(r2.has_code("E_GATHER_THREADS", "ERROR"), r2.text())
        msg2 = [f.message for f in r2.findings
                if f.code == "E_GATHER_THREADS"][0]
        self.assertIn("K=65 > 64", msg2)
        # K<=64 at the envelope edge stays clean.
        p64 = self._gather_plan(K=64, block=(32, 64, 1), name="k64_edge.plan")
        r64 = G.validate_plan(p64, strict=True, waiver=True)
        self.assertFalse(r64.has_code("E_GATHER_THREADS"), r64.text())

    def test_thread_and_block_y_caps(self) -> None:
        # block_y=65 at K=64: threads=2080 and block_y>64.
        p = self._gather_plan(K=64, block=(32, 65, 1), name="by65.plan")
        r = G.validate_plan(p, strict=True, waiver=True)
        self.assertTrue(r.has_code("E_GATHER_THREADS", "ERROR"), r.text())
        msg = [f.message for f in r.findings
               if f.code == "E_GATHER_THREADS"][0]
        self.assertIn("2080 threads > 2048", msg)
        self.assertIn("block_y=65 > 64", msg)
        # Custom bx=65,by=32: 2080 threads > 2048.
        p2 = self._gather_plan(K=64, block=(65, 32, 1), name="bx65.plan")
        r2 = G.validate_plan(p2, strict=True, waiver=True)
        self.assertTrue(r2.has_code("E_GATHER_THREADS", "ERROR"), r2.text())
        self.assertIn("2080 threads > 2048",
                      [f.message for f in r2.findings
                       if f.code == "E_GATHER_THREADS"][0])
        # 64*32=2048 exactly, block_y=32, K=64: inside the envelope.
        p3 = self._gather_plan(K=64, block=(64, 32, 1), name="edge2048.plan")
        r3 = G.validate_plan(p3, strict=True, waiver=True)
        self.assertFalse(r3.has_code("E_GATHER_THREADS"), r3.text())

    def test_all_gather_tma_stock_kernels_covered(self) -> None:
        for kernel in ("gatherHalfTmaSt", "gatherFloatTmaSt",
                       "gatherInt8TmaSt", "gatherUint8TmaSt",
                       "gatherInt16TmaSt", "gatherUint16TmaSt",
                       "gatherInt32TmaSt", "gatherUint32TmaSt"):
            p = self._gather_plan(K=112, block=(32, 112, 1),
                                  kernel=kernel, name="%s.plan" % kernel)
            r = G.validate_plan(p, strict=False, waiver=True)
            self.assertTrue(r.has_code("E_GATHER_THREADS", "ERROR"),
                            (kernel, r.text()))

    def test_malformed_or_missing_u32_args_fail_closed(self) -> None:
        # No u32 args at all: cannot prove K<=64 -> reject.
        txt = (
            "buf d 5120 in\nbuf o 5120 out\nbuf idx 4352 in\n"
            "node n0 elf30_gatherFloat.elf gatherInt8TmaSt "
            "arg=tma:o:1:0:16,64,1:16,64,1,1:16,64,1,1 "
            "arg=va:d arg=va:idx block=32,64,1 dispatch=1,1,1\n")
        r = G.validate_plan(self.tmpfile("nou32.plan", txt.encode()),
                            strict=True, waiver=True)
        self.assertTrue(r.has_code("E_GATHER_THREADS", "ERROR"), r.text())
        msg = [f.message for f in r.findings
               if f.code == "E_GATHER_THREADS"][0]
        self.assertIn("expected 8 u32 scalar args", msg)
        # Only four u32 args (truncated launch).
        p2 = self._gather_plan(K=64, block=(32, 64, 1), name="short.plan",
                               u32=["arg=u32:1", "arg=u32:16",
                                    "arg=u32:64", "arg=u32:64"])
        r2 = G.validate_plan(p2, strict=True, waiver=True)
        self.assertTrue(r2.has_code("E_GATHER_THREADS", "ERROR"), r2.text())
        # Unparseable u32 argument.
        p3 = self._gather_plan(K=64, block=(32, 64, 1), name="bad.plan",
                               u32=["arg=u32:abc"])
        r3 = G.validate_plan(p3, strict=True, waiver=True)
        self.assertTrue(r3.has_code("E_GATHER_THREADS", "ERROR"), r3.text())
        # Non-gather kernels are not matched by the family rule.
        self.assertTrue(G._is_gather_tma_kernel("gatherInt8TmaSt"))
        self.assertFalse(G._is_gather_tma_kernel("gatherInt8"))
        self.assertFalse(G._is_gather_tma_kernel("zeroKernel"))
        self.assertFalse(G._is_gather_tma_kernel("gatherTmaStX"))

    def test_host_constraints_rejects_gather_overlimit(self) -> None:
        p = self._gather_plan(K=112, block=(32, 112, 1), name="host112.plan")
        h = G.host_constraints(p)
        self.assertFalse(h["ok"], h)
        self.assertEqual([v["code"] for v in h["violations"]],
                         ["HOST_GATHER_THREADS"])
        self.assertIn("K=112 > 64", h["violations"][0]["message"])
        # K=64 synthetic is host-clean.
        p64 = self._gather_plan(K=64, block=(32, 64, 1), name="host64.plan")
        h64 = G.host_constraints(p64)
        self.assertTrue(h64["ok"], h64)


# ---------------------------------------------------------------------------
# 3a2. Large-plan advisory (task-70)
# ---------------------------------------------------------------------------

class TestLargePlanAdvisory(_TmpMixin, unittest.TestCase):
    """PLAN_LARGE_INSTANTIATE is a non-blocking non-waivable WARN >4096."""

    def _large_plan(self, n, name=None):
        lines = ["buf in 4096 in", "buf zout 4096 out"]
        lines += ["node z%d asm_kernels.elf zeroKernel arg=ptr:zout "
                  "arg=ptr:in arg=u64:300" % i for i in range(n)]
        return self.tmpfile(name or "large_%d.plan" % n,
                            ("\n".join(lines) + "\n").encode())

    def test_constants(self) -> None:
        self.assertEqual(G.PLAN_LARGE_INSTANTIATE_THRESHOLD, 4096)
        self.assertEqual(G.PLAN_SINGLE_INSTANTIATE_OBSERVED_MAX_NODES, 7081)
        self.assertEqual(G.PLAN_SINGLE_INSTANTIATE_OBSERVED_MAX_ARGBYTES,
                         1622452)
        self.assertIn("PLAN_LARGE_INSTANTIATE", G.NONWAIVABLE_CODES)

    def test_4096_nodes_silent(self) -> None:
        p = self._large_plan(4096)
        r = G.validate_plan(p, strict=True, waiver=True)
        self.assertTrue(r.ok, r.text())
        self.assertFalse(r.has_code("PLAN_LARGE_INSTANTIATE"))
        self.assertEqual(r.warnings, [])

    def test_4097_nodes_warn_but_pass(self) -> None:
        p = self._large_plan(4097)
        r = G.validate_plan(p, strict=True, waiver=True)
        self.assertTrue(r.ok, r.text())
        self.assertEqual(r.errors, [])
        self.assertTrue(r.has_code("PLAN_LARGE_INSTANTIATE", "WARN"), r.text())
        self.assertFalse(r.has_code("PLAN_LARGE_INSTANTIATE", "WARN",
                                    waived=True))
        msg = [f.message for f in r.warnings
               if f.code == "PLAN_LARGE_INSTANTIATE"][0]
        self.assertIn("above the 4096-node auto-split threshold", msg)
        self.assertIn("split-nodes 3000", msg)
        self.assertIn("7082 nodes / 1,622,560 arg-bytes failed", msg)
        self.assertIn("Non-blocking advisory", msg)

    def test_7082_nodes_warn_exceeds_observed_limit(self) -> None:
        p = self._large_plan(7082)
        r = G.validate_plan(p, strict=True, waiver=True)
        self.assertTrue(r.ok, r.text())
        self.assertTrue(r.has_code("PLAN_LARGE_INSTANTIATE", "WARN"), r.text())
        msg = [f.message for f in r.warnings
               if f.code == "PLAN_LARGE_INSTANTIATE"][0]
        self.assertIn("exceeds observed libxnumd single-instantiate limit",
                      msg)
        self.assertIn("7081 nodes / 1622452 arg-bytes", msg)
        self.assertIn("7082 nodes / 1,622,560 arg-bytes failed", msg)
        self.assertIn("split-nodes 3000", msg)


# ---------------------------------------------------------------------------
# 3b. Stock convSplitHW geometry guard (task-57)
# ---------------------------------------------------------------------------

class TestConvSplitGeometry(_TmpMixin, unittest.TestCase):
    """Device-probed geometry matrix + plan integration (host only)."""

    # (H,W,C,OC,K,pad) verified safe by notes/xmnpu-conv-geometry.md
    SAFE_CASES = [
        (16, 16, 64, 64, 3, 1),    # OW=16 (<=16)
        (16, 32, 64, 64, 3, 1),    # OW=32 (%16==0)
        (13, 13, 256, 48, 1, 0),   # squeezenet11 conv13, K=1
        (16, 17, 16, 64, 3, 1),    # C=16
        (16, 17, 64, 16, 3, 1),    # OC=16
        (16, 48, 64, 64, 5, 2),    # K=5 pad=2 PASS
    ]
    # conservative UNSAFE cases (>=5 known FAILs from the task-54 matrix)
    UNSAFE_CASES = [
        (16, 17, 64, 64, 3, 1),
        (16, 28, 64, 64, 3, 1),
        (16, 40, 32, 64, 3, 1),
        (28, 56, 64, 64, 3, 1),    # resnet18_v2 stage1_conv0
        (16, 40, 64, 64, 5, 0),    # K=5 pad=0 OW=36 FAIL
        (16, 17, 128, 64, 3, 1),
    ]

    def _conv_plan(self, H: int, W: int, C: int, OC: int, K: int,
                   pad: int, name: str = "conv.plan",
                   stride: int = 1) -> Tuple[str, int]:
        line, p = CO.node_line(
            "n1", "conv_16x16_c16_oc16_3x3_f16.elf", "convSplitHW",
            H, W, C, OC, K, K, pad=pad, stride=stride, dtype="f16")
        txt = ("# synthetic task-57 conv plan\n"
               "buf in %d in\nbuf w %d in\nbuf out %d out\n%s\n"
               % (p["in_size"], p["w_size"], p["out_size"], line))
        return self.tmpfile(name, txt.encode()), p

    def test_matrix_safe_and_unsafe(self) -> None:
        for (H, W, C, OC, K, pad) in self.SAFE_CASES:
            safe, reason, sug = CG.check_convsplit_geometry(
                "f16", H, W, C, OC, K, K, pad=pad)
            self.assertTrue(safe, (H, W, C, OC, K, pad, reason))
            self.assertIn("safe:", reason)
            self.assertEqual(sug, "")
        for (H, W, C, OC, K, pad) in self.UNSAFE_CASES:
            safe, reason, sug = CG.check_convsplit_geometry(
                "f16", H, W, C, OC, K, K, pad=pad)
            self.assertFalse(safe, (H, W, C, OC, K, pad, reason))
            self.assertIn("unsafe:", reason)
            self.assertTrue(sug, reason)

    def test_hard_constraints_and_unverified_modes(self) -> None:
        # invalid channel/resource/mode constraints fail closed
        cases = [
            ("f16", 16, 32, 24, 64, 3, 3, 1),   # C%16 != 0
            ("f16", 16, 32, 64, 24, 3, 3, 1),   # bad OC
            ("f16", 16, 32, 64, 64, 3, 5, 1),   # non-square
            ("f16", 16, 32, 64, 64, 5, 5, 0),   # matrix FAIL (OW=28; kept)
            ("i8", 16, 32, 16, 16, 3, 3, 1),    # i8 unverified by task-54
            ("f16", 23, 56, 64, 128, 1, 1, 0),  # smem 534528 >= 0x80000
        ]
        for (dt, H, W, C, OC, KH, KW, pad) in cases:
            safe, reason, sug = CG.check_convsplit_geometry(
                dt, H, W, C, OC, KH, KW, pad=pad)
            self.assertFalse(safe, (dt, H, W, C, OC, KH, KW, pad))
            self.assertTrue(sug, reason)
        safe, reason, _ = CG.check_convsplit_geometry(
            "f16", 16, 32, 64, 64, 3, 3, pad=1, stride=2)
        self.assertFalse(safe)
        self.assertIn("stride", reason)

    def test_k1_width_alignment_rule(self) -> None:
        """task-65: K=1 OC>64 unaligned full-res OW is unsafe; OC<=64 stays
        safe (task-54 K1 probes + FSR4 probes), C=16 is not an exception."""
        unsafe = [
            (16, 56, 64, 128, 1, 1),    # task-65 resnet stage2_conv2 shape
            (28, 28, 128, 256, 1, 1),   # task-65 stage3_conv2 shape
            (14, 28, 128, 256, 2, 1),   # stride2: full-res OW=28 unsafe
            (23, 40, 16, 128, 1, 1),    # C=16 is NOT an exception (FSR4)
        ]
        for (H, W, C, OC, stride, pad) in unsafe:
            safe, reason, sug = CG.check_convsplit_geometry(
                "f16", H, W, C, OC, 1, 1, pad=pad, stride=stride)
            self.assertFalse(safe, (H, W, C, OC, stride, reason))
            self.assertIn("K=1", reason)
            self.assertIn("width alignment", reason)
            self.assertTrue(sug, reason)
        # aligned or narrow widths remain safe even with OC>64
        for W in (16, 32, 64):
            safe, reason, sug = CG.check_convsplit_geometry(
                "f16", 16, W, 64, 128, 1, 1, pad=0)
            self.assertTrue(safe, (W, reason))
            self.assertEqual(sug, "")
        # OC<=64 K=1 unaligned W=56 is task-54 PASS (C1_k1_w56_c64oc64)
        safe, reason, sug = CG.check_convsplit_geometry(
            "f16", 16, 56, 64, 64, 1, 1, pad=0)
        self.assertTrue(safe, reason)
        self.assertIn("K=1", reason)
        self.assertIn("<= 64", reason)
        self.assertEqual(sug, "")
        # i8 stays unverified, but the K=1 width diagnostic still fires.
        safe, reason, _ = CG.check_convsplit_geometry(
            "i8", 16, 56, 64, 128, 1, 1, pad=0)
        self.assertFalse(safe)
        self.assertIn("width alignment", reason)
        # stride2 aligned K=1 is still rejected (stride, not geometry) and
        # does not claim an alignment problem.
        safe, reason, _ = CG.check_convsplit_geometry(
            "f16", 16, 32, 64, 128, 1, 1, pad=0, stride=2)
        self.assertFalse(safe)
        self.assertIn("stride", reason)
        self.assertNotIn("width alignment", reason)
        # Plan-level hard rejection is non-waivable.
        bad, _ = self._conv_plan(16, 56, 64, 128, 1, 0, "k1_bad.plan")
        r = G.validate_plan(bad, strict=True, waiver=True)
        self.assertFalse(r.ok, r.text())
        self.assertTrue(r.has_code("E_CONV_GEOMETRY", "ERROR"), r.text())
        msg = "\n".join(f.message for f in r.findings
                         if f.code == "E_CONV_GEOMETRY")
        self.assertIn("K=1", msg)
        self.assertIn("OW=56", msg)
        bad2, _ = self._conv_plan(14, 28, 128, 256, 1, 0, "k1_s2_bad.plan",
                                  stride=2)
        r2 = G.validate_plan(bad2, strict=True, waiver=True)
        self.assertFalse(r2.ok, r2.text())
        self.assertTrue(r2.has_code("E_CONV_GEOMETRY", "ERROR"), r2.text())
        # Safe K=1 plans still pass (aligned, and OC<=64 unaligned).
        for W, OC, name in ((16, 128, "k1_ok16.plan"),
                            (64, 128, "k1_ok64.plan"),
                            (56, 64, "k1_ok_oc64.plan")):
            ok_plan, _ = self._conv_plan(16, W, 64, OC, 1, 0, name)
            r3 = G.validate_plan(ok_plan, strict=True, waiver=True)
            self.assertTrue(r3.ok, (W, OC, r3.text()))
            self.assertFalse(r3.has_code("E_CONV_GEOMETRY"))

    def test_k1_oc_gt64_width_alignment_rule(self) -> None:
        """task-67: K=1 OC>64 unaligned full-res OW is also unsafe when
        OW<=16 (resnet18_v2 stage4_conv2 W=14 OC=512 H=11 row band);
        aligned / width-padded / OC<=64 remain safe; task-69 later
        restricted K>=2 OW<=16 to OC<=64."""
        unsafe = [
            (11, 14, 256, 512, 1),   # stage4_conv2 W14 OC512 H11 (FAIL)
            (12, 14, 128, 512, 1),   # probe Q3 (FAIL)
            (13, 14, 128, 512, 1),   # probe Q4 (FAIL)
            (14, 14, 128, 512, 1),   # probe Q6 (FAIL)
            (11, 14, 256, 384, 1),   # probe P5 (FAIL)
            (11, 14, 256, 352, 1),   # probe Q2 raw JSON PASS: conservative
            (11, 13, 256, 512, 1),   # probe P7 raw JSON PASS: conservative
            (11, 15, 256, 256, 1),   # probe Q7 raw JSON PASS: conservative
        ]
        for (H, W, C, OC, stride) in unsafe:
            safe, reason, sug = CG.check_convsplit_geometry(
                "f16", H, W, C, OC, 1, 1, pad=0, stride=stride)
            self.assertFalse(safe, (H, W, C, OC, reason))
            self.assertIn("K=1", reason)
            self.assertIn("width alignment", reason)
            self.assertIn("conservative", reason)
            self.assertTrue(sug, reason)
        # stage4 stride2: full-resolution OW=14 (logical OW=7) is unsafe.
        safe, reason, sug = CG.check_convsplit_geometry(
            "f16", 11, 14, 256, 512, 1, 1, pad=0, stride=2)
        self.assertFalse(safe, reason)
        self.assertIn("width alignment", reason)
        self.assertIn("OW=14", reason)
        self.assertIn("stride=2", reason)

        # Aligned full-res widths remain safe even with OC>64.
        for (H, W, C, OC) in (
                (16, 16, 64, 128),      # task-65 existing safe
                (16, 16, 64, 256),      # aligned K=1 OC256
                (11, 16, 256, 256),     # probe P12 width_pad W14->16 OC256
                (10, 16, 256, 512),     # probe Q8 H10 W16 OC512
                (16, 32, 64, 128),      # task-65 existing safe
                (16, 64, 64, 128)):     # task-65 existing safe
            safe, reason, sug = CG.check_convsplit_geometry(
                "f16", H, W, C, OC, 1, 1, pad=0)
            self.assertTrue(safe, (H, W, C, OC, reason))
            self.assertEqual(sug, "")
        # H11 W16 OC512 exceeds SMEM_LIMIT; reject as smem, not alignment.
        safe, reason, sug = CG.check_convsplit_geometry(
            "f16", 11, 16, 256, 512, 1, 1, pad=0)
        self.assertFalse(safe, reason)
        self.assertIn("smem", reason)
        self.assertNotIn("width alignment", reason)
        self.assertIn("H<=10", sug)

        # OC<=64 unaligned K=1 remains device-verified safe.
        for (H, W, C, OC) in ((11, 14, 256, 64), (16, 14, 64, 64),
                              (16, 56, 64, 64)):
            safe, reason, sug = CG.check_convsplit_geometry(
                "f16", H, W, C, OC, 1, 1, pad=0)
            self.assertTrue(safe, (H, W, C, OC, reason))
            self.assertIn("<= 64", reason)
        # C=16 is not an exception for K=1 OC>64.
        safe, reason, _ = CG.check_convsplit_geometry(
            "f16", 11, 14, 16, 128, 1, 1, pad=0)
        self.assertFalse(safe)
        self.assertIn("width alignment", reason)
        # K=1 i8 width diagnostic still fires before dtype rejection.
        safe, reason, _ = CG.check_convsplit_geometry(
            "i8", 11, 14, 256, 128, 1, 1, pad=0)
        self.assertFalse(safe)
        self.assertIn("width alignment", reason)
        # K>=3 OW<=16 remains the task-54 safe single-column class.
        safe, reason, sug = CG.check_convsplit_geometry(
            "f16", 16, 10, 64, 64, 3, 3, pad=1)
        self.assertTrue(safe, reason)
        self.assertIn("OW=10", reason)
        self.assertEqual(sug, "")

        # Plan-level integration: stage4 and conservative cases hard-reject;
        # width_pad / aligned / OC<=64 / K>=3 OW<=16 plans still pass.
        for (H, W, C, OC, stride, pad, name) in (
                (11, 14, 256, 512, 1, 0, "k1_stage4.plan"),
                (11, 14, 256, 512, 2, 0, "k1_stage4_s2.plan"),
                (12, 14, 128, 512, 1, 0, "k1_big_h12.plan"),
                (11, 13, 256, 512, 1, 0, "k1_w13.plan"),
                (11, 15, 256, 256, 1, 0, "k1_w15.plan"),
                (11, 14, 256, 352, 1, 0, "k1_conservative.plan")):
            bad, _ = self._conv_plan(
                H, W, C, OC, 1, pad, name, stride=stride)
            report = G.validate_plan(bad, strict=True, waiver=True)
            self.assertFalse(report.ok, (name, report.text()))
            self.assertTrue(
                report.has_code("E_CONV_GEOMETRY", "ERROR"), report.text())
            msg = "\n".join(f.message for f in report.findings
                            if f.code == "E_CONV_GEOMETRY")
            self.assertIn("K=1", msg)
            self.assertIn("width alignment", msg)
        safe_plans = [
            (11, 16, 256, 256, 1, 0, "k1_pad16.plan"),
            (10, 16, 256, 512, 1, 0, "k1_h10w16.plan"),
            (11, 14, 256, 64, 1, 0, "k1_oc64.plan"),
        ]
        for (H, W, C, OC, stride, pad, name) in safe_plans:
            ok_plan, _ = self._conv_plan(
                H, W, C, OC, 1, pad, name, stride=stride)
            report = G.validate_plan(ok_plan, strict=True, waiver=True)
            self.assertTrue(report.ok, (name, report.text()))
            self.assertFalse(report.has_code("E_CONV_GEOMETRY"))
        k3_plan, _ = self._conv_plan(16, 10, 64, 64, 3, 1, "k3_col16.plan")
        report = G.validate_plan(k3_plan, strict=True, waiver=True)
        self.assertTrue(report.ok, report.text())
        self.assertFalse(report.has_code("E_CONV_GEOMETRY"))

    def test_k_ge2_oc_gt64_width_alignment_rule(self) -> None:
        """task-69: squeezenet11 conv21 (G2) K=3 pad1 W13 C64 OC256 is
        unsafe (36.2% ndiff/NaN); the task-54 OW<=16 exemption is removed
        for OC>64.  G1 C48 OC192 is a conservative reject; G3/G4 W16 and
        G5 OC64 K3 W13 remain safe."""
        safe, reason, sug = CG.check_convsplit_geometry(
            "f16", 13, 13, 64, 256, 3, 3, pad=1)
        self.assertFalse(safe, reason)
        for tok in ("K=3", "width alignment", "OC>64", "squeezenet11",
                    "conv21", "fail-closed"):
            self.assertIn(tok, reason)
        self.assertIn("W'=16", sug)
        self.assertIn("copy2d", sug)
        # G1 C48 OC192 W13 is device raw PASS but is conservatively rejected.
        safe, reason, sug = CG.check_convsplit_geometry(
            "f16", 13, 13, 48, 192, 3, 3, pad=1)
        self.assertFalse(safe, reason)
        self.assertIn("G1", reason)
        self.assertIn("conservative", reason)
        self.assertTrue(sug)
        # G3/G4 width-padded W16 (OW=16 aligned) and G5 OC=64 W13 pass.
        for (H, W, C, OC) in ((13, 16, 64, 256), (16, 16, 64, 256)):
            safe, reason, sug = CG.check_convsplit_geometry(
                "f16", H, W, C, OC, 3, 3, pad=1)
            self.assertTrue(safe, (H, W, C, OC, reason))
            self.assertIn("multiple of 16", reason)
            self.assertEqual(sug, "")
        safe, reason, sug = CG.check_convsplit_geometry(
            "f16", 13, 13, 64, 64, 3, 3, pad=1)
        self.assertTrue(safe, reason)
        self.assertIn("<= 64", reason)
        self.assertIn("G5", reason)
        self.assertEqual(sug, "")
        # OC<=64 single column stays safe; OC>64 unaligned fails at W10 too.
        safe, reason, _ = CG.check_convsplit_geometry(
            "f16", 16, 10, 64, 64, 3, 3, pad=1)
        self.assertTrue(safe, reason)
        safe, reason, sug = CG.check_convsplit_geometry(
            "f16", 16, 10, 64, 96, 3, 3, pad=1)
        self.assertFalse(safe, reason)
        self.assertIn("width alignment", reason)
        self.assertTrue(sug)
        # C=16 is not an exception for K>=2 OC>64 unaligned.
        safe, reason, _ = CG.check_convsplit_geometry(
            "f16", 13, 13, 16, 128, 3, 3, pad=1)
        self.assertFalse(safe, reason)
        self.assertIn("width alignment", reason)
        # Plan-level: squeeze conv21 / G1 are hard E_CONV_GEOMETRY errors;
        # G3/G4/G5 safe plans still validate.
        for (H, W, C, OC, name) in (
                (13, 13, 64, 256, "sq_conv21.plan"),
                (13, 13, 48, 192, "sq_g1_conservative.plan")):
            bad, _ = self._conv_plan(H, W, C, OC, 3, 1, name)
            report = G.validate_plan(bad, strict=True, waiver=True)
            self.assertFalse(report.ok, (name, report.text()))
            self.assertTrue(
                report.has_code("E_CONV_GEOMETRY", "ERROR"), report.text())
            msg = "\n".join(f.message for f in report.findings
                            if f.code == "E_CONV_GEOMETRY")
            self.assertIn("width alignment", msg)
            self.assertIn("fail-closed", msg)
        for (H, W, C, OC, name) in (
                (13, 16, 64, 256, "sq_g3_pad16.plan"),
                (16, 16, 64, 256, "sq_g4_w16.plan"),
                (13, 13, 64, 64, "sq_g5_oc64.plan")):
            ok_plan, _ = self._conv_plan(H, W, C, OC, 3, 1, name)
            report = G.validate_plan(ok_plan, strict=True, waiver=True)
            self.assertTrue(report.ok, (name, report.text()))
            self.assertFalse(report.has_code("E_CONV_GEOMETRY"))

    def test_resnet_and_squeeze_evidence_and_suggestion(self) -> None:
        safe, reason, sug = CG.check_convsplit_geometry(
            "f16", 28, 56, 64, 64, 3, 3, pad=1)
        self.assertFalse(safe)
        self.assertIn("OW=56", reason)
        self.assertIn("0x80000", sug)
        self.assertIn("W'=64", sug)
        self.assertIn("copy2d", sug)
        self.assertIn("H<=23", sug)
        safe, reason, _ = CG.check_convsplit_geometry(
            "f16", 13, 13, 256, 48, 1, 1, pad=0)
        self.assertTrue(safe, reason)
        self.assertIn("K=1", reason)
        # narrow whitelist is intentionally NOT trusted (documented FP).
        safe, reason, _ = CG.check_convsplit_geometry(
            "f16", 16, 30, 64, 64, 3, 3, pad=1)
        self.assertFalse(safe)

    def test_parse_geometry_and_inconsistency(self) -> None:
        line, p = CO.node_line(
            "n1", "conv_16x16_c16_oc16_3x3_f16.elf", "convSplitHW",
            28, 56, 64, 64, 3, 3, pad=1, dtype="f16")
        geom, err = CG.parse_conv_split_node_line(line)
        self.assertIsNone(err)
        assert geom is not None
        self.assertEqual((geom["H"], geom["W"], geom["C"], geom["OC"],
                          geom["KH"], geom["KW"], geom["pad"], geom["OH"],
                          geom["OW"], geom["smem"]),
                         (28, 56, 64, 64, 3, 3, 1, 28, 56, 520192))
        args = [t for t in line.split() if t.startswith("arg=")]
        geom2, err2 = CG.parse_conv_split_node_args(args)
        self.assertIsNone(err2)
        self.assertEqual(geom2["OW"], 56)  # type: ignore[index]
        bad_geom, bad_err = CG.parse_conv_split_node_args(args[:-1])
        self.assertIsNone(bad_geom)
        self.assertIn("expected", bad_err or "")
        # Tampered scalar (p9 OW) must be rejected, not silently trusted.
        tamp = [t for t in args]
        tamp[5 + 4] = "u32:57"
        bad_geom, bad_err = CG.parse_conv_split_node_args(tamp)
        self.assertIsNone(bad_geom)
        self.assertIn("disagree", bad_err or "")

    def test_validate_plan_hard_reject_and_safe_pass(self) -> None:
        self.assertIn("E_CONV_GEOMETRY", G.NONWAIVABLE_CODES)
        safe_plan, _ = self._conv_plan(16, 32, 64, 64, 3, 1, "safe.plan")
        r = G.validate_plan(safe_plan, strict=True, waiver=True)
        self.assertTrue(r.ok, r.text())
        self.assertFalse(r.has_code("E_CONV_GEOMETRY"))
        unsafe_plan, _ = self._conv_plan(28, 56, 64, 64, 3, 1, "unsafe.plan")
        for strict, waiver in ((True, True), (True, False), (False, True)):
            r = G.validate_plan(unsafe_plan, strict=strict, waiver=waiver)
            self.assertFalse(r.ok, (strict, waiver, r.text()))
            self.assertTrue(r.has_code("E_CONV_GEOMETRY", "ERROR"),
                            (strict, waiver, r.text()))
        r = G.validate_plan(unsafe_plan, strict=True, waiver=True)
        msg = "\n".join(f.message for f in r.findings
                        if f.code == "E_CONV_GEOMETRY")
        self.assertIn("shape H=28 W=56 C=64 OC=64 K=3x3 pad=1", msg)
        self.assertIn("0x80000", msg)
        self.assertIn("suggestion:", msg)
        # Tampered/scalar-missing args fail closed with E_CONV_GEOMETRY too.
        bad = self.tmpfile("bad_conv.plan", (
            "buf in 65536 in\nbuf w 65536 in\nbuf out 65536 out\n"
            "node n1 conv_16x16_c16_oc16_3x3_f16.elf convSplitHW "
            "arg=u32:1\n").encode())
        rb = G.validate_plan(bad, strict=True, waiver=True)
        self.assertFalse(rb.ok)
        self.assertTrue(rb.has_code("E_CONV_GEOMETRY", "ERROR"), rb.text())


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
# 4b. Task-50: control/sync classifiers, CFG hardening, host constraints
# ---------------------------------------------------------------------------

def _mkword(op: int, b4: int, reg: int, low: int, b5l: int) -> int:
    """Inverse of guard._decode_word for synthetic words."""
    return ((op & 0xFFF) << 52) | ((reg & 0xFF) << 44) | \
           ((b5l & 0xF) << 40) | ((b4 & 0xFF) << 32) | (low & 0xFFFFFFFF)


class TestControlSyncHost(_TmpMixin, unittest.TestCase):
    CRR_ELF = P("artifacts", "mac-analysis", "kernels", "elf01_CRRUint8.elf")
    ASM_ELF_DIR = P("artifacts", "xmnpu", "kernels")
    DEMO_ELF_DIR = P("artifacts", "xmnpu", "tile", "elfs")

    # -- pure classifiers ---------------------------------------------------
    def test_sync_classifier_matrix(self) -> None:
        W = _mkword
        verified = W(0xD60, 0x01, 0, 0, 0x01)
        self.assertEqual(G.classify_sync_word(verified)["status"], "verified")
        # observed variant (d60/01 b5l=1, low=1 in observed lows) -> known
        s = G.classify_sync_word(W(0xD60, 0x01, 0, 1, 0x01))
        self.assertEqual(s["status"], "known_unverified", s)
        self.assertTrue(s["fields_ok"])
        self.assertFalse(s["verified"])
        # known (b4,b5l)=(1,4) but low outside the observed set (multiples
        # of 0x1000)
        s = G.classify_sync_word(W(0xD60, 0x01, 0, 0x1234, 0x04))
        self.assertEqual(s["status"], "unknown_fields", s)
        # known (b4,b5l) but reg != 0
        s = G.classify_sync_word(W(0xD60, 0x01, 1, 0, 0x01))
        self.assertEqual(s["status"], "unknown_fields", s)
        # unobserved (b4,b5l) variant
        s = G.classify_sync_word(W(0xD60, 0x06, 0, 0, 0x06))
        self.assertEqual(s["status"], "unknown_variant", s)
        # non-sync word
        s = G.classify_sync_word(G.NOP_WORD)
        self.assertEqual(s["status"], "not_sync", s)
        self.assertFalse(s["sy"])

    def test_control_classifier_matrix(self) -> None:
        W = _mkword
        # d44/02 conditional branch: reg f7, b5l f, low[31:20]=0
        c = G.classify_control_word(W(0xD44, 0x02, 0xF7, 0x0D, 0x0F))
        self.assertTrue(c["form_ok"], c)
        self.assertTrue(c["branch"] and c["pc_relative"])
        self.assertEqual(c["imm"], 13)
        # wrong register
        self.assertFalse(
            G.classify_control_word(W(0xD44, 0x02, 0x00, 0x0D, 0x0F))["form_ok"])
        # nonzero high low bits (not s20)
        self.assertFalse(
            G.classify_control_word(W(0xD44, 0x02, 0xF7, 0x10000D, 0x0F))["form_ok"])
        # d54 unconditional; reg=0, b5l=f
        c = G.classify_control_word(W(0xD54, 0x02, 0, 0x1D, 0x0F))
        self.assertTrue(c["form_ok"] and c["branch"])
        self.assertEqual(c["imm"], 29)
        # d44/04 marker: reg=0x64, b5l=0, arbitrary low payload (observed)
        c = G.classify_control_word(W(0xD44, 0x04, 0x64, 0xFFFFFE61, 0))
        self.assertTrue(c["form_ok"], c)
        self.assertFalse(c["branch"])
        # d4c/06 marker must be the exact zero-payload word
        exact = W(0xD4C, 0x06, 0, 0, 0x0F)
        self.assertEqual(exact, 0xD4C00F0600000000)
        c = G.classify_control_word(exact)
        self.assertTrue(c["form_ok"], c)
        self.assertFalse(c["branch"])
        self.assertFalse(
            G.classify_control_word(W(0xD4C, 0x06, 0, 1, 0x0F))["form_ok"])
        self.assertIsNone(G.classify_control_word(G.NOP_WORD))

    # -- ELF policy findings from new checks --------------------------------
    def test_sync_unknown_variant_elf(self) -> None:
        secs = _sections(COPY_ELF)
        off = _ktext_word_off(secs, "copyKernel", 18)
        # copyKernel word 18 is d60/01 reg=0 low=0 b5l=1 (verified)
        self.assertEqual(
            struct.unpack_from("<Q", secs[".k_text.copyKernel"]["data"], 18 * 8)[0],
            0xD600010100000000)
        p = _copy_patch(COPY_ELF, self.tmpfile("sync_unknown.elf"),
                        [(off, struct.pack("<Q", _mkword(0xD60, 0x06, 0, 0, 0x06)))])
        r = G.validate_elf(p, strict=True, waiver=False)
        self.assertFalse(r.ok)
        self.assertTrue(any(f.code == "ISA_SYNC_UNKNOWN_VARIANT"
                            and f.kernel == "copyKernel"
                            for f in r.findings), r.text())
        self.assertFalse(any(f.code == "ISA_SYNC_UNVERIFIED"
                             and f.kernel == "copyKernel"
                             for f in r.findings), r.text())

    def test_sync_known_unverified_elf(self) -> None:
        secs = _sections(COPY_ELF)
        off = _ktext_word_off(secs, "copyKernel", 18)
        p = _copy_patch(COPY_ELF, self.tmpfile("sync_variant.elf"),
                        [(off, struct.pack("<Q", _mkword(0xD60, 0x01, 0, 1, 0x01)))])
        r = G.validate_elf(p, strict=True, waiver=False)
        self.assertFalse(r.ok)
        self.assertTrue(r.has_code("ISA_SYNC_UNVERIFIED", "ERROR"), r.text())
        self.assertFalse(r.has_code("ISA_SYNC_UNKNOWN_VARIANT", "ERROR"))

    def test_control_form_bad_fields_elf(self) -> None:
        secs = _sections(COPY_ELF)
        idx, off = _find_word(secs, "copyKernel", (0xD4, 0x4F, 0x7F, 0x02))
        w = struct.unpack_from("<Q", secs[".k_text.copyKernel"]["data"], idx * 8)[0]
        bad = (w | 0x100000)          # set low[20] => not s20 displacement
        p = _copy_patch(COPY_ELF, self.tmpfile("ctrl_bits.elf"),
                        [(off, struct.pack("<Q", bad))])
        r = G.validate_elf(p, strict=True, waiver=False)
        self.assertFalse(r.ok)
        self.assertTrue(r.has_code("ISA_CTRL_FORM_UNEXPECTED", "ERROR"), r.text())

    def test_control_form_bad_context_d4c06(self) -> None:
        secs = _sections(DEMOADD_ELF)
        # d60/01 b5l=7 immediately before d4c/06 at word 54 (DemoAddKernel)
        idx, off = _find_word(secs, "DemoAddKernel", (0xD6, 0x00, 0x07, 0x01))
        self.assertEqual(idx, 53)
        p = _copy_patch(DEMOADD_ELF, self.tmpfile("d4c_ctx.elf"),
                        [(off, struct.pack("<Q", G.NOP_WORD))])
        r = G.validate_elf(p, strict=True, waiver=False)
        self.assertFalse(r.ok)
        self.assertTrue(r.has_code("ISA_CTRL_FORM_UNEXPECTED", "ERROR"), r.text())

    def test_control_form_bad_context_d4404(self) -> None:
        secs = _sections(self.CRR_ELF)
        idx, off = _find_word(secs, "CRRUint8", (0xD4, 0x46, 0x40, 0x04))
        self.assertEqual(idx, 191)
        nxt = _ktext_word_off(secs, "CRRUint8", idx + 1)
        p = _copy_patch(self.CRR_ELF, self.tmpfile("d44_ctx.elf"),
                        [(nxt, struct.pack("<Q", G.NOP_WORD))])
        r = G.validate_elf(p, strict=True, waiver=False)
        self.assertFalse(r.ok)
        self.assertTrue(r.has_code("ISA_CTRL_FORM_UNEXPECTED", "ERROR"), r.text())

    def _unreachable_branch_elf(self, branch_word: int, name: str) -> str:
        """Entry d54 skips to EXIT at word 29; word 15 is unreachable."""
        secs = _sections(COPY_ELF)
        off0 = _ktext_word_off(secs, "copyKernel", 0)
        off15 = _ktext_word_off(secs, "copyKernel", 15)
        jump_exit = _mkword(0xD54, 0x02, 0, 29, 0x0F)
        return _copy_patch(COPY_ELF, self.tmpfile(name), [
            (off0, struct.pack("<Q", jump_exit)),
            (off15, struct.pack("<Q", branch_word)),
        ])

    def test_unreachable_branch_oob_is_hard(self) -> None:
        # d44/02 in unreachable code with an out-of-range target
        p = self._unreachable_branch_elf(
            _mkword(0xD44, 0x02, 0xF7, 0x70000, 0x0F), "unreach_oob.elf")
        r = G.validate_elf(p, strict=True, waiver=False)
        self.assertFalse(r.ok)
        self.assertTrue(r.has_code("CFG_BRANCH_OOB", "ERROR"), r.text())
        # even with a baseline-style waiver reason, CFG_BRANCH_OOB hard stays
        self.assertIn("CFG_BRANCH_OOB", G.NONWAIVABLE_CODES)

    def test_unreachable_self_loop_is_hard(self) -> None:
        # d54/02 in unreachable code targets itself (idx 15)
        p = self._unreachable_branch_elf(
            _mkword(0xD54, 0x02, 0, 0, 0x0F), "unreach_self.elf")
        r = G.validate_elf(p, strict=True, waiver=False)
        self.assertFalse(r.ok)
        self.assertTrue(r.has_code("CFG_SELF_LOOP", "ERROR"), r.text())
        self.assertIn("CFG_SELF_LOOP", G.NONWAIVABLE_CODES)

    # -- host_constraints API / CLI -----------------------------------------
    def test_host_elf_baseline(self) -> None:
        h = G.host_constraints(COPY_ELF)
        self.assertEqual(h["tool"], "xmnpu_host_constraints")
        self.assertEqual(h["kind"], "elf")
        self.assertTrue(h["ok"], h)
        self.assertEqual(h["violations"], [])
        self.assertEqual(h["text_layout"]["total_text"], 6400)
        entries = h["text_layout"]["entries"]
        self.assertEqual(len(entries), 10)
        self.assertEqual(entries[0]["kind"], "common")
        self.assertEqual(entries[0]["name"], ".text")
        kernels = [e for e in entries if e["kind"] == "kernel"]
        self.assertEqual(len(kernels), 9)
        # kernel running offsets: 0, 768, 1536, ...
        offs = [e["run_offset"] for e in kernels]
        self.assertEqual(offs, [i * 768 for i in range(8)] + [8 * 768])

    def test_host_elf_known_bad(self) -> None:
        h1 = G.host_constraints(BAD_SHDR_ELF)
        self.assertFalse(h1["ok"])
        self.assertTrue(any(v["code"] == "ELF_SHDR_BOUNDS"
                            for v in h1["violations"]), h1)
        h2 = G.host_constraints(NOKERNEL_ELF)
        self.assertFalse(h2["ok"])
        self.assertTrue(any(v["code"] == "HOST_TEXT_NO_KERNEL"
                            for v in h2["violations"]), h2)

    def test_host_elf_run_align_from_text_size(self) -> None:
        # .text before .k_text with size 1 shifts every .k_text run offset
        secs = _sections(COPY_ELF)
        ti = secs[".text"]["index"]
        shoff = secs["__shoff__"]["offset"]
        ent = secs["__shoff__"]["entsize"]
        data = bytearray(open(COPY_ELF, "rb").read())
        struct.pack_into("<Q", data, shoff + ti * ent + 32, 1)
        p = self.tmpfile("text_unalign.elf", bytes(data))
        h = G.host_constraints(p)
        self.assertFalse(h["ok"])
        self.assertTrue(any(v["code"] == "HOST_TEXT_RUN_ALIGN"
                            for v in h["violations"]), h)
        self.assertTrue(any(w["code"] == "HOST_TEXT_COMMON_UNALIGNED"
                            for w in h["warnings"]), h)
        r = G.validate_elf(p, strict=True, waiver=True)
        self.assertFalse(r.ok)
        self.assertTrue(r.has_code("HOST_TEXT_RUN_ALIGN", "ERROR"), r.text())
        self.assertIn("HOST_TEXT_RUN_ALIGN", G.NONWAIVABLE_CODES)

    def _host_layout_fake(self, sections: List[Tuple[str, int]]) -> Dict[str, Any]:
        class S:
            def __init__(self, name: str, size: int) -> None:
                self.name = name
                self.type = 1
                self.size = size

        class R:
            def __init__(self) -> None:
                self.sections = [S(n, z) for n, z in sections]
        return G._host_elf_layout(R())

    def test_host_elf_layout_synthetic(self) -> None:
        lay = self._host_layout_fake([(".k_text.k", 0x800001)])
        self.assertEqual([e["code"] for e in lay["errors"]],
                         ["HOST_TEXT_BLOCK_RANGE"])
        lay = self._host_layout_fake([(".k_text.k", 0)])
        self.assertEqual([e["code"] for e in lay["errors"]],
                         ["HOST_TEXT_EMPTY_KERNEL"])
        lay = self._host_layout_fake([(".text", 1)])
        self.assertEqual([e["code"] for e in lay["errors"]],
                         ["HOST_TEXT_NO_KERNEL"])
        self.assertEqual([w["code"] for w in lay["warnings"]],
                         ["HOST_TEXT_COMMON_UNALIGNED"])
        lay = self._host_layout_fake([(".k_text.k", 0x81)])
        self.assertEqual(lay["entries"][0]["aligned_size"], 0x100)
        self.assertEqual(lay["entries"][0]["blocks"], 2)
        self.assertEqual([w["code"] for w in lay["warnings"]],
                         ["HOST_TEXT_RAW_UNALIGNED"])
        self.assertEqual(lay["errors"], [])
        # .text before a later kernel shifts it off the 128B run alignment
        lay = self._host_layout_fake([(".k_text.a", 0x80), (".text", 1),
                                      (".k_text.b", 0x80)])
        self.assertEqual([e["code"] for e in lay["errors"]],
                         ["HOST_TEXT_RUN_ALIGN"])

    def _host_plan(self, name: str, nodes: List[str]) -> str:
        text = "buf in 4096 in\nbuf zout 4096 out\n" + "\n".join(nodes) + "\n"
        return self.tmpfile(name, text.encode())

    def test_host_plan_good(self) -> None:
        p = self._host_plan("good_host.plan", [
            "node n1 asm_kernels.elf zeroKernel arg=ptr:zout arg=ptr:in "
            "arg=u64:300 block=32,1,1",
        ])
        h = G.host_constraints(p, elf_root=self.ASM_ELF_DIR)
        self.assertTrue(h["ok"], h)
        self.assertEqual(h["violations"], [])
        self.assertEqual(len(h["nodes"]), 1)
        n = h["nodes"][0]
        self.assertTrue(n["elf_resolved"])
        self.assertEqual(n["block"], [32, 1, 1])
        self.assertEqual(n["warps"], 1)
        self.assertEqual(n["sreg"], 16)
        self.assertEqual(n["vreg"], 2)

    def test_host_plan_dim_errors(self) -> None:
        p = self._host_plan("bad_dims_host.plan", [
            "node n0 asm_kernels.elf zeroKernel block=0,1,1",
            "node n1 asm_kernels.elf zeroKernel block=5000,1,1",
        ])
        h = G.host_constraints(p, elf_root=self.ASM_ELF_DIR)
        self.assertFalse(h["ok"])
        codes = sorted(v["code"] for v in h["violations"])
        self.assertEqual(codes, ["HOST_BLOCK_DIM_RANGE", "HOST_DIM_ZERO"])

    def test_host_plan_quota_pu1_and_exceeded(self) -> None:
        p = self._host_plan("pu1_host.plan", [
            "node n_pu1 demo_add_f32_add.elf DemoAddKernel block=33,128,1",
        ])
        h = G.host_constraints(p, elf_root=self.DEMO_ELF_DIR)
        self.assertTrue(h["ok"], h)
        self.assertTrue(any(w["code"] == "HOST_QUOTA_PU1"
                            for w in h["warnings"]), h)
        p2 = self._host_plan("quota_host.plan", [
            "node n_bad demo_add_f32_add.elf DemoAddKernel block=65,128,1",
        ])
        h2 = G.host_constraints(p2, elf_root=self.DEMO_ELF_DIR)
        self.assertFalse(h2["ok"])
        self.assertTrue(any(v["code"] == "HOST_QUOTA_EXCEEDED"
                            for v in h2["violations"]), h2)

    def test_host_plan_warp_warnings(self) -> None:
        p = self._host_plan("warp_host.plan", [
            "node n0 asm_kernels.elf zeroKernel block=1,1,1",
            "node n1 asm_kernels.elf zeroKernel block=33,1,1",
            "node n2 asm_kernels.elf zeroKernel block=4095,4095,4095",
        ])
        h = G.host_constraints(p, elf_root=self.ASM_ELF_DIR)
        codes = [w["code"] for w in h["warnings"]]
        self.assertIn("HOST_BLOCK_WARP_ZERO", codes)
        self.assertIn("HOST_BLOCK_WARP_TRUNC", codes)
        self.assertIn("HOST_BLOCK_PRODUCT_WRAP", codes)
        # no violations from dims (each <= 4095); quota may or may not trigger
        self.assertFalse(any(v["code"] in ("HOST_DIM_ZERO",
                                           "HOST_BLOCK_DIM_RANGE")
                             for v in h["violations"]), h)

    def test_host_plan_parse_error(self) -> None:
        p = self.tmpfile("parse_host.plan", b"node n1\n")
        h = G.host_constraints(p)
        self.assertFalse(h["ok"])
        self.assertTrue(any(v["code"] == "HOST_PLAN_PARSE"
                            for v in h["violations"]), h)

    def test_host_baseline_ct2d_warning(self) -> None:
        h = G.host_constraints(P_CT2D)
        self.assertFalse(h["ok"], h)
        self.assertEqual([v["code"] for v in h["violations"]],
                         ["HOST_GATHER_THREADS"])
        self.assertTrue(any(w["code"] == "HOST_QUOTA_PU1"
                            for w in h["warnings"]), h)

    def test_host_elf_cli(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = G.main(["host", COPY_ELF, "--json"])
        self.assertEqual(rc, 0)
        obj = json.loads(buf.getvalue())
        self.assertEqual(obj["cmd"], "host")
        self.assertTrue(obj["ok"])
        self.assertEqual(obj["n_targets"], 1)
        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = G.main(["host", NOKERNEL_ELF])
        self.assertEqual(rc2, 1)
        self.assertIn("FAIL", buf2.getvalue())
        self.assertIn("HOST_TEXT_NO_KERNEL", buf2.getvalue())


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


class TestTemplateContracts(unittest.TestCase):
    """task-51 safe codegen template contracts (host only, no device)."""

    DEMOADD = os.path.join(ROOT, "artifacts", "mac-analysis", "kernels",
                           "elf22_DemoAddKernel.elf")
    PROBE_DIR = os.path.join(ROOT, "artifacts", "xmnpu", "codegen_probe")

    def test_template_stock_auto_lookup_and_cli(self):
        rep = G.validate_template_elf(self.DEMOADD, strict=True, waiver=True)
        self.assertTrue(rep.ok, rep.text())
        self.assertEqual(rep.waived_count, 11)
        self.assertFalse([f for f in rep.findings
                          if f.code.startswith("TEMPLATE_")])
        rep2 = G.validate_template_elf(self.DEMOADD, strict=True, waiver=False)
        self.assertFalse(rep2.ok)
        errs = {f.code for f in rep2.findings
                if f.severity == "ERROR" and not f.waived}
        self.assertFalse([c for c in errs if c.startswith("TEMPLATE_")], errs)
        self.assertIn("ISA_SYNC_UNVERIFIED", errs)
        rc = G.main(["template", self.DEMOADD, "--summary"])
        self.assertEqual(rc, 0)
        self.assertEqual(G.main(["template", self.DEMOADD, "--kernel",
                                 "NoSuchKernel", "--json"]), 1)

    def test_template_probes_strict_no_waiver(self):
        for fn in ("copy_loop_probe.elf", "fill_loop_probe.elf"):
            p = os.path.join(self.PROBE_DIR, fn)
            rep = G.validate_template_elf(p, contract="counted_loop_v1",
                                          strict=True, waiver=False)
            self.assertTrue(rep.ok, rep.text())
            self.assertEqual(rep.waived_count, 0)
            self.assertFalse([f for f in rep.findings
                              if f.code.startswith("TEMPLATE_")])
            self.assertEqual(G.main(["template", p, "--summary"]), 0)
        # wrong contract on a probe must be rejected by TEMPLATE_* errors
        rep = G.validate_template_elf(
            os.path.join(self.PROBE_DIR, "copy_loop_probe.elf"),
            contract="tma_pointwise_v1", strict=True, waiver=False)
        self.assertFalse(rep.ok)
        self.assertTrue(any(f.code.startswith("TEMPLATE_")
                            for f in rep.findings if f.severity == "ERROR"))


class TestTileirV1Policy(_TmpMixin, unittest.TestCase):
    """task-55: TileIR v1 pointwise structural contract (opt-in policy)."""

    V1_DIR = P("artifacts", "xmnpu", "tileir", "v1")
    BASE = os.path.join(V1_DIR, "tile_14688a7f55ad.elf")

    @staticmethod
    def _kernel_raws(path: str) -> Tuple[str, Dict[str, Any], List[int]]:
        raws = G._extract_kernel_raws(os.path.abspath(path))
        name = sorted(raws)[0]
        text = raws[name]["text"]
        n = len(text) // 8
        return name, raws[name], list(struct.unpack("<%dQ" % n, text[:n * 8]))

    def _replace_word(self, src: str, name: str, kernel: str,
                      idx: int, word: int) -> str:
        secs = _sections(src)
        off = _ktext_word_off(secs, kernel, idx)
        return _copy_patch(src, self.tmpfile(name),
                           [(off, struct.pack("<Q", word))])

    def _check_rejected(self, path: str, label: str) -> None:
        rep = G.validate_elf(path, strict=True, waiver=False,
                             template_policy=True)
        self.assertFalse(rep.ok, "%s: policy unexpectedly passed\n%s"
                         % (label, rep.text()))
        errs = [f.code for f in rep.findings
                if f.severity == "ERROR" and not f.waived]
        self.assertTrue(any(c.startswith("TEMPLATE_") for c in errs),
                        "%s: missing TEMPLATE_* error: %s" % (label, errs))
        rep2 = G.validate_template_elf(
            path, contract="tileir_pointwise_v1", strict=True, waiver=False)
        self.assertFalse(rep2.ok, "%s: template contract passed" % label)
        self.assertTrue(any(f.code.startswith("TEMPLATE_")
                            for f in rep2.findings
                            if f.severity == "ERROR" and not f.waived),
                        "%s: contract missing TEMPLATE_* error" % label)

    def test_all_v1_elfs_pass_without_sha_waiver(self) -> None:
        files = sorted(glob.glob(os.path.join(self.V1_DIR, "*.elf")))
        self.assertEqual(len(files), 15, files)
        for p in files:
            with self.subTest(elf=os.path.basename(p)):
                # default (opt-out) strict mode still rejects the reviewed
                # ELF without exemptions; the structural policy accepts it.
                old = G.validate_elf(p, strict=True, waiver=False)
                self.assertFalse(old.ok)
                rep = G.validate_elf(p, strict=True, waiver=False,
                                     template_policy=True)
                self.assertTrue(rep.ok, rep.text())
                self.assertGreater(rep.waived_count, 0)
                self.assertFalse([f for f in rep.findings
                                  if f.code.startswith("TEMPLATE_")
                                  and f.severity == "ERROR"])
                self.assertTrue(rep.has_code("ISA_SYNC_UNVERIFIED", "WARN",
                                             waived=True))
                self.assertTrue(rep.has_code("ISA_CTRL_UNVERIFIED", "WARN",
                                             waived=True))
                tpl = G.validate_template_elf(
                    p, contract="tileir_pointwise_v1", strict=True,
                    waiver=False)
                self.assertTrue(tpl.ok, tpl.text())
                self.assertEqual(tpl.kind, "template")
                # Existing SHA-waiver behavior is unchanged.
                self.assertTrue(G.validate_elf(p, strict=True, waiver=True).ok)

    def test_cli_policy_opt_in_and_plan(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = G.main(["elf", self.BASE, "--no-waiver",
                         "--template-policy", "--summary"])
        self.assertEqual(rc, 0, buf.getvalue())
        self.assertIn("PASS", buf.getvalue())
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = G.main(["elf", self.BASE, "--no-waiver", "--summary"])
        self.assertEqual(rc, 1, buf.getvalue())
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = G.main(["template", self.BASE, "--contract",
                         "tileir_pointwise_v1", "--no-waiver", "--summary"])
        self.assertEqual(rc, 0, buf.getvalue())
        # A plan referencing the ELF passes with --template-policy and fails
        # without it when waivers are disabled.
        plan = self._write_tileir_plan()
        r = G.validate_plan(plan, strict=True, waiver=False, elf_root=self.V1_DIR,
                            template_policy=True)
        self.assertTrue(r.ok, r.text())
        r2 = G.validate_plan(plan, strict=True, waiver=False,
                             elf_root=self.V1_DIR)
        self.assertFalse(r2.ok)
        self.assertTrue(r2.has_code("ISA_SYNC_UNVERIFIED", "ERROR"))
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = G.main(["plan", plan, "--elf-root", self.V1_DIR,
                         "--no-waiver", "--template-policy", "--summary"])
        self.assertEqual(rc, 0, buf.getvalue())
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = G.main(["plan", plan, "--elf-root", self.V1_DIR,
                         "--no-waiver", "--summary"])
        self.assertEqual(rc, 1, buf.getvalue())

    def _write_tileir_plan(self, name: str = "tileir.plan") -> str:
        text = (
            "buf a 4096 in\n"
            "buf y 4096 out\n"
            "node n1 tile_14688a7f55ad.elf tile_14688a7f55 "
            "arg=tma:a:3:0:64,4,1:64,4,1,1:64,1,1,1 "
            "arg=tma:a:3:1:64,4,1:64,4,1,1:64,1,1,1 "
            "arg=tma:y:3:2:64,4,1:64,4,1,1:64,1,1,1 "
            "arg=u32:0 arg=u32:0 arg=u32:0\n")
        return self.tmpfile(name, text.encode())

    def test_stock_templates_not_misclassified(self) -> None:
        for p, expect_codes in (
                (DEMOADD22, {"TEMPLATE_SKELETON"}),
                (BCAST_ELF, {"TEMPLATE_SKELETON"})):
            with self.subTest(elf=os.path.basename(p)):
                _, _, words = self._kernel_raws(p)
                self.assertFalse(G._tileir_v1_candidate_words(words))
                rep = G.validate_elf(p, strict=True, waiver=True,
                                     template_policy=True)
                self.assertTrue(rep.ok, rep.text())
                self.assertFalse([f for f in rep.findings
                                  if f.code.startswith("TEMPLATE_")])
                # Explicitly claiming tileir_pointwise_v1 must be rejected
                # with a TEMPLATE_* error even when base waivers are on.
                rep2 = G.validate_template_elf(
                    p, contract="tileir_pointwise_v1", strict=True,
                    waiver=True)
                self.assertFalse(rep2.ok, rep2.text())
                self.assertTrue(any(f.code in expect_codes
                                    for f in rep2.findings
                                    if f.severity == "ERROR" and not f.waived),
                                rep2.text())

    def test_negative_structural_mutations(self) -> None:
        kernel, raw, words = self._kernel_raws(self.BASE)
        n = len(words)
        head = next(i for i in range(n - 1)
                    if tuple(words[i:i + 2]) == G.TILEIR_V1_HEAD)
        sync4 = next(i for i, w in enumerate(words)
                     if w == G.TILEIR_V1_SYNC4)
        marker = next(i for i, w in enumerate(words)
                      if (w >> 32) == 0xD4C00F06)
        branch = next(i for i, w in enumerate(words)
                      if (w >> 32) == 0xD44F7F02)
        expr = next(i for i in range(sync4 + 1, n)
                    if G._decode_word(words[i])["op"] == 0x602)
        cases = [
            ("bad_head.elf", head + 1, 0),
            ("no_sync4.elf", sync4, G.TILEIR_V1_NOP),
            ("unknown_op.elf", expr, 0xF000000000000000),
            ("bad_branch.elf", branch, 0xD44F7F020007FFFF),
            ("bad_marker.elf", marker, 0xD4C00F0600000001),
            ("bad_tail_nop.elf", n - 1, 0xD600070100000000),
        ]
        for name, idx, word in cases:
            with self.subTest(case=name):
                p = self._replace_word(self.BASE, name, kernel, idx, word)
                self._check_rejected(p, name)
        # d4c/06 marker neighborhood: change the SYNC3 immediately before
        # the suffix marker and verify rejection (not just the marker word).
        if marker >= 1:
            p = self._replace_word(self.BASE, "bad_marker_nbr.elf", kernel,
                                   marker - 1, G.TILEIR_V1_NOP)
            self._check_rejected(p, "bad_marker_nbr.elf")
        # CVT: remove a required 744 from a conversion kernel.
        cvt_path = None
        for cand in sorted(glob.glob(os.path.join(self.V1_DIR, "*.elf"))):
            for kn, kr in G._extract_kernel_raws(os.path.abspath(cand)).items():
                t = kr["text"]
                wl = list(struct.unpack("<%dQ" % (len(t) // 8), t))
                if any(G._decode_word(w)["op"] == 0x744 for w in wl):
                    cvt_path = cand
                    break
            if cvt_path is not None:
                break
        self.assertIsNotNone(cvt_path, "no TileIR v1 ELF with 744 CVT")
        cname, craw, cwords = self._kernel_raws(cvt_path)
        i744 = next(i for i, w in enumerate(cwords)
                    if G._decode_word(w)["op"] == 0x744)
        p = self._replace_word(cvt_path, "no_744.elf", cname, i744,
                               G.TILEIR_V1_SYNC_CANON)
        self._check_rejected(p, "no_744.elf")
        # Metadata damage (ABI) is a hard TEMPLATE_META failure.
        secs = _sections(self.BASE)
        abi_name = next(s for s in secs if s.startswith(".k_abi."))
        abi_off = secs[abi_name]["offset"]
        with open(self.BASE, "rb") as fh:
            buf = bytearray(fh.read())
        buf[abi_off] ^= 0xFF
        p = self.tmpfile("bad_abi.elf", bytes(buf))
        rep = G.validate_elf(p, strict=True, waiver=False,
                             template_policy=True)
        self.assertFalse(rep.ok)
        self.assertTrue(rep.has_code("TEMPLATE_META", "ERROR"), rep.text())

    def test_validate_template_words_api(self) -> None:
        kernel, raw, words = self._kernel_raws(self.BASE)
        rep = G.validate_template_words(
            words, "tileir_pointwise_v1", name=kernel,
            abi_raw=raw["abi"], info_raw=raw["info"], arg_raw=raw["arg"])
        self.assertTrue(rep.ok, rep.text())
        words2 = list(words)
        nl = next(i for i, w in enumerate(words2)
                  if w == G.TILEIR_V1_SYNC4)
        words2[nl] = G.TILEIR_V1_NOP
        rep2 = G.validate_template_words(
            words2, "tileir_pointwise_v1", name=kernel,
            abi_raw=raw["abi"], info_raw=raw["info"], arg_raw=raw["arg"])
        self.assertFalse(rep2.ok)
        self.assertTrue(any(f.code.startswith("TEMPLATE_")
                            for f in rep2.findings if f.severity == "ERROR"))
        rep3 = G.validate_template_words(words, "no_such_contract")
        self.assertTrue(rep3.has_code("TEMPLATE_CONTRACT_UNKNOWN", "ERROR"))


GOOGLENET_CONFIG_BITS = (
    (0x37a7c5ac,0x00000000,0x3f800000,0xff800000,0x7f800000), (0x00000000,0x00000000,0x00000000,0xff800000,0x7f800000),
    (0x00000000,0x00000000,0x3f800000,0xff800000,0x7f800000), (0x00000000,0x00000000,0x48d182cd,0xff800000,0x7f800000),
    (0xbe3e6c9f,0x00000000,0x3f97cd94,0xff800000,0x7f800000), (0x3e3e6c9f,0x00000000,0xbe3e6c9f,0xff800000,0x7f800000),
    (0xbceedf17,0x00000000,0x3f97cd94,0xff800000,0x7f800000), (0x3ceedf17,0x00000000,0xbe3e6c9f,0xff800000,0x7f800000),
    (0xbb95d27b,0x00000000,0x3f97cd94,0xff800000,0x7f800000), (0x3b95d27b,0x00000000,0xbe3e6c9f,0xff800000,0x7f800000),
    (0xba3bf082,0x00000000,0x3f97cd94,0xff800000,0x7f800000), (0x3a3bf082,0x00000000,0xbe3e6c9f,0xff800000,0x7f800000),
    (0xb8ebc125,0x00000000,0x3f97cd94,0xff800000,0x7f800000), (0x38ebc125,0x00000000,0xbe3e6c9f,0xff800000,0x7f800000),
    (0xb793de01,0x00000000,0x3f97cd94,0xff800000,0x7f800000), (0x3793de01,0x00000000,0xbe3e6c9f,0xff800000,0x7f800000),
    (0xb6397cb3,0x00000000,0x3f97cd94,0xff800000,0x7f800000), (0x36397cb3,0x00000000,0xbe3e6c9f,0xff800000,0x7f800000),
    (0x3f800000,0x00000000,0x00000000,0xff800000,0x7f800000), (0x3ecabe37,0x00000000,0x00000000,0xff800000,0x7f800000),
    (0x3e2090bc,0x00000000,0x00000000,0xff800000,0x7f800000), (0x3d7e5303,0x00000000,0x00000000,0xff800000,0x7f800000),
    (0x3cc96a79,0x00000000,0x00000000,0xff800000,0x7f800000), (0x3c1f83ab,0x00000000,0x00000000,0xff800000,0x7f800000),
    (0x3b7ca8d6,0x00000000,0x00000000,0xff800000,0x7f800000), (0x3ac818f4,0x00000000,0x00000000,0xff800000,0x7f800000),
    (0xbf000000,0x00000000,0x3fc00000,0xff800000,0x7f800000), (0x00000000,0x00000000,0x4d86058d,0xff800000,0x7f800000),
    (0xbe2ac435,0x00000000,0x3f955887,0xff800000,0x7f800000), (0x3e2ac435,0x00000000,0xbe2ac435,0xff800000,0x7f800000),
    (0xbcc3426a,0x00000000,0x3f955887,0xff800000,0x7f800000), (0x3cc3426a,0x00000000,0xbe2ac435,0xff800000,0x7f800000),
    (0xbb5f43f4,0x00000000,0x3f955887,0xff800000,0x7f800000), (0x3b5f43f4,0x00000000,0xbe2ac435,0xff800000,0x7f800000),
    (0xb9ff49d1,0x00000000,0x3f955887,0xff800000,0x7f800000), (0x39ff49d1,0x00000000,0xbe2ac435,0xff800000,0x7f800000),
    (0xb891f3c0,0x00000000,0x3f955887,0xff800000,0x7f800000), (0x3891f3c0,0x00000000,0xbe2ac435,0xff800000,0x7f800000),
    (0xb726e2d3,0x00000000,0x3f955887,0xff800000,0x7f800000), (0x3726e2d3,0x00000000,0xbe2ac435,0xff800000,0x7f800000),
    (0xb5bed28c,0x00000000,0x3f955887,0xff800000,0x7f800000), (0x35bed28c,0x00000000,0xbe2ac435,0xff800000,0x7f800000),
    (0xb45a312b,0x00000000,0x3f955887,0xff800000,0x7f800000), (0x345a312b,0x00000000,0xbe2ac435,0xff800000,0x7f800000),
    (0xb2f97cc0,0x00000000,0x3f955887,0xff800000,0x7f800000), (0x32f97cc0,0x00000000,0xbe2ac435,0xff800000,0x7f800000),
    (0xb18ea2b7,0x00000000,0x3f955887,0xff800000,0x7f800000), (0x318ea2b7,0x00000000,0xbe2ac435,0xff800000,0x7f800000),
    (0x3ec190f8,0x00000000,0x00000000,0xff800000,0x7f800000), (0x3e125be8,0x00000000,0x00000000,0xff800000,0x7f800000),
    (0x3d5d5457,0x00000000,0x00000000,0xff800000,0x7f800000), (0x3ca759eb,0x00000000,0x00000000,0xff800000,0x7f800000),
    (0x3bfd131e,0x00000000,0x00000000,0xff800000,0x7f800000), (0x3b3f5aba,0x00000000,0x00000000,0xff800000,0x7f800000),
    (0x3a90afc2,0x00000000,0x00000000,0xff800000,0x7f800000), (0x39dacce1,0x00000000,0x00000000,0xff800000,0x7f800000),
    (0x3925705d,0x00000000,0x00000000,0xff800000,0x7f800000), (0x387a2ecb,0x00000000,0x00000000,0xff800000,0x7f800000),
    (0x00000000,0x00000000,0xc1900000,0xff800000,0x7f800000), (0x3d000000,0x00000000,0x00000000,0xff800000,0x7f800000),
    (0x39500d01,0x00000000,0x3ab60b61,0xff800000,0x7f800000), (0x3f800000,0x00000000,0x3c088889,0xff800000,0x7f800000),
    (0x3f800000,0x00000000,0x3d2aaaab,0xff800000,0x7f800000), (0x3f800000,0x00000000,0x3e2aaaab,0xff800000,0x7f800000),
    (0x3f800000,0x00000000,0x3f000000,0xff800000,0x7f800000), (0x3f800000,0x00000000,0x3f800000,0xff800000,0x7f800000),
    (0x00000000,0x00000000,0x3a83126f,0xff800000,0x7f800000), (0xbf800000,0x00000000,0x40000000,0xff800000,0x7f800000),
)


class TestElemProvenance(_TmpMixin, unittest.TestCase):
    """task-72: dynamic elem_*.elf builder provenance (fail-closed)."""

    CANONICAL = P("artifacts", "xmnpu", "kernels", "elem.elf")
    GOOGLENET_SHA256 = (
        "a90e1772cb21f1822f077ceda35d6d3440ba10003a4bd818554ad7b40033d740")
    GOOGLENET_MD5 = "92a9c3fba79c403525e0951b0c4abfa0"

    @staticmethod
    def _affine_cfg(bits):
        return {"mode": "affine", "ka": bits[0], "kb": bits[1],
                "bias": bits[2], "lo": bits[3], "hi": bits[4]}

    def _googlenet_data(self):
        cfgs = [self._affine_cfg(b) for b in GOOGLENET_CONFIG_BITS]
        names = [KE.kernel_name(c) for c in cfgs]
        return KE.build_elf_bytes(dict(zip(names, cfgs))), names

    def _write_dynamic(self, cfgs, filename=None):
        names = [KE.kernel_name(c) for c in cfgs]
        if filename is None:
            h = hashlib.md5(
                ",".join(sorted(names)).encode()).hexdigest()[:8]
            filename = "elem_%s.elf" % h
        data = KE.build_elf_bytes(dict(zip(names, cfgs)))
        return self.tmpfile(filename, data), filename, data

    def _assert_hard_mismatch(self, path, label):
        prov = G.elem_builder_provenance(path)
        self.assertFalse(prov["ok"], "%s: provenance ok: %r" % (label, prov))
        rep = G.validate_elf(path, strict=True, waiver=True)
        self.assertFalse(rep.ok, "%s: passed\n%s" % (label, rep.text()))
        self.assertTrue(
            rep.has_code("ELF_ELEM_PROVENANCE_MISMATCH", "ERROR"),
            "%s: missing hard provenance error\n%s" % (label, rep.text()))
        self.assertEqual(rep.waived_count, 0, label)
        self.assertIn("ELF_ELEM_PROVENANCE_MISMATCH",
                      G.NONWAIVABLE_CODES)

    def test_googlenet_68_config_elf_passes_and_waives_policy(self):
        data, names = self._googlenet_data()
        self.assertEqual(len(GOOGLENET_CONFIG_BITS), 68)
        self.assertEqual(len(set(names)), 68)
        self.assertEqual(len(data), 112624)
        self.assertEqual(hashlib.md5(data).hexdigest(), self.GOOGLENET_MD5)
        self.assertEqual(hashlib.sha256(data).hexdigest(),
                         self.GOOGLENET_SHA256)
        p = self.tmpfile("elem_c0d985b8.elf", data)
        prov = G.elem_builder_provenance(p)
        self.assertTrue(prov["ok"], prov)
        self.assertEqual(prov["kind"], "dynamic")
        self.assertEqual(prov["kernels"], 68)
        self.assertEqual(prov["sha256"], self.GOOGLENET_SHA256)
        self.assertIn("byte-exact KE.build_elf_bytes replay", prov["reason"])

        rep = G.validate_elf(p, strict=True, waiver=True)
        self.assertTrue(rep.ok, rep.text())
        self.assertEqual(rep.waived_count, 748)
        self.assertEqual(rep.codes("ERROR"), {})
        self.assertEqual(rep.codes("WARN"),
                         {"ISA_SYNC_UNVERIFIED": 612,
                          "ISA_CTRL_UNVERIFIED": 136})
        self.assertTrue((rep.waiver_reason or "").startswith(
            "elem builder provenance:"), rep.waiver_reason)
        self.assertTrue(any("elem builder provenance" in n
                            for n in rep.notes), rep.notes)

        # Default strict (no waiver) still rejects stock policy findings.
        rep0 = G.validate_elf(p, strict=True, waiver=False)
        self.assertFalse(rep0.ok)
        self.assertEqual(rep0.waived_count, 0)
        self.assertEqual(rep0.codes("ERROR"),
                         {"ISA_SYNC_UNVERIFIED": 612,
                          "ISA_CTRL_UNVERIFIED": 136})
        self.assertFalse(
            rep0.has_code("ELF_ELEM_PROVENANCE_MISMATCH", "ERROR"))

    def test_canonical_elem_and_existing_dynamic_artifacts(self):
        with open(self.CANONICAL, "rb") as fh:
            canonical = fh.read()
        self.assertEqual(canonical, KE.build_elf_bytes(KE.CANONICAL_CONFIGS))
        prov = G.elem_builder_provenance(self.CANONICAL)
        self.assertTrue(prov["ok"], prov)
        self.assertEqual(prov["kind"], "canonical")
        self.assertEqual(prov["kernels"], 5)
        rep = G.validate_elf(self.CANONICAL, strict=True, waiver=True)
        self.assertTrue(rep.ok, rep.text())
        self.assertEqual(rep.waived_count, 55)
        self.assertTrue((rep.waiver_reason or "").startswith(
            "baseline ELF sha256="), rep.waiver_reason)
        self.assertEqual(rep.codes("WARN"),
                         {"ISA_SYNC_UNVERIFIED": 45,
                          "ISA_CTRL_UNVERIFIED": 10})
        rep0 = G.validate_elf(self.CANONICAL, strict=True, waiver=False)
        self.assertFalse(rep0.ok)
        self.assertEqual(rep0.codes("ERROR"),
                         {"ISA_SYNC_UNVERIFIED": 45,
                          "ISA_CTRL_UNVERIFIED": 10})
        self.assertFalse(
            rep0.has_code("ELF_ELEM_PROVENANCE_MISMATCH", "ERROR"))

        files = sorted(glob.glob(
            P("artifacts", "xmnpu", "**", "elem_*.elf"), recursive=True))
        self.assertGreaterEqual(len(files), 40, len(files))
        for path in files:
            with self.subTest(elf=os.path.relpath(path, ROOT)):
                prov = G.elem_builder_provenance(path)
                self.assertTrue(prov["ok"], (path, prov))
                self.assertEqual(prov["kind"], "dynamic")
                rep = G.validate_elf(path, strict=True, waiver=True)
                self.assertTrue(rep.ok, (path, rep.text()))
                self.assertEqual(rep.codes("ERROR"), {}, path)

    def test_tampered_googlenet_elf_is_hard_rejected(self):
        data, _names = self._googlenet_data()
        raw = G._parse_elf_raw(data, "googlenet.elf")
        sec = next(s for s in raw.sections
                   if s.name.startswith(".k_text."))
        buf = bytearray(data)
        buf[sec.offset + 62 * 8] ^= 1   # one config constant bit
        p = self.tmpfile("elem_c0d985b8.elf", bytes(buf))
        self._assert_hard_mismatch(p, "tampered-googlenet")
        # Hard provenance finding is also not relaxed in --lax mode.
        rep = G.validate_elf(p, strict=False, waiver=True)
        self.assertFalse(rep.ok)
        self.assertTrue(
            rep.has_code("ELF_ELEM_PROVENANCE_MISMATCH", "ERROR"))

    def test_wrong_8hex_filename_is_rejected(self):
        cfg = KE.norm_cfg(ka=2.0, bias=1.0)
        p, filename, data = self._write_dynamic([cfg])
        rep = G.validate_elf(p, strict=True, waiver=True)
        self.assertTrue(rep.ok, rep.text())
        h = filename[len("elem_"):-len(".elf")]
        wrong = "deadbeef" if h != "deadbeef" else "00000000"
        p2 = self.tmpfile("elem_%s.elf" % wrong, data)
        self._assert_hard_mismatch(p2, "renamed-8hex")
        prov = G.elem_builder_provenance(p2)
        self.assertIn("does not bind", prov["reason"])
        # A non-lowercase-8hex name is not treated as a provenance candidate:
        # it gets no waiver and is still rejected at default strict.
        p3 = self.tmpfile("elem_DEADBEEF.elf", data)
        self.assertFalse(
            G.validate_elf(p3, strict=True, waiver=True).ok)
        self.assertFalse(G.elem_builder_provenance(p3)["ok"])

    def test_unknown_kernel_and_body_name_mismatch_rejected(self):
        cfg = KE.norm_cfg(ka=2.0, bias=1.0)
        unknown = "UnknownKernel_12345678"
        fn = "elem_%s.elf" % hashlib.md5(
            unknown.encode()).hexdigest()[:8]
        p = self.tmpfile(fn, KE.build_elf_bytes({unknown: cfg}))
        self._assert_hard_mismatch(p, "unknown-kernel")
        self.assertIn("kernel name is not",
                      G.elem_builder_provenance(p)["reason"])

        # Valid kernel name but body carries a different config's constants.
        name = KE.kernel_name(cfg)
        cfg2 = KE.norm_cfg(ka=3.0, bias=1.0)
        fn2 = "elem_%s.elf" % hashlib.md5(
            name.encode()).hexdigest()[:8]
        p2 = self.tmpfile(fn2, KE.build_elf_bytes({name: cfg2}))
        self._assert_hard_mismatch(p2, "body-name-mismatch")
        self.assertIn("kernel name hash does not bind",
                      G.elem_builder_provenance(p2)["reason"])

    def test_nan_bounds_rejected_and_elem_mul_accepted(self):
        base = {"mode": "affine", "ka": KE.f32_bits(1.0), "kb": 0,
                "bias": KE.f32_bits(0.0), "lo": 0xff800000,
                "hi": 0x7f800000}
        for key, nan in (("lo", 0x7fc00000), ("hi", 0x7f800001)):
            cfg = dict(base)
            cfg[key] = nan
            p, _fn, _data = self._write_dynamic([cfg])
            self._assert_hard_mismatch(p, "nan-" + key)
            self.assertIn("is NaN",
                          G.elem_builder_provenance(p)["reason"])

        mul = KE.norm_cfg(bias=2.0, lo=-1.0, hi=3.0, mode="mul")
        p, fn, _data = self._write_dynamic([mul])
        self.assertTrue(fn.startswith("elem_"))
        prov = G.elem_builder_provenance(p)
        self.assertTrue(prov["ok"], prov)
        self.assertEqual(prov["kernels"], 1)
        self.assertTrue(prov["kernel_names"][0].startswith(
            "ElemMulF32Kernel_"))
        rep = G.validate_elf(p, strict=True, waiver=True)
        self.assertTrue(rep.ok, rep.text())
        self.assertEqual(rep.waived_count, 11)
        self.assertEqual(rep.codes("WARN"),
                         {"ISA_SYNC_UNVERIFIED": 9,
                          "ISA_CTRL_UNVERIFIED": 2})
        rep0 = G.validate_elf(p, strict=True, waiver=False)
        self.assertFalse(rep0.ok)
        self.assertEqual(rep0.codes("ERROR"),
                         {"ISA_SYNC_UNVERIFIED": 9,
                          "ISA_CTRL_UNVERIFIED": 2})

    def test_guard_cli_waiver_and_no_waiver(self):
        cfg = KE.norm_cfg(ka=2.0, bias=1.0)
        p, _fn, _data = self._write_dynamic([cfg])
        out = io.StringIO()
        with redirect_stdout(out):
            rc = G.main(["elf", p, "--summary"])
        self.assertEqual(rc, 0, out.getvalue())
        self.assertIn("PASS", out.getvalue())
        out2 = io.StringIO()
        with redirect_stdout(out2):
            rc2 = G.main(["elf", p, "--no-waiver", "--summary"])
        self.assertEqual(rc2, 1, out2.getvalue())
        self.assertIn("FAIL", out2.getvalue())


class TestVecpointPlanContract(_TmpMixin, unittest.TestCase):
    """task-76: fixed tile_pointwise_f32.elf whitelist + plan contract."""

    TMA = "512,196,1:512,196,1,1:512,1,1,1"

    def _plan(self, *, kernel: str = G.VECPOINT_KERNEL_SCALE,
              tma: str = TMA,
              bufs: Optional[List[Tuple[str, int, str]]] = None,
              args: Optional[List[str]] = None,
              extra: str = "block=512 dispatch=196 traversal=0 shared=0x20000"
              ) -> str:
        if bufs is None:
            bufs = [("in", 401408, "out"), ("out", 401408, "out")]
        if args is None:
            args = [
                "arg=tma:in:3:0:%s" % tma,
                "arg=tma:in:3:1:%s" % tma,
                "arg=tma:out:3:2:%s" % tma,
                "arg=u32:0", "arg=u32:0", "arg=u32:0",
            ]
        lines = ["buf %s %d %s" % b for b in bufs]
        lines.append("node n1 tile_pointwise_f32.elf %s %s %s"
                     % (kernel, " ".join(args), extra))
        return self.tmpfile("vecpoint.plan",
                            ("\n".join(lines) + "\n").encode())

    def test_elf_enrolled_waiver_behavior(self) -> None:
        self.assertEqual(G._sha256_file(VECPOINT_ELF),
                         G.VECPOINT_ELF_SHA256)
        self.assertIn(G.VECPOINT_ELF_SHA256, G.REVIEWED_P1_ELF_SHA256)
        r = G.validate_elf(VECPOINT_ELF, strict=True, waiver=True)
        self.assertTrue(r.ok, r.text())
        self.assertEqual(r.waived_count, 22)
        self.assertEqual(r.codes("WARN"),
                         {"ISA_SYNC_UNVERIFIED": 18,
                          "ISA_CTRL_UNVERIFIED": 4})
        r0 = G.validate_elf(VECPOINT_ELF, strict=True, waiver=False)
        self.assertFalse(r0.ok)
        self.assertEqual(r0.codes("ERROR"),
                         {"ISA_SYNC_UNVERIFIED": 18,
                          "ISA_CTRL_UNVERIFIED": 4})

    def test_template_contract_and_cli(self) -> None:
        rt = G.validate_template_elf(
            VECPOINT_ELF, contract="tileir_pointwise_v1",
            strict=True, waiver=False)
        self.assertTrue(rt.ok, rt.text())
        self.assertEqual(rt.waived_count, 22)
        self.assertEqual(rt.codes("ERROR"), {})
        rp = G.validate_template_policy_elf(
            VECPOINT_ELF, strict=True, waiver=False)
        self.assertTrue(rp.ok, rp.text())
        out = io.StringIO()
        with redirect_stdout(out):
            rc = G.main(["template", VECPOINT_ELF,
                         "--contract", "tileir_pointwise_v1",
                         "--summary"])
        self.assertEqual(rc, 0, out.getvalue())
        self.assertIn("PASS", out.getvalue())

    def test_valid_plan_scale_and_affine(self) -> None:
        for kernel in (G.VECPOINT_KERNEL_SCALE,
                       G.VECPOINT_KERNEL_AFFINE):
            p = self._plan(kernel=kernel)
            r = G.validate_plan(p, strict=True, waiver=True,
                                elf_root=VECPOINT_ELF_DIR)
            self.assertTrue(r.ok, r.text())
            self.assertEqual(r.codes("ERROR"), {})
            self.assertFalse(
                any(f.code.startswith("PLAN_VECPOINT")
                    for f in r.findings), r.text())

    def test_plan_tma_pairing_rejections(self) -> None:
        base_tma = self.TMA
        bad = [
            ("gid0", ["arg=tma:in:3:2:%s" % base_tma,
                      "arg=tma:in:3:1:%s" % base_tma,
                      "arg=tma:out:3:2:%s" % base_tma,
                      "arg=u32:0", "arg=u32:0", "arg=u32:0"],
             "PLAN_VECPOINT_TMA"),
            ("fmt0", ["arg=tma:in:1:0:%s" % base_tma,
                      "arg=tma:in:3:1:%s" % base_tma,
                      "arg=tma:out:3:2:%s" % base_tma,
                      "arg=u32:0", "arg=u32:0", "arg=u32:0"],
             "PLAN_VECPOINT_TMA"),
            ("dummy-buf", ["arg=tma:in:3:0:%s" % base_tma,
                           "arg=tma:out:3:1:%s" % base_tma,
                           "arg=tma:out:3:2:%s" % base_tma,
                           "arg=u32:0", "arg=u32:0", "arg=u32:0"],
             "PLAN_VECPOINT_TMA"),
            ("p1-p2-r", ["arg=tma:in:3:0:512,196,1:512,197,1,1:512,1,1,1",
                         "arg=tma:in:3:1:512,196,1:512,197,1,1:512,1,1,1",
                         "arg=tma:out:3:2:512,196,1:512,197,1,1:512,1,1,1",
                         "arg=u32:0", "arg=u32:0", "arg=u32:0"],
             "PLAN_VECPOINT_TMA"),
        ]
        for label, args, code in bad:
            with self.subTest(label=label):
                r = G.validate_plan(self._plan(args=args), strict=True,
                                    waiver=True, elf_root=VECPOINT_ELF_DIR)
                self.assertFalse(r.ok, r.text())
                self.assertTrue(r.has_code(code, "ERROR"), r.text())

    def test_plan_row_bounds_rejections(self) -> None:
        cases = [
            ("zero", "512,0,1:512,0,1,1:512,1,1,1", "dispatch=0"),
            ("too-big", "512,65536,1:512,65536,1,1:512,1,1,1",
             "dispatch=65536"),
            ("inconsistent", "512,196,1:512,197,1,1:512,1,1,1",
             "dispatch=196"),
        ]
        for label, tma, disp in cases:
            with self.subTest(label=label):
                r = G.validate_plan(
                    self._plan(tma=tma,
                               extra="block=512 %s traversal=0 "
                                     "shared=0x20000" % disp),
                    strict=True, waiver=True, elf_root=VECPOINT_ELF_DIR)
                self.assertFalse(r.ok, r.text())
                self.assertTrue(r.has_code("PLAN_VECPOINT_ROWS", "ERROR"),
                                r.text())

    def test_plan_buffer_and_arg_rejections(self) -> None:
        r = G.validate_plan(
            self._plan(bufs=[("in", 401407, "out"),
                             ("out", 401408, "out")]),
            strict=True, waiver=True, elf_root=VECPOINT_ELF_DIR)
        self.assertFalse(r.ok, r.text())
        self.assertTrue(r.has_code("PLAN_VECPOINT_BUFFER", "ERROR"),
                        r.text())

        short_args = [
            "arg=tma:in:3:0:%s" % self.TMA,
            "arg=tma:in:3:1:%s" % self.TMA,
            "arg=tma:out:3:2:%s" % self.TMA,
            "arg=u32:0", "arg=u32:0",
        ]
        r2 = G.validate_plan(self._plan(args=short_args), strict=True,
                             waiver=True, elf_root=VECPOINT_ELF_DIR)
        self.assertFalse(r2.ok, r2.text())
        self.assertTrue(r2.has_code("PLAN_VECPOINT_ARGS", "ERROR"),
                        r2.text())

        bad_u32 = [
            "arg=tma:in:3:0:%s" % self.TMA,
            "arg=tma:in:3:1:%s" % self.TMA,
            "arg=tma:out:3:2:%s" % self.TMA,
            "arg=u32:0", "arg=u32:0", "arg=u64:0",
        ]
        r3 = G.validate_plan(self._plan(args=bad_u32), strict=True,
                             waiver=True, elf_root=VECPOINT_ELF_DIR)
        self.assertFalse(r3.ok, r3.text())
        self.assertTrue(r3.has_code("PLAN_VECPOINT_ARGS", "ERROR"),
                        r3.text())

    def test_plan_launch_attrs_rejections(self) -> None:
        cases = [
            ("default-attrs", ""),
            ("block", "block=256 dispatch=196 traversal=0 shared=0x20000"),
            ("dispatch", "block=512 dispatch=195 traversal=0 shared=0x20000"),
            ("traversal", "block=512 dispatch=196 traversal=1 shared=0x20000"),
            ("shared", "block=512 dispatch=196 traversal=0 shared=0x10000"),
        ]
        for label, extra in cases:
            with self.subTest(label=label):
                r = G.validate_plan(self._plan(extra=extra), strict=True,
                                    waiver=True, elf_root=VECPOINT_ELF_DIR)
                self.assertFalse(r.ok, r.text())
                self.assertTrue(r.has_code("PLAN_VECPOINT_LAUNCH", "ERROR"),
                                r.text())


class TestTileirProvenance(_TmpMixin, unittest.TestCase):
    """task-77: dynamic TileIR ELF builder-provenance contract."""

    def _funcs(self):
        return [
            T.pointwise("relu_f16", "f16", 512, T.relu(T.ld("a")),
                        in_dtype="f16", out_dtype="f16"),
            T.pointwise("affine_f16", "f16", 700,
                        T.add(T.mul(T.ld("a"), T.ld("b")), T.c(0.5)),
                        in_dtype="f16", out_dtype="f16"),
        ]

    def _make_pair(self, funcs=None, subdir="tile_elfs"):
        funcs = self._funcs() if funcs is None else funcs
        name = T.elf_name_for_funcs(funcs)
        data = T.elf_bytes_for_funcs(funcs)
        d = os.path.join(self.tmp, subdir)
        os.makedirs(d, exist_ok=True)
        ep = os.path.join(d, name)
        with open(ep, "wb") as fh:
            fh.write(data)
        rec = TP.build_tile_recipe(funcs, elf_name=name, elf_data=data)
        rp = os.path.join(d, name[:-4] + ".recipe.json")
        with open(rp, "w") as fh:
            json.dump(rec, fh, ensure_ascii=False, sort_keys=True, indent=1)
        return d, ep, rp, funcs, name, data

    def _write_plan(self, d, name, kernel):
        tma = "512,1,1:512,1,1,1:512,1,1,1"
        plan = (
            "buf a 1024 in\nbuf b 1024 in\nbuf c 1024 out\n"
            "node n0 %s %s "
            "arg=tma:a:2:0:%s arg=tma:b:2:1:%s arg=tma:c:2:2:%s "
            "arg=u32:0 arg=u32:0 arg=u32:0 "
            "block=512 dispatch=1 traversal=0 shared=0x20000\n"
            % (name, kernel, tma, tma, tma))
        pp = os.path.join(d, "plan.xkg")
        with open(pp, "w") as fh:
            fh.write(plan)
        return pp

    def test_recipe_replay_passes_and_waives_policy_findings(self):
        d, ep, rp, funcs, name, _data = self._make_pair()
        r = G.validate_elf(ep)
        self.assertTrue(r.ok, r.text())
        self.assertGreater(r.waived_count, 0)
        self.assertTrue(any("tileir builder provenance" in n
                            for n in r.notes), r.notes[:5])
        prov = G.tileir_builder_provenance(ep)
        self.assertTrue(prov["ok"], prov)
        self.assertEqual(prov["filename"], name)
        self.assertEqual(prov["kind"], "dynamic")
        self.assertEqual(len(prov["kernels"]), 2)
        self.assertEqual(prov["recipe"], rp)
        # Static reviewed TileIR ELFs keep their existing SHA-baseline path.
        rs = G.validate_elf(VECPOINT_ELF)
        self.assertTrue(rs.ok, rs.text())
        self.assertFalse(rs.has_code("ELF_TILEIR_PROVENANCE_MISMATCH",
                                     "ERROR"))

    def test_missing_recipe_is_hard_even_with_waiver(self):
        _d, ep, rp, _funcs, _name, _data = self._make_pair()
        os.unlink(rp)
        r = G.validate_elf(ep, strict=True, waiver=True)
        self.assertFalse(r.ok, r.text())
        self.assertTrue(r.has_code("ELF_TILEIR_PROVENANCE_MISMATCH",
                                   "ERROR"), r.text())
        self.assertEqual(r.waived_count, 0)
        # template_policy must not bypass builder provenance.
        rt = G.validate_elf(ep, strict=True, waiver=True,
                            template_policy=True)
        self.assertFalse(rt.ok, rt.text())
        self.assertTrue(rt.has_code("ELF_TILEIR_PROVENANCE_MISMATCH",
                                    "ERROR"), rt.text())

    def test_recipe_mutations_rejected(self):
        _d, ep, rp, _funcs, _name, _data = self._make_pair()
        with open(rp) as fh:
            rec0 = json.load(fh)
        mutations = {
            "unknown-top-field": lambda x: x.__setitem__("extra", 1),
            "unknown-func-field": lambda x: x["functions"][0].__setitem__(
                "extra", 1),
            "missing-functions": lambda x: x.pop("functions"),
            "wrong-elf-name": lambda x: x.__setitem__(
                "elf", "tile_000000000000.elf"),
            "empty-module": lambda x: x.__setitem__("module_name", ""),
            "bad-format": lambda x: x.__setitem__(
                "format", "xmnpu-tileir-recipe-v0"),
            "change-n": lambda x: x["functions"][0].__setitem__("n", 511),
            "reverse-order": lambda x: x["functions"].reverse(),
        }
        for label, mutate in mutations.items():
            with self.subTest(label=label):
                rec = json.loads(json.dumps(rec0))
                mutate(rec)
                with open(rp, "w") as fh:
                    json.dump(rec, fh, ensure_ascii=False, sort_keys=True)
                r = G.validate_elf(ep, strict=True, waiver=True)
                self.assertFalse(r.ok, label)
                self.assertTrue(
                    r.has_code("ELF_TILEIR_PROVENANCE_MISMATCH", "ERROR"),
                    "%s: %s" % (label, r.text()))
                self.assertFalse(G.tileir_builder_provenance(ep)["ok"],
                                 label)

    def test_tampered_elf_and_renamed_elf_rejected(self):
        _d, ep, rp, _funcs, _name, data = self._make_pair()
        bad = bytearray(data)
        raw = G._parse_elf_raw(bytes(data), ep)
        sec = next(s for s in raw.sections if s.name.startswith(".k_text."))
        bad[sec.offset + 70 * 8] ^= 1
        bad_bytes = bytes(bad)
        with open(ep, "wb") as fh:
            fh.write(bad_bytes)
        r = G.validate_elf(ep, strict=True, waiver=True)
        self.assertFalse(r.ok, r.text())
        self.assertTrue(r.has_code("ELF_TILEIR_PROVENANCE_MISMATCH",
                                   "ERROR"), r.text())
        prov = G.tileir_builder_provenance(ep)
        self.assertFalse(prov["ok"])
        self.assertTrue(any("SHA" in e or "REPLAY" in e
                            for e in prov["errors"]), prov["errors"])
        # Even when the recipe SHA is made to match the tampered bytes, the
        # byte-exact replay catches the change.
        with open(rp) as fh:
            rec = json.load(fh)
        rec["elf_sha256"] = hashlib.sha256(bad_bytes).hexdigest()
        with open(rp, "w") as fh:
            json.dump(rec, fh, ensure_ascii=False, sort_keys=True)
        r2 = G.validate_elf(ep, strict=True, waiver=True)
        self.assertFalse(r2.ok, r2.text())
        self.assertTrue(r2.has_code("ELF_TILEIR_PROVENANCE_MISMATCH",
                                    "ERROR"), r2.text())
        prov2 = G.tileir_builder_provenance(ep)
        self.assertFalse(prov2["ok"])
        self.assertTrue(any("REPLAY" in e for e in prov2["errors"]),
                        prov2["errors"])
        # Renaming an ELF without a matching recipe is rejected (name/schema).
        with open(ep, "wb") as fh:
            fh.write(data)
        new_ep = os.path.join(os.path.dirname(ep), "tile_000000000000.elf")
        shutil.copyfile(ep, new_ep)
        r3 = G.validate_elf(new_ep, strict=True, waiver=True)
        self.assertFalse(r3.ok, r3.text())
        self.assertTrue(r3.has_code("ELF_TILEIR_PROVENANCE_MISMATCH",
                                    "ERROR"), r3.text())

    def test_v0_recipe_replay_still_fails_structural_contract(self):
        funcs = [T.pointwise("v0_relu", "f16", 512, T.relu(T.ld("a")))]
        _d, ep, _rp, _funcs, _name, _data = self._make_pair(
            funcs=funcs, subdir="v0_tile")
        r = G.validate_elf(ep, strict=True, waiver=True)
        self.assertFalse(r.ok, r.text())
        self.assertEqual(r.waived_count, 0)
        codes = r.codes()
        self.assertTrue(any(c.startswith("TEMPLATE_") for c in codes),
                        r.text())
        prov = G.tileir_builder_provenance(ep)
        self.assertFalse(prov["ok"])
        self.assertIn("structural contract failed", prov["reason"])

    def test_plan_integration_accepts_recipe_and_rejects_missing(self):
        d, ep, rp, funcs, name, _data = self._make_pair()
        pp = self._write_plan(d, name, T.func_kernel_name(funcs[0]))
        r = G.validate_plan(pp, strict=True, waiver=True, elf_root=d)
        self.assertTrue(r.ok, r.text())
        self.assertGreater(r.waived_count, 0)
        os.unlink(rp)
        r2 = G.validate_plan(pp, strict=True, waiver=True, elf_root=d)
        self.assertFalse(r2.ok, r2.text())
        self.assertTrue(
            r2.has_code("ELF_TILEIR_PROVENANCE_MISMATCH", "ERROR"),
            r2.text())
        # Without waiver the policy findings stay ERROR, but provenance itself
        # is not the blocker once the recipe is restored.
        rec = TP.build_tile_recipe(funcs, elf_name=name, elf_data=_data)
        with open(rp, "w") as fh:
            json.dump(rec, fh, ensure_ascii=False, sort_keys=True)
        r3 = G.validate_plan(pp, strict=True, waiver=False, elf_root=d)
        self.assertFalse(r3.ok, r3.text())
        self.assertFalse(
            r3.has_code("ELF_TILEIR_PROVENANCE_MISMATCH", "ERROR"),
            r3.text())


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
