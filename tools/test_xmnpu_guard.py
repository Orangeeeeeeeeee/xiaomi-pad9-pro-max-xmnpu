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
import xmnpu_exactconv_ops as EO  # noqa: E402
import xmnpu_kernels_elem as KE  # noqa: E402
import xmnpu_tileir as T  # noqa: E402
import xmnpu_tileir_provenance as TP  # noqa: E402
import xmnpu_elf as XELF  # noqa: E402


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
        # Keep this fixture's ELF resolution isolated from the mutable
        # artifacts/ corpus: incidental copies of convSplitHW.elf (e.g. under
        # p4_noncnn evidence) must not hide the missing-reference policy.
        empty = tempfile.mkdtemp(prefix="xmnpu_guard_missing_elf_")
        try:
            r = G.validate_plan(P_E2E_MISSING, strict=True, waiver=True,
                                elf_root=empty)
            self.assertTrue(r.ok)
            self.assertTrue(r.has_code("PLAN_ELF_UNRESOLVED", "WARN",
                                       waived=True), r.text())
            self.assertGreater(r.waived_count, 0)
            r2 = G.validate_plan(P_E2E_MISSING, strict=True, waiver=False,
                                 elf_root=empty)
            self.assertFalse(r2.ok)
            self.assertTrue(r2.has_code("PLAN_ELF_UNRESOLVED", "ERROR"))
        finally:
            shutil.rmtree(empty, ignore_errors=True)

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


class TestTileirV1RowparamPolicy(_TmpMixin, unittest.TestCase):
    """task-85 follow-up: task-75 row-fallback single-pass ELF review.

    Offline structural review plus the lead-approved single device runs of
    the probe wrappers (2026-12-22 09:51/09:53 PASS, notes §9.32): the
    rowparam extension is bound to the exact SHA c25b43fb…; any modified ELF
    falls back to plain tileir_pointwise_v1 and is rejected for its T=9
    param loads.
    """

    ROW_DIR = P("artifacts", "xmnpu", "p2probes")
    ROW_AFFINE = os.path.join(ROW_DIR, "row_affine_f32_w256.elf")
    ROW_PARAM = os.path.join(ROW_DIR, "row_param_affine_f32_w256.elf")
    SCALAR_PLAN = os.path.join(ROW_DIR, "pl1_row_scalar.xkg")
    PARAM_PLAN = os.path.join(ROW_DIR, "pl1_row_param.xkg")
    ROW_AFFINE_SHA = (
        "d356818794d4d176921dab6b953a794fae00ea3f86348543040986c5e927114c")
    ROW_PARAM_SHA = (
        "c25b43fba28c74cd3257524aba5a2b985c1caa09b1a4bd54197408245e78cac9")
    SCALAR_PLAN_SHA = (
        "7aaf2bc9bf69d70cc9743ac32821b6d56a29e2ed04844cadd36aa856b812379d")
    PARAM_PLAN_SHA = (
        "f853111947ca9d935269d43f34661306d947420d4463187e322aa488092c6f95")

    @staticmethod
    def _kernel_raws(path: str) -> Tuple[str, Dict[str, Any], List[int]]:
        raws = G._extract_kernel_raws(os.path.abspath(path))
        name = sorted(raws)[0]
        text = raws[name]["text"]
        n = len(text) // 8
        return name, raws[name], list(struct.unpack("<%dQ" % n, text[:n * 8]))

    def _body_start(self, path: str, kernel: str,
                    words: List[int]) -> int:
        rep = G.Report(path, "elf", True)
        ps, _suf, mode = G._tileir_v1_check_layout(kernel, words, rep)
        self.assertEqual(mode, "ok", rep.text())
        return ps + 55

    def _replace_abs(self, src: str, name: str, kernel: str,
                     abs_idx: int, word: int) -> str:
        secs = _sections(src)
        off = _ktext_word_off(secs, kernel, abs_idx)
        return _copy_patch(src, self.tmpfile(name),
                           [(off, struct.pack("<Q", word))])

    def _assert_template_words_rejected(self, words: List[int],
                                        raw: Dict[str, Any], kernel: str,
                                        label: str, contract: str) -> None:
        rep = G.validate_template_words(
            words, contract, name=kernel,
            abi_raw=raw["abi"], info_raw=raw["info"], arg_raw=raw["arg"])
        self.assertFalse(rep.ok, "%s: %s unexpectedly passed\n%s"
                         % (label, contract, rep.text()))
        self.assertTrue(any(f.code.startswith("TEMPLATE_")
                            and f.severity == "ERROR" for f in rep.findings),
                        "%s: missing TEMPLATE_* error: %s"
                        % (label, rep.text()))

    def test_registry_and_positive_contracts(self) -> None:
        self.assertEqual(G.TILEIR_V1_ROWPARAM_CONTRACT,
                         "tileir_pointwise_v1_rowparam")
        self.assertIn(G.TILEIR_V1_ROWPARAM_CONTRACT, G.TEMPLATE_CONTRACTS)
        self.assertEqual(G.TEMPLATE_ELF_CONTRACTS[self.ROW_AFFINE_SHA],
                         "tileir_pointwise_v1")
        self.assertEqual(G.TEMPLATE_ELF_CONTRACTS[self.ROW_PARAM_SHA],
                         G.TILEIR_V1_ROWPARAM_CONTRACT)
        for sha in (self.ROW_AFFINE_SHA, self.ROW_PARAM_SHA):
            self.assertIn(sha, G.REVIEWED_P1_ELF_SHA256)
            self.assertNotIn(sha, G.DEVICE_FAILED_ELF_SHA256)
        for sha in (self.SCALAR_PLAN_SHA, self.PARAM_PLAN_SHA):
            self.assertNotIn(sha, G.DEVICE_FAILED_PLAN_SHA256)
        cases = (
            (self.ROW_AFFINE, "tileir_pointwise_v1", 11),
            (self.ROW_PARAM, G.TILEIR_V1_ROWPARAM_CONTRACT, 13),
        )
        for path, contract, waived in cases:
            with self.subTest(elf=os.path.basename(path)):
                # Plain strict/no-waiver still rejects the policy-only
                # d4c/06 + sync findings, and no TEMPLATE_* is involved.
                plain = G.validate_elf(path, strict=True, waiver=False)
                self.assertFalse(plain.ok)
                self.assertTrue(plain.has_code("ISA_SYNC_UNVERIFIED", "ERROR"))
                self.assertTrue(plain.has_code("ISA_CTRL_UNVERIFIED", "ERROR"))
                self.assertFalse([f for f in plain.findings
                                  if f.code.startswith("TEMPLATE_")])
                self.assertTrue(G.validate_elf(path, strict=True,
                                               waiver=True).ok)
                pol = G.validate_elf(path, strict=True, waiver=False,
                                     template_policy=True)
                self.assertTrue(pol.ok, pol.text())
                self.assertEqual(pol.waived_count, waived)
                self.assertTrue(pol.has_code("ISA_SYNC_UNVERIFIED", "WARN",
                                             waived=True))
                self.assertTrue(pol.has_code("ISA_CTRL_UNVERIFIED", "WARN",
                                             waived=True))
                self.assertFalse([f for f in pol.findings
                                  if f.code.startswith("TEMPLATE_")
                                  and f.severity == "ERROR"])
                auto = G.validate_template_elf(path, strict=True,
                                               waiver=False)
                self.assertTrue(auto.ok, auto.text())
                self.assertEqual(auto.kind, "template")
                tpl = G.validate_template_elf(path, contract=contract,
                                              strict=True, waiver=False)
                self.assertTrue(tpl.ok, tpl.text())
                pe = G.validate_template_policy_elf(
                    path, strict=True, waiver=False, contract=contract)
                self.assertTrue(pe.ok, pe.text())
                self.assertTrue(G.validate_template_policy_elf(
                    path, strict=True, waiver=False).ok)
                kernel, raw, words = self._kernel_raws(path)
                tw = G.validate_template_words(
                    words, contract, name=kernel,
                    abi_raw=raw["abi"], info_raw=raw["info"],
                    arg_raw=raw["arg"])
                self.assertTrue(tw.ok, tw.text())
        # Cross-contract: the rowparam ELF is not plain v1, and the scalar
        # row ELF is not a rowparam kernel.
        kernel, raw, words = self._kernel_raws(self.ROW_PARAM)
        self._assert_template_words_rejected(
            words, raw, kernel, "row_param_as_v1", "tileir_pointwise_v1")
        kernel, raw, words = self._kernel_raws(self.ROW_AFFINE)
        self._assert_template_words_rejected(
            words, raw, kernel, "row_affine_as_rowparam",
            G.TILEIR_V1_ROWPARAM_CONTRACT)

    def test_plans_positive_and_cli(self) -> None:
        for plan in (self.SCALAR_PLAN, self.PARAM_PLAN):
            with self.subTest(plan=os.path.basename(plan)):
                r = G.validate_plan(plan, strict=True, waiver=False,
                                    template_policy=True)
                self.assertTrue(r.ok, r.text())
                self.assertFalse([f for f in r.findings
                                  if f.code.startswith("TEMPLATE_")
                                  and f.severity == "ERROR"])
                r_base = G.validate_plan(plan, strict=True, waiver=False)
                self.assertFalse(r_base.ok)
                self.assertTrue(r_base.has_code("ISA_SYNC_UNVERIFIED",
                                                "ERROR"))
                self.assertFalse([f for f in r_base.findings
                                  if f.code.startswith("TEMPLATE_")
                                  and f.severity == "ERROR"])
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = G.main(["plan", self.SCALAR_PLAN, "--no-waiver",
                         "--template-policy", "--summary"])
        self.assertEqual(rc, 0, buf.getvalue())
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = G.main(["plan", self.PARAM_PLAN, "--no-waiver",
                         "--template-policy", "--summary"])
        self.assertEqual(rc, 0, buf.getvalue())
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = G.main(["plan", self.PARAM_PLAN, "--no-waiver", "--summary"])
        self.assertEqual(rc, 1, buf.getvalue())
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = G.main(["elf", self.ROW_PARAM, "--no-waiver",
                         "--template-policy", "--summary"])
        self.assertEqual(rc, 0, buf.getvalue())
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = G.main(["template", self.ROW_PARAM, "--contract",
                         G.TILEIR_V1_ROWPARAM_CONTRACT, "--no-waiver",
                         "--summary"])
        self.assertEqual(rc, 0, buf.getvalue())
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = G.main(["template", self.ROW_PARAM, "--contract",
                         "tileir_pointwise_v1", "--no-waiver", "--summary"])
        self.assertEqual(rc, 1, buf.getvalue())
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = G.main(["template", self.ROW_AFFINE, "--contract",
                         G.TILEIR_V1_ROWPARAM_CONTRACT, "--no-waiver",
                         "--summary"])
        self.assertEqual(rc, 1, buf.getvalue())

    def test_explicit_contract_mismatches_and_retired(self) -> None:
        for path, contract in (
                (self.ROW_PARAM, "tileir_pointwise_v1"),
                (self.ROW_AFFINE, G.TILEIR_V1_ROWPARAM_CONTRACT)):
            with self.subTest(elf=os.path.basename(path), contract=contract):
                rep = G.validate_template_policy_elf(
                    path, strict=True, waiver=False, contract=contract)
                self.assertFalse(rep.ok, rep.text())
                self.assertTrue(any(f.code.startswith("TEMPLATE_")
                                    and f.severity == "ERROR"
                                    for f in rep.findings), rep.text())
        kernel, raw, words = self._kernel_raws(self.ROW_PARAM)
        for contract in ("multi_tma_pass_v1", "multi_tma_pass_v2",
                         "tileir_pointwise_v1_nope"):
            rep = G.validate_template_policy_elf(
                self.ROW_PARAM, contract=contract)
            self.assertTrue(
                rep.has_code("TEMPLATE_CONTRACT_UNKNOWN", "ERROR"), rep.text())
            repw = G.validate_template_words(words, contract, name=kernel)
            self.assertTrue(
                repw.has_code("TEMPLATE_CONTRACT_UNKNOWN", "ERROR"),
                repw.text())

    def test_negative_rowparam_mutations(self) -> None:
        kernel, raw, words = self._kernel_raws(self.ROW_PARAM)
        n = len(words)
        bstart = self._body_start(self.ROW_PARAM, kernel, words)
        self.assertEqual(bstart, 55)
        movi9 = next(
            i for i, w in enumerate(words)
            if G._decode_word(w)["op"] == 0x702
            and G._decode_word(w)["b4"] == 0x02
            and G._decode_word(w)["reg"] == 9
            and G._decode_word(w)["low"] == 0x2000)
        self.assertEqual(movi9, bstart + 10)
        self.assertEqual(G._decode_word(words[movi9 + 1])["op"], 0xA00)
        self.assertEqual(words[movi9 + 2], G.TILEIR_V1_SYNC4)
        tensor_load = next(
            i for i, w in enumerate(words)
            if G._decode_word(w)["op"] == 0xA00
            and ((G._decode_word(w)["low"] >> 12) & 0xF) == 8)
        cases = [
            ("bad_param_index.elf", movi9,
             G._tp_word(0x702, 0x02, 0x2008, reg=9, b5l=0xF)),
            ("bad_param_movi_reg.elf", movi9,
             G._tp_word(0x702, 0x02, 0x2000, reg=3, b5l=0xF)),
            ("bad_param_sync.elf", movi9 + 2, G.TILEIR_V1_NOP),
            ("bad_param_alu_unconsumed.elf", movi9 + 3,
             G._tp_word(0x602, 0x00, 0x1101, reg=1, b5l=0xF)),
            ("bad_param_alu_reads_v9.elf", movi9 + 3,
             G._tp_word(0x602, 0x00, 0x1109, reg=1, b5l=0xF)),
            ("bad_param_alu_dst_v9.elf", movi9 + 3,
             G._tp_word(0x602, 0x00, 0x3101, reg=9, b5l=0xF)),
            ("bad_param_alu_int_b4.elf", movi9 + 3,
             G._tp_word(0x602, 0x14, 0x3101, reg=1, b5l=0xF)),
            ("bad_param_load_dst_v9.elf", movi9 + 1,
             G._tp_word(0xA00, 0x00, 0x04109000, reg=9, b5l=0)),
            ("bad_param_load_T8.elf", movi9 + 1,
             G._tp_word(0xA00, 0x00, 0x04108000, reg=3, b5l=0)),
            ("tensor_load_as_T9.elf", tensor_load,
             G._tp_word(0xA00, 0x00, 0x04109000, reg=1, b5l=0)),
            ("param_groups_removed.elf", movi9 + 1, G.TILEIR_V1_NOP),
        ]
        for name, abs_idx, word in cases:
            with self.subTest(case=name):
                words2 = list(words)
                words2[abs_idx] = word
                self._assert_template_words_rejected(
                    words2, raw, kernel, name,
                    G.TILEIR_V1_ROWPARAM_CONTRACT)
                p = self._replace_abs(self.ROW_PARAM, name, kernel,
                                      abs_idx, word)
                self.assertNotEqual(G._sha256_file(p), self.ROW_PARAM_SHA)
                rep = G.validate_elf(p, strict=True, waiver=False,
                                     template_policy=True)
                self.assertFalse(rep.ok, "%s: policy unexpectedly passed\n%s"
                                 % (name, rep.text()))
                self.assertTrue(any(f.code.startswith("TEMPLATE_")
                                    and f.severity == "ERROR"
                                    for f in rep.findings),
                                "%s: missing TEMPLATE_* error: %s"
                                % (name, rep.text()))
                rep2 = G.validate_template_elf(
                    p, contract=G.TILEIR_V1_ROWPARAM_CONTRACT,
                    strict=True, waiver=False)
                self.assertFalse(rep2.ok, "%s: explicit rowparam passed"
                                 % name)
                self.assertTrue(any(f.code.startswith("TEMPLATE_")
                                    and f.severity == "ERROR"
                                    for f in rep2.findings), rep2.text())
                rep3 = G.validate_template_elf(p, strict=True, waiver=False)
                self.assertFalse(rep3.ok, "%s: auto contract passed" % name)
        # A modified row_affine ELF loses the registered SHA and is checked as
        # plain v1; the rowparam contract must reject it too.
        akernel, araw, awords = self._kernel_raws(self.ROW_AFFINE)
        astart = self._body_start(self.ROW_AFFINE, akernel, awords)
        p = self._replace_abs(self.ROW_AFFINE, "bad_row_affine.elf",
                              akernel, astart, G.TILEIR_V1_NOP)
        rep = G.validate_elf(p, strict=True, waiver=False,
                             template_policy=True)
        self.assertFalse(rep.ok)
        self.assertTrue(any(f.code.startswith("TEMPLATE_")
                            for f in rep.findings
                            if f.severity == "ERROR"), rep.text())
        rep2 = G.validate_template_elf(
            p, contract=G.TILEIR_V1_ROWPARAM_CONTRACT, strict=True,
            waiver=False)
        self.assertFalse(rep2.ok)
        self.assertTrue(any(f.code.startswith("TEMPLATE_")
                            for f in rep2.findings
                            if f.severity == "ERROR"), rep2.text())


class TestRowFallbackGcWrappers(_TmpMixin, unittest.TestCase):
    """task-85 follow-up: GC row_fallback wrapper review (notes §9.33).

    GC emits the same row-view TileIR kernels as the device-PASSed probe
    wrappers, but with module name ``tileir.mida`` (vs ``row_fallback_p2.mida``),
    which makes the ELF 8 B smaller.  Guard enrolls these exact SHAs:
      * scalar + rowparam -> REVIEWED_P1_ELF_SHA256 + TEMPLATE_ELF_CONTRACTS
        (kernel bytes equal the device-PASS probes; evidence mapping only --
        the GC wrapper itself was not separately run);
      * f16->u8 rowparam -> REVIEWED_P1_ELF_SHA256 only (device NOT RUN;
        TEMPLATE_* boundary identical to c31 wide, no template contract).
    """

    SCALAR_SHA = (
        "9028b0fa9509f2a37da2389824df9b2e499f8407c3bf16ba9fca87ac198583e7")
    PARAM_SHA = (
        "c87ec5695e57978c930896f5e5c222276d983aad0ccb76e31184badef60051e9")
    F16U8_SHA = (
        "170d58efa0102dded1311b322d3cd123ae572ca0f683ea38be0234debe3a11b8")
    PROBE_SCALAR_SHA = (
        "d356818794d4d176921dab6b953a794fae00ea3f86348543040986c5e927114c")
    PROBE_PARAM_SHA = (
        "c25b43fba28c74cd3257524aba5a2b985c1caa09b1a4bd54197408245e78cac9")
    C31_WIDE_SHA = (
        "4d0c1f0029ee6a1e8780ac2467fee0287b032d4ff8b8b5f36fce00e0ddfe6969")
    PROBE_DIR = P("artifacts", "xmnpu", "p2probes")
    C31_WIDE = P("artifacts", "xmnpu", "tileir", "wide",
                 "tile_755d2fda1724.elf")

    def _build(self, case: str) -> Tuple[str, str, str, bytes]:
        import xmnpu_graph_compiler as GC
        import test_xmnpu_tileir_rowfallback as RF
        if case == "scalar":
            ir = RF.make_scalar_ir(rows=4, width=256, row_fallback=True)[0]
        elif case == "rowparam":
            ir = RF.make_rowparam_ir(rows=4, width=256, kw=2,
                                     row_fallback=True)[0]
        elif case == "f16u8":
            ir = RF.make_f16u8_ir(rows=3, width=128, row_fallback=True)[0]
        else:
            raise AssertionError(case)
        comp = GC.compile_graph(ir)
        data = T.elf_bytes_for_funcs(list(comp["tile_funcs"].values()))
        d = os.path.join(self.tmp, case)
        os.makedirs(d, exist_ok=True)
        elf = os.path.join(d, comp["tile_elf"])
        with open(elf, "wb") as fh:
            fh.write(data)
        TP.write_tile_recipe_for_compiled(comp, d, data)
        plan = os.path.join(d, "plan.xkg")
        with open(plan, "w") as fh:
            fh.write(comp["plan"])
        return d, elf, plan, data

    @staticmethod
    def _kernel_raw(path: str) -> Tuple[str, Dict[str, Any]]:
        raws = G._extract_kernel_raws(os.path.abspath(path))
        name = sorted(raws)[0]
        return name, raws[name]

    @staticmethod
    def _strtab(path: str) -> bytes:
        with open(path, "rb") as fh:
            raw = G._parse_elf_raw(fh.read(), path)
        for sec in raw.sections:
            if sec.name == ".strtab":
                return sec.data or b""
        raise AssertionError("no .strtab in " + path)

    def test_registry_and_kernel_byte_mapping(self) -> None:
        expected = (
            ("scalar", self.SCALAR_SHA, "tileir_pointwise_v1", 11,
             self.PROBE_SCALAR_SHA, 2472),
            ("rowparam", self.PARAM_SHA, G.TILEIR_V1_ROWPARAM_CONTRACT, 13,
             self.PROBE_PARAM_SHA, 2344),
        )
        for case, sha, contract, waived, probe_sha, size in expected:
            with self.subTest(case=case):
                self.assertEqual(G.TEMPLATE_ELF_CONTRACTS.get(sha), contract)
                self.assertIn(sha, G.REVIEWED_P1_ELF_SHA256)
                self.assertIn(probe_sha, G.REVIEWED_P1_ELF_SHA256)
                self.assertNotIn(sha, G.DEVICE_FAILED_ELF_SHA256)
                desc = G.REVIEWED_P1_ELF_SHA256[sha]
                self.assertIn("device-PASS probe", desc)
                self.assertIn("GC wrapper NOT RUN", desc)
                _d, elf, _p, data = self._build(case)
                self.assertEqual(hashlib.sha256(data).hexdigest(), sha)
                self.assertEqual(os.path.getsize(elf), size)
                gk, graw = self._kernel_raw(elf)
                pk, praw = self._kernel_raw(
                    os.path.join(self.PROBE_DIR,
                                 "row_affine_f32_w256.elf" if case == "scalar"
                                 else "row_param_affine_f32_w256.elf"))
                self.assertEqual((gk, graw["text"], graw["abi"],
                                  graw["info"], graw["arg"]),
                                 (pk, praw["text"], praw["abi"],
                                  praw["info"], praw["arg"]))
                self.assertEqual(praw["text"], graw["text"])
                self.assertIn(b"tileir.mida\x00", self._strtab(elf))
                self.assertIn(b"row_fallback_p2.mida\x00",
                              self._strtab(os.path.join(
                                  self.PROBE_DIR,
                                  "row_affine_f32_w256.elf"
                                  if case == "scalar"
                                  else "row_param_affine_f32_w256.elf")))
        # f16->u8: exact SHA enrolled like c31 wide, kernel text equal to c31,
        # but deliberately outside the template contract mapping.
        self.assertIn(self.F16U8_SHA, G.REVIEWED_P1_ELF_SHA256)
        self.assertNotIn(self.F16U8_SHA, G.TEMPLATE_ELF_CONTRACTS)
        self.assertIn(self.C31_WIDE_SHA, G.REVIEWED_P1_ELF_SHA256)
        self.assertNotIn(self.C31_WIDE_SHA, G.TEMPLATE_ELF_CONTRACTS)
        self.assertIn("device NOT RUN", G.REVIEWED_P1_ELF_SHA256[self.F16U8_SHA])
        _d, elf, _p, data = self._build("f16u8")
        self.assertEqual(hashlib.sha256(data).hexdigest(), self.F16U8_SHA)
        gk, graw = self._kernel_raw(elf)
        ck, craw = self._kernel_raw(self.C31_WIDE)
        self.assertEqual(gk, "tile_fc6903def6")
        self.assertEqual(ck, "tile_755d2fda17")
        self.assertEqual(graw["text"], craw["text"])
        self.assertEqual((graw["abi"], graw["info"], graw["arg"]),
                         (craw["abi"], craw["info"], craw["arg"]))

    def test_gc_wrappers_validate_with_same_boundary(self) -> None:
        for case, contract, waived in (
                ("scalar", "tileir_pointwise_v1", 11),
                ("rowparam", G.TILEIR_V1_ROWPARAM_CONTRACT, 13)):
            with self.subTest(case=case):
                d, elf, plan, _data = self._build(case)
                plain = G.validate_elf(elf, strict=True, waiver=False)
                self.assertFalse(plain.ok)
                self.assertTrue(plain.has_code("ISA_SYNC_UNVERIFIED", "ERROR"))
                self.assertTrue(plain.has_code("ISA_CTRL_UNVERIFIED", "ERROR"))
                self.assertFalse([f for f in plain.findings
                                  if f.code.startswith("TEMPLATE_")])
                pol = G.validate_elf(elf, strict=True, waiver=False,
                                     template_policy=True)
                self.assertTrue(pol.ok, pol.text())
                self.assertEqual(pol.waived_count, waived)
                auto = G.validate_template_elf(elf, strict=True,
                                               waiver=False)
                self.assertTrue(auto.ok, auto.text())
                self.assertFalse([f for f in pol.findings
                                  if f.code.startswith("TEMPLATE_")
                                  and f.severity == "ERROR"])
                r = G.validate_plan(plan, strict=True, waiver=False,
                                    template_policy=True, elf_root=d)
                self.assertTrue(r.ok, r.text())
                self.assertEqual(r.waived_count, waived)
                rb = G.validate_plan(plan, strict=True, waiver=False,
                                     elf_root=d)
                self.assertFalse(rb.ok)
                self.assertTrue(rb.has_code("ISA_SYNC_UNVERIFIED", "ERROR"))
                self.assertFalse([f for f in rb.findings
                                  if f.code.startswith("TEMPLATE_")
                                  and f.severity == "ERROR"])
                for rep in (plain, rb):
                    self.assertFalse(rep.has_code("ELF_DEVICE_FAIL_RECORDED"))
                    self.assertFalse(rep.has_code("PLAN_PL1_DEVICE_FAILED"))
        # f16->u8: policy-only waiver passes, template policy still rejects.
        d, elf, plan, _data = self._build("f16u8")
        ok = G.validate_elf(elf, strict=True, waiver=True,
                            template_policy=False)
        self.assertTrue(ok.ok, ok.text())
        self.assertEqual(ok.waived_count, 13)
        self.assertFalse(G.validate_elf(elf, strict=True, waiver=False,
                                        template_policy=True).ok)
        tpl = G.validate_elf(elf, strict=True, waiver=True,
                             template_policy=True)
        self.assertFalse(tpl.ok, tpl.text())
        self.assertTrue([f for f in tpl.findings
                         if f.code.startswith("TEMPLATE_")
                         and f.severity == "ERROR"], tpl.text())
        auto = G.validate_template_elf(elf, strict=True, waiver=False)
        self.assertFalse(auto.ok)
        self.assertTrue([f for f in auto.findings
                         if f.code.startswith("TEMPLATE_")
                         and f.severity == "ERROR"], auto.text())
        rp = G.validate_plan(plan, strict=True, waiver=True,
                             template_policy=False, elf_root=d)
        self.assertTrue(rp.ok, rp.text())
        self.assertEqual(rp.waived_count, 13)
        rt = G.validate_plan(plan, strict=True, waiver=True,
                             template_policy=True, elf_root=d)
        self.assertFalse(rt.ok, rt.text())
        self.assertTrue([f for f in rt.findings
                         if f.code.startswith("TEMPLATE_")
                         and f.severity == "ERROR"], rt.text())
        for rep in (ok, rp):
            self.assertFalse(rep.has_code("ELF_DEVICE_FAIL_RECORDED"))
            self.assertFalse(rep.has_code("PLAN_PL1_DEVICE_FAILED"))

    def test_tampered_gc_wrapper_loses_sha_and_provenance(self) -> None:
        _d, elf, _plan, _data = self._build("scalar")
        kernel, _raw = self._kernel_raw(elf)
        os.makedirs(os.path.join(self.tmp, "tamper"), exist_ok=True)
        p = _copy_patch(elf, os.path.join(self.tmp, "tamper",
                                          os.path.basename(elf)),
                        [(_ktext_word_off(_sections(elf), kernel,
                                          self._body_start(elf, kernel)),
                          struct.pack("<Q", G.TILEIR_V1_NOP))])
        self.assertNotEqual(G._sha256_file(p), self.SCALAR_SHA)
        rep = G.validate_elf(p, strict=True, waiver=True,
                             template_policy=False)
        self.assertFalse(rep.ok, rep.text())
        self.assertTrue(rep.has_code("ELF_TILEIR_PROVENANCE_MISMATCH",
                                     "ERROR"), rep.text())
        pol = G.validate_elf(p, strict=True, waiver=True,
                             template_policy=True)
        self.assertFalse(pol.ok, pol.text())
        self.assertTrue(pol.has_code("ELF_TILEIR_PROVENANCE_MISMATCH",
                                     "ERROR"), pol.text())

    @staticmethod
    def _body_start(elf: str, kernel: str) -> int:
        raws = G._extract_kernel_raws(os.path.abspath(elf))
        text = raws[kernel]["text"]
        n = len(text) // 8
        words = list(struct.unpack("<%dQ" % n, text[:n * 8]))
        rep = G.Report(elf, "elf", True)
        ps, _suf, mode = G._tileir_v1_check_layout(kernel, words, rep)
        if mode != "ok":
            raise AssertionError(rep.text())
        return ps + 55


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


class TestExactConvInt8Provenance(_TmpMixin, unittest.TestCase):
    """task-95: Exact-First int8 union ELF (exactconv_int8.elf) provenance."""

    SPEC_REP = EO.ExactConvSpec(
        in_kind="u8", w_kind="s8", out_kind="f32", C=32, OC=16,
        phases=1, phase_base=0, bias=False, post_scale=None,
        w_scale=1.0, weight_mode="replicated")
    SPEC_BC = EO.ExactConvSpec(
        in_kind="u8", w_kind="s8", out_kind="f32", C=16, OC=8,
        phases=1, phase_base=0, bias=False, post_scale=None,
        w_scale=1.0, weight_mode="broadcast")
    MODULE = "exactconv_int8_kernel.mida"

    def _build(self, specs, module_name=None,
               name="exactconv_int8.elf"):
        data = EO.build_elf_bytes(
            list(specs), module_name=module_name or self.MODULE)
        return self.tmpfile(name, data), data

    def _assert_hard_mismatch(self, path, label,
                              reason_part=None):
        prov = G.exactconv_int8_builder_provenance(path)
        self.assertFalse(prov["ok"], "%s: provenance ok: %r" % (label, prov))
        if reason_part is not None:
            self.assertIn(reason_part, prov["reason"], prov)
        for kw in (dict(strict=True, waiver=True),
                   dict(strict=True, waiver=True, template_policy=True),
                   dict(strict=False, waiver=True)):
            rep = G.validate_elf(path, **kw)
            self.assertFalse(rep.ok, "%s: passed %r\n%s"
                             % (label, kw, rep.text()))
            self.assertTrue(
                rep.has_code("ELF_EXACTCONV_PROVENANCE_MISMATCH", "ERROR"),
                "%s: missing hard provenance error %r\n%s"
                % (label, kw, rep.text()))
            self.assertEqual(rep.waived_count, 0, label)
        self.assertIn("ELF_EXACTCONV_PROVENANCE_MISMATCH",
                      G.NONWAIVABLE_CODES)

    def test_positive_sorted_union_passes_and_waives_policy(self):
        self.assertEqual(G.EXACTCONV_INT8_PROV_FILENAME,
                         "exactconv_int8.elf")
        self.assertEqual(G.EXACTCONV_INT8_PROV_MODULE_NAME,
                         "exactconv_int8_kernel.mida")
        specs = [self.SPEC_BC, self.SPEC_REP]
        names = [EO.kernel_name(s) for s in specs]
        self.assertEqual(names, sorted(names))
        p, data = self._build(specs)
        self.assertEqual(len(data), 8264)
        self.assertEqual(
            hashlib.sha256(data).hexdigest(),
            "b24331c7511e0f4af90f40d91a6a773329c01afa5a8803121a00d2ff6273b5ee")
        prov = G.exactconv_int8_builder_provenance(p)
        self.assertTrue(prov["ok"], prov)
        self.assertEqual(prov["kind"], "exactconv_int8")
        self.assertEqual(prov["kernels"], 2)
        self.assertEqual(prov["kernel_names"], names)
        self.assertEqual(prov["module_name"], self.MODULE)
        self.assertEqual(prov["sha256"], hashlib.sha256(data).hexdigest())
        self.assertEqual(
            [(m["C"], m["OC"], m["weight_mode"])
             for m in prov["kernel_meta"]],
            [(16, 8, "broadcast"), (32, 16, "replicated")])
        self.assertIn("byte-exact EO.build_elf_bytes replay", prov["reason"])

        rep = G.validate_elf(p, strict=True, waiver=True)
        self.assertTrue(rep.ok, rep.text())
        self.assertEqual(rep.codes("ERROR"), {})
        self.assertEqual(set(rep.codes("WARN")),
                         {"ISA_SYNC_UNVERIFIED", "ISA_CTRL_UNVERIFIED"})
        self.assertGreater(rep.waived_count, 0)
        self.assertTrue((rep.waiver_reason or "").startswith(
            "exactconv_int8 builder provenance:"), rep.waiver_reason)
        self.assertTrue(any("exactconv_int8 builder provenance" in n
                            for n in rep.notes), rep.notes)
        self.assertFalse(rep.has_code("ELF_EXACTCONV_PROVENANCE_MISMATCH"))

        # --template-policy must not misclassify exactconv kernels as TileIR.
        rept = G.validate_elf(p, strict=True, waiver=True,
                              template_policy=True)
        self.assertTrue(rept.ok, rept.text())
        self.assertFalse([f for f in rept.findings
                          if f.code.startswith("TEMPLATE_")])

        # No waiver: stock policy findings stay ERROR, provenance is not the
        # reason, and hard findings are not relaxed.
        rep0 = G.validate_elf(p, strict=True, waiver=False)
        self.assertFalse(rep0.ok)
        self.assertEqual(rep0.waived_count, 0)
        self.assertEqual(set(rep0.codes("ERROR")),
                         {"ISA_SYNC_UNVERIFIED", "ISA_CTRL_UNVERIFIED"})
        self.assertFalse(rep0.has_code("ELF_EXACTCONV_PROVENANCE_MISMATCH",
                                       "ERROR"))
        rep0t = G.validate_elf(p, strict=True, waiver=False,
                               template_policy=True)
        self.assertFalse(rep0t.ok)
        self.assertEqual(set(rep0t.codes("ERROR")),
                         {"ISA_SYNC_UNVERIFIED", "ISA_CTRL_UNVERIFIED"})
        replax = G.validate_elf(p, strict=False, waiver=False)
        self.assertTrue(replax.ok, replax.text())
        self.assertEqual(replax.codes("ERROR"), {})

    def test_any_nonempty_sorted_spec_set_passes(self):
        p, data = self._build([self.SPEC_REP])
        self.assertEqual(len(data), 5288)
        self.assertEqual(
            hashlib.sha256(data).hexdigest(),
            "c5b974ef139c7aefc97668a0ef5dff0461c420dc601639947cb2bed8eaece58d")
        self.assertTrue(G.exactconv_int8_builder_provenance(p)["ok"])
        rep = G.validate_elf(p, strict=True, waiver=True)
        self.assertTrue(rep.ok, rep.text())
        self.assertEqual(rep.codes("ERROR"), {})

    def test_filename_is_bound(self):
        p, data = self._build([self.SPEC_REP],
                              name="exactconv_int8_v2.elf")
        prov = G.exactconv_int8_builder_provenance(p)
        self.assertFalse(prov["ok"])
        self.assertIn("not an exactconv int8 ELF name", prov["reason"])
        # Not the fixed name: base policy has no provenance waiver, so
        # strict+waiver still fails closed on the stock policy findings.
        rep = G.validate_elf(p, strict=True, waiver=True)
        self.assertFalse(rep.ok)
        self.assertFalse(rep.has_code("ELF_EXACTCONV_PROVENANCE_MISMATCH",
                                      "ERROR"))
        self.assertEqual(rep.waived_count, 0)

    def test_tampered_kernel_text_is_hard_even_with_waiver(self):
        p, _data = self._build([self.SPEC_BC])
        secs = _sections(p)
        nm = EO.kernel_name(self.SPEC_BC)
        off = _ktext_word_off(secs, nm, 10)
        p2 = _copy_patch(p, self.tmpfile("exactconv_int8.elf"),
                         [(off, b"\xff")])
        self._assert_hard_mismatch(p2, "kernel-text-bitflip",
                                   "kernel text")

    def test_wrong_module_name_is_hard(self):
        p, data = self._build([self.SPEC_REP],
                              module_name="exactconv_int8.mida")
        self.assertEqual(len(data), 5280)
        self._assert_hard_mismatch(p, "wrong-module-name",
                                   "module_name=exactconv_int8_kernel.mida")

    def test_unsorted_kernel_sections_are_hard(self):
        p, _data = self._build([self.SPEC_REP, self.SPEC_BC])
        self._assert_hard_mismatch(p, "unsorted-kernels",
                                   "not in ascending EO.kernel_name order")

    def test_duplicate_kernel_section_is_hard(self):
        p, _data = self._build([self.SPEC_BC, self.SPEC_BC])
        self._assert_hard_mismatch(p, "duplicate-kernel",
                                   "duplicate kernel section")

    def test_disallowed_kernel_forms_are_hard(self):
        cases = {
            "p2": EO.ExactConvSpec(
                in_kind="u8", w_kind="s8", out_kind="f32", C=32, OC=16,
                phases=2, phase_base=0, bias=False, post_scale=None,
                w_scale=1.0, weight_mode="replicated"),
            "p4-bias-scale": EO.ExactConvSpec(
                in_kind="u8", w_kind="s8", out_kind="f32", C=32, OC=16,
                phases=4, phase_base=0, bias=True, post_scale=0.5,
                w_scale=1.0, weight_mode="replicated"),
            "f16-input": EO.ExactConvSpec(
                in_kind="f16", w_kind="f16", out_kind="f32", C=32, OC=16,
                phases=1, phase_base=0, bias=False, post_scale=None,
                w_scale=None, weight_mode="replicated"),
        }
        for label, spec in cases.items():
            with self.subTest(label=label):
                p, _data = self._build([spec],
                                       name="bad_%s.elf" % label)
                # rebuild under the fixed name
                data = EO.build_elf_bytes([spec], module_name=self.MODULE)
                p = self.tmpfile("exactconv_int8.elf", data)
                self._assert_hard_mismatch(
                    p, label,
                    "kernel name is not an allowed "
                    "ExactConv_u8_ws8_p1_c<C>_o<OC>_f32[_bc]Kernel")

    def test_valid_shaped_name_tamper_fails_text_replay(self):
        p, data = self._build([self.SPEC_BC])
        secs = _sections(p)
        sh = secs[".shstrtab"]
        blob = sh["data"]
        old = b"c16_o8_f32_bcKernel"
        idx = blob.find(old)
        self.assertGreaterEqual(idx, 0, blob)
        new = b"c64_o8_f32_bcKernel"
        self.assertEqual(len(old), len(new))
        p2 = _copy_patch(p, self.tmpfile("exactconv_int8.elf"),
                         [(sh["offset"] + idx, new)])
        self._assert_hard_mismatch(p2, "renamed-c16-to-c64",
                                   "kernel text is not a byte-exact")

    def test_cli_and_preflight_outcomes(self):
        p, data = self._build([self.SPEC_BC, self.SPEC_REP])
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = G.main(["elf", p, "--summary"])
        self.assertEqual(rc, 0, buf.getvalue())
        self.assertIn("PASS", buf.getvalue())
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = G.main(["elf", p, "--no-waiver", "--summary"])
        self.assertEqual(rc, 1, buf.getvalue())
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = G.main(["elf", p, "--template-policy", "--summary"])
        self.assertEqual(rc, 0, buf.getvalue())

        bad = bytearray(data)
        bad[len(bad) // 2] ^= 1
        pb = self.tmpfile("exactconv_int8.elf", bytes(bad))
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = G.main(["elf", pb, "--template-policy", "--summary"])
        self.assertEqual(rc, 1, buf.getvalue())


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


# ---------------------------------------------------------------------------
# P-L1 multi_tma_pass_v1 (retired, device FAIL 2026-12-22 07:05) and
# multi_tma_pass_v2 (retired, device FAIL 2026-12-22 08:32) fail-closed
# rejection (notes §9.30/§9.31).  Both structural checkers are kept only as
# forensic references and must never be accepted by template policy/preflight.
# ---------------------------------------------------------------------------

class _MultiTmaPassBase(_TmpMixin):
    ELF = ""
    PLAN = ""
    KERNEL = ""
    V1_ELF = os.path.join(TILEIR_DIR, "v1", "tile_14688a7f55ad.elf")
    P1_TMA = "512,2,1:512,2,1,1:512,1,1,1"

    def _raw_words(self) -> Tuple[Dict[str, Any], List[int]]:
        raws = G._extract_kernel_raws(os.path.abspath(self.ELF))
        raw = raws[self.KERNEL]
        text = raw["text"]
        n = len(text) // 8
        return raw, list(struct.unpack("<%dQ" % n, text[:n * 8]))

    def _replace_word(self, name: str, idx: int, word: int) -> str:
        secs = _sections(self.ELF)
        off = _ktext_word_off(secs, self.KERNEL, idx)
        return _copy_patch(self.ELF, self.tmpfile(name),
                           [(off, struct.pack("<Q", word))])

    def _reject_words(self, label: str, words: List[int],
                      raw: Optional[Dict[str, Any]] = None) -> None:
        if raw is None:
            raw, _ = self._raw_words()
        # The retired contract is not dispatchable any more; exercise the
        # forensic v2 structural checker directly.
        rep = G.Report(self.KERNEL, "template", True)
        G._multi_tma_pass_v2_check_kernel(
            self.KERNEL, words, raw, rep, require_meta=True)
        self.assertFalse(rep.ok, "%s unexpectedly passed\n%s"
                         % (label, rep.text()))
        errs = [f.code for f in rep.findings if f.severity == "ERROR"]
        self.assertTrue(any(c.startswith("TEMPLATE_") for c in errs),
                        "%s missing TEMPLATE_* error: %s" % (label, errs))

    def _plan(self, *, bufs: Optional[List[Tuple[str, int, str]]] = None,
              args: Optional[List[str]] = None,
              extra: str = "block=512 dispatch=2 traversal=0 shared=0x20000"
              ) -> str:
        if bufs is None:
            bufs = [("t", 4096, "zero")]
        if args is None:
            args = [
                "arg=tma:t:3:0:%s" % self.P1_TMA,
                "arg=tma:t:3:1:%s" % self.P1_TMA,
                "arg=tma:t:3:2:%s" % self.P1_TMA,
                "arg=u32:1069547520", "arg=u32:3196059648", "arg=u32:0",
            ]
        lines = ["buf %s %d %s" % b for b in bufs]
        lines.append("node n0 %s %s %s %s"
                     % (os.path.basename(self.ELF), self.KERNEL,
                        " ".join(args), extra))
        return self.tmpfile("pl1.plan",
                            ("\n".join(lines) + "\n").encode())


class TestMultiTmaPassV1(_MultiTmaPassBase, unittest.TestCase):
    """v1 (f339c713...) device-FAILED: rejected fail-closed everywhere."""

    ELF = P("artifacts", "xmnpu", "p2probes",
            "probe_ProbePackRowF32_f339c7137e.elf")
    PLAN = P("artifacts", "xmnpu", "p2probes", "pl1_desc_pack.xkg")
    KERNEL = "ProbePackRowF32"

    def _assert_device_failed(self, rep: Any, label: str) -> None:
        self.assertFalse(rep.ok, "%s unexpectedly passed\n%s"
                         % (label, rep.text()))
        self.assertTrue(rep.has_code("ELF_DEVICE_FAIL_RECORDED", "ERROR",
                                     waived=False),
                        "%s missing unwaived ELF_DEVICE_FAIL_RECORDED\n%s"
                        % (label, rep.text()))

    def test_v1_is_retired_and_fail_closed(self) -> None:
        raw, words = self._raw_words()
        sha = G._sha256_file(self.ELF)
        self.assertEqual(
            sha,
            "f339c7137e58a00b0b27004245f0a764f33bb5a5dbc9571fab15bd4acb5a3481")
        self.assertIn(sha, G.DEVICE_FAILED_ELF_SHA256)
        self.assertNotIn(sha, G.REVIEWED_P1_ELF_SHA256)
        self.assertNotIn(sha, G.TEMPLATE_ELF_CONTRACTS)
        self.assertNotIn(G.MULTI_TMA_PASS_V1_CONTRACT, G.TEMPLATE_CONTRACTS)
        self.assertNotIn(G.MULTI_TMA_PASS_CONTRACT, G.TEMPLATE_CONTRACTS)
        self.assertNotIn(G.MULTI_TMA_PASS_CONTRACT,
                         G.TEMPLATE_ELF_CONTRACTS.values())

        for kw in (dict(waiver=False), dict(waiver=True),
                   dict(waiver=False, template_policy=True),
                   dict(waiver=True, template_policy=True)):
            rep = G.validate_elf(self.ELF, strict=True, **kw)
            self._assert_device_failed(rep, "validate_elf(%r)" % (kw,))

        for contract in (None, "tileir_pointwise_v1"):
            for waiver in (False, True):
                r = G.validate_template_policy_elf(
                    self.ELF, strict=True, waiver=waiver, contract=contract)
                self._assert_device_failed(
                    r, "policy contract=%r waiver=%r" % (contract, waiver))
        for contract in (G.MULTI_TMA_PASS_CONTRACT,
                         G.MULTI_TMA_PASS_V1_CONTRACT):
            r = G.validate_template_policy_elf(
                self.ELF, strict=True, waiver=False, contract=contract)
            self.assertFalse(r.ok, r.text())
            self.assertTrue(r.has_code("TEMPLATE_CONTRACT_UNKNOWN", "ERROR"),
                            r.text())
        r = G.validate_template_policy_elf(
            self.ELF, strict=True, waiver=False,
            contract=G.MULTI_TMA_PASS_V1_CONTRACT)
        self.assertFalse(r.ok)
        self.assertTrue(r.has_code("TEMPLATE_CONTRACT_UNKNOWN", "ERROR"),
                        r.text())

        for contract in (None, G.MULTI_TMA_PASS_CONTRACT):
            for waiver in (False, True):
                r = G.validate_template_elf(
                    self.ELF, contract=contract, strict=True, waiver=waiver)
                self._assert_device_failed(
                    r, "template contract=%r waiver=%r" % (contract, waiver))
        r = G.validate_template_elf(
            self.ELF, contract=G.MULTI_TMA_PASS_V1_CONTRACT,
            strict=True, waiver=False)
        self.assertFalse(r.ok)
        self.assertTrue(r.has_code("TEMPLATE_CONTRACT_UNKNOWN", "ERROR"),
                        r.text())

        rw = G.validate_template_words(
            words, G.MULTI_TMA_PASS_CONTRACT, name=self.KERNEL,
            abi_raw=raw.get("abi"), info_raw=raw.get("info"),
            arg_raw=raw.get("arg"))
        self.assertFalse(rw.ok, rw.text())
        self.assertTrue(any(f.code.startswith("TEMPLATE_")
                            for f in rw.findings if f.severity == "ERROR"),
                        rw.text())
        rw1 = G.validate_template_words(
            words, G.MULTI_TMA_PASS_V1_CONTRACT, name=self.KERNEL,
            abi_raw=raw.get("abi"), info_raw=raw.get("info"),
            arg_raw=raw.get("arg"))
        self.assertFalse(rw1.ok, rw1.text())
        self.assertTrue(rw1.has_code("TEMPLATE_CONTRACT_UNKNOWN", "ERROR"),
                        rw1.text())

    def test_v1_plan_and_cli_rejected(self) -> None:
        for kw in (dict(waiver=True), dict(waiver=False),
                   dict(waiver=True, template_policy=True),
                   dict(waiver=False, template_policy=True)):
            r = G.validate_plan(self.PLAN, strict=True, **kw)
            self.assertFalse(r.ok, "pl1 v1 plan accepted with %r\n%s"
                             % (kw, r.text()))
            self.assertTrue(r.has_code("PLAN_PL1_DEVICE_FAILED", "ERROR"),
                            "%r missing PLAN_PL1_DEVICE_FAILED\n%s"
                            % (kw, r.text()))
            self.assertTrue(r.has_code("ELF_DEVICE_FAIL_RECORDED", "ERROR"),
                            r.text())

        for argv in (
                ["plan", self.PLAN, "--template-policy", "--summary"],
                ["plan", self.PLAN, "--template-policy", "--no-waiver",
                 "--summary"],
                ["elf", self.ELF, "--template-policy", "--summary"],
                ["elf", self.ELF, "--no-waiver", "--template-policy",
                 "--summary"],
                ["template", self.ELF, "--no-waiver", "--summary"]):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = G.main(argv)
            self.assertEqual(rc, 1, "%s\n%s" % (argv, buf.getvalue()))
            self.assertIn("FAIL", buf.getvalue(), argv)
        # Both retired contracts are no longer accepted --contract choices.
        from contextlib import redirect_stderr
        for contract in (G.MULTI_TMA_PASS_V1_CONTRACT,
                         G.MULTI_TMA_PASS_CONTRACT):
            err = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err):
                with self.assertRaises(SystemExit) as cm:
                    G.main(["template", self.ELF, "--contract",
                            contract, "--no-waiver", "--summary"])
            self.assertEqual(cm.exception.code, 2, err.getvalue())
            self.assertIn(contract, err.getvalue())

    def test_preflight_never_releases_v1(self) -> None:
        import xmnpu_preflight as PF
        for allow_waiver in (False, True):
            res = PF.preflight([self.PLAN], allow_waiver=allow_waiver,
                               template_policy=True)
            self.assertFalse(res.ok, "preflight released v1 plan\n%s"
                             % res.text())
            codes = {e["code"] for e in res.errors}
            self.assertIn("PLAN_PL1_DEVICE_FAILED", codes)
            self.assertIn("ELF_DEVICE_FAIL_RECORDED", codes)
        res = PF.preflight([self.ELF], allow_waiver=True,
                           template_policy=True)
        self.assertFalse(res.ok, res.text())
        self.assertIn("ELF_DEVICE_FAIL_RECORDED",
                      {e["code"] for e in res.errors})


class TestMultiTmaPassV2(_MultiTmaPassBase, unittest.TestCase):
    """multi_tma_pass_v2 (1cf3a633...): device-FAILED 2026-12-22 08:32.

    The v2 "sync7/sync3 only in the final pass" hypothesis did not fix the
    pass1-not-applied failure (out sha e5c991de… identical to v1), so the
    contract is retired from template policy and both the ELF and plan are
    hard, non-waivable rejections.  The structural checker and word-mutation
    tests remain only as forensic coverage of the reviewed artifact.
    """

    ELF = P("artifacts", "xmnpu", "p2probes",
            "probe_ProbePackRowF32V2_1cf3a6338f.elf")
    PLAN = P("artifacts", "xmnpu", "p2probes", "pl1_desc_pack_v2.xkg")
    KERNEL = "ProbePackRowF32V2"
    V2_SHA = ("1cf3a6338f01ae4824c781b3632e00ff2ca549844beacb40e93fb777"
              "674f992e")
    V2_PLAN_SHA = ("cdb80be06e3b1d8c69bfd9718e2cb77e5ced929ea5614ee075d8bc"
                   "4effef9f2e")

    def _assert_device_failed(self, rep: Any, label: str) -> None:
        self.assertFalse(rep.ok, "%s unexpectedly passed\n%s"
                         % (label, rep.text()))
        self.assertTrue(rep.has_code("ELF_DEVICE_FAIL_RECORDED", "ERROR",
                                     waived=False),
                        "%s missing unwaived ELF_DEVICE_FAIL_RECORDED\n%s"
                        % (label, rep.text()))

    def test_v2_is_retired_and_fail_closed(self) -> None:
        raw, words = self._raw_words()
        sha = G._sha256_file(self.ELF)
        self.assertEqual(sha, self.V2_SHA)
        self.assertIn(sha, G.DEVICE_FAILED_ELF_SHA256)
        self.assertNotIn(sha, G.REVIEWED_P1_ELF_SHA256)
        self.assertNotIn(sha, G.TEMPLATE_ELF_CONTRACTS)
        self.assertEqual(G.MULTI_TMA_PASS_CONTRACT, "multi_tma_pass_v2")
        self.assertNotIn("multi_tma_pass_v2", G.TEMPLATE_CONTRACTS)
        self.assertNotIn("multi_tma_pass_v1", G.TEMPLATE_CONTRACTS)
        self.assertNotIn("multi_tma_pass_v1",
                         G.TEMPLATE_ELF_CONTRACTS.values())
        self.assertNotIn("multi_tma_pass_v2",
                         G.TEMPLATE_ELF_CONTRACTS.values())
        self.assertEqual(G._sha256_file(self.PLAN), self.V2_PLAN_SHA)
        self.assertIn(self.V2_PLAN_SHA, G.DEVICE_FAILED_PLAN_SHA256)

        for kw in (dict(waiver=False), dict(waiver=True),
                   dict(waiver=False, template_policy=True),
                   dict(waiver=True, template_policy=True)):
            rep = G.validate_elf(self.ELF, strict=True, **kw)
            self._assert_device_failed(rep, "validate_elf(%r)" % (kw,))

        for contract in (None, "tileir_pointwise_v1"):
            for waiver in (False, True):
                r = G.validate_template_policy_elf(
                    self.ELF, strict=True, waiver=waiver, contract=contract)
                self._assert_device_failed(
                    r, "policy contract=%r waiver=%r" % (contract, waiver))
        for contract in (G.MULTI_TMA_PASS_CONTRACT,
                         G.MULTI_TMA_PASS_V1_CONTRACT):
            r = G.validate_template_policy_elf(
                self.ELF, strict=True, waiver=False, contract=contract)
            self.assertFalse(r.ok, r.text())
            self.assertTrue(r.has_code("TEMPLATE_CONTRACT_UNKNOWN", "ERROR"),
                            r.text())

        for waiver in (False, True):
            r = G.validate_template_elf(self.ELF, contract=None,
                                        strict=True, waiver=waiver)
            self._assert_device_failed(r, "template None waiver=%r" % waiver)
            r2 = G.validate_template_elf(
                self.ELF, contract="tileir_pointwise_v1",
                strict=True, waiver=waiver)
            self._assert_device_failed(
                r2, "template tileir waiver=%r" % waiver)
        for contract in (G.MULTI_TMA_PASS_CONTRACT,
                         G.MULTI_TMA_PASS_V1_CONTRACT):
            r = G.validate_template_elf(
                self.ELF, contract=contract, strict=True, waiver=False)
            self.assertFalse(r.ok, r.text())
            self.assertTrue(r.has_code("ELF_DEVICE_FAIL_RECORDED", "ERROR",
                                       waived=False), r.text())
            self.assertTrue(r.has_code("TEMPLATE_CONTRACT_UNKNOWN", "ERROR"),
                            r.text())

        rw = G.validate_template_words(
            words, G.MULTI_TMA_PASS_CONTRACT, name=self.KERNEL,
            abi_raw=raw["abi"], info_raw=raw["info"], arg_raw=raw["arg"])
        self.assertFalse(rw.ok, rw.text())
        self.assertTrue(rw.has_code("TEMPLATE_CONTRACT_UNKNOWN", "ERROR"),
                        rw.text())

        # Forensic: the reviewed v2 artifact still satisfies its retired
        # structural checker, so word mutations below test real structure.
        rep = G.Report("memory", "template", True)
        G._multi_tma_pass_v2_check_kernel(
            self.KERNEL, words, raw, rep, require_meta=True)
        self.assertTrue(rep.ok, rep.text())
        self.assertEqual(rep.codes("ERROR"), {})

    def test_wrong_contract_is_rejected(self) -> None:
        r = G.validate_template_policy_elf(
            self.ELF, strict=True, waiver=False,
            contract="tileir_pointwise_v1")
        self.assertFalse(r.ok, "v2 accepted as tileir_pointwise_v1\n%s"
                         % r.text())
        self.assertTrue(r.has_code("ELF_DEVICE_FAIL_RECORDED", "ERROR",
                                   waived=False), r.text())
        r2 = G.validate_template_elf(
            self.ELF, contract="tileir_pointwise_v1", strict=True,
            waiver=False)
        self.assertFalse(r2.ok, "v2 template accepted as tileir\n%s"
                         % r2.text())
        self.assertTrue(r2.has_code("ELF_DEVICE_FAIL_RECORDED", "ERROR",
                                    waived=False), r2.text())
        r3 = G.validate_template_elf(
            P("artifacts", "xmnpu", "p2probes",
              "probe_ProbePackRowF32_f339c7137e.elf"),
            contract=G.MULTI_TMA_PASS_CONTRACT,
            strict=True, waiver=False)
        self.assertFalse(r3.ok, "v1 ELF accepted as multi_tma_pass_v2\n%s"
                         % r3.text())
        self.assertTrue(r3.has_code("ELF_DEVICE_FAIL_RECORDED", "ERROR",
                                    waived=False), r3.text())
        self.assertTrue(r3.has_code("TEMPLATE_CONTRACT_UNKNOWN", "ERROR"),
                        r3.text())

    def test_negative_word_mutations(self) -> None:
        raw, base = self._raw_words()
        cases: List[Tuple[str, List[int]]] = []

        w = list(base); w[82] = G.TILEIR_V1_SYNC7; w[83] = G.TILEIR_V1_SYNC3
        cases.append(("v1_pass0_sync7_sync3", w))
        w = list(base); w[84] = G.TILEIR_V1_SYNC7; w[85] = G.TILEIR_V1_SYNC3
        cases.append(("pass1_head_sync7_sync3", w))
        w = list(base); w[108] = G.TILEIR_V1_SYNC_CANON
        cases.append(("missing_final_sync7", w))
        w = list(base); w[109] = G.TILEIR_V1_SYNC7
        cases.append(("missing_final_sync3", w))
        w = list(base); w[72], w[83] = w[83], w[72]
        cases.append(("a20_before_a00", w))
        w = list(base); w[80] = G.MULTI_TMA_PASS_STORE
        cases.append(("duplicate_a20", w))
        w = list(base); w[92] = G._tileir_v1_movi_v(11, 0x600)
        cases.append(("base_1536", w))
        w = list(base); w[92] = G._tileir_v1_movi_v(11, 0x800)
        cases.append(("base_2048", w))
        w = list(base); w[93] = G._tileir_v1_add(9, 9, 11)
        cases.append(("base_modifies_v9", w))
        w = list(base)
        w[92] = G._tileir_v1_movi_v(11, 0)
        w[93] = G._tileir_v1_add(8, 8, 11)
        w[94] = G._tileir_v1_movi_v(11, 0)
        w[95] = G._tileir_v1_add(10, 10, 11)
        cases.append(("missing_1024_base", w))
        w = list(base)
        w[102] = G._tileir_v1_add(3, 13, 3)
        w[106] = G._tileir_v1_add(3, 14, 3)
        cases.append(("pass1_no_p6_p7_swap", w))
        w = list(base); w[159] = G.MULTI_TMA_PASS_LOAD
        cases.append(("pad_not_nop", w))
        w = list(base)
        w[72] = G._tp_word(0xA00, 0x00, 0x04108000, reg=1, b5l=1)
        cases.append(("a00_wrong_T", w))
        w = list(base)
        w[107] = G._tp_word(0xA20, 0x00, 0x04100000, reg=1, b5l=1)
        cases.append(("a20_wrong_T", w))
        w = list(base); w[76] = G._tp_word(0xC00, 0, 0)
        cases.append(("unknown_body_op", w))
        w = list(base); w[110] ^= 1
        cases.append(("suffix_word_mutated", w))
        w = list(base); w[113] ^= 1
        cases.append(("suffix_second_word_mutated", w))
        w = list(base); w[20] ^= 1
        cases.append(("prefix_word_mutated", w))
        w = list(base) + [G.TILEIR_V1_NOP] * 16
        cases.append(("extra_nop_words_176", w))
        w = base[:-6]
        cases.append(("truncated_154", w))
        w = base + base[84:110]
        w += [G.TILEIR_V1_NOP] * ((16 - len(w) % 16) % 16)
        cases.append(("three_passes", w))
        v1_path = P("artifacts", "xmnpu", "p2probes",
                    "probe_ProbePackRowF32_f339c7137e.elf")
        v1_raw = G._extract_kernel_raws(os.path.abspath(v1_path))[
            "ProbePackRowF32"]
        v1_text = v1_raw["text"]
        v1_n = len(v1_text) // 8
        v1_words = list(struct.unpack("<%dQ" % v1_n, v1_text[:v1_n * 8]))
        cases.append(("retired_v1_48word_layout", v1_words))

        for label, words in cases:
            with self.subTest(case=label):
                self._reject_words(label, words)

        # Metadata checks: mutated .k_abi / .k_info / .k_arg must be rejected.
        for key in ("abi", "info", "arg"):
            bad = dict(raw)
            blob = bytearray(raw[key]); blob[-1] ^= 1
            bad[key] = bytes(blob)
            with self.subTest(case="bad_" + key):
                self._reject_words("bad_" + key, base, raw=bad)

    def test_plan_and_cli_rejected(self) -> None:
        for kw in (dict(waiver=True), dict(waiver=False),
                   dict(waiver=True, template_policy=True),
                   dict(waiver=False, template_policy=True)):
            r = G.validate_plan(self.PLAN, strict=True, **kw)
            self.assertFalse(r.ok, "pl1 v2 plan accepted with %r\n%s"
                             % (kw, r.text()))
            self.assertTrue(r.has_code("PLAN_PL1_DEVICE_FAILED", "ERROR"),
                            "%r missing PLAN_PL1_DEVICE_FAILED\n%s"
                            % (kw, r.text()))
            self.assertTrue(r.has_code("ELF_DEVICE_FAIL_RECORDED", "ERROR",
                                       waived=False), r.text())

        elf_root = os.path.dirname(self.ELF)
        for kw in (dict(waiver=False, template_policy=True),
                   dict(waiver=True, template_policy=True),
                   dict(waiver=True, template_policy=False)):
            r = G.validate_plan(self._plan(), strict=True, waiver=kw["waiver"],
                                template_policy=kw["template_policy"],
                                elf_root=elf_root)
            self.assertFalse(r.ok, "fresh v2 plan accepted with %r\n%s"
                             % (kw, r.text()))
            self.assertTrue(r.has_code("ELF_DEVICE_FAIL_RECORDED", "ERROR",
                                       waived=False), r.text())
            self.assertTrue(r.has_code("PLAN_PL1_DEVICE_FAILED", "ERROR"),
                            r.text())
            other = {f.code for f in r.errors
                     if f.code.startswith("PLAN_PL1")
                     and f.code != "PLAN_PL1_DEVICE_FAILED"}
            self.assertEqual(other, set(),
                             "retired plan contract still runs: %r" % other)

        for argv in (
                ["plan", self.PLAN, "--template-policy", "--summary"],
                ["plan", self.PLAN, "--template-policy", "--no-waiver",
                 "--summary"],
                ["plan", self.PLAN, "--no-waiver", "--summary"],
                ["elf", self.ELF, "--no-waiver", "--template-policy",
                 "--summary"],
                ["elf", self.ELF, "--template-policy", "--summary"],
                ["template", self.ELF, "--no-waiver", "--summary"],
                ["template", self.ELF, "--contract", "tileir_pointwise_v1",
                 "--no-waiver", "--summary"]):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = G.main(argv)
            self.assertEqual(rc, 1, "%s\n%s" % (argv, buf.getvalue()))
            self.assertIn("FAIL", buf.getvalue(), argv)
        from contextlib import redirect_stderr
        for contract in (G.MULTI_TMA_PASS_V2_CONTRACT,
                         G.MULTI_TMA_PASS_V1_CONTRACT):
            err = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err):
                with self.assertRaises(SystemExit) as cm:
                    G.main(["template", self.ELF, "--contract", contract,
                            "--no-waiver", "--summary"])
            self.assertEqual(cm.exception.code, 2, err.getvalue())
            self.assertIn(contract, err.getvalue())

    def test_preflight_never_releases_v2(self) -> None:
        import xmnpu_preflight as PF
        for allow_waiver in (False, True):
            for template_policy in (True, False):
                res = PF.preflight([self.PLAN], allow_waiver=allow_waiver,
                                   template_policy=template_policy)
                self.assertFalse(
                    res.ok,
                    "preflight released v2 plan (allow_waiver=%r, "
                    "template_policy=%r)\n%s"
                    % (allow_waiver, template_policy, res.text()))
                codes = {e["code"] for e in res.errors}
                self.assertIn("PLAN_PL1_DEVICE_FAILED", codes)
                self.assertIn("ELF_DEVICE_FAIL_RECORDED", codes)
        res = PF.preflight([self.ELF], allow_waiver=True,
                           template_policy=True)
        self.assertFalse(res.ok, res.text())
        self.assertIn("ELF_DEVICE_FAIL_RECORDED",
                      {e["code"] for e in res.errors})
        res = PF.preflight([self._plan()], allow_waiver=True,
                           template_policy=True)
        self.assertFalse(res.ok, "preflight released fresh v2 plan\n%s"
                         % res.text())
        self.assertIn("ELF_DEVICE_FAIL_RECORDED",
                      {e["code"] for e in res.errors})


class TestTmaLoopV1Policy(_TmpMixin, unittest.TestCase):
    """task-92 follow-up: P-L2a tma_loop_v1 probe frozen fail-closed.

    The registered 3bc935fe… ELF (49 logical / 64 aligned words, two fixed
    stock d4c/06 body markers at idx28/44) plus plan 1630b95a… was run once
    on device 2026-12-22 12:15: the runner was healthy (rc0, StreamSync=0,
    DeviceSync=0, 1.241 ms, boot_id 26dedf3e unchanged, uptime +0.35 s, no
    reboot) but c was 4096 zero bytes (sha ad7facb2…), expected sha
    26df46c0….  Both digests are now in DEVICE_FAILED_* and the tma_loop_v1
    template contract is retired; constants/checkers stay only as forensic
    references.  The earlier ..._9f5e68adb1.elf probe is historical and was
    never registered.
    """

    ELF = P("artifacts", "xmnpu", "p2tmaloop",
            "probe_ProbeTmaLoopF32_3bc935fea2.elf")
    OLD_ELF = P("artifacts", "xmnpu", "p2tmaloop",
                "probe_ProbeTmaLoopF32_9f5e68adb1.elf")
    PLAN = P("artifacts", "xmnpu", "p2tmaloop", "pl2a_tmaloop.xkg")
    KERNEL = "ProbeTmaLoopF32"
    SHA = "3bc935fea2056d05cdfce92e67db812aa572fcf470f0c3276a093ed4b80500f6"
    PLAN_SHA = (
        "1630b95a39172dd33333b6029f25c405c43a994679fe6068dd3e500e61ddf5da")
    TMA_A = "512,2,1:512,2,1,1:512,1,1,1"
    ARGS = [
        "arg=tma:a:3:0:%s" % TMA_A,
        "arg=tma:c:3:1:%s" % TMA_A,
        "arg=u64:2",
    ]

    def _raw_words(self) -> Tuple[Dict[str, Any], List[int]]:
        raws = G._extract_kernel_raws(os.path.abspath(self.ELF))
        raw = raws[self.KERNEL]
        text = raw["text"]
        n = len(text) // 8
        return raw, list(struct.unpack("<%dQ" % n, text[:n * 8]))

    def _check_words(self, words: List[int],
                     raw: Optional[Dict[str, Any]] = None,
                     kernel: str = KERNEL) -> "G.Report":
        if raw is None:
            raw, _ = self._raw_words()
        rep = G.Report(self.KERNEL, "template", True)
        G._tma_loop_v1_check_kernel(kernel, words, raw, rep,
                                    require_meta=True)
        return rep

    def _reject_words(self, label: str, words: List[int],
                      raw: Optional[Dict[str, Any]] = None) -> None:
        rep = self._check_words(words, raw)
        self.assertFalse(rep.ok, "%s unexpectedly passed\n%s"
                         % (label, rep.text()))
        errs = [f.code for f in rep.findings if f.severity == "ERROR"]
        self.assertTrue(any(c.startswith("TEMPLATE_") for c in errs),
                        "%s missing TEMPLATE_* error: %s" % (label, errs))

    def _plan(self, *, bufs: Optional[List[Tuple[str, int, str]]] = None,
              args: Optional[List[str]] = None,
              extra: Optional[str] = None,
              elf: Optional[str] = None) -> str:
        if bufs is None:
            bufs = [("a", 4096, "zero"), ("c", 4096, "zero")]
        if args is None:
            args = list(self.ARGS)
        if extra is None or extra == "None":
            extra = "block=512 dispatch=1 traversal=0 shared=0x20000"
        if elf is None:
            elf = os.path.basename(self.ELF)
        lines = ["buf %s %d %s" % b for b in bufs]
        lines.append("node n0 %s %s %s %s"
                     % (elf, self.KERNEL, " ".join(args), extra))
        return self.tmpfile("tmaloop.plan",
                            ("\n".join(lines) + "\n").encode())

    def _elf_root(self) -> str:
        return os.path.dirname(self.ELF)

    def _plan_codes(self, *, bufs=None, args=None, extra=None,
                    elf=None, waiver: bool = False) -> "G.Report":
        return G.validate_plan(
            self._plan(bufs=bufs, args=args, extra=extra, elf=elf),
            strict=True, waiver=waiver, template_policy=True,
            elf_root=self._elf_root())

    def test_frozen_state_and_registry_removed(self) -> None:
        self.assertEqual(G._sha256_file(self.ELF), self.SHA)
        self.assertEqual(G._sha256_file(self.PLAN), self.PLAN_SHA)
        self.assertEqual(G.TMA_LOOP_V1_SHA256, self.SHA)
        self.assertEqual(G.TMA_LOOP_V1_PLAN_SHA256, self.PLAN_SHA)
        self.assertEqual(G.TMA_LOOP_V1_CONTRACT, "tma_loop_v1")
        self.assertEqual(G.TMA_LOOP_V1_LOGICAL_WORDS, 49)
        self.assertEqual(G.TMA_LOOP_V1_WORDS, 64)
        self.assertEqual(G.TMA_LOOP_V1_MARKER_IDX, (28, 44))
        # Frozen as recorded device failures (2026-12-22 12:15; notes §9.36).
        self.assertIn(self.SHA, G.DEVICE_FAILED_ELF_SHA256)
        self.assertIn(self.PLAN_SHA, G.DEVICE_FAILED_PLAN_SHA256)
        # No template policy / reviewed / baseline enrollment survives.
        self.assertNotIn(self.SHA, G.TEMPLATE_ELF_CONTRACTS)
        self.assertNotIn(self.SHA, G.REVIEWED_P1_ELF_SHA256)
        self.assertNotIn(self.SHA, G.BASELINE_ELF_SHA256)
        self.assertNotIn("tma_loop_v1", G.TEMPLATE_CONTRACTS)
        self.assertNotIn("tma_loop_v1",
                         set(G.TEMPLATE_ELF_CONTRACTS.values()))
        self.assertNotIn(self.PLAN_SHA, G.BASELINE_PLAN_SHA256)
        # Historical 9f5e68ad probe is untouched: never registered, not frozen.
        old_sha = G._sha256_file(self.OLD_ELF)
        self.assertNotIn(old_sha, G.TEMPLATE_ELF_CONTRACTS)
        self.assertNotIn(old_sha, G.REVIEWED_P1_ELF_SHA256)
        self.assertNotIn(old_sha, G.DEVICE_FAILED_ELF_SHA256)

    def test_elf_fail_closed_all_modes(self) -> None:
        for waiver in (False, True):
            for tp in (False, True):
                r = G.validate_elf(self.ELF, strict=True, waiver=waiver,
                                   template_policy=tp)
                self.assertFalse(
                    r.ok, "released frozen ELF (waiver=%r template_policy=%r)"
                    "\n%s" % (waiver, tp, r.text()))
                self.assertTrue(r.has_code("ELF_DEVICE_FAIL_RECORDED",
                                           "ERROR", waived=False), r.text())
        for waiver in (False, True):
            for contract in (None, "tileir_pointwise_v1",
                             G.TILEIR_V1_ROWPARAM_CONTRACT):
                r = G.validate_template_policy_elf(
                    self.ELF, strict=True, waiver=waiver, contract=contract)
                self.assertFalse(
                    r.ok, "template-policy released frozen ELF (%r, waiver=%r)"
                    "\n%s" % (contract, waiver, r.text()))
                self.assertTrue(r.has_code("ELF_DEVICE_FAIL_RECORDED",
                                           "ERROR", waived=False), r.text())
                r = G.validate_template_elf(
                    self.ELF, contract=contract, strict=True, waiver=waiver)
                self.assertFalse(
                    r.ok, "template-elf released frozen ELF (%r, waiver=%r)"
                    "\n%s" % (contract, waiver, r.text()))
                self.assertTrue(r.has_code("ELF_DEVICE_FAIL_RECORDED",
                                           "ERROR", waived=False), r.text())
        # The retired contract name is unknown, never reactivated.
        r = G.validate_template_policy_elf(self.ELF, contract="tma_loop_v1",
                                           strict=True, waiver=False)
        self.assertFalse(r.ok, r.text())
        self.assertTrue(r.has_code("TEMPLATE_CONTRACT_UNKNOWN", "ERROR",
                                   waived=False), r.text())
        r = G.validate_template_elf(self.ELF, contract="tma_loop_v1",
                                    strict=True, waiver=False)
        self.assertFalse(r.ok, r.text())
        self.assertTrue(r.has_code("TEMPLATE_CONTRACT_UNKNOWN", "ERROR",
                                   waived=False), r.text())
        raw, words = self._raw_words()
        r = G.validate_template_words(words, "tma_loop_v1", name=self.KERNEL,
                                      abi_raw=raw["abi"],
                                      info_raw=raw["info"],
                                      arg_raw=raw["arg"])
        self.assertFalse(r.ok)
        self.assertTrue(r.has_code("TEMPLATE_CONTRACT_UNKNOWN", "ERROR",
                                   waived=False), r.text())

    def test_old_probe_stays_historical(self) -> None:
        r = G.validate_elf(self.OLD_ELF, strict=True, waiver=False)
        self.assertFalse(r.ok)
        self.assertNotIn("ELF_DEVICE_FAIL_RECORDED", r.codes("ERROR"))
        self.assertIn("ISA_SYNC_UNVERIFIED", r.codes("ERROR"))
        r = G.validate_template_elf(self.OLD_ELF, contract="tma_loop_v1",
                                    strict=True, waiver=False)
        self.assertFalse(r.ok)
        self.assertTrue(r.has_code("TEMPLATE_CONTRACT_UNKNOWN", "ERROR",
                                   waived=False), r.text())
        from contextlib import redirect_stderr
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            with self.assertRaises(SystemExit) as cm:
                G.main(["template", self.OLD_ELF, "--contract",
                        "tma_loop_v1", "--no-waiver", "--summary"])
        self.assertEqual(cm.exception.code, 2, err.getvalue())
        self.assertIn("tma_loop_v1", err.getvalue())

    def test_forensic_checker_positive(self) -> None:
        # Constants/checker stay valid forensic references for the frozen ELF.
        raw, base = self._raw_words()
        rep = self._check_words(base)
        self.assertTrue(rep.ok, rep.text())
        self.assertEqual([f for f in rep.findings if f.severity == "ERROR"],
                         [])

    def test_negative_word_mutations(self) -> None:
        raw, base = self._raw_words()
        cases: List[Tuple[str, List[int]]] = []

        w = list(base); w[28] = G.TEMPLATE_NOP_WORD
        cases.append(("missing_pre_a00_marker", w))
        w = list(base); w[44] = G.TEMPLATE_NOP_WORD
        cases.append(("missing_post_sync3_marker", w))
        w = list(base); w[27] = G.TMA_LOOP_V1_MARKER_WORD
        cases.append(("extra_marker_before_a00", w))
        w = list(base); w[29] = G.TMA_LOOP_V1_MARKER_WORD
        cases.append(("marker_in_place_of_a00", w))
        w = list(base); w[45] = G.TMA_LOOP_V1_MARKER_WORD
        cases.append(("marker_at_epilogue", w))
        w = list(base); w[44] = 0xD4C00F0600000001
        cases.append(("noncanonical_marker_form", w))
        w = list(base); w[15] = 0xD44F7F020000001C
        cases.append(("early_exit_targets_old_epilogue", w))
        w = list(base); w[41] = 0xD4CFAF02000FFFF3
        cases.append(("back_edge_target_28", w))
        w = list(base); w[42], w[43] = w[43], w[42]
        cases.append(("sync3_before_sync7", w))
        w = list(base); w[30] = G.TMA_LOOP_V1_STORE_READY
        cases.append(("load_wait_b5l1", w))
        w = list(base); w[32] = G.TMA_LOOP_V1_LOAD_WAIT
        cases.append(("store_sync_b5l4", w))
        w = list(base); w[31] = G._tp_word(0xF00, 0x00, 0)
        cases.append(("f00_forbidden", w))
        w = list(base); w[40] = G._tp_word(0xD02, 0x06, 0)
        cases.append(("d02_06_forbidden", w))
        w = list(base); w[31] = G._tp_word(0xD54, 0x00, 0)
        cases.append(("d54_forbidden", w))
        w = list(base); w[30] = G.TMA_LOOP_V1_STORE_WORD
        cases.append(("extra_a20_multi_pass", w))
        w = list(base); w[31] = G.TMA_LOOP_V1_DESCRIPTORS[0]
        cases.append(("extra_descriptor_word", w))
        w = list(base); w[36] = 0x60204F140000C104
        w[35] = G.TMA_LOOP_V1_LOAD_WORD
        cases.append(("two_a00_loads", w))
        w = list(base)[:48]
        cases.append(("truncated_word_count", w))
        w = list(base); w[50] = G.TMA_LOOP_V1_LOAD_WORD
        cases.append(("nop_pad_corrupted", w))
        for label, w in cases:
            self._reject_words(label, w)

        # Metadata / kernel binding tampering via direct checker.
        bad = dict(raw)
        bad["arg"] = raw["arg"][:-1] + bytes([raw["arg"][-1] ^ 1])
        self._reject_words("metadata_arg_tamper", base, raw=bad)
        rep = self._check_words(base, kernel="OtherKernel")
        self.assertFalse(rep.ok)
        self.assertTrue(rep.has_code("TEMPLATE_NAME", "ERROR"), rep.text())

    def test_plan_and_cli_fail_closed(self) -> None:
        for waiver in (False, True):
            for tp in (False, True):
                r = G.validate_plan(self.PLAN, strict=True, waiver=waiver,
                                    template_policy=tp,
                                    elf_root=self._elf_root())
                self.assertFalse(
                    r.ok, "released frozen plan (waiver=%r template_policy=%r)"
                    "\n%s" % (waiver, tp, r.text()))
                self.assertTrue(r.has_code("PLAN_PL1_DEVICE_FAILED", "ERROR",
                                           waived=False), r.text())
                self.assertTrue(r.has_code("ELF_DEVICE_FAIL_RECORDED", "ERROR",
                                           waived=False), r.text())
                # A fresh plan referencing the frozen ELF is also rejected and
                # the retired tma_loop plan contract hook no longer runs.
                r2 = G.validate_plan(self._plan(), strict=True,
                                     waiver=waiver, template_policy=tp,
                                     elf_root=self._elf_root())
                self.assertFalse(r2.ok, r2.text())
                self.assertTrue(r2.has_code("PLAN_PL1_DEVICE_FAILED", "ERROR",
                                            waived=False), r2.text())
                self.assertTrue(r2.has_code("ELF_DEVICE_FAIL_RECORDED", "ERROR",
                                            waived=False), r2.text())
                self.assertFalse(any(f.code.startswith("PLAN_TMA_LOOP_")
                                     for f in r2.findings), r2.text())
        for argv in (
                ["plan", self.PLAN, "--template-policy", "--summary"],
                ["plan", self.PLAN, "--template-policy", "--no-waiver",
                 "--summary"],
                ["plan", self.PLAN, "--no-waiver", "--summary"],
                ["elf", self.ELF, "--no-waiver", "--template-policy",
                 "--summary"],
                ["elf", self.ELF, "--template-policy", "--summary"],
                ["template", self.ELF, "--no-waiver", "--summary"],
                ["template", self.ELF, "--contract", "tileir_pointwise_v1",
                 "--no-waiver", "--summary"]):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = G.main(argv)
            self.assertEqual(rc, 1, "%s\n%s" % (argv, buf.getvalue()))
            self.assertIn("FAIL", buf.getvalue(), argv)

    def test_preflight_never_releases_tma_loop(self) -> None:
        import xmnpu_preflight as PF
        for allow_waiver in (False, True):
            for template_policy in (False, True):
                for target, extra_code in (
                        (self.PLAN, "PLAN_PL1_DEVICE_FAILED"),
                        (self.ELF, None),
                        (self._plan(), "PLAN_PL1_DEVICE_FAILED")):
                    res = PF.preflight([target], allow_waiver=allow_waiver,
                                       template_policy=template_policy)
                    self.assertFalse(
                        res.ok, "preflight released %s (allow_waiver=%r, "
                        "template_policy=%r)\n%s"
                        % (target, allow_waiver, template_policy, res.text()))
                    codes = {e["code"] for e in res.errors}
                    self.assertIn("ELF_DEVICE_FAIL_RECORDED", codes)
                    if extra_code is not None:
                        self.assertIn(extra_code, codes)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(PF.main([self.PLAN, "--allow-waiver",
                                      "--template-policy", "--summary"]), 1)
            self.assertEqual(PF.main([self.ELF, "--allow-waiver",
                                      "--template-policy", "--summary"]), 1)


class TestTmaLoopV2APolicy(_TmpMixin, unittest.TestCase):
    """task-93 P-L2a v2a probe tma_loop_v2a: exact-SHA enrollment + policy.

    ELF 3c46ba06… (96 words = 89 logical + 7 NOP pad, kernel
    ProbeTmaLoopV2F32, stock unary A/C setup + counted loop) and the
    corrected plan cbfbe116… (count=2, P3=[512,2,1,1]; old plan 3cc7c0dd…
    with P3=[512,1,1,1] withdrawn before any device run) are registered for
    offline structural review only.

    **FROZEN 2026-12-22 15:53**: the single lead-approved device run FAILED
    (runner rc=0/StreamSync=0/DeviceSync=0, device healthy; c buffer 4096 B
    all zero sha ad7facb2… = zero[4096], expected 26df46c0…; notes §9.38).
    Both ELF and plan are recorded device failures: they are rejected
    fail-closed via ELF_DEVICE_FAIL_RECORDED / PLAN_PL1_DEVICE_FAILED, are
    NOT in REVIEWED_P1_ELF_SHA256 / TEMPLATE_ELF_CONTRACTS / TEMPLATE_CONTRACTS,
    and must never be re-enrolled.  The structural checker is kept only as
    a forensic reference and is exercised directly by the negative-word
    tests (stock sync variants were policy-only findings before the RUN).
    """

    ELF = P("artifacts", "xmnpu", "p2tmaloop_v2",
            "probe_ProbeTmaLoopV2F32_3c46ba0604.elf")
    PLAN = P("artifacts", "xmnpu", "p2tmaloop_v2", "pl2a_tmaloop_v2.xkg")
    OTHER_ELF = P("artifacts", "xmnpu", "kernels", "tile_pointwise_f32.elf")
    KERNEL = "ProbeTmaLoopV2F32"
    SHA = "3c46ba060427d2ebeee44f8611b449e55668f7cd5e821c25a3aada52a25a49fb"
    PLAN_SHA = (
        "cbfbe116d4230036995bf8abe9a3e0860639563616c228e08fed5f31510887e6")
    TMA_A = "512,2,1:512,2,1,1:512,2,1,1"
    ARGS = [
        "arg=tma:a:3:0:%s" % TMA_A,
        "arg=tma:c:3:1:%s" % TMA_A,
        "arg=u64:2",
    ]

    def _raw_words(self) -> Tuple[Dict[str, Any], List[int]]:
        raws = G._extract_kernel_raws(os.path.abspath(self.ELF))
        raw = raws[self.KERNEL]
        text = raw["text"]
        n = len(text) // 8
        return raw, list(struct.unpack("<%dQ" % n, text[:n * 8]))

    def _check_words(self, words: List[int],
                     raw: Optional[Dict[str, Any]] = None,
                     kernel: str = KERNEL) -> "G.Report":
        if raw is None:
            raw, _ = self._raw_words()
        rep = G.Report(self.KERNEL, "template", True)
        G._tma_loop_v2a_check_kernel(kernel, words, raw, rep,
                                     require_meta=True)
        return rep

    def _reject_words(self, label: str, words: List[int],
                      raw: Optional[Dict[str, Any]] = None) -> None:
        rep = self._check_words(words, raw)
        self.assertFalse(rep.ok, "%s unexpectedly passed\n%s"
                         % (label, rep.text()))
        errs = [f.code for f in rep.findings if f.severity == "ERROR"]
        self.assertTrue(any(c.startswith("TEMPLATE_") for c in errs),
                        "%s missing TEMPLATE_* error: %s" % (label, errs))

    def _plan(self, *, bufs: Optional[List[Tuple[str, int, str]]] = None,
              args: Optional[List[str]] = None,
              extra: Optional[str] = None,
              elf: Optional[str] = None,
              name: str = "tmaloop_v2a.plan") -> str:
        if bufs is None:
            bufs = [("a", 4096, "zero"), ("c", 4096, "zero")]
        if args is None:
            args = list(self.ARGS)
        if extra is None or extra == "None":
            extra = "block=512 dispatch=1 traversal=0 shared=0x20000"
        if elf is None:
            elf = os.path.basename(self.ELF)
        lines = ["buf %s %d %s" % b for b in bufs]
        lines.append("node n0 %s %s %s %s"
                     % (elf, self.KERNEL, " ".join(args), extra))
        return self.tmpfile(name, ("\n".join(lines) + "\n").encode())

    def _elf_root(self) -> str:
        return os.path.dirname(self.ELF)

    def test_registered_state(self) -> None:
        self.assertEqual(G._sha256_file(self.ELF), self.SHA)
        self.assertEqual(G._sha256_file(self.PLAN), self.PLAN_SHA)
        self.assertEqual(G.TMA_LOOP_V2A_SHA256, self.SHA)
        self.assertEqual(G.TMA_LOOP_V2A_PLAN_SHA256, self.PLAN_SHA)
        self.assertEqual(G.TMA_LOOP_V2A_CONTRACT, "tma_loop_v2a")
        self.assertEqual(G.TMA_LOOP_V2A_KERNEL, "ProbeTmaLoopV2F32")
        self.assertEqual(G.TMA_LOOP_V2A_LOGICAL_WORDS, 89)
        self.assertEqual(G.TMA_LOOP_V2A_WORDS, 96)
        self.assertEqual(G.TMA_LOOP_V2A_MARKER_IDX, (41, 63))
        self.assertIn(self.SHA, G.DEVICE_FAILED_ELF_SHA256)
        self.assertIn(self.PLAN_SHA, G.DEVICE_FAILED_PLAN_SHA256)
        self.assertNotIn(self.SHA, G.REVIEWED_P1_ELF_SHA256)
        self.assertIsNone(G.TEMPLATE_ELF_CONTRACTS.get(self.SHA))
        self.assertNotIn("tma_loop_v2a", G.TEMPLATE_CONTRACTS)
        for code in ("PLAN_TMA_LOOP_V2A_ARGS", "PLAN_TMA_LOOP_V2A_TMA",
                     "PLAN_TMA_LOOP_V2A_COUNT", "PLAN_TMA_LOOP_V2A_BUFFER",
                     "PLAN_TMA_LOOP_V2A_LAUNCH", "PLAN_TMA_LOOP_V2A_SHA",
                     "PLAN_WITHDRAWN"):
            self.assertIn(code, G.NONWAIVABLE_CODES)
        self.assertIn(
            "3cc7c0dde8c280faf5b2f7bcaf983b61bf1277f78fcbb0bd84491f5514a085eb",
            G.WITHDRAWN_PLAN_SHA256)
        self.assertNotIn(self.PLAN_SHA, G.WITHDRAWN_PLAN_SHA256)
        self.assertNotIn(self.SHA, G.DEVICE_FAILED_PLAN_SHA256)
        self.assertNotIn(self.PLAN_SHA, G.DEVICE_FAILED_ELF_SHA256)

    def test_elf_fail_closed_all_modes(self) -> None:
        for waiver in (False, True):
            for tp in (False, True):
                r = G.validate_elf(self.ELF, strict=True, waiver=waiver,
                                   template_policy=tp)
                self.assertFalse(
                    r.ok, "device-FAILED v2a ELF released (waiver=%r "
                    "template_policy=%r)\n%s" % (waiver, tp, r.text()))
                codes = set(r.codes("ERROR"))
                self.assertIn("ELF_DEVICE_FAIL_RECORDED", codes, r.text())
                self.assertTrue(
                    r.has_code("ELF_DEVICE_FAIL_RECORDED", "ERROR",
                               waived=False), r.text())
                self.assertIn("ISA_SYNC_UNVERIFIED", codes, r.text())
                self.assertIn("ISA_CTRL_UNVERIFIED", codes, r.text())
                self.assertFalse(any(f.waived for f in r.findings), r.text())
                self.assertFalse(
                    any(f.code.startswith("TEMPLATE_") for f in r.findings),
                    r.text())
        for waiver in (False, True):
            for contract in (None, "tma_loop_v2a"):
                for fn in (G.validate_template_policy_elf,
                           G.validate_template_elf):
                    r = fn(self.ELF, strict=True, waiver=waiver,
                           contract=contract)
                    self.assertFalse(
                        r.ok, "%s released device-FAILED v2a ELF "
                        "(contract=%r waiver=%r)\n%s"
                        % (fn.__name__, contract, waiver, r.text()))
                    self.assertFalse(any(f.waived for f in r.findings),
                                     r.text())
                    if contract == "tma_loop_v2a":
                        # Retired contract name -> unknown, no structural pass.
                        self.assertTrue(
                            r.has_code("TEMPLATE_CONTRACT_UNKNOWN", "ERROR",
                                       waived=False), r.text())
                    else:
                        self.assertTrue(
                            r.has_code("ELF_DEVICE_FAIL_RECORDED", "ERROR",
                                       waived=False), r.text())
        raw, words = self._raw_words()
        r = G.validate_template_words(words, "tma_loop_v2a",
                                      name=self.KERNEL,
                                      abi_raw=raw["abi"],
                                      info_raw=raw["info"],
                                      arg_raw=raw["arg"])
        self.assertFalse(r.ok, r.text())
        self.assertTrue(r.has_code("TEMPLATE_CONTRACT_UNKNOWN", "ERROR",
                                   waived=False), r.text())

    def test_forensic_checker_and_negative_words(self) -> None:
        raw, base = self._raw_words()
        rep = self._check_words(base)
        self.assertTrue(rep.ok, rep.text())
        self.assertEqual([f for f in rep.findings
                          if f.severity == "ERROR"], [])
        cases: List[Tuple[str, List[int]]] = []
        w = list(base); w[20] ^= 1
        cases.append(("stock_A_setup_mutated", w))
        w = list(base); w[84] ^= 1
        cases.append(("stock_C_setup_mutated", w))
        w = list(base); w[41] = G.TEMPLATE_NOP_WORD
        cases.append(("missing_pre_a00_marker", w))
        w = list(base); w[63] = G.TEMPLATE_NOP_WORD
        cases.append(("missing_post_sync3_marker", w))
        w = list(base); w[42] = G.TMA_LOOP_V2A_MARKER_WORD
        cases.append(("extra_marker_in_loop", w))
        w = list(base); w[15] = 0xD44F7F0200000040
        cases.append(("early_exit_target_changed", w))
        w = list(base); w[60] = 0xD4CFAF02000FFFF5
        cases.append(("back_edge_target_changed", w))
        w = list(base); w[52] = G._tp_word(0xF00, 0x00, 0)
        cases.append(("f00_in_loop", w))
        w = list(base); w[52] = G._tp_word(0xF10, 0x010, 0x1000)
        cases.append(("f10_in_loop", w))
        w = list(base); w[52] = G._tp_word(0xD02, 0x06, 0)
        cases.append(("d02_06_forbidden", w))
        w = list(base); w[52] = G._tp_word(0xD54, 0x00, 0)
        cases.append(("d54_forbidden", w))
        w = list(base); w[51] = G.TMA_LOOP_V2A_LOAD_WORD
        cases.append(("extra_a00_load", w))
        w = list(base); w[54] = G.TMA_LOOP_V2A_STORE_WORD
        cases.append(("extra_a20_store", w))
        w = list(base); w[52] = G._tp_word(0xD60, 0x01, 0, reg=0, b5l=1)
        cases.append(("b5l1_sync_in_loop", w))
        w = list(base); w[51] = G.TMA_LOOP_V2A_STORE_WAIT
        cases.append(("load_wait_low0x7000", w))
        w = list(base); w[54] = G.TMA_LOOP_V2A_LOAD_WAIT
        cases.append(("store_wait_low0", w))
        w = list(base); w[61], w[62] = w[62], w[61]
        cases.append(("sync3_before_sync7", w))
        w = list(base); w[90] = G.TMA_LOOP_V2A_LOAD_WORD
        cases.append(("nop_pad_corrupted", w))
        cases.append(("truncated_pre_pad", list(base)[:88]))
        cases.append(("truncated_pad", list(base)[:95]))
        cases.append(("extra_word", list(base) + [G.TEMPLATE_NOP_WORD]))
        for label, w in cases:
            self._reject_words(label, w)
        bad = dict(raw)
        bad["arg"] = raw["arg"][:-1] + bytes([raw["arg"][-1] ^ 1])
        self._reject_words("metadata_arg_tamper", base, raw=bad)
        rep = self._check_words(base, kernel="OtherKernel")
        self.assertFalse(rep.ok)
        self.assertTrue(rep.has_code("TEMPLATE_NAME", "ERROR"), rep.text())

    def test_plan_fail_closed_all_modes(self) -> None:
        for waiver in (False, True):
            for tp in (False, True):
                r = G.validate_plan(self.PLAN, strict=True, waiver=waiver,
                                    template_policy=tp,
                                    elf_root=self._elf_root())
                self.assertFalse(
                    r.ok, "device-FAILED v2a plan released (waiver=%r "
                    "template_policy=%r)\n%s" % (waiver, tp, r.text()))
                self.assertTrue(
                    r.has_code("PLAN_PL1_DEVICE_FAILED", "ERROR",
                               waived=False), r.text())
                self.assertTrue(
                    r.has_code("ELF_DEVICE_FAIL_RECORDED", "ERROR",
                               waived=False), r.text())
                self.assertFalse(any(f.waived for f in r.findings), r.text())
                self.assertFalse(
                    any(c.startswith("PLAN_TMA_LOOP_V2A_")
                        for c in r.codes("ERROR")), r.text())
                r2 = G.validate_plan(
                    self._plan(), strict=True, waiver=waiver,
                    template_policy=tp, elf_root=self._elf_root())
                # A synthetic plan is not the pinned corrected artifact: it
                # gets both the forensic SHA finding and the node-level
                # device-failed ELF rejection, never a pass.
                self.assertFalse(r2.ok, r2.text())
                self.assertTrue(
                    r2.has_code("PLAN_TMA_LOOP_V2A_SHA", "ERROR",
                                waived=False), r2.text())
                self.assertTrue(
                    r2.has_code("PLAN_PL1_DEVICE_FAILED", "ERROR",
                                waived=False), r2.text())
                self.assertFalse(any(f.waived for f in r2.findings), r2.text())
                self.assertFalse(
                    any(c in r2.codes("ERROR") for c in
                        ("PLAN_TMA_LOOP_V2A_ARGS", "PLAN_TMA_LOOP_V2A_TMA",
                         "PLAN_TMA_LOOP_V2A_COUNT",
                         "PLAN_TMA_LOOP_V2A_BUFFER",
                         "PLAN_TMA_LOOP_V2A_LAUNCH")), r2.text())

    def test_plan_negative_rejections(self) -> None:
        def bad(label: str, code: str, **kw: Any) -> None:
            r = G.validate_plan(
                self._plan(**kw), strict=True, waiver=True,
                template_policy=True, elf_root=self._elf_root())
            self.assertFalse(r.ok, "%s unexpectedly passed\n%s"
                             % (label, r.text()))
            self.assertTrue(r.has_code(code, "ERROR", waived=False),
                            "%s missing %s: %s" % (label, code, r.text()))

        A = self.ARGS[0]
        C = self.ARGS[1]
        U = self.ARGS[2]
        bad("missing_u64_count", "PLAN_TMA_LOOP_V2A_ARGS", args=[A, C])
        bad("extra_arg", "PLAN_TMA_LOOP_V2A_ARGS",
            args=[A, C, U, "arg=u32:0"])
        bad("tma_A_gid_wrong", "PLAN_TMA_LOOP_V2A_TMA",
            args=["arg=tma:a:3:1:%s" % self.TMA_A, C, U])
        bad("tma_box_1024", "PLAN_TMA_LOOP_V2A_TMA",
            args=["arg=tma:a:3:0:512,2,1:512,2,1,1:1024,1,1,1", C, U])
        bad("tma_p3_height_1_old_geometry", "PLAN_TMA_LOOP_V2A_TMA",
            args=["arg=tma:a:3:0:512,2,1:512,2,1,1:512,1,1,1", C, U])
        bad("tma_p3_rows_mismatch", "PLAN_TMA_LOOP_V2A_TMA",
            args=["arg=tma:a:3:0:512,2,1:512,2,1,1:512,3,1,1", C, U])
        bad("tma_rows_9", "PLAN_TMA_LOOP_V2A_TMA",
            args=["arg=tma:a:3:0:512,9,1:512,9,1,1:512,1,1,1", C,
                  "arg=u64:9"])
        bad("tma_p1_p2_row_mismatch", "PLAN_TMA_LOOP_V2A_TMA",
            args=["arg=tma:a:3:0:512,2,1:512,3,1,1:512,1,1,1", C, U])
        bad("u32_count_not_u64", "PLAN_TMA_LOOP_V2A_COUNT",
            args=[A, C, "arg=u32:2"])
        bad("count_mismatch_with_tma", "PLAN_TMA_LOOP_V2A_COUNT",
            args=[A, C, "arg=u64:3"])
        bad("same_buffer_for_A_C", "PLAN_TMA_LOOP_V2A_BUFFER",
            bufs=[("a", 4096, "zero")],
            args=["arg=tma:a:3:0:%s" % self.TMA_A,
                  "arg=tma:a:3:1:%s" % self.TMA_A, U])
        bad("buffer_too_small", "PLAN_TMA_LOOP_V2A_BUFFER",
            bufs=[("a", 2048, "zero"), ("c", 4096, "zero")])
        bad("block_256", "PLAN_TMA_LOOP_V2A_LAUNCH",
            extra="block=256 dispatch=1 traversal=0 shared=0x20000")
        bad("dispatch_2", "PLAN_TMA_LOOP_V2A_LAUNCH",
            extra="block=512 dispatch=2 traversal=0 shared=0x20000")
        bad("traversal_1", "PLAN_TMA_LOOP_V2A_LAUNCH",
            extra="block=512 dispatch=1 traversal=1 shared=0x20000")
        bad("shared_0x10000", "PLAN_TMA_LOOP_V2A_LAUNCH",
            extra="block=512 dispatch=1 traversal=0 shared=0x10000")
        # Unpinned synthetic plan: rejected fail-closed, never treated as the
        # registered v2a plan.
        r = G.validate_plan(self._plan(name="unpinned.plan"), strict=True,
                            waiver=True, template_policy=True,
                            elf_root=self._elf_root())
        self.assertFalse(r.ok, r.text())
        self.assertTrue(r.has_code("PLAN_TMA_LOOP_V2A_SHA", "ERROR",
                                   waived=False), r.text())

    def test_sha_binding_and_template_rejection(self) -> None:
        # Explicit retired tma_loop_v2a contract on another ELF is unknown.
        for fn in (G.validate_template_policy_elf, G.validate_template_elf):
            r = fn(self.OTHER_ELF, contract="tma_loop_v2a", strict=True,
                   waiver=False)
            self.assertFalse(r.ok, "%s released non-v2a ELF\n%s"
                             % (fn.__name__, r.text()))
            self.assertTrue(r.has_code("TEMPLATE_CONTRACT_UNKNOWN", "ERROR",
                                       waived=False), r.text())
        # Tampered v2a copy: digest changes -> base policy findings are no
        # longer licensed by the SHA enrollment and explicit contract rejects.
        raw, _words = self._raw_words()
        data = open(self.ELF, "rb").read()
        pos = data.find(raw["text"])
        self.assertGreater(pos, 0)
        tampered_bytes = bytearray(data)
        tampered_bytes[pos + len(raw["text"]) - 1] ^= 1
        tampered_bytes = bytes(tampered_bytes)
        self.assertNotEqual(hashlib.sha256(tampered_bytes).hexdigest(),
                            self.SHA)
        tp = self.tmpfile("tampered_v2a.elf", tampered_bytes)
        r = G.validate_elf(tp, strict=True, waiver=True, template_policy=True)
        self.assertFalse(r.ok, r.text())
        self.assertTrue(r.codes("ERROR"), r.text())
        self.assertFalse(any(f.waived for f in r.findings), r.text())
        r = G.validate_template_policy_elf(tp, contract="tma_loop_v2a",
                                           strict=True, waiver=False)
        self.assertFalse(r.ok, r.text())
        self.assertTrue(r.has_code("TEMPLATE_CONTRACT_UNKNOWN", "ERROR",
                                   waived=False), r.text())
        r = G.validate_template_elf(tp, contract="tma_loop_v2a",
                                    strict=True, waiver=False)
        self.assertFalse(r.ok, r.text())
        self.assertTrue(r.has_code("TEMPLATE_CONTRACT_UNKNOWN", "ERROR",
                                   waived=False), r.text())
        # A plan referencing the tampered ELF cannot borrow the v2a hook.
        plan = self._plan(elf=os.path.basename(tp),
                          name="tampered.plan")
        r = G.validate_plan(plan, strict=True, waiver=True,
                            template_policy=True,
                            elf_root=os.path.dirname(tp))
        self.assertFalse(r.ok, r.text())
        self.assertTrue(r.has_code("ISA_UNKNOWN_OP", "ERROR", waived=False),
                        r.text())
        self.assertFalse(any(f.waived for f in r.findings), r.text())
        self.assertFalse(any(c.startswith("PLAN_TMA_LOOP_V2A_")
                             for c in r.codes("ERROR")), r.text())

    def test_cli_and_preflight(self) -> None:
        cases_bad = (
            ["plan", self.PLAN, "--json"],
            ["plan", self.PLAN, "--template-policy", "--summary"],
            ["plan", self.PLAN, "--no-waiver", "--template-policy",
             "--summary"],
            ["plan", self.PLAN, "--no-waiver", "--summary"],
            ["elf", self.ELF, "--template-policy", "--summary"],
            ["elf", self.ELF, "--no-waiver", "--template-policy",
             "--summary"],
            ["elf", self.ELF, "--no-waiver", "--summary"],
            ["template", self.ELF, "--no-waiver", "--summary"],
        )
        for argv in cases_bad:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = G.main(argv)
            self.assertEqual(rc, 1, "%s\n%s" % (argv, buf.getvalue()))
        # Retired tma_loop_v1 / tma_loop_v2a contract names are no longer
        # argparse choices.
        from contextlib import redirect_stderr
        for contract in ("tma_loop_v1", "tma_loop_v2a"):
            err = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err):
                with self.assertRaises(SystemExit) as cm:
                    G.main(["template", self.ELF, "--contract", contract])
            self.assertEqual(cm.exception.code, 2, err.getvalue())
        # Preflight: neither allow_waiver nor template_policy releases the
        # device-FAILED v2a artifacts.
        import xmnpu_preflight as PF
        for aw, tp in ((False, False), (True, False), (False, True),
                       (True, True)):
            res = PF.preflight([self.PLAN], allow_waiver=aw,
                               template_policy=tp, elf_root=self._elf_root())
            self.assertFalse(res.ok,
                             "preflight released FAILED plan (aw=%r tp=%r)\n%s"
                             % (aw, tp, res.text()))
            self.assertIn("PLAN_PL1_DEVICE_FAILED", res.codes("ERROR"))
            self.assertIn("ELF_DEVICE_FAIL_RECORDED", res.codes("ERROR"))
            self.assertEqual(res.counts()["waived"], 0)
            res_e = PF.preflight([self.ELF], allow_waiver=aw,
                                 template_policy=tp,
                                 elf_root=self._elf_root())
            self.assertFalse(res_e.ok,
                             "preflight released FAILED ELF (aw=%r tp=%r)\n%s"
                             % (aw, tp, res_e.text()))
            self.assertIn("ELF_DEVICE_FAIL_RECORDED", res_e.codes("ERROR"))
            self.assertEqual(res_e.counts()["waived"], 0)
        bad = self._plan(args=[self.ARGS[0], self.ARGS[1],
                               "arg=u64:3"], name="bad_count.plan")
        res = PF.preflight([bad], allow_waiver=True, template_policy=True,
                           elf_root=self._elf_root())
        self.assertFalse(res.ok, res.text())
        self.assertIn("PLAN_TMA_LOOP_V2A_COUNT", res.codes("ERROR"))
        self.assertIn("PLAN_PL1_DEVICE_FAILED", res.codes("ERROR"))
        self.assertGreaterEqual(res.counts()["errors"], 1)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(PF.main([self.PLAN, "--allow-waiver",
                                      "--template-policy", "--summary",
                                      "--elf-root", self._elf_root()]), 1)
            self.assertEqual(PF.main([bad, "--allow-waiver",
                                      "--template-policy", "--summary",
                                      "--elf-root", self._elf_root()]), 1)


class TestTmaLoopV3APolicy(_TmpMixin, unittest.TestCase):
    """task-105 P-L2a v3a probe tma_loop_v3a: device-FAILED and frozen.

    ELF 7d922e37… (96 words, kernel ProbeTmaLoopV3F32) and plan 1355c70c…
    ran once on 2026-12-22 21:50: control stock unaryABSFloat PASS, candidate
    FAILED (runner rc=8, LaunchGraphAsync=0 then StreamSync=14 /
    DeviceSync=14 12.070 ms, no output; device healthy).  Both digests are
    hard device-failure rejections; structural/plan checkers stay forensic
    only (notes §9.44, notes/xmnpu-p2-tmaloop-v3-audit.md).
    """

    ELF = P("artifacts", "xmnpu", "p2tmaloop_v3",
            "probe_ProbeTmaLoopV3F32_7d922e373c.elf")
    PLAN = P("artifacts", "xmnpu", "p2tmaloop_v3", "pl2a_tmaloop_v3.xkg")
    OTHER_ELF = P("artifacts", "xmnpu", "p2tmaloop_v3",
                  "control_unaryABSFloat.elf")
    KERNEL = "ProbeTmaLoopV3F32"
    SHA = "7d922e373c318bdf05399d9911188f26605c76cfd63dd5acd846740b8e7b14ff"
    PLAN_SHA = (
        "1355c70ce0bf8815dab7cd6f1e6f3d9bfa72efc6c5fd87bd933a1a1b0ba4f3ad")
    TMA_A = "512,2,1:512,2,1,1:512,2,1,1"
    ARGS = [
        "arg=tma:a:3:0:%s" % TMA_A,
        "arg=tma:c:3:1:%s" % TMA_A,
        "arg=u64:2",
    ]

    def _raw_words(self) -> Tuple[Dict[str, Any], List[int]]:
        raws = G._extract_kernel_raws(os.path.abspath(self.ELF))
        raw = raws[self.KERNEL]
        text = raw["text"]
        n = len(text) // 8
        return raw, list(struct.unpack("<%dQ" % n, text[:n * 8]))

    def _check_words(self, words: List[int],
                     raw: Optional[Dict[str, Any]] = None,
                     kernel: str = KERNEL) -> "G.Report":
        if raw is None:
            raw, _ = self._raw_words()
        rep = G.Report(self.KERNEL, "template", True)
        G._tma_loop_v3a_check_kernel(kernel, words, raw, rep,
                                     require_meta=True)
        return rep

    def _reject_words(self, label: str, words: List[int],
                      raw: Optional[Dict[str, Any]] = None) -> None:
        rep = self._check_words(words, raw)
        self.assertFalse(rep.ok, "%s unexpectedly passed\n%s"
                         % (label, rep.text()))
        errs = [f.code for f in rep.findings if f.severity == "ERROR"]
        self.assertTrue(any(c.startswith("TEMPLATE_") for c in errs),
                        "%s missing TEMPLATE_* error: %s" % (label, errs))

    def _plan(self, *, bufs: Optional[List[Tuple[str, int, str]]] = None,
              args: Optional[List[str]] = None,
              extra: Optional[str] = None,
              elf: Optional[str] = None,
              name: str = "tmaloop_v3a.plan") -> str:
        if bufs is None:
            bufs = [("a", 4096, "zero"), ("c", 4096, "zero")]
        if args is None:
            args = list(self.ARGS)
        if extra is None or extra == "None":
            extra = "block=512 dispatch=1 traversal=0 shared=0x20000"
        if elf is None:
            elf = os.path.basename(self.ELF)
        lines = ["buf %s %d %s" % b for b in bufs]
        lines.append("node n0 %s %s %s %s"
                     % (elf, self.KERNEL, " ".join(args), extra))
        return self.tmpfile(name, ("\n".join(lines) + "\n").encode())

    def _elf_root(self) -> str:
        return os.path.dirname(self.ELF)

    def test_registered_state(self) -> None:
        self.assertEqual(G._sha256_file(self.ELF), self.SHA)
        self.assertEqual(G._sha256_file(self.PLAN), self.PLAN_SHA)
        self.assertEqual(G.TMA_LOOP_V3A_SHA256, self.SHA)
        self.assertEqual(G.TMA_LOOP_V3A_PLAN_SHA256, self.PLAN_SHA)
        self.assertEqual(G.TMA_LOOP_V3A_CONTRACT, "tma_loop_v3a")
        self.assertEqual(G.TMA_LOOP_V3A_KERNEL, "ProbeTmaLoopV3F32")
        self.assertEqual(G.TMA_LOOP_V3A_LOGICAL_WORDS, 82)
        self.assertEqual(G.TMA_LOOP_V3A_WORDS, 96)
        self.assertEqual(G.TMA_LOOP_V3A_MARKER_IDX, (34, 56))
        self.assertEqual(G.TMA_LOOP_V3A_LOOP_HEAD, 43)
        self.assertEqual(G.TMA_LOOP_V3A_LOOP_END, 53)
        # Frozen after the single 2026-12-22 21:50 device FAIL.
        self.assertIn(self.SHA, G.DEVICE_FAILED_ELF_SHA256)
        self.assertIn(self.PLAN_SHA, G.DEVICE_FAILED_PLAN_SHA256)
        self.assertIn("21:50", G.DEVICE_FAILED_ELF_SHA256[self.SHA])
        self.assertIn("rc=8", G.DEVICE_FAILED_ELF_SHA256[self.SHA])
        self.assertIn("21:50", G.DEVICE_FAILED_PLAN_SHA256[self.PLAN_SHA])
        self.assertNotIn(self.SHA, G.REVIEWED_P1_ELF_SHA256)
        self.assertNotIn(self.SHA, G.TEMPLATE_ELF_CONTRACTS)
        self.assertNotIn("tma_loop_v3a", G.TEMPLATE_CONTRACTS)
        self.assertNotIn(self.PLAN_SHA, G.WITHDRAWN_PLAN_SHA256)
        self.assertNotIn(self.SHA, G.DEVICE_FAILED_PLAN_SHA256)
        self.assertNotIn(self.PLAN_SHA, G.DEVICE_FAILED_ELF_SHA256)
        for code in ("PLAN_TMA_LOOP_V3A_ARGS", "PLAN_TMA_LOOP_V3A_TMA",
                     "PLAN_TMA_LOOP_V3A_COUNT", "PLAN_TMA_LOOP_V3A_BUFFER",
                     "PLAN_TMA_LOOP_V3A_LAUNCH", "PLAN_TMA_LOOP_V3A_SHA"):
            self.assertIn(code, G.NONWAIVABLE_CODES)

    def test_elf_fail_closed_all_modes(self) -> None:
        for waiver in (False, True):
            for tp in (False, True):
                r = G.validate_elf(self.ELF, strict=True, waiver=waiver,
                                   template_policy=tp)
                self.assertFalse(
                    r.ok, "device-FAILED v3a ELF released (waiver=%r "
                    "template_policy=%r)\n%s" % (waiver, tp, r.text()))
                codes = set(r.codes("ERROR"))
                self.assertIn("ELF_DEVICE_FAIL_RECORDED", codes, r.text())
                self.assertTrue(
                    r.has_code("ELF_DEVICE_FAIL_RECORDED", "ERROR",
                               waived=False), r.text())
                self.assertIn("ISA_SYNC_UNVERIFIED", codes, r.text())
                self.assertIn("ISA_CTRL_UNVERIFIED", codes, r.text())
                self.assertFalse(any(f.waived for f in r.findings), r.text())
                self.assertFalse(
                    any(f.code.startswith("TEMPLATE_") for f in r.findings),
                    r.text())
        for waiver in (False, True):
            for contract in (None, "tma_loop_v3a"):
                for fn in (G.validate_template_policy_elf,
                           G.validate_template_elf):
                    r = fn(self.ELF, strict=True, waiver=waiver,
                           contract=contract)
                    self.assertFalse(
                        r.ok, "%s released device-FAILED v3a ELF "
                        "(contract=%r waiver=%r)\n%s"
                        % (fn.__name__, contract, waiver, r.text()))
                    self.assertFalse(any(f.waived for f in r.findings),
                                     r.text())
                    if contract == "tma_loop_v3a":
                        self.assertTrue(
                            r.has_code("TEMPLATE_CONTRACT_UNKNOWN", "ERROR",
                                       waived=False), r.text())
                    else:
                        self.assertTrue(
                            r.has_code("ELF_DEVICE_FAIL_RECORDED", "ERROR",
                                       waived=False), r.text())
        raw, words = self._raw_words()
        r = G.validate_template_words(words, "tma_loop_v3a",
                                      name=self.KERNEL,
                                      abi_raw=raw["abi"],
                                      info_raw=raw["info"],
                                      arg_raw=raw["arg"])
        self.assertFalse(r.ok, r.text())
        self.assertTrue(r.has_code("TEMPLATE_CONTRACT_UNKNOWN", "ERROR",
                                   waived=False), r.text())

    def test_forensic_checker_and_negative_words(self) -> None:
        raw, base = self._raw_words()
        rep = self._check_words(base)
        self.assertTrue(rep.ok, rep.text())
        self.assertEqual([f for f in rep.findings
                          if f.severity == "ERROR"], [])
        cases: List[Tuple[str, List[int]]] = []
        w = list(base); w[3] ^= 1
        cases.append(("stock_prefix_mutated", w))
        w = list(base); w[8] = 0xD44F7F0200000017
        cases.append(("count_word_replaced_by_early_exit", w))
        w = list(base); w[20] ^= 1
        cases.append(("stock_A_setup_mutated", w))
        w = list(base); w[70] ^= 1
        cases.append(("stock_C_setup_mutated", w))
        w = list(base); w[9] = 0xC000CF5000000803
        cases.append(("A_descriptor_slot_changed", w))
        w = list(base); w[57] = 0xC000CF5000000801
        cases.append(("C_descriptor_slot_changed", w))
        w = list(base); w[34] = G.TEMPLATE_NOP_WORD
        cases.append(("missing_pre_a00_marker", w))
        w = list(base); w[56] = G.TEMPLATE_NOP_WORD
        cases.append(("missing_post_sync3_marker", w))
        w = list(base); w[45] = G.TMA_LOOP_V3A_MARKER_WORD
        cases.append(("extra_marker_in_loop", w))
        w = list(base); w[45] = 0xD44F7F0200000017
        cases.append(("early_exit_branch_in_loop", w))
        w = list(base); w[53] = 0xD4CFAF02000FFFF5
        cases.append(("back_edge_target_changed", w))
        w = list(base); w[45] = G._tp_word(0xF00, 0x00, 0)
        cases.append(("f00_in_loop", w))
        w = list(base); w[45] = G._tp_word(0xF10, 0x010, 0x1000)
        cases.append(("f10_in_loop", w))
        w = list(base); w[52] = G._tp_word(0xD02, 0x06, 0)
        cases.append(("d02_06_forbidden", w))
        w = list(base); w[52] = G._tp_word(0xD54, 0x00, 0)
        cases.append(("d54_forbidden", w))
        w = list(base); w[48] = G.TMA_LOOP_V3A_LOAD_WORD
        cases.append(("extra_a00_load_multi_pass", w))
        w = list(base); w[49] = G.TMA_LOOP_V3A_STORE_WORD
        cases.append(("extra_a20_store_multi_pass", w))
        w = list(base); w[45] = G._tp_word(0xD60, 0x01, 0, reg=0, b5l=1)
        cases.append(("b5l1_sync_in_loop", w))
        w = list(base); w[44] = G._tp_word(0xD60, 0x01, 0, reg=0, b5l=4)
        cases.append(("load_wait_low0", w))
        w = list(base); w[46] = G._tp_word(0xA20, 0x00, 0x04104000, reg=1,
                                           b5l=0)
        cases.append(("a20_same_window_as_a00", w))
        w = list(base); w[43] = G._tp_word(0xA00, 0x00, 0x04105000, reg=1,
                                           b5l=0)
        cases.append(("a00_T5_store_window", w))
        w = list(base); w[54], w[55] = w[55], w[54]
        cases.append(("sync3_before_sync7", w))
        w = list(base); w[56] = 0xD4C00F0600000001
        cases.append(("post_marker_payload_changed", w))
        w = list(base); w[90] = G.TMA_LOOP_V3A_LOAD_WORD
        cases.append(("nop_pad_corrupted", w))
        cases.append(("truncated_pad", list(base)[:95]))
        cases.append(("extra_word", list(base) + [G.TEMPLATE_NOP_WORD]))
        cases.append(("short_logical", list(base)[:81]))
        for label, w in cases:
            self._reject_words(label, w)
        bad = dict(raw)
        bad["arg"] = raw["arg"][:-1] + bytes([raw["arg"][-1] ^ 1])
        self._reject_words("metadata_arg_tamper", base, raw=bad)
        bad = dict(raw)
        bad["abi"] = raw["abi"][:-1] + bytes([raw["abi"][-1] ^ 1])
        self._reject_words("metadata_abi_tamper", base, raw=bad)
        rep = self._check_words(base, kernel="OtherKernel")
        self.assertFalse(rep.ok)
        self.assertTrue(rep.has_code("TEMPLATE_NAME", "ERROR"), rep.text())

    def test_plan_fail_closed_all_modes(self) -> None:
        for waiver in (False, True):
            for tp in (False, True):
                r = G.validate_plan(self.PLAN, strict=True, waiver=waiver,
                                    template_policy=tp,
                                    elf_root=self._elf_root())
                self.assertFalse(
                    r.ok, "device-FAILED v3a plan released (waiver=%r "
                    "template_policy=%r)\n%s" % (waiver, tp, r.text()))
                self.assertTrue(
                    r.has_code("PLAN_PL1_DEVICE_FAILED", "ERROR",
                               waived=False), r.text())
                self.assertTrue(
                    r.has_code("ELF_DEVICE_FAIL_RECORDED", "ERROR",
                               waived=False), r.text())
                self.assertFalse(any(f.waived for f in r.findings), r.text())
                self.assertFalse(
                    any(c.startswith("PLAN_TMA_LOOP_V3A_")
                        for c in r.codes("ERROR")), r.text())
                r2 = G.validate_plan(
                    self._plan(), strict=True, waiver=waiver,
                    template_policy=tp, elf_root=self._elf_root())
                # A synthetic plan is not the pinned artifact: it gets the
                # forensic SHA finding plus the node-level device-failed ELF
                # rejection, never a pass.
                self.assertFalse(r2.ok, r2.text())
                self.assertTrue(
                    r2.has_code("PLAN_TMA_LOOP_V3A_SHA", "ERROR",
                                waived=False), r2.text())
                self.assertTrue(
                    r2.has_code("PLAN_PL1_DEVICE_FAILED", "ERROR",
                                waived=False), r2.text())
                self.assertFalse(any(f.waived for f in r2.findings), r2.text())
                self.assertFalse(
                    any(c in r2.codes("ERROR") for c in
                        ("PLAN_TMA_LOOP_V3A_ARGS", "PLAN_TMA_LOOP_V3A_TMA",
                         "PLAN_TMA_LOOP_V3A_COUNT",
                         "PLAN_TMA_LOOP_V3A_BUFFER",
                         "PLAN_TMA_LOOP_V3A_LAUNCH")), r2.text())

        def bad(label: str, code: str, **kw: Any) -> None:
            r = G.validate_plan(
                self._plan(**kw), strict=True, waiver=True,
                template_policy=True, elf_root=self._elf_root())
            self.assertFalse(r.ok, "%s unexpectedly passed\n%s"
                             % (label, r.text()))
            self.assertTrue(r.has_code(code, "ERROR", waived=False),
                            "%s missing %s: %s" % (label, code, r.text()))
            self.assertTrue(r.has_code("PLAN_PL1_DEVICE_FAILED", "ERROR",
                                       waived=False), r.text())
            self.assertFalse(any(f.waived for f in r.findings), r.text())

        A, C, U = self.ARGS
        bad("missing_u64_count", "PLAN_TMA_LOOP_V3A_ARGS", args=[A, C])
        bad("extra_arg", "PLAN_TMA_LOOP_V3A_ARGS",
            args=[A, C, U, "arg=u32:0"])
        bad("tma_A_gid_wrong", "PLAN_TMA_LOOP_V3A_TMA",
            args=["arg=tma:a:3:1:%s" % self.TMA_A, C, U])
        bad("tma_C_gid_wrong", "PLAN_TMA_LOOP_V3A_TMA",
            args=[A, "arg=tma:c:3:0:%s" % self.TMA_A, U])
        bad("tma_fmt_not_f32", "PLAN_TMA_LOOP_V3A_TMA",
            args=["arg=tma:a:2:0:%s" % self.TMA_A, C, U])
        bad("tma_box_1024", "PLAN_TMA_LOOP_V3A_TMA",
            args=["arg=tma:a:3:0:512,2,1:512,2,1,1:1024,1,1,1", C, U])
        bad("tma_p3_height_1_old_geometry", "PLAN_TMA_LOOP_V3A_TMA",
            args=["arg=tma:a:3:0:512,2,1:512,2,1,1:512,1,1,1", C, U])
        bad("tma_p3_rows_3", "PLAN_TMA_LOOP_V3A_TMA",
            args=["arg=tma:a:3:0:512,2,1:512,2,1,1:512,3,1,1", C, U])
        bad("tma_p1_rows_3_count_fixed", "PLAN_TMA_LOOP_V3A_TMA",
            args=["arg=tma:a:3:0:512,3,1:512,3,1,1:512,3,1,1", C, U])
        bad("tma_p2_rows_3", "PLAN_TMA_LOOP_V3A_TMA",
            args=["arg=tma:a:3:0:512,2,1:512,3,1,1:512,2,1,1", C, U])
        bad("u32_count_not_u64", "PLAN_TMA_LOOP_V3A_COUNT",
            args=[A, C, "arg=u32:2"])
        bad("count_mismatch_with_tma", "PLAN_TMA_LOOP_V3A_COUNT",
            args=[A, C, "arg=u64:3"])
        bad("same_buffer_for_A_C", "PLAN_TMA_LOOP_V3A_BUFFER",
            bufs=[("a", 4096, "zero")],
            args=["arg=tma:a:3:0:%s" % self.TMA_A,
                  "arg=tma:a:3:1:%s" % self.TMA_A, U])
        bad("buffer_too_small", "PLAN_TMA_LOOP_V3A_BUFFER",
            bufs=[("a", 2048, "zero"), ("c", 4096, "zero")])
        bad("buffer_undeclared", "PLAN_TMA_LOOP_V3A_BUFFER",
            bufs=[("a", 4096, "zero")])
        bad("block_256", "PLAN_TMA_LOOP_V3A_LAUNCH",
            extra="block=256 dispatch=1 traversal=0 shared=0x20000")
        bad("dispatch_2", "PLAN_TMA_LOOP_V3A_LAUNCH",
            extra="block=512 dispatch=2 traversal=0 shared=0x20000")
        bad("traversal_1", "PLAN_TMA_LOOP_V3A_LAUNCH",
            extra="block=512 dispatch=1 traversal=1 shared=0x20000")
        bad("shared_0x10000", "PLAN_TMA_LOOP_V3A_LAUNCH",
            extra="block=512 dispatch=1 traversal=0 shared=0x10000")

    def test_sha_binding_and_template_rejection(self) -> None:
        # Retired tma_loop_v3a contract name is unknown on any ELF.
        for fn in (G.validate_template_policy_elf, G.validate_template_elf):
            r = fn(self.OTHER_ELF, contract="tma_loop_v3a", strict=True,
                   waiver=False)
            self.assertFalse(r.ok, "%s released non-v3a ELF\n%s"
                             % (fn.__name__, r.text()))
            self.assertTrue(r.has_code("TEMPLATE_CONTRACT_UNKNOWN", "ERROR",
                                       waived=False), r.text())
        # Tampered v3a copy: digest changes -> no enrollment and no contract.
        raw, _words = self._raw_words()
        data = open(self.ELF, "rb").read()
        pos = data.find(raw["text"])
        self.assertGreater(pos, 0)
        tampered = bytearray(data)
        tampered[pos + len(raw["text"]) - 1] ^= 1
        tampered = bytes(tampered)
        self.assertNotEqual(hashlib.sha256(tampered).hexdigest(), self.SHA)
        tp = self.tmpfile("tampered_v3a.elf", tampered)
        r = G.validate_elf(tp, strict=True, waiver=True, template_policy=True)
        self.assertFalse(r.ok, r.text())
        self.assertTrue(r.codes("ERROR"), r.text())
        self.assertFalse(any(f.waived for f in r.findings), r.text())
        for fn in (G.validate_template_policy_elf, G.validate_template_elf):
            r = fn(tp, contract="tma_loop_v3a", strict=True, waiver=False)
            self.assertFalse(r.ok, r.text())
            self.assertTrue(r.has_code("TEMPLATE_CONTRACT_UNKNOWN", "ERROR",
                                       waived=False), r.text())
            r = fn(tp, contract=None, strict=True, waiver=True)
            self.assertFalse(r.ok, r.text())
            self.assertFalse(any(f.waived for f in r.findings), r.text())
        # A plan referencing the tampered ELF cannot borrow the v3a hook.
        plan = self._plan(elf=os.path.basename(tp), name="tampered3a.plan")
        r = G.validate_plan(plan, strict=True, waiver=True,
                            template_policy=True,
                            elf_root=os.path.dirname(tp))
        self.assertFalse(r.ok, r.text())
        self.assertFalse(any(f.waived for f in r.findings), r.text())
        self.assertFalse(any(c.startswith("PLAN_TMA_LOOP_V3A_")
                             for c in r.codes("ERROR")), r.text())

    def test_cli_and_preflight(self) -> None:
        cases_bad = (
            ["plan", self.PLAN, "--json"],
            ["plan", self.PLAN, "--template-policy", "--summary"],
            ["plan", self.PLAN, "--no-waiver", "--template-policy",
             "--summary"],
            ["plan", self.PLAN, "--no-waiver", "--summary"],
            ["elf", self.ELF, "--summary"],
            ["elf", self.ELF, "--template-policy", "--summary"],
            ["elf", self.ELF, "--no-waiver", "--template-policy",
             "--summary"],
            ["elf", self.ELF, "--no-waiver", "--summary"],
            ["template", self.ELF, "--no-waiver", "--summary"],
        )
        for argv in cases_bad:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = G.main(argv)
            self.assertEqual(rc, 1, "%s\n%s" % (argv, buf.getvalue()))
        # Retired tma_loop_v3a contract name is not an argparse choice.
        from contextlib import redirect_stderr
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            with self.assertRaises(SystemExit) as cm:
                G.main(["template", self.ELF, "--contract", "tma_loop_v3a"])
        self.assertEqual(cm.exception.code, 2, err.getvalue())
        # Preflight: neither allow_waiver nor template_policy releases the
        # device-FAILED v3a artifacts; the control ELF/plan remain usable.
        import xmnpu_preflight as PF
        for aw, tp in ((False, False), (True, False), (False, True),
                       (True, True)):
            res = PF.preflight([self.PLAN], allow_waiver=aw,
                               template_policy=tp, elf_root=self._elf_root())
            self.assertFalse(
                res.ok, "preflight released FAILED plan (aw=%r tp=%r)\n%s"
                % (aw, tp, res.text()))
            self.assertIn("PLAN_PL1_DEVICE_FAILED", res.codes("ERROR"))
            self.assertIn("ELF_DEVICE_FAIL_RECORDED", res.codes("ERROR"))
            self.assertEqual(res.counts()["waived"], 0)
            res_e = PF.preflight([self.ELF], allow_waiver=aw,
                                 template_policy=tp,
                                 elf_root=self._elf_root())
            self.assertFalse(
                res_e.ok, "preflight released FAILED ELF (aw=%r tp=%r)\n%s"
                % (aw, tp, res_e.text()))
            self.assertIn("ELF_DEVICE_FAIL_RECORDED", res_e.codes("ERROR"))
            self.assertEqual(res_e.counts()["waived"], 0)
        bad_count = self._plan(args=[self.ARGS[0], self.ARGS[1],
                                     "arg=u64:3"], name="bad_count3a.plan")
        res = PF.preflight([bad_count], allow_waiver=True,
                           template_policy=True, elf_root=self._elf_root())
        self.assertFalse(res.ok, res.text())
        self.assertIn("PLAN_TMA_LOOP_V3A_COUNT", res.codes("ERROR"))
        self.assertIn("PLAN_PL1_DEVICE_FAILED", res.codes("ERROR"))
        self.assertGreaterEqual(res.counts()["errors"], 1)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(PF.main([self.PLAN, "--allow-waiver",
                                      "--template-policy", "--summary",
                                      "--elf-root", self._elf_root()]), 1)
            self.assertEqual(PF.main([bad_count, "--allow-waiver",
                                      "--template-policy", "--summary",
                                      "--elf-root", self._elf_root()]), 1)


class TestGemmProbePolicy(_TmpMixin, unittest.TestCase):
    """task-105 item3: P-G1 gemm_probe_f32 (kc-elem task-103) — device-FAILED.

    ELF artifacts/xmnpu/p2gemm/probe_ProbeGemmOuterF32_9b1b771b76.elf:
    2560 B, 96 words (86 logical + 10 NOP), kernel ProbeGemmOuterF32,
    sha256 9b1b771b…; plans K=1/2/3 (463ccf1e… / 7749646a… / 29fbb9ae…).
    The approved single count=1 window FAILED on 2026-12-23 08:14 (runner
    rc=8, LaunchGraphAsync=0 then StreamSync=10/DeviceSync=10 3806.604 ms,
    no output; device healthy; K=2/3 never run but frozen with the same
    ELF).  ELF + all three plan digests are hard device-failure rejections;
    the exact-SHA contract is retired and its checkers stay forensic only
    (notes §9.45, notes/xmnpu-p2-gemm-audit.md).
    """

    ELF = P("artifacts", "xmnpu", "p2gemm",
            "probe_ProbeGemmOuterF32_9b1b771b76.elf")
    PLANS = {
        1: P("artifacts", "xmnpu", "p2gemm", "gemm_probe_count1.xkg"),
        2: P("artifacts", "xmnpu", "p2gemm", "gemm_probe_count2.xkg"),
        3: P("artifacts", "xmnpu", "p2gemm", "gemm_probe_count3.xkg"),
    }
    OTHER_ELF = P("artifacts", "xmnpu", "p2tmaloop_v3",
                  "control_unaryABSFloat.elf")
    KERNEL = "ProbeGemmOuterF32"
    SHA = "9b1b771b765ea42900939fb2643bb5b137de45b1f75827343ae8946af7f35e66"
    PLAN_SHAS = {
        1: "463ccf1e0cc8551f903a34517395b21604acb68c717266bd8bc5fd49af63957e",
        2: "7749646ab110916ba49db4c3dc8deb1a53119e464022c2dfb048bd1e26ca6bb0",
        3: "29fbb9aea52ea4c7ec17b4898907000740a6091f7821e5c20e116c3a2ea5f51a",
    }
    TMA_A = "512,4,1:512,4,1,1:512,4,1,1"
    TMA_C = "512,1,1:512,1,1,1:512,1,1,1"
    ARGS = [
        "arg=tma:inp:3:0:%s" % TMA_A,
        "arg=tma:out:3:1:%s" % TMA_C,
        "arg=u64:2",
    ]

    def _raw_words(self) -> Tuple[Dict[str, Any], List[int]]:
        raws = G._extract_kernel_raws(os.path.abspath(self.ELF))
        raw = raws[self.KERNEL]
        text = raw["text"]
        n = len(text) // 8
        return raw, list(struct.unpack("<%dQ" % n, text[:n * 8]))

    def _check_words(self, words: List[int],
                     raw: Optional[Dict[str, Any]] = None,
                     kernel: str = KERNEL) -> "G.Report":
        if raw is None:
            raw, _ = self._raw_words()
        rep = G.Report(self.KERNEL, "template", True)
        G._gemm_probe_check_kernel(kernel, words, raw, rep, require_meta=True)
        return rep

    def _reject_words(self, label: str, words: List[int],
                      raw: Optional[Dict[str, Any]] = None) -> None:
        rep = self._check_words(words, raw)
        self.assertFalse(rep.ok, "%s unexpectedly passed\n%s"
                         % (label, rep.text()))
        errs = [f.code for f in rep.findings if f.severity == "ERROR"]
        self.assertTrue(any(c.startswith("TEMPLATE_") for c in errs),
                        "%s missing TEMPLATE_* error: %s" % (label, errs))

    def _plan(self, *, bufs: Optional[List[Tuple[str, int, str]]] = None,
              args: Optional[List[str]] = None,
              extra: Optional[str] = None,
              elf: Optional[str] = None,
              name: str = "gemm_probe.plan") -> str:
        if bufs is None:
            bufs = [("inp", 8192, "zero"), ("out", 2048, "zero")]
        if args is None:
            args = list(self.ARGS)
        if extra is None or extra == "None":
            extra = "block=512 dispatch=1 traversal=0 shared=0x20000"
        if elf is None:
            elf = os.path.basename(self.ELF)
        lines = ["buf %s %d %s" % b for b in bufs]
        lines.append("node n0 %s %s %s %s"
                     % (elf, self.KERNEL, " ".join(args), extra))
        return self.tmpfile(name, ("\n".join(lines) + "\n").encode())

    def _elf_root(self) -> str:
        return os.path.dirname(self.ELF)

    def test_registered_state(self) -> None:
        self.assertEqual(G._sha256_file(self.ELF), self.SHA)
        self.assertEqual(os.path.getsize(self.ELF), 2560)
        self.assertEqual(G.GEMM_PROBE_SHA256, self.SHA)
        self.assertEqual(G.GEMM_PROBE_CONTRACT, "gemm_probe_f32")
        self.assertEqual(G.GEMM_PROBE_KERNEL, self.KERNEL)
        self.assertEqual(G.GEMM_PROBE_LOGICAL_WORDS, 86)
        self.assertEqual(G.GEMM_PROBE_WORDS, 96)
        self.assertEqual(G.GEMM_PROBE_PREFIX_WORDS, 9)
        self.assertEqual(G.GEMM_PROBE_MARKER_IDX, (34, 60))
        self.assertEqual(G.GEMM_PROBE_LOOP_HEAD, 45)
        self.assertEqual(G.GEMM_PROBE_LOOP_END, 55)
        self.assertEqual(G.GEMM_PROBE_EXIT_IDX, 85)
        self.assertEqual(G.GEMM_PROBE_PLAN_SHA256_BY_COUNT, self.PLAN_SHAS)
        self.assertEqual(G.GEMM_PROBE_PLAN_COUNT_BY_SHA256,
                         {v: k for k, v in self.PLAN_SHAS.items()})
        for k, plan in self.PLANS.items():
            self.assertEqual(G._sha256_file(plan), self.PLAN_SHAS[k])
        # Frozen after the single 2026-12-23 08:14 count=1 device FAIL.
        self.assertIn(self.SHA, G.DEVICE_FAILED_ELF_SHA256)
        self.assertIn("2026-12-23 08:14",
                      G.DEVICE_FAILED_ELF_SHA256[self.SHA])
        self.assertIn("rc=8", G.DEVICE_FAILED_ELF_SHA256[self.SHA])
        self.assertIn("2026-12-23 08:14",
                      G.DEVICE_FAILED_PLAN_SHA256[self.PLAN_SHAS[1]])
        for sha in self.PLAN_SHAS.values():
            self.assertIn(sha, G.DEVICE_FAILED_PLAN_SHA256)
            self.assertIn("Retired", G.DEVICE_FAILED_PLAN_SHA256[sha])
            self.assertNotIn(sha, G.WITHDRAWN_PLAN_SHA256)
        self.assertNotIn(self.SHA, G.REVIEWED_P1_ELF_SHA256)
        self.assertNotIn(self.SHA, G.TEMPLATE_ELF_CONTRACTS)
        self.assertNotIn("gemm_probe_f32", G.TEMPLATE_CONTRACTS)
        self.assertNotIn(self.PLAN_SHAS[1], G.DEVICE_FAILED_ELF_SHA256)
        for code in ("PLAN_GEMM_PROBE_ARGS", "PLAN_GEMM_PROBE_TMA",
                     "PLAN_GEMM_PROBE_COUNT", "PLAN_GEMM_PROBE_BUFFER",
                     "PLAN_GEMM_PROBE_LAUNCH", "PLAN_GEMM_PROBE_SHA"):
            self.assertIn(code, G.NONWAIVABLE_CODES)

    def test_elf_fail_closed_all_modes(self) -> None:
        raw, words = self._raw_words()
        # The forensic exact-word checker still accepts the frozen word list.
        rep = self._check_words(words)
        self.assertTrue(rep.ok, rep.text())
        self.assertEqual(rep.codes("ERROR"), {})
        for waiver in (False, True):
            for tp in (False, True):
                r = G.validate_elf(self.ELF, strict=True, waiver=waiver,
                                   template_policy=tp)
                self.assertFalse(
                    r.ok, "device-FAILED gemm ELF released (waiver=%r "
                    "template_policy=%r)\n%s" % (waiver, tp, r.text()))
                codes = set(r.codes("ERROR"))
                self.assertIn("ELF_DEVICE_FAIL_RECORDED", codes, r.text())
                self.assertTrue(
                    r.has_code("ELF_DEVICE_FAIL_RECORDED", "ERROR",
                               waived=False), r.text())
                self.assertIn("ISA_SYNC_UNVERIFIED", codes, r.text())
                self.assertIn("ISA_CTRL_UNVERIFIED", codes, r.text())
                self.assertFalse(any(f.waived for f in r.findings), r.text())
                self.assertFalse(
                    any(f.code.startswith("TEMPLATE_") for f in r.findings),
                    r.text())
        for waiver in (False, True):
            for contract in (None, "gemm_probe_f32"):
                for fn in (G.validate_template_policy_elf,
                           G.validate_template_elf):
                    r = fn(self.ELF, contract=contract, strict=True,
                           waiver=waiver)
                    self.assertFalse(
                        r.ok, "%s released device-FAILED gemm ELF "
                        "(contract=%r waiver=%r)\n%s"
                        % (fn.__name__, contract, waiver, r.text()))
                    self.assertFalse(any(f.waived for f in r.findings),
                                     r.text())
                    if contract == "gemm_probe_f32":
                        self.assertTrue(
                            r.has_code("TEMPLATE_CONTRACT_UNKNOWN", "ERROR",
                                       waived=False), r.text())
                    else:
                        self.assertTrue(
                            r.has_code("ELF_DEVICE_FAIL_RECORDED", "ERROR",
                                       waived=False), r.text())
        r = G.validate_template_words(
            words, "gemm_probe_f32", name=self.KERNEL,
            abi_raw=raw["abi"], info_raw=raw["info"], arg_raw=raw["arg"])
        self.assertFalse(r.ok, r.text())
        self.assertTrue(r.has_code("TEMPLATE_CONTRACT_UNKNOWN", "ERROR",
                                   waived=False), r.text())

    def test_negative_words(self) -> None:
        raw, base = self._raw_words()
        cases: List[Tuple[str, List[int]]] = []
        w = list(base); w[3] ^= 1
        cases.append(("stock_prefix_mutated", w))
        w = list(base); w[8] = 0xD44F7F0200000017
        cases.append(("count_word_replaced_by_stock_early_exit", w))
        w = list(base); w[20] ^= 1
        cases.append(("stock_A_setup_mutated", w))
        w = list(base); w[70] ^= 1
        cases.append(("stock_C_setup_mutated", w))
        w = list(base); w[9] = 0xC000CF5000000803
        cases.append(("A_descriptor_slot_changed", w))
        w = list(base); w[61] = 0xC000CF5000000801
        cases.append(("C_descriptor_slot_changed", w))
        w = list(base); w[34] = G.TEMPLATE_NOP_WORD
        cases.append(("missing_pre_init_marker", w))
        w = list(base); w[60] = G.TEMPLATE_NOP_WORD
        cases.append(("missing_post_sync3_marker", w))
        w = list(base); w[45] = G.GEMM_PROBE_MARKER_WORD
        cases.append(("marker_in_loop", w))
        w = list(base); w[45] = 0xD44F7F0200000017
        cases.append(("early_exit_branch_in_loop", w))
        w = list(base); w[40] = 0xD44F7F0200000017
        cases.append(("early_exit_branch_in_init", w))
        w = list(base); w[55] = 0xD4CFAF02000FFFF5
        cases.append(("back_edge_target_changed", w))
        w = list(base); w[45] = G._tp_word(0xF00, 0x00, 0)
        cases.append(("f00_in_loop", w))
        w = list(base); w[45] = G._tp_word(0xF10, 0x010, 0x1000)
        cases.append(("f10_in_loop", w))
        w = list(base); w[54] = G._tp_word(0xD02, 0x06, 0)
        cases.append(("d02_06_forbidden", w))
        w = list(base); w[54] = G._tp_word(0xD54, 0x00, 0)
        cases.append(("d54_forbidden", w))
        w = list(base); w[48] = G.TMA_LOOP_V3A_LOAD_WORD
        cases.append(("extra_a00_load_in_loop", w))
        w = list(base); w[49] = G.TMA_LOOP_V3A_STORE_WORD
        cases.append(("extra_a20_store_in_loop", w))
        w = list(base); w[47] = G._tp_word(0xD60, 0x01, 0, reg=0, b5l=1)
        cases.append(("b5l1_sync_in_loop", w))
        w = list(base); w[47] = G._tp_word(0xD60, 0x01, 0, reg=0, b5l=4)
        cases.append(("load_wait_low0_in_loop", w))
        w = list(base); w[57] = G._tp_word(0xD60, 0x01, 0, reg=0, b5l=4)
        cases.append(("load_wait_low0_post", w))
        w = list(base); w[56] = G._tp_word(0xA20, 0x00, 0x04104000, reg=1,
                                           b5l=0)
        cases.append(("post_a20_same_window_as_a00", w))
        w = list(base); w[45] = G._tp_word(0xA00, 0x00, 0x04105000, reg=2,
                                           b5l=0)
        cases.append(("loop_a00_T5_window", w))
        w = list(base); w[45] = G._tp_word(0xA00, 0x00, 0x04104000, reg=3,
                                           b5l=0)
        cases.append(("loop_a00_reg_changed", w))
        w = list(base); w[46] = G._tp_word(0xA00, 0x00, 0x04104000, reg=3,
                                           b5l=0)
        cases.append(("loop_a00_second_T4", w))
        w = list(base); w[47] = G._tp_word(0xD60, 0x00, 0, reg=0, b5l=4)
        cases.append(("loop_wait_b4_changed", w))
        w = list(base); w[48] = G._tp_word(0x602, 0x01, 0x31, reg=2, b5l=1)
        cases.append(("loop_mul_op_changed", w))
        w = list(base); w[49] = G._tp_word(0x602, 0x02, 0x31, reg=1, b5l=1)
        cases.append(("loop_add_op_changed", w))
        w = list(base); w[50] = G._tp_word(0x602, 0x03, 0x61, reg=4, b5l=1)
        cases.append(("loop_int_add_changed", w))
        w = list(base); w[52] = 0xD200CF0000000006
        cases.append(("count_step_imm_changed", w))
        w = list(base); w[53] = 0xD200DF0000000006
        cases.append(("count_hi_imm_changed", w))
        w = list(base); w[54] = 0xD02FAF1300006004
        cases.append(("loop_end_count_op_wrong", w))
        w = list(base); w[58], w[59] = w[59], w[58]
        cases.append(("sync3_before_sync7", w))
        w = list(base); w[58] = G.TEMPLATE_SYNC3_WORD
        cases.append(("post_sync7_replaced_by_sync3", w))
        w = list(base); w[56] = G._tp_word(0xA20, 0x00, 0x04108000, reg=2,
                                           b5l=0)
        cases.append(("post_a20_reg_changed", w))
        w = list(base); w[60] = 0xD4C00F0600000001
        cases.append(("post_marker_payload_changed", w))
        w = list(base); w[34] = 0xD4C00F0600000001
        cases.append(("pre_marker_payload_changed", w))
        w = list(base); w[35] ^= 1
        cases.append(("init_word_mutated", w))
        w = list(base); w[82] = G._tp_word(0xF10, 0x010, 0x1000)
        cases.append(("stock_C_setup_f10_changed", w))
        w = list(base); w[85] = G._tp_word(0xD02, 0x11, 0x1000)
        cases.append(("exit_word_changed", w))
        w = list(base); w[90] = G.TMA_LOOP_V3A_LOAD_WORD
        cases.append(("nop_pad_corrupted", w))
        cases.append(("truncated_pad", list(base)[:95]))
        cases.append(("extra_word", list(base) + [G.TEMPLATE_NOP_WORD]))
        cases.append(("short_logical", list(base)[:85]))
        for label, w in cases:
            self._reject_words(label, w)
        bad = dict(raw)
        bad["arg"] = raw["arg"][:-1] + bytes([raw["arg"][-1] ^ 1])
        self._reject_words("metadata_arg_tamper", base, raw=bad)
        bad = dict(raw)
        bad["abi"] = raw["abi"][:-1] + bytes([raw["abi"][-1] ^ 1])
        self._reject_words("metadata_abi_tamper", base, raw=bad)
        bad = dict(raw)
        bad["info"] = raw["info"][:-1] + bytes([raw["info"][-1] ^ 1])
        self._reject_words("metadata_info_tamper", base, raw=bad)
        rep = G.Report(self.KERNEL, "template", True)
        G._gemm_probe_check_kernel(self.KERNEL, base, None, rep,
                                   require_meta=True)
        self.assertFalse(rep.ok)
        self.assertTrue(rep.has_code("TEMPLATE_META", "ERROR"), rep.text())
        rep = self._check_words(base, kernel="OtherKernel")
        self.assertFalse(rep.ok)
        self.assertTrue(rep.has_code("TEMPLATE_NAME", "ERROR"), rep.text())

    def test_plan_fail_closed_all_modes(self) -> None:
        for k in (1, 2, 3):
            for waiver in (False, True):
                for tp in (False, True):
                    r = G.validate_plan(self.PLANS[k], strict=True,
                                        waiver=waiver, template_policy=tp,
                                        elf_root=self._elf_root())
                    self.assertFalse(
                        r.ok, "device-FAILED gemm plan K=%d released "
                        "(waiver=%r template_policy=%r)\n%s"
                        % (k, waiver, tp, r.text()))
                    self.assertTrue(
                        r.has_code("PLAN_PL1_DEVICE_FAILED", "ERROR",
                                   waived=False), r.text())
                    self.assertTrue(
                        r.has_code("ELF_DEVICE_FAIL_RECORDED", "ERROR",
                                   waived=False), r.text())
                    self.assertFalse(any(f.waived for f in r.findings),
                                     r.text())
                    self.assertFalse(
                        any(c.startswith("PLAN_GEMM_PROBE_")
                            for c in r.codes("ERROR")), r.text())
        # Synthetic plan (same geometry/K=2 but different bytes): geometry is
        # valid; the forensic SHA finding plus the device-failed node ELF
        # rejection still keep it fail-closed.
        r = G.validate_plan(self._plan(), strict=True, waiver=True,
                            template_policy=True,
                            elf_root=self._elf_root())
        self.assertFalse(r.ok, r.text())
        self.assertTrue(r.has_code("PLAN_GEMM_PROBE_SHA", "ERROR",
                                   waived=False), r.text())
        self.assertTrue(r.has_code("PLAN_PL1_DEVICE_FAILED", "ERROR",
                                   waived=False), r.text())
        self.assertTrue(r.has_code("ELF_DEVICE_FAIL_RECORDED", "ERROR",
                                   waived=False), r.text())
        self.assertFalse(
            any(c in r.codes("ERROR") for c in
                ("PLAN_GEMM_PROBE_ARGS", "PLAN_GEMM_PROBE_TMA",
                 "PLAN_GEMM_PROBE_COUNT", "PLAN_GEMM_PROBE_BUFFER",
                 "PLAN_GEMM_PROBE_LAUNCH")), r.text())
        self.assertFalse(any(f.waived and f.severity == "ERROR"
                             for f in r.findings), r.text())

    def test_plan_negative(self) -> None:
        def bad(label: str, code: str, **kw: Any) -> None:
            r = G.validate_plan(self._plan(**kw), strict=True, waiver=True,
                                template_policy=True,
                                elf_root=self._elf_root())
            self.assertFalse(r.ok, "%s unexpectedly passed\n%s"
                             % (label, r.text()))
            self.assertTrue(r.has_code(code, "ERROR", waived=False),
                            "%s missing %s: %s" % (label, code, r.text()))
            self.assertTrue(r.has_code("PLAN_PL1_DEVICE_FAILED", "ERROR",
                                       waived=False), r.text())
            self.assertTrue(r.has_code("ELF_DEVICE_FAIL_RECORDED", "ERROR",
                                       waived=False), r.text())
            self.assertTrue(r.has_code("PLAN_GEMM_PROBE_SHA", "ERROR",
                                       waived=False), r.text())
            self.assertFalse(any(f.waived for f in r.findings), r.text())

        A, C, U = self.ARGS
        bad("missing_u64_count", "PLAN_GEMM_PROBE_ARGS", args=[A, C])
        bad("extra_arg", "PLAN_GEMM_PROBE_ARGS",
            args=[A, C, U, "arg=u32:0"])
        bad("tma_A_gid_wrong", "PLAN_GEMM_PROBE_TMA",
            args=["arg=tma:inp:3:1:%s" % self.TMA_A, C, U])
        bad("tma_C_gid_wrong", "PLAN_GEMM_PROBE_TMA",
            args=[A, "arg=tma:out:3:0:%s" % self.TMA_C, U])
        bad("tma_A_fmt_not_f32", "PLAN_GEMM_PROBE_TMA",
            args=["arg=tma:inp:2:0:%s" % self.TMA_A, C, U])
        bad("tma_C_fmt_not_f32", "PLAN_GEMM_PROBE_TMA",
            args=[A, "arg=tma:out:2:1:%s" % self.TMA_C, U])
        bad("tma_A_p1_rows_2", "PLAN_GEMM_PROBE_TMA",
            args=["arg=tma:inp:3:0:512,2,1:512,4,1,1:512,4,1,1", C, U])
        bad("tma_A_p2_rows_3", "PLAN_GEMM_PROBE_TMA",
            args=["arg=tma:inp:3:0:512,4,1:512,3,1,1:512,4,1,1", C, U])
        bad("tma_A_p3_height_3", "PLAN_GEMM_PROBE_TMA",
            args=["arg=tma:inp:3:0:512,4,1:512,4,1,1:512,3,1,1", C, U])
        bad("tma_A_box_1024", "PLAN_GEMM_PROBE_TMA",
            args=["arg=tma:inp:3:0:1024,4,1:1024,4,1,1:1024,4,1,1", C, U])
        bad("tma_C_rows_2", "PLAN_GEMM_PROBE_TMA",
            args=[A, "arg=tma:out:3:1:512,2,1:512,2,1,1:512,2,1,1", U])
        bad("tma_C_box_1024", "PLAN_GEMM_PROBE_TMA",
            args=[A, "arg=tma:out:3:1:512,1,1:512,1,1,1:1024,1,1,1", U])
        bad("u32_count_not_u64", "PLAN_GEMM_PROBE_COUNT",
            args=[A, C, "arg=u32:2"])
        bad("u64_count_0", "PLAN_GEMM_PROBE_COUNT", args=[A, C, "arg=u64:0"])
        bad("u64_count_4", "PLAN_GEMM_PROBE_COUNT", args=[A, C, "arg=u64:4"])
        bad("arg2_not_u64", "PLAN_GEMM_PROBE_COUNT",
            args=[A, C, "arg=f32:2.0"])
        bad("same_buffer_inp_out", "PLAN_GEMM_PROBE_BUFFER",
            bufs=[("inp", 8192, "zero")],
            args=["arg=tma:inp:3:0:%s" % self.TMA_A,
                  "arg=tma:inp:3:1:%s" % self.TMA_C, U])
        bad("inp_buffer_too_small", "PLAN_GEMM_PROBE_BUFFER",
            bufs=[("inp", 4096, "zero"), ("out", 2048, "zero")])
        bad("out_buffer_too_small", "PLAN_GEMM_PROBE_BUFFER",
            bufs=[("inp", 8192, "zero"), ("out", 1024, "zero")])
        bad("out_buffer_undeclared", "PLAN_GEMM_PROBE_BUFFER",
            bufs=[("inp", 8192, "zero")])
        bad("block_256", "PLAN_GEMM_PROBE_LAUNCH",
            extra="block=256 dispatch=1 traversal=0 shared=0x20000")
        bad("dispatch_2", "PLAN_GEMM_PROBE_LAUNCH",
            extra="block=512 dispatch=2 traversal=0 shared=0x20000")
        bad("grid_2", "PLAN_GEMM_PROBE_LAUNCH",
            extra="block=512 dispatch=1 grid=2 traversal=0 shared=0x20000")
        bad("traversal_1", "PLAN_GEMM_PROBE_LAUNCH",
            extra="block=512 dispatch=1 traversal=1 shared=0x20000")
        bad("shared_0x10000", "PLAN_GEMM_PROBE_LAUNCH",
            extra="block=512 dispatch=1 traversal=0 shared=0x10000")

    def test_sha_binding_and_template_rejection(self) -> None:
        # Retired gemm contract name is unknown on any ELF.
        for fn in (G.validate_template_policy_elf, G.validate_template_elf):
            r = fn(self.OTHER_ELF, contract="gemm_probe_f32", strict=True,
                   waiver=False)
            self.assertFalse(r.ok, "%s released non-gemm ELF\n%s"
                             % (fn.__name__, r.text()))
            self.assertTrue(r.has_code("TEMPLATE_CONTRACT_UNKNOWN", "ERROR",
                                       waived=False), r.text())
        # Tampered gemm copy: digest changes -> no enrollment, no waiver.
        raw, _words = self._raw_words()
        data = open(self.ELF, "rb").read()
        pos = data.find(raw["text"])
        self.assertGreater(pos, 0)
        tampered = bytearray(data)
        tampered[pos + len(raw["text"]) - 1] ^= 1
        tampered = bytes(tampered)
        self.assertNotEqual(hashlib.sha256(tampered).hexdigest(), self.SHA)
        tp = self.tmpfile("tampered_gemm.elf", tampered)
        r = G.validate_elf(tp, strict=True, waiver=True, template_policy=True)
        self.assertFalse(r.ok, r.text())
        self.assertTrue(r.codes("ERROR"), r.text())
        self.assertFalse(any(f.waived for f in r.findings), r.text())
        for waiver in (False, True):
            for tp_mode in (False, True):
                r = G.validate_elf(tp, strict=True, waiver=waiver,
                                   template_policy=tp_mode)
                self.assertFalse(r.ok, r.text())
                self.assertTrue(r.codes("ERROR"), r.text())
                self.assertFalse(any(f.waived for f in r.findings), r.text())
        for contract in (None, "gemm_probe_f32"):
            r = G.validate_template_policy_elf(tp, contract=contract,
                                               strict=True, waiver=True)
            self.assertFalse(r.ok, r.text())
            if contract == "gemm_probe_f32":
                self.assertTrue(
                    r.has_code("TEMPLATE_CONTRACT_UNKNOWN", "ERROR",
                               waived=False), r.text())
            else:
                self.assertTrue(r.codes("ERROR"), r.text())
            self.assertFalse(any(f.waived for f in r.findings), r.text())
            r = G.validate_template_elf(tp, contract=contract, strict=True,
                                        waiver=True)
            self.assertFalse(r.ok, r.text())
            if contract == "gemm_probe_f32":
                self.assertTrue(
                    r.has_code("TEMPLATE_CONTRACT_UNKNOWN", "ERROR",
                               waived=False), r.text())
            else:
                self.assertTrue(r.codes("ERROR"), r.text())
            self.assertFalse(any(f.waived for f in r.findings), r.text())
        # Tampered gemm plan text referencing the tampered ELF: cannot borrow
        # gemm hook, plan SHA no longer pinned.
        plan = self._plan(elf=os.path.basename(tp), name="tampered_gemm.plan")
        r = G.validate_plan(plan, strict=True, waiver=True,
                            template_policy=True,
                            elf_root=os.path.dirname(tp))
        self.assertFalse(r.ok, r.text())
        self.assertFalse(any(f.waived for f in r.findings), r.text())
        self.assertFalse(any(c.startswith("PLAN_GEMM_PROBE_")
                             for c in r.codes("ERROR")), r.text())
        # Mutating a pinned plan (u64 count) changes its SHA -> hard SHA error.
        pdata = open(self.PLANS[1], "rb").read()
        self.assertIn(b"arg=u64:1", pdata)
        # count1/count2/count3 plan texts differ only in "arg=u64:<K>", so
        # editing the count to another valid K lands exactly on that K's
        # pinned plan (one text per valid count, 1:1 binding).
        self.assertEqual(
            pdata.replace(b"arg=u64:1", b"arg=u64:2"),
            open(self.PLANS[2], "rb").read())
        self.assertEqual(
            pdata.replace(b"arg=u64:1", b"arg=u64:3"),
            open(self.PLANS[3], "rb").read())
        # Any other byte change (even a comment) changes the plan SHA.
        pmut = self.tmpfile("gemm_count1_mut.plan", pdata + b"# mutated\n")
        r = G.validate_plan(pmut, strict=True, waiver=True,
                            template_policy=True, elf_root=self._elf_root())
        self.assertFalse(r.ok, r.text())
        self.assertTrue(r.has_code("PLAN_GEMM_PROBE_SHA", "ERROR",
                                   waived=False), r.text())
        self.assertTrue(r.has_code("PLAN_PL1_DEVICE_FAILED", "ERROR",
                                   waived=False), r.text())
        self.assertFalse(any(f.waived for f in r.findings), r.text())
        # Plan referencing a tampered ELF copy with the same kernel name.
        r = G.validate_plan(self._plan(elf=os.path.basename(tp),
                                       name="forged_gemm.plan"),
                            strict=True, waiver=True, template_policy=True,
                            elf_root=os.path.dirname(tp))
        self.assertFalse(r.ok, r.text())
        self.assertFalse(any(f.waived for f in r.findings), r.text())

    def test_cli_and_preflight(self) -> None:
        for argv in (
                ["plan", self.PLANS[1], "--template-policy", "--no-waiver",
                 "--summary"],
                ["plan", self.PLANS[2], "--template-policy", "--no-waiver",
                 "--summary"],
                ["plan", self.PLANS[3], "--template-policy", "--no-waiver",
                 "--summary"],
                ["plan", self.PLANS[2], "--summary"],
                ["plan", self.PLANS[2], "--no-waiver", "--summary"],
                ["elf", self.ELF, "--no-waiver", "--template-policy",
                 "--summary"],
                ["elf", self.ELF, "--no-waiver", "--summary"],
                ["template", self.ELF, "--no-waiver", "--summary"]):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = G.main(argv)
            self.assertEqual(rc, 1, "%s\n%s" % (argv, buf.getvalue()))
        # Retired contract names stay argparse-invalid.
        from contextlib import redirect_stderr
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            with self.assertRaises(SystemExit) as cm:
                G.main(["template", self.ELF, "--contract", "gemm_probe_f32"])
        self.assertEqual(cm.exception.code, 2, err.getvalue())
        # Preflight: neither allow_waiver nor template_policy releases the
        # device-FAILED gemm artifacts.
        import xmnpu_preflight as PF
        for aw, tp in ((False, False), (True, False), (False, True),
                       (True, True)):
            res = PF.preflight([self.PLANS[2]], allow_waiver=aw,
                               template_policy=tp, elf_root=self._elf_root())
            self.assertFalse(
                res.ok, "preflight released FAILED plan (aw=%r tp=%r)\n%s"
                % (aw, tp, res.text()))
            self.assertIn("PLAN_PL1_DEVICE_FAILED", res.codes("ERROR"))
            self.assertIn("ELF_DEVICE_FAIL_RECORDED", res.codes("ERROR"))
            self.assertEqual(res.counts()["waived"], 0)
            res_e = PF.preflight([self.ELF], allow_waiver=aw,
                                 template_policy=tp,
                                 elf_root=self._elf_root())
            self.assertFalse(
                res_e.ok, "preflight released FAILED ELF (aw=%r tp=%r)\n%s"
                % (aw, tp, res_e.text()))
            self.assertIn("ELF_DEVICE_FAIL_RECORDED", res_e.codes("ERROR"))
            self.assertEqual(res_e.counts()["waived"], 0)
        bad_plan = self._plan(args=[self.ARGS[0], self.ARGS[1],
                                    "arg=u64:4"], name="bad_gemm_count.plan")
        res = PF.preflight([bad_plan], allow_waiver=True,
                           template_policy=True, elf_root=self._elf_root())
        self.assertFalse(res.ok, res.text())
        self.assertIn("PLAN_GEMM_PROBE_COUNT", res.codes("ERROR"))
        self.assertIn("PLAN_GEMM_PROBE_SHA", res.codes("ERROR"))
        self.assertIn("PLAN_PL1_DEVICE_FAILED", res.codes("ERROR"))
        with redirect_stdout(io.StringIO()):
            self.assertEqual(PF.main([self.PLANS[1], "--allow-waiver",
                                      "--template-policy", "--summary",
                                      "--elf-root", self._elf_root()]), 1)
            self.assertEqual(PF.main([self.PLANS[1], "--allow-waiver",
                                      "--summary",
                                      "--elf-root", self._elf_root()]), 1)
            self.assertEqual(PF.main([self.PLANS[1], "--template-policy",
                                      "--summary",
                                      "--elf-root", self._elf_root()]), 1)
            self.assertEqual(PF.main([self.PLANS[2], "--summary",
                                      "--elf-root", self._elf_root()]), 1)
            self.assertEqual(PF.main([bad_plan, "--allow-waiver",
                                      "--template-policy", "--summary",
                                      "--elf-root", self._elf_root()]), 1)


class TestInt8KernelsProvenance(_TmpMixin, unittest.TestCase):
    """task-95: builder provenance + reviewed SHA pin for int8_kernels.elf.

    ELF = artifacts/xmnpu/kernels/int8_kernels.elf: 5768 B, sha256
    1e69227d…, module_name=int8_kernels.mida, kernels
    Int8MergeS32Kernel (1024 B) + Int8DdRequantU8Kernel (2944 B).
    Device NOT RUN; v480 plan integration is exercised in
    test_xmnpu_preflight.py.
    """

    ELF = P("artifacts", "xmnpu", "kernels", "int8_kernels.elf")
    EXACTCONV = P("artifacts", "xmnpu", "kernels", "exactconv_int8.elf")
    SHA = "1e69227d7b402b272fd4f4a1399737826e2b71edcb22f86e8b64ac3718ec3e71"
    MERGE = "Int8MergeS32Kernel"
    DD = "Int8DdRequantU8Kernel"

    def test_positive_provenance_and_policy_modes(self) -> None:
        self.assertEqual(G._sha256_file(self.ELF), self.SHA)
        self.assertEqual(os.path.getsize(self.ELF), 5768)
        self.assertEqual(G.INT8_KERNELS_PROV_SHA256, self.SHA)
        self.assertEqual(G.INT8_KERNELS_PROV_MODULE_NAME,
                         "int8_kernels.mida")
        self.assertEqual(G.INT8_KERNELS_PROV_KERNELS, (self.MERGE, self.DD))
        self.assertEqual(G.INT8_KERNELS_PROV_TEXT_SIZES,
                         {self.MERGE: 1024, self.DD: 2944})
        self.assertIn("ELF_INT8_KERNELS_PROVENANCE_MISMATCH",
                      G.NONWAIVABLE_CODES)
        prov = G.int8_kernels_builder_provenance(self.ELF)
        self.assertTrue(prov["ok"], prov)
        self.assertEqual(prov["kernels"], 2)
        self.assertEqual(prov["kernel_names"], [self.MERGE, self.DD])
        self.assertEqual(prov["module_name"], "int8_kernels.mida")
        self.assertEqual(prov["sha256"], self.SHA)
        self.assertIn("byte-exact IK.build_elf_bytes replay", prov["reason"])
        # wrong filename / other ELF type must fail closed
        bad = G.int8_kernels_builder_provenance(self.EXACTCONV)
        self.assertFalse(bad["ok"])
        self.assertIn("not an int8_kernels ELF name", bad["reason"])
        for waiver in (True, False):
            for tp in (True, False):
                r = G.validate_elf(self.ELF, strict=True, waiver=waiver,
                                   template_policy=tp)
                if waiver:
                    self.assertTrue(r.ok, "(waiver=%r tp=%r)\n%s"
                                    % (waiver, tp, r.text()))
                    self.assertEqual(r.codes("ERROR"), {}, r.text())
                    self.assertFalse(any(f.code.startswith("TEMPLATE_")
                                         for f in r.findings), r.text())
                    self.assertEqual(r.codes("WARN"),
                                     {"ISA_SYNC_UNVERIFIED": 18,
                                      "ISA_CTRL_UNVERIFIED": 4}, r.text())
                    self.assertTrue(all(f.waived for f in r.findings
                                        if f.severity == "WARN"), r.text())
                else:
                    self.assertFalse(r.ok, r.text())
                    self.assertEqual(set(r.codes("ERROR")),
                                     {"ISA_SYNC_UNVERIFIED",
                                      "ISA_CTRL_UNVERIFIED"}, r.text())
                    self.assertFalse(any(f.waived for f in r.findings),
                                     r.text())
                    self.assertEqual(r.waived_count, 0)
        # lax: policy findings become warnings; still no provenance error
        r = G.validate_elf(self.ELF, strict=False, waiver=True)
        self.assertTrue(r.ok, r.text())
        self.assertEqual(r.codes("ERROR"), {}, r.text())

    def test_tampered_rejected_nonwaivable(self) -> None:
        data = open(self.ELF, "rb").read()
        # flip a byte inside the DD kernel text (last byte before padding)
        raw = G._parse_elf_raw(data, os.path.abspath(self.ELF))
        dd = [s for s in raw.sections
              if s.name == ".k_text." + self.DD][0]
        pos = data.find(dd.data)
        self.assertGreater(pos, 0)
        mutated = bytearray(data)
        mutated[pos + 40] ^= 0x01
        tp = self.tmpfile("int8_kernels.elf", bytes(mutated))
        prov = G.int8_kernels_builder_provenance(tp)
        self.assertFalse(prov["ok"], prov)
        self.assertTrue("IK.build_elf_bytes replay" in prov["reason"]
                        or "replay length" in prov["reason"], prov)
        for waiver in (True, False):
            for tp_mode in (True, False):
                r = G.validate_elf(tp, strict=True, waiver=waiver,
                                   template_policy=tp_mode)
                self.assertFalse(r.ok, r.text())
                self.assertTrue(
                    r.has_code("ELF_INT8_KERNELS_PROVENANCE_MISMATCH",
                               "ERROR", waived=False), r.text())
                self.assertFalse(any(f.waived for f in r.findings), r.text())
                self.assertEqual(r.waived_count, 0)
        # wrong filename: no provenance waiver; stock policy stays unwaived
        other = self.tmpfile("int8_kernels_v2.elf", data)
        r = G.validate_elf(other, strict=True, waiver=True)
        self.assertFalse(r.ok, r.text())
        self.assertFalse(
            r.has_code("ELF_INT8_KERNELS_PROVENANCE_MISMATCH", "ERROR",
                       waived=False), r.text())
        self.assertEqual(set(r.codes("ERROR")),
                         {"ISA_SYNC_UNVERIFIED", "ISA_CTRL_UNVERIFIED"},
                         r.text())

    def test_builder_module_name_is_bound(self) -> None:
        from unittest import mock
        import xmnpu_int8_kernels as IK
        with mock.patch.object(IK, "MODULE_NAME", "other_int8.mida"):
            rebuilt = IK.build_elf_bytes()
        tp = self.tmpfile("int8_kernels.elf", rebuilt)
        self.assertNotEqual(hashlib.sha256(rebuilt).hexdigest(), self.SHA)
        prov = G.int8_kernels_builder_provenance(tp)
        self.assertFalse(prov["ok"], prov)
        self.assertIn("builder module_name", prov["reason"])
        r = G.validate_elf(tp, strict=True, waiver=True,
                           template_policy=True)
        self.assertFalse(r.ok, r.text())
        self.assertTrue(r.has_code("ELF_INT8_KERNELS_PROVENANCE_MISMATCH",
                                   "ERROR", waived=False), r.text())
        self.assertEqual(r.waived_count, 0)

    def test_cli(self) -> None:
        for argv, want in (
                (["elf", self.ELF, "--summary"], 0),
                (["elf", self.ELF, "--template-policy", "--summary"], 0),
                (["elf", self.ELF, "--no-waiver", "--summary"], 1),
                (["elf", self.ELF, "--no-waiver", "--template-policy",
                  "--summary"], 1)):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = G.main(argv)
            self.assertEqual(rc, want, "%s\n%s" % (argv, buf.getvalue()))


class TestInt8QuantDdProvenance(_TmpMixin, unittest.TestCase):
    """task-105: builder provenance + reviewed SHA pin for int8_quant_dd.elf.

    ELF = artifacts/xmnpu/kernels/int8_quant_dd.elf: 3776 B, sha256
    35ad9ba5…, module_name=int8_quant_dd.mida, kernel
    Int8QuantDdU8Kernel (2432 B padded text).  Offline / device NOT RUN;
    slice-plan integration is exercised in test_xmnpu_preflight.py.
    """

    ELF = P("artifacts", "xmnpu", "kernels", "int8_quant_dd.elf")
    INT8 = P("artifacts", "xmnpu", "kernels", "int8_kernels.elf")
    SHA = "35ad9ba5e9e0eb0cdef65abdf7e92e1b1ae4db64b2d3f6bac4d5bb0622fc9073"
    KERNEL = "Int8QuantDdU8Kernel"

    def test_positive_provenance_and_policy_modes(self) -> None:
        self.assertEqual(G._sha256_file(self.ELF), self.SHA)
        self.assertEqual(os.path.getsize(self.ELF), 3776)
        self.assertEqual(G.QUANT_DD_PROV_SHA256, self.SHA)
        self.assertEqual(G.QUANT_DD_PROV_FILENAME, "int8_quant_dd.elf")
        self.assertEqual(G.QUANT_DD_PROV_MODULE_NAME,
                         "int8_quant_dd.mida")
        self.assertEqual(G.QUANT_DD_PROV_KERNEL_NAME, self.KERNEL)
        self.assertEqual(G.QUANT_DD_PROV_TEXT_SIZE, 2432)
        self.assertEqual(G.QUANT_DD_PROV_WAIVER_NOTE,
                         "notes/xmnpu-guard.md §9.42")
        self.assertIn("ELF_QUANT_DD_PROVENANCE_MISMATCH",
                      G.NONWAIVABLE_CODES)
        prov = G.quant_dd_builder_provenance(self.ELF)
        self.assertTrue(prov["ok"], prov)
        self.assertEqual(prov["kernels"], 1)
        self.assertEqual(prov["kernel_names"], [self.KERNEL])
        self.assertEqual(prov["module_name"], "int8_quant_dd.mida")
        self.assertEqual(prov["sha256"], self.SHA)
        self.assertIn("byte-exact QD.build_elf_bytes replay", prov["reason"])
        # wrong filename / other ELF type must fail closed
        bad = G.quant_dd_builder_provenance(self.INT8)
        self.assertFalse(bad["ok"])
        self.assertIn("not an int8_quant_dd ELF name", bad["reason"])
        for waiver in (True, False):
            for tp in (True, False):
                r = G.validate_elf(self.ELF, strict=True, waiver=waiver,
                                   template_policy=tp)
                if waiver:
                    self.assertTrue(r.ok, "(waiver=%r tp=%r)\n%s"
                                    % (waiver, tp, r.text()))
                    self.assertEqual(r.codes("ERROR"), {}, r.text())
                    self.assertFalse(any(f.code.startswith("TEMPLATE_")
                                         for f in r.findings), r.text())
                    self.assertEqual(r.codes("WARN"),
                                     {"ISA_SYNC_UNVERIFIED": 9,
                                      "ISA_CTRL_UNVERIFIED": 2}, r.text())
                    self.assertTrue(all(f.waived for f in r.findings
                                        if f.severity == "WARN"), r.text())
                else:
                    self.assertFalse(r.ok, r.text())
                    self.assertEqual(set(r.codes("ERROR")),
                                     {"ISA_SYNC_UNVERIFIED",
                                      "ISA_CTRL_UNVERIFIED"}, r.text())
                    self.assertFalse(any(f.waived for f in r.findings),
                                     r.text())
                    self.assertEqual(r.waived_count, 0)
        r = G.validate_elf(self.ELF, strict=False, waiver=True)
        self.assertTrue(r.ok, r.text())
        self.assertEqual(r.codes("ERROR"), {}, r.text())

    def test_tampered_rejected_nonwaivable(self) -> None:
        data = open(self.ELF, "rb").read()
        raw = G._parse_elf_raw(data, os.path.abspath(self.ELF))
        dd = [s for s in raw.sections
              if s.name == ".k_text." + self.KERNEL][0]
        pos = data.find(dd.data)
        self.assertGreater(pos, 0)
        mutated = bytearray(data)
        mutated[pos + 40] ^= 0x01
        tp = self.tmpfile("int8_quant_dd.elf", bytes(mutated))
        prov = G.quant_dd_builder_provenance(tp)
        self.assertFalse(prov["ok"], prov)
        self.assertTrue("QD.build_elf_bytes replay" in prov["reason"]
                        or "replay length" in prov["reason"], prov)
        for waiver in (True, False):
            for tp_mode in (True, False):
                r = G.validate_elf(tp, strict=True, waiver=waiver,
                                   template_policy=tp_mode)
                self.assertFalse(r.ok, r.text())
                self.assertTrue(
                    r.has_code("ELF_QUANT_DD_PROVENANCE_MISMATCH",
                               "ERROR", waived=False), r.text())
                self.assertFalse(any(f.waived for f in r.findings), r.text())
                self.assertEqual(r.waived_count, 0)
        # wrong filename: no provenance waiver; stock policy stays unwaived
        other = self.tmpfile("int8_quant_dd_v2.elf", data)
        r = G.validate_elf(other, strict=True, waiver=True)
        self.assertFalse(r.ok, r.text())
        self.assertFalse(
            r.has_code("ELF_QUANT_DD_PROVENANCE_MISMATCH", "ERROR",
                       waived=False), r.text())
        self.assertEqual(set(r.codes("ERROR")),
                         {"ISA_SYNC_UNVERIFIED", "ISA_CTRL_UNVERIFIED"},
                         r.text())

    def test_builder_names_and_sha_pin_are_bound(self) -> None:
        from unittest import mock
        import xmnpu_int8_quant_dd as QD
        with mock.patch.object(QD, "MODULE_NAME", "other_quant_dd.mida"):
            rebuilt = QD.build_elf_bytes()
            tp = self.tmpfile("int8_quant_dd.elf", rebuilt)
            self.assertNotEqual(hashlib.sha256(rebuilt).hexdigest(), self.SHA)
            prov = G.quant_dd_builder_provenance(tp)
            self.assertFalse(prov["ok"], prov)
            self.assertIn("builder module_name", prov["reason"])
            r = G.validate_elf(tp, strict=True, waiver=True,
                               template_policy=True)
            self.assertFalse(r.ok, r.text())
            self.assertTrue(r.has_code("ELF_QUANT_DD_PROVENANCE_MISMATCH",
                                       "ERROR", waived=False), r.text())
            self.assertEqual(r.waived_count, 0)
        with mock.patch.object(QD, "KERNEL_NAME", "Int8QuantDdXKernel"):
            prov2 = G.quant_dd_builder_provenance(self.ELF)
        self.assertFalse(prov2["ok"], prov2)
        self.assertIn("builder kernel_name", prov2["reason"])

    def test_changed_sha_pin_rejected(self) -> None:
        from unittest import mock
        with mock.patch.object(G, "QUANT_DD_PROV_SHA256", "0" * 64):
            prov = G._quant_dd_provenance_from_raw(
                G._parse_elf_raw(open(self.ELF, "rb").read(),
                                 os.path.abspath(self.ELF)),
                open(self.ELF, "rb").read(), "int8_quant_dd.elf")
        self.assertFalse(prov["ok"], prov)
        self.assertIn("reviewed pin", prov["reason"])

    def test_cli(self) -> None:
        for argv, want in (
                (["elf", self.ELF, "--summary"], 0),
                (["elf", self.ELF, "--template-policy", "--summary"], 0),
                (["elf", self.ELF, "--no-waiver", "--summary"], 1),
                (["elf", self.ELF, "--no-waiver", "--template-policy",
                  "--summary"], 1)):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = G.main(argv)
            self.assertEqual(rc, want, "%s\n%s" % (argv, buf.getvalue()))


class TestReduceAnydEnrollment(_TmpMixin, unittest.TestCase):
    """task-98: exact-SHA enrollment of the 8 reduce_anyd_v1 device
    candidates (kc-elem task-97; notes/xmnpu-guard.md §9.40).

    Plain --allow-waiver PASS; --no-waiver fail-closed; --template-policy
    still FAILs with TEMPLATE_BODY/TEMPLATE_SYNC (documented productization
    gap -- tileir_pointwise_v1 does not cover reduce kernels).  A modified
    ELF loses the baseline exemption and fails the dynamic TileIR recipe
    provenance gate.  Plans are not separately SHA-pinned.
    """

    DIR = P("artifacts", "xmnpu", "p2reduce", "device_candidates")
    ELVES = {
        "tile_01030a01da8b.elf":
            "4a0e22feeaa3446e1a5d7d7230411b23a18bfa34b8ad8137d362bef654673afa",
        "tile_63ea5a9f2029.elf":
            "2405efb07e5b4f2097065800e4e2e10b0639954263d1af6b46648f389317c0a2",
        "tile_75c5e1414e8a.elf":
            "52ee9fdbb8d769bf150a35e8fffbd5bc9687a09a131868b5f53d934c6f82c609",
        "tile_9f61fa0300b5.elf":
            "7f994669a3cb8321879af787dc82f80b489a4f0bbb70e4ab8c44e2c8f81613e3",
        "tile_9c3cf5b0eef5.elf":
            "8de7d554af8ece6933a15b02c39319800781f05b7bb46aae838909aaaea9e2a7",
        "tile_b95fe694f94b.elf":
            "99b9febe8d9ddc001fe749d37c25402163ee266b2f0e822801d64ed92084a486",
        "tile_fbc672974f9b.elf":
            "f42c6864c59b44ca776d22589245e094827e4dab9f3d88681df92ac9976b453a",
        "tile_1179fe1d8031.elf":
            "63c97285577acb46b827ffc2f7cd66e25f09cf77c083796797497a72467b670f",
    }
    PLANS = {
        "c1_sum_f32.xkg": "5e8787e223427e9d",
        "c1_f16in_sum.xkg": "97cc72937f39d890",
        "c2_sum_f32.xkg": "867e49c5445d408e",
        "c2_sum_tail_outf16.xkg": "9bd573f20a7517e8",
        "c2_max_f32_tail24.xkg": "ff4026b6dc53016c",
        "c1_min_f16_tail.xkg": "1e324c1494256369",
        "c2_mean_f16.xkg": "fee9180579100748",
        "rb2_sum_f32.xkg": "899e2b8ef783b1c4",
    }

    def _path(self, name: str) -> str:
        return os.path.join(self.DIR, name)

    def _manifest(self) -> Dict[str, Any]:
        with open(self._path("manifest.json"), "r", encoding="utf-8") as fh:
            return json.load(fh)

    def test_registry_and_manifest_kernel_mapping(self) -> None:
        man = self._manifest()
        self.assertEqual(len(man["unique_elfs"]), len(self.ELVES))
        self.assertEqual(len(man["cases"]), len(self.ELVES))
        self.assertEqual(len(self.ELVES), 8)
        self.assertEqual(len(self.PLANS), 8)
        self.assertEqual(man["counts"]["unique_kernels"], 15)
        for name, sha in self.ELVES.items():
            path = self._path(name)
            self.assertTrue(os.path.isfile(path), path)
            self.assertEqual(G._sha256_file(path), sha, name)
            self.assertEqual(man["unique_elfs"][name]["sha256"], sha, name)
            self.assertIn(sha, G.REVIEWED_P1_ELF_SHA256, name)
            self.assertIn(sha, G.BASELINE_ELF_SHA256, name)
            self.assertNotIn(sha, G.DEVICE_FAILED_ELF_SHA256, name)
            desc = G.REVIEWED_P1_ELF_SHA256[sha]
            self.assertIn("kc-guard2", desc)
            self.assertIn("§9.41" if name == "tile_1179fe1d8031.elf"
                          else "§9.40", desc)
            self.assertIn(name, desc)
            # Kernel .k_text hashes must equal the manifest's unique_kernels.
            raws = G._extract_kernel_raws(path)
            self.assertEqual(
                set(raws), set(man["unique_elfs"][name]["kernels"]), name)
            for kn, rec in man["unique_kernels"].items():
                if rec["elf"] != name:
                    continue
                self.assertIn(kn, raws)
                self.assertEqual(
                    hashlib.sha256(raws[kn]["text"]).hexdigest(),
                    rec["text_sha256"], kn)
                self.assertEqual(len(raws[kn]["text"]),
                                 rec["text_bytes"], kn)
        for pname, sha16 in self.PLANS.items():
            path = self._path(pname)
            self.assertTrue(os.path.isfile(path), path)
            self.assertTrue(G._sha256_file(path).startswith(sha16), pname)
        # The old task-56 reduce ELFs stay enrolled (regression guard).
        self.assertIn(G._sha256_file(P("artifacts", "xmnpu", "tileir",
                                       "reduce", "tile_013d70f52485.elf")),
                      G.REVIEWED_P1_ELF_SHA256)
        # task-101: the old unbanded rb2 ELF is frozen device-failed, not
        # enrolled; its replacement banded ELF is enrolled above.
        old_sha = ("21a181abb58e30d09e685a3ad150eb3b34af019cf5548932636e596b"
                   "dbe9fe38")
        self.assertIn(old_sha, G.DEVICE_FAILED_ELF_SHA256)
        self.assertNotIn(old_sha, G.REVIEWED_P1_ELF_SHA256)
        self.assertNotIn(old_sha, G.BASELINE_ELF_SHA256)

    def test_recipe_provenance_replays_byte_exact(self) -> None:
        for name in self.ELVES:
            prov = G._tileir_recipe_provenance(self._path(name))
            self.assertTrue(prov["ok"], "%s: %s" % (name, prov))
            self.assertIn("byte-exact", prov["reason"], name)
            self.assertIn("elf_bytes_for_funcs", prov["reason"], name)

    def test_allow_waiver_passes_and_no_waiver_fails_closed(self) -> None:
        for name in self.ELVES:
            r = G.validate_elf(self._path(name), strict=True, waiver=True,
                               template_policy=False)
            self.assertTrue(r.ok, "%s:\n%s" % (name, r.text()))
            self.assertEqual(r.codes("ERROR"), {}, name)
            self.assertGreater(r.waived_count, 0, name)
            r2 = G.validate_elf(self._path(name), strict=True, waiver=False,
                                template_policy=False)
            self.assertFalse(r2.ok, name)
            self.assertIn("ISA_SYNC_UNVERIFIED", r2.codes("ERROR"), name)
            self.assertIn("ISA_CTRL_UNVERIFIED", r2.codes("ERROR"), name)
            self.assertNotIn("TEMPLATE_BODY", r2.codes("ERROR"), name)
            self.assertEqual(r2.waived_count, 0, name)
        for pname in self.PLANS:
            plan = self._path(pname)
            r = G.validate_plan(plan, strict=True, waiver=True,
                                template_policy=False)
            self.assertTrue(r.ok, "%s:\n%s" % (pname, r.text()))
            self.assertEqual(r.codes("ERROR"), {}, pname)
            self.assertGreater(r.waived_count, 0, pname)
            r2 = G.validate_plan(plan, strict=True, waiver=False,
                                 template_policy=False)
            self.assertFalse(r2.ok, pname)
            self.assertIn("ISA_SYNC_UNVERIFIED", r2.codes("ERROR"), pname)
            self.assertIn("ISA_CTRL_UNVERIFIED", r2.codes("ERROR"), pname)
            self.assertNotIn("TEMPLATE_BODY", r2.codes("ERROR"), pname)
            self.assertEqual(r2.waived_count, 0, pname)

    def test_template_policy_gap_stays_fail_closed(self) -> None:
        # Exact-SHA enrollment does NOT imply reduce structural coverage:
        # --template-policy must keep failing until a reduce template
        # contract exists (notes §9.40).
        for pname in self.PLANS:
            plan = self._path(pname)
            rt = G.validate_plan(plan, strict=True, waiver=True,
                                 template_policy=True)
            self.assertFalse(rt.ok, "%s:\n%s" % (pname, rt.text()))
            self.assertIn("TEMPLATE_BODY", rt.codes("ERROR"), pname)
            self.assertIn("TEMPLATE_SYNC", rt.codes("ERROR"), pname)
        for name in self.ELVES:
            rt = G.validate_elf(self._path(name), strict=True, waiver=True,
                                template_policy=True)
            self.assertFalse(rt.ok, name)
            self.assertIn("TEMPLATE_BODY", rt.codes("ERROR"), name)
            self.assertIn("TEMPLATE_SYNC", rt.codes("ERROR"), name)

    def test_tampered_elf_loses_enrollment_and_fails_provenance(self) -> None:
        name = "tile_9f61fa0300b5.elf"
        # (a) Tampered ELF + recipe sidecar -> E_TILE_PROV_SHA mismatch.
        for f in (name, name.replace(".elf", ".recipe.json")):
            shutil.copyfile(self._path(f), os.path.join(self.tmp, f))
        dst = os.path.join(self.tmp, name)
        with open(dst, "rb") as fh:
            data = bytearray(fh.read())
        data[-8] ^= 0x01
        with open(dst, "wb") as fh:
            fh.write(bytes(data))
        r = G.validate_elf(dst, strict=True, waiver=True,
                           template_policy=False)
        self.assertFalse(r.ok, r.text())
        self.assertTrue(r.has_code("ELF_TILEIR_PROVENANCE_MISMATCH",
                                   "ERROR", waived=False), r.text())
        self.assertEqual(r.waived_count, 0)
        self.assertEqual(r.codes("ERROR").get("ELF_TILEIR_PROVENANCE_MISMATCH"),
                         1)
        # (b) Tampered ELF without recipe sidecar -> E_TILE_PROV_MISSING.
        dst2 = os.path.join(self.tmp, "sub")
        os.makedirs(dst2, exist_ok=True)
        sub = os.path.join(dst2, name)
        shutil.copyfile(self._path(name), sub)
        with open(sub, "rb") as fh:
            d2 = bytearray(fh.read())
        d2[-8] ^= 0x01
        with open(sub, "wb") as fh:
            fh.write(bytes(d2))
        r2 = G.validate_elf(sub, strict=True, waiver=True,
                            template_policy=False)
        self.assertFalse(r2.ok, r2.text())
        self.assertTrue(r2.has_code("ELF_TILEIR_PROVENANCE_MISMATCH",
                                    "ERROR", waived=False), r2.text())
        self.assertEqual(r2.waived_count, 0)
        # (c) Enrollment is content-addressed: an unmodified copy (even
        # without a recipe sidecar) keeps the baseline policy waiver.
        dst3 = os.path.join(self.tmp, "copy")
        os.makedirs(dst3, exist_ok=True)
        shutil.copyfile(self._path(name), os.path.join(dst3, name))
        r3 = G.validate_elf(os.path.join(dst3, name), strict=True,
                            waiver=True, template_policy=False)
        self.assertTrue(r3.ok, r3.text())
        self.assertEqual(r3.codes("ERROR"), {})

    def test_cli_exit_codes(self) -> None:
        plan = self._path("c1_sum_f32.xkg")
        for argv, want in (
                (["plan", plan, "--summary"], 0),
                (["plan", plan, "--no-waiver", "--summary"], 1),
                (["plan", plan, "--template-policy", "--summary"], 1)):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = G.main(argv)
            self.assertEqual(rc, want, "%s\n%s" % (argv, buf.getvalue()))


class TestReduceAnydBandingAndDeviceFail(_TmpMixin, unittest.TestCase):
    """task-101: rb2_sum_f32 (R=600) device FAIL froze the old unbanded
    ELF/plan fail-closed; the banded replacement (rows<=4, dispatch<=7) is
    enrolled; any large-R tile_reduce plan (dispatch>7) is rejected as a
    hard non-waivable error.  notes/xmnpu-guard.md §9.41.
    """

    DIR = P("artifacts", "xmnpu", "p2reduce", "device_candidates")
    OLD_ELF_SHA = (
        "21a181abb58e30d09e685a3ad150eb3b34af019cf5548932636e596bdbe9fe38")
    OLD_PLAN_SHA = (
        "d0090cf008dc72d17f64ec071254531e5089493e6acb61e970a5c2a12aebaae4")
    OLD_RECIPE = {
        "elf": "tile_69281184bb4f.elf",
        "elf_sha256": OLD_ELF_SHA,
        "format": "xmnpu-tileir-recipe-v1",
        "functions": [
            {"compute": "f32", "dtype": "f32", "expr": None,
             "in_dtype": "f32", "kind": "reduce", "n": 307200,
             "name": "y__p0", "notes": "", "out_dtype": "f32",
             "params": None, "reduce_kind": "sum", "row_tiles": None,
             "rows": 600, "stride_a": 512, "stride_b": None,
             "stride_c": 1, "uses_a": True, "uses_b": False, "width": 512},
            {"compute": None, "dtype": "f32",
             "expr": {"op": "load", "tensor": "a"}, "in_dtype": "f32",
             "kind": "pointwise", "n": 1024, "name": "y", "notes": "",
             "out_dtype": "f32", "params": None, "reduce_kind": None,
             "row_tiles": None, "rows": 2, "stride_a": 512,
             "stride_b": None, "stride_c": 512, "uses_a": True,
             "uses_b": False, "width": 512},
        ],
        "module_name": "tileir.mida",
    }
    OLD_PLAN = (
        "# xmnpu graph plan (xmnpu_graph_compiler.py)\n"
        "buf x 1232896 in\n"
        "buf x__c0 1228800 zero\n"
        "buf y__p0 4096 out\n"
        "buf y 4096 out\n"
        "node n0_copy2d demo_add_f32_copy.elf DemoAddKernel "
        "arg=tma:x:3:0:512,600,1:512,600,1,1:512,1,1,1 "
        "arg=tma:x:3:1:512,600,1:512,600,1,1:512,1,1,1 "
        "arg=tma:x__c0:3:2:512,600,1:512,600,1,1:512,1,1,1 "
        "arg=u32:0 arg=u32:0 arg=u32:0 block=512 dispatch=600 "
        "traversal=0 shared=0x20000\n"
        "node n1_tile_reduce tile_69281184bb4f.elf tile_d9d265f3b7 "
        "arg=tma:x__c0:3:0:512,600,1:512,600,1,1:512,1,1,1 "
        "arg=tma:x__c0:3:1:512,600,1:512,600,1,1:512,1,1,1 "
        "arg=tma:y__p0:3:2:1,600,1:1,600,1,1:1,1,1,1 "
        "arg=u32:0 arg=u32:0 arg=u32:0 block=512 dispatch=600 "
        "traversal=0 shared=0x20000\n"
        "node n2_tile_pointwise tile_69281184bb4f.elf tile_b9deadd777 "
        "arg=tma:y__p0:3:0:512,2,1:512,2,1,1:512,1,1,1 "
        "arg=tma:y__p0:3:1:512,2,1:512,2,1,1:512,1,1,1 "
        "arg=tma:y:3:2:512,2,1:512,2,1,1:512,1,1,1 "
        "arg=u32:0 arg=u32:0 arg=u32:0 block=512 dispatch=2 "
        "traversal=0 shared=0x20000\n"
        "edge n0_copy2d n1_tile_reduce\n"
        "edge n1_tile_reduce n2_tile_pointwise\n")

    def _old_elf(self) -> str:
        funcs = [T.TileFunc.from_dict(f)
                 for f in self.OLD_RECIPE["functions"]]
        data = T.elf_bytes_for_funcs(funcs)
        self.assertEqual(len(data), 4568)
        self.assertEqual(hashlib.sha256(data).hexdigest(), self.OLD_ELF_SHA)
        path = self.tmpfile("tile_69281184bb4f.elf", data)
        with open(path[:-4] + ".recipe.json", "w", encoding="utf-8") as fh:
            json.dump(self.OLD_RECIPE, fh)
        return path

    def _old_plan(self) -> str:
        path = self.tmpfile("rb2_sum_f32.xkg", self.OLD_PLAN.encode("utf-8"))
        self.assertEqual(hashlib.sha256(self.OLD_PLAN.encode("utf-8"))
                         .hexdigest(), self.OLD_PLAN_SHA)
        return path

    def test_old_rb2_elf_fail_closed_all_modes(self) -> None:
        self.assertIn(self.OLD_ELF_SHA, G.DEVICE_FAILED_ELF_SHA256)
        self.assertNotIn(self.OLD_ELF_SHA, G.REVIEWED_P1_ELF_SHA256)
        self.assertNotIn(self.OLD_ELF_SHA, G.BASELINE_ELF_SHA256)
        path = self._old_elf()
        for waiver in (True, False):
            for tp in (False, True):
                r = G.validate_elf(path, strict=True, waiver=waiver,
                                   template_policy=tp)
                self.assertFalse(r.ok, "waiver=%s tp=%s" % (waiver, tp))
                self.assertTrue(
                    r.has_code("ELF_DEVICE_FAIL_RECORDED", "ERROR",
                               waived=False),
                    "waiver=%s tp=%s\n%s" % (waiver, tp, r.text()))

    def test_old_rb2_plan_fail_closed_all_modes(self) -> None:
        self.assertIn(self.OLD_PLAN_SHA, G.DEVICE_FAILED_PLAN_SHA256)
        self.assertNotIn(self.OLD_PLAN_SHA, G.BASELINE_PLAN_SHA256)
        self._old_elf()
        shutil.copyfile(P("artifacts", "xmnpu", "tile", "elfs",
                          "demo_add_f32_copy.elf"),
                        os.path.join(self.tmp, "demo_add_f32_copy.elf"))
        plan = self._old_plan()
        for waiver in (True, False):
            for tp in (False, True):
                r = G.validate_plan(plan, strict=True, waiver=waiver,
                                    template_policy=tp, elf_root=self.tmp)
                self.assertFalse(r.ok, "waiver=%s tp=%s" % (waiver, tp))
                self.assertTrue(
                    r.has_code("PLAN_PL1_DEVICE_FAILED", "ERROR",
                               waived=False),
                    "waiver=%s tp=%s\n%s" % (waiver, tp, r.text()))
                self.assertTrue(
                    r.has_code("PLAN_TILE_REDUCE_DISPATCH", "ERROR",
                               waived=False),
                    "waiver=%s tp=%s\n%s" % (waiver, tp, r.text()))

    def test_large_r_tile_reduce_plan_rejected(self) -> None:
        text = open(os.path.join(self.DIR, "rb2_sum_f32.xkg"),
                    "r", encoding="utf-8").read()
        nid = None
        target = None
        for ln in text.splitlines(True):
            if (ln.startswith("node ") and "_tile_reduce " in ln
                    and "dispatch=4" in ln):
                nid = ln.split()[1]
                target = ln
                break
        self.assertIsNotNone(nid)
        # (a) dispatch=8 with the standard n<idx>_tile_reduce name.
        mutated = text.replace(target, target.replace(
            nid, "tile_reduce").replace("dispatch=4", "dispatch=8", 1), 1)
        mutated = mutated.replace(nid, "tile_reduce")
        p8 = self.tmpfile("rb2_dispatch8.xkg", mutated.encode("utf-8"))
        r8 = G.validate_plan(p8, strict=True, waiver=True,
                             template_policy=False)
        self.assertFalse(r8.ok, r8.text())
        self.assertTrue(r8.has_code("PLAN_TILE_REDUCE_DISPATCH", "ERROR",
                                    waived=False), r8.text())
        self.assertEqual(r8.codes("ERROR"),
                         {"PLAN_TILE_REDUCE_DISPATCH": 1}, r8.text())
        # Same under --no-waiver and --template-policy is already blocked by
        # the TEMPLATE_* gap, but the hard dispatch error must still appear.
        r8i = G.validate_plan(p8, strict=True, waiver=False,
                              template_policy=False)
        self.assertIn("PLAN_TILE_REDUCE_DISPATCH", r8i.codes("ERROR"))
        # (b) boundary: R=7 legacy tile_reduce plan (c2_mean_f16) still PASSes.
        r7 = G.validate_plan(os.path.join(self.DIR, "c2_mean_f16.xkg"),
                             strict=True, waiver=True,
                             template_policy=False)
        self.assertTrue(r7.ok, r7.text())
        # (c) a plan node literally named `tile_reduce` is also caught.
        plain_target = None
        plain_nid = None
        for ln in text.splitlines(True):
            if (ln.startswith("node ") and "_tile_reduce " in ln
                    and "dispatch=4" in ln):
                plain_target = ln
                plain_nid = ln.split()[1]
                break
        self.assertIsNotNone(plain_target)
        plain = text.replace(
            plain_target,
            plain_target.replace(plain_nid, "tile_reduce").replace(
                "dispatch=4", "dispatch=8", 1), 1)
        plain = plain.replace(plain_nid, "tile_reduce")
        p_plain = self.tmpfile("rb2_plain_id.xkg",
                               plain.encode("utf-8"))
        rp = G.validate_plan(p_plain, strict=True, waiver=True,
                             template_policy=False)
        self.assertTrue(rp.has_code("PLAN_TILE_REDUCE_DISPATCH", "ERROR",
                                    waived=False), rp.text())


class TestGemmStaticS1iPolicy(_TmpMixin, unittest.TestCase):
    """P-G1-S1i fixed independent 8-row probe (kc-elem; kc-guard3 2026-12-24).

    Exact ELF/plan SHAs are registered with device NOT RUN.  The template
    contract is exact-SHA-only; the plan hook is non-waivable.
    """

    ELF = P("artifacts", "xmnpu", "p2gemm_static", "s1i",
            "probe_ProbeGemmStaticS1i8RowIndependentF32_69dc52d420.elf")
    PLAN = P("artifacts", "xmnpu", "p2gemm_static", "s1i",
             "gemm_static_s1i.xkg")
    KERNEL = "ProbeGemmStaticS1i8RowIndependentF32"
    SHA = "69dc52d4201420cf186337b54ca09fef45370fbef7127b2971215fd4acd83515"
    PLAN_SHA = "cba8309f90cedbe647b5c1f831f4830308d408f47851e30a9d92cd6e0e1b28aa"
    TMA_A = "512,8,1:512,8,1,1:512,8,1,1"
    TMA_C = "512,8,1:512,8,1,1:512,8,1,1"
    ARGS = [
        "arg=tma:a:3:0:%s" % TMA_A,
        "arg=tma:c:3:1:%s" % TMA_C,
        "arg=u32:0",
        "arg=u32:0",
    ]

    def _raw_words(self) -> Tuple[Dict[str, Any], List[int]]:
        raws = G._extract_kernel_raws(os.path.abspath(self.ELF))
        raw = raws[self.KERNEL]
        text = raw["text"]
        n = len(text) // 8
        return raw, list(struct.unpack("<%dQ" % n, text[:n * 8]))

    def _check_words(self, words: List[int],
                     raw: Optional[Dict[str, Any]] = None,
                     kernel: str = KERNEL) -> "G.Report":
        if raw is None:
            raw, _ = self._raw_words()
        rep = G.Report(self.KERNEL, "template", True)
        G._tp_check_gemm_s1i(kernel, words, raw, rep, require_meta=True)
        return rep

    def _plan(self, *, bufs: Optional[List[Tuple[str, int, str]]] = None,
              args: Optional[List[str]] = None,
              extra: Optional[str] = None) -> str:
        if bufs is None:
            bufs = [("a", 16384, "zero"), ("c", 16384, "zero")]
        if args is None:
            args = list(self.ARGS)
        if extra is None:
            extra = "block=512 dispatch=1 traversal=0 shared=0x20000"
        lines = ["buf %s %d %s" % b for b in bufs]
        lines.append("node n0 %s %s %s %s"
                     % (os.path.basename(self.ELF), self.KERNEL,
                        " ".join(args), extra))
        return self.tmpfile("s1i.plan", ("\n".join(lines) + "\n").encode())

    def test_registered_state(self) -> None:
        self.assertEqual(G._sha256_file(self.ELF), self.SHA)
        self.assertEqual(G._sha256_file(self.PLAN), self.PLAN_SHA)
        self.assertEqual(G.S1I_ELF_SHA256, self.SHA)
        self.assertEqual(G.S1I_PLAN_SHA256, self.PLAN_SHA)
        self.assertEqual(G.S1I_KERNEL, self.KERNEL)
        self.assertEqual(G.S1I_CONTRACT, "gemm_probe_static_s1i_f32")
        self.assertEqual(G.S1I_WORDS, 176)
        self.assertIn(self.SHA, G.REVIEWED_P1_ELF_SHA256)
        self.assertIn(self.SHA, G.BASELINE_ELF_SHA256)
        self.assertIn(self.PLAN_SHA, G.BASELINE_PLAN_SHA256)
        self.assertNotIn(self.SHA, G.DEVICE_FAILED_ELF_SHA256)
        self.assertNotIn(self.PLAN_SHA, G.DEVICE_FAILED_PLAN_SHA256)
        self.assertEqual(G.TEMPLATE_ELF_CONTRACTS.get(self.SHA),
                         "gemm_probe_static_s1i_f32")
        self.assertIn("gemm_probe_static_s1i_f32", G.TEMPLATE_CONTRACTS)
        raw, words = self._raw_words()
        self.assertEqual(G._s1i_expected_words(), tuple(words))
        for code in ("PLAN_GEMM_STATIC_S1I_ARGS",
                     "PLAN_GEMM_STATIC_S1I_TMA",
                     "PLAN_GEMM_STATIC_S1I_U32",
                     "PLAN_GEMM_STATIC_S1I_BUFFER",
                     "PLAN_GEMM_STATIC_S1I_LAUNCH",
                     "PLAN_GEMM_STATIC_S1I_SHA"):
            self.assertIn(code, G.NONWAIVABLE_CODES)
        r = G.validate_elf(self.ELF, strict=True, waiver=True)
        self.assertTrue(r.ok, r.text())
        self.assertEqual(sum(f.count for f in r.warnings), 26)
        r = G.validate_elf(self.ELF, strict=True, waiver=False)
        self.assertFalse(r.ok, r.text())
        self.assertEqual(sum(f.count for f in r.errors), 26)
        t = G.validate_template_elf(self.ELF)
        self.assertTrue(t.ok, t.text())
        t = G.validate_template_elf(self.ELF, waiver=False)
        self.assertFalse(t.ok, t.text())
        self.assertFalse(any(f.code.startswith("TEMPLATE_")
                             for f in t.findings), t.text())
        p = G.validate_plan(self.PLAN, strict=True, waiver=True,
                            elf_root=os.path.dirname(self.ELF))
        self.assertTrue(p.ok, p.text())
        self.assertEqual(p.waived_count, 26)
        self.assertFalse(any(f.code.startswith("PLAN_GEMM_STATIC_S1I_")
                             for f in p.findings), p.text())
        p = G.validate_plan(self.PLAN, strict=True, waiver=False,
                            elf_root=os.path.dirname(self.ELF))
        self.assertFalse(p.ok, p.text())
        self.assertEqual(sum(f.count for f in p.errors), 26)
        self.assertFalse(any(f.code.startswith("PLAN_GEMM_STATIC_S1I_")
                             for f in p.findings), p.text())

    def test_negative_words(self) -> None:
        raw, base = self._raw_words()
        cases: List[Tuple[str, List[int]]] = []
        w = list(base); w[8] = G.TEMPLATE_NOP_WORD
        cases.append(("word8_d44_removed", w))
        w = list(base); w[37] = 0x70204F0200000800
        cases.append(("word37_row0_offset_nonzero", w))
        w = list(base); w[35] ^= 1
        cases.append(("init_word_changed", w))
        w = list(base); w[52] = 0x70204F0200000000
        cases.append(("row1_A_offset_removed", w))
        w = list(base); w[63] = G.TEMPLATE_NOP_WORD
        cases.append(("row1_a20_removed", w))
        w = list(base); w[145] = G.TEMPLATE_NOP_WORD
        cases.append(("post_marker_removed", w))
        w = list(base); w[149] = G.TEMPLATE_NOP_WORD
        cases.append(("cleanup_d44_removed", w))
        w = list(base); w[174] = G.TEMPLATE_NOP_WORD
        cases.append(("exit_removed", w))
        cases.append(("truncated", list(base)[:175]))
        cases.append(("extra_word", list(base) + [G.TEMPLATE_NOP_WORD]))
        for label, w in cases:
            rep = self._check_words(w)
            self.assertFalse(rep.ok, "%s unexpectedly passed" % label)
            self.assertTrue(any(f.code.startswith("TEMPLATE_")
                                for f in rep.errors),
                            "%s missing TEMPLATE_*: %s"
                            % (label, rep.text()))
        bad = dict(raw)
        bad["arg"] = raw["arg"][:-1] + bytes([raw["arg"][-1] ^ 1])
        rep = self._check_words(base, raw=bad)
        self.assertFalse(rep.ok)
        self.assertTrue(rep.has_code("TEMPLATE_META", "ERROR"), rep.text())
        rep = self._check_words(base, kernel="OtherKernel")
        self.assertFalse(rep.ok)
        self.assertTrue(rep.has_code("TEMPLATE_NAME", "ERROR"), rep.text())

    def test_old_variants_not_reclaimed(self) -> None:
        # Exact-SHA binding: older probes must not inherit the S1i contract
        # or a prefix/name-based exemption.
        for old in (
                "61bfad37a38e5e5a8c14f56db9a8209d43247045590ced9482f29f7fffcf7cde",
                "2197820fd97f47f68450099956bb79bbe4064f7579e8b56f61195235f52a9b42",
                "60fba30d6ee38ece3d16eeb4ec7a859c22f3b34453e3c29b3bb0816e50c0fe66"):
            self.assertEqual(old, old[:64])
            self.assertNotEqual(old, self.SHA)
            self.assertNotEqual(G.TEMPLATE_ELF_CONTRACTS.get(old),
                                "gemm_probe_static_s1i_f32")
        self.assertNotEqual(
            G.TEMPLATE_ELF_CONTRACTS.get(self.SHA),
            G.TEMPLATE_ELF_CONTRACTS.get(
                "2197820fd97f47f68450099956bb79bbe4064f7579e8b56f61195235f52a9b42"))

    def test_plan_fail_closed(self) -> None:
        root = os.path.dirname(self.ELF)

        def check(label: str, expect: str, **kw: Any) -> None:
            r = G.validate_plan(self._plan(**kw), strict=True, waiver=True,
                                elf_root=root)
            self.assertFalse(r.ok, "%s passed\n%s" % (label, r.text()))
            self.assertTrue(r.has_code(expect, "ERROR", waived=False),
                            "%s missing %s\n%s"
                            % (label, expect, r.text()))

        check("plan_sha_synthetic", "PLAN_GEMM_STATIC_S1I_SHA")
        check("short_args", "PLAN_GEMM_STATIC_S1I_ARGS",
              args=list(self.ARGS[:3]))
        check("extra_args", "PLAN_GEMM_STATIC_S1I_ARGS",
              args=list(self.ARGS) + ["arg=u32:0"])
        check("box_rows", "PLAN_GEMM_STATIC_S1I_TMA",
              args=["arg=tma:a:3:0:512,4,1:512,4,1,1:512,4,1,1",
                    self.ARGS[1], self.ARGS[2], self.ARGS[3]])
        check("u32_value", "PLAN_GEMM_STATIC_S1I_U32",
              args=[self.ARGS[0], self.ARGS[1], "arg=u32:0", "arg=u32:1"])
        check("small_buffer", "PLAN_GEMM_STATIC_S1I_BUFFER",
              bufs=[("a", 8192, "zero"), ("c", 16384, "zero")])
        check("launch_block", "PLAN_GEMM_STATIC_S1I_LAUNCH",
              extra="block=256 dispatch=1 traversal=0 shared=0x20000")
        check("shared", "PLAN_GEMM_STATIC_S1I_LAUNCH",
              extra="block=512 dispatch=1 traversal=0 shared=0x10000")


class TestGemmStaticAb0Policy(_TmpMixin, unittest.TestCase):
    """P-G1-AB0 true A*B static probe (kc-elem; kc-guard3 2026-12-24).

    Exact ELF/plan SHAs are registered with device NOT RUN.  The template
    contract is exact-SHA-only; the plan hook is non-waivable.  AB0 stores
    only output rows 0..2 (compare 6144 B); the C TMA box remains 8 rows.
    """

    ELF = P("artifacts", "xmnpu", "p2gemm_static", "ab0",
            "probe_ProbeGemmAb0M3K2N512F32_30b9ed3700.elf")
    PLAN = P("artifacts", "xmnpu", "p2gemm_static", "ab0",
             "gemm_ab0_m3k2n512.xkg")
    KERNEL = "ProbeGemmAb0M3K2N512F32"
    SHA = "30b9ed37007321ec4c75e4049c321a0872f89b00ddf5e254e21bc82215897235"
    PLAN_SHA = "070012066df3340af3100b14c3b7d7604b1b0991787514c34bb3625881f5e226"
    TMA_A = "512,8,1:512,8,1,1:512,8,1,1"
    TMA_C = "512,8,1:512,8,1,1:512,8,1,1"
    ARGS = [
        "arg=tma:a:3:0:%s" % TMA_A,
        "arg=tma:c:3:1:%s" % TMA_C,
        "arg=u32:0",
        "arg=u32:0",
    ]

    def _raw_words(self) -> Tuple[Dict[str, Any], List[int]]:
        raws = G._extract_kernel_raws(os.path.abspath(self.ELF))
        raw = raws[self.KERNEL]
        text = raw["text"]
        n = len(text) // 8
        return raw, list(struct.unpack("<%dQ" % n, text[:n * 8]))

    def _check_words(self, words: List[int],
                     raw: Optional[Dict[str, Any]] = None,
                     kernel: str = KERNEL) -> "G.Report":
        if raw is None:
            raw, _ = self._raw_words()
        rep = G.Report(self.KERNEL, "template", True)
        G._tp_check_gemm_ab0(kernel, words, raw, rep, require_meta=True)
        return rep

    def _plan(self, *, bufs: Optional[List[Tuple[str, int, str]]] = None,
              args: Optional[List[str]] = None,
              extra: Optional[str] = None) -> str:
        if bufs is None:
            bufs = [("a", 16384, "zero"), ("c", 16384, "zero")]
        if args is None:
            args = list(self.ARGS)
        if extra is None:
            extra = "block=512 dispatch=1 traversal=0 shared=0x20000"
        lines = ["buf %s %d %s" % b for b in bufs]
        lines.append("node n0 %s %s %s %s"
                     % (os.path.basename(self.ELF), self.KERNEL,
                        " ".join(args), extra))
        return self.tmpfile("ab0.plan", ("\n".join(lines) + "\n").encode())

    def test_registered_state(self) -> None:
        self.assertEqual(G._sha256_file(self.ELF), self.SHA)
        self.assertEqual(G._sha256_file(self.PLAN), self.PLAN_SHA)
        self.assertEqual(G.AB0_ELF_SHA256, self.SHA)
        self.assertEqual(G.AB0_PLAN_SHA256, self.PLAN_SHA)
        self.assertEqual(G.AB0_KERNEL, self.KERNEL)
        self.assertEqual(G.AB0_CONTRACT, "gemm_probe_ab0_f32")
        self.assertEqual(G.AB0_WORDS, 144)
        self.assertEqual(G.AB0_COMPARE_BYTES, 6144)
        self.assertIn(self.SHA, G.REVIEWED_P1_ELF_SHA256)
        self.assertIn(self.SHA, G.BASELINE_ELF_SHA256)
        self.assertIn(self.PLAN_SHA, G.BASELINE_PLAN_SHA256)
        self.assertNotIn(self.SHA, G.DEVICE_FAILED_ELF_SHA256)
        self.assertNotIn(self.PLAN_SHA, G.DEVICE_FAILED_PLAN_SHA256)
        self.assertEqual(G.TEMPLATE_ELF_CONTRACTS.get(self.SHA),
                         "gemm_probe_ab0_f32")
        self.assertIn("gemm_probe_ab0_f32", G.TEMPLATE_CONTRACTS)
        raw, words = self._raw_words()
        self.assertEqual(G._ab0_expected_words(), tuple(words))
        for code in ("PLAN_GEMM_AB0_ARGS",
                     "PLAN_GEMM_AB0_TMA",
                     "PLAN_GEMM_AB0_U32",
                     "PLAN_GEMM_AB0_BUFFER",
                     "PLAN_GEMM_AB0_LAUNCH",
                     "PLAN_GEMM_AB0_SHA"):
            self.assertIn(code, G.NONWAIVABLE_CODES)
        r = G.validate_elf(self.ELF, strict=True, waiver=True)
        self.assertTrue(r.ok, r.text())
        self.assertEqual(sum(f.count for f in r.warnings), 19)
        r = G.validate_elf(self.ELF, strict=True, waiver=False)
        self.assertFalse(r.ok, r.text())
        self.assertEqual(sum(f.count for f in r.errors), 19)
        t = G.validate_template_elf(self.ELF)
        self.assertTrue(t.ok, t.text())
        t = G.validate_template_elf(self.ELF, waiver=False)
        self.assertFalse(t.ok, t.text())
        self.assertFalse(any(f.code.startswith("TEMPLATE_")
                             for f in t.findings), t.text())
        p = G.validate_plan(self.PLAN, strict=True, waiver=True,
                            elf_root=os.path.dirname(self.ELF))
        self.assertTrue(p.ok, p.text())
        self.assertEqual(p.waived_count, 19)
        self.assertFalse(any(f.code.startswith("PLAN_GEMM_AB0_")
                             for f in p.findings), p.text())
        p = G.validate_plan(self.PLAN, strict=True, waiver=False,
                            elf_root=os.path.dirname(self.ELF))
        self.assertFalse(p.ok, p.text())
        self.assertEqual(sum(f.count for f in p.errors), 19)
        self.assertFalse(any(f.code.startswith("PLAN_GEMM_AB0_")
                             for f in p.findings), p.text())

    def test_negative_words(self) -> None:
        raw, base = self._raw_words()
        cases: List[Tuple[str, List[int]]] = []
        w = list(base); w[8] = G.TEMPLATE_NOP_WORD
        cases.append(("word8_d44_removed", w))
        w = list(base); w[37] = 0x70204F0200000800
        cases.append(("init_word_changed", w))
        w = list(base); w[35] ^= 1
        cases.append(("word35_changed", w))
        w = list(base); w[64] = G.TEMPLATE_NOP_WORD
        cases.append(("row0_a20_removed", w))
        w = list(base); w[85] = G.TEMPLATE_NOP_WORD
        cases.append(("row1_a20_removed", w))
        w = list(base); w[106] = G.TEMPLATE_NOP_WORD
        cases.append(("row2_a20_removed", w))
        w = list(base); w[110] = G.TEMPLATE_NOP_WORD
        cases.append(("post_marker_removed", w))
        w = list(base); w[114] = G.TEMPLATE_NOP_WORD
        cases.append(("cleanup_d44_removed", w))
        w = list(base); w[139] = G.TEMPLATE_NOP_WORD
        cases.append(("exit_removed", w))
        cases.append(("truncated", list(base)[:143]))
        cases.append(("extra_word", list(base) + [G.TEMPLATE_NOP_WORD]))
        for label, w in cases:
            rep = self._check_words(w)
            self.assertFalse(rep.ok, "%s unexpectedly passed" % label)
            self.assertTrue(any(f.code.startswith("TEMPLATE_")
                                for f in rep.errors),
                            "%s missing TEMPLATE_*: %s"
                            % (label, rep.text()))
        bad = dict(raw)
        bad["arg"] = raw["arg"][:-1] + bytes([raw["arg"][-1] ^ 1])
        rep = self._check_words(base, raw=bad)
        self.assertFalse(rep.ok)
        self.assertTrue(rep.has_code("TEMPLATE_META", "ERROR"), rep.text())
        rep = self._check_words(base, kernel="OtherKernel")
        self.assertFalse(rep.ok)
        self.assertTrue(rep.has_code("TEMPLATE_NAME", "ERROR"), rep.text())

    def test_old_variants_not_reclaimed(self) -> None:
        # Exact-SHA binding: S1i/S1d and static8 must not inherit the AB0
        # 144-word / 3-row contract or a name/prefix-based exemption.
        for old in (
                "69dc52d4201420cf186337b54ca09fef45370fbef7127b2971215fd4acd83515",
                "60fba30d6ee38ece3d16eeb4ec7a859c22f3b34453e3c29b3bb0816e50c0fe66",
                "61bfad37a38e5e5a8c14f56db9a8209d43247045590ced9482f29f7fffcf7cde"):
            self.assertNotEqual(old, self.SHA)
            self.assertNotEqual(G.TEMPLATE_ELF_CONTRACTS.get(old),
                                "gemm_probe_ab0_f32")
        self.assertNotEqual(G.AB0_CONTRACT, G.S1I_CONTRACT)

    def test_plan_fail_closed(self) -> None:
        root = os.path.dirname(self.ELF)

        def check(label: str, expect: str, **kw: Any) -> None:
            r = G.validate_plan(self._plan(**kw), strict=True, waiver=True,
                                elf_root=root)
            self.assertFalse(r.ok, "%s passed\n%s" % (label, r.text()))
            self.assertTrue(r.has_code(expect, "ERROR", waived=False),
                            "%s missing %s\n%s"
                            % (label, expect, r.text()))

        check("plan_sha_synthetic", "PLAN_GEMM_AB0_SHA")
        check("short_args", "PLAN_GEMM_AB0_ARGS",
              args=list(self.ARGS[:3]))
        check("extra_args", "PLAN_GEMM_AB0_ARGS",
              args=list(self.ARGS) + ["arg=u32:0"])
        check("box_rows", "PLAN_GEMM_AB0_TMA",
              args=["arg=tma:a:3:0:512,4,1:512,4,1,1:512,4,1,1",
                    self.ARGS[1], self.ARGS[2], self.ARGS[3]])
        check("u32_value", "PLAN_GEMM_AB0_U32",
              args=[self.ARGS[0], self.ARGS[1], "arg=u32:0", "arg=u32:1"])
        check("small_buffer", "PLAN_GEMM_AB0_BUFFER",
              bufs=[("a", 8192, "zero"), ("c", 16384, "zero")])
        check("launch_block", "PLAN_GEMM_AB0_LAUNCH",
              extra="block=256 dispatch=1 traversal=0 shared=0x20000")
        check("shared", "PLAN_GEMM_AB0_LAUNCH",
              extra="block=512 dispatch=1 traversal=0 shared=0x10000")


class TestGemmStaticAb1aPolicy(_TmpMixin, unittest.TestCase):
    """P-G1-AB1a A-window 4-byte uniform broadcast probe (kc-asm;
    kc-guard3 2026-12-24).

    Exact ELF/plan SHAs are registered with device NOT RUN.  The new
    combination is the T=9 4-byte uniform offset inside the A window
    (0x800+4*m), two TMA descriptors / four args, and eight C row stores
    (16384 B compared).  The template contract is exact-SHA-only and the
    plan hook is non-waivable.
    """

    ELF = P("artifacts", "xmnpu", "p2gemm_static", "ab1",
            "probe_ProbeGemmAb1aM8K1N512F32_85a8761e4e.elf")
    PLAN = P("artifacts", "xmnpu", "p2gemm_static", "ab1",
             "gemm_ab1a_m8k1n512.xkg")
    KERNEL = "ProbeGemmAb1aM8K1N512F32"
    SHA = "85a8761e4e7eea9598693b8e630475fe93e6f231a3cf02bbb67a841172258355"
    PLAN_SHA = "af07251ac636c0af3e2f62cc7d0356cdae748a9b35fc3e14b1462ce4b6cf3e45"
    TMA_A = "512,8,1:512,8,1,1:512,8,1,1"
    TMA_C = "512,8,1:512,8,1,1:512,8,1,1"
    ARGS = [
        "arg=tma:a:3:0:%s" % TMA_A,
        "arg=tma:c:3:1:%s" % TMA_C,
        "arg=u32:0",
        "arg=u32:0",
    ]

    def _raw_words(self) -> Tuple[Dict[str, Any], List[int]]:
        raws = G._extract_kernel_raws(os.path.abspath(self.ELF))
        raw = raws[self.KERNEL]
        text = raw["text"]
        n = len(text) // 8
        return raw, list(struct.unpack("<%dQ" % n, text[:n * 8]))

    def _check_words(self, words: List[int],
                     raw: Optional[Dict[str, Any]] = None,
                     kernel: str = KERNEL) -> "G.Report":
        if raw is None:
            raw, _ = self._raw_words()
        rep = G.Report(self.KERNEL, "template", True)
        G._tp_check_gemm_ab1a(kernel, words, raw, rep, require_meta=True)
        return rep

    def _plan(self, *, bufs: Optional[List[Tuple[str, int, str]]] = None,
              args: Optional[List[str]] = None,
              extra: Optional[str] = None) -> str:
        if bufs is None:
            bufs = [("a", 16384, "zero"), ("c", 16384, "zero")]
        if args is None:
            args = list(self.ARGS)
        if extra is None:
            extra = "block=512 dispatch=1 traversal=0 shared=0x20000"
        lines = ["buf %s %d %s" % b for b in bufs]
        lines.append("node n0 %s %s %s %s"
                     % (os.path.basename(self.ELF), self.KERNEL,
                        " ".join(args), extra))
        return self.tmpfile("ab1a.plan", ("\n".join(lines) + "\n").encode())

    def test_registered_state(self) -> None:
        self.assertEqual(G._sha256_file(self.ELF), self.SHA)
        self.assertEqual(G._sha256_file(self.PLAN), self.PLAN_SHA)
        self.assertEqual(G.AB1A_ELF_SHA256, self.SHA)
        self.assertEqual(G.AB1A_PLAN_SHA256, self.PLAN_SHA)
        self.assertEqual(G.AB1A_KERNEL, self.KERNEL)
        self.assertEqual(G.AB1A_CONTRACT, "gemm_probe_ab1a_f32")
        self.assertEqual(G.AB1A_WORDS, 192)
        self.assertEqual(G.AB1A_COMPARE_BYTES, 16384)
        self.assertEqual(G.AB1A_T9_POSITIONS,
                         (51, 64, 77, 90, 103, 116, 129, 142))
        self.assertIn(self.SHA, G.REVIEWED_P1_ELF_SHA256)
        self.assertIn(self.SHA, G.BASELINE_ELF_SHA256)
        self.assertIn(self.PLAN_SHA, G.BASELINE_PLAN_SHA256)
        self.assertNotIn(self.SHA, G.DEVICE_FAILED_ELF_SHA256)
        self.assertNotIn(self.PLAN_SHA, G.DEVICE_FAILED_PLAN_SHA256)
        self.assertEqual(G.TEMPLATE_ELF_CONTRACTS.get(self.SHA),
                         "gemm_probe_ab1a_f32")
        self.assertIn("gemm_probe_ab1a_f32", G.TEMPLATE_CONTRACTS)
        raw, words = self._raw_words()
        self.assertEqual(G._ab1a_expected_words(), tuple(words))
        self.assertEqual(tuple(i for i, w in enumerate(words)
                               if G._decode_word(w)["op"] == 0xA00),
                         G.AB1A_A00_POSITIONS)
        self.assertEqual(tuple(i for i, w in enumerate(words)
                               if G._decode_word(w)["op"] == 0xA20),
                         G.AB1A_A20_POSITIONS)
        for code in ("PLAN_GEMM_AB1A_ARGS",
                     "PLAN_GEMM_AB1A_TMA",
                     "PLAN_GEMM_AB1A_U32",
                     "PLAN_GEMM_AB1A_BUFFER",
                     "PLAN_GEMM_AB1A_LAUNCH",
                     "PLAN_GEMM_AB1A_SHA"):
            self.assertIn(code, G.NONWAIVABLE_CODES)
        r = G.validate_elf(self.ELF, strict=True, waiver=True)
        self.assertTrue(r.ok, r.text())
        self.assertEqual(sum(f.count for f in r.warnings), 26)
        r = G.validate_elf(self.ELF, strict=True, waiver=False)
        self.assertFalse(r.ok, r.text())
        self.assertEqual(sum(f.count for f in r.errors), 26)
        t = G.validate_template_elf(self.ELF)
        self.assertTrue(t.ok, t.text())
        t = G.validate_template_elf(self.ELF, waiver=False)
        self.assertFalse(t.ok, t.text())
        self.assertFalse(any(f.code.startswith("TEMPLATE_")
                             for f in t.findings), t.text())
        p = G.validate_plan(self.PLAN, strict=True, waiver=True,
                            elf_root=os.path.dirname(self.ELF))
        self.assertTrue(p.ok, p.text())
        self.assertEqual(p.waived_count, 26)
        self.assertFalse(any(f.code.startswith("PLAN_GEMM_AB1A_")
                             for f in p.findings), p.text())
        p = G.validate_plan(self.PLAN, strict=True, waiver=False,
                            elf_root=os.path.dirname(self.ELF))
        self.assertFalse(p.ok, p.text())
        self.assertEqual(sum(f.count for f in p.errors), 26)
        self.assertFalse(any(f.code.startswith("PLAN_GEMM_AB1A_")
                             for f in p.findings), p.text())

    def test_negative_words(self) -> None:
        raw, base = self._raw_words()
        cases: List[Tuple[str, List[int]]] = []
        w = list(base); w[8] = G.TEMPLATE_NOP_WORD
        cases.append(("word8_d44_removed", w))
        w = list(base); w[37] = 0x70204F0200000800
        cases.append(("init_word_changed", w))
        w = list(base); w[47] = 0x70209F0200000804
        cases.append(("row0_T9_offset_changed", w))
        w = list(base); w[51] = 0xA000300004105000
        cases.append(("row0_T9_changed_to_T5", w))
        w = list(base); w[56] = G.TEMPLATE_NOP_WORD
        cases.append(("row0_a20_removed", w))
        w = list(base); w[147] = G.TEMPLATE_NOP_WORD
        cases.append(("row7_a20_removed", w))
        w = list(base); w[148] = G.TEMPLATE_NOP_WORD
        cases.append(("row7_store_wait_removed", w))
        w = list(base); w[151] = G.TEMPLATE_NOP_WORD
        cases.append(("post_marker_removed", w))
        w = list(base); w[155] = G.TEMPLATE_NOP_WORD
        cases.append(("cleanup_d44_removed", w))
        w = list(base); w[180] = G.TEMPLATE_NOP_WORD
        cases.append(("exit_removed", w))
        cases.append(("truncated", list(base)[:191]))
        cases.append(("extra_word", list(base) + [G.TEMPLATE_NOP_WORD]))
        for label, w in cases:
            rep = self._check_words(w)
            self.assertFalse(rep.ok, "%s unexpectedly passed" % label)
            self.assertTrue(any(f.code.startswith("TEMPLATE_")
                                for f in rep.errors),
                            "%s missing TEMPLATE_*: %s"
                            % (label, rep.text()))
        bad = dict(raw)
        bad["arg"] = raw["arg"][:-1] + bytes([raw["arg"][-1] ^ 1])
        rep = self._check_words(base, raw=bad)
        self.assertFalse(rep.ok)
        self.assertTrue(rep.has_code("TEMPLATE_META", "ERROR"), rep.text())
        rep = self._check_words(base, kernel="OtherKernel")
        self.assertFalse(rep.ok)
        self.assertTrue(rep.has_code("TEMPLATE_NAME", "ERROR"), rep.text())

    def test_old_variants_not_reclaimed(self) -> None:
        # Exact-SHA binding: S1i/AB0/static8/S1h and the T=9 rowparam ELF
        # must not inherit the AB1a contract or a name/prefix exemption.
        for old in (
                "69dc52d4201420cf186337b54ca09fef45370fbef7127b2971215fd4acd83515",
                "30b9ed37007321ec4c75e4049c321a0872f89b00ddf5e254e21bc82215897235",
                "61bfad37a38e5e5a8c14f56db9a8209d43247045590ced9482f29f7fffcf7cde",
                "2197820fd97f47f68450099956bb79bbe4064f7579e8b56f61195235f52a9b42",
                "c25b43fba28c74cd3257524aba5a2b985c1caa09b1a4bd54197408245e78cac9"):
            self.assertNotEqual(old, self.SHA)
            self.assertNotEqual(G.TEMPLATE_ELF_CONTRACTS.get(old),
                                "gemm_probe_ab1a_f32")
        self.assertNotEqual(G.AB1A_CONTRACT, G.S1I_CONTRACT)
        self.assertNotEqual(G.AB1A_CONTRACT, G.AB0_CONTRACT)

    def test_plan_fail_closed(self) -> None:
        root = os.path.dirname(self.ELF)

        def check(label: str, expect: str, **kw: Any) -> None:
            r = G.validate_plan(self._plan(**kw), strict=True, waiver=True,
                                elf_root=root)
            self.assertFalse(r.ok, "%s passed\n%s" % (label, r.text()))
            self.assertTrue(r.has_code(expect, "ERROR", waived=False),
                            "%s missing %s\n%s"
                            % (label, expect, r.text()))

        check("plan_sha_synthetic", "PLAN_GEMM_AB1A_SHA")
        check("short_args", "PLAN_GEMM_AB1A_ARGS",
              args=list(self.ARGS[:3]))
        check("extra_args", "PLAN_GEMM_AB1A_ARGS",
              args=list(self.ARGS) + ["arg=u32:0"])
        check("box_rows", "PLAN_GEMM_AB1A_TMA",
              args=["arg=tma:a:3:0:512,4,1:512,4,1,1:512,4,1,1",
                    self.ARGS[1], self.ARGS[2], self.ARGS[3]])
        check("u32_value", "PLAN_GEMM_AB1A_U32",
              args=[self.ARGS[0], self.ARGS[1], "arg=u32:0", "arg=u32:1"])
        check("small_buffer", "PLAN_GEMM_AB1A_BUFFER",
              bufs=[("a", 8192, "zero"), ("c", 16384, "zero")])
        check("launch_block", "PLAN_GEMM_AB1A_LAUNCH",
              extra="block=256 dispatch=1 traversal=0 shared=0x20000")
        check("shared", "PLAN_GEMM_AB1A_LAUNCH",
              extra="block=512 dispatch=1 traversal=0 shared=0x10000")


class TestGemmStaticAb1bPolicy(_TmpMixin, unittest.TestCase):
    """P-G1-AB1b K=7 static sequential accumulation probe (kc-elem;
    kc-guard3 2026-12-24).

    Exact ELF/plan SHAs are registered with device NOT RUN.  The new
    combination is eight 61-word row groups, each with seven T=4 B-row
    loads and seven T=9 A-scalar 4-byte uniform loads, sync4 low=0 waits,
    MUL/ADD accumulation into v1, and then one a20 T=8 C-row store plus
    sync4 low=0x7000 wait.  All eight C rows are written (16384 B compared).
    """

    ELF = P("artifacts", "xmnpu", "p2gemm_static", "ab1b",
            "probe_ProbeGemmAb1bM8K7N512F32_6ee0522ecf.elf")
    PLAN = P("artifacts", "xmnpu", "p2gemm_static", "ab1b",
             "gemm_ab1b_m8k7n512.xkg")
    KERNEL = "ProbeGemmAb1bM8K7N512F32"
    SHA = "6ee0522ecf93c92ab61fedfb5a4414cadc5d93f2c4ccf9dbeb51d5958f038115"
    PLAN_SHA = "32f90eb3312097e0157f8f7edf4c694cfbb4a89effd08e9c2d2d766d6a7a9135"
    TMA_A = "512,8,1:512,8,1,1:512,8,1,1"
    TMA_C = "512,8,1:512,8,1,1:512,8,1,1"
    ARGS = [
        "arg=tma:a:3:0:%s" % TMA_A,
        "arg=tma:c:3:1:%s" % TMA_C,
        "arg=u32:0",
        "arg=u32:0",
    ]

    def _raw_words(self) -> Tuple[Dict[str, Any], List[int]]:
        raws = G._extract_kernel_raws(os.path.abspath(self.ELF))
        raw = raws[self.KERNEL]
        text = raw["text"]
        n = len(text) // 8
        return raw, list(struct.unpack("<%dQ" % n, text[:n * 8]))

    def _check_words(self, words: List[int],
                     raw: Optional[Dict[str, Any]] = None,
                     kernel: str = KERNEL) -> "G.Report":
        if raw is None:
            raw, _ = self._raw_words()
        rep = G.Report(self.KERNEL, "template", True)
        G._tp_check_gemm_ab1b(kernel, words, raw, rep, require_meta=True)
        return rep

    def _plan(self, *, bufs: Optional[List[Tuple[str, int, str]]] = None,
              args: Optional[List[str]] = None,
              extra: Optional[str] = None) -> str:
        if bufs is None:
            bufs = [("a", 16384, "zero"), ("c", 16384, "zero")]
        if args is None:
            args = list(self.ARGS)
        if extra is None:
            extra = "block=512 dispatch=1 traversal=0 shared=0x20000"
        lines = ["buf %s %d %s" % b for b in bufs]
        lines.append("node n0 %s %s %s %s"
                     % (os.path.basename(self.ELF), self.KERNEL,
                        " ".join(args), extra))
        return self.tmpfile("ab1b.plan", ("\n".join(lines) + "\n").encode())

    def test_registered_state(self) -> None:
        self.assertEqual(G._sha256_file(self.ELF), self.SHA)
        self.assertEqual(G._sha256_file(self.PLAN), self.PLAN_SHA)
        self.assertEqual(G.AB1B_ELF_SHA256, self.SHA)
        self.assertEqual(G.AB1B_PLAN_SHA256, self.PLAN_SHA)
        self.assertEqual(G.AB1B_KERNEL, self.KERNEL)
        self.assertEqual(G.AB1B_CONTRACT, "gemm_probe_ab1b_f32")
        self.assertEqual(G.AB1B_WORDS, 576)
        self.assertEqual(G.AB1B_COMPARE_BYTES, 16384)
        self.assertEqual(G.AB1B_A00_POSITIONS,
                         tuple(sorted(G.AB1B_T4_POSITIONS
                                      + G.AB1B_T9_POSITIONS)))
        self.assertEqual(G.AB1B_A20_POSITIONS,
                         tuple(104 + 61 * m for m in range(8)))
        self.assertIn(self.SHA, G.REVIEWED_P1_ELF_SHA256)
        self.assertIn(self.SHA, G.BASELINE_ELF_SHA256)
        self.assertIn(self.PLAN_SHA, G.BASELINE_PLAN_SHA256)
        self.assertNotIn(self.SHA, G.DEVICE_FAILED_ELF_SHA256)
        self.assertNotIn(self.PLAN_SHA, G.DEVICE_FAILED_PLAN_SHA256)
        self.assertEqual(G.TEMPLATE_ELF_CONTRACTS.get(self.SHA),
                         "gemm_probe_ab1b_f32")
        self.assertIn("gemm_probe_ab1b_f32", G.TEMPLATE_CONTRACTS)
        raw, words = self._raw_words()
        self.assertEqual(G._ab1b_expected_words(), tuple(words))
        self.assertEqual(tuple(i for i, w in enumerate(words)
                               if G._decode_word(w)["op"] == 0xA00),
                         G.AB1B_A00_POSITIONS)
        self.assertEqual(tuple(i for i, w in enumerate(words)
                               if G._decode_word(w)["op"] == 0xA20),
                         G.AB1B_A20_POSITIONS)
        for code in ("PLAN_GEMM_AB1B_ARGS",
                     "PLAN_GEMM_AB1B_TMA",
                     "PLAN_GEMM_AB1B_U32",
                     "PLAN_GEMM_AB1B_BUFFER",
                     "PLAN_GEMM_AB1B_LAUNCH",
                     "PLAN_GEMM_AB1B_SHA"):
            self.assertIn(code, G.NONWAIVABLE_CODES)
        r = G.validate_elf(self.ELF, strict=True, waiver=True)
        self.assertTrue(r.ok, r.text())
        self.assertEqual(sum(f.count for f in r.warnings), 74)
        r = G.validate_elf(self.ELF, strict=True, waiver=False)
        self.assertFalse(r.ok, r.text())
        self.assertEqual(sum(f.count for f in r.errors), 74)
        t = G.validate_template_elf(self.ELF)
        self.assertTrue(t.ok, t.text())
        t = G.validate_template_elf(self.ELF, waiver=False)
        self.assertFalse(t.ok, t.text())
        self.assertFalse(any(f.code.startswith("TEMPLATE_")
                             for f in t.findings), t.text())
        p = G.validate_plan(self.PLAN, strict=True, waiver=True,
                            elf_root=os.path.dirname(self.ELF))
        self.assertTrue(p.ok, p.text())
        self.assertEqual(p.waived_count, 74)
        self.assertFalse(any(f.code.startswith("PLAN_GEMM_AB1B_")
                             for f in p.findings), p.text())
        p = G.validate_plan(self.PLAN, strict=True, waiver=False,
                            elf_root=os.path.dirname(self.ELF))
        self.assertFalse(p.ok, p.text())
        self.assertEqual(sum(f.count for f in p.errors), 74)
        self.assertFalse(any(f.code.startswith("PLAN_GEMM_AB1B_")
                             for f in p.findings), p.text())

    def test_negative_words(self) -> None:
        raw, base = self._raw_words()
        cases: List[Tuple[str, List[int]]] = []
        w = list(base); w[8] = G.TEMPLATE_NOP_WORD
        cases.append(("word8_d44_removed", w))
        w = list(base); w[37] = 0x70204F0200000800
        cases.append(("init_word_changed", w))
        w = list(base); w[52] = 0x70209F0200001004
        cases.append(("row0_T9_offset_changed", w))
        w = list(base); w[52] = 0xA000300004105000
        cases.append(("row0_T9_changed_to_T5", w))
        w = list(base); w[104] = G.TEMPLATE_NOP_WORD
        cases.append(("row0_a20_removed", w))
        w = list(base); w[531] = G.TEMPLATE_NOP_WORD
        cases.append(("row7_a20_removed", w))
        w = list(base); w[532] = G.TEMPLATE_NOP_WORD
        cases.append(("row7_store_wait_removed", w))
        w = list(base); w[535] = G.TEMPLATE_NOP_WORD
        cases.append(("post_marker_removed", w))
        w = list(base); w[539] = G.TEMPLATE_NOP_WORD
        cases.append(("cleanup_d44_removed", w))
        w = list(base); w[564] = G.TEMPLATE_NOP_WORD
        cases.append(("exit_removed", w))
        w = list(base); w[8] = 0xD02FAF1300006004
        cases.append(("count_read_injected", w))
        cases.append(("truncated", list(base)[:575]))
        cases.append(("extra_word", list(base) + [G.TEMPLATE_NOP_WORD]))
        for label, w in cases:
            rep = self._check_words(w)
            self.assertFalse(rep.ok, "%s unexpectedly passed" % label)
            self.assertTrue(any(f.code.startswith("TEMPLATE_")
                                for f in rep.errors),
                            "%s missing TEMPLATE_*: %s"
                            % (label, rep.text()))
        bad = dict(raw)
        bad["arg"] = raw["arg"][:-1] + bytes([raw["arg"][-1] ^ 1])
        rep = self._check_words(base, raw=bad)
        self.assertFalse(rep.ok)
        self.assertTrue(rep.has_code("TEMPLATE_META", "ERROR"), rep.text())
        rep = self._check_words(base, kernel="OtherKernel")
        self.assertFalse(rep.ok)
        self.assertTrue(rep.has_code("TEMPLATE_NAME", "ERROR"), rep.text())

    def test_old_variants_not_reclaimed(self) -> None:
        # Exact-SHA binding: S1i/AB0/AB1a/static8/S1h and the T=9 rowparam
        # ELF must not inherit the AB1b contract or a name/prefix exemption.
        for old in (
                "69dc52d4201420cf186337b54ca09fef45370fbef7127b2971215fd4acd83515",
                "30b9ed37007321ec4c75e4049c321a0872f89b00ddf5e254e21bc82215897235",
                "85a8761e4e7eea9598693b8e630475fe93e6f231a3cf02bbb67a841172258355",
                "61bfad37a38e5e5a8c14f56db9a8209d43247045590ced9482f29f7fffcf7cde",
                "2197820fd97f47f68450099956bb79bbe4064f7579e8b56f61195235f52a9b42",
                "c25b43fba28c74cd3257524aba5a2b985c1caa09b1a4bd54197408245e78cac9"):
            self.assertNotEqual(old, self.SHA)
            self.assertNotEqual(G.TEMPLATE_ELF_CONTRACTS.get(old),
                                "gemm_probe_ab1b_f32")
        self.assertNotEqual(G.AB1B_CONTRACT, G.AB1A_CONTRACT)
        self.assertNotEqual(G.AB1B_CONTRACT, G.AB0_CONTRACT)
        self.assertNotEqual(G.AB1B_CONTRACT, G.S1I_CONTRACT)

    def test_plan_fail_closed(self) -> None:
        root = os.path.dirname(self.ELF)

        def check(label: str, expect: str, **kw: Any) -> None:
            r = G.validate_plan(self._plan(**kw), strict=True, waiver=True,
                                elf_root=root)
            self.assertFalse(r.ok, "%s passed\n%s" % (label, r.text()))
            self.assertTrue(r.has_code(expect, "ERROR", waived=False),
                            "%s missing %s\n%s"
                            % (label, expect, r.text()))

        check("plan_sha_synthetic", "PLAN_GEMM_AB1B_SHA")
        check("short_args", "PLAN_GEMM_AB1B_ARGS",
              args=list(self.ARGS[:3]))
        check("extra_args", "PLAN_GEMM_AB1B_ARGS",
              args=list(self.ARGS) + ["arg=u32:0"])
        check("box_rows", "PLAN_GEMM_AB1B_TMA",
              args=["arg=tma:a:3:0:512,4,1:512,4,1,1:512,4,1,1",
                    self.ARGS[1], self.ARGS[2], self.ARGS[3]])
        check("u32_value", "PLAN_GEMM_AB1B_U32",
              args=[self.ARGS[0], self.ARGS[1], "arg=u32:0", "arg=u32:1"])
        check("u64_count", "PLAN_GEMM_AB1B_U32",
              args=[self.ARGS[0], self.ARGS[1], "arg=u64:1", self.ARGS[3]])
        check("small_buffer", "PLAN_GEMM_AB1B_BUFFER",
              bufs=[("a", 8192, "zero"), ("c", 16384, "zero")])
        check("launch_block", "PLAN_GEMM_AB1B_LAUNCH",
              extra="block=256 dispatch=1 traversal=0 shared=0x20000")
        check("shared", "PLAN_GEMM_AB1B_LAUNCH",
              extra="block=512 dispatch=1 traversal=0 shared=0x10000")


class TestGemmStaticAb2aPolicy(_TmpMixin, unittest.TestCase):
    """P-G1-AB2a 3-descriptor DemoAdd GEMM probe (kc-elem; kc-guard3
    2026-12-24).

    Exact ELF/plan SHAs are registered with device NOT RUN.  The contract is
    exact-SHA-only and locks the DemoAdd 3-descriptor prefix/suffix, d44 at
    12/75 (word8 is the DemoAdd load-config word, NOT the unary d44 gate),
    128 words, 3 TMA + 3 u32:0 args, box 512x1 with tensor rows 8,
    dispatch=8, the 5-line subbuf layout, and all 8 C rows (16384 B).
    """

    ELF = P("artifacts", "xmnpu", "p2gemm_static", "ab2",
            "probe_ProbeGemmAb2aM8K1N512F32_7cca64e1d8.elf")
    PLAN = P("artifacts", "xmnpu", "p2gemm_static", "ab2",
             "gemm_ab2a_m8k1n512.xkg")
    KERNEL = "ProbeGemmAb2aM8K1N512F32"
    SHA = "7cca64e1d8b31eedfc6fdec9320315866d7d905ffd7709cbc85ccb433ef4f395"
    PLAN_SHA = "ac50c5c53aff34feed7c3c5f92c9560b72b9afae11b88ff889c349c3c87814ed"
    TMA = "512,1,1:512,8,1,1:512,1,1,1"
    ARGS = [
        "arg=tma:a:3:0:%s" % TMA,
        "arg=tma:b:3:1:%s" % TMA,
        "arg=tma:c:3:2:%s" % TMA,
        "arg=u32:0",
        "arg=u32:0",
        "arg=u32:0",
    ]

    def _raw_words(self) -> Tuple[Dict[str, Any], List[int]]:
        raws = G._extract_kernel_raws(os.path.abspath(self.ELF))
        raw = raws[self.KERNEL]
        text = raw["text"]
        n = len(text) // 8
        return raw, list(struct.unpack("<%dQ" % n, text[:n * 8]))

    def _check_words(self, words: List[int],
                     raw: Optional[Dict[str, Any]] = None,
                     kernel: str = KERNEL) -> "G.Report":
        if raw is None:
            raw, _ = self._raw_words()
        rep = G.Report(self.KERNEL, "template", True)
        G._tp_check_gemm_ab2a(kernel, words, raw, rep, require_meta=True)
        return rep

    def _plan(self, *, parent_size: int = 32768,
              a_size: int = 16384, b_size: int = 16384,
              a_off: int = 0, b_off: int = 16384,
              c_size: int = 16384,
              args: Optional[List[str]] = None,
              extra: Optional[str] = None,
              node_id: str = "n0",
              extra_buf: Optional[str] = None) -> str:
        if args is None:
            args = list(self.ARGS)
        if extra is None:
            extra = "block=512 dispatch=8 traversal=0 shared=0x20000"
        lines = [
            "buf ab %d zero" % parent_size,
            "subbuf a ab %d %d" % (a_off, a_size),
            "subbuf b ab %d %d" % (b_off, b_size),
            "buf c %d zero" % c_size,
        ]
        if extra_buf is not None:
            lines.append(extra_buf)
        lines.append("node %s %s %s %s %s"
                     % (node_id, os.path.basename(self.ELF), self.KERNEL,
                        " ".join(args), extra))
        return self.tmpfile("ab2.plan", ("\n".join(lines) + "\n").encode())

    def test_registered_state(self) -> None:
        self.assertEqual(G._sha256_file(self.ELF), self.SHA)
        self.assertEqual(G._sha256_file(self.PLAN), self.PLAN_SHA)
        self.assertEqual(G.AB2A_ELF_SHA256, self.SHA)
        self.assertEqual(G.AB2A_PLAN_SHA256, self.PLAN_SHA)
        self.assertEqual(G.AB2A_KERNEL, self.KERNEL)
        self.assertEqual(G.AB2A_CONTRACT, "gemm_probe_ab2a_3desc_f32")
        self.assertEqual(G.AB2A_WORDS, 128)
        self.assertEqual(G.AB2A_COMPARE_BYTES, 16384)
        self.assertEqual(G.AB2A_D44_POSITIONS, (12, 75))
        self.assertEqual(G.AB2A_MARKER_POSITIONS, (54, 71))
        self.assertEqual(G.AB2A_A00_POSITIONS, (58, 61))
        self.assertEqual(G.AB2A_A20_POSITIONS, (68,))
        self.assertIn(self.SHA, G.REVIEWED_P1_ELF_SHA256)
        self.assertIn(self.SHA, G.BASELINE_ELF_SHA256)
        self.assertIn(self.PLAN_SHA, G.BASELINE_PLAN_SHA256)
        self.assertNotIn(self.SHA, G.DEVICE_FAILED_ELF_SHA256)
        self.assertNotIn(self.PLAN_SHA, G.DEVICE_FAILED_PLAN_SHA256)
        self.assertEqual(G.TEMPLATE_ELF_CONTRACTS.get(self.SHA),
                         G.AB2A_CONTRACT)
        self.assertIn(G.AB2A_CONTRACT, G.TEMPLATE_CONTRACTS)
        raw, words = self._raw_words()
        self.assertEqual(G._ab2a_expected_words(), tuple(words))
        self.assertEqual(len(words), 128)
        for code in ("PLAN_GEMM_AB2A_ARGS",
                     "PLAN_GEMM_AB2A_TMA",
                     "PLAN_GEMM_AB2A_U32",
                     "PLAN_GEMM_AB2A_BUFFER",
                     "PLAN_GEMM_AB2A_LAUNCH",
                     "PLAN_GEMM_AB2A_SHA",
                     "PLAN_GEMM_AB2A_LAYOUT"):
            self.assertIn(code, G.NONWAIVABLE_CODES)
        r = G.validate_elf(self.ELF, strict=True, waiver=True)
        self.assertTrue(r.ok, r.text())
        self.assertEqual(sum(f.count for f in r.warnings), 11)
        r = G.validate_elf(self.ELF, strict=True, waiver=False)
        self.assertFalse(r.ok, r.text())
        self.assertEqual(sum(f.count for f in r.errors), 11)
        t = G.validate_template_elf(self.ELF)
        self.assertTrue(t.ok, t.text())
        t = G.validate_template_elf(self.ELF, waiver=False)
        self.assertFalse(t.ok, t.text())
        self.assertFalse(any(f.code.startswith("TEMPLATE_")
                             for f in t.findings), t.text())
        p = G.validate_plan(self.PLAN, strict=True, waiver=True,
                            elf_root=os.path.dirname(self.ELF))
        self.assertTrue(p.ok, p.text())
        self.assertEqual(p.waived_count, 11)
        self.assertFalse(any(f.code.startswith("PLAN_GEMM_AB2A_")
                             for f in p.findings), p.text())
        p = G.validate_plan(self.PLAN, strict=True, waiver=False,
                            elf_root=os.path.dirname(self.ELF))
        self.assertFalse(p.ok, p.text())
        self.assertEqual(sum(f.count for f in p.errors), 11)
        self.assertFalse(any(f.code.startswith("PLAN_GEMM_AB2A_")
                             for f in p.findings), p.text())

    def test_negative_words(self) -> None:
        raw, base = self._raw_words()
        cases: List[Tuple[str, List[int]]] = []
        w = list(base); w[8] = G.TEMPLATE_NOP_WORD
        cases.append(("word8_load_config_changed", w))
        w = list(base); w[12] = G.TEMPLATE_NOP_WORD
        cases.append(("d44_12_removed", w))
        w = list(base); w[75] = G.TEMPLATE_NOP_WORD
        cases.append(("d44_75_removed", w))
        w = list(base); w[55] ^= 1
        cases.append(("body_start_changed", w))
        w = list(base); w[58] = 0xA000200004102000
        cases.append(("t9_changed_to_t2", w))
        w = list(base); w[61] = 0xA000300004109000
        cases.append(("t2_changed_to_t9", w))
        w = list(base); w[68] = G.TEMPLATE_NOP_WORD
        cases.append(("a20_removed", w))
        w = list(base); w[54] = G.TEMPLATE_NOP_WORD
        cases.append(("marker54_removed", w))
        w = list(base); w[71] = G.TEMPLATE_NOP_WORD
        cases.append(("marker71_removed", w))
        w = list(base); w[100] = G.TEMPLATE_NOP_WORD
        cases.append(("exit_removed", w))
        w = list(base); w[55] = 0xD02FAF1300006004
        cases.append(("count_read_inserted", w))
        w = list(base); w[54] = 0xD4C00F0200000000
        cases.append(("d4c02_marker", w))
        cases.append(("truncated", list(base)[:127]))
        cases.append(("extra_word", list(base) + [G.TEMPLATE_NOP_WORD]))
        for label, w in cases:
            rep = self._check_words(w)
            self.assertFalse(rep.ok, "%s unexpectedly passed" % label)
            self.assertTrue(any(f.code.startswith("TEMPLATE_")
                                for f in rep.errors),
                            "%s missing TEMPLATE_*: %s"
                            % (label, rep.text()))
        bad = dict(raw)
        bad["arg"] = raw["arg"][:-1] + bytes([raw["arg"][-1] ^ 1])
        rep = self._check_words(base, raw=bad)
        self.assertFalse(rep.ok)
        self.assertTrue(rep.has_code("TEMPLATE_META", "ERROR"), rep.text())
        rep = self._check_words(base, kernel="OtherKernel")
        self.assertFalse(rep.ok)
        self.assertTrue(rep.has_code("TEMPLATE_NAME", "ERROR"), rep.text())

    def test_old_variants_not_reclaimed(self) -> None:
        for old in (
                "85a8761e4e7eea9598693b8e630475fe93e6f231a3cf02bbb67a841172258355",
                "6ee0522ecf93c92ab61fedfb5a4414cadc5d93f2c4ccf9dbeb51d5958f038115",
                "30b9ed37007321ec4c75e4049c321a0872f89b00ddf5e254e21bc82215897235",
                "69dc52d4201420cf186337b54ca09fef45370fbef7127b2971215fd4acd83515",
                "61bfad37a38e5e5a8c14f56db9a8209d43247045590ced9482f29f7fffcf7cde"):
            self.assertNotEqual(old, self.SHA)
            self.assertNotEqual(G.TEMPLATE_ELF_CONTRACTS.get(old),
                                G.AB2A_CONTRACT)
        self.assertNotEqual(G.AB2A_CONTRACT, G.AB1B_CONTRACT)
        self.assertNotEqual(G.AB2A_CONTRACT, G.AB1A_CONTRACT)
        self.assertNotEqual(G.AB2A_CONTRACT, G.S1I_CONTRACT)

    def test_plan_fail_closed(self) -> None:
        root = os.path.dirname(self.ELF)

        def check(label: str, expect: str, **kw: Any) -> None:
            r = G.validate_plan(self._plan(**kw), strict=True, waiver=True,
                                elf_root=root)
            self.assertFalse(r.ok, "%s passed\n%s" % (label, r.text()))
            self.assertTrue(r.has_code(expect, "ERROR", waived=False),
                            "%s missing %s\n%s"
                            % (label, expect, r.text()))

        check("plan_sha_synthetic", "PLAN_GEMM_AB2A_SHA")
        check("short_args", "PLAN_GEMM_AB2A_ARGS",
              args=list(self.ARGS[:5]))
        check("extra_args", "PLAN_GEMM_AB2A_ARGS",
              args=list(self.ARGS) + ["arg=u32:0"])
        check("tma_gid", "PLAN_GEMM_AB2A_TMA",
              args=[self.ARGS[0],
                    "arg=tma:b:3:2:%s" % self.TMA,
                    self.ARGS[2], self.ARGS[3], self.ARGS[4],
                    self.ARGS[5]])
        check("box_rows", "PLAN_GEMM_AB2A_TMA",
              args=["arg=tma:a:3:0:512,1,1:512,4,1,1:512,1,1,1",
                    self.ARGS[1], self.ARGS[2], self.ARGS[3],
                    self.ARGS[4], self.ARGS[5]])
        check("u32_value", "PLAN_GEMM_AB2A_U32",
              args=[self.ARGS[0], self.ARGS[1], self.ARGS[2],
                    self.ARGS[3], self.ARGS[4], "arg=u32:1"])
        check("u64_count", "PLAN_GEMM_AB2A_U32",
              args=[self.ARGS[0], self.ARGS[1], self.ARGS[2],
                    self.ARGS[3], self.ARGS[4], "arg=u64:1"])
        check("small_buffer", "PLAN_GEMM_AB2A_BUFFER",
              a_size=8192)
        check("small_c", "PLAN_GEMM_AB2A_BUFFER",
              c_size=8192)
        check("subbuf_offset", "PLAN_GEMM_AB2A_LAYOUT",
              a_off=1)
        check("extra_buffer", "PLAN_GEMM_AB2A_LAYOUT",
              extra_buf="buf d 16 zero")
        check("node_id", "PLAN_GEMM_AB2A_LAYOUT",
              node_id="n1")
        check("launch_block", "PLAN_GEMM_AB2A_LAUNCH",
              extra="block=256 dispatch=8 traversal=0 shared=0x20000")
        check("launch_dispatch", "PLAN_GEMM_AB2A_LAUNCH",
              extra="block=512 dispatch=1 traversal=0 shared=0x20000")
        check("shared", "PLAN_GEMM_AB2A_LAUNCH",
              extra="block=512 dispatch=8 traversal=0 shared=0x10000")


class TestE1VmemLoopPolicy(_TmpMixin, unittest.TestCase):
    """P2 E1 pure-VMEM counted-copy probe (kc-elem; kc-guard3 2026-12-24).

    Exact ELF SHA is bound to counted_loop_v1; the text is the 32-word stock
    copyKernel.  Only the 3 exact plan SHAs (count 0/1/2) are accepted; the
    generic plan grammar alone would accept count9/cap4/truncated/TMA variants.
    """

    ELF = P("artifacts", "xmnpu", "p2e1", "e1_vmem_loop.elf")
    PLAN_DIR = os.path.dirname(ELF)
    KERNEL = "e1VmemLoop"
    ELF_SHA = "4d94ea9aeda6c26c030de4683199ddc3aeff88346100c75a3105a6fa921feed1"
    PLAN_PATHS = {
        0: P("artifacts", "xmnpu", "p2e1", "e1_count0.plan"),
        1: P("artifacts", "xmnpu", "p2e1", "e1_count1.plan"),
        2: P("artifacts", "xmnpu", "p2e1", "e1_count2.plan"),
    }
    PLAN_SHAS = {
        0: "43c4f2c74cb43d41886b72023be7850d038dc0678e80ba33b27217f5eb4be531",
        1: "d2fd47cb5d61423e7f6fc2eda369bb46c97eb3ed90c1c5c0d79c93b0a2371793",
        2: "062df55f34400bfe77ece604f12184b3bee27f72e10b7f5a647379da0ddd29f6",
    }

    def _raw_words(self) -> Tuple[Dict[str, Any], List[int]]:
        raw = G._extract_kernel_raws(os.path.abspath(self.ELF))[self.KERNEL]
        n = len(raw["text"]) // 8
        return raw, list(struct.unpack("<%dQ" % n, raw["text"][:n * 8]))

    def _mutated_elf(self, field: str = "word") -> bytes:
        with open(self.ELF, "rb") as fh:
            elf = XELF.MidaElf.parse(fh.read())
        if field == "word":
            data = bytearray(elf.kernels[0].text)
            word = struct.unpack_from("<Q", data, 0)[0] ^ 1
            struct.pack_into("<Q", data, 0, word)
            elf.kernels[0].text = bytes(data)
        elif field == "abi":
            elf.kernels[0].abi = bytes.fromhex("000200002026000018000000")
        elif field == "arg":
            elf.kernels[0].arg = bytes.fromhex("000302030402")
        else:
            raise ValueError(field)
        return elf.build()

    def _template(self, path: str, **kw: Any) -> "G.Report":
        return G.validate_template_elf(path, kernel=self.KERNEL, **kw)

    def test_registered_state(self) -> None:
        self.assertEqual(G._sha256_file(self.ELF), self.ELF_SHA)
        self.assertEqual(G.E1_VMEM_LOOP_ELF_SHA256, self.ELF_SHA)
        self.assertEqual(G.E1_VMEM_LOOP_KERNEL, self.KERNEL)
        self.assertEqual(G.E1_VMEM_LOOP_CONTRACT, "counted_loop_v1")
        self.assertEqual(G.TEMPLATE_ELF_CONTRACTS.get(self.ELF_SHA),
                         "counted_loop_v1")
        self.assertEqual(G.E1_VMEM_LOOP_PLAN_COUNT_BY_SHA256,
                         {self.PLAN_SHAS[k]: k for k in (0, 1, 2)})
        self.assertNotIn(self.ELF_SHA, G.DEVICE_FAILED_ELF_SHA256)
        for sha in self.PLAN_SHAS.values():
            self.assertNotIn(sha, G.DEVICE_FAILED_PLAN_SHA256)
            self.assertNotIn(sha, G.BASELINE_PLAN_SHA256)

        raw, words = self._raw_words()
        self.assertEqual(len(words), 32)
        self.assertEqual(hashlib.sha256(raw["text"]).hexdigest(),
                         G.E1_VMEM_LOOP_TEXT_SHA256)
        self.assertEqual(raw["abi"], G.E1_VMEM_LOOP_ABI)
        self.assertEqual(raw["info"], G.E1_VMEM_LOOP_INFO)
        self.assertEqual(raw["arg"], G.E1_VMEM_LOOP_ARG)
        stock = G._extract_kernel_raws(
            P("artifacts", "xmnpu", "kernels", "asm_copyKernel.elf"))["copyKernel"]
        self.assertEqual(raw["text"], stock["text"])

        r = G.validate_elf(self.ELF, strict=True, waiver=False)
        self.assertTrue(r.ok, r.text())
        t = self._template(self.ELF)
        self.assertTrue(t.ok, t.text())
        self.assertEqual(t.errors, [])
        for count, path in self.PLAN_PATHS.items():
            self.assertEqual(G._sha256_file(path), self.PLAN_SHAS[count])
            for waiver in (True, False):
                pr = G.validate_plan(path, strict=True, waiver=waiver,
                                     elf_root=self.PLAN_DIR)
                self.assertTrue(pr.ok, (count, waiver, pr.text()))
                self.assertEqual(pr.errors, [])

    def test_template_negatives(self) -> None:
        raw, words = self._raw_words()
        for i in range(32):
            bad = list(words)
            bad[i] ^= 1
            rep = G.Report(self.KERNEL, "template", True)
            G._tp_check_counted_loop(self.KERNEL, bad, raw, rep,
                                     require_meta=True)
            self.assertFalse(rep.ok, "word %d mutation passed" % i)

        for field, value in (
                ("abi", bytes.fromhex("000200002026000018000000")),
                ("info", bytes.fromhex("000000000000000001040000")),
                ("arg", bytes.fromhex("000302030402"))):
            r2 = dict(raw)
            r2[field] = value
            rep = G.Report(self.KERNEL, "template", True)
            G._tp_check_counted_loop(self.KERNEL, words, r2, rep,
                                     require_meta=True)
            self.assertFalse(rep.ok, "%s mutation passed" % field)
            self.assertTrue(rep.has_code("TEMPLATE_META", "ERROR",
                                         waived=False))

        rep = G.Report(self.KERNEL, "template", True)
        G._tp_check_counted_loop(self.KERNEL, words[:-1], raw, rep,
                                 require_meta=True)
        self.assertFalse(rep.ok)
        self.assertTrue(rep.has_code("TEMPLATE_LAYOUT", "ERROR", False))

        wrong_kernel = G.validate_template_elf(
            self.ELF, contract="counted_loop_v1", kernel="noSuchKernel")
        self.assertFalse(wrong_kernel.ok)
        self.assertTrue(wrong_kernel.has_code("TEMPLATE_NAME", "ERROR", False))

        for field in ("word", "abi"):
            path = self.tmpfile("e1_%s_mut.elf" % field,
                                self._mutated_elf(field))
            explicit = self._template(path, contract="counted_loop_v1")
            self.assertFalse(explicit.ok, field)
            if field == "abi":
                self.assertTrue(explicit.has_code("TEMPLATE_META", "ERROR",
                                                  waived=False))
            auto = self._template(path)
            self.assertFalse(auto.ok, field)
            self.assertTrue(auto.has_code("TEMPLATE_SHA_UNKNOWN", "ERROR",
                                          waived=False))

    def test_plan_whitelist_negatives(self) -> None:
        with open(self.PLAN_PATHS[0], "r", encoding="utf-8") as fh:
            base = fh.read()

        def check(label: str, text: str, expect: str = "PLAN_E1_VMEM_SHA",
                  **kw: Any) -> None:
            p = self.tmpfile("e1_%s.plan" % label, text.encode())
            r = G.validate_plan(p, strict=True, waiver=True,
                                elf_root=self.PLAN_DIR, **kw)
            self.assertFalse(r.ok, "%s passed\n%s" % (label, r.text()))
            self.assertTrue(r.has_code(expect, "ERROR", waived=False),
                            "%s missing %s\n%s" % (label, expect, r.text()))

        check("count9", base.replace("arg=u64:0", "arg=u64:9"))
        check("cap4", base.replace("buf out 8 out", "buf out 4 out"))
        check("trunc100", base[:100])
        check("wrong_order", base.replace(
            "arg=ptr:out arg=ptr:in arg=u64:0",
            "arg=ptr:in arg=ptr:out arg=u64:0"))
        check("tma_inject", base.replace("arg=u64:0", "tma f00 0 arg=u64:0"))
        check("u32x2", base.replace("arg=u64:0", "arg=u32:0 arg=u32:0"))
        check("commentless", "\n".join(
            l for l in base.splitlines() if not l.startswith("#")) + "\n")

    def test_plan_elf_binding(self) -> None:
        with open(self.PLAN_PATHS[0], "r", encoding="utf-8") as fh:
            plan = fh.read()
        p_plan = self.tmpfile("e1_count0_plan.plan", plan.encode())
        mut = self._mutated_elf("word")
        self.tmpfile("e1_vmem_loop.elf", mut)
        r = G.validate_plan(p_plan, strict=True, waiver=True,
                            elf_root=self.tmp)
        self.assertFalse(r.ok, r.text())
        self.assertTrue(r.has_code("PLAN_E1_VMEM_ELF_SHA", "ERROR",
                                   waived=False), r.text())

    def test_new_codes_are_nonwaivable(self) -> None:
        for code in ("PLAN_E1_VMEM_SHA", "PLAN_E1_VMEM_ELF_SHA"):
            self.assertIn(code, G.NONWAIVABLE_CODES)
            rep = G.Report("x", "plan", True)
            rep.set_waiver_reason("synthetic waiver")
            rep.add("ERROR", code, "synthetic")
            self.assertTrue(rep.has_code(code, "ERROR", waived=False))


class TestTmaProbeAPolicy(_TmpMixin, unittest.TestCase):
    """P2-TMA-Probe-A candidate A (B box rows=2, dispatch=1), 2026-12-28.

    New exact plan SHA reusing the exact AB2a multiply ELF byte-for-byte
    (device NOT RUN); the old AB2a contract must remain unchanged.  All
    artifacts are generated deterministically in a temp dir (generator
    build_probe_a_variant), so no main-repo artifacts are required.
    """

    def _artifacts(self) -> Tuple[str, str, bytes, str, dict]:
        import xmnpu_p2_tma_probe_a as PA
        elfb, _xb, _yb, plan, meta = PA.build_probe_a_variant()
        root = os.path.join(self.tmp, "probe_a")
        os.makedirs(root, exist_ok=True)
        with open(os.path.join(root, PA.PROBE_A_ELF_NAME), "wb") as fh:
            fh.write(elfb)
        path = os.path.join(root, PA.PROBE_A_STEM + ".xkg")
        with open(path, "w") as fh:
            fh.write(plan)
        return root, path, elfb, plan, meta

    def test_registration_state(self) -> None:
        import xmnpu_p2_tma_probe_a as PA
        self.assertEqual(G.TMA_PROBE_A_PLAN_SHA256,
                         PA.PROBE_A_PLAN_SHA256)
        self.assertEqual(G.TMA_PROBE_A_PLAN_SHA256,
                         "7b4dcc324e657aa61a760b04afe61375c4d9b7c3e5f77ba6b0ce3c481fbe5c53")
        self.assertEqual(G.TMA_PROBE_A_ELF_SHA256, G.AB2A_ELF_SHA256)
        self.assertEqual(G.TMA_PROBE_A_KERNEL, G.AB2A_KERNEL)
        self.assertEqual(G.TMA_PROBE_A_CONTRACT, "tma_probe_a_b2_f32_plan")
        self.assertNotEqual(G.TMA_PROBE_A_CONTRACT, G.AB2A_CONTRACT)
        self.assertEqual(G.TMA_PROBE_A_DISPATCH, 1)
        self.assertEqual(G.TMA_PROBE_A_B_BOX_ROWS, 2)
        self.assertEqual(G.TMA_PROBE_A_B_BOX_BYTES, 0x1000)
        self.assertEqual(G.TMA_PROBE_A_B_WINDOW_END, 0x3000)
        self.assertEqual(G.TMA_PROBE_A_C_WINDOW_START, 0x4000)
        self.assertNotIn(G.TMA_PROBE_A_PLAN_SHA256,
                         G.BASELINE_PLAN_SHA256)
        self.assertNotIn(G.TMA_PROBE_A_PLAN_SHA256,
                         G.DEVICE_FAILED_PLAN_SHA256)
        self.assertNotIn(G.TMA_PROBE_A_ELF_SHA256,
                         G.DEVICE_FAILED_ELF_SHA256)
        self.assertEqual(G.TEMPLATE_ELF_CONTRACTS.get(G.AB2A_ELF_SHA256),
                         G.AB2A_CONTRACT)
        self.assertIn(G.AB2A_CONTRACT, G.TEMPLATE_CONTRACTS)
        for code in ("PLAN_TMA_PROBE_A_SHA", "PLAN_TMA_PROBE_A_ELF_SHA",
                     "PLAN_TMA_PROBE_A_ARGS", "PLAN_TMA_PROBE_A_TMA",
                     "PLAN_TMA_PROBE_A_U32", "PLAN_TMA_PROBE_A_BUFFER",
                     "PLAN_TMA_PROBE_A_LAUNCH", "PLAN_TMA_PROBE_A_LAYOUT"):
            self.assertIn(code, G.NONWAIVABLE_CODES)
            self.assertFalse(G._is_waivable_code(code))
        for code in ("PLAN_GEMM_AB2A_SHA", "PLAN_GEMM_AB2A_LAUNCH"):
            self.assertIn(code, G.NONWAIVABLE_CODES)

    def test_exact_plan_strict_pass_no_new_waiver(self) -> None:
        root, path, _elfb, _plan, meta = self._artifacts()
        self.assertEqual(G._sha256_file(path), G.TMA_PROBE_A_PLAN_SHA256)
        self.assertEqual(meta["plan_sha256"], G.TMA_PROBE_A_PLAN_SHA256)
        r = G.validate_plan(path, strict=True, waiver=True, elf_root=root)
        self.assertTrue(r.ok, r.text())
        self.assertEqual(r.errors, [])
        self.assertFalse(any(f.code.startswith("PLAN_TMA_PROBE_A_")
                             for f in r.findings), r.text())
        self.assertEqual(r.waived_count, 11)  # existing AB2a ELF waiver only
        self.assertFalse(any(f.code.startswith("PLAN_TMA_PROBE_A_")
                             for f in r.warnings), r.text())
        r = G.validate_plan(path, strict=True, waiver=False, elf_root=root)
        self.assertFalse(r.ok, r.text())
        self.assertEqual(sum(f.count for f in r.errors), 11)
        self.assertFalse(any(f.code.startswith("PLAN_TMA_PROBE_A_")
                             for f in r.findings), r.text())

    def test_plan_mutations_fail_closed(self) -> None:
        root, _path, _elfb, base, _meta = self._artifacts()
        import xmnpu_p2_tma_probe_a as PA
        b_ok = "arg=tma:b:3:1:512,2,1:512,2,1,1:512,2,1,1"
        a_ok = "arg=tma:a:3:0:512,1,1:512,8,1,1:512,1,1,1"
        c_ok = "arg=tma:c:3:2:512,1,1:512,8,1,1:512,1,1,1"
        launch_ok = "block=512 dispatch=1 traversal=0 shared=0x20000"
        cases = [
            ("b_p1_rows_1", "PLAN_TMA_PROBE_A_TMA", base.replace(
                b_ok, "arg=tma:b:3:1:512,1,1:512,2,1,1:512,2,1,1")),
            ("b_p2_rows_8", "PLAN_TMA_PROBE_A_TMA", base.replace(
                b_ok, "arg=tma:b:3:1:512,2,1:512,8,1,1:512,2,1,1")),
            ("b_p3_rows_1", "PLAN_TMA_PROBE_A_TMA", base.replace(
                b_ok, "arg=tma:b:3:1:512,2,1:512,2,1,1:512,1,1,1")),
            ("b_p3_rows_8", "PLAN_TMA_PROBE_A_TMA", base.replace(
                b_ok, "arg=tma:b:3:1:512,2,1:512,2,1,1:512,8,1,1")),
            ("b_width_256", "PLAN_TMA_PROBE_A_TMA", base.replace(
                b_ok, "arg=tma:b:3:1:256,2,1:256,2,1,1:256,2,1,1")),
            ("a_box_rows_8", "PLAN_TMA_PROBE_A_TMA", base.replace(
                a_ok, "arg=tma:a:3:0:512,8,1:512,8,1,1:512,1,1,1")),
            ("c_tensor_rows_4", "PLAN_TMA_PROBE_A_TMA", base.replace(
                c_ok, "arg=tma:c:3:2:512,1,1:512,4,1,1:512,1,1,1")),
            ("dispatch_8", "PLAN_TMA_PROBE_A_LAUNCH", base.replace(
                launch_ok, "block=512 dispatch=8 traversal=0 shared=0x20000")),
            ("shared_0x10000", "PLAN_TMA_PROBE_A_LAUNCH", base.replace(
                launch_ok,
                "block=512 dispatch=1 traversal=0 shared=0x10000")),
            ("u32_value_1", "PLAN_TMA_PROBE_A_U32", base.replace(
                "arg=u32:0 arg=u32:0", "arg=u32:1 arg=u32:0")),
            ("extra_arg", "PLAN_TMA_PROBE_A_ARGS", base.replace(
                launch_ok, "arg=u32:0 " + launch_ok)),
            ("ab_small", "PLAN_TMA_PROBE_A_BUFFER", base.replace(
                "buf ab 32768 zero", "buf ab 16384 zero")),
            ("a_subbuf_offset", "PLAN_TMA_PROBE_A_LAYOUT", base.replace(
                "subbuf a ab 0 16384", "subbuf a ab 1 16384")),
            ("extra_comment", "PLAN_TMA_PROBE_A_SHA", base + "# note\n"),
        ]
        for i, (label, expect, plan) in enumerate(cases):
            self.assertNotEqual(plan, base, label)
            p = os.path.join(root, "mut_%02d.xkg" % i)
            with open(p, "w") as fh:
                fh.write(plan)
            self.assertNotEqual(PA._sha(plan.encode()),
                                G.TMA_PROBE_A_PLAN_SHA256, label)
            r = G.validate_plan(p, strict=True, waiver=True, elf_root=root)
            self.assertFalse(r.ok, "%s passed\n%s" % (label, r.text()))
            self.assertTrue(
                r.has_code(expect, "ERROR", waived=False),
                "%s missing %s\n%s" % (label, expect, r.text()))
            self.assertTrue(
                r.has_code("PLAN_TMA_PROBE_A_SHA", "ERROR", waived=False),
                "%s missing SHA error\n%s" % (label, r.text()))

    def test_same_name_elf_mutation_fails(self) -> None:
        import xmnpu_p2_tma_probe_a as PA
        root, path, elfb, _base, _meta = self._artifacts()
        for idx in (34, 49, 98, 48, 97, 12, 75, 54, 71, 64, 65, 68):
            elf = XELF.MidaElf.parse(elfb)
            text = bytearray(elf.kernels[0].text)
            struct.pack_into("<Q", text, idx * 8, G.TEMPLATE_NOP_WORD)
            elf.kernels[0].text = bytes(text)
            with open(os.path.join(root, PA.PROBE_A_ELF_NAME),
                      "wb") as fh:
                fh.write(elf.build())
            r = G.validate_plan(path, strict=True, waiver=True,
                                elf_root=root)
            self.assertFalse(r.ok, "word %d mutation passed" % idx)
            self.assertTrue(
                r.has_code("PLAN_TMA_PROBE_A_ELF_SHA", "ERROR",
                           waived=False),
                "word %d missing ELF_SHA\n%s" % (idx, r.text()))
            self.assertGreaterEqual(len(r.errors), 2,
                                    "word %d: %s" % (idx, r.text()))

    def test_old_ab2a_contract_unchanged(self) -> None:
        import xmnpu_p2_gemm_ab2 as AB2
        ab2_elfb, _ = AB2.build_ab2_elf()
        ab2_name = "probe_ProbeGemmAb2aM8K1N512F32_7cca64e1d8.elf"
        ab2_plan = AB2.gen_ab2_plan(ab2_name)
        root = os.path.join(self.tmp, "old_ab2a")
        os.makedirs(root, exist_ok=True)
        with open(os.path.join(root, ab2_name), "wb") as fh:
            fh.write(ab2_elfb)
        p = os.path.join(root, "gemm_ab2a_m8k1n512.xkg")
        with open(p, "w") as fh:
            fh.write(ab2_plan)
        self.assertEqual(G._sha256_file(p), G.AB2A_PLAN_SHA256)
        r = G.validate_plan(p, strict=True, waiver=True, elf_root=root)
        self.assertTrue(r.ok, r.text())
        self.assertFalse(any(f.code.startswith("PLAN_TMA_PROBE_A_")
                             for f in r.findings), r.text())
        self.assertFalse(any(f.code.startswith("PLAN_GEMM_AB2A_")
                             for f in r.findings), r.text())
        mut = ab2_plan.replace(
            "block=512 dispatch=8 traversal=0 shared=0x20000",
            "block=512 dispatch=1 traversal=0 shared=0x20000")
        self.assertNotEqual(mut, ab2_plan)
        pm = os.path.join(root, "ab2a_mut.xkg")
        with open(pm, "w") as fh:
            fh.write(mut)
        r = G.validate_plan(pm, strict=True, waiver=True, elf_root=root)
        self.assertFalse(r.ok, r.text())
        self.assertTrue(r.has_code("PLAN_GEMM_AB2A_SHA", "ERROR",
                                   waived=False), r.text())
        self.assertTrue(r.has_code("PLAN_GEMM_AB2A_LAUNCH", "ERROR",
                                   waived=False), r.text())
        self.assertFalse(any(f.code.startswith("PLAN_TMA_PROBE_A_")
                             for f in r.findings), r.text())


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
