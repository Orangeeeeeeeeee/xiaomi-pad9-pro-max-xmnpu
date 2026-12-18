#!/usr/bin/env python3
"""Tests for tools/xmnpu_fp8_decode.py (pure stdlib, no device)."""
from __future__ import annotations

import math
import struct
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import xmnpu_fp8_decode as F  # noqa: E402

REPO = ROOT / "artifacts/web/fsr4/fsr4-re-4.1.0"
SDK = (ROOT / "artifacts/web/fsr4/fsr4-sdk-2.0.0/Kits/FidelityFX/upscalers/fsr4"
       / "internal/shaders")


class TestFormats(unittest.TestCase):
    def test_e4m3fn_known(self):
        t = F.fp8_table("e4m3fn")
        cases = {
            0x00: 0.0, 0x80: -0.0, 0x01: 2.0 ** -9, 0x08: 2.0 ** -6,
            0x38: 1.0, 0xB8: -1.0, 0x7E: 448.0, 0xFE: -448.0,
            0x78: 256.0, 0x7B: 352.0,
        }
        for code, val in cases.items():
            self.assertEqual(t[code], val, hex(code))
            self.assertEqual(math.copysign(1.0, t[code]), math.copysign(1.0, val))
        for code in (0x7F, 0xFF):
            self.assertTrue(math.isnan(t[code]))

    def test_e5m2_known(self):
        t = F.fp8_table("e5m2")
        self.assertEqual(t[0x00], 0.0)
        self.assertEqual(t[0x01], 2.0 ** -16)
        self.assertEqual(t[0x3C], 1.0)
        self.assertEqual(t[0x7B], 57344.0)
        self.assertTrue(math.isinf(t[0x7C]))
        self.assertTrue(math.isnan(t[0x7D]))
        self.assertTrue(math.isinf(t[0xFC]))
        self.assertTrue(math.isnan(t[0xFD]))

    def test_exact_encode_roundtrip_all_finite(self):
        for fmt in F.FORMATS:
            table = F.fp8_table(fmt)
            finite = [c for c in range(256) if math.isfinite(table[c])]
            enc = F.fp8_encode([table[c] for c in finite], fmt)
            for c, e in zip(finite, enc):
                # -0.0 may only roundtrip to a zero code
                if table[c] == 0.0:
                    self.assertEqual(table[e], 0.0)
                else:
                    self.assertEqual(table[e], table[c], (fmt, hex(c), hex(e)))
                    self.assertEqual(e, c, (fmt, hex(c), hex(e)))

    def test_encode_saturation(self):
        self.assertEqual(F.fp8_encode([1e9], "e4m3fn")[0], 0x7E)
        self.assertEqual(F.fp8_encode([-1e9], "e4m3fn")[0], 0xFE)
        self.assertEqual(F.fp8_encode([float("nan")], "e4m3fn")[0], 0x7F)


class TestBlobs(unittest.TestCase):
    def test_sdk_fp8_quality(self):
        zone = F.fp8_zone(SDK / "fsr4_model_v07_fp8_no_scale_quality/initializers.bin")
        self.assertEqual(len(zone), 122880)
        st = F.fp8_stats(zone, "e4m3fn")
        self.assertEqual(st["unique_codes"], 122)
        self.assertEqual(st["nan"], 0)
        self.assertEqual(st["inf"], 0)
        self.assertEqual(st["abs_max"], 1.625)
        self.assertAlmostEqual(st["std"], 0.12629345296423353, places=9)

    def test_v410_quality(self):
        zone = F.fp8_zone(REPO / "extracted/v410_initializers/quality.bin")
        self.assertEqual(len(zone), 122880)
        st = F.fp8_stats(zone, "e4m3fn")
        self.assertEqual(st["unique_codes"], 255)
        self.assertEqual(st["missing_codes"], [0xD2])
        self.assertEqual(st["nan"], 8)      # 0x7f x3 + 0xff x5
        self.assertEqual(st["abs_max"], 448.0)
        self.assertAlmostEqual(st["std"], 8.754174678519542, places=9)
        st5 = F.fp8_stats(zone, "e5m2")
        self.assertEqual(st5["nan"], 19)
        self.assertEqual(st5["inf"], 8)

    def test_v410_drs(self):
        zone = F.fp8_zone(REPO / "extracted/v410_initializers/drs.bin")
        st = F.fp8_stats(zone, "e4m3fn")
        self.assertEqual(st["unique_codes"], 256)
        self.assertEqual(st["nan"], 9)

    def test_v410_88byte_header(self):
        """First 88B of the weight zone decode as 6 plausible f32 + 16 zero f32."""
        blob = (REPO / "extracted/v410_initializers/quality.bin").read_bytes()
        head = blob[7208:7208 + 88]
        vals = list(struct.unpack("<22f", head))
        self.assertTrue(all(math.isfinite(v) for v in vals))
        nonzero = [v for v in vals if v != 0.0]
        self.assertEqual(len(nonzero), 6)
        self.assertEqual(vals[6:], [0.0] * 16)
        for v in nonzero:
            self.assertLess(abs(v), 0.1)
        # byte at 7296 starts high-entropy FP8-like data, not the same f32 pattern
        self.assertNotEqual(blob[7300:7304], b"\x00\x00\x00\x00")

    def test_v402_fp8_variants_match_sdk(self):
        import hashlib
        for preset, md5 in {
            "quality": "4b92adb2e4634b5020733e30d5a16c90",
            "balanced": "1081dc28d95e77a9290edc014f9b9f18",
            "performance": "e4505cb68c82c1c0b76ad341ea155a3c",
            "ultraperf": "9ade0ed0125d245105eb773086189480",
            "native": "d0b5dbcddfcd5a7b7ec2f28ffe0a3c8c",
            "drs": "8034ea6e6aaa1c5de57643d70093ddb2",
        }.items():
            p = REPO / f"extracted/v402_initializers/{preset}.bin"
            if not p.exists():
                continue
            if preset == "drs":
                sp = SDK / "fsr4_model_v07_fp8_no_scale_drs/initializers.bin"
            else:
                sp = SDK / f"fsr4_model_v07_fp8_no_scale_{preset}/initializers.bin"
            if sp.exists():
                self.assertEqual(hashlib.md5(p.read_bytes()).hexdigest(), md5)
                self.assertEqual(p.read_bytes(), sp.read_bytes())

    def test_cli_selftest(self):
        r = subprocess.run([sys.executable, str(ROOT / "tools/xmnpu_fp8_decode.py"),
                            "selftest"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("PASS", r.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
