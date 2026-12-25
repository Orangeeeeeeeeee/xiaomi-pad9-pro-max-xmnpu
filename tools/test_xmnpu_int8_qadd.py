#!/usr/bin/env python3
"""Local tests for the offline QLinearAdd Exact-First prototype (task-89).

Run: tools/mlvenv/bin/python tools/test_xmnpu_int8_qadd.py

Everything here is host-only (numpy; optional onnxruntime for the ORT
semantics probe).  No device, no graph compiler, no kernel artifact writes.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import xmnpu_int8_device as D  # noqa: E402
import xmnpu_int8_qadd as Q  # noqa: E402

F32_MISM_EXPECTED = {
    "v_339_quantized": 1, "v_356_quantized": 2, "v_365_quantized": 0,
    "v_382_quantized": 0, "v_391_quantized": 0, "v_400_quantized": 0,
    "v_417_quantized": 2, "v_426_quantized": 1, "v_443_quantized": 0,
    "v_452_quantized": 0, "v_output_quantized": 0,
}


class QAddPrototypeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.irs = {}
        cls.layers = {}
        cls.golden_envs = {}
        for tag in ("mobile", "shuffle"):
            ir, feed, _out = D.load_model_ir(tag)
            cls.irs[tag] = ir
            cls.layers[tag] = Q.qadd_layers(ir, model=tag)
            cls.golden_envs[tag] = D.golden_forward(ir, feed)

    def test_layer_inventory_and_constants(self):
        mo = self.layers["mobile"]
        sh = self.layers["shuffle"]
        self.assertEqual(len(mo), 11)
        self.assertEqual(len(sh), 1)
        self.assertEqual(sum(l.n for l in mo), 217384)
        self.assertEqual(sum(l.n for l in sh), 1000)
        for l in mo + sh:
            self.assertEqual(len(l.shape), 4 if l.out != "v_output_quantized" else 2)
            # every layer has three distinct f32 scales -> integer direct add
            # is semantically invalid for every single node.
            self.assertNotEqual(l.asc, l.bsc)
            self.assertNotEqual(l.asc, l.csc)
            self.assertNotEqual(l.bsc, l.csc)
            self.assertTrue(0 <= l.azp <= 255 and 0 <= l.bzp <= 255
                            and 0 <= l.czp <= 255)

    def test_reference_matches_golden_on_actual_data(self):
        total = f32_bad = int_bad = 0
        for tag, ir in self.irs.items():
            env = self.golden_envs[tag]
            for l in self.layers[tag]:
                a = env[l.a]
                b = env[l.b]
                g = env[l.out]
                got = Q.ref_qadd(a, b, l.asc, l.bsc, l.csc,
                                 l.azp, l.bzp, l.czp)
                self.assertEqual(got.shape, g.shape)
                self.assertEqual(int(np.count_nonzero(got != g)), 0,
                                 f"{tag}:{l.out} ref != golden")
                f32_bad += int(np.count_nonzero(
                    Q.f32_qadd(a, b, l.asc, l.bsc, l.csc,
                               l.azp, l.bzp, l.czp) != g))
                int_bad += int(np.count_nonzero(
                    Q.int_direct_qadd(a, b, l.azp, l.bzp, l.czp) != g))
                total += int(g.size)
        self.assertEqual(total, 218384)
        self.assertEqual(f32_bad, 0)       # on actual activations f32 happens to tie
        self.assertEqual(int_bad, 193952)  # integer direct add would be very wrong

    def test_exhaustive_pairs_dd_exact_f32_not(self):
        tot_dd = tot_f32 = 0
        for tag in self.layers:
            for l in self.layers[tag]:
                res = Q.verify_layer_exhaustive(l)
                self.assertEqual(res["pairs"], 65536)
                self.assertEqual(res["dd_mismatch"], 0,
                                 f"{tag}:{l.out} DD mismatch")
                exp = F32_MISM_EXPECTED.get(l.out)
                if tag == "shuffle":
                    exp = 0
                self.assertEqual(res["f32_mismatch"], exp,
                                 f"{tag}:{l.out} f32 mismatch baseline")
                tot_dd += res["dd_mismatch"]
                tot_f32 += res["f32_mismatch"]
        self.assertEqual(tot_dd, 0)
        self.assertEqual(tot_f32, 6)  # 786,432 pairs total

    def test_ort_reference_semantics_probe(self):
        """ORT 1.32 CPU is neither f64-ref nor f32-mid bitwise exact here.

        Golden files use ONNX ReferenceEvaluator f64 semantics (models/README).
        The probe builds 12 com.microsoft QLinearAdd nodes and feeds all
        65,536 (a,b) pairs; if onnxruntime is not installed the test skips.
        """
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            self.skipTest("onnxruntime not installed")
        probe = Q.ort_probe(self.irs)
        self.assertIsNotNone(probe)
        self.assertEqual(len(probe["layers"]), 12)
        if probe["onnxruntime"].startswith("1.32."):
            self.assertEqual(probe["total_vs_ref64"], 3)
            self.assertEqual(probe["total_vs_f32mid"], 3)
        # every ORT output must at least match the reference on >99.9% pairs
        for l in probe["layers"]:
            self.assertLess(l["ort_vs_ref64"], 100)
            self.assertLess(l["ort_vs_f32mid"], 100)

    def test_workload_estimate_and_dd_recipes(self):
        wm = Q.workload(self.irs["mobile"], "mobile")
        ws = Q.workload(self.irs["shuffle"], "shuffle")
        self.assertEqual(wm["qadd_nodes"], 11)
        self.assertEqual(wm["elements_total"], 217384)
        self.assertEqual(wm["slice_nodes_total"], 51)
        self.assertEqual(wm["slice_nodes_total_zero_init"], 35)
        self.assertEqual(ws["qadd_nodes"], 1)
        self.assertEqual(ws["elements_total"], 1000)
        self.assertEqual(ws["slice_nodes_total"], 6)
        self.assertEqual(ws["slice_nodes_total_zero_init"], 4)
        # tail layers: everything except v339/v356/v365 is not a multiple of 512
        tail = [p["out"] for p in wm["layers"] if p["n"] % Q.TILE]
        self.assertEqual(len(tail), 8)
        self.assertNotIn("v_339_quantized", tail)
        self.assertIn("v_output_quantized", tail)
        # DD primitives: magic add/sub yields exact RNE of f32 half-integers
        for v, exp in [(0.5, 0.0), (1.5, 2.0), (-0.5, 0.0), (-1.5, -2.0),
                       (2.5, 2.0), (3.5, 4.0)]:
            got = Q._rint_dd(np.array([v], np.float32),
                             np.array([0.0], np.float32))
            self.assertEqual(float(got[0]), exp)

    def test_two_prod_and_two_sum_identities(self):
        rng = np.random.default_rng(7)
        a = rng.uniform(-1000, 1000, 4096).astype(np.float32)
        b = rng.uniform(-1, 1, 4096).astype(np.float32)
        ph, pl = Q._two_prod(a, b)
        exact = a.astype(np.float64) * b.astype(np.float64)
        self.assertLessEqual(float(np.max(np.abs(ph.astype(np.float64) +
                                               pl.astype(np.float64) - exact))), 1e-3)
        sh, sl = Q._dd_add(a, np.zeros_like(a), b, np.zeros_like(b))
        self.assertTrue(np.all(np.isfinite(sh)) and np.all(np.isfinite(sl)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
