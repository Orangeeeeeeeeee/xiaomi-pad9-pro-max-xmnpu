#!/usr/bin/env python3
"""Local tests for the int8 non-QConv survey / prototype estimates (task-89).

Run: tools/mlvenv/bin/python tools/test_xmnpu_int8_survey.py

Host-only: numpy + the int8 golden/reference helpers; no device, no graph
compiler, no artifact writes.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import xmnpu_int8_survey as S  # noqa: E402


class Int8SurveyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = S.load_models()
        cls.qgap = S.qgap_survey(cls.models)
        cls.qdq = S.qdq_survey(cls.models)
        cls.qmm = S.qmm_survey(cls.models)
        cls.shuf = S.shuffle_survey(cls.models)
        cls.red = S.reduce_mean_survey(cls.models)
        cls.pool = S.maxpool_survey(cls.models)

    # --- QGAP -------------------------------------------------------------
    def test_qgap_exactness(self):
        ex = self.qgap["exhaustive"]
        self.assertEqual([e["model"] for e in ex], ["mobile"])
        self.assertEqual(ex[0]["cases"], 12496)
        self.assertEqual(ex[0]["dd_mismatch"], 0)
        self.assertEqual(ex[0]["f32_mismatch"], 0)
        for it in self.qgap["items"]:
            self.assertEqual(it["ref_vs_golden_mismatch"], 0, it["out"])
            self.assertEqual(it["f32_vs_golden_mismatch"], 0, it["out"])
            self.assertEqual(it["dd_vs_golden_mismatch"], 0, it["out"])

    def test_qgap_estimate(self):
        self.assertEqual(self.qgap["total_nodes"], 4)
        self.assertEqual(self.qgap["items"][0]["trim_copy2d_nodes"], 3)
        self.assertEqual(self.qgap["const_bytes_replicated"], 24576)
        self.assertEqual(self.qgap["const_bytes_broadcast"], 8192)

    # --- QDQ --------------------------------------------------------------
    def test_qdq_exactness(self):
        q = self.qdq["quant"]
        self.assertEqual(q["nodes"], 19)
        self.assertEqual(q["elements"], 1120576)
        self.assertEqual(q["ref_mismatch"], 0)
        self.assertEqual(q["dd_raw_mismatch"], 0)
        self.assertEqual(q["dd_rint_mismatch"], 0)
        self.assertEqual(q["ddround_raw_mismatch"], 0)
        self.assertEqual(q["ddround_rint_mismatch"], 0)
        # naive reciprocal multiply leaves raw f32 residuals -> demonstrates DD need
        self.assertGreater(q["naive_inv_raw_mismatch"], 0)
        self.assertEqual(q["naive_inv_rint_mismatch"], 0)
        self.assertEqual(q["new_kernel_nodes"], 35)
        d = self.qdq["dequant"]
        self.assertEqual(d["nodes"], 36)
        self.assertEqual(d["elements"], 933392)
        self.assertEqual(d["ref_mismatch"], 0)
        self.assertGreater(d["fused_mismatch"], 0)
        self.assertEqual(d["op_nodes"], 72)

    # --- QMM --------------------------------------------------------------
    def test_qmm_exactness(self):
        self.assertEqual([x["model"] for x in self.qmm], ["mobile", "shuffle"])
        mob, shuf = self.qmm
        self.assertEqual((mob["K"], mob["OC"], mob["ws_kind"]), (1280, 1000, "per_oc"))
        self.assertEqual((shuf["K"], shuf["OC"], shuf["ws_kind"]), (1024, 1000, "scalar"))
        for it in self.qmm:
            self.assertEqual(it["golden_mismatch"], 0, it["model"])
            self.assertEqual(it["exact64_mismatch"], 0, it["model"])
            for ch in it["chunks"]:
                self.assertTrue(ch["B_ok"], ch)
                self.assertTrue(ch["A_ok"], ch)
                self.assertTrue(ch["exact_ok"], ch)
                self.assertLessEqual(ch["B_win"], 8192)
                self.assertLessEqual(ch["A_win"], 8192)
                self.assertLess(ch["c"] * 255 * 127, 1 << 24)
        # 6 个 chunk 各多 1 个零基 merge 节点（无 bias 输入）
        self.assertEqual(mob["node_estimate"]["merge"], 165)
        self.assertEqual(shuf["node_estimate"]["merge"], 132)
        self.assertEqual(mob["node_estimate"]["total"], 672)
        self.assertEqual(shuf["node_estimate"]["total"], 540)

    # --- layout shuffle ---------------------------------------------------
    def test_shuffle_layout_copy2d(self):
        self.assertEqual(len(self.shuf["blocks"]), 13)
        self.assertEqual(self.shuf["total_golden_mismatch"], 0)
        self.assertEqual(self.shuf["total_copy2d_nodes"], 3416)
        by_b = {}
        for b in self.shuf["blocks"]:
            self.assertEqual(b["golden_mismatch"], 0)
            self.assertEqual(b["copy2d_nodes"], 2 * b["B"] + 4)
            by_b[b["B"]] = by_b.get(b["B"], 0) + 1
        self.assertEqual(by_b, {58: 3, 116: 7, 232: 3})

    # --- reduce_mean ------------------------------------------------------
    def test_reduce_mean_semantics(self):
        self.assertEqual(len(self.red), 1)
        r = self.red[0]
        self.assertEqual((r["out"], r["n_reduced"], r["elements"]), ("v_611", 49, 1024))
        self.assertEqual(r["npmean_vs_golden"], 0)
        self.assertEqual(r["seqdiv_vs_golden"], 0)
        self.assertEqual(r["seqmul_vs_golden"], 64)
        self.assertEqual(r["f64mean_vs_golden"], 114)
        self.assertEqual(r["slice_copy2d_nodes"], 98)
        self.assertEqual(r["add_nodes"], 48)
        self.assertEqual(r["total_existing_nodes"], 147)
        self.assertEqual(r["new_kernel_nodes"], 1)

    # --- maxpool ----------------------------------------------------------
    def test_maxpool_recipe(self):
        self.assertEqual(len(self.pool), 1)
        p = self.pool[0]
        self.assertEqual(p["out"], "v_342_quantized")
        self.assertEqual(p["kernel"], [3, 3])
        self.assertEqual(p["pads"], [1, 1, 1, 1])
        self.assertEqual(p["strides"], [2, 2])
        self.assertEqual(p["recipe_vs_golden_mismatch"], 0)
        self.assertEqual(p["elements"], 75264)
        self.assertEqual(p["est_gather_plus_max_nodes"], 17)

    def test_workload_summary(self):
        w = S.run_all_models()["summary"]
        self.assertEqual(w["qgap_nodes"], 4)
        self.assertEqual(w["qdq_nodes"], 107)
        self.assertEqual(w["shuffle_copy2d_nodes"], 3416)
        self.assertEqual(w["reduce_mean_nodes"], 147)
        self.assertEqual(w["maxpool_nodes"], 17)
        self.assertEqual(w["qmm_nodes"], 1212)
        self.assertEqual(w["non_qconv_total_naive"], 4903)


if __name__ == "__main__":
    unittest.main(verbosity=2)
