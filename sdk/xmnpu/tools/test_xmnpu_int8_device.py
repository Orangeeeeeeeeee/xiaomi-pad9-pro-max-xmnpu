#!/usr/bin/env python3
"""Local tests for the exact-first int8 QConv device decomposition prototype.

Run: tools/mlvenv/bin/python tools/test_xmnpu_int8_device.py
"""
from __future__ import annotations

import hashlib
import copy
import os
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import xmnpu_exactconv_ops as EO  # noqa: E402
import xmnpu_int8_device as D  # noqa: E402
from xmnpu_ir import XmnpuError  # noqa: E402

f32 = np.float32


class Int8DeviceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.irs = {}
        cls.plans = {}
        for tag in ("mobile", "shuffle"):
            ir, xin, xout = D.load_model_ir(tag)
            cls.irs[tag] = (ir, xin, xout)
            cls.plans[tag] = {
                nd["out"]: D.build_plan(nd, D.const_env_from_ir(ir), ir["buffers"])
                for nd in ir["nodes"] if nd.get("op") == "qconv_i8"
            }

    # -- inventory / structural invariants ---------------------------------
    def test_inventory_and_bounds(self):
        invm = D.inventory(self.irs["mobile"][0])
        invs = D.inventory(self.irs["shuffle"][0])
        tm, ts = invm["totals"], invs["totals"]
        self.assertEqual(tm["qconv"], 52)
        self.assertEqual(tm["exact_nodes"], 1177)
        self.assertEqual(tm["merge_nodes"], 960)
        self.assertEqual(tm["requant_nodes"], 960)
        self.assertEqual(tm["copy2d_nodes"], 109645)
        self.assertEqual(tm["zero_nodes"], 0)
        self.assertEqual(ts["qconv"], 56)
        self.assertEqual(ts["exact_nodes"], 533)
        self.assertEqual(ts["merge_nodes"], 432)
        self.assertEqual(ts["requant_nodes"], 432)
        self.assertEqual(ts["copy2d_nodes"], 36189)
        self.assertEqual(ts["zero_nodes"], 13)
        for inv in (invm, invs):
            self.assertLessEqual(inv["max_c_chunk"], D.MAX_C_CHUNK)
            self.assertLessEqual(inv["max_a_window"], D.TMA_WINDOW)
            self.assertLessEqual(inv["max_b_row"], D.TMA_WINDOW)
            self.assertLessEqual(inv["max_partial_bound"], D.EXACT_BUDGET)
            self.assertEqual(inv["layers"][0]["exact_nodes"] >= 1, True)
        # replicated default: weights are per-block rows, not broadcast rows
        self.assertGreater(invm["totals"]["b_bytes_replicated"],
                           invm["totals"]["b_bytes_broadcast"] * 38)
        self.assertGreater(invs["totals"]["b_bytes_replicated"],
                           invs["totals"]["b_bytes_broadcast"] * 27)

    def test_zero_copy_alias(self):
        plans = self.plans["mobile"]
        for name in ("v_480_quantized", "v_483_quantized", "v_489_quantized"):
            p = plans[name]
            self.assertTrue(all(a.alias_x for a in p.a_chunks), name)
            self.assertTrue(all(a.buf == "x" for a in p.a_chunks), name)
            self.assertEqual(p.copy2d_n_nodes(), 0, name)
            self.assertEqual(p.stats["zero_nodes"], 0, name)
            for name2, v in p.virt.items():
                self.assertNotIn("_a", name2)
        # per-layer zero copy layer has exactly 1 exactconv + 1 merge + 1 requant
        p = plans["v_480_quantized"]
        self.assertEqual(p.exact_n_nodes(), 1)
        self.assertEqual(len(p.spans), 1)
        self.assertEqual(p.geom.OC, 16)

    def test_recipe_windows_and_counts(self):
        for tag in ("mobile", "shuffle"):
            for p in self.plans[tag].values():
                for a in p.a_chunks:
                    for r in a.recipes:
                        self.assertLessEqual(r["copy"], 65535)
                        self.assertGreaterEqual(r["rows"], 1)
                        self.assertLessEqual(r["rows"], 65535)
                        self.assertGreaterEqual(r["src_row"], 1)
                        self.assertGreaterEqual(r["dst_row"], 1)
                for sp in p.spans:
                    for ch in sp.chunks:
                        self.assertLessEqual(ch.a_bytes, D.TMA_WINDOW)
                        self.assertLessEqual(ch.b_row_bytes, D.TMA_WINDOW)
                        self.assertLessEqual(ch.max_partial_bound, D.EXACT_BUDGET)
                        self.assertEqual(len(ch.tma), 3)

    # -- packing / exactconv cross-checks ----------------------------------
    def test_pack_and_reference_exact(self):
        rng = np.random.default_rng(7)
        plans = self.plans["mobile"]
        pick = ["v_480_quantized", "v_486_quantized"]
        # add one standard multi-K-chunk layer and one depthwise 1x1 layer
        for name, p in plans.items():
            if p.geom.kind == "std" and len(p.spans[0].chunks) > 1:
                pick.append(name)
                break
        for name, p in plans.items():
            if p.geom.kind == "dw" and p.geom.KH == 1:
                pick.append(name)
                break
        for name in pick:
            p = plans[name]
            for ch in p.exact_chunks:
                rows = min(32, ch.n_pix)
                A = rng.integers(0, 256, size=(ch.n_pad, ch.klen), dtype=np.uint8)
                A[:rows] = rng.integers(0, 256, size=(rows, ch.klen), dtype=np.uint8)
                B = rng.integers(-128, 128, size=(ch.klen, ch.oc), dtype=np.int8)
                got = D._exactconv_ref(A[:rows], B)
                ref = EO.reference_exact(ch.spec, A[:rows][None, :, :], [B], None)
                self.assertTrue(np.array_equal(got, ref),
                                "%s chunk %d exactconv ref mismatch" % (name, ch.idx))
                self.assertEqual(len(D.pack_chunk_a(p, ch, A)),
                                 ch.n_pad * ch.klen)
                w_actual = np.asarray(self._weight_of(p, name), dtype=np.int8)
                bb = D.pack_chunk_b(p, ch, w_actual)
                self.assertEqual(len(bb), ch.b_buf_bytes)
                wph, bias = EO.unpack_b(ch.spec, bb, ch.n_blocks)
                self.assertIsNone(bias)
                self.assertTrue(np.array_equal(
                    wph[0], D.chunk_b_matrix(p, ch, w_actual)))

    def _weight_of(self, plan, name):
        ir = self.irs["mobile"][0]
        nd = next(n for n in ir["nodes"] if n.get("out") == name)
        return D.const_env_from_ir(ir)[nd["in"][3]]

    # -- im2col recipe coverage ---------------------------------------------
    def test_a_recipes_match_reference(self):
        rng = np.random.default_rng(11)
        picks = []

        def add(tag, name, why):
            if (tag, name) not in [p[:2] for p in picks]:
                picks.append((tag, name, why))
        for tag in ("mobile", "shuffle"):
            plans = self.plans[tag]
            for name, p in plans.items():
                g = p.geom
                if g.kind == "std" and g.sh == 2 and g.needs_xpad:
                    add(tag, name, "std s2 pad")
                    break
            for name, p in plans.items():
                g = p.geom
                if g.kind == "dw" and g.sh == 2 and g.KH == 3:
                    add(tag, name, "dw s2 k3")
                    break
            for name, p in plans.items():
                g = p.geom
                if g.kind == "dw" and g.sh == 1 and g.KH == 3:
                    add(tag, name, "dw s1 k3")
                    break
            for name, p in plans.items():
                if any(len(sp.chunks) > 1 for sp in p.spans):
                    add(tag, name, "k-split")
                    break
        self.assertGreaterEqual(len(picks), 4)
        for tag, name, why in picks:
            plans = self.plans[tag]
            p = plans[name]
            g = p.geom
            x = rng.integers(0, 256, size=(g.N, g.H, g.W, g.C), dtype=np.uint8)
            bufs = D.execute_a_chunks(p, np.ascontiguousarray(x).reshape(-1))
            for a in p.a_chunks:
                ref = D.build_A_reference(g, x, p.xzp,
                                          block_c0=(a.block_c0 if g.is_dw else None))
                ref = ref[:, a.k0:a.k0 + a.klen]
                got = bufs[a.buf].reshape(a.n_pad, a.klen)[:a.n_pix]
                self.assertTrue(np.array_equal(got, ref),
                                "%s %s (%s) A chunk %r recipe mismatch"
                                % (tag, name, why, a.key))

    # -- full-model bitwise checks -----------------------------------------
    def test_full_model_mobile_dd_bitwise(self):
        ir, xin, xout = self.irs["mobile"]
        st = D.simulate_model(ir, xin, mode="dd", w_mode="replicated",
                              plans=self.plans["mobile"])
        self.assertEqual(st["qconv_layers"], 52)
        self.assertEqual(st["qconv_elems"], 6678112)
        self.assertEqual(st["qconv_mismatch"], 0)
        self.assertEqual(st["qconv_layers_bad"], 0)
        self.assertTrue(st["final_equal_golden"])
        self.assertEqual(st["output_sha256"],
                         "08e522ed27ab402a45e784de93eb0d515d2b072f178d450a16d1cc0511ae7981")
        self.assertEqual(
            st["output_sha256"],
            hashlib.sha256(np.ascontiguousarray(xout).tobytes()).hexdigest())

    def test_full_model_shuffle_dd_and_int32_wrap(self):
        ir, xin, xout = self.irs["shuffle"]
        st = D.simulate_model(ir, xin, mode="dd", w_mode="replicated",
                              plans=self.plans["shuffle"])
        self.assertEqual(st["qconv_layers"], 56)
        self.assertEqual(st["qconv_elems"], 1950200)
        self.assertEqual(st["qconv_mismatch"], 0)
        self.assertEqual(st["qconv_layers_bad"], 0)
        self.assertTrue(st["final_equal_golden"])
        self.assertEqual(st["output_sha256"],
                         "3f13694c3151b054165b1d4b6e9d5d16bc0b587cde527da511e5a58bdb180cdb")
        # dead channels overflow int32 and wrap; bitwise result still matches
        self.assertGreater(st["max_abs_acc"], (1 << 31) - 1)
        self.assertEqual(st["max_abs_acc"], 2147519706)

    def test_f32_requant_would_fail(self):
        ir, xin, _ = self.irs["mobile"]
        st = D.simulate_model(ir, xin, mode="f32", w_mode="replicated",
                              plans=self.plans["mobile"])
        self.assertGreater(st["qconv_mismatch"], 0)
        self.assertFalse(st["final_equal_golden"])

    def test_broadcast_inventory_mode_runs_exact(self):
        ir, xin, _ = self.irs["mobile"]
        plans = D.build_model_plans(ir, "broadcast")
        st = D.simulate_model(ir, xin, mode="dd", w_mode="broadcast", plans=plans)
        self.assertEqual(st["qconv_mismatch"], 0)
        self.assertTrue(st["final_equal_golden"])

    # -- arithmetic unit tests ---------------------------------------------
    def test_i32_wrap_and_dd_stress(self):
        self.assertEqual(int(D.i32_wrap(1 << 31)), -(1 << 31))
        self.assertEqual(int(D.i32_wrap((1 << 31) - 1)), (1 << 31) - 1)
        self.assertEqual(int(D.i32_wrap(2147519706)), -2147447590)
        self.assertEqual(int(D.i32_wrap(-(1 << 31) - 1)), (1 << 31) - 1)
        rng = np.random.default_rng(123)
        n, oc = 50000, 8
        tot = rng.integers(-(1 << 31), 1 << 31, size=(n, oc), dtype=np.int64)
        tot = D.i32_wrap(tot)
        r32 = (10.0 ** rng.uniform(-8, 0, size=oc)).astype(f32)
        for out_dtype, yzp, lo, hi in (("u8", 128, 0, 255), ("i8", -3, -128, 127)):
            ydd, _ = D.dd_requant(tot, r32, yzp, out_dtype)
            y64, _ = D.exact64_requant(tot, r32, yzp, out_dtype)
            self.assertTrue(np.array_equal(ydd, y64),
                            "%s dd stress mismatches=%d" % (out_dtype,
                                                           np.count_nonzero(ydd != y64)))
            self.assertLessEqual(int(ydd.min()), hi)
            self.assertGreaterEqual(int(ydd.min()), lo)

    def test_invalid_geometry_errors(self):
        nd = {"out": "bad", "in": [], "attrs": {
            "x_shape": [1, 8, 4, 4], "w_shape": [8, 1, 3, 3],
            "group": 1, "pads": [0, 0, 0, 0], "strides": [1, 1],
            "dilations": [2, 2]}}
        with self.assertRaises(XmnpuError) as cm:
            D.parse_qconv_geom(nd, "u8")
        self.assertEqual(cm.exception.code, "E_INT8_DEVICE_DILATION")
        nd["attrs"]["dilations"] = [1, 1]
        nd["attrs"]["group"] = 2
        with self.assertRaises(XmnpuError) as cm:
            D.parse_qconv_geom(nd, "u8")
        self.assertEqual(cm.exception.code, "E_INT8_DEVICE_GROUP")
        nd["attrs"]["group"] = 1
        nd["attrs"]["x_shape"] = [1, 16, 4, 4]
        nd["attrs"]["w_shape"] = [8, 8, 3, 3]
        with self.assertRaises(XmnpuError) as cm:
            D.parse_qconv_geom(nd, "u8")
        self.assertEqual(cm.exception.code, "E_INT8_DEVICE_GEOM")

    def test_build_plan_diagnostics(self):
        ir = self.irs["mobile"][0]
        consts = D.const_env_from_ir(ir)
        metas = ir["buffers"]
        nd = next(n for n in ir["nodes"] if n.get("out") == "v_480_quantized")
        w_name = nd["in"][3]
        x_name = nd["in"][0]
        # 1) missing weight constant -> E_INT8_DEVICE_CONST (not KeyError)
        c2 = dict(consts)
        c2.pop(w_name)
        with self.assertRaises(XmnpuError) as cm:
            D.build_plan(nd, c2, metas)
        self.assertEqual(cm.exception.code, "E_INT8_DEVICE_CONST")
        self.assertEqual(cm.exception.node, "v_480_quantized")
        # 2) wrong input dtype -> E_INT8_DEVICE_DTYPE
        m2 = copy.deepcopy(metas)
        m2[x_name]["dtype"] = "i8"
        with self.assertRaises(XmnpuError) as cm:
            D.build_plan(nd, consts, m2)
        self.assertEqual(cm.exception.code, "E_INT8_DEVICE_DTYPE")
        # 3) wrong output physical shape -> E_INT8_DEVICE_GEOM
        m3 = copy.deepcopy(metas)
        m3["v_480_quantized"]["physical_shape"] = [1, 1, 1, 32]
        with self.assertRaises(XmnpuError) as cm:
            D.build_plan(nd, consts, m3)
        self.assertEqual(cm.exception.code, "E_INT8_DEVICE_GEOM")
        # 4) nonzero weight zero point -> E_INT8_DEVICE_WZP with node
        c4 = dict(consts)
        c4[nd["in"][5]] = np.array([1], dtype=np.int8)
        with self.assertRaises(XmnpuError) as cm:
            D.build_plan(nd, c4, metas)
        self.assertEqual(cm.exception.code, "E_INT8_DEVICE_WZP")
        self.assertEqual(cm.exception.node, "v_480_quantized")


class TestInt8DeviceProbes(unittest.TestCase):
    """task-109 probes: manifest/plan/ELF/inputs/golden hashes + local dry-run preflight."""

    @classmethod
    def setUpClass(cls):
        import importlib.util
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "artifacts", "xmnpu", "int8", "device_probes", "run_probe.py")
        spec = importlib.util.spec_from_file_location("xmnpu_int8_run_probe", path)
        cls.RP = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.RP)
        cls.man = cls.RP._load_manifest()

    def test_manifest_basics(self):
        probes = self.man["probes"]
        self.assertEqual(set(probes), {"quant_dd_mobile", "quant_dd_shuffle", "qadd_v339"})
        self.assertEqual(self.man["runner"]["sha256"],
                         self.RP._sfile(self.RP.RUNNER))
        for pid, e in probes.items():
            self.assertRegex(e["plan_sha256"], r"^[0-9a-f]{64}$")
            self.assertEqual(e["sim_bad"], 0)
            self.assertIn("lead-approved plan sha256", e["gates"][0])

    def test_probe_rebuild_matches_manifest(self):
        import tempfile
        for pid, e in self.man["probes"].items():
            r = self.RP.build_probe(pid)
            self.assertEqual(self.RP._sha(r["plan"]), e["plan_sha256"], pid)
            self.assertEqual(len(r["plan"]), e["plan_bytes"], pid)
            self.assertEqual(self.RP._sha(r["golden"]), e["golden"]["sha256"], pid)
            self.assertEqual(r["sim_bad"], 0, pid)
            for en, em in e["elfs"].items():
                self.assertEqual(self.RP._sha(r["elfs"][en]), em["sha256"], (pid, en))
                self.assertEqual(len(r["elfs"][en]), em["bytes"], (pid, en))
            for fn, fm in e["inputs"].items():
                self.assertEqual(self.RP._sha(r["files"][fn]), fm["sha256"], (pid, fn))
            with tempfile.TemporaryDirectory() as td:
                bdir = os.path.join(td, "bundle")
                edir = os.path.join(td, "dryrun")
                self.RP.build_bundle(pid, bdir)
                for n in ("plan.xkg", "golden.bin"):
                    self.assertTrue(os.path.exists(os.path.join(bdir, n)))
                dr = self.RP.dry_run(pid, bundle_dir=bdir, evidence_dir=edir,
                                     write_artifact=False)
                self.assertTrue(dr["preflight_ok"], (pid, dr["preflight"]))
                self.assertEqual(dr["preflight"]["unwaived_errors"], 0, pid)
                self.assertTrue(os.path.exists(os.path.join(edir, "preflight.json")))
                if pid == "qadd_v339":
                    self.assertEqual(dr["exhaustive_65536_bad"], 0)

    def test_device_compare_padding(self):
        r = self.RP.build_quant_dd("shuffle")
        gold = r["golden"]
        n = len(gold)
        pad = 91136 - n
        self.assertEqual(pad, 192)
        got = gold + bytes([0]) * pad
        cmp = self.RP._compare_output(got, gold, 0)
        self.assertTrue(cmp["ok"], cmp)
        self.assertEqual(cmp["trim_ndiff"], 0)
        self.assertEqual(cmp["pad_bytes"], 192)
        self.assertEqual(cmp["trim_sha256"], self.RP._sha(gold))
        # padded tail must equal zp; a single wrong pad byte fails
        bad = bytearray(got)
        bad[-1] = 1
        self.assertFalse(self.RP._compare_output(bytes(bad), gold, 0)["ok"])
        # logical byte mismatch fails
        bad = bytearray(got)
        bad[0] ^= 1
        self.assertFalse(self.RP._compare_output(bytes(bad), gold, 0)["ok"])
        # qadd has no padding: extra tail must fail
        self.assertFalse(self.RP._compare_output(gold + b"\x00", gold, None)["ok"])
        self.assertTrue(self.RP._compare_output(gold, gold, None)["ok"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
