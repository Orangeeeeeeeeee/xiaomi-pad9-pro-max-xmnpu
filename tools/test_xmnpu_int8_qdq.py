#!/usr/bin/env python3
"""QDQ (quant_u8_f32/dequant_u8_f32) 离线切片原型自测（task-89, kc-conv2）.

全部离线、不触设备：校验 MobileNetV2/ShuffleNetV2 int8 的 19 个 quant + 36 个
dequant 节点经既有 dense/quant 内核 + 动态 elem ELF（elem_f672a4ca.elf）的
切片与 golden 逐字节一致，并校验计划结构 / 动态 ELF provenance。
"""
import hashlib
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import xmnpu_int8_qdq as Q
import xmnpu_guard as G

F = np.float32


class TestInt8QdqSlice(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = Q.build_slice()
        cls.by_out = {(x["tag"], x["out"]): x for x in cls.r["node_results"]}

    def test_01_inventory_and_zero_mismatch(self):
        r = self.r
        op = r["by_op"]
        self.assertEqual(op["quant_u8_f32"]["nodes"], 19)
        self.assertEqual(op["quant_u8_f32"]["elements"], 1120576)
        self.assertEqual(op["quant_u8_f32"]["bad"], 0)
        self.assertEqual(op["quant_u8_f32"]["core_nodes"], 38)
        self.assertEqual(op["quant_u8_f32"]["trim_nodes"], 27)
        self.assertEqual(op["dequant_u8_f32"]["nodes"], 36)
        self.assertEqual(op["dequant_u8_f32"]["elements"], 933392)
        self.assertEqual(op["dequant_u8_f32"]["bad"], 0)
        self.assertEqual(op["dequant_u8_f32"]["core_nodes"], 74)
        self.assertEqual(op["dequant_u8_f32"]["trim_nodes"], 36)
        self.assertEqual(r["total_bad"], 0)
        self.assertEqual(r["plans"], 55)
        self.assertEqual(r["nodes"], 112)
        self.assertTrue(all(x["mismatches"] == 0 for x in r["node_results"]))
        self.assertTrue(all(x["out_sha"] == x["gold_sha"] for x in r["node_results"]))

    def test_02_key_node_shas(self):
        b = self.by_out
        e = b[("mobile", "v_input_quantized")]
        self.assertEqual(e["n"], 150528)
        self.assertEqual(e["N"], 150528)
        self.assertEqual(e["R"], 294)
        self.assertEqual(e["out_sha"],
                         "51c86f9bfdd20366" + e["out_sha"][16:])
        self.assertEqual(e["out_sha"][:16], "51c86f9bfdd20366")
        self.assertEqual(e["trim_nodes"], 3)
        v = b[("mobile", "v_output")]
        self.assertEqual(v["n"], 1000)
        self.assertEqual(v["core_nodes"], 3)       # zp=75 -> dense+sub+mul
        self.assertEqual(v["out_sha"],
                         "08e522ed27ab402a45e784de93eb0d515d2b072f178d450a16d1cc0511ae7981")
        s = b[("shuffle", "v_output")]
        self.assertEqual(s["out_sha"],
                         "3f13694c3151b054165b1d4b6e9d5d16bc0b587cde527da511e5a58bdb180cdb")
        self.assertEqual(s["core_nodes"], 3)
        d = b[("mobile", "v_627")]
        self.assertEqual(d["n"], 62720)
        self.assertEqual(d["N"], 62976)
        self.assertEqual(d["R"], 123)
        self.assertEqual(d["core_nodes"], 2)

    def test_03_elem_elf_provenance(self):
        r = self.r
        self.assertEqual(r["elem_elf_name"], "elem_f672a4ca.elf")
        self.assertEqual(r["elem_kernels"], 41)
        self.assertEqual(len(r["elem_elf_bytes"]), 68264)
        self.assertEqual(
            hashlib.sha256(r["elem_elf_bytes"]).hexdigest(),
            "a841517ca4c98f2d6a9cfb11cf2d51e8818fd3f25894d925e2e7f75c71e13ea0")
        path = "/tmp/kc_conv2_int8/qdq_bundle/" + r["elem_elf_name"]
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(r["elem_elf_bytes"])
        pv = G.elem_builder_provenance(path)
        self.assertTrue(pv["ok"], pv.get("reason"))
        self.assertEqual(pv["kind"], "dynamic")
        self.assertEqual(pv["kernels"], 41)

    def test_04_plan_structure(self):
        r = self.r
        lines = r["plan"].splitlines()
        nodes = [x for x in lines if x.startswith("node ")]
        edges = [x for x in lines if x.startswith("edge ")]
        self.assertEqual(len(nodes), 112)
        self.assertEqual(len(r["bufs"]), 168)
        self.assertEqual(len(r["files"]), 55)
        self.assertEqual(len(edges), 112 - 55)
        elfs = set(x.split()[2] for x in nodes)
        self.assertEqual(elfs, {"elem_f672a4ca.elf", "dense_cvt.elf", "quant.elf"})
        kne = [x.split()[3] for x in nodes]
        self.assertEqual(kne.count("DenseU8ToF32Kernel"), 36)
        self.assertEqual(kne.count("quant_u8"), 19)
        # 41 unique elem kernels are referenced by 57 elem nodes
        elem_nodes = [x for x in nodes if x.split()[2] == "elem_f672a4ca.elf"]
        self.assertEqual(len(elem_nodes), 57)
        self.assertEqual(len(set(x.split()[3] for x in elem_nodes)), 41)
        # 查一个 quant 节点与一个 dequant(zp!=0) 节点
        q0 = [x for x in nodes if "_q0_mobile_quant" in x]
        self.assertEqual(len(q0), 1)
        self.assertIn("arg=ptr:q0_mobile_qsp arg=ptr:q0_mobile_z arg=u64:150528", q0[0])
        self.assertNotIn("block=", q0[0])          # GC 默认 launch 约定
        vo = [x for x in nodes if "n6_d2_mobile_mul" in x]
        self.assertEqual(len(vo), 1)
        self.assertIn("block=512 dispatch=2 traversal=0 shared=0x20000", vo[0])

    def test_05_numeric_helpers(self):
        rng = np.random.default_rng(0)
        for scale, zp in [(0.01865844801068306, 114), (0.025, 0), (0.17240001261234283, 54)]:
            x = (rng.random(4096).astype(F) * 300.0 - 30.0).astype(F)
            got = Q.sim_quant(x, scale, zp)
            qf = (x / F(scale)).astype(F)
            ref = np.clip(np.rint(qf).astype(np.int32) + zp, 0, 255).astype(np.uint8)
            self.assertEqual(int((got != ref).sum()), 0)
        for scale, zp in [(0.16014458239078522, 75), (0.17240001261234283, 54), (0.02, 0)]:
            u = rng.integers(0, 256, size=4096, dtype=np.uint8)
            got = Q.sim_dequant(u, scale, zp)
            ref = ((u.astype(F) - F(zp)) * F(scale)).astype(F)
            self.assertEqual(int((got != ref).sum()), 0)

    def test_06_trim_estimate(self):
        # trim 节点估计 = ceil(n/65535)（rows 为 TMA u16 字段上限）
        for x in self.r["node_results"]:
            want = (x["n"] + 65534) // 65535
            self.assertEqual(x["trim_nodes"], want, x["out"])


if __name__ == "__main__":
    unittest.main()
