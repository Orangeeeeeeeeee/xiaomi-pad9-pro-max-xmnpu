#!/usr/bin/env python3
"""QGAP -> exactconv+merge+dd+trim 离线切片原型自测（task-89, kc-conv2）.

不触设备、不依赖 GC 生产代码：用既有已登记 ELF
(exactconv_int8.elf + int8_kernels.elf + demo_add_u8_copy.elf) 的切片，
验证移动端 QGAP 语义 bitwise 对齐 golden（models/golden/mobilenetv2_int8.ref.npz）。
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import xmnpu_int8_qgap as QG


class TestInt8QgapSlice(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = QG.build_slice("mobile")

    def test_01_metadata_and_shape(self):
        r = self.r
        self.assertEqual(r["spec"]["C"], 1280)
        self.assertEqual(r["spec"]["n_sp"], 49)
        self.assertEqual(r["spec"]["Ck"], 98)
        self.assertEqual(r["spec"]["OC"], 8)
        self.assertEqual(r["spec"]["R"], 64)
        self.assertEqual(r["spec"]["n_blocks"], 20)
        self.assertEqual(r["spec"]["n_pix"], 1280)
        self.assertEqual(r["spec"]["xzp"], 0)
        self.assertEqual(r["spec"]["yzp"], 0.0)
        self.assertEqual(r["nodes"], 4)
        self.assertEqual(r["node_breakdown"],
                         dict(exact=1, merge=1, dd=1, trim=1))
        self.assertEqual(r["gold_bad"], 0)
        self.assertEqual(r["pc_bad"], 0)
        self.assertEqual(r["tot_bad"], 0)
        self.assertEqual(r["r0_bad"], 0)
        self.assertEqual(r["dup_inconsistent"], 0)

    def test_02_output_bitwise_golden(self):
        r = self.r
        self.assertEqual(r["out_sha"], r["gold_sha"])
        self.assertEqual(r["out"].tobytes(), r["gold"].tobytes())
        self.assertEqual(len(r["out"]), 1280)
        self.assertEqual(r["gold_sha"],
                         "454a9f21165ae366c327fbd4c9f58427978111661ca6f91c9372dc6dcd2fcfe8")

    def test_03_plan_lines_and_buffers(self):
        r = self.r
        plan = r["plan"]
        lines = plan.splitlines()
        nodes = [l for l in lines if l.startswith("node ")]
        self.assertEqual(len(nodes), 4)
        self.assertIn("exactconv_int8.elf ExactConv_u8_ws8_p1_c98_o8_f32Kernel", nodes[0])
        self.assertIn("shared=0x20000", nodes[0])
        self.assertIn("int8_kernels.elf Int8MergeS32Kernel", nodes[1])
        self.assertIn("int8_kernels.elf Int8DdRequantU8Kernel", nodes[2])
        self.assertIn("demo_add_u8_copy.elf DemoAddKernel", nodes[3])
        self.assertIn("block=512 dispatch=1280", nodes[3])
        names = [b[0] for b in r["bufs"]]
        for need in ("a_x", "b_w", "p_f32", "t_s32", "r32_p", "y_out"):
            self.assertIn(need, names)
        self.assertEqual(r["out_paths"], ["y_out"])
        self.assertEqual(r["bytes_in"], 182080)

    def test_04_input_files_sizes(self):
        r = self.r
        files = r["files"]
        self.assertEqual(len(files["a_x"]), 1280 * 98)          # u8 A
        self.assertEqual(len(files["b_w"]), 20 * 784)           # replicated s8 weights
        self.assertEqual(len(files["r32_p"]), 20 * 512 * 4)     # replicated r32
        # A layout: x energies in first 49 cols, xzp in next 49
        import numpy as np
        a = np.frombuffer(files["a_x"], dtype=np.uint8).reshape(1280, 98)
        self.assertTrue((a[:, 49:] == 0).all())
        self.assertTrue((a[:, :49] <= 255).all())

    def test_05_multi_stage_sha_stable(self):
        # 重复构建应完全一致（无随机性）
        r2 = QG.build_slice("mobile")
        self.assertEqual(r2["plan"], self.r["plan"])
        self.assertEqual(r2["out_sha"], self.r["out_sha"])
        self.assertEqual(r2["gold_sha"], self.r["gold_sha"])


if __name__ == "__main__":
    unittest.main()
