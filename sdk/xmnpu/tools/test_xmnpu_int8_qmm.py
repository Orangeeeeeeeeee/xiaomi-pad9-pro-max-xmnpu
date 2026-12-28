#!/usr/bin/env python3
"""QMM 最小切片原型离线测试（不触设备）。

覆盖 tools/xmnpu_int8_qmm.py：两模型最终 QLinearMatMul 的 exactconv+merge+dd
切片节点数、输出与 golden 逐字节一致、plan 结构/输入文件完整性。
另含 Q59：编译路由 per-row a_scale/a_zp fail-closed 负例（标量路径不受影响）
与 importer 既有形状拒绝回归（importer/语义行为未改）。
"""

import os
import re
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import xmnpu_int8_ops as I8OPS
import xmnpu_onnx_importer as IM
from xmnpu_ir import XmnpuError
import xmnpu_int8_qmm as Q
import xmnpu_int8_plan as IP


class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.slices = {tag: Q.build_slice(tag) for tag in ("mobile", "shuffle")}

    def test_mobile_slice(self):
        r = self.slices["mobile"]
        self.assertEqual(r["nodes"], 336)
        self.assertEqual(r["node_breakdown"],
                         {"exact": 165, "merge": 165, "dd": 6})
        self.assertEqual(r["gold_bad"], 0)
        self.assertEqual(r["exact64_bad"], 0)
        self.assertEqual(r["sim_total_bad"], 0)
        self.assertEqual(r["sim_dd_bad"], 0)
        self.assertEqual(r["out_sha"], r["gold_sha"])
        self.assertEqual(
            r["out_sha"],
            "eb617ca1ff1e435f2e2870d36e5e8300fe343481427a1b1adb00c64004a99265")
        self.assertEqual(len(r["files"]), 337)
        self.assertEqual(len(r["bufs"]), 673)
        self.assertEqual(r["plan"].count("edge "), 335)
        self.assertEqual(r["plan"].count("\n"), 1345)

    def test_shuffle_slice(self):
        r = self.slices["shuffle"]
        self.assertEqual(r["nodes"], 270)
        self.assertEqual(r["node_breakdown"],
                         {"exact": 132, "merge": 132, "dd": 6})
        self.assertEqual(r["gold_bad"], 0)
        self.assertEqual(r["exact64_bad"], 0)
        self.assertEqual(r["sim_total_bad"], 0)
        self.assertEqual(r["sim_dd_bad"], 0)
        self.assertEqual(r["out_sha"], r["gold_sha"])
        self.assertEqual(
            r["out_sha"],
            "e0eb13850967f80f2e0610325ad6bf14d690a7d2bc2be2a665043d36a46798d7")
        self.assertEqual(len(r["files"]), 271)
        self.assertEqual(len(r["bufs"]), 541)
        self.assertEqual(r["plan"].count("edge "), 269)
        self.assertEqual(r["plan"].count("\n"), 1081)

    def test_plan_structure(self):
        for tag, r in self.slices.items():
            bufs = {b[0] for b in r["bufs"]}
            node_lines = [ln for ln in r["plan"].splitlines()
                          if ln.startswith("node ")]
            self.assertEqual(len(node_lines), r["nodes"])
            # exact/merge/dd 每个节点都带 3 个 TMA arg + 3 个 u32 arg
            for ln in node_lines:
                self.assertEqual(ln.count("tma:"), 3, ln[:120])
                self.assertEqual(ln.count("arg=u32:"), 3, ln)
                self.assertTrue(ln.startswith("node n"))
            # 所有节点 id 唯一
            ids = [ln.split()[1] for ln in node_lines]
            self.assertEqual(len(set(ids)), len(ids))
            # 每节点 TMA 引用的 buffer 都存在
            for ln in node_lines:
                for m in re.finditer(r"tma:([A-Za-z0-9_]+):", ln):
                    self.assertIn(m.group(1), bufs, ln)
            # 输出只有 6 个 compact chunk
            self.assertEqual(len(r["out_paths"]), 6)
            for nm in r["out_paths"]:
                self.assertIn(nm, bufs)
            # inputs 文件总字节数
            self.assertEqual(sum(len(b) for b in r["files"].values()),
                             r["bytes_in"])

    def test_node_pattern(self):
        r = self.slices["mobile"]
        self.assertEqual(r["node_breakdown"]["exact"], 165)
        p = r["plan"]
        # 首个 exact 节点、首个 merge 节点、首个 dd 节点名字
        self.assertIn("node n0_ec_q0_0", p)
        self.assertIn("node n80_merge_q0_0", p)
        # dd 节点 kernel 与 u32 yzp 参数
        self.assertIn("Int8DdRequantU8Kernel", p)
        self.assertEqual(p.count(IP.EXACTCONV_ELF),
                         r["node_breakdown"]["exact"])
        self.assertEqual(p.count(IP.INT8_KERNELS_ELF),
                         r["node_breakdown"]["merge"] +
                         r["node_breakdown"]["dd"])

    def test_only_replicated(self):
        with self.assertRaises(ValueError):
            Q.build_slice("mobile", w_mode="broadcast")


def _qmm_node(a_s_arr, a_z_arr, m=2, k=3, n=4):
    """最小 qlinear_matmul_u8 语义节点（直接喂 _build_qmm，绕过 importer）。"""
    rng = np.random.default_rng(7)
    w = rng.integers(-8, 8, size=(k, n), dtype=np.int8)
    nd = {"op": "qlinear_matmul_u8", "name": "qmm0", "out": "y",
          "in": ["x", "as", "az", "w", "ws", "wz", "ys", "yz"]}
    buffers = {"x": {"dtype": "u8", "shape": [m, k]},
               "y": {"dtype": "u8", "shape": [m, n]},
               "w": {"dtype": "i8", "shape": [k, n]}}
    consts = {"as": a_s_arr, "az": a_z_arr, "w": w,
              "ws": np.float32(0.02), "wz": np.zeros(n, dtype=np.int8),
              "ys": np.float32(0.05), "yz": np.int8(0)}
    return nd, buffers, consts


class QmmAscaleGuard(unittest.TestCase):
    """Q59：编译路由 per-row a_scale/a_zp fail-closed；标量（size==1）路径不变。"""

    def test_scalar_ascale_compiles(self):
        # 标量 shape [] 与 1 元素 shape [1] 均按现有语义（size==1，plan 读
        # a_scale[0]）放行；per-row 才 fail-closed。
        for a_s, a_z in ((np.float32(0.05), np.int8(1)),
                         (np.array([0.05], dtype=np.float32),
                          np.array([1], dtype=np.int8))):
            nd, buffers, consts = _qmm_node(a_s, a_z)
            sub, din, dout = I8OPS._build_qmm(nd, buffers, consts, 0)
            self.assertTrue(sub["nodes"])
            self.assertEqual(dout, {"y": "y"})

    def test_perrow_ascale_failclosed(self):
        # Q58 审计 P1 场景：a_scale/a_zp 同形 per-row，importer 接受、语义
        # 路由正确，但编译 plan 只读 a_scale[0] → 必须结构化报错而非静默近似。
        nd, buffers, consts = _qmm_node(
            np.array([0.05, 0.20], dtype=np.float32),
            np.array([1, 2], dtype=np.int8))
        with self.assertRaises(XmnpuError) as cm:
            I8OPS._build_qmm(nd, buffers, consts, 0)
        self.assertEqual(cm.exception.code, "E_INT8_OP_UNSUPPORTED")
        self.assertIn("a_scale", cm.exception.message)
        self.assertIn("size 2 != 1", cm.exception.message)

    def test_perrow_azp_failclosed(self):
        # 标量 a_scale + per-row a_zp：importer 会因形状不等拒绝，但手写 IR
        # 直达编译路由时 a_zp 同样 fail-closed（同源校验覆盖两个角色）。
        nd, buffers, consts = _qmm_node(
            np.float32(0.05), np.array([1, 2], dtype=np.int8))
        with self.assertRaises(XmnpuError) as cm:
            I8OPS._build_qmm(nd, buffers, consts, 0)
        self.assertEqual(cm.exception.code, "E_INT8_OP_UNSUPPORTED")
        self.assertIn("a_zp", cm.exception.message)

    def test_importer_rejects_mismatched_ascale_azp(self):
        # importer 既有拒绝回归：per-row a_scale + 标量 a_zp → E_SHAPE_INFER
        # （Q59 未改 importer/语义路由的接受行为）。
        from onnx import helper, TensorProto
        node = helper.make_node(
            "QLinearMatMul",
            inputs=["A", "a_scale", "a_zp", "B", "b_scale", "b_zp",
                    "y_scale", "y_zp"],
            outputs=["Y"])
        inits = [
            helper.make_tensor("B", TensorProto.INT8, [3, 4], list(range(-6, 6))),
            helper.make_tensor("a_scale", TensorProto.FLOAT, [2], [0.05, 0.20]),
            helper.make_tensor("a_zp", TensorProto.UINT8, [], [1]),
            helper.make_tensor("b_scale", TensorProto.FLOAT, [], [0.02]),
            helper.make_tensor("b_zp", TensorProto.INT8, [], [0]),
            helper.make_tensor("y_scale", TensorProto.FLOAT, [], [0.05]),
            helper.make_tensor("y_zp", TensorProto.UINT8, [], [0]),
        ]
        graph = helper.make_graph(
            [node], "qmm_perrow",
            inputs=[helper.make_tensor_value_info("A", TensorProto.UINT8, [2, 3])],
            outputs=[helper.make_tensor_value_info("Y", TensorProto.UINT8, [2, 4])],
            initializer=inits)
        model = helper.make_model(graph,
                                  opset_imports=[helper.make_opsetid("", 17)])
        with self.assertRaises(XmnpuError) as cm:
            IM.import_onnx(model, verify=False)
        self.assertEqual(cm.exception.code, "E_SHAPE_INFER")
        self.assertIn("a_scale shape", cm.exception.message)


if __name__ == "__main__":
    unittest.main(verbosity=2)
