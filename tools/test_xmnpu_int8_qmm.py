#!/usr/bin/env python3
"""QMM 最小切片原型离线测试（不触设备）。

覆盖 tools/xmnpu_int8_qmm.py：两模型最终 QLinearMatMul 的 exactconv+merge+dd
切片节点数、输出与 golden 逐字节一致、plan 结构/输入文件完整性。
"""

import os
import re
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
