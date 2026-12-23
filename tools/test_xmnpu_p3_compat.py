#!/usr/bin/env python3
"""test_xmnpu_p3_compat.py — P3 兼容性测试：f16 / f32 / int8 × --opt/--memplan/--passes（host-only）。

覆盖（task-86 第 3 项，与 kc-ir task-83 的 int8/f32 precision 通路对齐）：
* f16：mnist / super_resolution 的 base、opt、memplan、opt_memplan 编译状态 ok，opt/memplan 不改输出
  （compile_model 的 interpret 参考 outputs_fnv64 与 base 逐位一致）。
* f32 非量化图：仍走 legacy 路径，返回 lowering_unsupported（E_LOWERING 诊断）而不是崩溃；
  `lowering='p1', precision='f32'` 抛 E_DTYPE。
* f32 + int8 量化图（QDQ/QLinear*）：`compile_model(precision="f32")` 走 `tools/xmnpu_onnx_int8.py`
  量化路由。可编译子集（per-tensor scalar QDQ；以及 lower_graph 覆盖的 qconv/qadd/qmatmul/qgap/reshape）
  在 compile 前由 `xmnpu_int8_ops.lower_graph` 降为原生 GC 节点，`--opt/--memplan` 组合下仍成功且参考
  输出逐位一致（见 `test_int8_qdq_slice_opt_memplan_bitwise`；
  `tools/test_xmnpu_int8_graph_compile.py` 另验整图 mobilenetv2_int8 与
  shufflenetv2_int8）。shuffle 整图在 `--opt/--memplan` 组合下同样成功且参考
  输出逐位一致（`test_int8_f32_route_with_opt_and_memplan_positive_and_controlled_failure`）。
  未覆盖的 int8 几何（per-axis QDQ）仍必须以 `E_INT8_QDQ_UNSUPPORTED` 受控失败
  （不生成假 plan、不裸 traceback），`--opt/--memplan` 不改变该诊断；
  同时 `xmnpu_passes.optimize_graph` 作用在 int8 图上不破坏语义（lower→interpret_ir 与 golden 逐位一致）。
* CLI：`--opt --memplan --passes ...` 正常退出 0 且 report 含 optimization/memplan 字段；
  `--precision f32 --opt --memplan` 在非量化图上退出码 3（lowering_unsupported）。

不触设备：全部 compile_model/CLI 本地调用，无 adb/su/socket。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(TOOLS_DIR)
PY = sys.executable
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

import xmnpu_compile as XC  # noqa: E402
import xmnpu_ir as IR  # noqa: E402

MODELS_DIR = os.path.join(ROOT, "models", "prepared")
MNIST = os.path.join(MODELS_DIR, "mnist.onnx")
SUPER_RES = os.path.join(MODELS_DIR, "super_resolution.onnx")
MOBILE_INT8 = os.path.join(MODELS_DIR, "mobilenetv2_int8.onnx")
SHUFFLE_INT8 = os.path.join(MODELS_DIR, "shufflenetv2_int8.onnx")
INT8_MODULE = os.path.join(TOOLS_DIR, "xmnpu_onnx_int8.py")
GOLDEN_DIR = os.path.join(ROOT, "models", "golden")
FROZEN_MNIST_SHA = "5c650c473905b449a04e03c9f709d9602274241a0437d5c2beac8123142393f4"


def _cli(args, timeout=120):
    return subprocess.run([PY, os.path.join(TOOLS_DIR, "xmnpu_compile.py")] + args,
                          capture_output=True, text=True, timeout=timeout,
                          cwd=os.path.dirname(TOOLS_DIR))


class P3PrecisionCompatTests(unittest.TestCase):
    def test_f16_opt_and_memplan_combos_bitwise(self):
        for model in (MNIST, SUPER_RES):
            base = XC.compile_model(model, default_batch=1, precision="f16", run_reference=True)
            self.assertEqual(base.status, "ok", model)
            self.assertTrue(base.outputs_fnv64, model)
            for kw in ({"optimize": True}, {"memplan": True},
                       {"optimize": True, "memplan": True}):
                res = XC.compile_model(model, default_batch=1, precision="f16",
                                       run_reference=True, **kw)
                self.assertEqual(res.status, "ok", (model, kw))
                self.assertEqual(dict(res.outputs_fnv64), dict(base.outputs_fnv64),
                                 (model, kw))
            # affine pass is opt-in and must also compile (bitwise equality is
            # not guaranteed by contract; checked in xmnpu_p3_compare / fusion notes)
            affine = XC.compile_model(model, default_batch=1, precision="f16",
                                      optimize=True, passes=["fold", "simplify", "identity",
                                                             "conv_affine", "fuse", "dce"])
            self.assertEqual(affine.status, "ok", model)
            self.assertGreater(affine.plan_bytes, 0)

    def test_f32_nonquant_stays_lowering_unsupported(self):
        for kw in ({}, {"optimize": True}, {"memplan": True},
                   {"optimize": True, "memplan": True}):
            res = XC.compile_model(MNIST, default_batch=1, precision="f32", **kw)
            self.assertEqual(res.status, "lowering_unsupported", kw)
            self.assertEqual(res.plan_bytes, 0, kw)
            codes = {d.code for d in (res.diagnostics or [])}
            self.assertIn("E_LOWERING", codes, kw)
        with self.assertRaises(IR.XmnpuError) as cm:
            XC.compile_model(MNIST, default_batch=1, precision="f32", lowering="p1")
        self.assertEqual(cm.exception.code, "E_DTYPE")

    def test_int8_f32_route_with_opt_and_memplan_positive_and_controlled_failure(self):
        """shuffle 整图在 --opt/--memplan 下成功且输出一致；未覆盖 QDQ 仍受控失败。"""
        if not os.path.exists(INT8_MODULE) or not os.path.exists(os.path.join(TOOLS_DIR, "xmnpu_int8_ops.py")):
            self.skipTest("tools/xmnpu_onnx_int8.py / xmnpu_int8_ops.py not present")
        base = XC.compile_model(SHUFFLE_INT8, default_batch=1, precision="f32",
                                run_reference=True)
        self.assertEqual(base.status, "ok")
        self.assertGreater(base.plan_bytes, 0)
        self.assertTrue(base.outputs_fnv64)
        for kw in ({"optimize": True}, {"memplan": True},
                   {"optimize": True, "memplan": True}):
            res = XC.compile_model(SHUFFLE_INT8, default_batch=1, precision="f32",
                                   run_reference=True, **kw)
            self.assertEqual(res.status, "ok", kw)
            self.assertGreater(res.plan_bytes, 0, kw)
            self.assertEqual(dict(res.outputs_fnv64), dict(base.outputs_fnv64), kw)
        # 受控失败守卫：per-axis QDQ 不能被静默近似；--opt/--memplan 不改变诊断。
        import onnx
        from onnx import TensorProto, helper
        with tempfile.TemporaryDirectory(prefix="xmnpu_p3_int8_bad_") as td:
            path = os.path.join(td, "per_axis.onnx")
            inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 224, 224])
            out = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 3, 224, 224])
            q = helper.make_node("QuantizeLinear", ["input", "scale", "zp"], ["q"], axis=1)
            dq = helper.make_node("DequantizeLinear", ["q", "scale", "zp"], ["out"], axis=1)
            graph = helper.make_graph(
                [q, dq], "per_axis", [inp], [out],
                [helper.make_tensor("scale", TensorProto.FLOAT, [3], [0.1, 0.2, 0.3]),
                 helper.make_tensor("zp", TensorProto.UINT8, [3], [0, 0, 0])])
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
            model.ir_version = 7
            onnx.save(model, path)
            bad_out = os.path.join(td, "out_bad")
            with self.assertRaises(IR.XmnpuError) as cm:
                XC.compile_model(path, default_batch=1, precision="f32",
                                 optimize=True, memplan=True, out_dir=bad_out)
            self.assertEqual(cm.exception.code, "E_INT8_QDQ_UNSUPPORTED")
            self.assertFalse(os.path.exists(os.path.join(bad_out, "plan.xkg")))
            r = _cli([path, "--precision", "f32", "--default-batch", "1",
                      "--opt", "--memplan", "--json", "--out", os.path.join(td, "out_cli")])
            self.assertEqual(r.returncode, 2, r.stderr[-400:])
            self.assertNotIn("Traceback", r.stderr)
            self.assertIn("E_INT8_QDQ_UNSUPPORTED", r.stdout + r.stderr)
            self.assertFalse(os.path.exists(os.path.join(td, "out_cli", "plan.xkg")))

    def test_int8_qdq_slice_opt_memplan_bitwise(self):
        """per-tensor QDQ 子集在 --opt/--memplan 下仍成功且参考输出逐位一致。"""
        if not os.path.exists(INT8_MODULE) or not os.path.exists(os.path.join(TOOLS_DIR, "xmnpu_int8_ops.py")):
            self.skipTest("tools/xmnpu_onnx_int8.py / xmnpu_int8_ops.py not present")
        import onnx
        from onnx import TensorProto, helper
        with tempfile.TemporaryDirectory(prefix="xmnpu_p3_int8_qdq_") as td:
            path = os.path.join(td, "qdq_slice.onnx")
            inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 32, 32])
            out = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 3, 32, 32])
            q = helper.make_node("QuantizeLinear", ["input", "scale", "zp"], ["q"], axis=0)
            dq = helper.make_node("DequantizeLinear", ["q", "scale", "zp"], ["out"], axis=0)
            graph = helper.make_graph(
                [q, dq], "qdq_slice", [inp], [out],
                [helper.make_tensor("scale", TensorProto.FLOAT, [], [0.018658448]),
                 helper.make_tensor("zp", TensorProto.UINT8, [], [114])])
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
            model.ir_version = 7
            onnx.save(model, path)
            base = XC.compile_model(path, precision="f32", run_reference=True)
            self.assertEqual(base.status, "ok")
            self.assertGreater(base.plan_bytes, 0)
            self.assertEqual(base.lowering_stats.get("native_qdq_converted"), 2)
            self.assertTrue(base.outputs_fnv64)
            for kw in ({"optimize": True}, {"memplan": True},
                       {"optimize": True, "memplan": True}):
                res = XC.compile_model(path, precision="f32", run_reference=True, **kw)
                self.assertEqual(res.status, "ok", kw)
                self.assertGreater(res.plan_bytes, 0, kw)
                self.assertEqual(dict(res.outputs_fnv64), dict(base.outputs_fnv64), kw)

    def test_int8_opt_passes_preserve_local_semantics(self):
        """opt passes 在 int8 图上运行后，lowering + interpret_ir 仍与 golden 逐位一致。"""
        import numpy as np
        import xmnpu_onnx_importer as IM
        import xmnpu_lowering as L
        import xmnpu_onnx_int8 as I8
        import xmnpu_passes as P
        g = IM.import_onnx(MOBILE_INT8)
        res = P.optimize_graph(g, passes=["fold", "simplify", "identity",
                                          "conv_affine", "fuse", "dce"])
        self.assertEqual(res.diagnostics, [])
        self.assertFalse(P.has_fused_nodes(g))
        lr = L.lower_graph(g, precision="f32")
        self.assertEqual(lr.stats.get("schema"), "xmnpu_int8_semantic_v1")
        data = np.load(os.path.join(GOLDEN_DIR, "mobilenetv2_int8.ref.npz"))
        in_key = next(k for k in data.files if k.startswith("in::"))
        out_key = next(k for k in data.files if k.startswith("out::"))
        feed = np.asarray(data[in_key], dtype=np.float32)
        golden = np.asarray(data[out_key], dtype=np.float32)
        got = I8.interpret_ir(lr.legacy_ir, {"input": feed})["output"]
        self.assertTrue(np.array_equal(got, golden))

    def test_cli_opt_memplan_passes_and_f32_exit_codes(self):
        with tempfile.TemporaryDirectory(prefix="xmnpu_p3_compat_") as td:
            out = os.path.join(td, "out")
            r = _cli([MNIST, "--precision", "f16", "--default-batch", "1", "--opt",
                      "--passes", "fold,simplify,identity,conv_affine,fuse,dce",
                      "--memplan", "--json", "--out", out])
            self.assertEqual(r.returncode, 0, r.stderr[-500:])
            rep = json.load(open(os.path.join(out, "compile_report.json"), encoding="utf-8"))
            self.assertEqual(rep.get("status"), "ok")
            self.assertIn("optimization", rep)
            self.assertIn("memplan", rep)
            self.assertIn("conv_affine", rep["optimization"]["stats"]["passes"])
            # default (no --opt/--memplan) keeps frozen mnist plan sha
            out2 = os.path.join(td, "default")
            r2 = _cli([MNIST, "--precision", "f16", "--default-batch", "1", "--json", "--out", out2])
            self.assertEqual(r2.returncode, 0, r2.stderr[-500:])
            plan = open(os.path.join(out2, "plan.xkg"), "rb").read()
            import hashlib
            self.assertEqual(hashlib.sha256(plan).hexdigest(), FROZEN_MNIST_SHA)
            # f32 non-quant with --opt/--memplan -> exit code 3 (lowering_unsupported), no crash
            r3 = _cli([MNIST, "--precision", "f32", "--default-batch", "1", "--opt",
                       "--memplan", "--json"])
            self.assertEqual(r3.returncode, 3, f"rc={r3.returncode} err={r3.stderr[-400:]}")
            self.assertNotIn("Traceback", r3.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
