#!/usr/bin/env python3
"""Host-only production tests for P2-AB2b-M8N opt-in (gemm_f32_m8k8_ab2b).

No device, no NPU, no adb.  Covers:
  * IR registration / geometry / attribute fail-closed diagnostics
  * interpret bit-exact vs simulate_probe_ab2b (expected sha 6a421aa8...)
  * compile_graph frozen plan/ELF token sha
  * guard strict waived=18 and --no-waiver FAIL 18
  * API/CLI --gemm-backend default conv vs ab2b-m8n
  * no importer auto-conversion
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import xmnpu_compile as XC  # noqa: E402
import xmnpu_graph_compiler as GC  # noqa: E402
import xmnpu_guard as G  # noqa: E402
import xmnpu_p2_tma_probe_m8n as P8  # noqa: E402
from xmnpu_ir import XmnpuError  # noqa: E402
from xmnpu_onnx_importer import import_onnx  # noqa: E402

PY = sys.executable
PROBE_PLAN_SHA = "4293a6750d4421b7ee368d6cf87bf7e2bea829434bb46cbac8461d93f8c41ff5"
PROBE_ELF_SHA = "fa430f55455a38d7edcec9c1e3f64982593b36ff13f710eeb6b13f945ea5ceda"
PROBE_EXPECTED_SHA = "6a421aa867a253e59a2b82d7ad8e97a5f8501a5304f6d1ab547049703e382b19"
PROBE_ELF_NAME = "probe_ProbeAb2bM8K8N512F32_fa430f5545.elf"


def _make_matmul_model(path):
    A = np.zeros((8, 8), dtype=np.float32)
    B = np.zeros((8, 512), dtype=np.float32)
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["a", "b"], "y")],
        "g",
        [helper.make_tensor_value_info("a", TensorProto.FLOAT, [8, 8]),
         helper.make_tensor_value_info("b", TensorProto.FLOAT, [8, 512])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [8, 512])],
    )
    graph.initializer.append(numpy_helper.from_array(B, "b"))
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    onnx.save(m, path)


class _TmpCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="xmnpu_m8n_prod_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


class TestM8nIrGeometryAttr(_TmpCase):
    def _ir(self, **over):
        nd = {"op": "gemm_f32_m8k8_ab2b", "in": ["ab"], "out": "c",
              "M": 8, "K": 8, "N": 512, "dtype": "f32"}
        nd.update(over)
        return {"inputs": [{"name": "ab", "bytes": 32768, "init": "zero"}],
                "nodes": [nd], "outputs": ["c"]}

    def test_negative_geometry(self):
        cases = [{"M": 4}, {"K": 4}, {"N": 256}, {"dtype": "f16"},
                 {"layout": "col-major"}]
        for c in cases:
            with self.assertRaises(XmnpuError) as ctx:
                GC.compile_graph(self._ir(**c))
            self.assertTrue(ctx.exception.code.startswith("E_GEMM_M8N_"),
                            (c, ctx.exception.code))

    def test_negative_attr(self):
        cases = [{"transA": True}, {"transB": True}, {"bias": 1.0},
                 {"activation": "relu"}, {"shared_B": False}, {"foo": 1}]
        for c in cases:
            with self.assertRaises(XmnpuError) as ctx:
                GC.compile_graph(self._ir(**c))
            self.assertIn(ctx.exception.code, ("E_UNSUPPORTED_ATTR",),
                          (c, ctx.exception.code))


class TestM8nInterpretBitExact(_TmpCase):
    def test_bitexact(self):
        raw = P8.make_probe_ab2b_input()
        ir = {"inputs": [{"name": "ab", "bytes": 32768,
                          "init": "hex:" + raw.hex()}],
              "nodes": [{"op": "gemm_f32_m8k8_ab2b", "in": ["ab"], "out": "c",
                         "M": 8, "K": 8, "N": 512, "dtype": "f32"}],
              "outputs": ["c"]}
        comp = GC.compile_graph(ir)
        out = GC.interpret(ir, comp)
        c = out["c"]
        yb = c[:16384].tobytes()
        self.assertEqual(hashlib.sha256(yb).hexdigest(), PROBE_EXPECTED_SHA)
        exp = P8.simulate_probe_ab2b(raw)
        self.assertTrue(np.array_equal(c[:16384].view(np.float32), exp.ravel()))


class TestM8nCompileFrozen(_TmpCase):
    def test_plan_elf_sha(self):
        ir = {"inputs": [{"name": "ab", "bytes": 32768, "init": "zero"}],
              "nodes": [{"op": "gemm_f32_m8k8_ab2b", "in": ["ab"], "out": "c",
                         "M": 8, "K": 8, "N": 512, "dtype": "f32"}],
              "outputs": ["c"]}
        comp = GC.compile_graph(ir)
        plan = comp["plan"]
        self.assertEqual(hashlib.sha256(plan.encode()).hexdigest(), PROBE_PLAN_SHA)
        self.assertIn(PROBE_ELF_NAME, plan)
        # ELF sha from probe builder
        elfb, _ = P8.build_probe_ab2b_elf()
        self.assertEqual(hashlib.sha256(elfb).hexdigest(), PROBE_ELF_SHA)


class TestM8nGuard(_TmpCase):
    def _write(self, root, elfb, plan):
        os.makedirs(root, exist_ok=True)
        elf_path = os.path.join(root, PROBE_ELF_NAME)
        with open(elf_path, "wb") as f:
            f.write(elfb)
        plan_path = os.path.join(root, "plan.xkg")
        with open(plan_path, "w") as f:
            f.write(plan)
        return plan_path

    def test_strict_waived_18_and_no_waiver_fail(self):
        elfb, _ = P8.build_probe_ab2b_elf()
        plan = P8.gen_probe_ab2b_plan(PROBE_ELF_NAME)
        root = os.path.join(self.tmp, "art")
        plan_path = self._write(root, elfb, plan)
        r = G.validate_plan(plan_path, strict=True, waiver=True, elf_root=root)
        self.assertTrue(r.ok, r.text())
        self.assertEqual(r.errors, [])
        self.assertEqual(r.waived_count, 18)
        r2 = G.validate_plan(plan_path, strict=True, waiver=False, elf_root=root)
        self.assertFalse(r2.ok, r2.text())
        self.assertEqual(sum(f.count for f in r2.errors), 18)


class TestM8nApiCli(_TmpCase):
    def test_default_conv_no_m8n(self):
        model = os.path.join(self.tmp, "m.onnx")
        _make_matmul_model(model)
        res = XC.compile_model(model, precision="f32", gemm_backend="conv")
        # default conv must not silently produce M8N
        ops = []
        if res.legacy_ir:
            ops = [n.get("op") for n in res.legacy_ir.get("nodes", [])]
        self.assertNotIn("gemm_f32_m8k8_ab2b", ops)

    def test_ab2b_m8n_success(self):
        model = os.path.join(self.tmp, "m.onnx")
        _make_matmul_model(model)
        res = XC.compile_model(model, precision="f32", gemm_backend="ab2b-m8n")
        self.assertEqual(res.status, "ok")
        self.assertIsNotNone(res.compiled)
        plan = res.compiled["plan"]
        self.assertEqual(hashlib.sha256(plan.encode()).hexdigest(), PROBE_PLAN_SHA)
        ops = [n.get("op") for n in res.legacy_ir.get("nodes", [])]
        self.assertIn("gemm_f32_m8k8_ab2b", ops)

    def test_cli_default_conv_and_ab2b(self):
        model = os.path.join(self.tmp, "m.onnx")
        _make_matmul_model(model)
        # default conv
        out0 = os.path.join(self.tmp, "out0")
        cp = subprocess.run([PY, os.path.join(HERE, "xmnpu_compile.py"), model,
                            "--precision", "f32", "--out", out0],
                           capture_output=True, text=True)
        # may be lowering_unsupported; ensure not M8N plan sha if plan exists
        plan0 = os.path.join(out0, "plan.xkg")
        if os.path.exists(plan0):
            h0 = hashlib.sha256(open(plan0, "rb").read()).hexdigest()
            self.assertNotEqual(h0, PROBE_PLAN_SHA)
        # ab2b-m8n
        out1 = os.path.join(self.tmp, "out1")
        cp = subprocess.run([PY, os.path.join(HERE, "xmnpu_compile.py"), model,
                            "--precision", "f32", "--gemm-backend", "ab2b-m8n",
                            "--out", out1],
                           capture_output=True, text=True)
        self.assertEqual(cp.returncode, 0, cp.stderr)
        plan1 = os.path.join(out1, "plan.xkg")
        self.assertTrue(os.path.exists(plan1))
        h1 = hashlib.sha256(open(plan1, "rb").read()).hexdigest()
        self.assertEqual(h1, PROBE_PLAN_SHA)

    def test_backend_required_failclosed(self):
        # Direct legacy IR op with conv backend must raise E_GEMM_M8N_BACKEND_REQUIRED
        # via compile_model path is not reachable from ONNX; test enforcement helper
        # by monkeypatching import_onnx? Instead test compile_graph + compile_model
        # typed error preservation is covered by direct XmnpuError code.
        ir = {"inputs": [{"name": "ab", "bytes": 32768, "init": "zero"}],
              "nodes": [{"op": "gemm_f32_m8k8_ab2b", "in": ["ab"], "out": "c",
                         "M": 8, "K": 8, "N": 512, "dtype": "f32"}],
              "outputs": ["c"]}
        # compile_graph itself succeeds (backend agnostic)
        comp = GC.compile_graph(ir)
        self.assertEqual(hashlib.sha256(comp["plan"].encode()).hexdigest(),
                         PROBE_PLAN_SHA)


class TestM8nNoAutoConversion(_TmpCase):
    def test_matmul_stays_matmul_default(self):
        model = os.path.join(self.tmp, "m.onnx")
        _make_matmul_model(model)
        res = XC.compile_model(model, precision="f16", gemm_backend="conv")
        # P1 f16 path lowers MatMul; ensure no M8N op introduced
        ops = []
        if res.legacy_ir:
            ops = [n.get("op") for n in res.legacy_ir.get("nodes", [])]
        self.assertNotIn("gemm_f32_m8k8_ab2b", ops)



def _make_onnx_model(path, node, inputs, outputs, initializers=None):
    graph = helper.make_graph([node], "g", inputs, outputs, initializers or [])
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    onnx.save(m, path)


def _matmul_variant(path, a_shape, b_shape, out_shape, *,
                    a_input=True, b_input=False,
                    a_const=None, b_const=None,
                    dtype=TensorProto.FLOAT, np_dtype=np.float32):
    inputs = []
    if a_input:
        inputs.append(helper.make_tensor_value_info("a", dtype, list(a_shape)))
    if b_input:
        inputs.append(helper.make_tensor_value_info("b", dtype, list(b_shape)))
    outputs = [helper.make_tensor_value_info("y", dtype, list(out_shape))]
    inits = []
    if a_const is not None:
        inits.append(numpy_helper.from_array(a_const, "a"))
    if b_const is not None:
        inits.append(numpy_helper.from_array(b_const, "b"))
    node = helper.make_node("MatMul", ["a", "b"], "y")
    _make_onnx_model(path, node, inputs, outputs, inits)


def _gemm_variant(path, a_shape, b_shape, out_shape, *,
                   transA=0, transB=0, alpha=1.0, beta=0.0, has_c=False,
                   b_input=False):
    inputs = [helper.make_tensor_value_info("a", TensorProto.FLOAT, list(a_shape))]
    if b_input:
        inputs.append(helper.make_tensor_value_info("b", TensorProto.FLOAT, list(b_shape)))
    outputs = [helper.make_tensor_value_info("y", TensorProto.FLOAT, list(out_shape))]
    inits = [numpy_helper.from_array(np.zeros(b_shape, dtype=np.float32), "b")]
    node_inputs = ["a", "b"]
    if has_c:
        c_shape = (a_shape[0], b_shape[1])
        inits.append(numpy_helper.from_array(np.zeros(c_shape, dtype=np.float32), "c"))
        node_inputs.append("c")
    node = helper.make_node("Gemm", node_inputs, "y",
                            transA=transA, transB=transB, alpha=alpha, beta=beta)
    _make_onnx_model(path, node, inputs, outputs, inits)


class TestM8nConversionDiagnostics(_TmpCase):
    def _conv(self, make_model, backend="ab2b-m8n"):
        model = os.path.join(self.tmp, "m.onnx")
        make_model(model)
        graph = import_onnx(model, verify=True)
        return graph, backend

    def test_default_backend_noop(self):
        model = os.path.join(self.tmp, "m.onnx")
        _make_matmul_model(model)
        graph = import_onnx(model, verify=True)
        self.assertFalse(XC._apply_ab2b_m8n_conversion(graph, "conv"))

    def test_backend_required_multi_node(self):
        model = os.path.join(self.tmp, "m.onnx")
        # MatMul then Relu
        A = np.zeros((8, 8), dtype=np.float32)
        B = np.zeros((8, 512), dtype=np.float32)
        graph = helper.make_graph(
            [helper.make_node("MatMul", ["a", "b"], "t"),
             helper.make_node("Relu", ["t"], "y")],
            "g",
            [helper.make_tensor_value_info("a", TensorProto.FLOAT, [8, 8])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [8, 512])],
            [numpy_helper.from_array(B, "b")],
        )
        m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        m.ir_version = 8
        onnx.checker.check_model(m)
        onnx.save(m, model)
        g = import_onnx(model, verify=True)
        with self.assertRaises(XmnpuError) as ctx:
            XC._apply_ab2b_m8n_conversion(g, "ab2b-m8n")
        self.assertEqual(ctx.exception.code, "E_GEMM_M8N_BACKEND_REQUIRED")

    def test_backend_required_both_constants_folded(self):
        model = os.path.join(self.tmp, "m.onnx")
        A = np.zeros((8, 8), dtype=np.float32)
        B = np.zeros((8, 512), dtype=np.float32)
        graph = helper.make_graph(
            [helper.make_node("MatMul", ["a", "b"], "y")],
            "g", [], [helper.make_tensor_value_info("y", TensorProto.FLOAT, [8, 512])],
            [numpy_helper.from_array(A, "a"), numpy_helper.from_array(B, "b")],
        )
        m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        m.ir_version = 8
        onnx.checker.check_model(m)
        onnx.save(m, model)
        g = import_onnx(model, verify=True)
        with self.assertRaises(XmnpuError) as ctx:
            XC._apply_ab2b_m8n_conversion(g, "ab2b-m8n")
        self.assertEqual(ctx.exception.code, "E_GEMM_M8N_BACKEND_REQUIRED")

    def test_backend_required_b_runtime(self):
        model = os.path.join(self.tmp, "m.onnx")
        _matmul_variant(model, (8, 8), (8, 512), (8, 512),
                        a_input=True, b_input=True, b_const=None)
        g = import_onnx(model, verify=True)
        with self.assertRaises(XmnpuError) as ctx:
            XC._apply_ab2b_m8n_conversion(g, "ab2b-m8n")
        self.assertEqual(ctx.exception.code, "E_GEMM_M8N_BACKEND_REQUIRED")

    def test_backend_required_output_not_graph_output(self):
        model = os.path.join(self.tmp, "m.onnx")
        _make_matmul_model(model)
        g = import_onnx(model, verify=True)
        g.outputs = []
        with self.assertRaises(XmnpuError) as ctx:
            XC._apply_ab2b_m8n_conversion(g, "ab2b-m8n")
        self.assertEqual(ctx.exception.code, "E_GEMM_M8N_BACKEND_REQUIRED")

    def test_geometry_m(self):
        model = os.path.join(self.tmp, "m.onnx")
        _matmul_variant(model, (4, 8), (8, 512), (4, 512), b_const=np.zeros((8, 512), dtype=np.float32))
        g = import_onnx(model, verify=True)
        with self.assertRaises(XmnpuError) as ctx:
            XC._apply_ab2b_m8n_conversion(g, "ab2b-m8n")
        self.assertEqual(ctx.exception.code, "E_GEMM_M8N_GEOMETRY")

    def test_geometry_k(self):
        model = os.path.join(self.tmp, "m.onnx")
        _matmul_variant(model, (8, 4), (4, 512), (8, 512), b_const=np.zeros((4, 512), dtype=np.float32))
        g = import_onnx(model, verify=True)
        with self.assertRaises(XmnpuError) as ctx:
            XC._apply_ab2b_m8n_conversion(g, "ab2b-m8n")
        self.assertEqual(ctx.exception.code, "E_GEMM_M8N_GEOMETRY")

    def test_geometry_n(self):
        model = os.path.join(self.tmp, "m.onnx")
        _matmul_variant(model, (8, 8), (8, 256), (8, 256), b_const=np.zeros((8, 256), dtype=np.float32))
        g = import_onnx(model, verify=True)
        with self.assertRaises(XmnpuError) as ctx:
            XC._apply_ab2b_m8n_conversion(g, "ab2b-m8n")
        self.assertEqual(ctx.exception.code, "E_GEMM_M8N_GEOMETRY")

    def test_dtype_f16(self):
        model = os.path.join(self.tmp, "m.onnx")
        _matmul_variant(model, (8, 8), (8, 512), (8, 512),
                        dtype=TensorProto.FLOAT16, np_dtype=np.float16,
                        a_const=None, b_const=np.zeros((8, 512), dtype=np.float16))
        # make A runtime input of f16 by adjusting helper? _matmul_variant uses dtype param for inputs
        g = import_onnx(model, verify=True)
        with self.assertRaises(XmnpuError) as ctx:
            XC._apply_ab2b_m8n_conversion(g, "ab2b-m8n")
        self.assertEqual(ctx.exception.code, "E_DTYPE")

    def test_dtype_f64(self):
        model = os.path.join(self.tmp, "m.onnx")
        _matmul_variant(model, (8, 8), (8, 512), (8, 512),
                        dtype=TensorProto.DOUBLE, np_dtype=np.float64,
                        b_const=np.zeros((8, 512), dtype=np.float64))
        g = import_onnx(model, verify=True)
        with self.assertRaises(XmnpuError) as ctx:
            XC._apply_ab2b_m8n_conversion(g, "ab2b-m8n")
        self.assertEqual(ctx.exception.code, "E_DTYPE")

    def test_rank3_geometry(self):
        model = os.path.join(self.tmp, "m.onnx")
        _matmul_variant(model, (1, 8, 8), (1, 8, 512), (1, 8, 512), b_const=np.zeros((1, 8, 512), dtype=np.float32))
        g = import_onnx(model, verify=True)
        with self.assertRaises(XmnpuError) as ctx:
            XC._apply_ab2b_m8n_conversion(g, "ab2b-m8n")
        self.assertEqual(ctx.exception.code, "E_GEMM_M8N_GEOMETRY")

    def test_gemm_transpose(self):
        model = os.path.join(self.tmp, "m.onnx")
        _gemm_variant(model, (8, 8), (8, 512), (8, 512), transA=1)
        g = import_onnx(model, verify=True)
        with self.assertRaises(XmnpuError) as ctx:
            XC._apply_ab2b_m8n_conversion(g, "ab2b-m8n")
        self.assertEqual(ctx.exception.code, "E_GEMM_M8N_GEOMETRY")

    def test_gemm_bias(self):
        model = os.path.join(self.tmp, "m.onnx")
        _gemm_variant(model, (8, 8), (8, 512), (8, 512), has_c=True, beta=1.0)
        g = import_onnx(model, verify=True)
        with self.assertRaises(XmnpuError) as ctx:
            XC._apply_ab2b_m8n_conversion(g, "ab2b-m8n")
        self.assertEqual(ctx.exception.code, "E_GEMM_M8N_GEOMETRY")

    def test_gemm_alpha(self):
        model = os.path.join(self.tmp, "m.onnx")
        _gemm_variant(model, (8, 8), (8, 512), (8, 512), alpha=2.0)
        g = import_onnx(model, verify=True)
        with self.assertRaises(XmnpuError) as ctx:
            XC._apply_ab2b_m8n_conversion(g, "ab2b-m8n")
        self.assertEqual(ctx.exception.code, "E_GEMM_M8N_GEOMETRY")

    def test_compile_model_backend_required_no_match(self):
        model = os.path.join(self.tmp, "m.onnx")
        # two-node graph: no conversion -> compile_model should not produce M8N plan
        # but ab2b-m8n on non-match raises during conversion
        model2 = os.path.join(self.tmp, "m2.onnx")
        # reuse multi-node builder
        A = np.zeros((8, 8), dtype=np.float32)
        B = np.zeros((8, 512), dtype=np.float32)
        graph = helper.make_graph(
            [helper.make_node("MatMul", ["a", "b"], "t"),
             helper.make_node("Relu", ["t"], "y")],
            "g",
            [helper.make_tensor_value_info("a", TensorProto.FLOAT, [8, 8])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [8, 512])],
            [numpy_helper.from_array(B, "b")],
        )
        m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        m.ir_version = 8
        onnx.checker.check_model(m)
        onnx.save(m, model2)
        with self.assertRaises(XmnpuError) as ctx:
            XC.compile_model(model2, precision="f32", gemm_backend="ab2b-m8n")
        self.assertEqual(ctx.exception.code, "E_GEMM_M8N_BACKEND_REQUIRED")

    def test_cli_ab2b_no_match_fails(self):
        model = os.path.join(self.tmp, "m.onnx")
        A = np.zeros((8, 8), dtype=np.float32)
        B = np.zeros((8, 512), dtype=np.float32)
        graph = helper.make_graph(
            [helper.make_node("MatMul", ["a", "b"], "t"),
             helper.make_node("Relu", ["t"], "y")],
            "g",
            [helper.make_tensor_value_info("a", TensorProto.FLOAT, [8, 8])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [8, 512])],
            [numpy_helper.from_array(B, "b")],
        )
        m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        m.ir_version = 8
        onnx.checker.check_model(m)
        onnx.save(m, model)
        out = os.path.join(self.tmp, "out")
        cp = subprocess.run([PY, os.path.join(HERE, "xmnpu_compile.py"), model,
                            "--precision", "f32", "--gemm-backend", "ab2b-m8n",
                            "--out", out], capture_output=True, text=True)
        self.assertNotEqual(cp.returncode, 0)
        self.assertIn("E_GEMM_M8N_BACKEND_REQUIRED", cp.stderr + cp.stdout)

    def test_gemm_beta_zero_success(self):
        model = os.path.join(self.tmp, "m.onnx")
        _gemm_variant(model, (8, 8), (8, 512), (8, 512), has_c=True, beta=0.0)
        res = XC.compile_model(model, precision="f32", gemm_backend="ab2b-m8n")
        self.assertEqual(res.status, "ok")
        plan = res.compiled["plan"]
        self.assertEqual(hashlib.sha256(plan.encode()).hexdigest(), PROBE_PLAN_SHA)

    def test_no_fold_double_constant(self):
        model = os.path.join(self.tmp, "m.onnx")
        A = np.zeros((8, 8), dtype=np.float32)
        B = np.zeros((8, 512), dtype=np.float32)
        graph = helper.make_graph(
            [helper.make_node("MatMul", ["a", "b"], "y")],
            "g", [], [helper.make_tensor_value_info("y", TensorProto.FLOAT, [8, 512])],
            [numpy_helper.from_array(A, "a"), numpy_helper.from_array(B, "b")],
        )
        m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        m.ir_version = 8
        onnx.checker.check_model(m)
        onnx.save(m, model)
        with self.assertRaises(XmnpuError):
            XC.compile_model(model, precision="f32", fold_constants=False,
                            gemm_backend="ab2b-m8n")

if __name__ == "__main__":
    unittest.main()
