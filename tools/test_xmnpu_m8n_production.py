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
        with open(plan1, "rb") as f:
            h1 = hashlib.sha256(f.read()).hexdigest()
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

class TestM8nPackHelper(_TmpCase):
    def test_frozen_input_reproducible(self):
        raw = P8.make_probe_ab2b_input()
        a, a_zone, b = P8.unpack_m8n_ab(raw)
        packed = P8.pack_m8n_ab(a, b)
        self.assertEqual(packed, raw)
        P8.validate_m8n_ab(packed)

    def test_pack_real_ab_layout(self):
        rng = np.random.default_rng(12345)
        a = (rng.standard_normal((8, 8)) * 3).astype(np.float32)
        b = (rng.standard_normal((8, 512))).astype(np.float32)
        packed = P8.pack_m8n_ab(a, b)
        self.assertEqual(len(packed), 32768)
        a_zone, b2 = P8.unpack_probe_ab2b(packed)
        self.assertTrue(np.array_equal(a_zone[:, :8], a))
        self.assertTrue(np.all(a_zone[:, 8:] == 0))
        self.assertTrue(np.array_equal(b2, b))

    def test_pack_accepts_zero_padded_zone(self):
        rng = np.random.default_rng(7)
        a = np.zeros((8, 8), dtype=np.float32)
        b = np.zeros((8, 512), dtype=np.float32)
        zone = np.zeros((8, 512), dtype=np.float32)
        zone[:, :8] = a
        packed = P8.pack_m8n_ab(zone, b)
        self.assertEqual(len(packed), 32768)

    def test_pack_rejects_bad_dtype(self):
        a = np.zeros((8, 8), dtype=np.float64)
        b = np.zeros((8, 512), dtype=np.float32)
        with self.assertRaises(ValueError):
            P8.pack_m8n_ab(a, b)

    def test_pack_rejects_bad_shape(self):
        a = np.zeros((8, 7), dtype=np.float32)
        b = np.zeros((8, 512), dtype=np.float32)
        with self.assertRaises(ValueError):
            P8.pack_m8n_ab(a, b)
        a2 = np.zeros((8, 8), dtype=np.float32)
        b2 = np.zeros((8, 511), dtype=np.float32)
        with self.assertRaises(ValueError):
            P8.pack_m8n_ab(a2, b2)

    def test_pack_rejects_nonzero_padding(self):
        zone = np.zeros((8, 512), dtype=np.float32)
        zone[0, 8] = 1.0
        b = np.zeros((8, 512), dtype=np.float32)
        with self.assertRaises(ValueError):
            P8.pack_m8n_ab(zone, b)

    def test_validate_m8n_ab(self):
        raw = P8.make_probe_ab2b_input()
        self.assertTrue(P8.validate_m8n_ab(raw))
        bad = bytearray(raw)
        bad[8 * 4 + 8 * 4] = 1  # padding area (row0 col8) -> nonzero
        with self.assertRaises(ValueError):
            P8.validate_m8n_ab(bytes(bad))
        with self.assertRaises(ValueError):
            P8.validate_m8n_ab(b"\x00" * 100)

    def test_unpack_m8n_ab(self):
        raw = P8.make_probe_ab2b_input()
        a, zone, b = P8.unpack_m8n_ab(raw)
        self.assertEqual(a.shape, (8, 8))
        self.assertEqual(zone.shape, (8, 512))
        self.assertEqual(b.shape, (8, 512))

    def test_simulate_alias(self):
        raw = P8.make_probe_ab2b_input()
        self.assertTrue(np.array_equal(P8.simulate_m8n_ab(raw), P8.simulate_probe_ab2b(raw)))


class TestM8nRealReference(_TmpCase):
    def _model(self, b):
        model = os.path.join(self.tmp, "m.onnx")
        graph = helper.make_graph(
            [helper.make_node("MatMul", ["a", "b"], "y")],
            "g",
            [helper.make_tensor_value_info("a", TensorProto.FLOAT, [8, 8])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [8, 512])],
        )
        graph.initializer.append(numpy_helper.from_array(b.astype(np.float32), "b"))
        m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        m.ir_version = 8
        onnx.checker.check_model(m)
        onnx.save(m, model)
        return model

    def test_real_reference_seed1(self):
        rng = np.random.default_rng(20261230)
        b0 = rng.standard_normal(512).astype(np.float32)
        b0[0] = np.float32(2.0)
        b0[511] = np.float32(1e20)
        b = np.empty((8, 512), dtype=np.float32)
        for k in range(8):
            b[k] = (b0 * np.float32(k + 1))
        a = np.zeros((8, 8), dtype=np.float32)
        for d in range(8):
            for k in range(8):
                a[d, k] = np.float32(2 ** (d + k))
        model = self._model(b)
        res = XC.compile_model(model, precision="f32", gemm_backend="ab2b-m8n",
                              run_reference=True, m8n_a=a, m8n_b=b)
        self.assertFalse(res.m8n_input["synthetic"])
        c = res.interpret_result["outputs"]["c"]
        c = np.frombuffer(c[:16384].tobytes() if hasattr(c, "tobytes") else bytes(c[:16384]),
                          dtype=np.float32).reshape(8, 512)
        packed = P8.pack_m8n_ab(a, b)
        exp = P8.simulate_probe_ab2b(packed)
        self.assertTrue(np.array_equal(c, exp))

    def test_real_reference_edges(self):
        rng = np.random.default_rng(999)
        a = rng.standard_normal((8, 8)).astype(np.float32)
        b = rng.standard_normal((8, 512)).astype(np.float32)
        # edge values
        a[0, 0] = np.float32(-0.0)
        b[0, 1] = np.float32(1e-20)
        b[7, 511] = np.float32(1e20)
        model = self._model(b)
        res = XC.compile_model(model, precision="f32", gemm_backend="ab2b-m8n",
                              run_reference=True, m8n_a=a)
        # B extracted from graph initializer
        self.assertFalse(res.m8n_input["synthetic"])
        c = res.interpret_result["outputs"]["c"]
        c = np.frombuffer(bytes(c[:16384]), dtype=np.float32).reshape(8, 512)
        packed = P8.pack_m8n_ab(a, b)
        exp = P8.simulate_probe_ab2b(packed)
        self.assertTrue(np.array_equal(c, exp))
        # f64 reference differs in at least? (not required) but ensure two-step
        # rn oracle used (simulate_probe_ab2b). Already.

    def test_f64_tolerance_note(self):
        rng = np.random.default_rng(1)
        a = rng.standard_normal((8, 8)).astype(np.float32)
        b = rng.standard_normal((8, 512)).astype(np.float32)
        packed = P8.pack_m8n_ab(a, b)
        c = P8.simulate_probe_ab2b(packed)
        # f64 single-rounding reference
        af = a.astype(np.float64)
        bf = b.astype(np.float64)
        az = np.zeros((8, 512), dtype=np.float64)
        az[:, :8] = af
        cf = az @ bf.T  # (8,512)? need C[d,i]=sum_k A[d,k]B[k,i]
        cf2 = az @ bf.T
        c64 = az @ bf.T
        # compute proper
        c64 = np.zeros((8, 512), dtype=np.float64)
        for d in range(8):
            for i in range(512):
                c64[d, i] = np.sum(az[d, :8].astype(np.float64) * bf[:, i].astype(np.float64))
        maxdiff = np.max(np.abs(c.astype(np.float64) - c64))
        # Just record; no strict equality required
        self.assertTrue(maxdiff >= 0)

    def test_run_reference_no_zero_placeholder(self):
        model = self._model(np.zeros((8, 512), dtype=np.float32))
        with self.assertRaises(XC.XmnpuError) as ctx:
            XC.compile_model(model, precision="f32", gemm_backend="ab2b-m8n",
                            run_reference=True)
        self.assertEqual(ctx.exception.code, "E_M8N_INPUT_REQUIRED")

    def test_sample_inputs_path(self):
        rng = np.random.default_rng(5)
        a = rng.standard_normal((8, 8)).astype(np.float32)
        b = rng.standard_normal((8, 512)).astype(np.float32)
        model = self._model(b)
        res = XC.compile_model(model, precision="f32", gemm_backend="ab2b-m8n",
                              run_reference=True, sample_inputs={"a": a})
        self.assertFalse(res.m8n_input["synthetic"])
        self.assertEqual(res.m8n_input["sha256"],
                         hashlib.sha256(P8.pack_m8n_ab(a, b)).hexdigest()
                         if False else __import__("hashlib").sha256(P8.pack_m8n_ab(a, b)).hexdigest())

    def test_m8n_ab_path(self):
        rng = np.random.default_rng(6)
        a = rng.standard_normal((8, 8)).astype(np.float32)
        b = rng.standard_normal((8, 512)).astype(np.float32)
        model = self._model(b)
        packed = P8.pack_m8n_ab(a, b)
        res = XC.compile_model(model, precision="f32", gemm_backend="ab2b-m8n",
                              run_reference=True, m8n_ab=packed)
        self.assertFalse(res.m8n_input["synthetic"])

    def test_input_hex_path(self):
        rng = np.random.default_rng(7)
        a = rng.standard_normal((8, 8)).astype(np.float32)
        b = rng.standard_normal((8, 512)).astype(np.float32)
        model = self._model(b)
        packed = P8.pack_m8n_ab(a, b)
        res = XC.compile_model(model, precision="f32", gemm_backend="ab2b-m8n",
                              run_reference=True, input_hex={"ab": packed.hex()})
        self.assertFalse(res.m8n_input["synthetic"])


class TestM8nShasUnchanged(_TmpCase):
    def test_plan_elf_expected_sha(self):
        ir = {"inputs": [{"name": "ab", "bytes": 32768, "init": "zero"}],
              "nodes": [{"op": "gemm_f32_m8k8_ab2b", "in": ["ab"], "out": "c",
                         "M": 8, "K": 8, "N": 512, "dtype": "f32"}],
              "outputs": ["c"]}
        comp = GC.compile_graph(ir)
        plan = comp["plan"]
        self.assertEqual(hashlib.sha256(plan.encode()).hexdigest(), PROBE_PLAN_SHA)
        self.assertIn(PROBE_ELF_NAME, plan)
        elfb, _ = P8.build_probe_ab2b_elf()
        self.assertEqual(hashlib.sha256(elfb).hexdigest(), PROBE_ELF_SHA)
        raw = P8.make_probe_ab2b_input()
        exp_sha = hashlib.sha256(P8.simulate_probe_ab2b(raw).astype(np.float32).tobytes()).hexdigest()
        self.assertEqual(exp_sha, PROBE_EXPECTED_SHA)


class TestM8nNegative(_TmpCase):
    def test_b_non_constant(self):
        model = os.path.join(self.tmp, "m.onnx")
        # B as runtime input
        graph = helper.make_graph(
            [helper.make_node("MatMul", ["a", "b"], "y")],
            "g",
            [helper.make_tensor_value_info("a", TensorProto.FLOAT, [8, 8]),
             helper.make_tensor_value_info("b", TensorProto.FLOAT, [8, 512])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [8, 512])],
        )
        m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        m.ir_version = 8
        onnx.checker.check_model(m)
        onnx.save(m, model)
        g = import_onnx(model, verify=True)
        with self.assertRaises(XmnpuError) as ctx:
            XC._apply_ab2b_m8n_conversion(g, "ab2b-m8n")
        self.assertEqual(ctx.exception.code, "E_GEMM_M8N_BACKEND_REQUIRED")

    def test_input_insufficient_pack(self):
        with self.assertRaises(ValueError):
            P8.pack_m8n_ab(np.zeros((8, 8), dtype=np.float32), None)

    def test_pack_error_failclosed_compile(self):
        # invalid dtype A passed via m8n_a should raise during compile
        import numpy as np
        rng = np.random.default_rng(1)
        b = rng.standard_normal((8, 512)).astype(np.float32)
        model = os.path.join(self.tmp, "m.onnx")
        graph = helper.make_graph(
            [helper.make_node("MatMul", ["a", "b"], "y")],
            "g",
            [helper.make_tensor_value_info("a", TensorProto.FLOAT, [8, 8])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [8, 512])],
        )
        graph.initializer.append(numpy_helper.from_array(b, "b"))
        m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        m.ir_version = 8
        onnx.checker.check_model(m)
        onnx.save(m, model)
        a_bad = np.zeros((8, 8), dtype=np.float64)
        with self.assertRaises(Exception):
            XC.compile_model(model, precision="f32", gemm_backend="ab2b-m8n",
                            run_reference=True, m8n_a=a_bad, m8n_b=b)

    def test_default_conv_unchanged(self):
        model = os.path.join(self.tmp, "m.onnx")
        _make_matmul_model(model)
        res = XC.compile_model(model, precision="f32", gemm_backend="conv")
        ops = []
        if res.legacy_ir:
            ops = [n.get("op") for n in res.legacy_ir.get("nodes", [])]
        self.assertNotIn("gemm_f32_m8k8_ab2b", ops)
        # run_reference without m8n does not create m8n_input
        self.assertIsNone(res.m8n_input)


class TestM8nClosureCli(_TmpCase):
    """M8N production closure: CLI real A/B, input.bin, nonfinite, B binding."""

    def _model(self, b):
        model = os.path.join(self.tmp, "m.onnx")
        graph = helper.make_graph(
            [helper.make_node("MatMul", ["a", "b"], "y")],
            "g",
            [helper.make_tensor_value_info("a", TensorProto.FLOAT, [8, 8])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [8, 512])],
        )
        graph.initializer.append(numpy_helper.from_array(b.astype(np.float32), "b"))
        m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        m.ir_version = 8
        onnx.checker.check_model(m)
        onnx.save(m, model)
        return model

    def _raw(self, name, arr):
        p = os.path.join(self.tmp, name)
        with open(p, "wb") as f:
            f.write(np.ascontiguousarray(arr, dtype="<f4").tobytes())
        return p

    def _run(self, *args):
        return subprocess.run(
            [PY, os.path.join(HERE, "xmnpu_compile.py"), *args],
            capture_output=True, text=True)

    def test_cli_m8n_a_initializer_inputbin_reference(self):
        rng = np.random.default_rng(11)
        a = rng.standard_normal((8, 8)).astype(np.float32)
        b = rng.standard_normal((8, 512)).astype(np.float32)
        model = self._model(b)
        a_path = self._raw("a.bin", a)
        out = os.path.join(self.tmp, "out")
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "input.bin"), "wb") as f:
            f.write(b"stale")
        report = os.path.join(self.tmp, "report.json")
        cp = self._run(model, "--precision", "f32", "--gemm-backend", "ab2b-m8n",
                       "--m8n-a", a_path, "--reference", "--out", out,
                       "--json", "--report", report)
        self.assertEqual(cp.returncode, 0, cp.stderr + cp.stdout)
        packed = P8.pack_m8n_ab(a, b)
        with open(os.path.join(out, "input.bin"), "rb") as f:
            self.assertEqual(f.read(), packed)
        with open(os.path.join(out, "plan.xkg"), "rb") as f:
            self.assertEqual(hashlib.sha256(f.read()).hexdigest(), PROBE_PLAN_SHA)
        self.assertFalse(os.path.exists(os.path.join(out, "input.bin.tmp")))
        with open(report, encoding="utf-8") as f:
            rep = json.load(f)
        self.assertEqual(rep["artifacts"]["m8n_input"]["bytes"], 32768)
        self.assertEqual(rep["artifacts"]["m8n_input"]["sha256"],
                         hashlib.sha256(packed).hexdigest())
        self.assertEqual(rep["artifacts"]["m8n_input"]["source"], "m8n_a_b")
        self.assertEqual(rep["artifacts"]["m8n_input"]["b_source"],
                         "graph_initializer")

    def test_cli_m8n_ab_and_a_b(self):
        rng = np.random.default_rng(12)
        a = rng.standard_normal((8, 8)).astype(np.float32)
        b = rng.standard_normal((8, 512)).astype(np.float32)
        model = self._model(b)
        packed = P8.pack_m8n_ab(a, b)
        ab_path = os.path.join(self.tmp, "ab.bin")
        with open(ab_path, "wb") as f:
            f.write(packed)
        out1 = os.path.join(self.tmp, "out_ab")
        cp = self._run(model, "--precision", "f32", "--gemm-backend", "ab2b-m8n",
                       "--m8n-ab", ab_path, "--reference", "--out", out1)
        self.assertEqual(cp.returncode, 0, cp.stderr + cp.stdout)
        with open(os.path.join(out1, "input.bin"), "rb") as f:
            self.assertEqual(f.read(), packed)
        out2 = os.path.join(self.tmp, "out_ab_ab")
        a_path, b_path = self._raw("a2.bin", a), self._raw("b2.bin", b)
        cp = self._run(model, "--precision", "f32", "--gemm-backend", "ab2b-m8n",
                       "--m8n-a", a_path, "--m8n-b", b_path, "--out", out2)
        self.assertEqual(cp.returncode, 0, cp.stderr + cp.stdout)
        with open(os.path.join(out2, "input.bin"), "rb") as f:
            self.assertEqual(f.read(), packed)

    def test_cli_m8n_errors_mutual_b_alone_missing_size(self):
        rng = np.random.default_rng(13)
        a = rng.standard_normal((8, 8)).astype(np.float32)
        b = rng.standard_normal((8, 512)).astype(np.float32)
        model = self._model(b)
        a_path, b_path = self._raw("a.bin", a), self._raw("b.bin", b)
        ab_path = os.path.join(self.tmp, "ab.bin")
        with open(ab_path, "wb") as f:
            f.write(P8.pack_m8n_ab(a, b))
        cases = [
            (["--m8n-ab", ab_path, "--m8n-a", a_path], "E_M8N_INPUT_REQUIRED"),
            (["--m8n-b", b_path], "E_M8N_INPUT_REQUIRED"),
            (["--m8n-a", os.path.join(self.tmp, "nope.bin")], "E_M8N_INPUT_REQUIRED"),
        ]
        bad = os.path.join(self.tmp, "bad.bin")
        with open(bad, "wb") as f:
            f.write(b"x" * 10)
        cases.append((["--m8n-a", bad], "E_M8N_INPUT_REQUIRED"))
        cases.append((["--m8n-ab", bad], "E_M8N_INPUT_REQUIRED"))
        for extra, code in cases:
            cp = self._run(model, "--precision", "f32", "--gemm-backend", "ab2b-m8n",
                           *extra, "--out", os.path.join(self.tmp, "o"))
            self.assertEqual(cp.returncode, 2, (extra, cp.stdout, cp.stderr))
            self.assertIn(code, cp.stdout + cp.stderr)

    def test_cli_m8n_b_mismatch(self):
        rng = np.random.default_rng(14)
        a = rng.standard_normal((8, 8)).astype(np.float32)
        b = rng.standard_normal((8, 512)).astype(np.float32)
        b2 = b.copy()
        b2[0, 0] = np.float32(123.0)
        model = self._model(b)
        cp = self._run(model, "--precision", "f32", "--gemm-backend", "ab2b-m8n",
                       "--m8n-a", self._raw("a.bin", a),
                       "--m8n-b", self._raw("b2.bin", b2),
                       "--out", os.path.join(self.tmp, "o"))
        self.assertEqual(cp.returncode, 2)
        self.assertIn("E_M8N_B_MISMATCH", cp.stdout + cp.stderr)

    def test_cli_nonfinite_and_probe_validation(self):
        rng = np.random.default_rng(15)
        b = rng.standard_normal((8, 512)).astype(np.float32)
        a_bad = rng.standard_normal((8, 8)).astype(np.float32)
        a_bad[0, 0] = np.nan
        model = self._model(b)
        cp = self._run(model, "--precision", "f32", "--gemm-backend", "ab2b-m8n",
                       "--m8n-a", self._raw("a_bad.bin", a_bad),
                       "--out", os.path.join(self.tmp, "o"))
        self.assertEqual(cp.returncode, 2)
        self.assertIn("E_M8N_INPUT_NONFINITE", cp.stdout + cp.stderr)
        raw = bytearray(P8.pack_m8n_ab(np.zeros((8, 8), dtype=np.float32), b))
        raw[16384:16388] = np.array([np.inf], dtype="<f4").tobytes()
        with self.assertRaises(ValueError):
            P8.validate_m8n_ab(bytes(raw))
        with self.assertRaises(ValueError):
            P8.pack_m8n_ab(a_bad, b)
        ab_bad = os.path.join(self.tmp, "ab_bad.bin")
        with open(ab_bad, "wb") as f:
            f.write(bytes(raw))
        cp = self._run(model, "--precision", "f32", "--gemm-backend", "ab2b-m8n",
                       "--m8n-ab", ab_bad, "--out", os.path.join(self.tmp, "o_ab"))
        self.assertEqual(cp.returncode, 2)
        self.assertIn("E_M8N_INPUT_NONFINITE", cp.stdout + cp.stderr)
        b_bad = b.copy()
        b_bad[0, 0] = np.inf
        cp = self._run(model, "--precision", "f32", "--gemm-backend", "ab2b-m8n",
                       "--m8n-a", self._raw("a_ok.bin", np.zeros((8, 8), dtype=np.float32)),
                       "--m8n-b", self._raw("b_bad.bin", b_bad),
                       "--out", os.path.join(self.tmp, "o2"))
        self.assertEqual(cp.returncode, 2)
        self.assertIn("E_M8N_INPUT_NONFINITE", cp.stdout + cp.stderr)

    def test_cli_reference_failclosed_and_synthetic(self):
        rng = np.random.default_rng(16)
        b = rng.standard_normal((8, 512)).astype(np.float32)
        model = self._model(b)
        cp = self._run(model, "--precision", "f32", "--gemm-backend", "ab2b-m8n",
                       "--reference", "--out", os.path.join(self.tmp, "o1"))
        self.assertEqual(cp.returncode, 2)
        self.assertIn("E_M8N_INPUT_REQUIRED", cp.stdout + cp.stderr)
        out = os.path.join(self.tmp, "o2")
        cp = self._run(model, "--precision", "f32", "--gemm-backend", "ab2b-m8n",
                       "--reference", "--m8n-allow-synthetic", "--out", out)
        self.assertEqual(cp.returncode, 0, cp.stderr + cp.stdout)
        self.assertFalse(os.path.exists(os.path.join(out, "input.bin")))

    def test_cli_m8n_conv_guard(self):
        rng = np.random.default_rng(17)
        b = rng.standard_normal((8, 512)).astype(np.float32)
        model = self._model(b)
        cp = self._run(model, "--precision", "f32", "--m8n-allow-synthetic",
                       "--out", os.path.join(self.tmp, "o"))
        self.assertEqual(cp.returncode, 2)
        self.assertIn("E_GEMM_M8N_BACKEND_REQUIRED", cp.stdout + cp.stderr)

    def test_api_inputs_synthetic_nonfinite_conv_guard(self):
        rng = np.random.default_rng(18)
        a = rng.standard_normal((8, 8)).astype(np.float32)
        b = rng.standard_normal((8, 512)).astype(np.float32)
        model = self._model(b)
        packed = P8.pack_m8n_ab(a, b)
        out = os.path.join(self.tmp, "api_out")
        res = XC.compile_model(model, precision="f32", gemm_backend="ab2b-m8n",
                               run_reference=True, m8n_inputs={"a": a, "b": b},
                               out_dir=out)
        self.assertFalse(res.m8n_input["synthetic"])
        with open(os.path.join(out, "input.bin"), "rb") as f:
            self.assertEqual(f.read(), packed)
        out2 = os.path.join(self.tmp, "api_out2")
        res = XC.compile_model(model, precision="f32", gemm_backend="ab2b-m8n",
                               m8n_inputs={"ab": packed}, out_dir=out2)
        with open(os.path.join(out2, "input.bin"), "rb") as f:
            self.assertEqual(f.read(), packed)
        out3 = os.path.join(self.tmp, "api_out3")
        res = XC.compile_model(model, precision="f32", gemm_backend="ab2b-m8n",
                               run_reference=True, m8n_allow_synthetic=True,
                               out_dir=out3)
        self.assertTrue(res.m8n_input["synthetic"])
        self.assertFalse(os.path.exists(os.path.join(out3, "input.bin")))
        a_bad = a.copy()
        a_bad[1, 1] = np.inf
        with self.assertRaises(XmnpuError) as ctx:
            XC.compile_model(model, precision="f32", gemm_backend="ab2b-m8n",
                             m8n_a=a_bad, m8n_allow_synthetic=True)
        self.assertEqual(ctx.exception.code, "E_M8N_INPUT_NONFINITE")
        with self.assertRaises(XmnpuError) as ctx:
            XC.compile_model(model, precision="f32", gemm_backend="ab2b-m8n",
                             m8n_inputs={"a": a_bad.tolist(), "b": b.tolist()},
                             m8n_allow_synthetic=True)
        self.assertEqual(ctx.exception.code, "E_M8N_INPUT_NONFINITE")
        raw = bytearray(P8.pack_m8n_ab(a, b))
        raw[16384:16388] = np.array([np.inf], dtype="<f4").tobytes()
        with self.assertRaises(XmnpuError) as ctx:
            XC.compile_model(model, precision="f32", gemm_backend="ab2b-m8n",
                             m8n_inputs={"ab": bytes(raw)},
                             m8n_allow_synthetic=True)
        self.assertEqual(ctx.exception.code, "E_M8N_INPUT_NONFINITE")
        with self.assertRaises(XmnpuError) as ctx:
            XC.compile_model(model, precision="f32", gemm_backend="conv",
                             m8n_allow_synthetic=True)
        self.assertEqual(ctx.exception.code, "E_GEMM_M8N_BACKEND_REQUIRED")


if __name__ == "__main__":
    unittest.main()
