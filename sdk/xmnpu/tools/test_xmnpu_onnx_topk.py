#!/usr/bin/env python3
"""Host-side TopK MVP tests (importer + IR interpret, no lowering/device)."""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from xmnpu_ir import Graph, XmnpuError
from xmnpu_onnx_importer import import_onnx

try:
    from onnx.reference import ReferenceEvaluator  # type: ignore
except ImportError:
    ReferenceEvaluator = None  # type: ignore

PASS = FAIL = 0
_TMPDIR = os.environ.get("TMPDIR", "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_topk_mvp")
os.makedirs(_TMPDIR, exist_ok=True)
os.environ.setdefault("TMPDIR", _TMPDIR)
tempfile.tempdir = _TMPDIR


def test(name, fn):
    global PASS, FAIL
    try:
        fn()
        print("  [PASS] %s" % name)
        PASS += 1
    except Exception as e:
        print("  [FAIL] %s: %s" % (name, e))
        FAIL += 1


def _dtype_to_tensor(dtype: str) -> int:
    return {
        "f32": TensorProto.FLOAT,
        "f16": TensorProto.FLOAT16,
        "i32": TensorProto.INT32,
        "i64": TensorProto.INT64,
        "u8": TensorProto.UINT8,
        "i8": TensorProto.INT8,
    }[dtype]


def _make_topk_model(x_shape, k_val, *, axis=-1, largest=1, sorted_attr=1, dtype="f32", k_as_input=False):
    x = helper.make_tensor_value_info("X", _dtype_to_tensor(dtype), list(x_shape))
    k_tensor = np.array([int(k_val)], dtype=np.int64)
    rank = len(x_shape)
    axis_n = axis + rank if axis < 0 else axis
    out_shape = list(x_shape[:axis_n]) + [int(k_val)] + list(x_shape[axis_n + 1:])
    outs = [
        helper.make_tensor_value_info("Values", _dtype_to_tensor(dtype), out_shape),
        helper.make_tensor_value_info("Indices", TensorProto.INT64, out_shape),
    ]
    if k_as_input:
        k_vi = helper.make_tensor_value_info("K", TensorProto.INT64, [1])
        node = helper.make_node("TopK", ["X", "K"], ["Values", "Indices"],
                                axis=int(axis), largest=int(largest), sorted=int(sorted_attr))
        graph = helper.make_graph([node], "topk_g", [x, k_vi], outs)
    else:
        k_init = numpy_helper.from_array(k_tensor, "K")
        node = helper.make_node("TopK", ["X", "K"], ["Values", "Indices"],
                                axis=int(axis), largest=int(largest), sorted=int(sorted_attr))
        graph = helper.make_graph([node], "topk_g", [x], outs, initializer=[k_init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def _reference(x, k, *, axis=-1, largest=1, sorted_attr=1):
    x = np.asarray(x)
    axis_n = axis + x.ndim if axis < 0 else axis
    xm = np.moveaxis(x, axis_n, -1)
    flat = xm.reshape(-1, xm.shape[-1])
    vals_out = np.empty((flat.shape[0], k), dtype=x.dtype)
    idx_out = np.empty((flat.shape[0], k), dtype=np.int64)
    for r_i in range(flat.shape[0]):
        row = flat[r_i]
        idxs = np.arange(xm.shape[-1], dtype=np.int64)
        row_key = row.astype(np.float64) if row.dtype != np.float64 else row
        if largest == 1:
            order = np.lexsort((idxs, -row_key))
        else:
            order = np.lexsort((idxs, row_key))
        sel = order[:k].copy()
        if sorted_attr == 1:
            sel_key = row[sel].astype(np.float64) if row.dtype != np.float64 else row[sel]
            sel_idx = idxs[sel]
            if largest == 1:
                sel = sel[np.lexsort((sel_idx, -sel_key))]
            else:
                sel = sel[np.lexsort((sel_idx, sel_key))]
        vals_out[r_i] = row[sel]
        idx_out[r_i] = sel
    out_s = list(xm.shape[:-1]) + [k]
    values = np.moveaxis(vals_out.reshape(out_s), -1, axis_n).astype(x.dtype, copy=False)
    indices = np.moveaxis(idx_out.reshape(out_s), -1, axis_n).astype(np.int64, copy=False)
    return values, indices


def _assert_topk_match(model, x, *, axis=-1, largest=1, sorted_attr=1, k=1):
    g = import_onnx(model)
    assert any(nd.op == "TopK" for nd in g.nodes), "TopK node should remain (not folded when X is runtime input)"
    outs = g.interpret({"X": np.asarray(x)})
    vals, inds = outs["Values"], outs["Indices"]
    ref_v, ref_i = _reference(x, k, axis=axis, largest=largest, sorted_attr=sorted_attr)
    np.testing.assert_array_equal(vals, ref_v)
    np.testing.assert_array_equal(inds, ref_i)
    assert vals.dtype == np.asarray(x).dtype
    assert inds.dtype == np.int64
    if ReferenceEvaluator is not None:
        ev, ei = ReferenceEvaluator(model).run(None, {"X": np.asarray(x)})
        # ONNX sorted=0 order is undefined; only compare as multisets per slice when sorted==0.
        if sorted_attr == 1:
            np.testing.assert_array_equal(ev, vals)
            np.testing.assert_array_equal(ei, inds)
        else:
            # Spec-allowed: order undefined. Validate values/indices correspondence and membership.
            np.testing.assert_array_equal(np.sort(ev.reshape(-1)), np.sort(vals.reshape(-1)))
            np.testing.assert_array_equal(np.sort(ei.reshape(-1)), np.sort(inds.reshape(-1)))
            # value-index consistency
            xnp = np.asarray(x)
            axis_n = axis + xnp.ndim if axis < 0 else axis
            xm = np.moveaxis(xnp, axis_n, -1)
            vm = np.moveaxis(vals, axis_n, -1)
            im = np.moveaxis(inds, axis_n, -1)
            flat_x = xm.reshape(-1, xm.shape[-1])
            flat_v = vm.reshape(-1, vm.shape[-1])
            flat_i = im.reshape(-1, im.shape[-1])
            for r in range(flat_x.shape[0]):
                for j in range(flat_i.shape[1]):
                    assert flat_v[r, j] == flat_x[r, int(flat_i[r, j])]


def test_basic_rank2_axis1_largest():
    x = np.array([[1, 5, 2, 4], [9, 3, 8, 0]], dtype=np.float32)
    m = _make_topk_model(x.shape, 2, axis=1, largest=1, sorted_attr=1, dtype="f32")
    _assert_topk_match(m, x, axis=1, largest=1, sorted_attr=1, k=2)


def test_rank1_axis0():
    x = np.array([3, 1, 2, 2], dtype=np.float32)
    m = _make_topk_model(x.shape, 2, axis=0, largest=1, sorted_attr=1, dtype="f32")
    _assert_topk_match(m, x, axis=0, largest=1, sorted_attr=1, k=2)


def test_axis_neg1_default_like():
    x = np.arange(2*3*4, dtype=np.float32).reshape(2, 3, 4)
    m = _make_topk_model(x.shape, 2, axis=-1, largest=1, sorted_attr=1, dtype="f32")
    _assert_topk_match(m, x, axis=-1, largest=1, sorted_attr=1, k=2)


def test_axis0_largest0():
    x = np.array([[5, 1, 4], [2, 6, 3]], dtype=np.float32)
    m = _make_topk_model(x.shape, 1, axis=0, largest=0, sorted_attr=1, dtype="f32")
    _assert_topk_match(m, x, axis=0, largest=0, sorted_attr=1, k=1)


def test_sorted0_deterministic():
    # ONNX sorted=0 means unspecified order. We validate value/index correspondence and
    # deterministic local behavior; ReferenceEvaluator comparison is relaxed in helper.
    x = np.array([[1, 5, 2, 4, 3], [9, 0, 8, 7, 6]], dtype=np.float32)
    m = _make_topk_model(x.shape, 3, axis=1, largest=1, sorted_attr=0, dtype="f32")
    g = import_onnx(m)
    o1 = g.interpret({"X": x})
    o2 = g.interpret({"X": x})
    np.testing.assert_array_equal(o1["Values"], o2["Values"])
    np.testing.assert_array_equal(o1["Indices"], o2["Indices"])
    _assert_topk_match(m, x, axis=1, largest=1, sorted_attr=0, k=3)


def test_ties_lower_index_first():
    x = np.array([3, 1, 3, 2, 3], dtype=np.float32)
    m = _make_topk_model(x.shape, 3, axis=-1, largest=1, sorted_attr=1, dtype="f32")
    g = import_onnx(m)
    o = g.interpret({"X": x})
    np.testing.assert_array_equal(o["Values"], np.array([3, 3, 3], dtype=np.float32))
    np.testing.assert_array_equal(o["Indices"], np.array([0, 2, 4], dtype=np.int64))
    _assert_topk_match(m, x, axis=-1, largest=1, sorted_attr=1, k=3)


def test_ties_smallest_lower_index_first():
    x = np.array([3, 1, 3, 2, 3], dtype=np.float32)
    m = _make_topk_model(x.shape, 3, axis=-1, largest=0, sorted_attr=1, dtype="f32")
    g = import_onnx(m)
    o = g.interpret({"X": x})
    np.testing.assert_array_equal(o["Values"], np.array([1, 2, 3], dtype=np.float32))
    np.testing.assert_array_equal(o["Indices"], np.array([1, 3, 0], dtype=np.int64))


def test_f16():
    x = np.array([[1.0, 3.0, 2.0]], dtype=np.float16)
    m = _make_topk_model(x.shape, 2, axis=1, largest=1, sorted_attr=1, dtype="f16")
    _assert_topk_match(m, x, axis=1, largest=1, sorted_attr=1, k=2)


def test_i32():
    x = np.array([[5, 1, 4, 2]], dtype=np.int32)
    m = _make_topk_model(x.shape, 3, axis=1, largest=1, sorted_attr=1, dtype="i32")
    _assert_topk_match(m, x, axis=1, largest=1, sorted_attr=1, k=3)


def test_u8():
    x = np.array([[5, 1, 4, 2]], dtype=np.uint8)
    m = _make_topk_model(x.shape, 2, axis=1, largest=0, sorted_attr=1, dtype="u8")
    _assert_topk_match(m, x, axis=1, largest=0, sorted_attr=1, k=2)


def test_negative_axis_rank3():
    x = np.arange(2*3*4, dtype=np.float32).reshape(2, 3, 4)
    m = _make_topk_model(x.shape, 2, axis=-2, largest=1, sorted_attr=1, dtype="f32")
    _assert_topk_match(m, x, axis=-2, largest=1, sorted_attr=1, k=2)


def test_k_equals_dim():
    x = np.array([[3, 1, 2]], dtype=np.float32)
    m = _make_topk_model(x.shape, 3, axis=1, largest=1, sorted_attr=1, dtype="f32")
    _assert_topk_match(m, x, axis=1, largest=1, sorted_attr=1, k=3)


def test_const_x_folded():
    x = np.array([[1, 5, 2, 4]], dtype=np.float32)
    k_tensor = np.array([2], dtype=np.int64)
    x_init = numpy_helper.from_array(x, "X")
    k_init = numpy_helper.from_array(k_tensor, "K")
    node = helper.make_node("TopK", ["X", "K"], ["Values", "Indices"], axis=1, largest=1, sorted=1)
    out_v = helper.make_tensor_value_info("Values", TensorProto.FLOAT, [1, 2])
    out_i = helper.make_tensor_value_info("Indices", TensorProto.INT64, [1, 2])
    graph = helper.make_graph([node], "g", [], [out_v, out_i], initializer=[x_init, k_init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 7
    onnx.checker.check_model(model)
    g = import_onnx(model)
    # const-folded: outputs should be constants, no TopK node required
    assert not any(nd.op == "TopK" for nd in g.nodes)
    outs = g.interpret({})
    np.testing.assert_array_equal(outs["Values"], np.array([[5, 4]], dtype=np.float32))
    np.testing.assert_array_equal(outs["Indices"], np.array([[1, 3]], dtype=np.int64))


def _expect_import_error(name, model, code):
    def fn():
        try:
            import_onnx(model)
        except XmnpuError as e:
            assert e.code == code, (name, e.code, e.message)
            return
        raise AssertionError("expected XmnpuError %s" % code)
    test(name, fn)


def test_k_non_const_rejected():
    x = np.array([1, 2, 3], dtype=np.float32)
    m = _make_topk_model(x.shape, 2, k_as_input=True)
    g = None
    try:
        import_onnx(m)
    except XmnpuError as e:
        assert e.code in ("E_ATTR_VALUE", "E_GRAPH"), e.code
        g = e
    assert g is not None


def test_k_scalar_0d_rejected():
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [3])
    k_init = numpy_helper.from_array(np.array(2, dtype=np.int64), "K")  # scalar 0-D
    outs = [helper.make_tensor_value_info("Values", TensorProto.FLOAT, None),
            helper.make_tensor_value_info("Indices", TensorProto.INT64, None)]
    node = helper.make_node("TopK", ["X", "K"], ["Values", "Indices"])
    graph = helper.make_graph([node], "g", [x], outs, initializer=[k_init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 7
    # checker may reject 0-D K shape in some forms; importer must give structured error either way
    try:
        g = import_onnx(model)
        assert False, "should reject 0-D K"
    except XmnpuError as e:
        assert e.code in ("E_ATTR_VALUE", "E_SHAPE_MISMATCH", "E_GRAPH", "E_DTYPE")


def test_k_wrong_dtype_rejected():
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [3])
    k_init = numpy_helper.from_array(np.array([2], dtype=np.int32), "K")
    outs = [helper.make_tensor_value_info("Values", TensorProto.FLOAT, None),
            helper.make_tensor_value_info("Indices", TensorProto.INT64, None)]
    node = helper.make_node("TopK", ["X", "K"], ["Values", "Indices"])
    graph = helper.make_graph([node], "g", [x], outs, initializer=[k_init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 7
    try:
        import_onnx(model)
        assert False
    except XmnpuError as e:
        assert e.code == "E_DTYPE", e.code


def test_axis_oob_rejected():
    x = np.array([[1, 2, 3]], dtype=np.float32)
    m = _make_topk_model(x.shape, 1, axis=2)
    try:
        import_onnx(m)
        assert False
    except XmnpuError as e:
        assert e.code == "E_ATTR_VALUE"


def test_k_zero_rejected():
    x = np.array([1, 2, 3], dtype=np.float32)
    m = _make_topk_model(x.shape, 0)
    try:
        import_onnx(m)
        assert False
    except XmnpuError as e:
        assert e.code == "E_ATTR_VALUE"


def test_k_too_large_rejected():
    x = np.array([1, 2, 3], dtype=np.float32)
    m = _make_topk_model(x.shape, 5)
    try:
        import_onnx(m)
        assert False
    except XmnpuError as e:
        assert e.code == "E_ATTR_VALUE"


def test_invalid_sorted_rejected():
    x = np.array([1, 2, 3], dtype=np.float32)
    m = _make_topk_model(x.shape, 1, sorted_attr=2)
    try:
        import_onnx(m)
        assert False
    except XmnpuError as e:
        assert e.code == "E_ATTR_VALUE"


def test_invalid_largest_rejected():
    x = np.array([1, 2, 3], dtype=np.float32)
    m = _make_topk_model(x.shape, 1, largest=2)
    try:
        import_onnx(m)
        assert False
    except XmnpuError as e:
        assert e.code == "E_ATTR_VALUE"


def test_rank0_rejected():
    # Rank-0 X is invalid for TopK (axis/rank semantics undefined for MVP).
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [])
    k_init = numpy_helper.from_array(np.array([1], dtype=np.int64), "K")
    outs = [helper.make_tensor_value_info("Values", TensorProto.FLOAT, None),
            helper.make_tensor_value_info("Indices", TensorProto.INT64, None)]
    node = helper.make_node("TopK", ["X", "K"], ["Values", "Indices"])
    graph = helper.make_graph([node], "g", [x], outs, initializer=[k_init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 7
    try:
        import_onnx(model)
        assert False, "rank0 should be rejected"
    except XmnpuError as e:
        assert e.code in ("E_SHAPE_INFER", "E_ATTR_VALUE", "E_GRAPH"), e.code


def test_unsupported_dtype_rejected():
    # bfloat16 is not supported by this importer DTYPES set (TopK MVP follows importer dtype support).
    x = helper.make_tensor_value_info("X", TensorProto.BFLOAT16, [3])
    k_init = numpy_helper.from_array(np.array([1], dtype=np.int64), "K")
    outs = [helper.make_tensor_value_info("Values", TensorProto.BFLOAT16, [1]),
            helper.make_tensor_value_info("Indices", TensorProto.INT64, [1])]
    node = helper.make_node("TopK", ["X", "K"], ["Values", "Indices"])
    graph = helper.make_graph([node], "g", [x], outs, initializer=[k_init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 7
    try:
        import_onnx(model)
        assert False, "bf16 dtype should be rejected"
    except XmnpuError as e:
        assert e.code == "E_DTYPE", e.code


def test_k_multi_element_rejected():
    x = np.array([1, 2, 3, 4], dtype=np.float32)
    x_vi = helper.make_tensor_value_info("X", TensorProto.FLOAT, [4])
    k_init = numpy_helper.from_array(np.array([1, 2], dtype=np.int64), "K")
    outs = [helper.make_tensor_value_info("Values", TensorProto.FLOAT, None),
            helper.make_tensor_value_info("Indices", TensorProto.INT64, None)]
    node = helper.make_node("TopK", ["X", "K"], ["Values", "Indices"])
    graph = helper.make_graph([node], "g", [x_vi], outs, initializer=[k_init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 7
    try:
        import_onnx(model)
        assert False, "multi-element K should be rejected"
    except XmnpuError as e:
        assert e.code == "E_ATTR_VALUE", e.code


def test_lowering_fail_closed():
    from xmnpu_lowering import lower_graph
    x = np.array([[1, 3, 2, 4]], dtype=np.float32)
    m = _make_topk_model(x.shape, 2, axis=1)
    g = import_onnx(m)
    try:
        lower_graph(g)
        assert False, "should fail closed"
    except XmnpuError as e:
        assert e.code == "E_LOWERING", e.code
        assert "TopK" in e.message


def test_passes_preserve_topk_multi_output():
    # Passes must not mis-rewrite/drop TopK's dual outputs (no non-guarded outputs[0] mutation).
    x = np.array([[5, 1, 4, 2], [3, 6, 0, 7]], dtype=np.float32)
    m = _make_topk_model(x.shape, 2, axis=1, largest=1, sorted_attr=1, dtype="f32")
    g = import_onnx(m)
    from xmnpu_passes import optimize_graph
    res = optimize_graph(g)
    g2 = res.graph
    assert any(nd.op == "TopK" and len(nd.outputs) == 2 for nd in g2.nodes)
    o1 = g.interpret({"X": x})
    o2 = g2.interpret({"X": x})
    np.testing.assert_array_equal(o2["Values"], o1["Values"])
    np.testing.assert_array_equal(o2["Indices"], o1["Indices"])


def main():
    print("=== TopK host MVP ===")
    test("rank2 axis=1 largest sorted", test_basic_rank2_axis1_largest)
    test("rank1 axis=0", test_rank1_axis0)
    test("axis=-1 default-like rank3", test_axis_neg1_default_like)
    test("axis=0 largest=0 smallest", test_axis0_largest0)
    test("sorted=0 deterministic/value-index-consistent", test_sorted0_deterministic)
    test("ties largest lower-index-first", test_ties_lower_index_first)
    test("ties smallest lower-index-first", test_ties_smallest_lower_index_first)
    test("f16", test_f16)
    test("i32", test_i32)
    test("u8", test_u8)
    test("negative axis rank3", test_negative_axis_rank3)
    test("k == axis dim", test_k_equals_dim)
    test("const X folded to constants", test_const_x_folded)
    test("K non-const rejected", test_k_non_const_rejected)
    test("K 0-D scalar rejected", test_k_scalar_0d_rejected)
    test("K wrong dtype rejected", test_k_wrong_dtype_rejected)
    test("axis OOB rejected", test_axis_oob_rejected)
    test("k==0 rejected", test_k_zero_rejected)
    test("k>dim rejected", test_k_too_large_rejected)
    test("sorted invalid rejected", test_invalid_sorted_rejected)
    test("largest invalid rejected", test_invalid_largest_rejected)
    test("rank0 rejected", test_rank0_rejected)
    test("unsupported dtype rejected", test_unsupported_dtype_rejected)
    test("K multi-element rejected", test_k_multi_element_rejected)
    test("lowering fail-closed", test_lowering_fail_closed)
    test("passes preserve topk multi-output", test_passes_preserve_topk_multi_output)
    print("RESULT %d/%d passed, %d failed" % (PASS, PASS + FAIL, FAIL))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
