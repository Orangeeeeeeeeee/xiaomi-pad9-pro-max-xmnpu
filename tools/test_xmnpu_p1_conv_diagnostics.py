#!/usr/bin/env python3
"""Phase-2 diagnostics for Conv geometries unsupported by P1 host lowering."""
import os, sys, tempfile, numpy as np, onnx
from onnx import TensorProto, helper
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import xmnpu_compile as XC
import xmnpu_onnx_importer as IMP
import xmnpu_lowering as L
from xmnpu_ir import XmnpuError

passed = failed = 0
def check(name, cond, detail=""):
    global passed, failed
    if cond:
        passed += 1; print("PASS  %s" % name)
    else:
        failed += 1; print("FAIL  %s  %s" % (name, detail))
    return bool(cond)

def _save(model, d, mid):
    p = os.path.join(d, mid + ".onnx")
    onnx.save(model, p)
    return p

def _model_conv(rank, N, d, w_shape, pads):
    if rank == 3:
        xs = [N, 2, 4]; ys = [N, 2, 4]
        w = np.ones(w_shape, dtype=np.float32) * 0.1
        node = helper.make_node("Conv", ["x", "w"], ["y"], pads=pads)
        inputs = [helper.make_tensor_value_info("x", TensorProto.FLOAT, xs)]
        outputs = [helper.make_tensor_value_info("y", TensorProto.FLOAT, ys)]
        inits = [helper.make_tensor("w", TensorProto.FLOAT, list(w_shape), w.flatten().tolist())]
    elif rank == 5:
        xs = [N, 2, 4, 4, 4]; ys = [N, 2, 3, 3, 3]
        w = np.ones(w_shape, dtype=np.float32) * 0.1
        node = helper.make_node("Conv", ["x", "w"], ["y"])
        inputs = [helper.make_tensor_value_info("x", TensorProto.FLOAT, xs)]
        outputs = [helper.make_tensor_value_info("y", TensorProto.FLOAT, ys)]
        inits = [helper.make_tensor("w", TensorProto.FLOAT, list(w_shape), w.flatten().tolist())]
    else:
        xs = [N, 2, 4, 4]; ys = [N, 2, 4, 4]
        w = np.ones(w_shape, dtype=np.float32) * 0.1
        node = helper.make_node("Conv", ["x", "w"], ["y"], pads=pads)
        inputs = [helper.make_tensor_value_info("x", TensorProto.FLOAT, xs)]
        outputs = [helper.make_tensor_value_info("y", TensorProto.FLOAT, ys)]
        inits = [helper.make_tensor("w", TensorProto.FLOAT, list(w_shape), w.flatten().tolist())]
    g = helper.make_graph([node], "g", inputs, outputs, initializer=inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    return m

def main():
    d = tempfile.mkdtemp()
    # rank3 ConvTranspose (Conv1d rank-3 NCL Conv is supported since Round67 Stage A; ConvTranspose1d is not)
    m = helper.make_model(helper.make_graph(
        [helper.make_node("ConvTranspose", ["x", "w"], ["y"], kernel_shape=[3], pads=[1,1])],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1,2,4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1,2,4])],
        initializer=[helper.make_tensor("w", TensorProto.FLOAT, [2,2,3],
                                         (np.ones((2,2,3), dtype=np.float32) * 0.1).flatten().tolist())],
    ), opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    p = _save(m, d, "rank3_ct")
    res = XC.compile_model(p, out_dir=os.path.join(d, "o1"), precision="f16", lowering="p1")
    lo = res.report.get("lowering") or {}
    err = lo.get("error") or {}
    check("rank3 ConvTranspose -> lowering_unsupported E_LOWERING",
          res.status == "lowering_unsupported" and err.get("code") == "E_LOWERING"
          and "rank-3 NCL output unsupported" in str(err.get("message")),
          "status=%s err=%s" % (res.status, err))
    # rank5
    m = _model_conv(5, 1, d, (2, 2, 2, 2, 2), [])
    p = _save(m, d, "rank5")
    res = XC.compile_model(p, out_dir=os.path.join(d, "o2"), precision="f16", lowering="p1")
    lo = res.report.get("lowering") or {}
    err = lo.get("error") or {}
    check("rank5 Conv -> lowering_unsupported E_LOWERING",
          res.status == "lowering_unsupported" and err.get("code") == "E_LOWERING"
          and "unsupported rank 5" in str(err.get("message")),
          "status=%s err=%s" % (res.status, err))
    # N>1 rank-4 Conv2D: Stage B now supported by host per-batch lowering.
    m = _model_conv(4, 2, d, (2, 2, 3, 3), [1, 1, 1, 1])
    p = _save(m, d, "n2")
    graph = IMP.import_onnx(p)
    lr = L.lower_graph(graph, precision="f16")
    ir = (lr.legacy_ir if hasattr(lr, "legacy_ir") else lr) or {}
    check("N=2 Conv rank-4 lowers (Stage B host batch split)",
          isinstance(ir, dict) and len(ir.get("nodes", [])) > 0
          and not (ir.get("error") or {}).get("code"),
          "nodes=%s err=%s" % (len(ir.get("nodes", [])) if isinstance(ir, dict) else None,
                               (ir.get("error") if isinstance(ir, dict) else ir)))
    # f32 precision via compile_model
    m = _model_conv(4, 1, d, (2, 2, 3, 3), [1, 1, 1, 1])
    p = _save(m, d, "f32conv")
    try:
        XC.compile_model(p, out_dir=os.path.join(d, "o4"), precision="f32", lowering="p1")
        check("f32 Conv precision rejected", False, "no exception")
    except XmnpuError as e:
        check("f32 Conv precision rejected E_DTYPE",
              e.code == "E_DTYPE" and "P1 lowering computes in f16 only" in str(e),
              "code=%s msg=%s" % (e.code, e))
    # f64 precision via compile_model
    try:
        XC.compile_model(p, out_dir=os.path.join(d, "o5"), precision="f64", lowering="p1")
        check("f64 Conv precision rejected", False, "no exception")
    except XmnpuError as e:
        check("f64 Conv precision rejected E_DTYPE",
              e.code == "E_DTYPE" and "unsupported --precision" in str(e),
              "code=%s msg=%s" % (e.code, e))
    # direct lowering f64
    graph = IMP.import_onnx(p)
    try:
        L.lower_graph(graph, precision="f64")
        check("direct f64 lower raises", False, "no exception")
    except XmnpuError as e:
        check("direct f64 lower raises E_LOWERING",
              e.code == "E_LOWERING" and "unsupported lowering precision" in str(e),
              "code=%s msg=%s" % (e.code, e))

    print("\nRESULT: %d passed, %d failed" % (passed, failed))
    raise SystemExit(0 if failed == 0 else 1)

if __name__ == "__main__":
    main()
