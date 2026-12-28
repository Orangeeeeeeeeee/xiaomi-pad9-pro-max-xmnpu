#!/usr/bin/env python3
"""Q61: Route A stock GEMM OC=align16(N)>64 bundle geometry-guard regression.

Scope: ONNX MatMul rank-2 A[M,K] x B const[K,N] -> [M,N], f16, static shape,
lowered through the stock 1x1 conv GEMM path (tools/xmnpu_lowering.py
_lower_gemm).  Before Q61 the stock path emitted W=1 (full-res OW=1); for
OC>64 check_convsplit_geometry rejected OW%16!=0 (task-65/67/69), so bundle
export failed E_CONV_GEOMETRY -> E_BUNDLE (Q60 audit).  The fix width-pads the
stock conv to align16(OW) for OC>64 (same workaround as _emit_conv_image) and
slices the logical column back; OC<=64 stays byte-identical (W=1, task-54
device-verified safe class).

This host-only test verifies, without touching any device:
  1. OC<=64 still lowers + bundles + interprets PASS (no regression).
  2. OC>64 (the Q60 failing shapes) now bundles PASS and the interpreted f16
     output matches an fp64 MatMul reference within the Path C contract
     (atol/rtol 2e-2).
  3. The geometry guard is NOT weakened: check_convsplit_geometry still rejects
     the unsafe OC>64/OW%16!=0 geometry, and accepts the width-padded
     align16(OW) geometry the fix emits (so the fix satisfies the guard rather
     than bypassing it).
  4. The lowering actually takes the stock width-pad path for OC>64 (conv node
     W=align16, stats conv_width_pad=1) and the byte-identical W=1 path for
     OC<=64 (conv_width_pad=0) -- i.e. no threshold change / convgen bypass.

Numeric reference is an fp64-accumulate MatMul; comparison runs through the
lowered legacy xkg IR interpreted by xmnpu_graph_compiler (f16 path).

No device, no NPU, no guard/preflight/ELF/kernel-lib changes.
"""
from __future__ import annotations

import copy
import os
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import xmnpu_compile as XC  # noqa: E402
import xmnpu_graph_compiler as GC  # noqa: E402
import xmnpu_lowering as L  # noqa: E402
from xmnpu_conv_geometry import check_convsplit_geometry  # noqa: E402
from xmnpu_ir import XmnpuError  # noqa: E402
from xmnpu_onnx_importer import import_onnx  # noqa: E402

PASS = 0
FAIL = 0
ATOL = 2e-2
RTOL = 2e-2


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS  %s" % name)
    else:
        FAIL += 1
        print("FAIL  %s  %s" % (name, detail))
    return bool(cond)


def _save_model(path, M, K, N, seed=0):
    rng = np.random.default_rng(seed)
    w = (rng.standard_normal((K, N)) * 0.1).astype(np.float32)
    node = helper.make_node("MatMul", ["a", "w"], ["y"])
    graph = helper.make_graph(
        [node], "g",
        [helper.make_tensor_value_info("a", TensorProto.FLOAT, [M, K])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [M, N])],
        [numpy_helper.from_array(w, name="w")],
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    onnx.save(m, path)
    return w


def _ref_matmul(a, w):
    # fp64-accumulate ground-truth MatMul [M,K]x[K,N] -> [M,N] fp32.
    return (np.asarray(a, np.float64) @ np.asarray(w, np.float64)).astype(np.float32)


def _lower_and_interpret(model_path, a, w):
    """Lower f16, feed a as physical [M,Cp] f16, interpret, return logical [M,N]."""
    g = import_onnx(model_path, fold_constants=True, verify=True)
    res = L.lower_graph(g, precision="f16")
    inp = res.io_layout["inputs"]["a"]
    out_ent = list(res.io_layout["outputs"].values())[0]
    M, K = [int(d) for d in inp["logical_shape"]]
    Cp = int(inp["channel_pad"])
    phys = np.zeros((M, Cp), dtype=np.float16)
    phys[:, :K] = np.asarray(a, dtype=np.float16)
    ir = copy.deepcopy(res.legacy_ir)
    for it in ir["inputs"]:
        if it["name"] == inp["buffer"]:
            it["init"] = "hex:" + phys.tobytes().hex()
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    ob = env[out_ent["buffer"]]
    arr = np.frombuffer(ob, dtype=np.float16).astype(np.float32)
    Mo, No = [int(d) for d in out_ent["logical_shape"]]
    CpO = int(out_ent["channel_pad"])
    out = arr[:Mo * CpO].reshape(Mo, CpO)[:, :No]
    return out, res


def _conv_nodes(res):
    return [nd for nd in res.legacy_ir["nodes"] if nd.get("op") == "conv"]


def _numeric_case(tmp, M, K, N, seed=0):
    """Run numeric interpret for one shape; return (ok, max_abs, res)."""
    rng = np.random.default_rng(seed + 1)
    a = (rng.standard_normal((M, K)) * 0.1).astype(np.float32)
    mp = os.path.join(tmp, "m_%d_%d_%d.onnx" % (M, K, N))
    w = _save_model(mp, M, K, N, seed=seed)
    out, res = _lower_and_interpret(mp, a, w)
    r = _ref_matmul(a, w)
    max_abs = float(np.max(np.abs(out - r)))
    ok = bool(np.all(np.isclose(out, r, atol=ATOL, rtol=RTOL)))
    return ok, max_abs, res


def _bundle_case(tmp, M, K, N):
    """Export a runtime bundle (guard preflight on); return (status, err_code)."""
    mp = os.path.join(tmp, "b_%d_%d_%d.onnx" % (M, K, N))
    _save_model(mp, M, K, N, seed=0)
    bd = os.path.join(tmp, "bundle_%d_%d_%d" % (M, K, N))
    try:
        r = XC.compile_model(mp, precision="f16", bundle_dir=bd)
        return r.status, None
    except XmnpuError as exc:
        return None, exc.code


def main():
    tmp = tempfile.mkdtemp(prefix="xmnpu_gemm_oc_bundle_")

    # ---- 1. OC<=64 still PASS (no regression, byte-identical W=1 path) ----
    for (M, K, N) in [(4, 64, 32), (8, 128, 64)]:
        OC = L._align(N)
        ok, max_abs, res = _numeric_case(tmp, M, K, N)
        check("oc_le64 numeric M=%d K=%d N=%d OC=%d" % (M, K, N, OC), ok,
              "max_abs=%.6f" % max_abs)
        status, err = _bundle_case(tmp, M, K, N)
        check("oc_le64 bundle M=%d K=%d N=%d OC=%d" % (M, K, N, OC),
              status == "ok", "status=%s err=%s" % (status, err))
        convs = _conv_nodes(res)
        check("oc_le64 stock W=1 byte-identical M=%d N=%d" % (M, N),
              len(convs) == 1 and convs[0].get("W") == 1
              and res.stats.get("conv_width_pad", 0) == 0,
              "W=%s pad=%s" % (convs[0].get("W") if convs else None,
                               res.stats.get("conv_width_pad")))

    # ---- 2. OC>64 (Q60 failing shapes) fixed: bundle PASS + numeric PASS ----
    for (M, K, N) in [(4, 256, 128), (16, 256, 128), (8, 64, 128),
                      (32, 128, 80), (1, 64, 128)]:
        OC = L._align(N)
        ok, max_abs, res = _numeric_case(tmp, M, K, N)
        check("oc_gt64 numeric M=%d K=%d N=%d OC=%d" % (M, K, N, OC), ok,
              "max_abs=%.6f" % max_abs)
        status, err = _bundle_case(tmp, M, K, N)
        check("oc_gt64 bundle M=%d K=%d N=%d OC=%d" % (M, K, N, OC),
              status == "ok", "status=%s err=%s" % (status, err))

    # ---- 3. Lowering takes stock width-pad path for OC>64 (not convgen/threshold) ----
    for (M, K, N) in [(4, 256, 128), (32, 128, 80)]:
        OC = L._align(N)
        _, _, res = _numeric_case(tmp, M, K, N)
        convs = _conv_nodes(res)
        OW2 = L._align(1)  # align16(OW=1) == 16
        check("oc_gt64 width-padded stock W=16 M=%d N=%d" % (M, N),
              len(convs) == 1 and convs[0].get("W") == OW2
              and convs[0].get("KW") == 1 and convs[0].get("pad") == 0
              and res.stats.get("conv_width_pad", 0) == 1
              and res.stats.get("conv_stock", 0) == 1,
              "W=%s KW=%s pad=%s cwp=%s cs=%s" % (
                  convs[0].get("W") if convs else None,
                  convs[0].get("KW") if convs else None,
                  convs[0].get("pad") if convs else None,
                  res.stats.get("conv_width_pad"), res.stats.get("conv_stock")))

    # ---- 4. Guard NOT weakened: unsafe geometry still rejected, padded accepted ----
    # OC>64 full-res OW=1 (the pre-fix GEMM geometry) -> still unsafe.
    safe, reason, _ = check_convsplit_geometry("f16", 4, 1, 256, 128, 1, 1, 0)
    check("guard rejects OC>64 OW=1 (unsafe)", not safe,
          "reason=%s" % reason[:80])
    # OC>64 width-padded OW=16 (the fix's emitted geometry) -> safe.
    safe, reason, _ = check_convsplit_geometry("f16", 4, 16, 256, 128, 1, 1, 0)
    check("guard accepts OC>64 padded OW=16 (safe)", safe,
          "reason=%s" % reason[:80])
    # OC<=64 OW=1 (task-54 safe class) -> safe (unchanged).
    safe, reason, _ = check_convsplit_geometry("f16", 4, 1, 64, 32, 1, 1, 0)
    check("guard accepts OC<=64 OW=1 (safe)", safe, "reason=%s" % reason[:80])
    # flatten full-window OC>64 OW=1 (KH=KW=pH=pW=4, weight smem fits stock)
    # -> still unsafe pre-fix (OW%16!=0).
    safe, reason, _ = check_convsplit_geometry("f16", 4, 4, 64, 128, 4, 4, 0)
    check("guard rejects flatten OC>64 OW=1 (unsafe)", not safe,
          "reason=%s" % reason[:80])
    # flatten full-window OC>64 width-padded W=pW+15=19 -> OW=16 -> safe
    # (smem p5+p6+p7=282624 < 0x80000, so this isolates the OW-alignment rule).
    safe, reason, _ = check_convsplit_geometry("f16", 4, 19, 64, 128, 4, 4, 0)
    check("guard accepts flatten padded W=19 OW=16 (safe)", safe,
          "reason=%s" % reason[:80])

    print("\nSUMMARY: PASS=%d FAIL=%d" % (PASS, FAIL))
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())