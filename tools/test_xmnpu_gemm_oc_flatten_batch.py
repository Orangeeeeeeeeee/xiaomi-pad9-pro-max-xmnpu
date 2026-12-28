#!/usr/bin/env python3
"""Q64: Route A stock GEMM OC>64 flatten/batch host numeric + bundle regression.

Scope (host-only, no device): the two Route-A GEMM call sites that Q61's
width-pad fix (`_emit_gemm_stock_conv`, tools/xmnpu_lowering.py:6667) serves but
Q61's test (test_xmnpu_gemm_oc_bundle.py, rank-2 only) did not numerically
cover (Q62/Q63 P2 finding):

  * flatten full-window GEMM (tools/xmnpu_lowering.py:7593): rank-4 NCHW input
    [1,C,H,W] -> Reshape [1,C*H*W] -> MatMul [C*H*W,N] -> [1,N].  The full-window
    stock conv is KH=pH, KW=pW (square window required; a non-square window
    raises _NeedConvGen and falls back to xmnpu_convgen.lower_gemm).  OW=1, so
    OC>64 width-pads the physical width to pW+15 (OW2=align16(1)=16) and slices
    the logical column back.
  * batched MatMul (tools/xmnpu_lowering.py:7889, in _lower_matmul_batch :7715):
    A [B,M,K] (or rank-2 [M,K] broadcast) x B const [K,N] shared / [B,K,N]
    per-batch -> [B,M,N].  Each batch is a 1x1 stock conv H=M, W=1, KW=1, so
    OC>64 width-pads the physical width to 16 (OW2=16) per batch.

This host-only test verifies, without touching any device:
  1. flatten OC>64 (N=128) lowers to the stock width-pad path (conv W=pW+15,
     KW=pW, conv_width_pad=1), interprets PASS vs an fp64 reference within the
     Path C contract (atol/rtol 2e-2), and bundles PASS (guard preflight on).
  2. batch OC>64 (N=128; shared B / rank-3 B / rank-2 A broadcast / K=256)
     lowers to per-batch stock width-pad (conv W=16, KW=1, conv_width_pad=B),
     interprets PASS vs fp64, and bundles PASS.
  3. OC<=64 controls stay byte-identical (flatten W=pW, batch W=1,
     conv_width_pad=0) -- no threshold change / convgen bypass.
  4. flatten non-square window (H!=W) is documented as a convgen fallback
     (stock full-window requires KH==KW); numeric still PASS via convgen.
  5. The geometry guard is NOT weakened: check_convsplit_geometry still rejects
     the unsafe OC>64/OW%16!=0 flatten/batch geometries and accepts the
     width-padded align16(OW) geometries the fix emits.

Numeric reference is an fp64-accumulate MatMul; comparison runs through the
lowered legacy xkg IR interpreted by xmnpu_graph_compiler (f16 path).

Bundle export resolves the stock kernel ELF fixtures from artifacts/xmnpu
(conv_raw/conv_16x16_c16_oc16_3x3_f16.elf as convSplitHW.elf, tile/elfs/
demo_add_f16_copy.elf); a worktree missing those gitignored fixtures needs a
temporary read-only symlink (see notes/xmnpu-p2-gemm-oc-flatten-batch-tests.md).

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


def _finish_model(graph, path):
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    onnx.save(m, path)
    return m


# ---------------------------------------------------------------- flatten ----
def _save_flatten_model(path, C, H, W, N, seed=0):
    """x [1,C,H,W] NCHW -> Reshape [1,C*H*W] -> MatMul w [C*H*W,N] -> y [1,N]."""
    rng = np.random.default_rng(seed)
    K = C * H * W
    w = (rng.standard_normal((K, N)) * 0.1).astype(np.float32)
    r = numpy_helper.from_array(np.array([1, K], dtype=np.int64), name="r")
    graph = helper.make_graph(
        [helper.make_node("Reshape", ["x", "r"], ["xf"]),
         helper.make_node("MatMul", ["xf", "w"], ["y"])],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, C, H, W])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, N])],
        [numpy_helper.from_array(w, name="w"), r],
    )
    _finish_model(graph, path)
    return w


def _ref_flatten(x, w):
    # NCHW row-major flatten k = c*H*W + h*W + w; fp64 accumulate.
    _, C, H, W = x.shape
    a_flat = np.asarray(x, np.float64).reshape(1, C * H * W)
    return (a_flat @ np.asarray(w, np.float64)).astype(np.float32)


def _lower_and_interpret_flatten(model_path, x):
    """Lower f16, feed x as physical NHWC [1,H,W,Cp] f16, interpret -> logical [1,N]."""
    g = import_onnx(model_path, fold_constants=True, verify=True)
    res = L.lower_graph(g, precision="f16")
    inp = res.io_layout["inputs"]["x"]
    out_ent = list(res.io_layout["outputs"].values())[0]
    _, C, H, W = [int(d) for d in inp["logical_shape"]]
    Cp = int(inp["channel_pad"])
    phys = np.zeros((1, H, W, Cp), dtype=np.float16)
    phys[0, :, :, :C] = np.asarray(x, dtype=np.float16)[0].transpose(1, 2, 0)
    ir = copy.deepcopy(res.legacy_ir)
    for it in ir["inputs"]:
        if it["name"] == inp["buffer"]:
            it["init"] = "hex:" + phys.tobytes().hex()
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    ob = env[out_ent["buffer"]]
    arr = np.frombuffer(ob, dtype=np.float16).astype(np.float32)
    No = int(out_ent["logical_shape"][1])
    CpO = int(out_ent["channel_pad"])
    out = arr[:CpO].reshape(1, CpO)[:, :No]
    return out, res


def _flatten_case(tmp, C, H, W, N, seed=0):
    rng = np.random.default_rng(seed + 1)
    x = (rng.standard_normal((1, C, H, W)) * 0.1).astype(np.float32)
    mp = os.path.join(tmp, "flat_%d_%d_%d_%d.onnx" % (C, H, W, N))
    w = _save_flatten_model(mp, C, H, W, N, seed=seed)
    out, res = _lower_and_interpret_flatten(mp, x)
    r = _ref_flatten(x, w)
    max_abs = float(np.max(np.abs(out - r)))
    ok = bool(np.all(np.isclose(out, r, atol=ATOL, rtol=RTOL)))
    return ok, max_abs, res


def _bundle_flatten(tmp, C, H, W, N):
    mp = os.path.join(tmp, "bf_%d_%d_%d_%d.onnx" % (C, H, W, N))
    _save_flatten_model(mp, C, H, W, N, seed=0)
    bd = os.path.join(tmp, "bundle_flat_%d_%d_%d_%d" % (C, H, W, N))
    try:
        r = XC.compile_model(mp, precision="f16", bundle_dir=bd)
        return r.status, None
    except XmnpuError as exc:
        return None, exc.code


# ----------------------------------------------------------------- batch ----
def _save_batch_model(path, B, M, K, N, rank3_b=False, seed=0):
    """a [B,M,K] -> MatMul w -> y [B,M,N]; w rank-2 [K,N] shared or rank-3 [B,K,N]."""
    rng = np.random.default_rng(seed)
    if rank3_b:
        w = (rng.standard_normal((B, K, N)) * 0.1).astype(np.float32)
    else:
        w = (rng.standard_normal((K, N)) * 0.1).astype(np.float32)
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["a", "w"], ["y"])],
        "g",
        [helper.make_tensor_value_info("a", TensorProto.FLOAT, [B, M, K])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [B, M, N])],
        [numpy_helper.from_array(w, name="w")],
    )
    _finish_model(graph, path)
    return w


def _ref_batch(a, w, rank3_b=False):
    af = np.asarray(a, np.float64)
    if rank3_b:
        return np.stack([af[b] @ np.asarray(w[b], np.float64)
                         for b in range(af.shape[0])]).astype(np.float32)
    return (af @ np.asarray(w, np.float64)).astype(np.float32)


def _lower_and_interpret_batch(model_path, a):
    """Lower f16, feed a as physical linear [B,M,Cp] f16, interpret -> logical [B,M,N]."""
    g = import_onnx(model_path, fold_constants=True, verify=True)
    res = L.lower_graph(g, precision="f16")
    inp = res.io_layout["inputs"]["a"]
    out_ent = list(res.io_layout["outputs"].values())[0]
    B, M, K = [int(d) for d in inp["logical_shape"]]
    Cp = int(inp["channel_pad"])
    phys = np.zeros((B, M, Cp), dtype=np.float16)
    phys[:, :, :K] = np.asarray(a, dtype=np.float16)
    ir = copy.deepcopy(res.legacy_ir)
    for it in ir["inputs"]:
        if it["name"] == inp["buffer"]:
            it["init"] = "hex:" + phys.tobytes().hex()
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    ob = env[out_ent["buffer"]]
    arr = np.frombuffer(ob, dtype=np.float16).astype(np.float32)
    Bo, Mo, No = [int(d) for d in out_ent["logical_shape"]]
    CpO = int(out_ent["channel_pad"])
    out = arr[:Bo * Mo * CpO].reshape(Bo, Mo, CpO)[:, :, :No]
    return out, res


def _batch_case(tmp, B, M, K, N, rank3_b=False, seed=0):
    rng = np.random.default_rng(seed + 1)
    a = (rng.standard_normal((B, M, K)) * 0.1).astype(np.float32)
    mp = os.path.join(tmp, "batch_%d_%d_%d_%d%s.onnx"
                      % (B, M, K, N, "_r3" if rank3_b else ""))
    w = _save_batch_model(mp, B, M, K, N, rank3_b=rank3_b, seed=seed)
    out, res = _lower_and_interpret_batch(mp, a)
    r = _ref_batch(a, w, rank3_b=rank3_b)
    max_abs = float(np.max(np.abs(out - r)))
    ok = bool(np.all(np.isclose(out, r, atol=ATOL, rtol=RTOL)))
    return ok, max_abs, res


def _bundle_batch(tmp, B, M, K, N, rank3_b=False):
    mp = os.path.join(tmp, "bb_%d_%d_%d_%d%s.onnx"
                      % (B, M, K, N, "_r3" if rank3_b else ""))
    _save_batch_model(mp, B, M, K, N, rank3_b=rank3_b, seed=0)
    bd = os.path.join(tmp, "bundle_batch_%d_%d_%d_%d%s"
                      % (B, M, K, N, "_r3" if rank3_b else ""))
    try:
        r = XC.compile_model(mp, precision="f16", bundle_dir=bd)
        return r.status, None
    except XmnpuError as exc:
        return None, exc.code


# ------------------------------------------------- batch broadcast (A rank-2) ----
def _save_bcast_model(path, M, K, B, N, seed=0):
    """a [M,K] (rank-2) x w [B,K,N] -> y [B,M,N] (A broadcast across batch)."""
    rng = np.random.default_rng(seed)
    w = (rng.standard_normal((B, K, N)) * 0.1).astype(np.float32)
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["a", "w"], ["y"])],
        "g",
        [helper.make_tensor_value_info("a", TensorProto.FLOAT, [M, K])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [B, M, N])],
        [numpy_helper.from_array(w, name="w")],
    )
    _finish_model(graph, path)
    return w


def _lower_and_interpret_bcast(model_path, a):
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
    Bo, Mo, No = [int(d) for d in out_ent["logical_shape"]]
    CpO = int(out_ent["channel_pad"])
    out = arr[:Bo * Mo * CpO].reshape(Bo, Mo, CpO)[:, :, :No]
    return out, res


def _bcast_case(tmp, M, K, B, N, seed=0):
    rng = np.random.default_rng(seed + 1)
    a = (rng.standard_normal((M, K)) * 0.1).astype(np.float32)
    mp = os.path.join(tmp, "bcast_%d_%d_%d_%d.onnx" % (M, K, B, N))
    w = _save_bcast_model(mp, M, K, B, N, seed=seed)
    out, res = _lower_and_interpret_bcast(mp, a)
    af = np.asarray(a, np.float64)
    r = np.stack([af @ np.asarray(w[b], np.float64)
                  for b in range(B)]).astype(np.float32)
    max_abs = float(np.max(np.abs(out - r)))
    ok = bool(np.all(np.isclose(out, r, atol=ATOL, rtol=RTOL)))
    return ok, max_abs, res


def _bundle_bcast(tmp, M, K, B, N):
    mp = os.path.join(tmp, "bbc_%d_%d_%d_%d.onnx" % (M, K, B, N))
    _save_bcast_model(mp, M, K, B, N, seed=0)
    bd = os.path.join(tmp, "bundle_bcast_%d_%d_%d_%d" % (M, K, B, N))
    try:
        r = XC.compile_model(mp, precision="f16", bundle_dir=bd)
        return r.status, None
    except XmnpuError as exc:
        return None, exc.code


def _conv_nodes(res):
    return [nd for nd in res.legacy_ir["nodes"] if nd.get("op") == "conv"]


def main():
    tmp = tempfile.mkdtemp(prefix="xmnpu_gemm_oc_flatten_batch_")

    # ---- 1. flatten OC>64: stock width-pad path, numeric + bundle PASS ----
    for (C, H, W, N) in [(64, 4, 4, 128), (32, 4, 4, 128)]:
        K = C * H * W
        ok, max_abs, res = _flatten_case(tmp, C, H, W, N)
        check("flatten OC>64 numeric C=%d H=%d W=%d N=%d K=%d" % (C, H, W, N, K), ok,
              "max_abs=%.6f" % max_abs)
        convs = _conv_nodes(res)
        W2 = W + (-1) % 16  # pW + 15 -> OW2=align16(1)=16
        check("flatten OC>64 width-padded stock W=%d KW=%d C=%d N=%d" % (W2, W, C, N),
              len(convs) == 1 and convs[0].get("W") == W2 and convs[0].get("KW") == W
              and convs[0].get("pad") == 0
              and res.stats.get("conv_width_pad", 0) == 1
              and res.stats.get("conv_stock", 0) == 1
              and res.stats.get("gemm_fused_conv", 0) == 1,
              "W=%s KW=%s pad=%s cwp=%s cs=%s gfc=%s" % (
                  convs[0].get("W") if convs else None,
                  convs[0].get("KW") if convs else None,
                  convs[0].get("pad") if convs else None,
                  res.stats.get("conv_width_pad"), res.stats.get("conv_stock"),
                  res.stats.get("gemm_fused_conv")))
        check("flatten OC>64 width-pad note C=%d N=%d" % (C, N),
              any("width-padded" in n for n in res.notes),
              "notes=%s" % [n[:60] for n in res.notes])
        status, err = _bundle_flatten(tmp, C, H, W, N)
        check("flatten OC>64 bundle C=%d N=%d" % (C, N),
              status == "ok", "status=%s err=%s" % (status, err))

    # ---- 2. flatten OC<=64 control: byte-identical W=pW, no pad ----
    C, H, W, N = 64, 4, 4, 64
    ok, max_abs, res = _flatten_case(tmp, C, H, W, N)
    check("flatten OC<=64 numeric C=%d N=%d" % (C, N), ok, "max_abs=%.6f" % max_abs)
    convs = _conv_nodes(res)
    check("flatten OC<=64 byte-identical W=%d C=%d N=%d" % (W, C, N),
          len(convs) == 1 and convs[0].get("W") == W and convs[0].get("KW") == W
          and res.stats.get("conv_width_pad", 0) == 0
          and res.stats.get("conv_stock", 0) == 1,
          "W=%s KW=%s cwp=%s cs=%s" % (convs[0].get("W") if convs else None,
                                       convs[0].get("KW") if convs else None,
                                       res.stats.get("conv_width_pad"),
                                       res.stats.get("conv_stock")))
    status, err = _bundle_flatten(tmp, C, H, W, N)
    check("flatten OC<=64 bundle C=%d N=%d" % (C, N),
          status == "ok", "status=%s err=%s" % (status, err))

    # ---- 3. flatten non-square window (H!=W): convgen fallback (limitation) ----
    C, H, W, N = 64, 2, 8, 80
    ok, max_abs, res = _flatten_case(tmp, C, H, W, N)
    check("flatten non-square numeric C=%d H=%d W=%d N=%d" % (C, H, W, N), ok,
          "max_abs=%.6f" % max_abs)
    check("flatten non-square convgen fallback (stock needs KH==KW)",
          res.stats.get("conv_width_pad", 0) == 0
          and res.stats.get("conv_stock", 0) == 0
          and any("convgen" in n for n in res.notes),
          "cwp=%s cs=%s notes=%s" % (res.stats.get("conv_width_pad"),
                                     res.stats.get("conv_stock"),
                                     [n[:60] for n in res.notes]))
    status, err = _bundle_flatten(tmp, C, H, W, N)
    check("flatten non-square bundle (convgen) C=%d N=%d" % (C, N),
          status == "ok", "status=%s err=%s" % (status, err))

    # ---- 4. batch OC>64: per-batch stock width-pad, numeric + bundle PASS ----
    # (B, M, K, N, rank3_b)
    batch_shapes = [(2, 4, 64, 128, False), (2, 4, 256, 128, False),
                    (2, 4, 64, 128, True)]
    for (B, M, K, N, rank3_b) in batch_shapes:
        ok, max_abs, res = _batch_case(tmp, B, M, K, N, rank3_b=rank3_b)
        tag = "rank3B" if rank3_b else "sharedB"
        check("batch OC>64 numeric %s B=%d M=%d K=%d N=%d" % (tag, B, M, K, N), ok,
              "max_abs=%.6f" % max_abs)
        convs = _conv_nodes(res)
        check("batch OC>64 width-padded stock W=16 KW=1 %s B=%d N=%d" % (tag, B, N),
              len(convs) == B and all(c.get("W") == 16 and c.get("KW") == 1
                                      and c.get("pad") == 0 for c in convs)
              and res.stats.get("conv_width_pad", 0) == B
              and res.stats.get("conv_stock", 0) == B,
              "W=%s KW=%s cwp=%s cs=%s" % ([c.get("W") for c in convs],
                                           [c.get("KW") for c in convs],
                                           res.stats.get("conv_width_pad"),
                                           res.stats.get("conv_stock")))
        status, err = _bundle_batch(tmp, B, M, K, N, rank3_b=rank3_b)
        check("batch OC>64 bundle %s B=%d N=%d" % (tag, B, N),
              status == "ok", "status=%s err=%s" % (status, err))

    # batch rank-2 A broadcast across batch (A [M,K] x B [B,K,N] -> [B,M,N])
    M, K, B, N = 4, 64, 2, 128
    ok, max_abs, res = _bcast_case(tmp, M, K, B, N)
    check("batch OC>64 numeric broadcastA M=%d K=%d B=%d N=%d" % (M, K, B, N), ok,
          "max_abs=%.6f" % max_abs)
    convs = _conv_nodes(res)
    check("batch OC>64 width-padded stock W=16 KW=1 broadcastA B=%d N=%d" % (B, N),
          len(convs) == B and all(c.get("W") == 16 and c.get("KW") == 1
                                  and c.get("pad") == 0 for c in convs)
          and res.stats.get("conv_width_pad", 0) == B
          and res.stats.get("conv_stock", 0) == B,
          "W=%s KW=%s cwp=%s cs=%s" % ([c.get("W") for c in convs],
                                       [c.get("KW") for c in convs],
                                       res.stats.get("conv_width_pad"),
                                       res.stats.get("conv_stock")))
    status, err = _bundle_bcast(tmp, M, K, B, N)
    check("batch OC>64 bundle broadcastA B=%d N=%d" % (B, N),
          status == "ok", "status=%s err=%s" % (status, err))

    # ---- 5. batch OC<=64 control: byte-identical W=1, no pad ----
    B, M, K, N = 2, 4, 64, 64
    ok, max_abs, res = _batch_case(tmp, B, M, K, N)
    check("batch OC<=64 numeric B=%d N=%d" % (B, N), ok, "max_abs=%.6f" % max_abs)
    convs = _conv_nodes(res)
    check("batch OC<=64 byte-identical W=1 B=%d N=%d" % (B, N),
          len(convs) == B and all(c.get("W") == 1 and c.get("KW") == 1 for c in convs)
          and res.stats.get("conv_width_pad", 0) == 0
          and res.stats.get("conv_stock", 0) == B,
          "W=%s KW=%s cwp=%s cs=%s" % ([c.get("W") for c in convs],
                                       [c.get("KW") for c in convs],
                                       res.stats.get("conv_width_pad"),
                                       res.stats.get("conv_stock")))
    status, err = _bundle_batch(tmp, B, M, K, N)
    check("batch OC<=64 bundle B=%d N=%d" % (B, N),
          status == "ok", "status=%s err=%s" % (status, err))

    # ---- 6. Guard NOT weakened: unsafe OC>64/OW%16!=0 rejected, padded accepted ----
    # flatten full-window OC>64 OW=1 (KH=KW=pH=pW=4) -> still unsafe pre-fix.
    safe, reason, _ = check_convsplit_geometry("f16", 4, 4, 64, 128, 4, 4, 0)
    check("guard rejects flatten OC>64 OW=1 (unsafe)", not safe,
          "reason=%s" % reason[:80])
    # flatten full-window OC>64 width-padded W=pW+15=19 -> OW=16 -> safe.
    safe, reason, _ = check_convsplit_geometry("f16", 4, 19, 64, 128, 4, 4, 0)
    check("guard accepts flatten padded W=19 OW=16 (safe)", safe,
          "reason=%s" % reason[:80])
    # batch 1x1 OC>64 OW=1 -> still unsafe pre-fix.
    safe, reason, _ = check_convsplit_geometry("f16", 4, 1, 64, 128, 1, 1, 0)
    check("guard rejects batch OC>64 OW=1 (unsafe)", not safe,
          "reason=%s" % reason[:80])
    # batch 1x1 OC>64 width-padded W=16 -> OW=16 -> safe.
    safe, reason, _ = check_convsplit_geometry("f16", 4, 16, 64, 128, 1, 1, 0)
    check("guard accepts batch padded W=16 OW=16 (safe)", safe,
          "reason=%s" % reason[:80])
    # batch 1x1 OC<=64 OW=1 (task-54 safe class) -> safe (unchanged).
    safe, reason, _ = check_convsplit_geometry("f16", 4, 1, 64, 64, 1, 1, 0)
    check("guard accepts batch OC<=64 OW=1 (safe)", safe, "reason=%s" % reason[:80])

    print("\nSUMMARY: PASS=%d FAIL=%d" % (PASS, FAIL))
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
