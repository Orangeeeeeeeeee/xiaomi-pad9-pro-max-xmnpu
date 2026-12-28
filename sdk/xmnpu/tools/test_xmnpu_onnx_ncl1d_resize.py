#!/usr/bin/env python3
"""P1 rank-3 NCL (1-D) Resize 主机 lowering 测试（Q4）。

覆盖 ONNX opset13 Resize 在 rank-3 NCL [N,C,L]（Stage A ncl1d 契约，物理
NHWC [N,1,L,Cp]）上的 nearest/asymmetric/floor 语义，以及既有 rank-4 NCHW
路径的回归（重点验证 xmnpu_ops._expand_resize_nearest 的 hsrc==x 修正）。

语义口径（与 ONNX ReferenceEvaluator 逐位一致，probe 已验证 maxerr=0）：
- 仅 mode=nearest + coordinate_transformation_mode=asymmetric +
  nearest_mode=floor 支持；linear/cubic、half_pixel/align_corners/
  pytorch_half_pixel、round_prefer_floor/round_prefer_ceil/ceil 均 fail-closed。
- scales 输入（const）：out_len=floor(L*sl)，坐标 scale=sl，src=floor(o/sl)；
  scales[0]/scales[1] 必须为 1.0（N/C 不变），否则 E_SHAPE_INFER/E_LOWERING。
- sizes 输入（const）：out_len 给定，坐标 scale=out_len/L，src=floor(o*L/out_len)。
- N/C 必须不变；输入必须是 lifted ncl1d buffer（Conv1d/Pool1d/BN1d/
  GlobalAveragePool Stage A），普通 rank-3 NLC 输入 fail-closed。
- rank-4 回归：hsrc==x 修正只影响「vertical identity (OH==H) 且 horizontal
  非 identity (OW!=W)」用例——旧代码无条件 copy2d 会用连续 strided 截断覆盖
  已 gather 的列（OW<W 静默损坏 / OW>W TMA box-width 错误）；修正后仅在水平
  identity (hsrc==x) 时发直拷。其余 rank-4 用例（双 identity / 双 resize /
  vertical resize+horizontal identity）行为不变。

运行：tools/mlvenv/bin/python tools/test_xmnpu_onnx_ncl1d_resize.py
无设备、无 NPU、无 guard/preflight/ELF/内核库改动。
"""
import copy
import os
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import xmnpu_graph_compiler as GC
import xmnpu_lowering as LM
from xmnpu_onnx_importer import import_onnx
from xmnpu_ir import XmnpuError

ATOL = 2e-2          # f16 累加容差
REF_ATOL = 1e-4      # numpy 公式 vs ReferenceEvaluator（fp32）一致性

_PASS = 0
_FAIL = 0


def _report(name, ok, detail=""):
    global _PASS, _FAIL
    if ok:
        _PASS += 1
        print("  PASS  %-50s %s" % (name, detail))
    else:
        _FAIL += 1
        print("  FAIL  %-50s %s" % (name, detail))


def save_model(tmp, name, nodes, inputs, outputs, inits, opset=13):
    graph = helper.make_graph(
        nodes, name,
        [helper.make_tensor_value_info(n, dt, shp) for n, dt, shp in inputs],
        [helper.make_tensor_value_info(n, dt, shp) for n, dt, shp in outputs],
        [numpy_helper.from_array(np.asarray(a), name=nm) for nm, a in inits.items()])
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    path = os.path.join(tmp, name + ".onnx")
    onnx.save(m, path)
    return path


def run_lowered(model_path, feeds, **imp_kw):
    g = import_onnx(model_path, fold_constants=imp_kw.pop("fold_constants", True),
                    verify=True, **imp_kw)
    res = LM.lower_graph(g, precision="f16")
    ir = copy.deepcopy(res.legacy_ir)
    for name, arr in feeds.items():
        ent = res.io_layout["inputs"][name]
        raw = LM.pack_input(ent, np.asarray(arr)).tobytes()
        hit = [it for it in ir["inputs"] if it["name"] == ent["buffer"]]
        assert len(hit) == 1, (name, ent)
        hit[0]["init"] = "hex:" + raw.hex()
        hit[0]["bytes"] = len(raw)
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    outs = {}
    for name, ent in res.io_layout["outputs"].items():
        outs[name] = LM.unpack_output(ent, env[ent["buffer"]])
    return res, outs


def ref_eval(model_path, feeds):
    """ONNX ReferenceEvaluator（fp32 逻辑参考，读 initializer，只喂图输入）。"""
    m = onnx.load(model_path)
    return ReferenceEvaluator(m).run(None, feeds)[0]


def expect_err(name, fn, codes):
    try:
        fn()
    except XmnpuError as ex:
        _report(name, ex.code in codes, "code=%s" % ex.code)
        return
    except Exception as ex:  # noqa: BLE001
        _report(name, False, "unexpected %s: %s" % (type(ex).__name__, ex))
        return
    _report(name, False, "no error raised (expected %s)" % (codes,))


# ---------------------------------------------------------------- 参考实现 (fp32)
def ref_conv1d(x, w, b=None, stride=1, pads=(0, 0)):
    x = np.asarray(x, np.float32)
    w = np.asarray(w, np.float32)
    N, C, Lx = x.shape
    OC, Cg, K = w.shape
    pl, pr = pads
    xpad = np.pad(x, ((0, 0), (0, 0), (pl, pr)))
    OL = (Lx + pl + pr - K) // stride + 1
    y = np.zeros((N, OC, OL), dtype=np.float32)
    for n in range(N):
        for oc in range(OC):
            for ic in range(Cg):
                for k in range(K):
                    y[n, oc] += xpad[n, ic, k * stride:k * stride + OL * stride:stride] \
                        * w[oc, ic, k]
    if b is not None:
        y += np.asarray(b, np.float32).reshape(1, -1, 1)
    return y


def ref_resize_ncl(x, scale, out_len):
    """rank-3 NCL [N,C,L] nearest/asymmetric/floor：src=floor(o/scale)。"""
    x = np.asarray(x, np.float32)
    N, C, L = x.shape
    out = np.zeros((N, C, out_len), dtype=np.float32)
    for o in range(out_len):
        s = int(np.floor(o / scale + 1e-12))
        s = min(max(s, 0), L - 1)
        out[:, :, o] = x[:, :, s]
    return out


def ref_resize_nchw(x, scale_h, scale_w, OH, OW):
    """rank-4 NCHW [N,C,H,W] nearest/asymmetric/floor：可分离采样。"""
    x = np.asarray(x, np.float32)
    N, C, H, W = x.shape
    out = np.zeros((N, C, OH, OW), dtype=np.float32)
    for oy in range(OH):
        sy = int(np.floor(oy / scale_h + 1e-12))
        sy = min(max(sy, 0), H - 1)
        for ox in range(OW):
            sx = int(np.floor(ox / scale_w + 1e-12))
            sx = min(max(sx, 0), W - 1)
            out[:, :, oy, ox] = x[:, :, sy, sx]
    return out


def _maxerr(got, ref):
    return float(np.abs(np.asarray(got, np.float32) - np.asarray(ref, np.float32)).max())


def _check(name, got, np_ref, model_path, feeds):
    """对拍 lowering vs numpy 公式 vs ReferenceEvaluator。"""
    e_np = _maxerr(got, np_ref)
    ref = ref_eval(model_path, feeds)
    e_ref = _maxerr(got, ref)
    e_formula = _maxerr(np_ref, ref)
    ok = e_np < ATOL and e_ref < ATOL and e_formula < REF_ATOL
    _report(name, ok, "vs_np=%.2e vs_ref=%.2e formula=%.2e" % (e_np, e_ref, e_formula))


# ---------------------------------------------------------------- NCL 正例：scales
def positive_ncl_scales(tmp):
    rng = np.random.default_rng(2024)
    # (N, C, L, OC, K, sl)：放大/缩小/非整数 scale；C 非 16 对齐
    cases = [
        (1, 5, 6, 6, 3, 2.0),    # upscale 2x
        (2, 8, 8, 8, 3, 2.0),    # upscale 2x, N=2
        (1, 5, 5, 5, 3, 2.0),    # upscale 2x (odd L)
        (1, 5, 7, 7, 3, 0.5),    # downscale 0.5x
        (2, 8, 6, 8, 3, 0.5),    # downscale 0.5x, N=2
        (1, 5, 7, 7, 3, 1.5),    # non-integer upscale
        (2, 8, 5, 8, 3, 1.5),    # non-integer upscale, N=2
        (1, 16, 7, 16, 3, 2.0),  # Cp==C (no padding)
        (2, 5, 3, 5, 3, 3.0),    # upscale 3x, short L
        (1, 8, 9, 8, 3, 0.25),   # heavy downscale
    ]
    for (N, C, L, OC, K, sl) in cases:
        x = rng.standard_normal((N, C, L)).astype(np.float32)
        w = rng.standard_normal((OC, C, K)).astype(np.float32)
        pl = (K - 1) // 2
        OL = int(np.floor(L * sl))
        conv = helper.make_node("Conv", ["x", "w"], ["conv"], kernel_shape=[K],
                                strides=[1], pads=[pl, pl], group=1)
        rs = helper.make_node("Resize", ["conv", "roi", "scales"], ["y"],
                              mode="nearest", coordinate_transformation_mode="asymmetric",
                              nearest_mode="floor")
        p = save_model(tmp, "ncl_rs_%d_%d_%d_%s" % (N, C, L, sl), [conv, rs],
                       [("x", TensorProto.FLOAT, [N, C, L])],
                       [("y", TensorProto.FLOAT, [N, OC, OL])],
                       {"w": w, "roi": np.array([], dtype=np.float32),
                        "scales": np.array([1.0, 1.0, sl], dtype=np.float32)})
        got = run_lowered(p, {"x": x})[1]["y"]
        np_ref = ref_resize_ncl(ref_conv1d(x, w, pads=(pl, pl)), sl, OL)
        _check("NCL Resize(scales) N=%d C=%d L=%d sl=%s OL=%d" % (N, C, L, sl, OL),
               got, np_ref, p, {"x": x})


# ---------------------------------------------------------------- NCL 正例：sizes
def positive_ncl_sizes(tmp):
    rng = np.random.default_rng(7)
    # (N, C, L, OC, K, OL)：sizes 输入，scale=OL/L
    cases = [
        (1, 5, 6, 6, 3, 12),   # upscale 2x
        (2, 8, 8, 8, 3, 4),    # downscale 0.5x, N=2
        (1, 5, 7, 7, 3, 14),   # upscale 2x odd
        (1, 5, 7, 7, 3, 10),   # non-integer upscale (10/7)
        (2, 8, 5, 8, 3, 15),   # upscale 3x, N=2
        (1, 16, 7, 16, 3, 7),  # identity L (Cp==C)
        (1, 8, 9, 8, 3, 2),    # heavy downscale
    ]
    for (N, C, L, OC, K, OL) in cases:
        x = rng.standard_normal((N, C, L)).astype(np.float32)
        w = rng.standard_normal((OC, C, K)).astype(np.float32)
        pl = (K - 1) // 2
        conv = helper.make_node("Conv", ["x", "w"], ["conv"], kernel_shape=[K],
                                strides=[1], pads=[pl, pl], group=1)
        # sizes-only: empty-name roi/scales at positions 1/2, sizes at position 3
        rs = helper.make_node("Resize", ["conv", "", "", "sizes"], ["y"],
                              mode="nearest", coordinate_transformation_mode="asymmetric",
                              nearest_mode="floor")
        p = save_model(tmp, "ncl_rsz_%d_%d_%d_%d" % (N, C, L, OL), [conv, rs],
                       [("x", TensorProto.FLOAT, [N, C, L])],
                       [("y", TensorProto.FLOAT, [N, OC, OL])],
                       {"w": w, "sizes": np.array([N, OC, OL], dtype=np.int64)})
        got = run_lowered(p, {"x": x})[1]["y"]
        np_ref = ref_resize_ncl(ref_conv1d(x, w, pads=(pl, pl)), OL / L, OL)
        _check("NCL Resize(sizes) N=%d C=%d L=%d OL=%d" % (N, C, L, OL),
               got, np_ref, p, {"x": x})


# ---------------------------------------------------------------- NCL 链式
def positive_ncl_chains(tmp):
    rng = np.random.default_rng(11)
    N, C, L, OC, K, sl = 1, 5, 6, 6, 3, 2.0
    OL = int(np.floor(L * sl))
    x = rng.standard_normal((N, C, L)).astype(np.float32)
    w = rng.standard_normal((OC, C, K)).astype(np.float32)
    pl = (K - 1) // 2
    conv = helper.make_node("Conv", ["x", "w"], ["conv"], kernel_shape=[K],
                            strides=[1], pads=[pl, pl], group=1)
    rs = helper.make_node("Resize", ["conv", "roi", "scales"], ["rs"],
                          mode="nearest", coordinate_transformation_mode="asymmetric",
                          nearest_mode="floor")
    roi = np.array([], dtype=np.float32)
    scales = np.array([1.0, 1.0, sl], dtype=np.float32)
    base = ref_resize_ncl(ref_conv1d(x, w, pads=(pl, pl)), sl, OL)

    # Conv1d -> Resize -> Relu
    relu = helper.make_node("Relu", ["rs"], ["y"])
    p = save_model(tmp, "ncl_rs_relu", [conv, rs, relu],
                   [("x", TensorProto.FLOAT, [N, C, L])],
                   [("y", TensorProto.FLOAT, [N, OC, OL])],
                   {"w": w, "roi": roi, "scales": scales})
    got = run_lowered(p, {"x": x})[1]["y"]
    _check("Conv1d->Resize->Relu chain", got, np.maximum(base, 0.0), p, {"x": x})

    # Conv1d -> Resize -> Add(scalar)
    add = helper.make_node("Add", ["rs", "s"], ["y"])
    p = save_model(tmp, "ncl_rs_add", [conv, rs, add],
                   [("x", TensorProto.FLOAT, [N, C, L])],
                   [("y", TensorProto.FLOAT, [N, OC, OL])],
                   {"w": w, "roi": roi, "scales": scales, "s": np.float32(0.5)})
    got = run_lowered(p, {"x": x})[1]["y"]
    _check("Conv1d->Resize->Add(scalar) chain", got, base + 0.5, p, {"x": x})

    # Conv1d -> Resize -> Softmax(axis=1)（与 Q4 Softmax 组合）
    sm = helper.make_node("Softmax", ["rs"], ["y"], axis=1)
    p = save_model(tmp, "ncl_rs_softmax", [conv, rs, sm],
                   [("x", TensorProto.FLOAT, [N, C, L])],
                   [("y", TensorProto.FLOAT, [N, OC, OL])],
                   {"w": w, "roi": roi, "scales": scales})
    got = run_lowered(p, {"x": x})[1]["y"]
    e = np.exp(base - base.max(axis=1, keepdims=True))
    ref = e / e.sum(axis=1, keepdims=True)
    _check("Conv1d->Resize->Softmax(a=1) chain", got, ref, p, {"x": x})


# ---------------------------------------------------------------- NCL 负例
def negative_ncl(tmp):
    rng = np.random.default_rng(99)
    N, C, L, OC, K = 1, 5, 6, 6, 3
    x = rng.standard_normal((N, C, L)).astype(np.float32)
    w = rng.standard_normal((OC, C, K)).astype(np.float32)
    pl = (K - 1) // 2
    conv = helper.make_node("Conv", ["x", "w"], ["conv"], kernel_shape=[K],
                            strides=[1], pads=[pl, pl], group=1)
    roi = np.array([], dtype=np.float32)
    scales = np.array([1.0, 1.0, 2.0], dtype=np.float32)

    def mk(tag, nodes, out_shape, inits):
        return save_model(tmp, "neg_%s" % tag, nodes,
                          [("x", TensorProto.FLOAT, [N, C, L])],
                          [("y", TensorProto.FLOAT, out_shape)], inits)

    def rs_node(mode, ctm, nm):
        return helper.make_node("Resize", ["conv", "roi", "scales"], ["y"], mode=mode,
                                coordinate_transformation_mode=ctm, nearest_mode=nm)

    # mode=linear -> fail-closed（importer 接受，lowering 拒绝）
    p = mk("linear", [conv, rs_node("linear", "asymmetric", "floor")], [N, OC, 12],
           {"w": w, "roi": roi, "scales": scales})
    expect_err("NCL Resize mode=linear fail-closed", lambda: run_lowered(p, {"x": x}),
               {"E_LOWERING"})

    # mode=cubic -> fail-closed
    p = mk("cubic", [conv, rs_node("cubic", "asymmetric", "floor")], [N, OC, 12],
           {"w": w, "roi": roi, "scales": scales})
    expect_err("NCL Resize mode=cubic fail-closed", lambda: run_lowered(p, {"x": x}),
               {"E_LOWERING"})

    # ctm=half_pixel -> fail-closed
    p = mk("ctm_half_pixel", [conv, rs_node("nearest", "half_pixel", "floor")], [N, OC, 12],
           {"w": w, "roi": roi, "scales": scales})
    expect_err("NCL Resize ctm=half_pixel fail-closed", lambda: run_lowered(p, {"x": x}),
               {"E_LOWERING"})

    # ctm=align_corners -> fail-closed
    p = mk("ctm_align_corners", [conv, rs_node("nearest", "align_corners", "floor")], [N, OC, 12],
           {"w": w, "roi": roi, "scales": scales})
    expect_err("NCL Resize ctm=align_corners fail-closed", lambda: run_lowered(p, {"x": x}),
               {"E_LOWERING"})

    # nearest_mode=round_prefer_floor（默认）-> fail-closed
    p = mk("nm_round_prefer_floor", [conv, rs_node("nearest", "asymmetric", "round_prefer_floor")],
           [N, OC, 12], {"w": w, "roi": roi, "scales": scales})
    expect_err("NCL Resize nearest_mode=round_prefer_floor fail-closed",
               lambda: run_lowered(p, {"x": x}), {"E_LOWERING"})

    # nearest_mode=round_prefer_ceil -> fail-closed
    p = mk("nm_round_prefer_ceil", [conv, rs_node("nearest", "asymmetric", "round_prefer_ceil")],
           [N, OC, 12], {"w": w, "roi": roi, "scales": scales})
    expect_err("NCL Resize nearest_mode=round_prefer_ceil fail-closed",
               lambda: run_lowered(p, {"x": x}), {"E_LOWERING"})

    # nearest_mode=ceil -> fail-closed
    p = mk("nm_ceil", [conv, rs_node("nearest", "asymmetric", "ceil")], [N, OC, 12],
           {"w": w, "roi": roi, "scales": scales})
    expect_err("NCL Resize nearest_mode=ceil fail-closed", lambda: run_lowered(p, {"x": x}),
               {"E_LOWERING"})

    # N/C changed via scales[0]!=1.0 -> fail-closed（importer 算 out_shape[0]=2!=N=1）
    p = mk("scales0_n", [conv, rs_node("nearest", "asymmetric", "floor")], [2, C, 12],
           {"w": w, "roi": roi, "scales": np.array([2.0, 1.0, 2.0], dtype=np.float32)})
    expect_err("NCL Resize scales[0]!=1 (N changed) fail-closed",
               lambda: run_lowered(p, {"x": x}), {"E_SHAPE_INFER", "E_LOWERING"})

    # N/C changed via scales[1]!=1.0 -> fail-closed（importer 算 out_shape[1]=2*C!=C）
    p = mk("scales1_c", [conv, rs_node("nearest", "asymmetric", "floor")], [N, 2 * C, 12],
           {"w": w, "roi": roi, "scales": np.array([1.0, 2.0, 2.0], dtype=np.float32)})
    expect_err("NCL Resize scales[1]!=1 (C changed) fail-closed",
               lambda: run_lowered(p, {"x": x}), {"E_SHAPE_INFER", "E_LOWERING"})

    # 非 ncl1d 输入：普通 rank-3 NLC 直接喂 Resize -> fail-closed
    # （输出形状与 scales 一致，确保 shape inference 通过，由 ncl1d 检查拒绝）
    N2, L2, C2 = 1, 5, 8
    xn = rng.standard_normal((N2, L2, C2)).astype(np.float32)
    rs = helper.make_node("Resize", ["x", "roi", "scales"], ["y"], mode="nearest",
                          coordinate_transformation_mode="asymmetric", nearest_mode="floor")
    p = save_model(tmp, "neg_ncl_not_ncl1d", [rs],
                   [("x", TensorProto.FLOAT, [N2, L2, C2])],
                   [("y", TensorProto.FLOAT, [N2, L2, 2 * C2])],
                   {"roi": roi, "scales": np.array([1.0, 1.0, 2.0], dtype=np.float32)})
    expect_err("NCL Resize non-ncl1d (plain NLC) input fail-closed",
               lambda: run_lowered(p, {"x": xn}), {"E_LOWERING"})


# ---------------------------------------------------------------- rank-4 回归（hsrc==x 修正）
def rank4_regression(tmp):
    rng = np.random.default_rng(3)
    N, C, H, W = 1, 4, 3, 3
    x = rng.standard_normal((N, C, H, W)).astype(np.float32)
    roi = np.array([], dtype=np.float32)

    def mk(scales, out_shape, tag):
        rs = helper.make_node("Resize", ["x", "roi", "scales"], ["y"], mode="nearest",
                              coordinate_transformation_mode="asymmetric", nearest_mode="floor")
        return save_model(tmp, "r4_%s" % tag, [rs],
                          [("x", TensorProto.FLOAT, [N, C, H, W])],
                          [("y", TensorProto.FLOAT, out_shape)],
                          {"roi": roi, "scales": np.asarray(scales, dtype=np.float32)})

    # 1) 双 identity (OH==H, OW==W)：直拷（hsrc==x）
    p = mk([1, 1, 1, 1], [N, C, H, W], "both_id")
    got = run_lowered(p, {"x": x})[1]["y"]
    _check("rank4 both-identity (straight copy)", got, x, p, {"x": x})

    # 2) vertical identity + horizontal upscale (OH==H, OW!=W)：hsrc==x 修正用例
    p = mk([1, 1, 1, 2.0], [N, C, H, 6], "vid_hup")
    got = run_lowered(p, {"x": x})[1]["y"]
    _check("rank4 vert-id horiz-upscale 2x (FIX)", got,
           ref_resize_nchw(x, 1.0, 2.0, H, 6), p, {"x": x})

    # 3) vertical identity + horizontal downscale (OH==H, OW!=W)：hsrc==x 修正用例
    p = mk([1, 1, 1, 0.5], [N, C, H, 1], "vid_hdn")  # floor(3*0.5)=1
    got = run_lowered(p, {"x": x})[1]["y"]
    _check("rank4 vert-id horiz-downscale 0.5x (FIX)", got,
           ref_resize_nchw(x, 1.0, 0.5, H, 1), p, {"x": x})

    # 4) vertical resize + horizontal identity (OH!=H, OW==W)
    p = mk([1, 1, 2, 1], [N, C, 6, W], "vup_hid")
    got = run_lowered(p, {"x": x})[1]["y"]
    _check("rank4 vert-upscale horiz-identity", got,
           ref_resize_nchw(x, 2.0, 1.0, 6, W), p, {"x": x})

    # 5) 双 resize 2x（既有用例，行为不变）
    p = mk([1, 1, 2, 2], [N, C, 6, 6], "both_2x")
    got = run_lowered(p, {"x": x})[1]["y"]
    _check("rank4 both-2x (existing behavior)", got,
           ref_resize_nchw(x, 2.0, 2.0, 6, 6), p, {"x": x})

    # 6) 双 resize 非整数（horizontal 1.5x, vertical 2x）
    p = mk([1, 1, 2, 1.5], [N, C, 6, 4], "both_mixed")  # floor(3*1.5)=4
    got = run_lowered(p, {"x": x})[1]["y"]
    _check("rank4 both-mixed (vert 2x horiz 1.5x)", got,
           ref_resize_nchw(x, 2.0, 1.5, 6, 4), p, {"x": x})


def main():
    tmp = tempfile.mkdtemp(prefix="test_ncl1d_resize_")
    try:
        print("== NCL 正例：scales 输入 ==")
        positive_ncl_scales(tmp)
        print("== NCL 正例：sizes 输入 ==")
        positive_ncl_sizes(tmp)
        print("== NCL 链式 ==")
        positive_ncl_chains(tmp)
        print("== NCL 负例：fail-closed ==")
        negative_ncl(tmp)
        print("== rank-4 回归（hsrc==x 修正）==")
        rank4_regression(tmp)
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
    print("\n%d passed, %d failed" % (_PASS, _FAIL))
    return 1 if _FAIL else 0


if __name__ == "__main__":
    sys.exit(main())