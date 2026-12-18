"""FSR4 v07 i8 (Balanced, 1080p HLSL) -> TOSA 1.1-draft MLIR lowering for the
Arm model-converter / VGF / Mali (and Lavapipe emulation) path.

Semantics follow the HLSL model in
  internal/shaders/fsr4_model_v07_i8_balanced/passes_*.hlsl
as documented in tools/fsr4/model.json and notes/fsr4-frontend.md.

State tensors between quantization points are plain int8 NHWC tensors whose
integer values are the quantized values (zero point 0) of the corresponding
intermediate tensor; scale bookkeeping stays in Python (read from model.json).

Inside each conv/quantize point a fixed point representation with K fractional
bits (chosen per layer from a worst-case magnitude bound so that the i32
accumulator / fixed-point values can never overflow i32) is used:
  t = round(acc * (in_scale*w_scale/out_scale) * 2^K)      (rescale i32->i32)
  t += round(bias/out_scale * 2^K)                          (i32 broadcast add)
  t += round(residual_int * res_scale/out_scale * 2^K)      (rescale i8->i32)
  out = round(t / 2^K) saturate int8                        (rescale i32->i8)
This is mathematically the HLSL formula with one extra rounding at 2^-K per
term (double rounding), K is typically 16..23 so the extra error is tiny.

Special cases:
  * pass 0 (fp16 prepass): f32 conv2d + f32 mul(rcpScale) + cast f32->i8
    (matches HLSL round((acc_fp32 + bias_fp16) * rcp) clamp int8).
  * pass 13 (last CT2D): fixed point K up to 23, then cast i32->f32,
    mul 2^-K, cast f32->f16.
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tosa_mlir import Graph, tensor_ty, _lit, mult_shift  # noqa: E402

FDIR = HERE
_DT_ALIASES = {"int8": "i8", "float16": "f16", "int32": "i32", "float32": "f32",
               "uint8": "ui8"}


def norm_dt(d):
    return _DT_ALIASES.get(d, d)


def _nested_lit(arr, dtype):
    arr = np.asarray(arr)

    def rec(a):
        if a.ndim == 1:
            return "[" + ", ".join(_lit(v, dtype) for v in a) + "]"
        return "[" + ", ".join(rec(x) for x in a) + "]"

    if arr.size == 1:
        return f"dense<{_lit(arr.reshape(-1)[0], dtype)}>"
    flat = arr.reshape(-1)
    if np.all(flat == flat[0]):
        return f"dense<{_lit(flat[0], dtype)}>"
    return "dense<" + rec(arr) + ">"


class Lowerer:
    def __init__(self, model_path=None, weights_dir=None, verbose=False):
        self.dir = weights_dir or FDIR
        self.M = json.load(open(model_path or os.path.join(self.dir, "model.json")))
        self.verbose = verbose
        self.stats = []
        self._wcache = {}

    # ------------------------------------------------------------------ utils
    def const_arr(self, g, arr, dtype, hint="c"):
        arr = np.asarray(arr)
        if dtype == "i8":
            arr = arr.astype(np.int8)
        elif dtype == "i32":
            arr = arr.astype(np.int32)
        elif dtype == "f32":
            arr = arr.astype(np.float32)
        v = g.tmp(hint)
        ty = tensor_ty(dtype, arr.shape)
        g.lines.append(
            f'    {v} = "tosa.const"() <{{values = {_nested_lit(arr, dtype)} : {ty}}}> : () -> {ty}'
        )
        return v, dtype, tuple(arr.shape)

    def _read(self, rel):
        if rel in self._wcache:
            return self._wcache[rel]
        p = os.path.join(self.dir, rel)
        b = open(p, "rb").read()
        self._wcache[rel] = b
        return b

    def load_w(self, l, kind="conv"):
        """Return int8 weights in TOSA layout [CO, KH, KW, CI]."""
        CO = l["out_channels"]
        KH, KW = l["kernel"]
        if kind == "ct2d":
            CI = l["in_channels"]
            raw = np.frombuffer(self._read(l["weights"]["raw_file"]), dtype=np.int8)
            assert raw.size == KH * KW * CO * CI, (raw.size, KH, KW, CO, CI)
            w = raw.reshape((KH, KW, CO, CI)).transpose(2, 0, 1, 3)
        else:
            if l["op"] == "grouped_partial_conv":
                CI = int(l["input_channels_convolved"]) // int(l.get("groups", 1))
            else:
                CI = int(l.get("in_channels_storage", l["in_channels"]))
            raw = np.frombuffer(self._read(l["weights"]["raw_file"]), dtype=np.int8)
            assert raw.size == CO * KH * KW * CI, (
                l["weights"]["raw_file"], raw.size, CO, KH, KW, CI)
            w = raw.reshape((CO, KH, KW, CI))
        return np.ascontiguousarray(w)

    def load_bias(self, l):
        CO = l["out_channels"]
        raw = np.frombuffer(self._read(l["bias"]["raw_file"]), dtype=np.float16)
        assert raw.size == CO, (l["bias"]["raw_file"], raw.size, CO)
        return raw.astype(np.float32).astype(np.float64)

    def load_w_f16(self, l):
        CO = l["out_channels"]
        KH, KW = l["kernel"]
        CI = int(l.get("in_channels_storage", l["in_channels"]))
        raw = np.frombuffer(self._read(l["weights"]["raw_file"]), dtype=np.float16)
        assert raw.size == CO * KH * KW * CI, (raw.size, CO, KH, KW, CI)
        return raw.reshape((CO, KH, KW, CI)).astype(np.float32)

    # --------------------------------------------------------------- emitters
    def slice_ch(self, g, x, c0, clen, hint="sli"):
        N, H, W, C = x[2]
        assert 0 <= c0 and c0 + clen <= C, (c0, clen, C)
        st = g.const_shape([0, 0, 0, c0])
        sz = g.const_shape([N, H, W, clen])
        v = g.tmp(hint)
        out_shape = (N, H, W, clen)
        g.lines.append(
            f'    {v} = "tosa.slice"({x[0]}, {st}, {sz}) : '
            f'({tensor_ty(x[1], x[2])}, !tosa.shape<4>, !tosa.shape<4>) -> {tensor_ty(x[1], out_shape)}'
        )
        return v, x[1], out_shape

    def mul_f32(self, g, a, b, hint="mul"):
        sh = self.const_arr(g, np.zeros(1, np.int8), "i8", hint + "_sh")
        shape = tuple(np.broadcast_shapes(a[2], b[2]))
        return g.op("tosa.mul", [a, b, sh], "f32", shape, hint=hint)

    # ------------------------------------------------------------- scale utils
    @staticmethod
    def _grouped(CO, gs):
        gs = list(gs)
        n = len(gs)
        assert CO % n == 0, (CO, gs)
        per = CO // n
        arr = np.empty(CO, dtype=np.float64)
        for i, s in enumerate(gs):
            arr[i * per:(i + 1) * per] = float(s)
        return arr

    def out_scales(self, l):
        CO = l["out_channels"]
        if l.get("out_scale") is not None:
            return np.full(CO, float(l["out_scale"]))
        assert l.get("out_scale_grouped") is not None, l
        return self._grouped(CO, l["out_scale_grouped"])

    def residual_scales(self, r, CO):
        arr = np.full(CO, np.nan)
        for cr in r["channel_ranges"]:
            c0, c1 = cr["channels"]
            arr[c0:c1] = float(cr["scale"])
        assert not np.isnan(arr).any(), r.get("channel_ranges")
        return arr

    # ------------------------------------------------------------ fixed point
    def quant_conv(self, g, x, w, bias, in_scale, w_scale, out_scales,
                   pad=(0, 0, 0, 0), stride=(1, 1), relu=False,
                   residuals=(), skip=None, tag="", conv="conv2d", out_fp16=False):
        """Emit one quantized conv / conv_transpose layer.

        x: (var, 'i8', (N,H,W,CI)); w: int8 numpy [CO,KH,KW,CI] (TOSA layout);
        bias: float64 [CO] (exact fp16 values); in_scale scalar;
        out_scales: float64 [CO] (or scalar); residuals: [(var_i8, scales[CO])];
        skip: (var_i8, scales[CO]) at output resolution.
        Returns (var, dtype, shape)."""
        N, H, W, CI = x[2]
        CO, KH, KW, _ = w.shape
        assert w.dtype == np.int8
        if conv == "conv2d":
            pt, pb, pl, pr = pad
            sy, sx = stride
            OH = (H + pt + pb - KH) // sy + 1
            OW = (W + pl + pr - KW) // sx + 1
        else:
            sy, sx = stride
            OH = (H - 1) * sy + KH
            OW = (W - 1) * sx + KW
        out_scales = np.broadcast_to(np.asarray(out_scales, dtype=np.float64), (CO,)).copy()
        if out_fp16:
            out_scales = np.ones(CO, dtype=np.float64)
        assert out_scales.shape == (CO,) and (out_scales > 0).all()
        bias = np.asarray(bias, dtype=np.float64)
        assert bias.shape == (CO,), (bias.shape, CO)
        out_shape = (N, OH, OW, CO)

        # worst-case magnitude bound B of the pre-quantization value (in output-LSB units)
        y_conv = 127.0 * float(np.abs(w.astype(np.int64)).sum()) * in_scale * w_scale / out_scales.min()
        y_bias = float(np.abs(bias).max()) / out_scales.min()
        y_res = 0.0
        for rv, rsc in residuals:
            assert rv[2] == out_shape, (tag, rv[2], out_shape)
            y_res += 128.0 * float(np.asarray(rsc).max()) / out_scales.min()
        if skip is not None:
            assert skip[0][2] == out_shape, (tag, skip[0][2], out_shape)
            y_res += 128.0 * float(np.asarray(skip[1]).max()) / out_scales.min()
        B = y_conv + y_bias + y_res
        K = int(math.floor(math.log2((1 << 30) / max(B, 1e-12))))
        K = max(8, min(K, 24))
        self.stats.append(dict(tag=tag, K=K, B=B, y_conv=y_conv, y_bias=y_bias, y_res=y_res,
                               shape=out_shape))

        # conv2d with zero i32 bias (bias added in fixed point below)
        wv = self.const_arr(g, w, "i8", tag + "_w")
        b0 = self.const_arr(g, np.zeros(CO, np.int32), "i32", tag + "_b0")
        if conv == "conv2d":
            acc = g.conv2d(x, wv, b0, pad=pad, stride=stride)
        else:
            acc = g.transpose_conv2d(x, wv, b0, out_pad=(0, 0, 0, 0), stride=stride)

        # rescale acc -> fixed point i32 (per output channel)
        S = (in_scale * w_scale / out_scales) * float(1 << K)
        t = g.rescale(acc, S.tolist(), input_zp=0, output_zp=0, out_dtype="i32",
                      per_channel=True)

        # bias in fixed point
        bf = np.rint(bias / out_scales * float(1 << K)).astype(np.int64)
        lim = (1 << 31) - 1
        assert bf.max() <= lim and bf.min() >= -lim, (tag, "bias fixed overflow", bf.min(), bf.max())
        if np.any(bf != 0):
            bv = self.const_arr(g, bf.astype(np.int32).reshape(1, 1, 1, CO), "i32", tag + "_bf")
            t = g.add(t, bv)

        # residual / skip terms in fixed point
        terms = list(residuals)
        if skip is not None:
            terms.append(skip)
        for j, (rv, rsc) in enumerate(terms):
            c = (np.asarray(rsc, dtype=np.float64) / out_scales) * float(1 << K)
            r = g.rescale(rv, c.tolist(), input_zp=0, output_zp=0, out_dtype="i32",
                          per_channel=True)
            t = g.add(t, r)

        # activation
        if relu:
            z = self.const_arr(g, np.zeros((1, 1, 1, 1), np.int32), "i32", tag + "_z")
            t = g.maximum(t, z)

        if out_fp16:
            f = g.cast(t, "f32")
            sc = self.const_arr(g, np.array([2.0 ** (-K)], dtype=np.float32).reshape(1, 1, 1, 1),
                                "f32", tag + "_ds")
            f = self.mul_f32(g, f, sc, hint=tag + "_dsm")
            out = g.cast(f, "f16")
        else:
            out = g.rescale(t, 2.0 ** (-K), input_zp=0, output_zp=0, out_dtype="i8",
                            per_channel=False)
        return out

    def _conv_from_meta(self, g, x, l, residuals=(), skip=None, tag="", out_fp16=False):
        if l["op"] == "conv2d_transpose":
            w = self.load_w(l, kind="ct2d")
            stride = tuple(int(s) for s in l["stride"])
            out_scales = np.ones(l["out_channels"]) if out_fp16 else self.out_scales(l)
            return self.quant_conv(
                g, x, w, self.load_bias(l), float(l["in_scale"]),
                float(l["weights"]["scale"]), out_scales, pad=(0, 0, 0, 0),
                stride=stride, relu=l.get("fused_activation") == "relu",
                residuals=residuals, skip=skip, tag=tag, conv="transpose",
                out_fp16=out_fp16)
        w = self.load_w(l, kind="conv")
        ph, pw = [int(v) for v in l["padding"]]
        stride = tuple(int(s) for s in l["stride"])
        relu = l.get("fused_activation") == "relu"
        return self.quant_conv(
            g, x, w, self.load_bias(l), float(l["in_scale"]),
            float(l["weights"]["scale"]), self.out_scales(l),
            pad=(ph, ph, pw, pw), stride=stride, relu=relu,
            residuals=residuals, skip=skip, tag=tag, conv="conv2d")

    # ----------------------------------------------------------- p0 (fp16 in)
    def run_p0(self, g, x, l, tag="p0"):
        N, H, W, C = x[2]
        assert x[1] == "f16" and C == 8
        xf = g.cast(x, "f32")
        w = self.load_w_f16(l)
        CO, KH, KW, CI = w.shape
        assert (KH, KW, CO) == (2, 2, 16), w.shape
        b = self.load_bias(l).astype(np.float32)
        wv = self.const_arr(g, w, "f32", "p0w")
        bv = self.const_arr(g, b, "f32", "p0b")
        z = self.const_arr(g, np.zeros(1, np.float32), "f32", "p0z")
        OH, OW = H // 2, W // 2
        props = dict(pad="array<i64: 0, 0, 0, 0>", stride="array<i64: 2, 2>",
                     dilation="array<i64: 1, 1>", acc_type="f32")
        acc = g.op("tosa.conv2d", [xf, wv, bv, z, z], "f32", (N, OH, OW, CO), props)
        rcp = np.float32(1.0) / np.float32(float(l["out_scale"]))
        rc = self.const_arr(g, np.array([rcp], np.float32).reshape(1, 1, 1, 1), "f32", "p0rcp")
        y = self.mul_f32(g, acc, rc, hint="p0r")
        out = g.cast(y, "i8")
        self.stats.append(dict(tag=tag, K=None, B=None, shape=(N, OH, OW, CO), rcp=float(rcp)))
        return out

    # -------------------------------------------------------- partial conv
    def partial_conv(self, g, x, l, tag="pL0"):
        KH, KW = [int(v) for v in l["kernel"]]
        ph, pw = [int(v) for v in l["padding"]]
        CO = int(l["out_channels"])
        groups = int(l.get("groups", 1))
        CH = int(l.get("group_channels", 16))
        assert CO == groups * CH, (CO, groups, CH)
        w = self.load_w(l, kind="conv")  # (CO, KH, KW, CH)
        bias = self.load_bias(l)
        q0 = float(l["in_scale_grouped"][0])
        q1 = float(l["out_scale"])
        w_scale = float(l["weights"]["scale"])
        parts = []
        for gi in range(groups):
            xs = self.slice_ch(g, x, gi * CH, CH, hint=f"{tag}_in{gi}")
            ws = w[gi * CH:(gi + 1) * CH]
            bs = bias[gi * CH:(gi + 1) * CH]
            p = self.quant_conv(g, xs, ws, bs, q0, w_scale, np.full(CH, q1),
                                pad=(ph, ph, pw, pw), stride=(1, 1),
                                tag=f"{tag}_g{gi}", conv="conv2d")
            parts.append(p)
        y_part = parts[0] if len(parts) == 1 else g.concat(parts, axis=3)
        y_copy = self.slice_ch(g, x, CO, x[2][3] - CO, hint=f"{tag}_cp")
        out = g.concat([y_part, y_copy], axis=3)
        return out

    # ----------------------------------------------------------- pass builder
    def build_pass(self, g, k, inputs):
        p = self.M["passes"][k]
        op = p["op"]
        layers = p["layers"]
        x0 = inputs[0]
        if op == "conv2d_k2s2b_fp16":
            out = self.run_p0(g, x0, layers[0], tag=f"p{k}")
        elif op == "conv2d_k2s2b_quantized_output":
            out = self._conv_from_meta(g, x0, layers[0], tag=f"p{k}L0")
        elif op == "convnext_block":
            x = x0
            for i, l in enumerate(layers):
                res = []
                if l.get("residual"):
                    res = [(x0, self.residual_scales(l["residual"], l["out_channels"]))]
                x = self._conv_from_meta(g, x, l, residuals=res, tag=f"p{k}L{i}")
            out = x
        elif op in ("fasternet_block", "fasternet_block_ct2d_add"):
            x = self.partial_conv(g, x0, layers[0], tag=f"p{k}L0")
            for i in (1, 2):
                l = layers[i]
                res = []
                if l.get("residual"):
                    res = [(x0, self.residual_scales(l["residual"], l["out_channels"]))]
                x = self._conv_from_meta(g, x, l, residuals=res, tag=f"p{k}L{i}")
            if op == "fasternet_block":
                out = x
            else:
                l = layers[3]
                skip = inputs[1]
                sk_scales = np.full(int(l["out_channels"]), float(l["skip_add"]["scale"]))
                out = self._conv_from_meta(g, x, l, skip=(skip, sk_scales), tag=f"p{k}L3")
        elif op == "convnext_block_ct2d":
            x = x0
            for i in (0, 1, 2):
                l = layers[i]
                res = []
                if l.get("residual"):
                    res = [(x0, self.residual_scales(l["residual"], l["out_channels"]))]
                x = self._conv_from_meta(g, x, l, residuals=res, tag=f"p{k}L{i}")
            l = layers[3]
            out = self._conv_from_meta(g, x, l, tag=f"p{k}L3", out_fp16=True)
        else:
            raise ValueError("unsupported pass op: " + op)
        # sanity on output metadata (channel count / dtype)
        exp_c = int(p["output"]["logical_whc"][2])
        exp_dt = norm_dt(p["output"]["dtype"])
        assert out[2][-1] == exp_c, (k, out[2], exp_c)
        assert out[1] == exp_dt, (k, out[1], exp_dt)
        return out

    def input_shapes(self, k, H0=None, W0=None):
        """Input tensor shapes for pass k (H0,W0 = network input size; None = native 1080p)."""
        p = self.M["passes"][k]
        H0 = 1080 if H0 is None else H0
        W0 = 1920 if W0 is None else W0
        shapes = []
        for i in p["inputs"]:
            Wm, Hm, C = i["logical_whc"]
            if i["dtype"] == "float16":
                C = int(p["layers"][0].get("in_channels_storage", C))
            Hk = int(Hm) * H0 // 1080
            Wk = int(Wm) * W0 // 1920
            shapes.append((1, Hk, Wk, int(C)))
        return shapes

    # ------------------------------------------------------------ entrypoints
    def make_pass_graph(self, k, H0=None, W0=None):
        """Build a standalone graph for pass k (H0,W0 = network input size)."""
        p = self.M["passes"][k]
        shapes = self.input_shapes(k, H0, W0)
        args = []
        for i, shp in zip(p["inputs"], shapes):
            dt = norm_dt(i["dtype"])
            args.append(((("input" if i["role"] == "input" else i["role"])), dt, shp))
        g = Graph(args)
        ins = [g.call(nm) for nm, _, _ in args]
        out = self.build_pass(g, k, ins)
        return g.text(out), [(a[0], a[1], a[2]) for a in args], (out[1], out[2])

    def make_model_graph(self, H0=1080, W0=1920):
        """Full 14-pass chained graph.  Returns (mlir, out_dtype, out_shape)."""
        g = Graph([("NHWC_inputs", "f16", (1, H0, W0, 8))])
        x = g.call("NHWC_inputs")
        outs = []
        for k in range(len(self.M["passes"])):
            if k == 0:
                ins = [x]
            elif k == 9:
                ins = [outs[8], outs[5]]
            elif k == 11:
                ins = [outs[10], outs[2]]
            else:
                ins = [outs[k - 1]]
            outs.append(self.build_pass(g, k, ins))
        return g.text(outs[-1]), outs[-1][1], outs[-1][2]


# --------------------------------------------------------------------- model I/O
def input_storage_from_ref(x7):
    """(H,W,7) fp16 or float -> (1,H,W,8) fp16 storage tensor with channel 7 = 0."""
    H, W, C = x7.shape
    assert C == 7, x7.shape
    arr = np.zeros((1, H, W, 8), dtype=np.float16)
    arr[0, :, :, :7] = np.asarray(x7, dtype=np.float16)
    return arr


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--pass", dest="idx", type=int, default=None)
    ap.add_argument("--h", type=int, default=40)
    ap.add_argument("--w", type=int, default=64)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    L = Lowerer()
    if a.idx is None:
        mlir, dt, shp = L.make_model_graph(H0=a.h, W0=a.w)
        print(f"model graph: {dt} {shp}, mlir {len(mlir)} bytes, {mlir.count(chr(10))} lines")
    else:
        mlir, ins, out = L.make_pass_graph(a.idx, H0=a.h, W0=a.w)
        print(f"pass {a.idx}: inputs {ins} -> {out}, mlir {len(mlir)} bytes")
    for s in L.stats:
        print("  ", s)
    if a.out:
        open(a.out, "w").write(mlir)
