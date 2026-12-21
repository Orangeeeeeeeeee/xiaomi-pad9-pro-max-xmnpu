#!/usr/bin/env python3
"""Host tests for xmnpu_ops primitives (task-53, kc-asm).

Covers the operators in ``tools/xmnpu_ops.py`` (expanded by
``xmnpu_graph_compiler.compile_graph``/``interpret``):

  reduce_f16          {op,in:[x],out,outer,D,inner,mode=sum|mean|max|min,dtype=f16}
  pad_reflect_f16     {op,in:[x],out,N,H,W,C,pads=[pt,pl,pb,pr]|pt/pl/pb/pr,dtype=f16}
  resize_nearest_f16  {op,in:[x],out,N,H,W,C,OH,OW[,scale_h,scale_w],dtype=f16}
  tile_div_bcast_f16  {op,in:[a],out,len,scalar}   f16(f32(a)*f32(1/scalar))
  tile_exp_f16        {op,in:[x],out,len[,dtype]} f32-internal exp, f16 RNE
  softmax_f16         {op,in:[x],out,rows,cols,cp[,dtype]} f32 internal, f16 RNE
  instance_norm_f16   {op,in:[x,scale?,bias?],out,N,C,H,W[,Cp,epsilon,dtype]}
  lrn_f16             {op,in:[x],out,N,C,H,W,size[,alpha,beta,bias,Cp,dtype]}

For each case we build a small IR, run GC.compile_graph + GC.interpret, and
compare against an independent NumPy reference.  No new ELF is needed: all
cases expand to already verified copy2d/gather/dense_cvt/tile_*/scale_f32
primitives.  No device access in this script (device verification is gated
until lead releases the device; then a --verify mode can be added).

Usage:
  tools/mlvenv/bin/python tools/test_xmnpu_ops_kernels.py [--verbose]
"""
import argparse
import hashlib
import math
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(WS, "tools"))
import xmnpu_graph_compiler as GC
import xmnpu_ops as XOPS


def fnv64(data):
    h = 0xcbf29ce484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001b3) & 0xffffffffffffffff
    return "%016x" % h


def _ir(x, node, out_name="y", extra_inputs=None):
    xr = np.ascontiguousarray(x).astype("<f2")
    inputs = [{"name": "x", "bytes": xr.nbytes, "init": "hex:" + xr.tobytes().hex()}]
    if extra_inputs:
        inputs += extra_inputs
    return {"inputs": inputs, "nodes": [node], "outputs": [out_name]}


def _run(ir):
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    return comp, env


def _primitive_plan_ok(comp):
    allowed = {
        "demo_add_f16_copy.elf", "demo_add_f16_add.elf", "demo_add_f16_sub.elf",
        "demo_add_f16_mul.elf", "demo_add_f16_min.elf", "demo_add_f16_max.elf",
        "demo_add_f32_add.elf", "demo_add_f32_min.elf", "demo_add_f32_max.elf",
        "demo_add_f32_sub.elf", "demo_add_f32_mul.elf",
        "demo_add_f32_copy.elf", "elf30_gatherFloat.elf", "dense_cvt.elf",
        "asm_param.elf", "asm_kernels.elf",
    }
    lines = [l for l in comp["plan"].splitlines() if l.startswith("node ")]
    for l in lines:
        f = l.split()
        elf = f[2]
        if elf not in allowed and not (elf.startswith("elem_") and elf.endswith(".elf")):
            raise AssertionError("unexpected ELF in expanded plan: " + l)
    return len(lines)


def _ord16(bits):
    b = bits.astype(np.int64)
    return np.where(b & 0x8000, 0x8000 - (b & 0x7fff), b)


def _check(name, ir, ref_bytes, verbose, exact=True, max_abs=None,
           max_ulp=None):
    comp, env = _run(ir)
    out_name = ir["outputs"][0]
    got = bytes(env[out_name])[:len(ref_bytes)]
    ulp = None
    if max_ulp is not None:
        g = np.frombuffer(got, dtype="<u2")
        r = np.frombuffer(ref_bytes, dtype="<u2")
        ulp = int(np.max(np.abs(_ord16(g) - _ord16(r))))
        ok = ulp <= max_ulp
    elif exact:
        ok = got == ref_bytes
    else:
        g = np.frombuffer(got, dtype="<f2")
        r = np.frombuffer(ref_bytes, dtype="<f2")
        diff = np.abs(g.astype(np.float32) - r.astype(np.float32))
        if max_abs is None:
            max_abs = 2e-3
        ok = bool(np.all(diff <= max_abs + 1e-6 * np.abs(r.astype(np.float32))))
    nn = _primitive_plan_ok(comp)
    if verbose or not ok:
        print("  %-34s %-8s nodes=%-3d md5=%s fnv=%s%s" % (
            name, "OK" if ok else "FAIL", nn,
            hashlib.md5(got).hexdigest()[:8], fnv64(got),
            "" if ulp is None else " max_ulp=%d" % ulp))
        if not ok:
            g = np.frombuffer(got, dtype="<f2")
            r = np.frombuffer(ref_bytes, dtype="<f2")
            neq = np.flatnonzero(g != r)[:8]
            print("    mismatches:", [(int(i), float(g[i]), float(r[i])) for i in neq])
    return ok, comp, env, got


def _f16(x):
    return np.ascontiguousarray(x).astype("<f2").tobytes()


# ---------------------------------------------------------------------------
# reference implementations
# ---------------------------------------------------------------------------
def ref_reduce(x, mode, outer, D, inner):
    a = x.reshape(outer, D, inner).astype(np.float32)
    if mode == "sum":
        r = a.sum(axis=1, dtype=np.float32)
    elif mode == "mean":
        r = (a.sum(axis=1, dtype=np.float32) / np.float32(D)).astype(np.float32)
    elif mode == "max":
        r = a.max(axis=1)
    elif mode == "min":
        r = a.min(axis=1)
    else:
        raise ValueError(mode)
    return np.ascontiguousarray(r.astype("<f2")).tobytes()


def ref_pad_reflect(x, pads):
    pt, pl, pb, pr = pads
    return np.ascontiguousarray(
        np.pad(x, ((0, 0), (pt, pb), (pl, pr), (0, 0)), mode="reflect").astype("<f2")
    ).tobytes()


def ref_resize_nearest(x, OH, OW, scale_h, scale_w):
    N, H, W, C = x.shape
    ys = np.minimum(H - 1, np.floor(np.arange(OH) / scale_h + 1e-12)).astype(np.int64)
    xs = np.minimum(W - 1, np.floor(np.arange(OW) / scale_w + 1e-12)).astype(np.int64)
    ys = np.clip(ys, 0, H - 1)
    xs = np.clip(xs, 0, W - 1)
    return np.ascontiguousarray(x[:, ys][:, :, xs].astype("<f2")).tobytes()


def ref_div(x, scalar):
    inv = np.float32(1.0) / np.float32(scalar)
    return (x.astype(np.float32) * inv).astype("<f2").tobytes()


def ref_instance_norm(x, C, eps, scale=None, bias=None):
    """NHWC f16 -> f16, two-pass mean/variance per (n,c) in f32."""
    xf = x.astype(np.float32)
    N, H, W, cp = xf.shape
    out = np.zeros_like(xf)
    for n in range(N):
        for c in range(C):
            v = xf[n, ..., c].reshape(-1)
            m = np.float32(np.mean(v, dtype=np.float32))
            d = v - m
            var = np.float32(np.mean(d * d, dtype=np.float32))
            inv = np.float32(1.0 / math.sqrt(float(var) + float(np.float32(eps))))
            out[n, ..., c] = (d * inv).reshape(H, W)
    if scale is not None:
        out *= np.asarray(scale, dtype=np.float32).reshape(1, 1, 1, cp)
    if bias is not None:
        out += np.asarray(bias, dtype=np.float32).reshape(1, 1, 1, cp)
    out[..., C:] = 0.0
    return np.ascontiguousarray(out.astype("<f2")).tobytes()


def ref_lrn(x, C, size, alpha, beta, bias):
    """ONNX LRN across channels on NHWC f16 (f32 arithmetic)."""
    xf = x.astype(np.float32)
    N, H, W, cp = xf.shape
    left = (size - 1) // 2
    right = size - 1 - left
    s = np.zeros((N, H, W, C), dtype=np.float32)
    for k in range(-left, right + 1):
        j0 = max(0, -k)
        i0 = max(0, k)
        cnt = C - abs(k)
        if cnt <= 0:
            continue
        if k == 0:
            s += xf[..., :C] ** 2
        else:
            s[..., j0:j0 + cnt] += xf[..., i0:i0 + cnt] ** 2
    out = np.zeros((N, H, W, cp), dtype=np.float32)
    scale = np.float32(bias) + np.float32(alpha / float(size)) * s
    out[..., :C] = xf[..., :C] * np.power(scale, np.float32(-beta))
    return np.ascontiguousarray(out.astype("<f2")).tobytes()


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------
def test_reduce(verbose):
    rng = np.random.default_rng(20261221)
    cases = []
    for mode in ("sum", "mean", "max", "min"):
        for outer, D, inner in (
            (1, 1, 1), (1, 1, 8), (1, 2, 1), (1, 7, 1), (1, 7, 8),
            (1, 13, 8), (1, 33, 8), (2, 5, 8), (2, 13, 1), (1, 512, 1),
            (1, 513, 8), (1, 1000, 1), (2, 17, 16),
        ):
            name = "reduce_%s_%dx%dx%d" % (mode, outer, D, inner)
            x = (rng.standard_normal((outer, D, inner)) * 5).astype(np.float16)
            if D > 1 and mode in ("sum", "mean"):
                x.reshape(outer, D, inner)[0, 0, 0] = np.float16(-0.0)
                x.reshape(outer, D, inner)[0, -1, -1] = np.float16(0.0)
            nd = {"op": "reduce_f16", "in": ["x"], "out": "y", "mode": mode,
                  "outer": outer, "D": D, "inner": inner, "dtype": "f16"}
            ir = _ir(x, nd)
            rb = ref_reduce(x, mode, outer, D, inner)
            # sum/mean may differ by rounding order; allow <= 1-2 f16 ULP
            cases.append((name, ir, rb, mode, outer * inner))
    ok_all = True
    for name, ir, rb, mode, nout in cases:
        if mode in ("max", "min", "sum"):
            # sum f32 accumulation order differs from pairwise tree; use tol
            exact = (mode in ("max", "min"))
            ok, comp, env, got = _check(name, ir, rb, verbose, exact=exact,
                                        max_abs=0.25 if mode == "sum" else None)
        else:
            ok, comp, env, got = _check(name, ir, rb, verbose, exact=False,
                                        max_abs=0.05)
        ok_all &= ok
    return ok_all


def test_pad_reflect(verbose):
    rng = np.random.default_rng(7)
    shapes = [
        (1, 4, 4, 8, [0, 0, 0, 0]),
        (1, 4, 5, 8, [1, 2, 1, 0]),
        (1, 5, 4, 16, [2, 1, 2, 3]),
        (1, 3, 3, 8, [2, 2, 2, 2]),
        (2, 4, 6, 8, [1, 3, 2, 1]),
        (1, 2, 20, 8, [1, 2, 0, 3]),
        (1, 3, 40, 8, [2, 5, 1, 4]),
        (2, 5, 12, 24, [4, 1, 2, 3]),
        (1, 1, 1, 8, [0, 0, 0, 0]),
    ]
    ok_all = True
    for i, (N, H, W, C, pads) in enumerate(shapes):
        x = rng.integers(-20, 20, size=(N, H, W, C)).astype(np.float16)
        nd = {"op": "pad_reflect_f16", "in": ["x"], "out": "y", "N": N,
              "H": H, "W": W, "C": C, "pads": pads, "dtype": "f16"}
        ir = _ir(x, nd)
        rb = ref_pad_reflect(x, pads)
        ok, _, _, _ = _check("pad_reflect_%d_p%s" % (i, "".join(map(str, pads))),
                             ir, rb, verbose)
        ok_all &= ok
    # pt/pl/pb/pr explicit fields
    x = rng.integers(-5, 5, size=(1, 3, 5, 8)).astype(np.float16)
    ir = _ir(x, {"op": "pad_reflect_f16", "in": ["x"], "out": "y", "N": 1,
                 "H": 3, "W": 5, "C": 8, "pt": 1, "pl": 2, "pb": 1, "pr": 1})
    ok, _, _, _ = _check("pad_reflect_explicit_fields", ir,
                         ref_pad_reflect(x, [1, 2, 1, 1]), verbose)
    ok_all &= ok
    return ok_all


def test_resize_nearest(verbose):
    rng = np.random.default_rng(11)
    cases = [
        (1, 3, 4, 8, 6, 8),    # scale 2
        (1, 4, 5, 8, 2, 3),    # downscale
        (1, 3, 4, 8, 5, 6),    # non-integer scale
        (1, 1, 1, 8, 4, 4),
        (2, 3, 5, 16, 7, 9),
        (1, 2, 40, 8, 5, 71),  # W>32 chunked horizontal
        (1, 7, 20, 8, 14, 33),  # upscale wide rows
        (1, 5, 6, 24, 3, 2),   # both downscale
    ]
    ok_all = True
    for i, (N, H, W, C, OH, OW) in enumerate(cases):
        x = rng.integers(-10, 10, size=(N, H, W, C)).astype(np.float16)
        sh = OH / float(H)
        sw = OW / float(W)
        nd = {"op": "resize_nearest_f16", "in": ["x"], "out": "y", "N": N,
              "H": H, "W": W, "C": C, "OH": OH, "OW": OW,
              "scale_h": sh, "scale_w": sw, "dtype": "f16"}
        ir = _ir(x, nd)
        rb = ref_resize_nearest(x, OH, OW, sh, sw)
        ok, _, _, _ = _check("resize_%d_%dx%d_%dx%d" % (i, H, W, OH, OW),
                             ir, rb, verbose)
        ok_all &= ok
    # omitted scales default to OH/H, OW/W
    x = rng.integers(-10, 10, size=(1, 3, 4, 8)).astype(np.float16)
    ir = _ir(x, {"op": "resize_nearest_f16", "in": ["x"], "out": "y", "N": 1,
                 "H": 3, "W": 4, "C": 8, "OH": 6, "OW": 8})
    ok, _, _, _ = _check("resize_default_scale", ir,
                         ref_resize_nearest(x, 6, 8, 2.0, 2.0), verbose)
    ok_all &= ok
    return ok_all


def test_div(verbose):
    rng = np.random.default_rng(19)
    ok_all = True
    for i, (L, sc) in enumerate([
        (1, 0.1), (7, 3.0), (33, 0.1), (512, 2.0), (513, -4.0),
        (1024, 1.0 / 49.0), (1000, 1e-3), (37, 1e-4),
        (17, 1000.0), (9, -0.5),
    ]):
        x = (rng.standard_normal(L) * 100).astype(np.float16)
        nd = {"op": "tile_div_bcast_f16", "in": ["x"], "out": "y", "len": L,
              "scalar": sc, "dtype": "f16"}
        ir = _ir(x, nd)
        ok, _, _, _ = _check("div_%d_len%d_s%g" % (i, L, sc), ir,
                             ref_div(x, sc), verbose)
        ok_all &= ok
    # special values
    x = np.array([0.0, -0.0, np.inf, -np.inf, np.float16(65504.0),
                  np.float16(-65504.0), np.float16(6e-8), np.float16(1.0)],
                 dtype=np.float16)
    ir = _ir(x, {"op": "tile_div_bcast_f16", "in": ["x"], "out": "y",
                 "len": len(x), "scalar": 0.1})
    ok, _, _, _ = _check("div_specials", ir, ref_div(x, 0.1), verbose)
    ok_all &= ok
    return ok_all


def ref_exp_f16(x):
    xr = np.asarray(x, dtype=np.float16).astype(np.float32)
    return np.exp(xr).astype(np.float16).tobytes()


def ref_softmax_f16(x, rows, cols, cp):
    xr = np.asarray(x, dtype=np.float16).reshape(rows, cp)[:, :cols]
    xf = xr.astype(np.float32)
    m = np.max(xf, axis=1, keepdims=True)
    e = np.exp(xf - m).astype(np.float32)
    s = np.sum(e, axis=1, keepdims=True, dtype=np.float32)
    y = (e / s).astype(np.float16)
    out = np.zeros((rows, cp), dtype=np.float16)
    out[:, :cols] = y
    return out.tobytes()


def test_exp(verbose):
    rng = np.random.default_rng(23)
    ok_all = True
    edge = np.array([-17.0, -16.0, -15.0, -12.0, -8.0, -4.0, -1.5,
                     -0.7, -0.1, -0.0, 0.0, 0.3, 1.0, 2.5, 5.0, 10.0],
                    dtype=np.float16)
    cases = [
        edge,
        np.concatenate([edge, rng.uniform(-15, 10, 37).astype(np.float16)]),
        rng.uniform(-15, 10, 513).astype(np.float16),
        rng.uniform(-15, 10, 1000).astype(np.float16),
    ]
    for i, x in enumerate(cases):
        x = np.ascontiguousarray(x, dtype=np.float16)
        ir = _ir(x, {"op": "tile_exp_f16", "in": ["x"], "out": "y",
                     "len": len(x)})
        ok, _, _, _ = _check("exp_%d_len%d" % (i, len(x)), ir,
                             ref_exp_f16(x), verbose, max_ulp=1)
        ok_all &= ok
    return ok_all


def test_softmax(verbose):
    rng = np.random.default_rng(29)
    ok_all = True
    cases = [
        (2, 4, 8, 1.0),
        (1, 1, 8, 1.0),
        (3, 20, 24, 2.0),
        (1, 1000, 1000, 4.0),
        (500, 2, 8, 1.0),
        (7, 128, 128, 3.0),
        (1, 40, 48, 2.0),
        (4, 33, 40, 2.0),
        (2, 64, 72, 2.0),
    ]
    for i, (R, cols, cp, sc) in enumerate(cases):
        x = (rng.standard_normal((R, cp)) * sc).astype(np.float16)
        ir = _ir(x, {"op": "softmax_f16", "in": ["x"], "out": "y",
                     "rows": R, "cols": cols, "cp": cp})
        ok, _, _, _ = _check("softmax_%d_%dx%d_cp%d" % (i, R, cols, cp),
                             ir, ref_softmax_f16(x, R, cols, cp),
                             verbose, max_ulp=1)
        ok_all &= ok
    return ok_all


def _mkx(rng, N, C, H, W, Cp, loc=0.0, sigma=1.0, pad_sigma=1.0):
    x = np.zeros((N, H, W, Cp), dtype="<f2")
    x[..., :C] = np.asarray(
        rng.normal(loc, sigma, (N, H, W, C)), dtype=np.float32).astype("<f2")
    if Cp > C:
        x[..., C:] = np.asarray(
            rng.normal(0.0, pad_sigma, (N, H, W, Cp - C)),
            dtype=np.float32).astype("<f2")
    return x


def _extra_f16(name, arr):
    a = np.ascontiguousarray(arr).astype("<f2")
    return {"name": name, "bytes": a.nbytes,
            "init": "hex:" + a.tobytes().hex()}


def test_instance_norm(verbose):
    rng = np.random.default_rng(31)
    ok_all = True

    def run_case(name, x, node, ref_bytes, extra=None, max_ulp=1):
        nonlocal ok_all
        ir = _ir(x, node, extra_inputs=extra)
        ok, _, _, _ = _check(name, ir, ref_bytes, verbose, max_ulp=max_ulp)
        ok_all &= ok

    # scale/bias present, C < Cp (padding channels ignored/zeroed)
    x = _mkx(rng, 1, 8, 4, 4, 16)
    sc = rng.uniform(0.5, 1.5, 16).astype(np.float16)
    bi = rng.uniform(-1.0, 1.0, 16).astype(np.float16)
    sc[8:] = 0.0
    bi[8:] = 0.0
    node = {"op": "instance_norm_f16", "in": ["x", "scale", "bias"],
            "out": "y", "N": 1, "C": 8, "H": 4, "W": 4, "Cp": 16,
            "epsilon": 1e-5}
    run_case("IN_n1c8_4x4_scb", x, node,
             ref_instance_norm(x, 8, 1e-5, sc, bi),
             extra=[_extra_f16("scale", sc), _extra_f16("bias", bi)])

    # default scale/bias, N=2 (BUG2 repro), C < Cp
    x = _mkx(rng, 2, 3, 2, 2, 16)
    node = {"op": "instance_norm_f16", "in": ["x"], "out": "y",
            "N": 2, "C": 3, "H": 2, "W": 2, "Cp": 16, "epsilon": 1e-5}
    run_case("IN_n2c3_2x2", x, node, ref_instance_norm(x, 3, 1e-5))

    # N=2 with scale/bias and odd spatial size
    x = _mkx(rng, 2, 12, 3, 5, 16)
    sc = rng.uniform(0.5, 2.0, 16).astype(np.float16)
    bi = rng.uniform(-1.0, 1.0, 16).astype(np.float16)
    sc[12:] = 0.0
    bi[12:] = 0.0
    node = {"op": "instance_norm_f16", "in": ["x", "scale", "bias"],
            "out": "y", "N": 2, "C": 12, "H": 3, "W": 5, "Cp": 16,
            "epsilon": 1e-5}
    run_case("IN_n2c12_3x5_scb", x, node,
             ref_instance_norm(x, 12, 1e-5, sc, bi),
             extra=[_extra_f16("scale", sc), _extra_f16("bias", bi)])

    # sizable offset + two-pass variance
    x = _mkx(rng, 1, 16, 4, 4, 16, loc=100.0, sigma=5.0)
    node = {"op": "instance_norm_f16", "in": ["x"], "out": "y",
            "N": 1, "C": 16, "H": 4, "W": 4, "Cp": 16, "epsilon": 0.1}
    run_case("IN_offset100_eps0.1", x, node,
             ref_instance_norm(x, 16, 0.1), max_ulp=2)

    # large offset: two-pass variance avoids one-pass catastrophic cancellation
    x = _mkx(rng, 1, 16, 8, 8, 16, loc=1024.0, sigma=0.5)
    node = {"op": "instance_norm_f16", "in": ["x"], "out": "y",
            "N": 1, "C": 16, "H": 8, "W": 8, "Cp": 16, "epsilon": 1e-5}
    run_case("IN_offset1024_sigma0.5", x, node,
             ref_instance_norm(x, 16, 1e-5), max_ulp=6)

    # multi-band spatial pass (S > 262144//Cp = 4096), N=2
    x = _mkx(rng, 2, 8, 65, 64, 64)
    node = {"op": "instance_norm_f16", "in": ["x"], "out": "y",
            "N": 2, "C": 8, "H": 65, "W": 64, "Cp": 64, "epsilon": 1e-5}
    run_case("IN_multiband_n2", x, node,
             ref_instance_norm(x, 8, 1e-5), max_ulp=2)
    return ok_all


def test_lrn(verbose):
    rng = np.random.default_rng(37)
    ok_all = True

    def run_case(name, x, node, ref_bytes, max_ulp=1):
        nonlocal ok_all
        ir = _ir(x, node)
        ok, _, _, _ = _check(name, ir, ref_bytes, verbose, max_ulp=max_ulp)
        ok_all &= ok

    # all supported beta values (size 5, C = Cp = 16)
    x = _mkx(rng, 1, 16, 4, 3, 16, loc=1.0, sigma=1.0)
    for beta in (0.5, 0.75, 1.0, 1.5, 2.0):
        node = {"op": "lrn_f16", "in": ["x"], "out": "y", "N": 1, "C": 16,
                "H": 4, "W": 3, "Cp": 16, "size": 5, "alpha": 1e-4,
                "beta": beta, "bias": 1.0}
        run_case("LRN_beta%s" % beta, x, node,
                 ref_lrn(x, 16, 5, 1e-4, beta, 1.0))

    # even size=4 (left=1,right=2), C < Cp padding normalization
    x = _mkx(rng, 1, 8, 3, 4, 16, loc=0.5, sigma=2.0)
    node = {"op": "lrn_f16", "in": ["x"], "out": "y", "N": 1, "C": 8,
            "H": 3, "W": 4, "Cp": 16, "size": 4, "alpha": 1e-4,
            "beta": 0.75, "bias": 1.0}
    run_case("LRN_size4_C8", x, node,
             ref_lrn(x, 8, 4, 1e-4, 0.75, 1.0))

    # odd size=7, beta=2, bias != 1, alpha/size scaling
    x = _mkx(rng, 1, 12, 2, 3, 16, loc=0.3, sigma=1.2)
    node = {"op": "lrn_f16", "in": ["x"], "out": "y", "N": 1, "C": 12,
            "H": 2, "W": 3, "Cp": 16, "size": 7, "alpha": 2e-3,
            "beta": 2.0, "bias": 2.0}
    run_case("LRN_size7_beta2", x, node,
             ref_lrn(x, 12, 7, 2e-3, 2.0, 2.0))

    # extreme values, size=3, beta=1.5
    x = np.zeros((1, 2, 2, 8), dtype="<f2")
    x[:] = np.asarray([[-100.0, 0.0, 100.0, 500.0, 0, 0, 0, 0]],
                      dtype=np.float32).astype("<f2")
    node = {"op": "lrn_f16", "in": ["x"], "out": "y", "N": 1, "C": 4,
            "H": 2, "W": 2, "Cp": 8, "size": 3, "alpha": 1e-3,
            "beta": 1.5, "bias": 1.0}
    run_case("LRN_extreme_s3_b1.5", x, node,
             ref_lrn(x, 4, 3, 1e-3, 1.5, 1.0))

    # alpha == 0 constant path
    node = {"op": "lrn_f16", "in": ["x"], "out": "y", "N": 1, "C": 4,
            "H": 2, "W": 2, "Cp": 8, "size": 3, "alpha": 0.0,
            "beta": 0.75, "bias": 1.0}
    run_case("LRN_alpha0", x, node, ref_lrn(x, 4, 3, 0.0, 0.75, 1.0))

    # multi-band N=2: total=2*129*32=8256 > B=4096 (Cp=64)
    x = _mkx(rng, 2, 20, 129, 32, 64, loc=0.2, sigma=1.0)
    node = {"op": "lrn_f16", "in": ["x"], "out": "y", "N": 2, "C": 20,
            "H": 129, "W": 32, "Cp": 64, "size": 5, "alpha": 1e-4,
            "beta": 0.75, "bias": 1.0}
    run_case("LRN_multiband_n2", x, node,
             ref_lrn(x, 20, 5, 1e-4, 0.75, 1.0), max_ulp=2)

    # size=1 center-only, large C=32 (full Cp), bias != 1
    x = _mkx(rng, 1, 32, 3, 5, 32, loc=-0.5, sigma=1.5)
    node = {"op": "lrn_f16", "in": ["x"], "out": "y", "N": 1, "C": 32,
            "H": 3, "W": 5, "Cp": 32, "size": 1, "alpha": 2e-4,
            "beta": 1.0, "bias": 2.0}
    run_case("LRN_size1_C32_bias2", x, node,
             ref_lrn(x, 32, 1, 2e-4, 1.0, 2.0))

    # large C=32 with C < Cp padding, beta=0.5, bias=0.5
    x = _mkx(rng, 1, 32, 4, 4, 64, loc=0.2, sigma=2.0)
    node = {"op": "lrn_f16", "in": ["x"], "out": "y", "N": 1, "C": 32,
            "H": 4, "W": 4, "Cp": 64, "size": 5, "alpha": 1e-4,
            "beta": 0.5, "bias": 0.5}
    run_case("LRN_C32_Cp64_beta0.5", x, node,
             ref_lrn(x, 32, 5, 1e-4, 0.5, 0.5))

    # N=2, even size=6, beta=1.0, bias=1.0
    x = _mkx(rng, 2, 16, 3, 4, 16, loc=0.1, sigma=1.0)
    node = {"op": "lrn_f16", "in": ["x"], "out": "y", "N": 2, "C": 16,
            "H": 3, "W": 4, "Cp": 16, "size": 6, "alpha": 1e-4,
            "beta": 1.0, "bias": 1.0}
    run_case("LRN_N2_size6", x, node,
             ref_lrn(x, 16, 6, 1e-4, 1.0, 1.0))
    return ok_all


def test_rejections():
    rng = np.random.default_rng(3)
    x = rng.integers(-3, 3, size=(1, 4, 4, 8)).astype(np.float16)
    bad = [
        ({"op": "tile_div_bcast_f16", "in": ["x"], "out": "y", "len": 4,
          "scalar": 0.0}, "scalar must be finite"),
        ({"op": "tile_div_bcast_f16", "in": ["x"], "out": "y", "len": 4,
          "scalar": float("inf")}, "scalar must be finite"),
        ({"op": "tile_div_bcast_f16", "in": ["x"], "out": "y", "len": 4},
         "missing scalar"),
        ({"op": "reduce_f16", "in": ["x"], "out": "y", "mode": "prod",
          "outer": 1, "D": 4, "inner": 1}, "mode must be"),
        ({"op": "reduce_f16", "in": ["x"], "out": "y", "mode": "mean",
          "outer": 1, "D": 4, "inner": 4}, "multiple of 8"),
        ({"op": "pad_reflect_f16", "in": ["x"], "out": "y", "N": 1, "H": 4,
          "W": 4, "C": 8, "pads": [4, 0, 0, 0]}, "pad must be < dim"),
        ({"op": "pad_reflect_f16", "in": ["x"], "out": "y", "N": 1, "H": 4,
          "W": 4, "C": 8, "pads": [0, -1, 0, 0]}, "must be >= 0"),
        ({"op": "pad_reflect_f16", "in": ["x"], "out": "y", "N": 1, "H": 4,
          "W": 4, "C": 12, "pads": [1, 0, 0, 0]}, "multiple of 8"),
        ({"op": "resize_nearest_f16", "in": ["x"], "out": "y", "N": 1,
          "H": 4, "W": 4, "C": 8, "OH": 2, "OW": 2, "coord": "half_pixel"},
         "asymmetric"),
        ({"op": "resize_nearest_f16", "in": ["x"], "out": "y", "N": 1,
          "H": 4, "W": 4, "C": 8, "OH": 2, "OW": 2, "mode": "linear"},
         "nearest/floor"),
        ({"op": "softmax_f16", "in": ["x"], "out": "y", "rows": 1,
          "cols": 4, "cp": 12}, "multiple of 8"),
        ({"op": "softmax_f16", "in": ["x"], "out": "y", "rows": 1,
          "cols": 12, "cp": 8}, "cols=12 > cp=8"),
        ({"op": "softmax_f16", "in": ["x"], "out": "y", "rows": 60001,
          "cols": 4, "cp": 8}, "rows=60001 > 60000"),
        ({"op": "tile_exp_f16", "in": ["x"], "out": "y", "len": 0},
         "must be >= 1"),
        ({"op": "instance_norm_f16", "in": ["x"], "out": "y", "N": 1,
          "C": 8, "H": 4, "W": 4, "Cp": 8, "epsilon": 0.0},
         "epsilon=0.0 must be finite and > 0"),
        ({"op": "instance_norm_f16", "in": ["x"], "out": "y", "N": 1,
          "C": 8, "H": 4, "W": 4, "Cp": 12}, "must be a multiple of 8"),
        ({"op": "instance_norm_f16", "in": ["x"], "out": "y", "N": 1,
          "C": 8, "H": 4, "W": 4, "Cp": 4}, "Cp=4 < C=8"),
        ({"op": "lrn_f16", "in": ["x"], "out": "y", "N": 1, "C": 8,
          "H": 4, "W": 4, "Cp": 8, "size": 0}, "must be >= 1"),
        ({"op": "lrn_f16", "in": ["x"], "out": "y", "N": 1, "C": 8,
          "H": 4, "W": 4, "Cp": 8, "size": 3, "beta": 0.8},
         "beta=0.8 unsupported"),
        ({"op": "lrn_f16", "in": ["x"], "out": "y", "N": 1, "C": 8,
          "H": 4, "W": 4, "Cp": 8, "size": 3, "alpha": -1e-4},
         "alpha=-0.0001 must be finite and >= 0"),
        ({"op": "lrn_f16", "in": ["x"], "out": "y", "N": 1, "C": 8,
          "H": 4, "W": 4, "Cp": 8, "size": 3, "bias": 0.0},
         "bias=0.0 must be finite and > 0"),
    ]
    for nd, needle in bad:
        ir = _ir(x, nd)
        try:
            GC.compile_graph(ir)
        except SystemExit as e:
            if needle not in str(e):
                raise AssertionError("diagnostic %r missing %r" % (str(e), needle))
        else:
            raise AssertionError("case not rejected: %r" % (nd,))
    # dtype != f16 rejected
    try:
        GC.compile_graph(_ir(x, {"op": "reduce_f16", "in": ["x"], "out": "y",
                                 "mode": "mean", "outer": 1, "D": 4,
                                 "inner": 8, "dtype": "f32"}))
    except SystemExit as e:
        if "only dtype=f16" not in str(e):
            raise AssertionError("unexpected dtype diagnostic: " + str(e))
    else:
        raise AssertionError("f32 dtype not rejected")
    print("  rejection diagnostics: OK (%d cases)" % (len(bad) + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", "-v", action="store_true")
    args = ap.parse_args()
    results = {}
    for nm, fn in (("reduce_f16", test_reduce),
                   ("pad_reflect_f16", test_pad_reflect),
                   ("resize_nearest_f16", test_resize_nearest),
                   ("tile_div_bcast_f16", test_div),
                   ("tile_exp_f16", test_exp),
                   ("softmax_f16", test_softmax),
                   ("instance_norm_f16", test_instance_norm),
                   ("lrn_f16", test_lrn)):
        print("[%s]" % nm)
        results[nm] = bool(fn(args.verbose))
        print("  => %s" % ("PASS" if results[nm] else "FAIL"))
    print("[rejections]")
    test_rejections()
    ok = all(results.values())
    print("xmnpu_ops tests: %d/%d operator groups PASS" % (
        sum(results.values()), len(results)))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
