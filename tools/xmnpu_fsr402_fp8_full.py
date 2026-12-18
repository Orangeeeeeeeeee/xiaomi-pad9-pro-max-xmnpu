#!/usr/bin/env python3
"""FSR4.0.2 fp8_no_scale 模型 → xmnpu GC 图 (64x40 严格链本地原型, task-30).

策略 (见 notes/xmnpu-fp8-model.md):
  * 权重: E4M3FN 解码值全部无损转 f16; bias 保持 f32 (hex buffer, tiled to N).
  * 激活: 每个 op 后 f32 结果用 fp8_quant 内核 (Fp8QuantF32Kernel) 编码为
    E4M3FN code, 再用 fp8_dequant 解码为 f16 网格值供下一层消费.
  * 3x3 dense/partial conv: pad1 + 9 个偏移 tap (copy2d) + 每个 tap 一个
    单相位 f16 exactconv (1x1) + tile_add_f32 顺序求和 + bias elem + quant.
  * 1x1 conv: 单相位 f16 exactconv.
  * 2x2 stride2 conv / CT2D: exactconv phases=4 或 phases=1 (OC=4*cout) +
    copy2d phase scatter + bias/skip/quant.
  * 仅使用 GC 已有节点 + 新增 fp8_quant/fp8_dequant 两节点 (最小 hunk).
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "fsr4"))

import xmnpu_graph_compiler as GC
import xmnpu_exactconv_ops as EO
import xmnpu_fp8_quant as FQ
import fsr4_ref_fp8 as RF
import parse_hlsl_fp8 as P

EXACT_ELF = "exactconv_fp8.elf"
FP8_ELF = "fp8_quant.elf"
TILE = 512


class G:
    """GC IR builder with unique names + hex inputs."""

    def __init__(self):
        self.nodes = []
        self.inputs = []
        self.specs = {}
        self.k = 0
        self.used = set()

    def name(self, pfx):
        self.k += 1
        return "%s_%d" % (pfx, self.k)

    def hex_in(self, name, arr, dtype):
        arr = np.ascontiguousarray(arr)
        raw = arr.astype(dtype, copy=False).tobytes()
        if name in self.used:
            raise RuntimeError("duplicate buffer %r" % name)
        self.used.add(name)
        self.inputs.append({"name": name, "bytes": len(raw),
                            "init": "hex:" + raw.hex()})
        return name

    def node(self, nd):
        out = nd["out"]
        if out in self.used and nd.get("op") not in ("copy2d",):
            raise RuntimeError("duplicate node out %r" % out)
        self.used.add(out)
        self.nodes.append(nd)
        return out

    # ----- exactconv specs -----
    def _spec_rec(self, spec):
        key = (spec.in_kind, spec.w_kind, spec.out_kind, spec.C, spec.OC,
               spec.phases, spec.phase_base, spec.bias, spec.post_scale,
               spec.w_scale, spec.weight_mode)
        self.specs[key] = spec
        return spec

    def conv1x1_spec(self, C, OC):
        sp = EO.ExactConvSpec(in_kind="f16", w_kind="f16", out_kind="f32",
                              C=C, OC=OC, phases=1, phase_base=0, bias=False)
        return self._spec_rec(sp.norm())

    def conv4p_spec(self, C, OC):
        sp = EO.ExactConvSpec(in_kind="f16", w_kind="f16", out_kind="f32",
                              C=C, OC=OC, phases=4, phase_base=0, bias=False)
        return self._spec_rec(sp.norm())

    def exact_node(self, spec, a_name, wmat, n_pix, prefix):
        g = EO.geometry(spec, n_pix)
        nb = g["n_blocks"]
        b = EO.pack_b(spec, [wmat.astype(np.float16)], None, nb)
        b_name = self.name(prefix + "_b")
        self.hex_in(b_name, np.frombuffer(b, dtype=np.uint8), np.uint8)
        o = self.name(prefix + "_o")
        self.node({"op": "exactconv", "in": [a_name, b_name], "out": o,
                   "n_pix": n_pix, "elf": EXACT_ELF,
                   "spec": {"in_kind": spec.in_kind, "w_kind": spec.w_kind,
                            "out_kind": spec.out_kind, "C": spec.C,
                            "OC": spec.OC, "phases": spec.phases,
                            "phase_base": spec.phase_base,
                            "bias": spec.bias, "post_scale": spec.post_scale,
                            "w_scale": spec.w_scale,
                            "weight_mode": spec.weight_mode}})
        return o

    # ----- primitive nodes -----
    def copy2d(self, src, out, dtype, rows, copy, src_row, dst_row,
               src_off=0, dst_off=0, out_bytes=None, name=None):
        o = out or self.name(name or "cp")
        nd = {"op": "copy2d", "in": [src], "out": o, "dtype": dtype,
              "rows": int(rows), "copy": int(copy), "src_row": int(src_row),
              "dst_row": int(dst_row), "src_off": int(src_off),
              "dst_off": int(dst_off)}
        if out_bytes is not None:
            nd["out_bytes"] = int(out_bytes)
        return self.node(nd)

    def elem_affine(self, a, L, out, b=None, lo=None, hi=None,
                    fill="none"):
        nd = {"op": "elem_affine_f32", "in": ([a] if b is None else [a, b]),
              "a": a, "out": out, "len": int(L), "ka": 1.0,
              "kb": 0.0 if b is None else 1.0, "bias": 0.0}
        if b is not None:
            nd["b"] = b
        if lo is not None:
            nd["lo"] = float(lo)
        if hi is not None:
            nd["hi"] = float(hi)
        return self.node(nd)

    def tile_add(self, a, b, L, out):
        return self.node({"op": "tile_add_f32", "in": [a, b], "out": out,
                          "len": int(L)})

    def dense(self, op, a, L, out):
        return self.node({"op": op, "in": [a], "out": out, "len": int(L)})

    def bias_buf(self, bias, rows, prefix):
        b = np.broadcast_to(bias.astype(np.float32)[None, :],
                            (rows, len(bias))).copy()
        return self.hex_in(self.name(prefix + "_bias"), b, np.float32)

    def f16_tail(self, a_f32, L, prefix):
        """f32 -> fp8 code -> f16 grid; returns f16 buffer name (len L)."""
        R = max(1, (L + 511) // 512)
        q = self.name(prefix + "_q")
        d = self.name(prefix + "_d")
        self.node({"op": "fp8_quant", "in": [a_f32], "out": q, "len": int(L),
                   "elf": FP8_ELF})
        self.node({"op": "fp8_dequant", "in": [q], "out": d, "len": int(L),
                   "elf": FP8_ELF})
        return d, q


def _pad_pix(n_pix, R):
    return ((n_pix + R - 1) // R) * R


def _w_taps(w):
    """w shape (kx, ky, cin, cout) -> dict (ky,kx) -> [cin,cout] f16."""
    kx, ky, cin, cout = w.shape
    return {(ky_, kx_): w[kx_, ky_, :, :] for ky_ in range(ky)
            for kx_ in range(kx)}


def _slice_channels(g, x_f16, n_pix, C, c0, c1, out_bytes=None):
    """x_f16 [n_pix,C] -> [n_pix,c1-c0] f16 via copy2d."""
    o = g.name("ch")
    return g.copy2d(x_f16, o, "f16", rows=n_pix, copy=c1 - c0,
                    src_row=C, dst_row=c1 - c0, src_off=c0,
                    out_bytes=out_bytes or (n_pix * (c1 - c0) * 2),
                    name="ch"), o


def _conv1x1(g, x_f16, H, W, C, OC, w, bias, n_pix, prefix,
             residual_f32=None, relu=False, quant=True):
    """1x1 f16 conv + bias (+optional residual, relu) + optional fp8 quant.

    w: (1,1,C,OC) f16-exact; bias (OC,) f32; residual_f32: (L,) f32 buffer.
    Returns f16 buffer name (quant=True) or f32 buffer name (quant=False).
    """
    R = TILE // OC
    n_pad = _pad_pix(n_pix, R)
    # split C if B row > 8192 bytes (C*OC*2 > 8192) or C chunk needs own A
    max_chunk = max(1, 8192 // (OC * 2))
    chunks = [(c0, min(C, c0 + max_chunk)) for c0 in range(0, C, max_chunk)]
    outs = []
    for ci, (c0, c1) in enumerate(chunks):
        ch = c1 - c0
        spec = g.conv1x1_spec(ch, OC)
        if ch == C and n_pad == n_pix and ci == 0:
            a_name = x_f16
        else:
            src = x_f16
            if ch == C:
                # pad rows: copy first n_pix rows into n_pad rows buffer
                a_name = g.copy2d(src, None, "f16", rows=n_pix, copy=ch,
                                  src_row=C, dst_row=ch,
                                  out_bytes=n_pad * ch * 2,
                                  name="a" + prefix)
            else:
                a_name = g.copy2d(src, None, "f16", rows=n_pix, copy=ch,
                                  src_row=C, dst_row=ch, src_off=c0,
                                  out_bytes=n_pad * ch * 2,
                                  name="a" + prefix)
        wm = w[0, 0, c0:c1, :]
        o = g.exact_node(spec, a_name, wm, n_pad, prefix + "_c%d" % ci)
        outs.append(o)
    while len(outs) > 1:
        a, b = outs[0], outs[1]
        L = n_pad * OC
        o = g.name(prefix + "_sum")
        g.tile_add(a, b, L, o)
        outs = [o] + outs[2:]
    acc = outs[0]
    L = n_pix * OC
    bias_name = g.bias_buf(bias, n_pad, prefix)
    s = g.name(prefix + "_b")
    lo = 0.0 if relu else None
    g.elem_affine(acc, L, s, b=bias_name, lo=lo, hi=None)
    res_name = s
    if residual_f32 is not None:
        r = g.name(prefix + "_r")
        g.tile_add(s, residual_f32, L, r)
        res_name = r
    if not quant:
        return res_name
    d, _q = g.f16_tail(res_name, L, prefix)
    return d


def _conv3x3(g, x_f16, H, W, C, OC, w, bias, prefix, residual_f32=None,
             relu=False, max_oc=None):
    """Dense 3x3 pad1 conv (C->OC) via 9 tap single-phase exactconvs.

    w: (3,3,C,OC) f16-exact; bias (OC,) f32; x_f16 [H*W,C] f16.
    Returns f16 buffer (quantized) or f32 if quant=False? Here always quant.
    """
    n_pix = H * W
    assert w.shape == (3, 3, C, OC), w.shape
    L = n_pix * OC
    spec = g.conv1x1_spec(C, OC)
    R = TILE // OC
    n_pad = _pad_pix(n_pix, R)
    # padded input P [(H+2),(W+2),C] zero
    P = g.name(prefix + "_pad")
    g.copy2d(x_f16, P, "f16", rows=H, copy=W * C, src_row=W * C,
             dst_row=(W + 2) * C, src_off=0,
             dst_off=((W + 2) + 1) * C,
             out_bytes=(H + 2) * (W + 2) * C * 2, name="pad")
    taps = _w_taps(w)
    sums = []
    for ky in range(3):
        for kx in range(3):
            Q = g.name(prefix + "_tap%d%d" % (ky, kx))
            g.copy2d(P, Q, "f16", rows=H, copy=W * C,
                     src_row=(W + 2) * C, dst_row=W * C,
                     src_off=(ky * (W + 2) + kx) * C,
                     out_bytes=n_pad * C * 2 + (0), name="tap")
            # ensure padded rows are zero-length gap: buffer size must cover n_pad
            # (copy2d writes n_pix*C elements; pad tail zero by out_bytes)
            o = g.exact_node(spec, Q, taps[(ky, kx)], n_pad,
                             prefix + "_t%d%d" % (ky, kx))
            sums.append(o)
    acc = sums[0]
    for _ob in sums[1:]:
        _os = g.name(prefix + "_sum")
        g.tile_add(acc, _ob, n_pad * OC, _os)
        acc = _os

    bias_name = g.bias_buf(bias, n_pad, prefix)
    s = g.name(prefix + "_b")
    lo = 0.0 if relu else None
    g.elem_affine(acc, L, s, b=bias_name, lo=lo)
    res_name = s
    if residual_f32 is not None:
        r = g.name(prefix + "_r")
        g.tile_add(s, residual_f32, L, r)
        res_name = r
    d, _q = g.f16_tail(res_name, L, prefix)
    return d


def _f16_to_f32(g, x_f16, L, prefix):
    o = g.name(prefix + "_x32")
    g.dense("dense_f16_f32", x_f16, L, o)
    return o


def _conv2x2(g, x_f16, H, W, C, OC, w, bias, prefix):
    """2x2 stride-2 conv (pad 0) via one phases=4 exactconv; bias post, quant."""
    assert H % 2 == 0 and W % 2 == 0
    h2, w2 = H // 2, W // 2
    n2 = h2 * w2
    R = TILE // OC
    n_pad = _pad_pix(n2, R)
    A = g.name(prefix + "_A")
    abytes = 4 * n_pad * C * 2
    for gi in range(4):
        ky, kx = divmod(gi, 2)
        for x0 in range(w2):
            g.copy2d(x_f16, A, "f16", rows=h2, copy=C,
                     src_row=2 * W * C, dst_row=w2 * C,
                     src_off=(ky * W + 2 * x0 + kx) * C,
                     dst_off=gi * n_pad * C + x0 * C,
                     out_bytes=abytes, name="a")
    # full 4-phase spec may exceed the 8KB B window (e.g. p6: C=32,OC=64,
    # 4*32*64*2=16384B); then split into partial-phase kernels (phase_base).
    mats = [w[kx, ky, :, :].astype(np.float16)
            for ky in range(2) for kx in range(2)]
    ph_chunk = 4
    while ph_chunk > 1:
        try:
            sp = EO.ExactConvSpec(in_kind="f16", w_kind="f16", out_kind="f32",
                                  C=C, OC=OC, phases=ph_chunk, phase_base=0,
                                  bias=False).norm()
            break
        except ValueError:
            ph_chunk //= 2
    o_list = []
    for base in range(0, 4, ph_chunk):
        spec = EO.ExactConvSpec(in_kind="f16", w_kind="f16", out_kind="f32",
                                C=C, OC=OC, phases=ph_chunk,
                                phase_base=base, bias=False).norm()
        nb = EO.geometry(spec, n_pad)["n_blocks"]
        B = EO.pack_b(spec, [mats[base + k] for k in range(ph_chunk)],
                      None, nb)
        b_name = g.name(prefix + "_bw")
        g.hex_in(b_name, np.frombuffer(B, dtype=np.uint8), np.uint8)
        oo = g.name(prefix + "_o")
        g.node({"op": "exactconv", "in": [A, b_name], "out": oo,
                "n_pix": n_pad, "elf": EXACT_ELF,
                "spec": {"in_kind": "f16", "w_kind": "f16",
                         "out_kind": "f32", "C": C, "OC": OC,
                         "phases": ph_chunk, "phase_base": base,
                         "bias": False, "post_scale": None, "w_scale": None,
                         "weight_mode": "replicated"}})
        o_list.append(oo)
    o = o_list[0]
    for _ob in o_list[1:]:
        _os = g.name(prefix + "_sum")
        g.tile_add(o, _ob, n_pad * OC, _os)
        o = _os

    L = n2 * OC
    bias_name = g.bias_buf(bias, n_pad, prefix)
    s = g.name(prefix + "_b")
    g.elem_affine(o, L, s, b=bias_name)
    d, _q = g.f16_tail(s, L, prefix)
    return d


def _ct2d(g, x_f16, H, W, C, cout, w3, bias, prefix,
          bias_first=True, quant=True, out_f16=False, skip_f32=None):
    """2x2 stride-2 transposed conv; w3 (kx,ky,cout,cin) -> phases1 OC=4*cout.

    exactconv sum (no bias) -> copy2d phase scatter [2H,2W,cout] f32 ->
    bias (post) -> optional skip -> quantize to E4M3FN/f16 or cast to f16.
    """
    n_pix = H * W
    OC4 = 4 * cout
    R = TILE // OC4
    n_pad = _pad_pix(n_pix, R)
    n_out = 4 * n_pix
    Lout = n_out * cout
    # full matrix [C, 4*cout]: col g*cout+f = w3[kx,ky,f,c]
    Wm = np.zeros((C, OC4), dtype=np.float16)
    for ky in range(2):
        for kx in range(2):
            gi = ky * 2 + kx
            Wm[:, gi * cout:(gi + 1) * cout] = w3[kx, ky, :, :].T
    max_chunk = max(1, 8192 // (OC4 * 2))
    chunks = [(c0, min(C, c0 + max_chunk)) for c0 in range(0, C, max_chunk)]
    outs = []
    for ci, (c0, c1) in enumerate(chunks):
        ch = c1 - c0
        spec = g.conv1x1_spec(ch, OC4)
        if ch == C and n_pad == n_pix:
            a_name = x_f16
        else:
            a_name = g.copy2d(x_f16, None, "f16", rows=n_pix, copy=ch,
                              src_row=C, dst_row=ch, src_off=c0,
                              out_bytes=n_pad * ch * 2, name="cta")
        o = g.exact_node(spec, a_name, Wm[c0:c1, :], n_pad,
                         prefix + "_c%d" % ci)
        outs.append(o)
    acc = outs[0]
    for _ob in outs[1:]:
        _os = g.name(prefix + "_sum")
        g.tile_add(acc, _ob, n_pad * OC4, _os)
        acc = _os

    # phase scatter to [2H,2W,cout] f32
    out = g.name(prefix + "_sc")
    obytes = n_out * cout * 4
    for y in range(H):
        for ky in range(2):
            for kx in range(2):
                gi = ky * 2 + kx
                g.copy2d(acc, out, "f32", rows=W, copy=cout,
                         src_row=OC4, dst_row=2 * cout,
                         src_off=y * W * OC4 + gi * cout,
                         dst_off=((2 * y + ky) * (2 * W) + kx) * cout,
                         out_bytes=obytes, name="sc")
    b_name = g.bias_buf(bias, n_out, prefix)
    s = g.name(prefix + "_b")
    g.elem_affine(out, Lout, s, b=b_name)
    cur = s
    if skip_f32 is not None:
        r = g.name(prefix + "_sk")
        g.tile_add(s, skip_f32, Lout, r)
        cur = r
    if quant:
        d, _q = g.f16_tail(cur, Lout, prefix)
        return d, (2 * H, 2 * W, cout)
    if out_f16:
        o16 = g.name(prefix + "_f16")
        g.dense("dense_f32_f16", cur, Lout, o16)
        return o16, (2 * H, 2 * W, cout)
    return cur, (2 * H, 2 * W, cout)


def _fasternet_body(g, x_f16, H, W, C, nf, weights, biases,
                    init_buf, cache, prefix):
    assert nf in (32, 64) and C == nf, (nf, C)
    w0 = RF._load_tensor(weights[0], init_buf, cache).astype(np.float16)
    b0 = RF._load_tensor(biases[0], init_buf, cache).astype(np.float32)
    w1 = RF._load_tensor(weights[1], init_buf, cache).astype(np.float16)
    b1 = RF._load_tensor(biases[1], init_buf, cache).astype(np.float32)
    w2 = RF._load_tensor(weights[2], init_buf, cache).astype(np.float16)
    b2 = RF._load_tensor(biases[2], init_buf, cache).astype(np.float32)
    n_pix = H * W
    half = nf // 2
    ng = half // 16
    parts = []
    for grp in range(ng):
        xg = g.copy2d(x_f16, None, "f16", rows=n_pix, copy=16,
                      src_row=nf, dst_row=16, src_off=grp * 16,
                      out_bytes=n_pix * 16 * 2, name="fxg")
        wg = w0[:, :, :, grp * 16:(grp + 1) * 16]
        bg = b0[grp * 16:(grp + 1) * 16]
        qg = _conv3x3(g, xg, H, W, 16, 16, wg, bg,
                      prefix + "_pc%d" % grp)
        parts.append((qg, 16))
    cp = g.copy2d(x_f16, None, "f16", rows=n_pix, copy=nf - half,
                  src_row=nf, dst_row=nf - half, src_off=half,
                  out_bytes=n_pix * (nf - half) * 2, name="fcp")
    parts.append((cp, nf - half))
    mid = _concat_f16(g, parts, n_pix, nf, prefix + "_mid")
    e = _conv1x1(g, mid, H, W, nf, 2 * nf, w1, b1, n_pix,
                 prefix + "_exp", relu=True)
    x32 = _f16_to_f32(g, x_f16, n_pix * nf, prefix)
    out = _conv1x1(g, e, H, W, 2 * nf, nf, w2, b2, n_pix,
                   prefix + "_con", residual_f32=x32)
    return out


def _concat_f16(g, parts, n_pix, nf, prefix):
    """parts: list of (buf_name, channels) in channel order; output [n_pix,nf]."""
    o = g.name(prefix + "_cat")
    off = 0
    for bi, (src, ch) in enumerate(parts):
        g.copy2d(src, o, "f16", rows=n_pix, copy=ch, src_row=ch,
                 dst_row=nf, src_off=0, dst_off=off,
                 out_bytes=n_pix * nf * 2, name="cat")
        off += ch
    assert off == nf, (off, nf)
    return o


def build_graph(preset="balanced", W=64, H=40, seed=0, x_f16=None,
                max_pass=14, verbose=False):
    model = P.parse_file()
    init_buf = P.load_initializers(preset)
    cache = {}
    if x_f16 is None:
        x_f16 = RF.make_input(W, H, seed)
    x_f16 = np.asarray(x_f16, dtype=np.float16)
    g = G()
    # model input as f16 (H,W,7); not directly consumed by nodes (p0 A is host-packed)
    xin_name = g.hex_in("input_x", x_f16, np.float16)
    results = {}   # pass -> (f16_buf, (h,w,c), L)
    cur_buf = None
    cur_shape = (H, W, 7)
    h, w = H, W

    # p0 input pad 7->16 + 4 phase pack
    x16 = np.zeros((H, W, 16), dtype=np.float16)
    x16[:, :, :7] = x_f16
    p0 = model["passes"][0]
    if max_pass > 0:
        e = p0
        w0 = RF._load_tensor(e["weights"][0], init_buf, cache).astype(np.float16)
        b0 = RF._load_tensor(e["biases"][0], init_buf, cache).astype(np.float32)
        # w0 shape (2,2,7,16) -> pad C to 16
        wp = np.zeros((2, 2, 16, 16), dtype=np.float16)
        wp[:, :, :7, :] = w0
        n_pix = (H // 2) * (W // 2)
        planes = np.zeros((4, n_pix, 16), dtype=np.float16)
        for ky in range(2):
            for kx in range(2):
                gg = ky * 2 + kx
                planes[gg] = x16[ky::2, kx::2, :].reshape(n_pix, 16)
        spec_p0 = g.conv4p_spec(16, 16)
        A = EO.pack_a(spec_p0, planes)
        a_name = g.name("p0_a")
        g.hex_in(a_name, np.frombuffer(A, dtype=np.uint8), np.uint8)
        nb = EO.geometry(spec_p0, n_pix)["n_blocks"]
        mats = [wp[kx, ky, :, :].astype(np.float16)
                for ky in range(2) for kx in range(2)]
        B = EO.pack_b(spec_p0, mats, None, nb)
        b_name = g.name("p0_bw")
        g.hex_in(b_name, np.frombuffer(B, dtype=np.uint8), np.uint8)
        o = g.name("p0_acc")
        g.node({"op": "exactconv", "in": [a_name, b_name], "out": o,
                "n_pix": n_pix, "elf": EXACT_ELF,
                "spec": {"in_kind": "f16", "w_kind": "f16",
                         "out_kind": "f32", "C": 16, "OC": 16,
                         "phases": 4, "phase_base": 0, "bias": False,
                         "post_scale": None, "w_scale": None,
                         "weight_mode": "replicated"}})
        # exactconv p0 already biases-first? no: add bias post (f32)
        R16 = TILE // 16
        n_pad0 = _pad_pix(n_pix, R16)
        L0 = n_pix * 16
        bias0 = g.bias_buf(b0, n_pad0, "p0")
        s0 = g.name("p0_b")
        g.elem_affine(o, L0, s0, b=bias0)
        d0, q0 = g.f16_tail(s0, L0, "p0")
        results[0] = (d0, (H // 2, W // 2, 16), L0)
        cur_buf, cur_shape = d0, (H // 2, W // 2, 16)
        if verbose:
            print("p00 Conv2D_k2s2b -> %r" % (cur_shape,))

    for i in range(1, max_pass):
        e = model["passes"][i]
        op = e["op"]
        h, w, C = cur_shape
        n_pix = h * w
        pfx = "p%02d" % i
        if op == "ConvNextBlock":
            w0 = RF._load_tensor(e["weights"][0], init_buf, cache).astype(np.float16)
            b0 = RF._load_tensor(e["biases"][0], init_buf, cache).astype(np.float32)
            w1 = RF._load_tensor(e["weights"][1], init_buf, cache).astype(np.float16)
            b1 = RF._load_tensor(e["biases"][1], init_buf, cache).astype(np.float32)
            w2 = RF._load_tensor(e["weights"][2], init_buf, cache).astype(np.float16)
            b2 = RF._load_tensor(e["biases"][2], init_buf, cache).astype(np.float32)
            x32 = _f16_to_f32(g, cur_buf, n_pix * C, pfx)
            q0 = _conv3x3(g, cur_buf, h, w, C, C, w0, b0, pfx + "_c0")
            mid_c = int(w1.shape[3])
            q1 = _conv1x1(g, q0, h, w, C, mid_c, w1, b1, n_pix,
                          pfx + "_c1", relu=True)
            out = _conv1x1(g, q1, h, w, mid_c, C, w2, b2, n_pix,
                           pfx + "_c2", residual_f32=x32)
            cur_buf = out
            cur_shape = (h, w, C)
        elif op == "FusedConv2D_k2s2b_QuantizedOutput":
            w0 = RF._load_tensor(e["weights"][0], init_buf, cache).astype(np.float16)
            b0 = RF._load_tensor(e["biases"][0], init_buf, cache).astype(np.float32)
            OC = int(w0.shape[3])
            cur_buf = _conv2x2(g, cur_buf, h, w, C, OC, w0, b0, pfx)
            cur_shape = (h // 2, w // 2, OC)
        elif op == "FasterNetBlock":
            nf = int(e["template"][0])
            cur_buf = _fasternet_body(g, cur_buf, h, w, C, nf,
                                      e["weights"], e["biases"],
                                      init_buf, cache, pfx)
            cur_shape = (h, w, nf)
        elif op == "FNB_CT2D_ADD":
            nf = int(e["template"][0])
            q = _fasternet_body(g, cur_buf, h, w, C, nf,
                                e["weights"][:3], e["biases"][:3],
                                init_buf, cache, pfx)
            w3 = RF._load_tensor(e["weights"][3], init_buf, cache).astype(np.float16)
            b3 = RF._load_tensor(e["biases"][3], init_buf, cache).astype(np.float32)
            cout = int(w3.shape[2])
            skip_i = 5 if i == 9 else 2
            sbuf, sshape, sL = results[skip_i]
            assert sshape == (h * 2, w * 2, cout), (i, sshape, (h * 2, w * 2, cout))
            s32 = _f16_to_f32(g, sbuf, sL, pfx + "_sk32")
            cur_buf, cur_shape = _ct2d(g, q, h, w, nf, cout, w3, b3, pfx,
                                       quant=True, skip_f32=s32)
        elif op == "CNB_CT2D":
            w0 = RF._load_tensor(e["weights"][0], init_buf, cache).astype(np.float16)
            b0 = RF._load_tensor(e["biases"][0], init_buf, cache).astype(np.float32)
            w1 = RF._load_tensor(e["weights"][1], init_buf, cache).astype(np.float16)
            b1 = RF._load_tensor(e["biases"][1], init_buf, cache).astype(np.float32)
            w2 = RF._load_tensor(e["weights"][2], init_buf, cache).astype(np.float16)
            b2 = RF._load_tensor(e["biases"][2], init_buf, cache).astype(np.float32)
            w3 = RF._load_tensor(e["weights"][3], init_buf, cache).astype(np.float16)
            b3 = RF._load_tensor(e["biases"][3], init_buf, cache).astype(np.float32)
            cout = int(w3.shape[2])
            n_pix = h * w
            x32 = _f16_to_f32(g, cur_buf, n_pix * C, pfx)
            q0 = _conv3x3(g, cur_buf, h, w, C, C, w0, b0, pfx + "_c0")
            mid_c = int(w1.shape[3])
            q1 = _conv1x1(g, q0, h, w, C, mid_c, w1, b1, n_pix,
                          pfx + "_c1", relu=True)
            q3 = _conv1x1(g, q1, h, w, mid_c, C, w2, b2, n_pix,
                          pfx + "_c2", residual_f32=x32)
            cur_buf, cur_shape = _ct2d(g, q3, h, w, C, cout, w3, b3, pfx,
                                       quant=False, out_f16=True)
        else:
            raise NotImplementedError(op)
        exp_h = int(round(H * e["output"]["logical"][1] / RF.NATIVE_H))
        exp_w = int(round(W * e["output"]["logical"][0] / RF.NATIVE_W))
        exp_c = int(e["output"]["logical"][2])
        if cur_shape != (exp_h, exp_w, exp_c):
            raise AssertionError("pass %d (%s): got %r expected %r"
                                 % (i, op, cur_shape, (exp_h, exp_w, exp_c)))
        results[i] = (cur_buf, cur_shape, cur_shape[0] * cur_shape[1] * cur_shape[2])
        if verbose:
            print("p%02d %-35s -> %r" % (i, op, cur_shape))
    return g, results, x_f16


def build_ir(preset="balanced", W=64, H=40, seed=0, x_f16=None,
             max_pass=14, verbose=False):
    g, results, x = build_graph(preset, W, H, seed, x_f16=x_f16,
                                max_pass=max_pass, verbose=verbose)
    last = max_pass - 1
    ir = {"inputs": g.inputs, "nodes": g.nodes,
          "outputs": [results[last][0]]}
    return ir, results, x


def run_local(preset="balanced", W=64, H=40, seed=0, max_pass=14,
              verbose=True):
    """Build GC IR, compile + interpret, and compare every pass with
    fsr4_ref_fp8.run_model. Returns (report, results, ir, env)."""
    ir, results, x = build_ir(preset, W, H, seed, max_pass=max_pass,
                              verbose=verbose)
    compiled = GC.compile_graph(ir)
    env = GC.interpret(ir, compiled)
    ref, pmeta = RF.run_model(preset, x, verbose=False)
    report = []
    for i in range(max_pass):
        buf, shape, L = results[i]
        raw = env[buf][:L * 2]
        ours = np.frombuffer(raw.tobytes(), dtype="<f2").astype(np.float32).reshape(shape)
        r = ref[i]
        if i == 13:
            ours_cmp = np.frombuffer(raw.tobytes(), dtype="<f2").reshape(shape)
            ref_cmp = r.astype(np.float16)
            mism = int(np.count_nonzero(ours_cmp != ref_cmp))
            maxerr = float(np.max(np.abs(ours.astype(np.float32) - r.astype(np.float32))))
        else:
            mism = int(np.count_nonzero(ours != r))
            maxerr = float(np.max(np.abs(ours - r)))
        rec = {"pass": i, "shape": list(shape), "mismatch": mism,
               "total": int(np.prod(shape)), "maxerr": maxerr}
        report.append(rec)
        if verbose:
            print("p%02d %-15s mismatch=%d/%d maxerr=%.6g"
                  % (i, str(shape), mism, rec["total"], maxerr))
    return report, results, ir, env


# ---------------------------------------------------------------------------
# 真机验证 (task-34): exactconv_fp8.elf + fp8_quant.elf + GC 生成 elem ELF
# ---------------------------------------------------------------------------
ADB = os.environ.get("ADB", "/usr/bin/adb")
SERIAL = os.environ.get("SERIAL", "192.168.233.158:5555")
WS = os.path.dirname(HERE)
RUNNER = os.path.join(WS, "tools/npu/out/xmnpu_kgraph_run")
DEV_DIR = "/data/local/tmp/fsr4_npu/xmnpu/fsr402_fp8"
DEV_LOCK = "/data/local/tmp/fsr4_npu/.devlock"
ART_DIR = os.path.join(WS, "artifacts/xmnpu/fp8")
TMP = "/tmp/xmnpu_fsr402_fp8"


def _adb(*a, check=True, timeout=300):
    import subprocess
    r = subprocess.run([ADB, "-s", SERIAL, *a], capture_output=True,
                       text=True, timeout=timeout)
    if check and r.returncode != 0:
        raise RuntimeError("adb %r failed rc=%d\n%s\n%s"
                           % (a[:3], r.returncode,
                              (r.stdout or "")[-500:], (r.stderr or "")[-500:]))
    return r


def _fnv64(data):
    h = 1469598103934665603
    for v in data:
        h ^= v
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return "%016x" % h


def collect_exact_specs(g):
    """从图节点的 exactconv spec 收集全部唯一 ExactConvSpec (按内核名)."""
    out = {}
    for nd in g.nodes:
        if nd.get("op") == "exactconv":
            sp = EO.ExactConvSpec(**nd["spec"]).norm()
            out[EO.kernel_name(sp)] = sp
    return out


def emit_in_files(comp, d):
    out = []
    for name, b in comp["bufs"].items():
        if not b["init"].startswith("hex:"):
            continue
        raw = bytes.fromhex(b["init"][4:])
        if len(raw) > b["size"]:
            raise SystemExit("hex buffer %s raw %d > size %d"
                             % (name, len(raw), b["size"]))
        p = os.path.join(d, name + ".bin")
        with open(p, "wb") as f:
            f.write(raw + b"\x00" * (b["size"] - len(raw)))
        out.append((name, p))
    return out


def _plan_elf_names(plan):
    names = set()
    for line in plan.splitlines():
        if line.startswith("node "):
            p = line.split()
            if len(p) > 2:
                names.add(p[2])
    return sorted(names)


def _prepare_device_elfs(ir, comp, d, exact_specs):
    """写/拷贝 plan 需要的 ELF 到 d；返回 {elf_name: path}, 并更新 canonical fp8 ELF."""
    import shutil
    import xmnpu_kernels_exactconv as KE
    os.makedirs(d, exist_ok=True)
    # exactconv_fp8.elf: 按节点 specs 构建 (确定性排序，与 FP8_SPECS 一致)
    data = KE.build_fp8_elf_bytes(list(exact_specs.values()))
    ep = os.path.join(d, EXACT_ELF)
    with open(ep, "wb") as f:
        f.write(data)
    os.makedirs(ART_DIR, exist_ok=True)
    with open(os.path.join(ART_DIR, EXACT_ELF), "wb") as f:
        f.write(data)
    # elem ELF (GC 编译产物)
    if comp.get("elem_elf"):
        edata = GC.elem_elf_bytes(comp)
        with open(os.path.join(d, comp["elem_elf"]), "wb") as f:
            f.write(edata)
    # 既有预置 ELF
    presets = {
        "fp8_quant.elf": os.path.join(ART_DIR, "fp8_quant.elf"),
        "dense_cvt.elf": os.path.join(WS, "artifacts/xmnpu/kernels/dense_cvt.elf"),
        "demo_add_f16_copy.elf": os.path.join(WS, "artifacts/xmnpu/tile/elfs/demo_add_f16_copy.elf"),
        "demo_add_f32_copy.elf": os.path.join(WS, "artifacts/xmnpu/tile/elfs/demo_add_f32_copy.elf"),
        "demo_add_f32_add.elf": os.path.join(WS, "artifacts/xmnpu/tile/elfs/demo_add_f32_add.elf"),
    }
    for n in _plan_elf_names(comp["plan"]):
        if n == EXACT_ELF:
            continue
        if comp.get("elem_elf") and n == comp["elem_elf"]:
            continue
        src = presets.get(n)
        if src is None:
            raise SystemExit("no local ELF mapping for %r" % n)
        if not os.path.exists(src):
            raise SystemExit("missing ELF %s" % src)
        shutil.copyfile(src, os.path.join(d, n))
    return {n: os.path.join(d, n) for n in _plan_elf_names(comp["plan"])}


def _parse_timings(log):
    import re
    out = {}
    m = re.search(r"midaGraphInstantiate -> .*?\(([0-9.]+) ms\)", log)
    if m:
        out["instantiate_ms"] = float(m.group(1))
    m = re.search(r"LaunchGraphAsync=\d+ StreamSync=\d+ DeviceSync=\d+ \(([0-9.]+) ms\)", log)
    if m:
        out["launch_ms"] = float(m.group(1))
    m = re.search(r"graph-launch nodes=(\d+) iters=(\d+) avg=([0-9.]+) ms", log)
    if m:
        out["launch_nodes"] = int(m.group(1))
        out["iters"] = int(m.group(2))
        out["avg_ms"] = float(m.group(3))
    m = re.search(r"RUNNER_EXIT=(\d+)", log)
    if m:
        out["runner_exit"] = int(m.group(1))
    return out


def verify_device(preset="balanced", W=64, H=40, seed=0, max_pass=14,
                  verbose=True, timeout_s=600, save=True):
    """真机跑 64x40 fp8 严格链，逐 pass 对拍 fsr4_ref_fp8 并记录耗时."""
    import json
    import re
    import subprocess
    import tarfile
    import time
    import xmnpu_kernels_exactconv as KE
    g, _res, x = build_graph(preset, W, H, seed, max_pass=max_pass, verbose=False)
    ir, results, x = build_ir(preset, W, H, seed, max_pass=max_pass, verbose=False)
    comp = GC.compile_graph(ir)
    ref, _pmeta = RF.run_model(preset, x, verbose=False)
    exact_specs = collect_exact_specs(g)
    # 确认所有 11 个 f16 规格都在（p6 phases=2 必需）
    have = set(exact_specs)
    need = set(KE.fp8_specs())
    if not need.issubset(have):
        raise SystemExit("missing exactconv specs: %r" % sorted(need - have))
    tag = "%s_%dx%d_s%d" % (preset, W, H, seed)
    d = os.path.join(TMP, tag)
    if os.path.exists(d):
        import shutil
        shutil.rmtree(d)
    os.makedirs(d)
    plan_path = os.path.join(d, "plan.xkg")
    with open(plan_path, "w") as f:
        f.write(comp["plan"])
    elf_paths = _prepare_device_elfs(ir, comp, d, exact_specs)
    infiles = emit_in_files(comp, d)
    # 输出：所有 14 个 pass f16 输出缓冲
    out_list = []
    pass_names = []
    for i in range(max_pass):
        buf, shape, L = results[i]
        fn = "out_p%02d.bin" % i
        out_list.append((i, buf, shape, L, fn))
        pass_names.append(buf)
    with open(os.path.join(d, "in_list.txt"), "w") as f:
        for n, _fp in infiles:
            f.write("%s %s.bin\n" % (n, n))
    with open(os.path.join(d, "out_list.txt"), "w") as f:
        for i, buf, shape, L, fn in out_list:
            f.write("%s %s\n" % (buf, fn))
    tar_local = os.path.join(d, "inputs.tar")
    with tarfile.open(tar_local, "w") as tf:
        for n, fp in infiles:
            tf.add(fp, arcname=n + ".bin")
    # push runner + ELF 到 DEV_DIR
    _adb("shell", "mkdir -p " + DEV_DIR, check=False)
    _adb("push", RUNNER, DEV_DIR + "/xmnpu_kgraph_run")
    _adb("shell", "chmod 755 " + DEV_DIR + "/xmnpu_kgraph_run", check=False)
    for n, p in elf_paths.items():
        _adb("push", p, DEV_DIR + "/" + n)
    rem = DEV_DIR + "/" + tag
    _adb("shell", "mkdir -p " + rem, check=False)
    _adb("push", plan_path, rem + "/plan.xkg")
    _adb("push", tar_local, rem + "/inputs.tar")
    _adb("push", os.path.join(d, "in_list.txt"), rem + "/in_list.txt")
    _adb("push", os.path.join(d, "out_list.txt"), rem + "/out_list.txt")
    _adb("shell", 'su -c "cd %s && tar -xf inputs.tar && rm inputs.tar"' % rem,
         check=False)
    sh = ('su -c "{ flock -x 0; cd %s && LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 '
          'timeout %d ../xmnpu_kgraph_run --plan plan.xkg --elf-dir .. '
          '--in-list in_list.txt --out-list out_list.txt --no-inspect; '
          'echo RUNNER_EXIT=\\$?; } 0< %s"' % (rem, timeout_s, DEV_LOCK))
    if verbose:
        print("[verify %s] nodes=%d plan=%d B inputs=%d elfs=%d"
              % (tag, len(ir["nodes"]), len(comp["plan"]), len(infiles),
                 len(elf_paths)))
    t0 = time.time()
    r = _adb("shell", sh, check=False, timeout=timeout_s + 120)
    wall = time.time() - t0
    log = (r.stdout or "") + (r.stderr or "")
    art_dev = os.path.join(ART_DIR, "dev")
    os.makedirs(art_dev, exist_ok=True)
    log_path = os.path.join(art_dev, "device_%s.log" % tag)
    with open(log_path, "w") as f:
        f.write(log)
    timings = _parse_timings(log)
    rec = {
        "preset": preset, "shape": [W, H], "seed": seed,
        "nodes": len(ir["nodes"]), "plan_bytes": len(comp["plan"]),
        "input_files": len(infiles),
        "input_bytes": sum(b["size"] for b in comp["bufs"].values()
                           if b["init"].startswith("hex:")),
        "elfs": sorted(elf_paths), "elf_md5": {},
        "wall_seconds": round(wall, 2), "timings": timings,
        "runner_log_tail": log[-1200:],
        "passes": {},
    }
    import hashlib
    for n, p in elf_paths.items():
        rec["elf_md5"][n] = hashlib.md5(open(p, "rb").read()).hexdigest()
    # 拉回输出并逐 pass 对拍
    for i, buf, shape, L, fn in out_list:
        lp = os.path.join(d, fn)
        if os.path.exists(lp):
            os.remove(lp)
        _adb("pull", rem + "/" + fn, lp, check=False)
        if not os.path.exists(lp):
            rec["passes"]["p%02d" % i] = {"error": "output missing", "buf": buf}
            continue
        raw = open(lp, "rb").read()
        ours_f16 = np.frombuffer(raw[:L * 2], dtype="<f2").reshape(shape)
        ours = ours_f16.astype(np.float32)
        r = ref[i]
        if i == max_pass - 1 and r.dtype != np.float16:
            ref_cmp = r.astype(np.float16)
            mism = int(np.count_nonzero(ours_f16 != ref_cmp))
            maxerr = float(np.max(np.abs(ours - r.astype(np.float32))))
        else:
            mism = int(np.count_nonzero(ours != r))
            maxerr = float(np.max(np.abs(ours - r)))
        rec["passes"]["p%02d" % i] = {
            "buf": buf, "shape": list(shape),
            "mismatch": mism, "total": int(np.prod(shape)),
            "maxerr": maxerr, "fnv64": _fnv64(raw[:L * 2]),
            "bytes": L * 2, "dtype": "f16",
        }
        if verbose:
            print("  p%02d %-14s mismatch=%d/%d maxerr=%.6g fnv64=%s"
                  % (i, str(shape), mism, int(np.prod(shape)), maxerr,
                     rec["passes"]["p%02d" % i]["fnv64"]))
    rec["mismatch_total"] = sum(v.get("mismatch", 0)
                                for v in rec["passes"].values())
    rec["all_exact"] = (len(rec["passes"]) == max_pass and
                        all(v.get("mismatch", 1) == 0
                            for v in rec["passes"].values()))
    if verbose:
        print("[verify %s] wall=%.2fs timings=%r exact=%s"
              % (tag, wall, timings, rec["all_exact"]))
    if save:
        res_path = os.path.join(ART_DIR, "device_%s.json" % tag)
        with open(res_path, "w") as f:
            json.dump(rec, f, indent=1, ensure_ascii=False)
        rec["result_path"] = res_path
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="balanced")
    ap.add_argument("--w", type=int, default=64)
    ap.add_argument("--h", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-pass", type=int, default=14)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--verify", action="store_true",
                    help="真机运行并对拍 fsr4_ref_fp8 (需 flock)")
    ap.add_argument("--timeout", type=int, default=600)
    a = ap.parse_args()
    if a.verify:
        rec = verify_device(a.preset, a.w, a.h, a.seed,
                            max_pass=a.max_pass, verbose=True,
                            timeout_s=a.timeout)
        bad = [k for k, v in rec["passes"].items()
               if v.get("mismatch", 1) != 0 or "error" in v]
        print("RESULT device %d/%d passes exact; wall=%.2fs nodes=%d plan=%d"
              % (a.max_pass - len(bad), a.max_pass, rec["wall_seconds"],
                 rec["nodes"], rec["plan_bytes"]))
        raise SystemExit(1 if bad else 0)
    if a.build_only:
        g, results, x = build_graph(a.preset, a.w, a.h, a.seed,
                                    max_pass=a.max_pass, verbose=a.verbose)
        print("nodes", len(g.nodes), "inputs", len(g.inputs))
    else:
        rep, results, ir, env = run_local(a.preset, a.w, a.h, a.seed,
                                          max_pass=a.max_pass, verbose=True)
        bad = [r for r in rep if r["mismatch"]]
        print("RESULT %d/%d passes exact" % (len(rep) - len(bad), len(rep)))
