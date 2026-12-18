#!/usr/bin/env python3
"""Generate fsr4_timvx_gen.cc: a C++ program that rebuilds the FSR4 INT8 model
as a TIM-VX graph and compiles it to an NBG with the vendor OVXLIB compiler.

Weights from tools/fsr4/weights are converted to TIM-VX/OIHW memory order and
embedded as base64 blobs; biases are quantized to int32 (bias_scale =
in_scale * w_scale) for the quantized conv/deconv ops.
"""
import argparse
import base64
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
FSR4 = os.path.join(ROOT, 'tools', 'fsr4')


def f32(x):
    return repr(float(np.float32(x)))


class Blobs:
    def __init__(self):
        self.items = []

    def add(self, raw: bytes) -> str:
        name = f"BLK_{len(self.items)}"
        self.items.append((name, base64.b64encode(raw).decode('ascii')))
        return name


BLOBS = Blobs()


def weight_bytes(layer, sel=None):
    """Return (bytes, kw, kh, ci, co) in TIM-VX OIHW memory order."""
    w = layer['weights']
    dtype = np.int8 if w['dtype'] == 'int8' else np.float16
    raw = np.fromfile(os.path.join(FSR4, w['raw_file']), dtype=dtype)
    d = dict(zip(w['raw_axes'], w['raw_shape']))
    kx, ky = int(d['kx']), int(d['ky'])
    if w['dtype'] == 'float16':
        sd = dict(zip(w['raw_axes'], w['storage_shape']))
        cis, co = int(sd['cin']), int(sd['cout'])
        a = raw.reshape(co, ky, kx, cis).transpose(0, 3, 1, 2)  # co,ci,kh,kw
    else:
        cin, cout = int(d['cin']), int(d['cout'])
        mem = w['memory_order']
        if mem.startswith('[ky][kx][cout][cin]'):
            # CT2D: memory [ky][kx][cout][cin]
            a = raw.reshape(ky, kx, cout, cin).transpose(2, 3, 0, 1)
        else:
            # regular conv: memory [cout][ky][kx][cin]
            a = raw.reshape(cout, ky, kx, cin).transpose(0, 3, 1, 2)
    if sel is not None:
        c0, c1 = sel
        if w['dtype'] == 'int8':
            a = a[c0:c1]
    shape = a.shape
    if w['dtype'] == 'int8':
        return a.astype(np.int8).tobytes(), kx, ky, int(shape[1]), int(shape[0])
    return a.astype('<f2').tobytes(), kx, ky, int(shape[1]), int(shape[0])


def bias_fp16(layer, sel=None):
    b = layer['bias']
    v = np.fromfile(os.path.join(FSR4, b['raw_file']), dtype=np.float16).astype(np.float64)
    if sel is not None:
        c0, c1 = sel
        v = v[c0:c1]
    return v


def bias_i32_bytes(vals, in_s, w_s):
    bscale = float(np.float32(np.float32(in_s) * np.float32(w_s)))
    q = np.rint(vals / bscale).clip(-(2 ** 31), 2 ** 31 - 1).astype('<i4')
    return q.tobytes(), bscale


class Gen:
    def __init__(self):
        self.lines = []
        self.n = 0
        self.outs = {}  # pass index -> dict(vars=[...], scales=[...], chans=[...])

    def stmt(self, expr, prefix, label):
        self.n += 1
        var = f"t{self.n}_{prefix}"
        self.lines.append(f"  auto {var} = {expr};")
        self.lines.append(f'  CK({var}, "{label}");')
        return var

    def conv(self, label, in_var, in_s, layer, sel, out_s, relu, is_output=False,
             out_attr=False):
        wb, kw, kh, ci, co = weight_bytes(layer, sel)
        wn = BLOBS.add(wb)
        w_s = float(layer['weights']['scale'])
        bb, bscale = bias_i32_bytes(bias_fp16(layer, sel), in_s, w_s)
        bn = BLOBS.add(bb)
        stride = int(layer['stride'][0])
        pad = int(layer['padding'][0])
        expr = (f'fsr4b::conv_i8(B, {in_var}, "{label}", {wn}, {kw}, {kh}, {ci}, {co}, '
                f'{stride}, {pad}, {f32(w_s)}, {bn}, {f32(bscale)}, {f32(out_s)}, '
                f'{int(bool(relu))}{", true" if is_output else ""})')
        return self.stmt(expr, label, label)

    def conv_f16(self, label, in_var, layer):
        wb, kw, kh, ci, co = weight_bytes(layer)
        wn = BLOBS.add(wb)
        bbytes = bias_fp16(layer).astype('<f2').tobytes()
        bn = BLOBS.add(bbytes)
        stride = int(layer['stride'][0])
        pad = int(layer['padding'][0])
        expr = (f'fsr4b::conv_f16(B, {in_var}, "{label}", {wn}, {kw}, {kh}, {ci}, {co}, '
                f'{stride}, {pad}, {bn})')
        return self.stmt(expr, label, label)

    def deconv(self, label, in_var, layer, sel, out_s, out_f16, is_output):
        wb, kw, kh, ci, co = weight_bytes(layer, sel)
        wn = BLOBS.add(wb)
        w_s = float(layer['weights']['scale'])
        in_s = float(layer['in_scale'])
        bb, bscale = bias_i32_bytes(bias_fp16(layer, sel), in_s, w_s)
        bn = BLOBS.add(bb)
        expr = (f'fsr4b::deconv_i8(B, {in_var}, "{label}", {wn}, {ci}, {co}, '
                f'{f32(w_s)}, {bn}, {f32(bscale)}, {int(bool(out_f16))}, {f32(out_s)}, '
                f'{int(bool(is_output))})')
        return self.stmt(expr, label, label)

    def add(self, label, a, b, out_s, is_output=False):
        expr = f'fsr4b::add_i8(B, {a}, {b}, "{label}", {f32(out_s)}, {int(bool(is_output))})'
        return self.stmt(expr, label, label)

    def slice(self, label, in_var, c_start, c_len, out_s):
        expr = f'fsr4b::slice_i8(B, {in_var}, "{label}", {c_start}, {c_len}, {f32(out_s)})'
        return self.stmt(expr, label, label)

    def concat(self, label, ins, out_s, is_output=False):
        vec = ", ".join(ins)
        expr = f'fsr4b::concat_i8(B, {{{vec}}}, "{label}", {f32(out_s)}, {int(bool(is_output))})'
        return self.stmt(expr, label, label)

    # ---- graph construction ----
    def build(self, model):
        passes = model['passes']
        self.lines.append('  auto in_f16 = fsr4b::make_input_f16(B, W, H, 8);')
        outs = self.outs

        for pi, p in enumerate(passes):
            op = p['op']
            layers = p['layers']
            pref = f"p{pi}"
            L = layers[0]

            if op == 'conv2d_k2s2b_fp16':
                t = self.conv_f16(f"{pref}_l0", "in_f16", L)
                out_s = float(L['out_scale'])
                t = self.stmt(f'fsr4b::dc_f16_i8(B, {t}, "{pref}_dc", {f32(out_s)})',
                              f"{pref}_dc", f"{pref}_dc")
                outs[pi] = dict(vars=[t], scales=[out_s], chans=[int(L['out_channels'])])

            elif op == 'convnext_block':
                prev = outs[pi - 1]
                X, qin = prev['vars'][0], prev['scales'][0]
                l0, l1, l2 = layers
                t0 = self.conv(f"{pref}_l0", X, float(l0['in_scale']), l0, None,
                               float(l0['out_scale']), False)
                t1 = self.conv(f"{pref}_l1", t0, float(l1['in_scale']), l1, None,
                               float(l1['out_scale']), True)
                t2 = self.conv(f"{pref}_l2", t1, float(l2['in_scale']), l2, None,
                               float(l2['out_scale']), False)
                res_s = float(l2['residual']['scale'])
                out_s = float(l2['out_scale'])
                t3 = self.add(f"{pref}_resadd", t2, X, out_s)
                outs[pi] = dict(vars=[t3], scales=[out_s], chans=[int(l2['out_channels'])])

            elif op == 'conv2d_k2s2b_quantized_output':
                prev = outs[pi - 1]
                X, qin = prev['vars'][0], prev['scales'][0]
                grouped = L.get('out_scale_grouped')
                co = int(L['out_channels'])
                if grouped:
                    half = co // 2
                    vs, ss = [], []
                    for h in range(2):
                        sel = (h * half, (h + 1) * half)
                        vs.append(self.conv(f"{pref}_l0_h{h}", X, float(L['in_scale']), L,
                                            sel, float(grouped[h]), False))
                        ss.append(float(grouped[h]))
                    outs[pi] = dict(vars=vs, scales=ss, chans=[half, half])
                else:
                    t = self.conv(f"{pref}_l0", X, float(L['in_scale']), L, None,
                                  float(L['out_scale']), False)
                    outs[pi] = dict(vars=[t], scales=[float(L['out_scale'])], chans=[co])

            elif op in ('fasternet_block', 'fasternet_block_ct2d_add'):
                prev = outs[pi - 1]
                A, B = prev['vars']
                q0, q1 = prev['scales']
                nf_in = sum(prev['chans'])  # total channels of pass input
                half_in = prev['chans'][0]
                l0, l1, l2 = layers[0], layers[1], layers[2]
                ng = len(l0['group_input_channels'])
                # L0: grouped partial conv over first half (slice per 16-ch group)
                conv_vars = []
                for g, (c0, c1) in enumerate(l0['group_input_channels']):
                    if c1 <= half_in:
                        src, off, src_s = A, int(c0), q0
                    elif c0 >= half_in:
                        src, off, src_s = B, int(c0) - half_in, q1
                    else:
                        raise RuntimeError(f"{pref}: group crosses half boundary")
                    if off == 0 and (c1 - c0) == prev['chans'][0] and src is A or \
                       (src is B and off == 0 and (c1 - c0) == prev['chans'][1]):
                        g_in = src
                    else:
                        g_in = self.slice(f"{pref}_l0_slice{g}", src, off, int(c1 - c0),
                                          float(src_s))
                    co = int(l0['out_channels'])
                    sel = (g * 16, (g + 1) * 16)
                    conv_vars.append(self.conv(f"{pref}_l0_g{g}", g_in, float(src_s), l0,
                                               sel, float(l0['out_scale']), False))
                # copy input channels [half_in, nf_in) -> B (raw copy at q1)
                cat_ins = conv_vars + [B]
                t_part = self.concat(f"{pref}_l0_cat", cat_ins, float(l0['out_scale']))
                # L1: 1x1 expand + ReLU
                t_exp = self.conv(f"{pref}_l1", t_part, float(l1['in_scale']), l1, None,
                                  float(l1['out_scale']), True)
                # L2: 1x1 contract split in two halves, each with residual A/B
                grouped = l2.get('out_scale_grouped')
                single = l2.get('out_scale')
                res_sg = l2['residual']['scale_grouped']
                co = int(l2['out_channels'])
                half = co // 2
                adds, ascales = [], []
                for h in range(2):
                    sel = (h * half, (h + 1) * half)
                    o_s = float(grouped[h]) if grouped else float(single)
                    c = self.conv(f"{pref}_l2_h{h}", t_exp, float(l2['in_scale']), l2,
                                  sel, o_s, False)
                    a = self.add(f"{pref}_l2_res{h}", c, (A if h == 0 else B), o_s)
                    adds.append(a)
                    ascales.append(o_s)
                if grouped:
                    outs[pi] = dict(vars=adds, scales=ascales, chans=[half, half])
                else:
                    t_out = self.concat(f"{pref}_l2_cat", adds, float(single))
                    outs[pi] = dict(vars=[t_out], scales=[float(single)], chans=[co])

                if op == 'fasternet_block_ct2d_add':
                    l3 = layers[3]
                    t_in = outs[pi]['vars'][0]
                    skip_scale = float(l3['skip_add']['scale'])
                    skip_pass = {9: 5, 11: 2}[pi]
                    skip_tensor = outs[skip_pass]['vars'][0]
                    skip_ch = outs[skip_pass]['chans'][0]
                    co3 = int(l3['out_channels'])
                    grouped3 = l3.get('out_scale_grouped')
                    single3 = l3.get('out_scale')
                    if grouped3:
                        half3 = co3 // 2
                        half_skip = skip_ch // 2
                        ovs, oss = [], []
                        for h in range(2):
                            sel = (h * half3, (h + 1) * half3)
                            d = self.deconv(f"{pref}_l3_h{h}", t_in, l3, sel,
                                            float(grouped3[h]), False, False)
                            if half_skip == skip_ch and h == 0:
                                sk = skip_tensor
                            else:
                                sk = self.slice(f"{pref}_l3_skip{h}", skip_tensor,
                                                h * half_skip, half_skip, skip_scale)
                            o = self.add(f"{pref}_l3_add{h}", d, sk, float(grouped3[h]))
                            ovs.append(o)
                            oss.append(float(grouped3[h]))
                        outs[pi] = dict(vars=ovs, scales=oss,
                                        chans=[half3, half3])
                    else:
                        d = self.deconv(f"{pref}_l3", t_in, l3, None, float(single3),
                                        False, False)
                        if skip_ch == co3:
                            sk = skip_tensor
                        else:
                            sk = self.slice(f"{pref}_l3_skip", skip_tensor, 0, co3,
                                            skip_scale)
                        o = self.add(f"{pref}_l3_add", d, sk, float(single3))
                        outs[pi] = dict(vars=[o], scales=[float(single3)], chans=[co3])

            elif op == 'convnext_block_ct2d':
                prev = outs[pi - 1]
                X, qin = prev['vars'][0], prev['scales'][0]
                l0, l1, l2, l3 = layers
                t0 = self.conv(f"{pref}_l0", X, float(l0['in_scale']), l0, None,
                               float(l0['out_scale']), False)
                t1 = self.conv(f"{pref}_l1", t0, float(l1['in_scale']), l1, None,
                               float(l1['out_scale']), True)
                t2 = self.conv(f"{pref}_l2", t1, float(l2['in_scale']), l2, None,
                               float(l2['out_scale']), False)
                res_s = float(l2['residual']['scale'])
                out_s = float(l2['out_scale'])
                t3 = self.add(f"{pref}_resadd", t2, X, out_s)
                t4 = self.deconv(f"{pref}_l3", t3, l3, None, 0.0, True, True)
                outs[pi] = dict(vars=[t4], scales=[0.0], chans=[int(l3['out_channels'])])

            else:
                raise RuntimeError(f"unsupported pass op {op} (p{pi})")

        final = outs[len(passes) - 1]['vars'][0]
        self.lines.append(f'  auto final_out = {final};')
        return final


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(HERE, 'build', 'fsr4_timvx_gen.cc'))
    args = ap.parse_args()
    model = json.load(open(os.path.join(FSR4, 'model.json')))
    gen = Gen()
    gen.build(model)
    blob_decls = "\n".join(
        f'static const char {name}[] = "{b64}";' for name, b64 in BLOBS.items)
    body = "\n".join(gen.lines)
    src = f'''// generated by tools/npu/gen_fsr4_timvx.py - do not edit
#include "fsr4_builder.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

{blob_decls}

#define CK(v, label) do {{ if (!(v)) {{ fprintf(stderr, "[fsr4] BUILD FAILED at %s\\n", label); return 1; }} }} while (0)

static uint32_t rd32(const uint8_t* p) {{ return p[0] | (p[1] << 8) | (p[2] << 16) | (p[3] << 24); }}

int main(int argc, char** argv) {{
  uint32_t W = 1920, H = 1080;
  const char* out = "/tmp/fsr4_yingtian.nbg";
  for (int i = 1; i < argc; i++) {{
    if (!strcmp(argv[i], "--w") && i + 1 < argc) W = (uint32_t)atoi(argv[++i]);
    else if (!strcmp(argv[i], "--h") && i + 1 < argc) H = (uint32_t)atoi(argv[++i]);
    else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
    else {{ fprintf(stderr, "usage: %s [--w 1920] [--h 1080] [--out FILE.nbg]\\n", argv[0]); return 10; }}
  }}
  fsr4b::G B;
  if (!B.ok()) {{ fprintf(stderr, "[fsr4] context/graph create FAILED\\n"); return 2; }}
  printf("[fsr4] building graph W=%u H=%u\\n", W, H);
{body}
  auto fsh = final_out->GetShape();
  printf("[fsr4] BUILD ok ops=%d weights=%d out_shape=%ux%ux%ux%u\\n", B.nops, B.nweights,
         fsh[0], fsh[1], fsh[2], fsh[3]);
  size_t sz = 0;
  bool ok = B.g->CompileToBinary(nullptr, &sz);
  printf("[fsr4] SIZE status=%d size=%zu\\n", (int)ok, sz);
  if (!ok || sz < 12 || sz > 128u * 1024u * 1024u) {{
    fprintf(stderr, "[fsr4] size-only compile FAILED size=%zu\\n", sz);
    return 5;
  }}
  std::vector<uint8_t> buf(sz);
  size_t written = sz;
  ok = B.g->CompileToBinary(buf.data(), &written);
  printf("[fsr4] COMPILE status=%d written=%zu\\n", (int)ok, written);
  if (!ok || written < 12 || written > sz) {{
    fprintf(stderr, "[fsr4] compile FAILED\\n");
    return 6;
  }}
  buf.resize(written);
  FILE* f = fopen(out, "wb");
  if (!f) {{ perror("fopen out"); return 7; }}
  if (fwrite(buf.data(), 1, buf.size(), f) != buf.size()) {{ perror("fwrite"); fclose(f); return 8; }}
  fclose(f);
  printf("[fsr4] NBG magic=%.4s version=0x%08x product=0x%08x chip_model=0x%08x bytes=%zu out=%s\\n",
         (const char*)buf.data(), rd32(buf.data() + 4), rd32(buf.data() + 8),
         rd32(buf.data() + 12), buf.size(), out);
  return 0;
}}
'''
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        f.write(src)
    print(f"wrote {args.out}: {os.path.getsize(args.out)} bytes, {len(BLOBS.items)} blobs, "
          f"{gen.n} tensor statements")


if __name__ == '__main__':
    main()
