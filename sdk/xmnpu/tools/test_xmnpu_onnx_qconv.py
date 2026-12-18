#!/usr/bin/env python3
"""Device test: ONNX QLinearConv (int8, symmetric) through xmnpu_onnx_min.

Reference is an independent NumPy NHWC int8 conv with affine quantization.
Usage:
  tools/mlvenv/bin/python tools/test_xmnpu_onnx_qconv.py --local-only
  tools/mlvenv/bin/python tools/test_xmnpu_onnx_qconv.py [--only NAME]
"""
import argparse, os, shutil, subprocess, sys
import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(WS, 'tools'))
import xmnpu_onnx_min as OM
import xmnpu_graph_compiler as GC
import test_xmnpu_onnx_conv as TC

ADB = TC.ADB
SERIAL = TC.SERIAL
RUNNER = TC.RUNNER
CONV_ELF = TC.CONV_ELF
DEV_DIR = '/data/local/tmp/fsr4_npu/xmnpu/onnxqconv'
DEV_LOCK = TC.DEV_LOCK
DT_I8 = 3


def enc_node(op, ins, outs, attrs=()):
    return TC.enc_node(op, ins, outs, attrs)


def qconv_attrs(kh, kw, pad, group=1):
    return [TC.enc_attr_ints("pads", [pad, pad, pad, pad]),
            TC.enc_attr_ints("strides", [1, 1]),
            TC.enc_attr_ints("dilations", [1, 1]),
            TC.enc_attr_i("group", group),
            TC.enc_attr_ints("kernel_shape", [kh, kw])]


def conv_i8_nhwc_ref(x, w, x_scale, w_scales, y_scale, pad, bias=None):
    """x [H,W,C] int8, w [OC,KH,KW,C] int8 -> [OH,OW,OC] int8."""
    H, W, C = x.shape
    OC, KH, KW, _ = w.shape
    Hp, Wp = H + 2 * pad, W + 2 * pad
    OH, OW = Hp - KH + 1, Wp - KW + 1
    xp = np.zeros((Hp, Wp, C), dtype=np.int64)
    xp[pad:pad + H, pad:pad + W] = x.astype(np.int64)
    wi = w.astype(np.int64)
    acc = np.zeros((OH, OW, OC), dtype=np.int64)
    for kh in range(KH):
        for kw in range(KW):
            acc += xp[kh:kh + OH, kw:kw + OW, :] @ wi[:, kh, kw, :].T
    sc = np.asarray(w_scales, dtype=np.float64)
    if sc.ndim == 0:
        real = acc.astype(np.float64) * (float(x_scale) * float(sc))
    else:
        real = acc.astype(np.float64) * (float(x_scale) * sc[None, None, :])
    if bias is not None:
        real = real + np.asarray(bias, dtype=np.float64)
    y = np.clip(np.rint(real * (1.0 / float(y_scale))), -128, 127).astype(np.int8)
    return y


def conv_i8_nhwc_group_ref(x, wg, group, x_scale, w_scales, y_scale, pad, bias=None):
    """x [H,W,C] int8, wg [OC,C/group,KH,KW] int8 -> [OH,OW,OC] int8 (group conv)."""
    H, W, C = x.shape
    OC, Cg, KH, KW = wg.shape
    assert Cg * group == C and OC % group == 0
    OCg = OC // group
    wi = wg.astype(np.int64)
    acc = np.zeros((H + 2 * pad - KH + 1, W + 2 * pad - KW + 1, OC), dtype=np.int64)
    for gi in range(group):
        # reuse the dense reference per group slice
        xs = np.ascontiguousarray(x[:, :, gi * Cg:(gi + 1) * Cg])
        # dense ref expects w as [OCg,KH,KW,Cg]
        wsg = wi[gi * OCg:(gi + 1) * OCg].transpose(0, 2, 3, 1)
        # recompute accumulator with no final quantization: call a helper copy
        Hp, Wp = H + 2 * pad, W + 2 * pad
        xp = np.zeros((Hp, Wp, Cg), dtype=np.int64)
        xp[pad:pad + H, pad:pad + W] = xs.astype(np.int64)
        for kh in range(KH):
            for kw in range(KW):
                acc[:, :, gi * OCg:(gi + 1) * OCg] += \
                    xp[kh:kh + acc.shape[0], kw:kw + acc.shape[1], :] @ wsg[:, kh, kw, :].T
    sc = np.asarray(w_scales, dtype=np.float64)
    if sc.ndim == 0:
        real = acc.astype(np.float64) * (float(x_scale) * float(sc))
    else:
        real = acc.astype(np.float64) * (float(x_scale) * sc[None, None, :])
    if bias is not None:
        real = real + np.asarray(bias, dtype=np.float64)
    return np.clip(np.rint(real * (1.0 / float(y_scale))), -128, 127).astype(np.int8)


def make_qconv(name, H, W, C, OC, KH, KW, pad, seed, per_channel=False,
               oc32=False, chain=False, y_scale=0.3, x_scale=0.13, group=1,
               bias=None, pc_step=0.017):
    r = np.random.default_rng(seed)
    x = r.integers(-8, 8, size=(1, C, H, W), dtype=np.int8)
    Cg = C // group
    w = r.integers(-4, 4, size=(OC, Cg, KH, KW), dtype=np.int8)
    inits = [
        TC.enc_tensor("x_scale", np.array([x_scale], dtype=np.float32), 1, []),
        TC.enc_tensor("x_zp", np.array([0], dtype=np.int8), DT_I8, []),
        TC.enc_tensor("W", w, DT_I8, [OC, Cg, KH, KW]),
        TC.enc_tensor("y_scale", np.array([y_scale], dtype=np.float32), 1, []),
        TC.enc_tensor("y_zp", np.array([0], dtype=np.int8), DT_I8, []),
    ]
    if per_channel:
        ws = (pc_step * (np.arange(OC, dtype=np.float32) + 1.0)).astype(np.float32)
        inits.append(TC.enc_tensor("w_scale", ws, 1, [OC]))
        wzp = np.zeros(OC, dtype=np.int8)
        inits.append(TC.enc_tensor("w_zp", wzp, DT_I8, [OC]))
    else:
        ws = np.array([0.019], dtype=np.float32)
        inits.append(TC.enc_tensor("w_scale", ws, 1, []))
        inits.append(TC.enc_tensor("w_zp", np.array([0], dtype=np.int8), DT_I8, []))
    qins = ["X", "x_scale", "x_zp", "W", "w_scale", "w_zp", "y_scale", "y_zp"]
    bvals = None
    if bias is not None:
        if bias == 'scalar':
            bvals = np.array([7], dtype=np.int32)
        elif bias == 'pc':
            bvals = r.integers(-21, 21, size=(OC,)).astype(np.int32)
        else:
            raise ValueError(bias)
        inits.append(TC.enc_tensor("B", bvals, 6, [int(bvals.size)]))
        qins.append("B")
    nodes = [enc_node("QLinearConv", qins, ["Y"], qconv_attrs(KH, KW, pad, group))]
    if group == 1:
        wref = w.transpose(0, 2, 3, 1)
        y_ref = conv_i8_nhwc_ref(x[0].transpose(1, 2, 0), wref, x_scale, ws, y_scale, pad,
                                 None if bvals is None else bvals.astype(np.float64))
    else:
        y_ref = conv_i8_nhwc_group_ref(x[0].transpose(1, 2, 0), w, group, x_scale, ws,
                                       y_scale, pad,
                                       None if bvals is None else bvals.astype(np.float64))
    cur = "Y"
    if chain:
        OC2, KH2, KW2, pad2 = OC, KH, KW, pad
        w2 = r.integers(-4, 4, size=(OC2, OC // 1, KH2, KW2), dtype=np.int8)
        inits.append(TC.enc_tensor("W2", w2, DT_I8, [OC2, OC, KH2, KW2]))
        nodes.append(enc_node("QLinearConv",
                              ["Y", "x_scale", "x_zp", "W2", "w_scale", "w_zp",
                               "y_scale", "y_zp"], ["Y2"], qconv_attrs(KH2, KW2, pad2, 1)))
        y_ref = conv_i8_nhwc_ref(y_ref, w2.transpose(0, 2, 3, 1), x_scale, ws, y_scale, pad2)
        cur = "Y2"
    model = TC.enc_model(nodes, inits,
                         [TC.enc_vi("X", [1, C, H, W], DT_I8)],
                         [TC.enc_vi(cur, [1, OC, H, W], DT_I8)])
    return dict(name=name, model=model, in_hex={"X": x.tobytes().hex()},
                expected=y_ref.tobytes(), in_n={})


def make_cases():
    cases = [
        make_qconv('qconv_pt', 16, 16, 16, 16, 3, 3, 1, seed=11),
        # note: stock convSplitHW i8 requires OC=8 or OC%16==0 (OC=18 fails; see notes/xmnpu-conv-raw.md)
        make_qconv('qconv_pc', 16, 16, 16, 8, 3, 3, 1, seed=12, per_channel=True),
        make_qconv('qconv_oc32_pc', 16, 16, 16, 32, 3, 3, 1, seed=13, per_channel=True),
        make_qconv('qconv_chain', 16, 16, 16, 16, 3, 3, 1, seed=14, chain=True),
        # i8 1x1 accepts arbitrary C (device probe 2026-12-17: 4/8/24/48/64/128 pass)
        make_qconv('qconv_1x1_c24', 8, 8, 24, 16, 1, 1, 0, seed=15),
        # i8 group conv expansion: block-diagonal weights, C=16/32 3x3 allowed
        make_qconv('qconv_g2_16', 16, 16, 16, 16, 3, 3, 1, seed=16, group=2),
        make_qconv('qconv_g2_c32_oc16', 16, 16, 32, 16, 3, 3, 1, seed=17, group=2),
        make_qconv('qconv_g4_c32', 16, 16, 32, 32, 3, 3, 1, seed=18, group=4),
        make_qconv('qconv_dw_pc', 16, 16, 16, 16, 3, 3, 1, seed=19, group=16,
                   per_channel=True),
        make_qconv('qconv_g2_1x1_c24', 8, 8, 24, 16, 1, 1, 0, seed=20, group=2),
        # SDP per-OC array chunking beyond 32 channels (new chunked layout)
        make_qconv('qconv_pc_oc64', 16, 16, 16, 64, 3, 3, 1, seed=21, per_channel=True,
                   x_scale=0.125, y_scale=0.25, pc_step=0.015625),
        make_qconv('qconv_pc_oc128', 8, 8, 16, 128, 3, 3, 1, seed=22, per_channel=True,
                   x_scale=0.125, y_scale=0.25, pc_step=0.015625),
        make_qconv('qconv_pc_oc224', 8, 8, 16, 224, 3, 3, 1, seed=28, per_channel=True,
                   x_scale=0.125, y_scale=0.25, pc_step=0.015625),
        # bias folding: per-tensor xs + scalar bias -> p17=5
        make_qconv('qconv_bias_pt_scalar', 16, 16, 16, 16, 3, 3, 1, seed=23,
                   bias='scalar', x_scale=0.125, y_scale=0.25, pc_step=0.015625),
        # per-tensor xs + per-channel bias -> p17=6 (xb array)
        make_qconv('qconv_bias_pt_pc', 16, 16, 16, 16, 3, 3, 1, seed=24,
                   bias='pc', x_scale=0.125, y_scale=0.25, pc_step=0.015625),
        # per-channel xs + scalar bias -> p17=7 with scalar xb
        make_qconv('qconv_bias_pc_scalar_oc64', 8, 8, 16, 64, 3, 3, 1, seed=29,
                   per_channel=True, bias='scalar', x_scale=0.125, y_scale=0.25, pc_step=0.015625),
        # per-channel xs + per-channel bias -> p17=8 (chunk-interleaved xs/xb)
        make_qconv('qconv_bias_pc_oc64', 8, 8, 16, 64, 3, 3, 1, seed=25,
                   per_channel=True, bias='pc', x_scale=0.125, y_scale=0.25, pc_step=0.015625),
        # per-channel xs + per-channel bias -> p17=8
        make_qconv('qconv_bias_pc_oc16', 16, 16, 16, 16, 3, 3, 1, seed=26,
                   per_channel=True, bias='pc', x_scale=0.125, y_scale=0.25, pc_step=0.015625),
        # group conv + per-channel bias
        make_qconv('qconv_g2_bias_pc', 16, 16, 16, 16, 3, 3, 1, seed=27, group=2,
                   per_channel=True, bias='pc', x_scale=0.125, y_scale=0.25, pc_step=0.015625),
    ]
    return cases


def run_case(c, tmp, dev=True):
    name = c['name']
    d = os.path.join(tmp, name)
    os.makedirs(d, exist_ok=True)
    g = OM.parse_model(c['model'])
    ir = OM.Frontend(g, c['in_n'], c['in_hex']).run()
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    outn = ir['outputs'][0]
    exp = bytes(env[outn])
    ref = c['expected']
    print('[%s] nodes=%d bufs=%d out=%s' % (name, len(ir['nodes']), len(comp['bufs']), outn))
    if exp[:len(ref)] != ref:
        nb = sum(1 for a, b in zip(exp[:len(ref)], ref) if a != b)
        print('  HOST-REF MISMATCH bytes=%d' % nb)
        return False
    print('  host interpret vs NHWC reference: OK (%d B)' % len(ref))
    if not dev:
        return True
    open(os.path.join(d, 'plan.xkg'), 'w').write(comp['plan'])
    in_files = []
    for bn, b in comp['bufs'].items():
        if not b['init'].startswith('hex:'):
            continue
        raw = bytes.fromhex(b['init'][4:])
        open(os.path.join(d, bn + '.bin'), 'wb').write(raw + b'\x00' * (b['size'] - len(raw)))
        in_files.append(bn)
    rem = DEV_DIR + '/' + name
    TC.adb('shell', 'mkdir -p ' + rem, check=False)
    TC.adb('push', RUNNER, DEV_DIR + '/xmnpu_kgraph_run')
    TC.adb('push', CONV_ELF, DEV_DIR + '/convSplitHW.elf')
    TC.adb('push', os.path.join(d, 'plan.xkg'), rem + '/plan.xkg')
    args = []
    for bn in in_files:
        TC.adb('push', os.path.join(d, bn + '.bin'), rem + '/' + bn + '.bin')
        args += ['--in-file', '%s:%s.bin' % (bn, bn)]
    args += ['--out-file', '%s:out_%s.bin' % (outn, outn)]
    sh = ('su -c "{ flock -x 0; cd %s && LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 '
          'timeout 20 ../xmnpu_kgraph_run --plan plan.xkg --elf-dir .. %s; } 0< %s"'
          % (rem, ' '.join(args), DEV_LOCK))
    r = TC.adb('shell', sh, check=False)
    gotp = os.path.join(d, 'out_%s.bin' % outn)
    if os.path.exists(gotp):
        os.remove(gotp)
    TC.adb('pull', rem + '/out_%s.bin' % outn, gotp, check=False)
    if not os.path.exists(gotp):
        print('  FAIL no pull')
        print('  ' + '\n  '.join((r.stdout + r.stderr).splitlines()[:20]))
        return False
    got = open(gotp, 'rb').read()
    if got == exp:
        print('  [%s] %s PASS (%d B)' % (name, outn, len(got)))
        return True
    ng = min(len(got), len(exp))
    nd = sum(1 for a, b in zip(got[:ng], exp[:ng]) if a != b)
    print('  [%s] %s FAIL len=%d/%d ndiff=%d' % (name, outn, len(got), len(exp), nd))
    ga = np.frombuffer(got[:ng], dtype=np.uint8); ea = np.frombuffer(exp[:ng], dtype=np.uint8)
    idx = np.flatnonzero(ga != ea)[:8]
    print('    first bytes:', [(int(i), int(ga[i]), int(ea[i])) for i in idx])
    for l in (r.stdout + r.stderr).splitlines()[:20]:
        print('   |', l)
    return False


def check_sdp_limits():
    """Offline checks: per-OC SDP arrays beyond the 256-float s4 TMA box fail clearly."""
    ok = True
    # OC=96, p17=8 -> chunks=3, 2 arrays -> 16+32*3*2=208 floats: valid
    c = make_qconv('limit_oc96_bias_pc', 8, 8, 16, 96, 3, 3, 1, seed=30,
                   per_channel=True, bias='pc', x_scale=0.125, y_scale=0.25, pc_step=0.015625)
    g = OM.parse_model(c['model'])
    ir = OM.Frontend(g, c['in_n'], c['in_hex']).run()
    comp = GC.compile_graph(ir)
    nd = ir['nodes'][0]
    print('[limit] OC=96 pc+bias: n_sdp=%d floats nodes=%d' %
          (len(comp['bufs'][nd['out'] + '__sdp']['init']) // 8, len(ir['nodes'])))
    # OC=128, p17=8 -> chunks=4 -> 16+32*4*2=272 floats > 256: must fail clearly
    c = make_qconv('limit_oc128_bias_pc', 8, 8, 16, 128, 3, 3, 1, seed=31,
                   per_channel=True, bias='pc', x_scale=0.125, y_scale=0.25, pc_step=0.015625)
    g = OM.parse_model(c['model'])
    ir = OM.Frontend(g, c['in_n'], c['in_hex']).run()
    try:
        GC.compile_graph(ir)
        print('[limit] OC=128 pc+bias: FAIL (compiled, expected SDP box error)')
        ok = False
    except SystemExit as e:
        msg = str(e)
        if '272' in msg and '256' in msg and 'SDP' in msg:
            print('[limit] OC=128 pc+bias: expected error OK:', msg)
        else:
            print('[limit] OC=128 pc+bias: unexpected error:', msg)
            ok = False
    # make_sdp direct: p17=8 OC=128 must raise ValueError from sdp_plan
    try:
        GC.CO.make_sdp('i8', xs=[0.1] * 128, xb=[0.2] * 128, p17=8, OC=128)
        print('[limit] make_sdp p17=8 OC=128: FAIL (no error)')
        ok = False
    except ValueError as e:
        print('[limit] make_sdp p17=8 OC=128: expected ValueError OK')
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--local-only', action='store_true')
    ap.add_argument('--only', default=None)
    a = ap.parse_args()
    tmp = '/tmp/xmnpu_onnx_qconv'
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    if not check_sdp_limits():
        print('RESULT SDP-LIMIT FAIL')
        return 1
    cases = make_cases()
    if a.only:
        cases = [c for c in cases if a.only in c['name']]
    ok = 0
    for c in cases:
        if run_case(c, tmp, dev=not a.local_only):
            ok += 1
    print('RESULT %d/%d' % (ok, len(cases)))
    return 0 if ok == len(cases) or a.local_only else 1


if __name__ == '__main__':
    sys.exit(main())
