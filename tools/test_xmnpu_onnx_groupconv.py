#!/usr/bin/env python3
"""Device test: ONNX grouped / depthwise Conv (f16) and QLinearConv (int8)
through xmnpu_onnx_min.  The frontend expands block-diagonal dense weights so
the stock convSplitHW (group=1 only) executes them exactly.

Usage:
  tools/mlvenv/bin/python tools/test_xmnpu_onnx_groupconv.py --local-only
  tools/mlvenv/bin/python tools/test_xmnpu_onnx_groupconv.py [--only NAME]
"""
import argparse, os, shutil, sys
import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(WS, 'tools'))
import xmnpu_onnx_min as OM
import xmnpu_graph_compiler as GC
import test_xmnpu_onnx_conv as TC
import test_xmnpu_onnx_qconv as Q

DT_F16 = TC.DT_F16
DT_I8 = Q.DT_I8
DEV_DIR = '/data/local/tmp/fsr4_npu/xmnpu/onnxgroupconv'
DEV_LOCK = TC.DEV_LOCK


def conv_attrs_group(kh, kw, pad, group):
    return [TC.enc_attr_ints("pads", [pad, pad, pad, pad]),
            TC.enc_attr_ints("strides", [1, 1]),
            TC.enc_attr_ints("dilations", [1, 1]),
            TC.enc_attr_i("group", group),
            TC.enc_attr_ints("kernel_shape", [kh, kw])]


def expand_f16_w(w, group):
    """w [OC,Cg,KH,KW] -> dense [OC,C,KH,KW] with block-diagonal groups."""
    OC, Cg, KH, KW = w.shape
    C = Cg * group
    we = np.zeros((OC, C, KH, KW), dtype=w.dtype)
    OCg = OC // group
    for gi in range(group):
        we[gi * OCg:(gi + 1) * OCg, gi * Cg:(gi + 1) * Cg] = w[gi * OCg:(gi + 1) * OCg]
    return we


def group_conv_ref_nchw(x, w, pad, group, bias=None):
    """x [1,C,H,W] f16, w [OC,Cg,KH,KW] f16 -> [1,OC,OH,OW] f16."""
    C = x.shape[1]
    OC, Cg, KH, KW = w.shape
    OCg = OC // group
    outs = []
    for gi in range(group):
        xg = x[:, gi * Cg:(gi + 1) * Cg]
        wg = w[gi * OCg:(gi + 1) * OCg]
        yg = TC.conv_ref_nchw(xg, wg, pad, None)
        outs.append(yg)
    y = np.concatenate(outs, axis=1)
    if bias is not None:
        y = (y.astype(np.float32) + bias.astype(np.float32)[None, :, None, None]).astype(np.float16)
    return y


def make_f16_group(name, H, W, C, OC, KH, KW, pad, group, seed,
                   bias=False, relu=False):
    r = np.random.default_rng(seed)
    Cg = C // group
    x = r.integers(-1, 2, size=(1, C, H, W)).astype(np.float16)
    w = r.integers(-1, 2, size=(OC, Cg, KH, KW)).astype(np.float16)
    OH = H + 2 * pad - KH + 1
    OW = W + 2 * pad - KW + 1
    inits = [TC.enc_tensor("W", w, DT_F16, [OC, Cg, KH, KW])]
    if bias:
        b = r.integers(-2, 3, size=(OC,)).astype(np.float16)
        inits.append(TC.enc_tensor("B", b, DT_F16, [OC]))
    else:
        b = None
    y_ref = group_conv_ref_nchw(x, w, pad, group, b)
    cur = "Y"
    nodes = []
    ins = ["X", "W"] + (["B"] if bias else [])
    nodes.append(TC.enc_node("Conv", ins, [cur], conv_attrs_group(KH, KW, pad, group)))
    if relu:
        nodes.append(TC.enc_node("Relu", [cur], ["Z"]))
        y_ref = np.maximum(y_ref, np.float16(0))
        cur = "Z"
    model = TC.enc_model(nodes, inits,
                         [TC.enc_vi("X", [1, C, H, W], DT_F16)],
                         [TC.enc_vi(cur, [1, OC, OH, OW], DT_F16)])
    return dict(name=name, model=model, in_hex={"X": x.tobytes().hex()},
                expected_nhwc=y_ref.transpose(0, 2, 3, 1).tobytes(), in_n={})


def make_i8_group(name, H, W, C, OC, KH, KW, pad, group, seed,
                  per_channel=False, x_scale=0.13, y_scale=0.3):
    r = np.random.default_rng(seed)
    Cg = C // group
    x = r.integers(-8, 8, size=(1, C, H, W), dtype=np.int8)
    w = r.integers(-4, 4, size=(OC, Cg, KH, KW), dtype=np.int8)
    inits = [
        TC.enc_tensor("x_scale", np.array([x_scale], dtype=np.float32), 1, []),
        TC.enc_tensor("x_zp", np.array([0], dtype=np.int8), DT_I8, []),
        TC.enc_tensor("W", w, DT_I8, [OC, Cg, KH, KW]),
        TC.enc_tensor("y_scale", np.array([y_scale], dtype=np.float32), 1, []),
        TC.enc_tensor("y_zp", np.array([0], dtype=np.int8), DT_I8, []),
    ]
    if per_channel:
        ws = (0.017 * (np.arange(OC, dtype=np.float32) + 1.0)).astype(np.float32)
        inits.append(TC.enc_tensor("w_scale", ws, 1, [OC]))
        inits.append(TC.enc_tensor("w_zp", np.zeros(OC, dtype=np.int8), DT_I8, [OC]))
    else:
        ws = np.array([0.019], dtype=np.float32)
        inits.append(TC.enc_tensor("w_scale", ws, 1, []))
        inits.append(TC.enc_tensor("w_zp", np.array([0], dtype=np.int8), DT_I8, []))
    # independent reference: dense block-diagonal weight, NHWC int8 conv
    we = expand_f16_w(w, group)
    wref = we.transpose(0, 2, 3, 1)
    y_ref = Q.conv_i8_nhwc_ref(x[0].transpose(1, 2, 0), wref, x_scale, ws, y_scale, pad)
    nodes = [TC.enc_node("QLinearConv",
                         ["X", "x_scale", "x_zp", "W", "w_scale", "w_zp", "y_scale", "y_zp"],
                         ["Y"], conv_attrs_group(KH, KW, pad, group))]
    OH = H + 2 * pad - KH + 1
    OW = W + 2 * pad - KW + 1
    model = TC.enc_model(nodes, inits,
                         [TC.enc_vi("X", [1, C, H, W], DT_I8)],
                         [TC.enc_vi("Y", [1, OC, OH, OW], DT_I8)])
    return dict(name=name, model=model, in_hex={"X": x.tobytes().hex()},
                expected=y_ref.tobytes(), in_n={})


def make_cases():
    return [
        make_f16_group('dw_f16_k3p1_c16', 16, 16, 16, 16, 3, 3, 1, 16, seed=1),
        make_f16_group('dw_f16_k3p1_c32', 8, 16, 32, 32, 3, 3, 1, 32, seed=2),
        make_f16_group('dw_f16_k1p0_c16', 16, 16, 16, 16, 1, 1, 0, 16, seed=3),
        make_f16_group('dw_f16_bias_relu', 16, 16, 16, 16, 3, 3, 1, 16, seed=4,
                       bias=True, relu=True),
        make_f16_group('g2_f16_c32_oc32', 8, 8, 32, 32, 3, 3, 1, 2, seed=5),
        make_i8_group('dw_i8_pt_c16', 16, 16, 16, 16, 3, 3, 1, 16, seed=11),
        make_i8_group('dw_i8_pc_c16', 16, 16, 16, 16, 3, 3, 1, 16, seed=12,
                      per_channel=True),
        make_i8_group('g2_i8_pc_c32', 8, 8, 32, 32, 3, 3, 1, 2, seed=13,
                      per_channel=True),
    ]


def run_case(c, tmp, dev=True):
    name = c['name']
    d = os.path.join(tmp, name)
    os.makedirs(d, exist_ok=True)
    g = OM.parse_model(c['model'])
    fe = OM.Frontend(g, c['in_n'], c['in_hex'])
    ir = fe.run()
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    outn = ir['outputs'][0]
    exp = bytes(env[outn])
    ref = c['expected_nhwc'] if 'expected_nhwc' in c else c['expected']
    print('[%s] ir nodes=%d bufs=%d out=%s' % (name, len(ir['nodes']), len(comp['bufs']), outn))
    if exp[:len(ref)] != ref:
        nb = sum(1 for a, b in zip(exp[:len(ref)], ref) if a != b)
        print('  HOST-REF MISMATCH bytes=%d' % nb)
        return False
    print('  host interpret vs reference: OK (%d B)' % len(ref))
    if not dev:
        return True
    open(os.path.join(d, 'plan.xkg'), 'w').write(comp['plan'])
    in_files = []
    for bn, b in comp['bufs'].items():
        init = b['init']
        if not init.startswith('hex:'):
            continue
        raw = bytes.fromhex(init[4:])
        open(os.path.join(d, bn + '.bin'), 'wb').write(raw + b'\x00' * (b['size'] - len(raw)))
        in_files.append(bn)
    rem = DEV_DIR + '/' + name
    TC.adb('shell', 'mkdir -p ' + rem, check=False)
    TC.adb('push', TC.RUNNER, DEV_DIR + '/xmnpu_kgraph_run')
    TC.adb('push', TC.CONV_ELF, DEV_DIR + '/convSplitHW.elf')
    for fn, src in TC.TILE_ELFS.items():
        TC.adb('push', src, DEV_DIR + '/' + fn)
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
        print('  PASS (%d B)' % len(got))
        return True
    ng = min(len(got), len(exp))
    nd = sum(1 for a, b in zip(got[:ng], exp[:ng]) if a != b)
    print('  FAIL len=%d/%d ndiff=%d' % (len(got), len(exp), nd))
    ga = np.frombuffer(got[:ng], dtype=np.uint8); ea = np.frombuffer(exp[:ng], dtype=np.uint8)
    idx = np.flatnonzero(ga != ea)[:8]
    print('    first bytes:', [(int(i), int(ga[i]), int(ea[i])) for i in idx])
    for l in (r.stdout + r.stderr).splitlines()[:20]:
        print('   |', l)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--local-only', action='store_true')
    ap.add_argument('--only', default=None)
    a = ap.parse_args()
    tmp = '/tmp/xmnpu_onnx_groupconv'
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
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
