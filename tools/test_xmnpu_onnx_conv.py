#!/usr/bin/env python3
"""Device test: ONNX frontend Conv (f16) through xmnpu_onnx_min + graph compiler.

Builds ONNX models without the `onnx` package (tiny encoder from xmnpu_onnx_min),
runs Frontend -> IR -> plan, compares device output buffers with the numpy
interpretation AND an independent NCHW numpy reference.

Usage:
  tools/test_xmnpu_onnx_conv.py --local-only
  tools/test_xmnpu_onnx_conv.py [--only NAME]
"""
import argparse, os, shutil, subprocess, sys
import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(WS, 'tools'))
import xmnpu_onnx_min as OM
import xmnpu_graph_compiler as GC

ADB = os.environ.get('ADB', '/usr/bin/adb')
SERIAL = os.environ.get('SERIAL', '192.168.233.158:5555')
RUNNER = os.path.join(WS, 'tools/npu/out/xmnpu_kgraph_run')
CONV_ELF = os.path.join(WS, 'artifacts/xmnpu/conv_raw/conv_16x16_c16_oc16_3x3_f16.elf')
TILE_ELFS = {
    'demo_add_f16_add.elf': os.path.join(WS, 'artifacts/xmnpu/tile/elfs/demo_add_f16_add.elf'),
    'demo_add_f16_max.elf': os.path.join(WS, 'artifacts/xmnpu/tile/elfs/demo_add_f16_max.elf'),
    'demo_add_f16_copy.elf': os.path.join(WS, 'artifacts/xmnpu/tile/elfs/demo_add_f16_copy.elf'),
}
DEV_DIR = '/data/local/tmp/fsr4_npu/xmnpu/onnxconv'
DEV_LOCK = '/data/local/tmp/fsr4_npu/.devlock'


# ---------- ONNX protobuf encoder (reusing OM wire helpers) ----------
def enc_tensor(name, arr, dt, dims):
    raw = np.ascontiguousarray(arr).tobytes()
    return b''.join([b''.join(OM._fv(1, int(d)) for d in dims),
                     OM._fv(2, int(dt)), OM._fb(8, name.encode()), OM._fb(9, raw)])


def enc_attr_ints(name, vals):
    return b''.join([OM._fb(1, name.encode()),
                     OM._fb(8, b''.join(OM._ev(int(v) & 0xFFFFFFFFFFFFFFFF) for v in vals)),
                     OM._fv(20, 7)])


def enc_attr_i(name, v):
    return b''.join([OM._fb(1, name.encode()), OM._fv(3, int(v) & 0xFFFFFFFFFFFFFFFF),
                     OM._fv(20, 2)])


def enc_attr_s(name, s):
    return b''.join([OM._fb(1, name.encode()), OM._fb(4, s.encode()), OM._fv(20, 3)])


def enc_node(op, ins, outs, attrs=()):
    parts = [b''.join(OM._fb(1, x.encode()) for x in ins if x),
             b''.join(OM._fb(2, x.encode()) for x in outs)]
    for a in attrs:
        parts.append(OM._fb(5, a))
    parts.append(OM._fb(4, op.encode()))
    return b''.join(parts)


def enc_vi(name, dims, elem_type):
    shape = b''.join(OM._fb(1, OM._fv(1, int(d))) for d in dims)
    tensor = OM._fv(1, elem_type) + OM._fb(2, shape)
    ttype = OM._fb(1, tensor)
    return OM._fb(1, name.encode()) + OM._fb(2, ttype)


def enc_model(nodes, inits, inputs, outputs):
    g = b''.join([b''.join(OM._fb(1, n) for n in nodes),
                  OM._fb(2, b"xmnpu_onnx_conv_test"),
                  b''.join(OM._fb(5, t) for t in inits),
                  b''.join(OM._fb(11, v) for v in inputs),
                  b''.join(OM._fb(12, v) for v in outputs)])
    return OM._fv(1, 8) + OM._fb(7, g)


DT_F16 = 10


def conv_attrs(kh, kw, pad):
    return [enc_attr_ints("pads", [pad, pad, pad, pad]),
            enc_attr_ints("strides", [1, 1]),
            enc_attr_ints("dilations", [1, 1]),
            enc_attr_i("group", 1),
            enc_attr_ints("kernel_shape", [kh, kw])]


def conv_ref_nchw(x_nchw, w_occk, pad, bias=None):
    """Independent NCHW numpy reference: x [1,C,H,W], w [OC,C,KH,KW]."""
    x = x_nchw.astype(np.float32)
    w = w_occk.astype(np.float32)
    N, C, H, W = x.shape
    OC, _, KH, KW = w.shape
    xp = np.zeros((N, C, H + 2 * pad, W + 2 * pad), dtype=np.float32)
    xp[:, :, pad:pad + H, pad:pad + W] = x
    OH, OW = H + 2 * pad - KH + 1, W + 2 * pad - KW + 1
    acc = np.zeros((N, OC, OH, OW), dtype=np.float32)
    for oc in range(OC):
        for kh in range(KH):
            for kw in range(KW):
                acc[:, oc] += np.einsum('nchw, c->nhw',
                                        xp[:, :, kh:kh + OH, kw:kw + OW], w[oc, :, kh, kw])
    if bias is not None:
        acc += bias.astype(np.float32)[None, :, None, None]
    return acc.astype(np.float16)


def nhwc_hex(arr_nchw_f16):
    a = np.ascontiguousarray(arr_nchw_f16.transpose(0, 2, 3, 1))
    return a.tobytes().hex()


def build_case(name, H, W, C, OC, KH, KW, pad, seed, bias=False, relu=False,
               chain=None, add_const=False):
    r = np.random.default_rng(seed)
    x = r.integers(-1, 2, size=(1, C, H, W)).astype(np.float16)
    w = r.integers(-1, 2, size=(OC, C, KH, KW)).astype(np.float16)
    b = r.integers(-2, 3, size=(OC,)).astype(np.float16) if bias else None
    OH = H + 2 * pad - KH + 1
    OW = W + 2 * pad - KW + 1
    inits = [enc_tensor("W", w, DT_F16, [OC, C, KH, KW])]
    nodes = []
    ins = ["X", "W"] + (["B"] if bias else [])
    cur = "Y"
    nodes.append(enc_node("Conv", ins, [cur], conv_attrs(KH, KW, pad)))
    if bias:
        inits.append(enc_tensor("B", b, DT_F16, [OC]))
    y_ref = conv_ref_nchw(x, w, pad, b)
    if relu:
        nodes.append(enc_node("Relu", [cur], ["Z"]))
        y_ref = np.maximum(y_ref, np.float16(0))
        cur = "Z"
    if chain:
        W2, OC2, KH2, KW2, pad2, b2 = chain
        w2 = r.integers(-1, 2, size=(OC2, OC, KH2, KW2)).astype(np.float16)
        inits.append(enc_tensor("W2", w2, DT_F16, [OC2, OC, KH2, KW2]))
        ins2 = [cur, "W2"]
        if b2 is not None:
            inits.append(enc_tensor("B2", b2, DT_F16, [OC2]))
            ins2.append("B2")
        nodes.append(enc_node("Conv", ins2, ["Y2"], conv_attrs(KH2, KW2, pad2)))
        y_ref = conv_ref_nchw(y_ref, w2, pad2, b2)
        cur = "Y2"
        OH = y_ref.shape[2]; OW = y_ref.shape[3]; OC = OC2
    if add_const:
        cst = r.integers(-2, 3, size=(1, OH, OW, OC)).astype(np.float16)
        inits.append(enc_tensor("C", cst, DT_F16, [1, OH, OW, OC]))
        nodes.append(enc_node("Add", [cur, "C"], ["OUT"]))
        y_ref = (y_ref.astype(np.float32) +
                 cst.astype(np.float32).transpose(0, 3, 1, 2).astype(np.float32)).astype(np.float16)
        cur = "OUT"
    model = enc_model(nodes, inits,
                      [enc_vi("X", [1, C, H, W], DT_F16)],
                      [enc_vi(cur, [1, OC, OH, OW], DT_F16)])
    # in_hex follows ONNX NCHW semantics; conv_input transposes host-side to NHWC
    in_hex = {"X": x.tobytes().hex()}
    return dict(name=name, model=model, in_hex=in_hex,
                expected_nhwc=y_ref.transpose(0, 2, 3, 1).tobytes(),
                in_n={})


def make_cases():
    cases = []
    cases.append(build_case('conv_k3_p1', 16, 16, 16, 16, 3, 3, 1, seed=1))
    cases.append(build_case('conv_bias_relu', 16, 16, 16, 16, 3, 3, 1, seed=2,
                            bias=True, relu=True))
    # NOTE: second Conv input channels must be C=16 (stock convSplitHW 1x1 with C=8
    # gave garbled output in the first attempt); keep OC1=C2=16 here.
    cases.append(build_case('conv_chain_relu_conv', 8, 16, 16, 16, 3, 3, 1, seed=3,
                            relu=True, chain=(np.zeros(0), 16, 1, 1, 0, None)))
    cases.append(build_case('conv_1x1_add_const', 8, 16, 16, 8, 1, 1, 0, seed=4,
                            add_const=True))
    # C>16 f16 weight layout regression ([C/16][KH][KW][OC][16], 2026-12-17)
    cases.append(build_case('conv_3x3_c32_oc16', 16, 16, 32, 16, 3, 3, 1, seed=5))
    cases.append(build_case('conv_3x3_c32_oc8', 8, 8, 32, 8, 3, 3, 1, seed=6))
    cases.append(build_case('conv_1x1_c32', 8, 8, 32, 16, 1, 1, 0, seed=7))
    # OC tail-path rule: OC in {1,2,4,8} or OC%16==0 (OC=4 verified 2026-12-17)
    cases.append(build_case('conv_3x3_oc4', 8, 8, 16, 4, 3, 3, 1, seed=8))
    # f16 C>32 regression (C%16==0 accepted; device sweep C=48/64 passed)
    cases.append(build_case('conv_3x3_c64_oc16', 8, 8, 64, 16, 3, 3, 1, seed=9))
    return cases


def adb(*a, check=True):
    r = subprocess.run([ADB, '-s', SERIAL, *a], capture_output=True, text=True)
    if check and r.returncode != 0:
        print('ADB FAIL', a, r.stdout[-500:], r.stderr[-500:])
    return r


def run_case(c, tmp, dev=True):
    name = c['name']
    d = os.path.join(tmp, name)
    os.makedirs(d, exist_ok=True)
    g = OM.parse_model(c['model'])
    fe = OM.Frontend(g, c['in_n'], c['in_hex'])
    ir = fe.run()
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    exp = {n: bytes(env[n]) for n in ir['outputs']}
    # independent numpy check of host interpreter result (first output)
    outn = ir['outputs'][0]
    got_exp = np.frombuffer(exp[outn], dtype=np.uint8)
    ref = np.frombuffer(c['expected_nhwc'], dtype=np.uint8)
    print('[%s] ir nodes=%d bufs=%d out=%s' % (name, len(ir['nodes']), len(comp['bufs']), outn))
    if got_exp[:len(ref)].tobytes() != ref.tobytes():
        nb = int(np.sum(got_exp[:len(ref)] != ref))
        print('  HOST-REF MISMATCH bytes=%d' % nb)
        return False
    else:
        print('  host interpret vs NCHW reference: OK (%d B)' % len(ref))
    if not dev:
        return True
    open(os.path.join(d, 'plan.xkg'), 'w').write(comp['plan'])
    # write zero-padded input files for all hex buffers
    in_files = []
    for bn, b in comp['bufs'].items():
        init = b['init']
        if not init.startswith('hex:'):
            continue
        raw = bytes.fromhex(init[4:])
        pad = raw + b'\x00' * (b['size'] - len(raw))
        p = os.path.join(d, bn + '.bin')
        open(p, 'wb').write(pad)
        in_files.append(bn)
    rem = DEV_DIR + '/' + name
    adb('shell', 'mkdir -p ' + rem, check=False)
    adb('push', RUNNER, DEV_DIR + '/xmnpu_kgraph_run')
    adb('push', CONV_ELF, DEV_DIR + '/convSplitHW.elf')
    for fn, src in TILE_ELFS.items():
        adb('push', src, DEV_DIR + '/' + fn)
    adb('push', os.path.join(d, 'plan.xkg'), rem + '/plan.xkg')
    args = []
    for bn in in_files:
        adb('push', os.path.join(d, bn + '.bin'), rem + '/' + bn + '.bin')
        args += ['--in-file', '%s:%s.bin' % (bn, bn)]
    outs = list(ir['outputs'])
    for n in outs:
        args += ['--out-file', '%s:out_%s.bin' % (n, n)]
    sh = ('su -c "{ flock -x 0; cd %s && LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 '
          'timeout 20 ../xmnpu_kgraph_run --plan plan.xkg --elf-dir .. %s; } 0< %s"'
          % (rem, ' '.join(args), DEV_LOCK))
    r = adb('shell', sh, check=False)
    lines = [l for l in (r.stdout + r.stderr).splitlines() if l.strip()]
    ok = True
    for n in outs:
        gotp = os.path.join(d, 'out_%s.bin' % n)
        if os.path.exists(gotp):
            os.remove(gotp)
        adb('pull', rem + '/out_%s.bin' % n, gotp, check=False)
        if not os.path.exists(gotp):
            print('  [%s] FAIL no pull' % n); ok = False; continue
        got = open(gotp, 'rb').read()
        if got == exp[n]:
            print('  [%s] %s PASS (%d B)' % (name, n, len(got)))
        else:
            ok = False
            ng = min(len(got), len(exp[n]))
            nd = sum(1 for a, b in zip(got[:ng], exp[n][:ng]) if a != b)
            print('  [%s] %s FAIL len=%d/%d ndiff=%d' % (name, n, len(got), len(exp[n]), nd))
            ga = np.frombuffer(got[:ng], dtype=np.uint8); ea = np.frombuffer(exp[n][:ng], dtype=np.uint8)
            idx = np.flatnonzero(ga != ea)[:8]
            print('    first bytes:', [(int(i), int(ga[i]), int(ea[i])) for i in idx])
    if not ok:
        for l in lines[:20]:
            print('   |', l)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--local-only', action='store_true')
    ap.add_argument('--only', default=None)
    a = ap.parse_args()
    tmp = '/tmp/xmnpu_onnx_conv'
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
