#!/usr/bin/env python3
"""Device test: ONNX frontend Gather through xmnpu_onnx_min + graph compiler.

Builds ONNX models without the `onnx` package, runs Frontend -> IR -> plan,
compares the device output buffers with the host interpretation AND an
independent numpy reference.

Gather data is a runtime NCHW input (in_hex = plain NCHW bytes), so the
frontend uses nhwc=False and physical axis == ONNX axis.

Usage:
  tools/test_xmnpu_onnx_gather.py --local-only
  tools/test_xmnpu_onnx_gather.py [--only NAME]
"""
import argparse, os, shutil, subprocess, sys
import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(WS, 'tools'))
import xmnpu_onnx_min as OM
import xmnpu_graph_compiler as GC
import test_xmnpu_onnx_conv as TC

ADB = os.environ.get('ADB', '/usr/bin/adb')
SERIAL = os.environ.get('SERIAL', '192.168.233.158:5555')
RUNNER = os.path.join(WS, 'tools/npu/out/xmnpu_kgraph_run')
GATHER_ELF = os.path.join(WS, 'artifacts/mac-analysis/kernels/elf30_gatherFloat.elf')
CONV_ELF = os.path.join(WS, 'artifacts/xmnpu/conv_raw/conv_16x16_c16_oc16_3x3_f16.elf')
DEV_DIR = '/data/local/tmp/fsr4_npu/xmnpu/onnxgather'
DEV_LOCK = '/data/local/tmp/fsr4_npu/.devlock'


# ---------- ONNX protobuf encoder ----------
def enc_tensor(name, arr, dt, dims):
    raw = np.ascontiguousarray(arr).tobytes()
    return b''.join([b''.join(OM._fv(1, int(d)) for d in dims),
                     OM._fv(2, int(dt)), OM._fb(8, name.encode()), OM._fb(9, raw)])


def enc_attr_i(name, v):
    return b''.join([OM._fb(1, name.encode()), OM._fv(3, int(v) & 0xFFFFFFFFFFFFFFFF),
                     OM._fv(20, 2)])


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
                  OM._fb(2, b"xmnpu_onnx_gather_test"),
                  b''.join(OM._fb(5, t) for t in inits),
                  b''.join(OM._fb(11, v) for v in inputs),
                  b''.join(OM._fb(12, v) for v in outputs)])
    return OM._fv(1, 8) + OM._fb(7, g)


DT_ONNX = {'f16': 10, 'i8': 3, 'u8': 2}
NP_DT = {'f16': np.float16, 'i8': np.int8, 'u8': np.uint8}


def build_case(name, dims, axis, idx, idx_dt, dt, seed):
    """dims = ONNX NCHW shape; data runtime input in NCHW bytes."""
    r = np.random.default_rng(seed)
    if dt == 'f16':
        x = r.integers(-3, 4, size=dims).astype(np.float16)
    else:
        x = r.integers(-8, 8, size=dims).astype(NP_DT[dt])
    idx_arr = np.asarray(idx, dtype=(np.int32 if idx_dt == 'int32' else np.int64))
    idx_onnx = 6 if idx_dt == 'int32' else 7
    nodes = [enc_node("Gather", ["X", "I"], ["Y"], [enc_attr_i("axis", axis)])]
    inits = [enc_tensor("I", idx_arr, idx_onnx, list(idx_arr.shape))]
    y = np.take(x, idx_arr, axis=axis)
    model = enc_model(nodes, inits,
                      [enc_vi("X", list(dims), DT_ONNX[dt])],
                      [enc_vi("Y", list(y.shape), DT_ONNX[dt])])
    in_hex = {"X": np.ascontiguousarray(x).tobytes().hex()}
    return dict(name=name, model=model, in_hex=in_hex, in_n={},
                expected=y.tobytes(), dt=dt, dims=list(y.shape))



def enc_conv_attr_ints(name, vals):
    return b''.join([OM._fb(1, name.encode()),
                     OM._fb(8, b''.join(OM._ev(int(v) & 0xFFFFFFFFFFFFFFFF) for v in vals)),
                     OM._fv(20, 7)])


def conv_attrs(kh, kw, pad):
    return [enc_conv_attr_ints("pads", [pad, pad, pad, pad]),
            enc_conv_attr_ints("strides", [1, 1]),
            enc_conv_attr_ints("dilations", [1, 1]),
            enc_attr_i("group", 1),
            enc_conv_attr_ints("kernel_shape", [kh, kw])]


def build_conv_gather_case(name, dims, axis, idx, seed, ci=16, oc=16, kh=3, pad=1):
    """Conv(f16, C=16/OC=16) -> Gather(axis in ONNX NCHW terms)."""
    N, C, H, W = dims
    r = np.random.default_rng(seed)
    x = r.integers(-1, 2, size=dims).astype(np.float16)
    w = r.integers(-1, 2, size=(oc, C, kh, kh)).astype(np.float16)
    idx_arr = np.asarray(idx, dtype=np.int32)
    OH = H + 2 * pad - kh + 1
    OW = W + 2 * pad - kh + 1
    nodes = [enc_node("Conv", ["X", "W"], ["C1"], conv_attrs(kh, kh, pad)),
             enc_node("Gather", ["C1", "I"], ["Y"], [enc_attr_i("axis", axis)])]
    inits = [enc_tensor("W", w, DT_ONNX['f16'], [oc, C, kh, kh]),
             enc_tensor("I", idx_arr, 6, list(idx_arr.shape))]
    y_nchw = TC.conv_ref_nchw(x, w, pad)
    y_g = np.take(y_nchw, idx_arr, axis=axis)
    y_nhwc = np.ascontiguousarray(y_g.transpose(0, 2, 3, 1))
    model = enc_model(nodes, inits,
                      [enc_vi("X", list(dims), DT_ONNX['f16'])],
                      [enc_vi("Y", [1, y_g.shape[1], y_g.shape[2], y_g.shape[3]], DT_ONNX['f16'])])
    in_hex = {"X": np.ascontiguousarray(x).tobytes().hex()}
    return dict(name=name, model=model, in_hex=in_hex, in_n={},
                expected=y_nhwc.tobytes(), dt='f16', dims=list(y_nhwc.shape))



def build_conv_gather_conv_case(name, dims, idx, seed):
    """Conv(C=32 3x3) -> Gather(C channels) -> Conv(1x1, C=16) NHWC chain."""
    N, C, H, W = dims
    r = np.random.default_rng(seed)
    x = r.integers(-1, 2, size=dims).astype(np.float16)
    w1 = r.integers(-1, 2, size=(32, C, 3, 3)).astype(np.float16)
    w2 = r.integers(-1, 2, size=(16, len(idx), 1, 1)).astype(np.float16)
    idx_arr = np.asarray(idx, dtype=np.int32)
    nodes = [enc_node("Conv", ["X", "W1"], ["C1"], conv_attrs(3, 3, 1)),
             enc_node("Gather", ["C1", "I"], ["G"], [enc_attr_i("axis", 1)]),
             enc_node("Conv", ["G", "W2"], ["Y"], conv_attrs(1, 1, 0))]
    inits = [enc_tensor("W1", w1, DT_ONNX['f16'], [32, C, 3, 3]),
             enc_tensor("W2", w2, DT_ONNX['f16'], [16, len(idx), 1, 1]),
             enc_tensor("I", idx_arr, 6, list(idx_arr.shape))]
    y1 = TC.conv_ref_nchw(x, w1, 1)                 # [1,32,8,8]
    yg = np.take(y1, idx_arr, axis=1)               # [1,K,8,8]
    y2 = TC.conv_ref_nchw(yg.astype(np.float16), w2, 0)  # [1,16,8,8]
    y_nhwc = np.ascontiguousarray(y2.transpose(0, 2, 3, 1))
    model = enc_model(nodes, inits,
                      [enc_vi("X", list(dims), DT_ONNX['f16'])],
                      [enc_vi("Y", [1, 8, 8, 16], DT_ONNX['f16'])])
    in_hex = {"X": np.ascontiguousarray(x).tobytes().hex()}
    return dict(name=name, model=model, in_hex=in_hex, in_n={},
                expected=y_nhwc.tobytes(), dt='f16', dims=list(y_nhwc.shape))


def make_cases():
    cases = []
    dims = [1, 16, 4, 5]  # N, C=16, H=4, W=5
    cases.append(build_case('gather_f16_axis1', dims, 1, [0, 3, 7, 15, 2, 2, 9, 12],
                            'int32', 'f16', seed=1))
    cases.append(build_case('gather_f16_axis2', dims, 2, [3, 1], 'int32', 'f16', seed=2))
    cases.append(build_case('gather_f16_axis3', dims, 3, [4, 0, 2, 1], 'int32', 'f16', seed=3))
    cases.append(build_case('gather_f16_k1', dims, 1, [7], 'int32', 'f16', seed=4))
    cases.append(build_case('gather_i8_axis1', dims, 1, [0, 5, 15, 8, 1],
                            'int64', 'i8', seed=5))
    cases.append(build_case('gather_i8_axis2', dims, 2, [2, 0, 3], 'int64', 'i8', seed=6))
    cases.append(build_case('gather_f16_axis1_k16', [1, 16, 4, 5], 1,
                            list(np.random.default_rng(7).permutation(16)),
                            'int64', 'f16', seed=7))
    # Conv(f16 NHWC) -> Gather: ONNX axis mapped to physical NHWC axis
    cases.append(build_conv_gather_case('conv_gather_f16_c_axis1', [1, 16, 8, 8], 1,
                                        [0, 3, 15, 2], seed=101))
    cases.append(build_conv_gather_case('conv_gather_f16_h_axis2', [1, 16, 8, 8], 2,
                                        [7, 0, 4], seed=102))
    cases.append(build_conv_gather_case('conv_gather_f16_w_axis3', [1, 16, 8, 8], 3,
                                        [1, 6], seed=103))
    cases.append(build_conv_gather_case('conv_gather_f16_all_axis1', [1, 16, 8, 8], 1,
                                        list(range(16)), seed=104))
    cases.append(build_conv_gather_conv_case('conv_gather_conv_chain', [1, 32, 8, 8],
                                             list(range(0, 16)), seed=105))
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
    outn = ir['outputs'][0]
    got_exp = np.frombuffer(exp[outn], dtype=np.uint8)
    ref = np.frombuffer(c['expected'], dtype=np.uint8)
    print('[%s] ir nodes=%d bufs=%d out=%s' % (name, len(ir['nodes']), len(comp['bufs']), outn))
    if got_exp[:len(ref)].tobytes() != ref.tobytes():
        nb = int(np.sum(got_exp[:len(ref)] != ref))
        print('  HOST-REF MISMATCH bytes=%d' % nb)
        return False
    print('  host interpret vs numpy reference: OK (%d B)' % len(ref))
    if not dev:
        return True
    open(os.path.join(d, 'plan.xkg'), 'w').write(comp['plan'])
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
    adb('push', GATHER_ELF, DEV_DIR + '/elf30_gatherFloat.elf')
    adb('push', CONV_ELF, DEV_DIR + '/convSplitHW.elf')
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
    tmp = '/tmp/xmnpu_onnx_gather'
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
