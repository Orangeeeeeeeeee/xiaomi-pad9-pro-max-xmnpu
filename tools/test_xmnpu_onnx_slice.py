#!/usr/bin/env python3
"""Device test: ONNX frontend Slice (Gather-chain implementation).

Builds ONNX models without the `onnx` package, runs Frontend -> IR -> plan,
compares host interpretation and device buffers with numpy references.

Usage:
  tools/test_xmnpu_onnx_slice.py --local-only
  tools/test_xmnpu_onnx_slice.py [--only NAME]
"""
import argparse, os, shutil, sys
import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(WS, 'tools'))
import xmnpu_onnx_min as OM
import xmnpu_graph_compiler as GC
import test_xmnpu_onnx_conv as TC
import test_xmnpu_onnx_gather as TG

TG.DEV_DIR = '/data/local/tmp/fsr4_npu/xmnpu/onnxslice'
COPY_ELF = os.path.join(WS, 'artifacts/xmnpu/kernels/asm_copyKernel.elf')


def enc_i64(name, vals):
    arr = np.asarray(vals, dtype=np.int64)
    return TG.enc_tensor(name, arr, 7, list(arr.shape))


def enc_i32(name, vals):
    arr = np.asarray(vals, dtype=np.int32)
    return TG.enc_tensor(name, arr, 6, list(arr.shape))


def slice_ref(cur, nhwc, slices):
    """Apply (axis_logical, start, end, step) sequentially like the frontend."""
    rank = cur.ndim
    for ax, s, e, st in slices:
        phys = {0: 0, 1: 3, 2: 1, 3: 2}[ax] if (nhwc and rank == 4) else ax
        D = cur.shape[phys]
        idx = list(range(*slice(s, e, st).indices(D)))
        cur = np.take(cur, idx, axis=phys)
    return cur


def build_slice_case(name, dims, dt, slices, seed, idx_dt='int64'):
    r = np.random.default_rng(seed)
    if dt == 'f16':
        x = r.integers(-3, 4, size=dims).astype(np.float16)
    else:
        x = r.integers(-8, 8, size=dims).astype(np.int8)
    y = slice_ref(x, False, slices)
    starts = [s[1] for s in slices]; ends = [s[2] for s in slices]
    axes = [s[0] for s in slices]; steps = [s[3] for s in slices]
    enc = enc_i32 if idx_dt == 'int32' else enc_i64
    inits = [enc("S", starts), enc("E", ends), enc("AX", axes), enc("ST", steps)]
    nodes = [TG.enc_node("Slice", ["X", "S", "E", "AX", "ST"], ["Y"])]
    model = TG.enc_model(nodes, inits,
                         [TG.enc_vi("X", list(dims), TG.DT_ONNX[dt])],
                         [TG.enc_vi("Y", list(y.shape), TG.DT_ONNX[dt])])
    in_hex = {"X": np.ascontiguousarray(x).tobytes().hex()}
    return dict(name=name, model=model, in_hex=in_hex, in_n={},
                expected=np.ascontiguousarray(y).tobytes(), dt=dt, dims=list(y.shape))


def build_conv_slice_case(name, dims, oc, slices, seed):
    N, C, H, W = dims
    kh = kw = pad = 3 if False else 3
    kh = kw = 3; pad = 1
    r = np.random.default_rng(seed)
    x = r.integers(-1, 2, size=dims).astype(np.float16)
    w = r.integers(-1, 2, size=(oc, C, kh, kw)).astype(np.float16)
    y1 = TC.conv_ref_nchw(x, w, pad)                    # [1,OC,OH,OW]
    y1_nhwc = np.ascontiguousarray(y1.transpose(0, 2, 3, 1))
    y = slice_ref(y1_nhwc, True, slices)
    starts = [s[1] for s in slices]; ends = [s[2] for s in slices]
    axes = [s[0] for s in slices]; steps = [s[3] for s in slices]
    nodes = [TG.enc_node("Conv", ["X", "W"], ["C1"], TG.conv_attrs(kh, kw, pad)),
             TG.enc_node("Slice", ["C1", "S", "E", "AX", "ST"], ["Y"])]
    inits = [TG.enc_tensor("W", w, TG.DT_ONNX['f16'], [oc, C, kh, kw]),
             enc_i64("S", starts), enc_i64("E", ends), enc_i64("AX", axes),
             enc_i64("ST", steps)]
    model = TG.enc_model(nodes, inits,
                         [TG.enc_vi("X", list(dims), TG.DT_ONNX['f16'])],
                         [TG.enc_vi("Y", list(y.shape), TG.DT_ONNX['f16'])])
    in_hex = {"X": np.ascontiguousarray(x).tobytes().hex()}
    return dict(name=name, model=model, in_hex=in_hex, in_n={},
                expected=np.ascontiguousarray(y).tobytes(), dt='f16', dims=list(y.shape))


def build_conv_slice_conv_case(name, dims, oc1, slices, seed):
    N, C, H, W = dims
    r = np.random.default_rng(seed)
    x = r.integers(-1, 2, size=dims).astype(np.float16)
    w1 = r.integers(-1, 2, size=(oc1, C, 3, 3)).astype(np.float16)
    y1 = TC.conv_ref_nchw(x, w1, 1)
    ax, s, e, st = slices[0]
    idx = list(range(*slice(s, e, st).indices(y1.shape[1])))
    ys = np.take(y1, idx, axis=1)
    K = len(idx)
    w2 = r.integers(-1, 2, size=(16, K, 1, 1)).astype(np.float16)
    y2 = TC.conv_ref_nchw(ys.astype(np.float16), w2, 0)
    y = np.ascontiguousarray(y2.transpose(0, 2, 3, 1))
    nodes = [TG.enc_node("Conv", ["X", "W1"], ["C1"], TG.conv_attrs(3, 3, 1)),
             TG.enc_node("Slice", ["C1", "S", "E", "AX", "ST"], ["G"]),
             TG.enc_node("Conv", ["G", "W2"], ["Y"], TG.conv_attrs(1, 1, 0))]
    inits = [TG.enc_tensor("W1", w1, TG.DT_ONNX['f16'], [oc1, C, 3, 3]),
             TG.enc_tensor("W2", w2, TG.DT_ONNX['f16'], [16, K, 1, 1]),
             enc_i64("S", [s]), enc_i64("E", [e]),
             enc_i64("AX", [ax]), enc_i64("ST", [st])]
    model = TG.enc_model(nodes, inits,
                         [TG.enc_vi("X", list(dims), TG.DT_ONNX['f16'])],
                         [TG.enc_vi("Y", list(y.shape), TG.DT_ONNX['f16'])])
    in_hex = {"X": np.ascontiguousarray(x).tobytes().hex()}
    return dict(name=name, model=model, in_hex=in_hex, in_n={},
                expected=np.ascontiguousarray(y).tobytes(), dt='f16', dims=list(y.shape))


def make_cases():
    cases = []
    d = [1, 16, 8, 8]
    cases.append(build_slice_case('slice_f16_ch', d, 'f16', [(1, 2, 10, 1)], 1))
    cases.append(build_slice_case('slice_f16_spatial_step', d, 'f16', [(2, 1, 8, 2)], 2))
    cases.append(build_slice_case('slice_f16_int32', [1, 8, 8, 16], 'f16',
                                  [(3, 0, 16, 3)], 3, idx_dt='int32'))
    cases.append(build_slice_case('slice_i8_rev', [1, 8, 8, 16], 'i8',
                                  [(3, 7, -17, -2)], 4))
    cases.append(build_slice_case('slice_f16_multi', d, 'f16',
                                  [(2, 1, 8, 2), (3, 0, 8, 2)], 5))
    cases.append(build_conv_slice_case('conv_slice_f16_ch', d, 16, [(1, 2, 10, 1)], 6))
    cases.append(build_slice_case('slice_f16_identity', d, 'f16', [(1, 0, 16, 1)], 7))
    cases.append(build_conv_slice_conv_case('conv_slice_conv_chain', d, 32,
                                            [(1, 4, 20, 1)], 8))
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--local-only', action='store_true')
    ap.add_argument('--only', default=None)
    a = ap.parse_args()
    tmp = '/tmp/xmnpu_onnx_slice'
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    if not a.local_only:
        TG.adb('shell', 'mkdir -p ' + TG.DEV_DIR, check=False)
        TG.adb('push', COPY_ELF, TG.DEV_DIR + '/asm_copyKernel.elf', check=False)
    cases = make_cases()
    if a.only:
        cases = [c for c in cases if a.only in c['name']]
    ok = 0
    for c in cases:
        try:
            if TG.run_case(c, tmp, dev=not a.local_only):
                ok += 1
        except SystemExit as ex:
            print('[%s] ERROR: %s' % (c['name'], ex))
    print('RESULT %d/%d' % (ok, len(cases)))
    return 0 if ok == len(cases) else 1


if __name__ == '__main__':
    sys.exit(main())
