#!/usr/bin/env python3
"""Offline tests: ONNX frontend Gather with constant 1-D indices, K > 64.

The legacy ONNX frontend emits a single stock gather node for K <= 64.  For
K > 64 (stock gather kernels are only verified for K <= 64) it must emit a
legal equivalent graph: optional layout_transpose to move the gather axis to
the last physical axis, <=64-element gather chunks, layout_channel_concat
(copy2d) merge, and inverse layout_transpose.  This test checks the emitted
IR, the expanded primitive IR, and host GC.interpret against numpy.

Covers f16/i8, rank-1/rank-4, outer/inner combinations, NHWC Conv->Gather,
the K=64 single-node regression, and the rank>5 unsupported diagnostic.
No device/adb access is used.
"""
import os
import sys

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(WS, 'tools'))
import xmnpu_onnx_min as OM
import xmnpu_graph_compiler as GC
import xmnpu_layout_ops as LO
import test_xmnpu_onnx_gather as TG
import test_xmnpu_onnx_conv as TC


def make_case(name, dims, axis, idx, dt='f16', idx_dt='int64', seed=0):
    c = TG.build_case(name, dims, axis, idx, idx_dt, dt, seed=seed)
    c['kind'] = 'gather'
    return c


def build_conv_gather_h_case(name, idx, seed):
    """Conv(f16 NHWC) -> Gather on logical H (ONNX axis 2) with K > 64."""
    N, C, H, W = 1, 16, 8, 8
    r = np.random.default_rng(seed)
    x = r.integers(-1, 2, size=[N, C, H, W]).astype(np.float16)
    w = r.integers(-1, 2, size=(16, C, 3, 3)).astype(np.float16)
    idx_arr = np.asarray(idx, dtype=np.int64)
    nodes = [TG.enc_node("Conv", ["X", "W1"], ["C1"], TG.conv_attrs(3, 3, 1)),
             TG.enc_node("Gather", ["C1", "I"], ["Y"],
                         [TG.enc_attr_i("axis", 2)])]
    inits = [TG.enc_tensor("W1", w, TG.DT_ONNX['f16'], [16, C, 3, 3]),
             TG.enc_tensor("I", idx_arr, 7, list(idx_arr.shape))]
    y = TC.conv_ref_nchw(x, w, 1)
    yg = np.take(y, idx_arr, axis=2)
    y_nhwc = np.ascontiguousarray(yg.transpose(0, 2, 3, 1))
    model = TG.enc_model(
        nodes, inits,
        [TG.enc_vi("X", [N, C, H, W], TG.DT_ONNX['f16'])],
        [TG.enc_vi("Y", list(y_nhwc.shape), TG.DT_ONNX['f16'])])
    return dict(name=name, model=model,
                in_hex={"X": np.ascontiguousarray(x).tobytes().hex()},
                in_n={}, expected=y_nhwc.tobytes(), dt='f16',
                dims=list(y_nhwc.shape), kind='gather')


def make_cases():
    cases = []
    rng = np.random.default_rng(20261224)

    # K <= 64: must stay the original single stock gather node.
    cases.append(make_case('k64_f16_rank4_regression', [1, 16, 4, 5], 1,
                           list(rng.integers(0, 16, 64)), 'f16', 'int64', 1))
    cases.append(make_case('k64_i8_rank4_regression', [2, 3, 4, 5], 2,
                           list(rng.integers(0, 4, 64)), 'i8', 'int32', 2))
    cases.append(make_case('k8_f16_rank4_regression', [2, 3, 4, 5], 1,
                           list(rng.integers(0, 3, 8)), 'f16', 'int64', 3))

    # K > 64: rank-1 (outer = inner = 1), and rank-4 with outer/inner axes.
    cases.append(make_case('k65_f16_rank1', [128], 0,
                           list(rng.integers(0, 128, 65)), 'f16', 'int64', 4))
    cases.append(make_case('k70_i8_rank1', [64], 0,
                           list(rng.integers(0, 64, 70)), 'i8', 'int32', 5))
    dims = [2, 3, 4, 5]
    cases.append(make_case('k70_f16_rank4_axis0_inner60', dims, 0,
                           list(rng.integers(0, 2, 70)), 'f16', 'int64', 6))
    cases.append(make_case('k70_f16_rank4_axis1_outer2_inner20', dims, 1,
                           list(rng.integers(0, 3, 70)), 'f16', 'int64', 7))
    cases.append(make_case('k130_i8_rank4_axis2_outer6_inner5', dims, 2,
                           list(rng.integers(0, 4, 130)), 'i8', 'int64', 8))
    cases.append(make_case('k65_i8_rank4_axis3_outer24', dims, 3,
                           list(rng.integers(0, 5, 65)), 'i8', 'int32', 9))
    cases.append(make_case('k70_f16_rank4_1x1x1_outer_inner1', [1, 1, 1, 16], 3,
                           list(rng.integers(0, 16, 70)), 'f16', 'int64', 10))
    cases.append(make_case('k70_f16_rank4_neg_axis', [1, 16, 4, 5], -2,
                           list(rng.integers(0, 4, 70)), 'f16', 'int64', 11))

    # NHWC Conv(C=16) -> Gather on C (last physical axis) and H (needs
    # layout_transpose) with K > 64.
    cases.append(TG.build_conv_gather_case(
        'conv_f16_gather_c_k70', [1, 16, 8, 8], 1,
        list(rng.integers(0, 16, 70)), seed=101))
    cases[-1]['kind'] = 'gather'
    cases.append(build_conv_gather_h_case(
        'conv_f16_gather_h_k70', list(rng.integers(0, 8, 70)), seed=102))
    return cases


def run_case(c):
    name = c['name']
    K = int(np.asarray(c['expected']).size)  # only for display; real K from IR
    g = OM.parse_model(c['model'])
    fe = OM.Frontend(g, c['in_n'], c['in_hex'])
    ir = fe.run()
    out_name = ir['outputs'][0]
    gs = [nd for nd in ir['nodes'] if nd['op'] == 'gather']
    kinds = [nd['op'] for nd in ir['nodes']]
    if not gs or any(int(nd['K']) < 1 or int(nd['K']) > 64 for nd in gs):
        print('[%s] FAIL gather K contract: %r' %
              (name, [(nd.get('K'), nd.get('axis')) for nd in gs]))
        return False
    # Recover the ONNX Gather K from the total number of gathered outputs
    # (each chunk has K_i, and concat covers all input indices in order).
    total_k = sum(int(nd['K']) for nd in gs)
    if total_k <= 64:
        if len(ir['nodes']) != 1 or ir['nodes'][0]['op'] != 'gather':
            print('[%s] FAIL K<=64 path changed: nodes=%r' % (name, kinds))
            return False
    else:
        if 'layout_channel_concat' not in kinds:
            print('[%s] FAIL K>64 missing layout_channel_concat: %r' % (name, kinds))
            return False
        if len(gs) != (total_k + 63) // 64:
            print('[%s] FAIL K>64 chunk count %d for total K=%d' %
                  (name, len(gs), total_k))
            return False
    er = LO.expand_ir(ir)
    if any(nd['op'].startswith('layout_') for nd in er['nodes']):
        print('[%s] FAIL unexpanded layout op remains' % name)
        return False
    if any(nd['op'] == 'gather' and int(nd['K']) > 64 for nd in er['nodes']):
        print('[%s] FAIL expanded gather K > 64' % name)
        return False
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    got = bytes(env[out_name])[:len(c['expected'])]
    ref = c['expected']
    if got != ref:
        ng = min(len(got), len(ref))
        nd = sum(1 for a, b in zip(got[:ng], ref[:ng]) if a != b)
        print('[%s] FAIL host interpret mismatch bytes=%d/%d diffs=%d' %
              (name, len(got), len(ref), nd))
        return False
    print('[%s] OK dt=%s totalK=%d nodes=%d->%d gatherK=%r out=%dB' %
          (name, c['dt'], total_k, len(ir['nodes']), len(er['nodes']),
           [int(nd['K']) for nd in gs], len(ref)))
    return True


def run_rank6_error_case():
    """Non-last Gather axis with rank > 5 must fail with a clear diagnostic."""
    dims = [1, 2, 2, 2, 2, 2]
    c = make_case('rank6_f16_axis0_k70', dims, 0,
                  list(np.zeros(70, dtype=np.int64)), 'f16', 'int64', 12)
    g = OM.parse_model(c['model'])
    try:
        OM.Frontend(g, c['in_n'], c['in_hex']).run()
    except SystemExit as exc:
        msg = str(exc)
        if 'layout_transpose' in msg and 'rank>5' in msg and 'K=70' in msg:
            print('[rank6_f16_axis0_k70] OK diagnosis: %s' % msg)
            return True
        print('[rank6_f16_axis0_k70] FAIL unexpected diagnosis: %s' % msg)
        return False
    print('[rank6_f16_axis0_k70] FAIL expected SystemExit diagnostic')
    return False


def main():
    cases = make_cases()
    ok = 0
    for c in cases:
        try:
            if run_case(c):
                ok += 1
        except BaseException as exc:
            print('[%s] FAIL exception %s: %s' % (c['name'], type(exc).__name__, exc))
    diag_ok = run_rank6_error_case()
    print('RESULT %d/%d cases + diagnostic %s' %
          (ok, len(cases), 'OK' if diag_ok else 'FAIL'))
    return 0 if ok == len(cases) and diag_ok else 1


if __name__ == '__main__':
    sys.exit(main())
