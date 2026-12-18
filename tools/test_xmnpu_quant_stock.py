#!/usr/bin/env python3
"""Device verification suite for stock dense quant kernels (Quant_*_Gen).

Runs the raw `xmnpu_kgraph_run` plan built by tools/xmnpu_quant_stock_ops.py
against artifacts/xmnpu/quantraw/quant.elf.  Every computed output is compared
bit-exactly with the probed reference formula:

    sat_out(rne(float32(x) * (1.0f / float32(scale_narrowed))) + zp)

Usage:
  tools/mlvenv/bin/python tools/test_xmnpu_quant_stock.py            # device
  tools/mlvenv/bin/python tools/test_xmnpu_quant_stock.py --local    # plan/ref only

Results are written to artifacts/xmnpu/quantraw/results.json and a sample plan
+ binary (64x40 f16->i8) to the same directory.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xmnpu_quant_stock_ops as q

WS = q.WS
ART = os.path.join(WS, 'artifacts/xmnpu/quantraw')


def run_case(name, W, R, x, scale, zp, in_dtype='f16', out_dtype='i8',
             scale_dtype=None, dev=True, extra=None):
    r = q.run_plan(W, R, x, scale, zp, in_dtype, out_dtype, scale_dtype,
                   dev=dev, block=32, tag='selftest')
    rec = {
        'name': name, 'W': W, 'R': R, 'n': W * R,
        'in_dtype': in_dtype, 'out_dtype': out_dtype,
        'scale_dtype': r['scale_dtype'], 'scale': float(scale), 'zp': int(zp),
        'kernel': r['kernel'], 'in_bytes': r['in_bytes'],
        'out_bytes': r['out_bytes'], 'rows_per_block': r['rows_per_block'],
        'block': r['block'], 'dispatch': r['dispatch'],
        'rc': r.get('rc'), 'ndiff': r.get('ndiff'), 'maxerr': r.get('maxerr'),
    }
    if extra:
        rec.update(extra)
    if dev and 'got' in r:
        rec['pass'] = (r.get('rc') == 0 and r.get('ndiff') == 0)
        # keep the launch evidence lines only
        lines = [l for l in (r.get('stdout', '') + r.get('stderr', '')).splitlines()
                 if any(k in l for k in ('kernel=', 'LaunchGraphAsync', 'wrote out'))]
        rec['device_lines'] = lines[:6]
    else:
        rec['pass'] = r.get('ndiff') in (None, 0)
    return rec, r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--local', action='store_true', help='no device run')
    ap.add_argument('--out', default=os.path.join(ART, 'results.json'))
    a = ap.parse_args(argv)
    dev = not a.local
    os.makedirs(ART, exist_ok=True)
    rng = np.random.default_rng(20261218)
    results = []

    # 1) required full shapes f16 -> i8 (multiples of 512 bytes), plus tails
    #    and a real FSR4-sized dense tensor (960*540 = 518400 i8 elements).
    shape_cases = [
        ('req_64x40', 64, 40, '512x5 elems'),
        ('req_128x72', 128, 72, '512x18 elems'),
        ('req_320x240', 320, 240, '512x150 elems'),
        ('tail_63x41', 63, 41, 'non-512 tail'),
        ('tail_127x73', 127, 73, 'non-512 tail'),
        ('tail_321x241', 321, 241, 'non-512 tail'),
        ('fsr4_960x540', 960, 540, 'FSR4-sized dense f16->i8'),
        ('row_8192x1', 8192, 1, 'R=1 single row'),
        ('row_1x8192', 1, 8192, 'W=1 column'),
    ]
    sample_saved = False
    for name, W, R, label in shape_cases:
        x = (rng.integers(-120, 121, size=W * R).astype(np.float32) / 8.0).astype(np.float16)
        rec, r = run_case(name, W, R, x, 0.0124752065, 0, 'f16', 'i8', 'f16',
                          dev=dev, extra={'shape_class': label})
        results.append(rec)
        if not sample_saved:
            open(os.path.join(ART, 'plan_64x40.xkg'), 'w').write(r['plan'])
            if 'got' in r:
                open(os.path.join(ART, 'out_64x40_i8.bin'), 'wb').write(r['got'].tobytes())
            sample_saved = True
        print('%-16s W=%-5d R=%-4d rc=%s ndiff=%s maxerr=%s' % (
            name, W, R, rec['rc'], rec['ndiff'], rec['maxerr']))

    # 2) all 16 kernel variants (in x scale x out), mixed scale dtypes,
    #    zero-point values, saturation and RNE tie cases.
    W, R = 37, 11
    xf16 = ((np.arange(W * R) % 129) - 64).astype(np.float32) / 4.0
    xf16 = xf16.astype(np.float16)
    xf32 = (rng.uniform(-80, 80, size=W * R)).astype(np.float32)
    out_zps = {'i8': (0, -5), 'u8': (128, 0), 'i16': (0, -300), 'u16': (32768, 0)}
    for in_dt in ('f16', 'f32'):
        for sc_dt in ('f16', 'f32'):
            for out_dt in ('i8', 'u8', 'i16', 'u16'):
                for j, zp in enumerate(out_zps[out_dt]):
                    x = xf16 if in_dt == 'f16' else xf32
                    sc = (0.3, 0.7)[j]
                    rec, _ = run_case(
                        'dtype_%s_%s_%s_zp%d' % (in_dt, sc_dt, out_dt, j),
                        W, R, x, sc, zp, in_dt, out_dt, sc_dt, dev=dev)
                    results.append(rec)
                    print('%-28s rc=%s ndiff=%s maxerr=%s' % (
                        rec['name'], rec['rc'], rec['ndiff'], rec['maxerr']))

    # 3) RNE ties: x = k*0.25 with scale 0.5 gives exact .5 ties for odd k
    #    (positive and negative), including u8 with zp=128.
    xt = ((np.arange(W * R) % 81) - 40).astype(np.float32) * 0.25
    for out_dt, zp in (('i8', 0), ('u8', 128)):
        rec, _ = run_case('ties_f16_%s' % out_dt, W, R, xt.astype(np.float16),
                          0.5, zp, 'f16', out_dt, 'f16', dev=dev)
        results.append(rec)
        print('%-28s rc=%s ndiff=%s maxerr=%s' % (rec['name'], rec['rc'], rec['ndiff'], rec['maxerr']))
        rec, _ = run_case('ties_f32_%s' % out_dt, W, R, xt,
                          0.5, zp, 'f32', out_dt, 'f32', dev=dev)
        results.append(rec)
        print('%-28s rc=%s ndiff=%s maxerr=%s' % (rec['name'], rec['rc'], rec['ndiff'], rec['maxerr']))

    # 4) saturation edges: large magnitudes that clamp to dtype bounds.
    xe_base = np.array([-1e4, -300.0, -129.0, -128.0, -127.9, -0.5, 0.0, 0.4, 0.5,
                        126.5, 127.4, 127.5, 128.0, 300.0, 1e4], dtype=np.float32)
    xe = np.resize(xe_base, W * R)
    for out_dt, zp, sc in (('i8', 0, 1.0), ('u8', 128, 1.0), ('i16', 0, 0.01),
                           ('u16', 32768, 0.01)):
        rec, _ = run_case('sat_%s' % out_dt, W, R, xe.astype(np.float16), sc, zp,
                          'f16', out_dt, 'f16', dev=dev)
        results.append(rec)
        print('%-28s rc=%s ndiff=%s maxerr=%s' % (rec['name'], rec['rc'], rec['ndiff'], rec['maxerr']))

    # 5) local-only (if not dev) verify reference on all results
    ok = all(r.get('pass') for r in results)
    summary = {
        'time': time.strftime('%Y-%m-%d %H:%M:%S'),
        'mode': 'device' if dev else 'local',
        'device': q.SERIAL,
        'kernel_elf_sha256': hashlib.sha256(open(q.ELF_SRC, 'rb').read()).hexdigest(),
        'cases': len(results), 'all_pass': bool(ok),
        'failures': [r for r in results if not r.get('pass')],
        'results': results,
    }
    json.dump(summary, open(a.out, 'w'), indent=1, ensure_ascii=False)
    print('wrote', a.out, 'cases=%d all_pass=%s' % (len(results), ok))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
