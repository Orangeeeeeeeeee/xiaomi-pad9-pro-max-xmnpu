#!/usr/bin/env python3
"""Device test: run stock convSplitHW through xmnpu_kgraph_run as a raw node
built from xmnpu_conv_ops.py (structs/scalars/wdst/SDP), compare to numpy.

Usage:
  tools/xmnpu_conv_graph_test.py            # run all cases on device
  tools/xmnpu_conv_graph_test.py --local-only
"""
import argparse, os, struct, subprocess, sys, tempfile, shutil
import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(WS, 'tools'))
import xmnpu_conv_ops as co

ADB = os.environ.get('ADB', '/usr/bin/adb')
SERIAL = os.environ.get('SERIAL', '192.168.233.158:5555')
RUNNER = os.path.join(WS, 'tools/npu/out/xmnpu_kgraph_run')
ELF_SRC = os.path.join(WS, 'artifacts/xmnpu/conv_raw/conv_16x16_c16_oc16_3x3_f16.elf')
DEV_DIR = '/data/local/tmp/fsr4_npu/xmnpu/convtest'
DEV_LOCK = '/data/local/tmp/fsr4_npu/.devlock'


def rne(x):
    return np.rint(x)


def make_case(name, H, W, C, OC, KH, KW, pad=1, dtype='f16', stride=1,
              per_tensor=True, xs=1.0, xb=0.0, cs=1.0, bias=None, seed=0):
    rng = np.random.default_rng(seed)
    if dtype == 'f16':
        # small integers so all products/sums are exact in fp16 (and fp32)
        x = (rng.integers(0, 7, size=(H, W, C)) - 3).astype(np.float16)
        w = (rng.integers(0, 5, size=(OC, KH, KW, C)) - 2).astype(np.float16)
        xpad = np.zeros((H + 2 * pad, W + 2 * pad, C), dtype=np.float32)
        xpad[pad:pad + H, pad:pad + W] = x.astype(np.float32)
        wf = w.astype(np.float32)
        OH = (H + 2 * pad - KH) // stride + 1
        OW = (W + 2 * pad - KW) // stride + 1
        acc = np.zeros((OH, OW, OC), dtype=np.float32)
        for kh in range(KH):
            for kw in range(KW):
                # xpatch: [OH,OW,C]; w slice: [OC,C]
                acc += xpad[kh:kh + OH * stride:stride, kw:kw + OW * stride:stride, :] @ wf[:, kh, kw, :].T
        exp = acc.astype(np.float16).tobytes()
        inb = x.tobytes()
        # f16 weights: kernel reads [kh][kw][oc][ic] (diagnosed single-weight scan)
        wb = np.ascontiguousarray(w.transpose(1, 2, 0, 3)).tobytes()
        sdp = b''
        pc = False
        p = co.conv_node_params(H, W, C, OC, KH, KW, pad, stride, 'f16', pc, 0, sdp_n=16)
    else:
        x = rng.integers(-7, 8, size=(H, W, C), dtype=np.int8)
        w = rng.integers(-4, 5, size=(OC, KH, KW, C), dtype=np.int8)
        xpad = np.zeros((H + 2 * pad, W + 2 * pad, C), dtype=np.int32)
        xpad[pad:pad + H, pad:pad + W] = x.astype(np.int32)
        OH = (H + 2 * pad - KH) // stride + 1
        OW = (W + 2 * pad - KW) // stride + 1
        acc = np.zeros((OH, OW, OC), dtype=np.int64)
        wi = w.astype(np.int64)
        for kh in range(KH):
            for kw in range(KW):
                acc += xpad[kh:kh + OH * stride:stride, kw:kw + OW * stride:stride, :] @ wi[:, kh, kw, :].T
        if per_tensor:
            real = acc.astype(np.float64) * float(xs) + float(xb)
        else:
            xsv = np.asarray(xs, dtype=np.float64)
            xbv = np.asarray(xb, dtype=np.float64) if hasattr(xb, '__len__') else np.full(OC, float(xb))
            real = acc.astype(np.float64) * xsv[None, None, :] + xbv[None, None, :]
        q = rne(real * float(cs))
        y = np.clip(q, -128, 127).astype(np.int8)
        exp = y.tobytes()
        inb = x.tobytes()
        wb = co.i8_reorder(w, KH, KW, C, OC)
        pc = not per_tensor
        if per_tensor:
            sdp = co.make_sdp('i8', per_tensor=True, xs=xs, xb=xb, cs=cs)
            p = co.conv_node_params(H, W, C, OC, KH, KW, pad, stride, 'i8', pc, 0, sdp_n=16)
        else:
            sdp = co.make_sdp('i8', per_tensor=False, xs=list(xs), xb=xb, cs=cs)
            p = co.conv_node_params(H, W, C, OC, KH, KW, pad, stride, 'i8', pc, 0, sdp_n=48)
    return dict(name=name, H=H, W=W, C=C, OC=OC, KH=KH, KW=KW, pad=pad, stride=stride,
                dtype=dtype, pc=pc, inb=inb, wb=wb, sdp=sdp, exp=exp, p=p, exp_shape=(p['OH'], p['OW'], OC),
                exp_arr=np.frombuffer(exp, dtype=np.float16 if dtype == 'f16' else np.int8))


def make_plan(case, elf='convSplitHW.elf', kernel='convSplitHW'):
    p = case['p']
    buf = ['buf in %d out' % p['in_size'], 'buf w %d out' % p['w_size'],
           'buf out %d out' % p['out_size']]
    if p['sdp_size']:
        buf.append('buf sdp %d out' % p['sdp_size'])
    line, _ = co.node_line('c1', elf, kernel, case['H'], case['W'], case['C'], case['OC'],
                           case['KH'], case['KW'], case['pad'], case['stride'], case['dtype'],
                           case.get('pc', False), 'in', 'w', 'out', 'sdp')
    # node_line returns node line only; ensure our buffers were declared with the names used
    return '\n'.join(buf + [line]) + '\n'


def adb(*a, check=True):
    r = subprocess.run([ADB, '-s', SERIAL, *a], capture_output=True, text=True)
    if check and r.returncode != 0:
        print('ADB FAIL', a, r.stdout, r.stderr)
    return r


def run_case(case, tmp, dev=True):
    d = os.path.join(tmp, case['name'])
    os.makedirs(d, exist_ok=True)
    plan = make_plan(case)
    open(os.path.join(d, 'test.plan'), 'w').write(plan)
    open(os.path.join(d, 'in.bin'), 'wb').write(case['inb'])
    open(os.path.join(d, 'w.bin'), 'wb').write(case['wb'])
    if case['sdp']:
        open(os.path.join(d, 'sdp.bin'), 'wb').write(case['sdp'])
    if not dev:
        print('---', case['name'], plan.strip())
        return None
    adb('shell', 'mkdir -p ' + DEV_DIR, check=False)
    for f in ['test.plan', 'in.bin', 'w.bin', 'sdp.bin']:
        fp = os.path.join(d, f)
        if os.path.exists(fp):
            adb('push', fp, DEV_DIR + '/' + f)
    adb('push', RUNNER, DEV_DIR + '/xmnpu_kgraph_run')
    adb('push', ELF_SRC, DEV_DIR + '/convSplitHW.elf')
    infiles = '--in-file in:in.bin --in-file w:w.bin'
    if case['sdp']:
        infiles += ' --in-file sdp:sdp.bin'
    sh = ('su -c "{ flock -x 0; cd %s && LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 '
          'timeout 15 ./xmnpu_kgraph_run --plan test.plan --elf-dir . %s --out-file out:out.bin; } 0< %s"'
          % (DEV_DIR, infiles, DEV_LOCK))
    r = adb('shell', sh, check=False)
    print('[%s] device rc=%d' % (case['name'], r.returncode))
    print('\n'.join(l for l in (r.stdout + r.stderr).splitlines() if l.strip())[:2000])
    out_local = os.path.join(d, 'out.bin')
    if os.path.exists(out_local):
        os.remove(out_local)
    r2 = adb('pull', DEV_DIR + '/out.bin', out_local, check=False)
    if not os.path.exists(out_local):
        print('  FAIL: no out.bin pulled'); return False
    got = open(out_local, 'rb').read()
    exp = case['exp']
    n = min(len(got), len(exp))
    print('  out bytes=%d exp=%d' % (len(got), len(exp)))
    if got[:len(exp)] == exp:
        print('  PASS exact')
        return True
    nd = sum(1 for a, b in zip(got[:n], exp[:n]) if a != b)
    print('  FAIL ndiff=%d / %d' % (nd, len(exp)))
    if case['dtype'] == 'f16':
        ga = np.frombuffer(got[:len(exp)], dtype=np.float16)
        ea = case['exp_arr']
        idx = np.flatnonzero(ga != ea)[:12]
        for i in idx:
            print('   i=%d got=%r exp=%r' % (i, ga[i], ea[i]))
    else:
        ga = np.frombuffer(got[:len(exp)], dtype=np.int8); ea = case['exp_arr']
        idx = np.flatnonzero(ga != ea)[:12]
        for i in idx:
            print('   i=%d got=%d exp=%d' % (i, ga[i], ea[i]))
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--local-only', action='store_true')
    ap.add_argument('--only', default=None)
    a = ap.parse_args()
    cases = [
        make_case('f16_h16w16_k3_p1', 16, 16, 16, 16, 3, 3, 1, 'f16', seed=1),
        make_case('f16_h8w16_k3_p1', 8, 16, 16, 8, 3, 3, 1, 'f16', seed=2),
        make_case('f16_h16w16_1x1_p0', 16, 16, 16, 16, 1, 1, 0, 'f16', seed=3),
        make_case('i8_h16w16_k3_p1_pt', 16, 16, 16, 16, 3, 3, 1, 'i8', per_tensor=True,
                  xs=1/64.0, xb=5.0, cs=1.0, seed=4),
        make_case('i8_h8w16_k3_p1_pt', 8, 16, 16, 16, 3, 3, 1, 'i8', per_tensor=True,
                  xs=1/32.0, xb=0.0, cs=1.0, seed=5),
        make_case('i8_h16w16_1x1_p0_pt', 16, 16, 16, 16, 1, 1, 0, 'i8', per_tensor=True,
                  xs=1/16.0, xb=0.0, cs=1.0, seed=6),
        make_case('i8_h16w16_k3_p1_pc', 16, 16, 16, 16, 3, 3, 1, 'i8', per_tensor=False,
                  xs=[1/64.0*(i+1) for i in range(16)], xb=0.0, cs=1.0, seed=7),
        make_case('i8_h16w16_k3_p1_pc_oc32', 16, 16, 16, 32, 3, 3, 1, 'i8', per_tensor=False,
                  xs=[1/128.0*(i+1) for i in range(32)], xb=0.0, cs=1.0, seed=8),
        make_case('f16_h16w16_k3_p1_oc8', 16, 16, 16, 8, 3, 3, 1, 'f16', seed=9),
        make_case('f16_h16w8_k3_p1', 16, 8, 16, 16, 3, 3, 1, 'f16', seed=10),
        make_case('f16_h16w16_k5_p2', 16, 16, 16, 16, 5, 5, 2, 'f16', seed=11),
        make_case('f16_h16w16_1x1_p1', 16, 16, 16, 16, 1, 1, 1, 'f16', seed=12),
        # NOTE: stride>1 is NOT supported by stock convSplitHW: p14/p15=2 makes it
        # emit only the top-left OHxOW window of the unit-stride convolution
        # (verified 1024/1024 f16 match for 1x1 and 3x3).  xnnl rejects stride>1 too.
    ]
    if a.only:
        cases = [c for c in cases if a.only in c['name']]
    tmp = '/tmp/conv_graph_test'
    shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
    ok = 0
    for c in cases:
        if run_case(c, tmp, dev=not a.local_only):
            ok += 1
    print('RESULT %d/%d' % (ok, len(cases)))
    return 0 if ok == len(cases) or a.local_only else 1


if __name__ == '__main__':
    sys.exit(main())
