#!/usr/bin/env python3
"""Device test: Conv nodes in xmnpu_graph_compiler (stock convSplitHW.elf via
va5 args, generated wdst/SDP) + numpy interpret, single conv, conv chains and
conv->tile mixed graphs, compared full-buffer bytes on device.

Usage:
  tools/test_xmnpu_conv_graph.py              # all cases on device
  tools/test_xmnpu_conv_graph.py --local-only # compile + interpret only
  tools/test_xmnpu_conv_graph.py --only f16   # subset by substring
"""
import argparse, os, shutil, subprocess, sys
import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(WS, 'tools'))
import xmnpu_graph_compiler as GC

ADB = os.environ.get('ADB', '/usr/bin/adb')
SERIAL = os.environ.get('SERIAL', '192.168.233.158:5555')
RUNNER = os.path.join(WS, 'tools/npu/out/xmnpu_kgraph_run')          # va5 + tma
CONV_ELF = os.path.join(WS, 'artifacts/xmnpu/conv_raw/conv_16x16_c16_oc16_3x3_f16.elf')
TILE_ELF = os.path.join(WS, 'artifacts/xmnpu/tile/elfs/demo_add_f16_add.elf')
DEV_DIR = '/data/local/tmp/fsr4_npu/xmnpu/convgraph'
DEV_LOCK = '/data/local/tmp/fsr4_npu/.devlock'

rng = np.random.default_rng(1234)


def rnd_f16(shape, lo=-3, hi=4):
    return (rng.integers(lo, hi, size=shape)).astype(np.float16)


def rnd_i8(shape, lo=-4, hi=5):
    return rng.integers(lo, hi, size=shape, dtype=np.int8)


def conv_ir_block(H, W, C, OC, KH, KW, pad, dtype, seed_x, w_list, per_tensor=True,
                  xs=1.0, xb=0.0, cs=1.0, chain=False):
    """Build IR: one conv (x->y) or chain (x->y->z for chain=True).

    Returns (ir, outputs, case_name). w_list = list of logical weights
    (shape [OC,KH,KW,C] f16 or int8) in node order.
    """
    r = np.random.default_rng(seed_x)
    if dtype == 'f16':
        x = (r.integers(0, 7, size=(H, W, C)) - 3).astype(np.float16)
    else:
        x = r.integers(-7, 8, size=(H, W, C), dtype=np.int8)
    hex_x = x.tobytes().hex()
    nodes = []
    prev = 'x'
    outs = []
    for i, wt in enumerate(w_list):
        if isinstance(wt, tuple):
            w, kh, kw, pad_i = wt
        else:
            w, kh, kw, pad_i = wt, KH, KW, pad
        out = ['y', 'z'][i]
        nd = dict(op='conv', **{'in': [prev]}, out=out, H=H, W=W, C=C, OC=OC,
                  KH=kh, KW=kw, pad=pad_i, dtype=dtype, w_hex=w.tobytes().hex())
        if dtype == 'i8':
            nd['per_tensor'] = per_tensor
            nd['xs'] = xs
            nd['xb'] = xb
            nd['cs'] = cs
        nodes.append(nd)
        outs.append(out)
        prev = out
    ir = {"inputs": [{"name": "x", "bytes": x.size * (2 if dtype == 'f16' else 1),
                      "init": "hex:" + hex_x}],
          "nodes": nodes, "outputs": [outs[-1]]}
    return ir, outs


def make_cases():
    cases = []
    # 1. f16 single 3x3 p1 16x16 C16 OC16
    w = rnd_f16((16, 3, 3, 16), -2, 3)
    ir, outs = conv_ir_block(16, 16, 16, 16, 3, 3, 1, 'f16', 1, [w])
    cases.append(('f16_k3_p1', ir))
    # 2. f16 1x1 p0
    w = rnd_f16((16, 1, 1, 16), -2, 3)
    ir, outs = conv_ir_block(16, 16, 16, 16, 1, 1, 0, 'f16', 2, [w])
    cases.append(('f16_1x1_p0', ir))
    # 3. f16 3x3 p1, H8 W16 OC8
    w = rnd_f16((8, 3, 3, 16), -2, 3)
    ir, outs = conv_ir_block(8, 16, 16, 8, 3, 3, 1, 'f16', 3, [w])
    cases.append(('f16_h8w16_oc8', ir))
    # 4. f16 3x3 p1, H16 W8
    w = rnd_f16((16, 3, 3, 16), -2, 3)
    ir, outs = conv_ir_block(16, 8, 16, 16, 3, 3, 1, 'f16', 4, [w])
    cases.append(('f16_h16w8', ir))
    # 5. f16 5x5 p2
    w = rnd_f16((16, 5, 5, 16), -2, 3)
    ir, outs = conv_ir_block(16, 16, 16, 16, 5, 5, 2, 'f16', 5, [w])
    cases.append(('f16_k5_p2', ir))
    # 6. chain conv 3x3 p1 -> 1x1 p0 (f16)
    w1 = rnd_f16((16, 3, 3, 16), -1, 2)
    w2 = rnd_f16((16, 1, 1, 16), -1, 2)
    ir, outs = conv_ir_block(16, 16, 16, 16, 3, 3, 1, 'f16', 6,
                             [(w1, 3, 3, 1), (w2, 1, 1, 0)])
    cases.append(('f16_chain_3x3_1x1', ir))
    # 7. chain conv 3x3 p1 -> 3x3 p1 (f16); kernel shape from first node only here
    #    (both nodes use same KH/KW/pad, so 3x3->3x3)
    w1 = rnd_f16((16, 3, 3, 16), -1, 2)
    w2 = rnd_f16((16, 3, 3, 16), -1, 2)
    ir, outs = conv_ir_block(16, 16, 16, 16, 3, 3, 1, 'f16', 7, [w1, w2])
    cases.append(('f16_chain_3x3_3x3', ir))
    # 8. conv f16 -> tile_add_f16 (mixed graph, edge conv->tile)
    wc = rnd_f16((16, 3, 3, 16), -2, 3)
    ir, outs = conv_ir_block(16, 16, 16, 16, 3, 3, 1, 'f16', 8, [wc])
    c = rnd_f16((16, 16, 16), -3, 4)
    ir['inputs'].append({"name": "c", "bytes": c.size * 2, "init": "hex:" + c.tobytes().hex()})
    ir['nodes'].append({"op": "tile_add_f16", "in": ["y", "c"], "out": "v", "len": 16 * 16 * 16})
    ir['outputs'] = ["y", "v"]
    cases.append(('f16_conv_tile_add', ir))
    # 9. i8 per-tensor 3x3 p1
    w = rnd_i8((16, 3, 3, 16))
    ir, outs = conv_ir_block(16, 16, 16, 16, 3, 3, 1, 'i8', 9, [w],
                             per_tensor=True, xs=1 / 64.0, xb=5.0, cs=1.0)
    cases.append(('i8_k3_p1_pt', ir))
    # 10. i8 per-channel 3x3 p1
    w = rnd_i8((16, 3, 3, 16))
    xs = [1 / 64.0 * (i + 1) for i in range(16)]
    ir, outs = conv_ir_block(16, 16, 16, 16, 3, 3, 1, 'i8', 10, [w],
                             per_tensor=False, xs=xs, xb=0.0, cs=1.0)
    cases.append(('i8_k3_p1_pc', ir))
    # 11. i8 chain 3x3 -> 1x1? kernel params shared in conv_ir_block; use 3x3->3x3 per-tensor
    w1 = rnd_i8((16, 3, 3, 16))
    w2 = rnd_i8((16, 3, 3, 16))
    ir, outs = conv_ir_block(16, 16, 16, 16, 3, 3, 1, 'i8', 11, [w1, w2],
                             per_tensor=True, xs=1 / 32.0, xb=0.0, cs=1.0)
    cases.append(('i8_chain_3x3_3x3', ir))
    # 12. i8 per-channel OC32 (test tile/pack alignment)
    w = rnd_i8((32, 3, 3, 16))
    xs = [1 / 128.0 * (i + 1) for i in range(32)]
    ir, outs = conv_ir_block(16, 16, 16, 32, 3, 3, 1, 'i8', 12, [w],
                             per_tensor=False, xs=xs, xb=0.0, cs=1.0)
    cases.append(('i8_k3_p1_pc_oc32', ir))
    return cases


def emit_in_files(ir, compiled, d):
    """Write zero-padded .bin for every hex-initialized buffer (inputs + generated)."""
    written = []
    for name, b in compiled['bufs'].items():
        init = b['init']
        if not init.startswith('hex:'):
            continue
        raw = bytes.fromhex(init[4:])
        size = b['size']
        if len(raw) > size:
            raise SystemExit('hex buffer %s: raw %d > size %d' % (name, len(raw), size))
        p = os.path.join(d, name + '.bin')
        with open(p, 'wb') as f:
            f.write(raw + b'\x00' * (size - len(raw)))
        written.append((name, p))
    return written


def adb(*a, check=True):
    r = subprocess.run([ADB, '-s', SERIAL, *a], capture_output=True, text=True)
    if check and r.returncode != 0:
        print('ADB FAIL', a, r.stdout[-500:], r.stderr[-500:])
    return r


def run_case(name, ir, tmp, dev=True):
    d = os.path.join(tmp, name)
    os.makedirs(d, exist_ok=True)
    c = GC.compile_graph(ir)
    env = GC.interpret(ir, c)
    exp = {n: bytes(env[n]) for n in ir['outputs']}
    open(os.path.join(d, 'plan.xkg'), 'w').write(c['plan'])
    infiles = emit_in_files(ir, c, d)
    # plan's hex inputs were downgraded to "in" -> must be overridden by --in-file.
    plan_in = [l.split()[1] for l in c['plan'].splitlines() if l.startswith('buf ')]
    need_in = [n for n, _ in infiles if n in plan_in and ('buf %s ' % n) in c['plan']]
    if not dev:
        print('--- %-22s bufs=%d nodes=%d infiles=%s outputs=%s' % (
            name, len(c['bufs']), len(c['nodes']), [n for n, _ in infiles], list(exp)))
        return True
    rem = DEV_DIR + '/' + name
    adb('shell', 'mkdir -p ' + rem, check=False)
    # push runner + ELFs once per case (cheap, idempotent)
    adb('push', RUNNER, DEV_DIR + '/xmnpu_kgraph_run')
    adb('push', CONV_ELF, DEV_DIR + '/convSplitHW.elf')
    adb('push', TILE_ELF, DEV_DIR + '/demo_add_f16_add.elf')
    adb('push', os.path.join(d, 'plan.xkg'), rem + '/plan.xkg')
    args = []
    for n, p in infiles:
        adb('push', p, rem + '/' + n + '.bin')
        args += ['--in-file', '%s:%s.bin' % (n, n)]
    for n in ir['outputs']:
        args += ['--out-file', '%s:out_%s.bin' % (n, n)]
    sh = ('su -c "{ flock -x 0; cd %s && LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 '
          'timeout 20 ../xmnpu_kgraph_run --plan plan.xkg --elf-dir .. %s; } 0< %s"'
          % (rem, ' '.join(args), DEV_LOCK))
    r = adb('shell', sh, check=False)
    lines = [l for l in (r.stdout + r.stderr).splitlines() if l.strip()]
    ok = True
    for n in ir['outputs']:
        gotp = os.path.join(d, 'out_%s.bin' % n)
        if os.path.exists(gotp):
            os.remove(gotp)
        adb('pull', rem + '/out_%s.bin' % n, gotp, check=False)
        if not os.path.exists(gotp):
            print('  [%s] FAIL no out_%s.bin' % (name, n))
            ok = False
            continue
        got = open(gotp, 'rb').read()
        e = exp[n]
        if got == e:
            print('  [%s] %s PASS (%d B)' % (name, n, len(got)))
        else:
            ok = False
            ng = min(len(got), len(e))
            nd = sum(1 for a, b in zip(got[:ng], e[:ng]) if a != b)
            print('  [%s] %s FAIL len got=%d exp=%d ndiff=%d' % (name, n, len(got), len(e), nd))
            dt = np.float16 if 'i8' not in name else np.int8
            if 'f16' in name or n in ('y',):
                ga = np.frombuffer(got, dtype=np.uint8)
                ea = np.frombuffer(e, dtype=np.uint8)
                idx = np.flatnonzero(ga != ea)[:8]
                print('    first diff bytes:', [(int(i), int(ga[i]), int(ea[i])) for i in idx])
    if not ok:
        print('  device rc=%d' % r.returncode)
        for l in lines[:25]:
            print('   |', l)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--local-only', action='store_true')
    ap.add_argument('--only', default=None)
    a = ap.parse_args()
    tmp = '/tmp/xmnpu_conv_graph'
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    cases = make_cases()
    if a.only:
        cases = [c for c in cases if a.only in c[0]]
    ok = 0
    for name, ir in cases:
        if run_case(name, ir, tmp, dev=not a.local_only):
            ok += 1
    print('RESULT %d/%d' % (ok, len(cases)))
    return 0 if ok == len(cases) or a.local_only else 1


if __name__ == '__main__':
    sys.exit(main())
