#!/usr/bin/env python3
"""Device test: Gather op in xmnpu_graph_compiler via stock gatherInt8TmaSt /
gatherHalfTmaSt / gatherUint8TmaSt raw kernel nodes (ABI: notes/xmnpu-gather-raw.md).

Usage:
  tools/test_xmnpu_gather_graph.py              # all cases on device
  tools/test_xmnpu_gather_graph.py --local-only # compile + interpret only
  tools/test_xmnpu_gather_graph.py --only axis0 # subset by substring
"""
import argparse, os, subprocess, sys
import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(WS, 'tools'))
import xmnpu_graph_compiler as GC

ADB = os.environ.get('ADB', '/usr/bin/adb')
SERIAL = os.environ.get('SERIAL', '192.168.233.158:5555')
RUNNER = os.path.join(WS, 'tools/npu/out/xmnpu_kgraph_run')
ELF = os.path.join(WS, 'artifacts/mac-analysis/kernels/elf30_gatherFloat.elf')
DEV_DIR = '/data/local/tmp/fsr4_npu/xmnpu'
DEV_LOCK = '/data/local/tmp/fsr4_npu/.devlock'
RNG = np.random.default_rng(20261217)


def g_ir(name, dtype, dims, axis, K, idx, data=None):
    bpp = 2 if dtype == 'f16' else 1
    if data is None:
        raw = RNG.integers(0, 256, size=int(np.prod(dims)) * bpp, dtype=np.uint8).tobytes()
    else:
        raw = data.tobytes() if hasattr(data, 'tobytes') else bytes(data)
    ir = {
        'inputs': [{'name': name + '_x', 'bytes': len(raw), 'init': 'hex:' + raw.hex()}],
        'nodes': [{'op': 'gather', 'in': [name + '_x'], 'out': name + '_y',
                   'dims': dims, 'axis': axis, 'K': K, 'dtype': dtype,
                   'idx_hex': np.asarray(idx, dtype='<i4').tobytes().hex()}],
        'outputs': [name + '_y'],
    }
    return ir


def ref_gather(ir):
    nd = ir['nodes'][0]
    dt = nd['dtype']; bpp = 2 if dt == 'f16' else 1
    data = bytes.fromhex(ir['inputs'][0]['init'][4:])
    dims = nd['dims']; axis = nd['axis'] % len(dims)
    K = nd['K']; idx = np.frombuffer(bytes.fromhex(nd['idx_hex']), dtype='<i4')
    outer = int(np.prod(dims[:axis])); D = dims[axis]; inner = int(np.prod(dims[axis + 1:]))
    xb = np.frombuffer(data, dtype=np.uint8).reshape(outer, D, inner * bpp)
    return xb[:, idx, :].reshape(-1).tobytes()


def cases():
    out = []
    out.append(('i8_axis0', g_ir('g0', 'i8', [8, 32], 0, 5, [1, 4, 7, 2, 5])))
    out.append(('i8_axis1', g_ir('g1', 'i8', [8, 32], 1, 5, [1, 4, 7, 10, 13])))
    out.append(('f16_r3_axis1', g_ir('g2', 'f16', [2, 8, 4], 1, 3, [7, 0, 5])))
    out.append(('u8_r3_axis1', g_ir('g3', 'u8', [2, 8, 4], 1, 5, [1, 6, 2, 4, 0])))
    # channel concat via gather: data [2N=8,16] -> pick interleaved rows -> [8,16] == [4,32]
    out.append(('i8_concat2', g_ir('g4', 'i8', [8, 16], 0, 8, [0, 4, 1, 5, 2, 6, 3, 7])))
    # stride-2 row subsample [H=6,W=4,C=2] axis0 K=3
    out.append(('i8_stride2', g_ir('g5', 'i8', [6, 4, 2], 0, 3, [0, 2, 4])))
    # channel slice C=16 of C=32 viewed [H*W=4, C=32] axis1 K=16
    out.append(('i8_slice_c16', g_ir('g6', 'i8', [4, 32], 1, 16, list(range(4, 20)))))
    # chain: tile_add_f16 (512 elems) -> gather on [8,16,4] axis1 K=3
    fa = RNG.integers(-3, 4, size=512).astype(np.float16)
    fb = RNG.integers(-3, 4, size=512).astype(np.float16)
    ra = fa.tobytes(); rb = fb.tobytes()
    ir_chain = {
        'inputs': [{'name': 'ca', 'bytes': 1024, 'init': 'hex:' + ra.hex()},
                   {'name': 'cb', 'bytes': 1024, 'init': 'hex:' + rb.hex()}],
        'nodes': [
            {'op': 'tile_add_f16', 'in': ['ca', 'cb'], 'out': 'ct', 'len': 512},
            {'op': 'gather', 'in': ['ct'], 'out': 'cg', 'dims': [8, 16, 4], 'axis': 1,
             'K': 3, 'dtype': 'f16', 'idx_hex': np.asarray([0, 5, 15], dtype='<i4').tobytes().hex()},
        ],
        'outputs': ['cg'],
    }
    out.append(('chain_tile_gather_f16', ir_chain))
    return out


def emit_in_files(ir, compiled, d):
    out = []
    for name, b in compiled['bufs'].items():
        init = b['init']
        if not init.startswith('hex:'):
            continue
        raw = bytes.fromhex(init[4:])
        size = b['size']
        assert len(raw) <= size, (name, len(raw), size)
        p = os.path.join(d, name + '.bin')
        with open(p, 'wb') as f:
            f.write(raw + b'\x00' * (size - len(raw)))
        out.append((name, p))
    return out


def adb(*a, check=True):
    r = subprocess.run([ADB, '-s', SERIAL, *a], capture_output=True, text=True)
    if check and r.returncode != 0:
        print('ADB FAIL', a, r.stdout[-400:], r.stderr[-400:])
    return r


def run_case(name, ir, tmp, dev):
    d = os.path.join(tmp, name)
    os.makedirs(d, exist_ok=True)
    compiled = GC.compile_graph(ir)
    env = GC.interpret(ir, compiled)
    exp = {n: bytes(env[n]) for n in ir['outputs']}
    # independent reference (not via interpret); skip for chains (node[0] is tile)
    nd = ir['nodes'][-1]
    if len(ir['nodes']) == 1:
        comp_ref = ref_gather(ir)
    else:
        # chain reference: tile add f16 then gather
        a = np.frombuffer(bytes.fromhex(ir['inputs'][0]['init'][4:]), dtype=np.float16)
        b = np.frombuffer(bytes.fromhex(ir['inputs'][1]['init'][4:]), dtype=np.float16)
        t = (a + b).astype(np.float16).tobytes()
        xb = np.frombuffer(t, dtype=np.uint8).reshape(8, 16, 8)
        comp_ref = xb[:, [0, 5, 15], :].reshape(-1).tobytes()
    exp0 = exp[ir['outputs'][0]]
    bpp = 2 if nd['dtype'] == 'f16' else 1
    outer = int(np.prod(nd['dims'][:nd['axis'] % len(nd['dims'])]))
    inner = int(np.prod(nd['dims'][nd['axis'] % len(nd['dims']) + 1:]))
    nbytes = outer * nd['K'] * inner * bpp
    assert exp0[:nbytes] == comp_ref, 'host interpret != ref for %s' % name
    open(os.path.join(d, 'plan.xkg'), 'w').write(compiled['plan'])
    infiles = emit_in_files(ir, compiled, d)
    if not dev:
        print('  [host %-22s] PASS interpret==ref; plan nodes=%d bufs=%d' % (name, len(compiled['nodes']), len(compiled['bufs'])))
        return True
    adb('shell', 'mkdir -p ' + DEV_DIR + '/gx/' + name, check=False)
    adb('push', RUNNER, DEV_DIR + '/xmnpu_kgraph_run')
    adb('push', ELF, DEV_DIR + '/elf30_gatherFloat.elf')
    adb('push', os.path.join(WS, 'artifacts/xmnpu/tile/elfs/demo_add_f16_add.elf'),
        DEV_DIR + '/demo_add_f16_add.elf')
    rem = DEV_DIR + '/gx/' + name
    adb('push', os.path.join(d, 'plan.xkg'), rem + '/plan.xkg')
    args = []
    for n, p in infiles:
        adb('push', p, rem + '/' + n + '.bin')
        args += ['--in-file', '%s:%s.bin' % (n, n)]
    for n in ir['outputs']:
        args += ['--out-file', '%s:out_%s.bin' % (n, n)]
    sh = ('su -c "{ flock -x 0; cd %s && LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 '
          'timeout 20 ../../xmnpu_kgraph_run --plan plan.xkg --elf-dir ../.. %s; } 0< %s"'
          % (rem, ' '.join(args), DEV_LOCK))
    r = adb('shell', sh, check=False)
    ok = True
    for n in ir['outputs']:
        gp = os.path.join(d, 'out_%s.bin' % n)
        if os.path.exists(gp):
            os.remove(gp)
        adb('pull', rem + '/out_%s.bin' % n, gp, check=False)
        if not os.path.exists(gp):
            print('  [dev %-22s] FAIL no out file; log=%s' % (name, (r.stdout + r.stderr)[-300:].replace('\n', ' | ')))
            ok = False
            continue
        got = open(gp, 'rb').read()
        if got != exp[n]:
            ndiff = sum(1 for a, b in zip(got, exp[n]) if a != b)
            print('  [dev %-22s] FAIL ndiff=%d got[:16]=%s exp[:16]=%s' % (name, ndiff, got[:16].hex(), exp[n][:16].hex()))
            print((r.stdout + r.stderr)[-400:])
            ok = False
        else:
            tail = [l for l in (r.stdout + r.stderr).splitlines() if 'Launch' in l or 'ms' in l]
            print('  [dev %-22s] PASS (%s)' % (name, '; '.join(tail[-1:])[:90]))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--local-only', action='store_true')
    ap.add_argument('--only', default='')
    a = ap.parse_args()
    tmp = '/tmp/xmnpu_gather_graph'
    os.makedirs(tmp, exist_ok=True)
    npass = 0; nfail = 0
    for name, ir in cases():
        if a.only and a.only not in name:
            continue
        print(name, end='\n')
        ok = run_case(name, ir, tmp, not a.local_only)
        npass += ok; nfail += (not ok)
    print('gather graph: %d PASS / %d FAIL' % (npass, nfail))
    sys.exit(1 if nfail else 0)


if __name__ == '__main__':
    main()
