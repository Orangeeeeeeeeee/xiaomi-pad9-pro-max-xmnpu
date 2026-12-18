#!/usr/bin/env python3
"""Host-side helpers + device runner for stock dense quant kernels (Quant_*_Gen).

Target kernels live in artifacts/mac-analysis/kernels/elf43_Quant_* (extracted
as artifacts/xmnpu/quantraw/quant.elf).  ABI reverse-engineered in
notes/xmnpu-quantraw.md:

  kernel name = Quant_In{float|__half}_Scale{float|__half}_Out{int8,uint8,int16,uint16}_t_Gen
  9 params (per-tensor scale/zp only):
    p0 64B TMA descriptor: OUTPUT fp->int tensor, fmt 1 (i8/u8) or 2 (i16/u16), gid=2, P1={W,R,1}, P2={W,R,1,1}, P3={W,1,1,1}
    p1 64B TMA descriptor: INPUT  fp tensor, fmt 2 (f16) or 3 (f32), gid=1, same dims
    p2 u32 0
    p3 u32 rows per block (xnnl uses min(R,8); 1..8 with matching dispatch verified)
    p4 u32 cols W
    p5 u32 0
    p6 u32 total rows R
    p7 u64 VA of scale scalar (f16 or f32, first element)
    p8 u64 VA of zero-point scalar (same dtype as output, first element)
  node config: thdblk={32,1,1} REQUIRED for raw launch; dispatch=grid=ceil(R/rpb);
               shared=0x20000, interleave=1, traversal=2 (0/1 also work).
               NOTE xnnl shim trace uses thdblk={32*rpb,1,1}; raw launches with
               block > 32 write wrong values (see notes/xmnpu-quantraw.md).
  Output element = sat_out(rne(float32(x) * (1.0f/float32(scale))) + zp), RNE ties-to-even;
               scale is first narrowed to scale_dtype (f16 -> half), then widened to f32,
               reciprocal in f32; division by scale does NOT match. zp is integer add.
  TMA bit22 must be 0 on O3 (xnnlAddQuantKernelNode sets it and writes nothing).
  TMA descriptor: P1={W,R,1}, P2={W,R,1,1}, P3={W,1,1,1} (P3[1] must be 1
  per notes/xmnpu-isa-tile-smem.md; kgraph_run shorthand WxR sets P3[1]=R
  which corrupts wide tensors, so node_line spells out P1:P2:P3 explicitly).

Public API:
  kernel_name(in_dtype, scale_dtype, out_dtype) -> str
  tma_struct(fmt, gid, W, R) -> bytes (64B, VA patched by runner tma arg)
  make_scale_zp(scale, zp, scale_dtype='f16', out_dtype='i8') -> (bytes, bytes)
  quant_ref(x, scale, zp, out_dtype, in_dtype='f16', scale_dtype=None) -> numpy array
  node_line(nid, elf, W, R, in_dtype='f16', out_dtype='i8', scale_dtype=None,
            buf_in='in', buf_out='out', buf_scale='scale', buf_zp='zp',
            block=None, rows_per_block=None, shared=0x20000) -> (str, dict)
  plan_text(...) -> str
  run_plan(W, R, x, scale, zp, ...) -> dict, used by CLI and tests
"""
import os, struct, subprocess, sys, tempfile, time
import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADB = os.environ.get('ADB', '/usr/bin/adb')
SERIAL = os.environ.get('SERIAL', '192.168.233.158:5555')
RUNNER = os.path.join(WS, 'tools/npu/out/xmnpu_kgraph_run')
ELF_SRC = os.path.join(WS, 'artifacts/xmnpu/quantraw/quant.elf')
ELF_FALLBACK = os.path.join(WS, 'artifacts/mac-analysis/kernels/elf43_Quant_In__half_Scale__half_Outint16_t_Gen.elf')
DEV_DIR = '/data/local/tmp/fsr4_npu/xmnpu/quantraw'
DEV_LOCK = '/data/local/tmp/fsr4_npu/.devlock'

_IN_TAG = {'f16': '__half', 'f32': 'float'}
_SC_TAG = {'f16': '__half', 'f32': 'float'}
_OUT_TAG = {'i8': 'int8_t', 'u8': 'uint8_t', 'i16': 'int16_t', 'u16': 'uint16_t'}
_TMA_FMT = {'i8': 1, 'u8': 1, 'i16': 2, 'u16': 2, 'f16': 2, 'f32': 3}
_NP = {'f16': np.float16, 'f32': np.float32, 'i8': np.int8, 'u8': np.uint8,
       'i16': np.int16, 'u16': np.uint16}
_OUT_RANGE = {'i8': (-128, 127), 'u8': (0, 255), 'i16': (-32768, 32767), 'u16': (0, 65535)}
_SZ = {'f16': 2, 'f32': 4, 'i8': 1, 'u8': 1, 'i16': 2, 'u16': 2}


def kernel_name(in_dtype='f16', scale_dtype=None, out_dtype='i8'):
    in_dtype = in_dtype.lower()
    scale_dtype = in_dtype if scale_dtype is None else scale_dtype.lower()
    out_dtype = out_dtype.lower()
    if in_dtype not in _IN_TAG:
        raise ValueError('in_dtype must be f16/f32, got %r' % in_dtype)
    if scale_dtype not in _SC_TAG:
        raise ValueError('scale_dtype must be f16/f32, got %r' % scale_dtype)
    if out_dtype not in _OUT_TAG:
        raise ValueError('out_dtype must be i8/u8/i16/u16, got %r' % out_dtype)
    return 'Quant_In%s_Scale%s_Out%s_Gen' % (
        _IN_TAG[in_dtype], _SC_TAG[scale_dtype], _OUT_TAG[out_dtype])


def tma_struct(fmt, gid, W, R, va=0):
    """64B TMA descriptor.  VA at 0x15..0x19 (5 bytes); p1={W,R,1}, p2={W,R,1,1}, p3={W,1,1,1} (P3[1] must be 1)."""
    b = bytearray(64)
    w0 = (int(fmt) & 7) | (3 << 3) | ((int(gid) & 0xffff) << 5) | (1 << 26)
    struct.pack_into('<I', b, 0, w0)
    def u16(off, v):
        struct.pack_into('<H', b, off, int(v) & 0xffff)
    u16(8, W); u16(10, R); u16(12, 1)
    u16(14, W); u16(16, R); u16(18, 1); b[20] = 1
    v = int(va) & 0xffffffffff
    b[21:24] = struct.pack('<I', v & 0xffffff)[:3]
    b[24:26] = struct.pack('<H', (v >> 24) & 0xffff)
    u16(26, W); u16(28, 1); u16(30, 1)
    b[32] = 1; b[33] = 1
    u16(34, W); u16(36, 1); u16(38, 1)
    return bytes(b)


def make_scale_zp(scale, zp, scale_dtype='f16', out_dtype='i8', buf_bytes=256):
    """Pack scalar scale and zero-point buffers (first element used)."""
    sb = bytearray(buf_bytes)
    struct.pack_into('<' + ('e' if scale_dtype == 'f16' else 'f'), sb, 0, float(scale))
    zb = bytearray(buf_bytes)
    fmt = {'i8': '<b', 'u8': '<B', 'i16': '<h', 'u16': '<H'}[out_dtype]
    lo, hi = _OUT_RANGE[out_dtype]
    zv = min(max(int(zp), lo), hi)
    struct.pack_into(fmt, zb, 0, zv)
    return bytes(sb), bytes(zb)


def quant_ref(x, scale, zp, out_dtype='i8', in_dtype='f16', scale_dtype=None):
    """Reference: sat(rne(float32(x) * inv_scale_f32) + zp), RNE ties-to-even.

    Device-probed formula (0 diffs across all dtypes): the scale is first
    narrowed to scale_dtype (f16 -> half rounded), widened to f32, then
    inverted in f32 (inv = 1.0f / scale32) and multiplied with x widened to
    f32; the product is rounded ties-to-even to int, zp is added as int and
    clamped to the output dtype range.  Division by scale does NOT match
    (f16 input, f32 scale 0.3: 8/4096 mismatches vs reciprocal multiply 0).
    """
    x = np.asarray(x)
    st = in_dtype if scale_dtype is None else scale_dtype
    sv = float(np.float16(scale)) if st == 'f16' else float(np.float32(scale))
    inv = np.float32(1.0) / np.float32(sv)
    v = x.astype(np.float32) * inv
    q = np.rint(v).astype(np.int64) + int(zp)
    lo, hi = _OUT_RANGE[out_dtype]
    return np.clip(q, lo, hi).astype(_NP[out_dtype])


def geometry(W, R, rows_per_block=None, block=None):
    """Return (rows_per_block, block_x, dispatch_x) matching xnnl's heuristic.

    xnnlAddQuantKernelNode (shim-traced, W=8..1024, R=1..240):
      rows_per_block = min(R, 8); dispatchDim/gridDim = ceil(R / rows_per_block).
    Raw launch verification: block_x must be 32 (32*rpb corrupts outputs at
    W>32); rpb must stay <=8 (rpb=R large with block=32 corrupts 320x240).
    """
    if rows_per_block is None:
        rows_per_block = min(int(R), 8)
    rows_per_block = max(1, min(int(rows_per_block), int(R)))
    if block is None:
        block = 32  # xnnl shim uses 32*rpb, but raw launch verified exact only at block=32
    disp = (int(R) + rows_per_block - 1) // rows_per_block
    return rows_per_block, int(block), disp


def node_line(nid, elf, W, R, in_dtype='f16', out_dtype='i8', scale_dtype=None,
              buf_in='in', buf_out='out', buf_scale='scale', buf_zp='zp',
              block=None, rows_per_block=None, shared=0x20000, traversal=2):
    """Return (node line, info dict).  Uses kgraph_run tma:/va:/u32: args."""
    scale_dtype = in_dtype if scale_dtype is None else scale_dtype
    in_fmt = _TMA_FMT[in_dtype]
    out_fmt = _TMA_FMT[out_dtype]
    kname = kernel_name(in_dtype, scale_dtype, out_dtype)
    rpb, block, disp = geometry(W, R, rows_per_block, block)
    # p0=out TMA, p1=in TMA (bit22=0, gid 2/1, P1={W,R,1}, P2={W,R,1,1}, P3={W,1,1,1})
    # p2=0, p3=rows_per_block (<=8), p4=W, p5=0, p6=rows R, p7=scaleVA, p8=zpVA
    args = [
        'arg=tma:%s:%d:2:%d,%d,1:%d,%d,1,1:%d,1,1,1' % (buf_out, out_fmt, W, R, W, R, W),
        'arg=tma:%s:%d:1:%d,%d,1:%d,%d,1,1:%d,1,1,1' % (buf_in, in_fmt, W, R, W, R, W),
        'arg=u32:0', 'arg=u32:%d' % rpb, 'arg=u32:%d' % W, 'arg=u32:0',
        'arg=u32:%d' % R,
        'arg=va:%s' % buf_scale, 'arg=va:%s' % buf_zp,
    ]
    hdr = ('block=%d,1,1 dispatch=%d,1,1 grid=%d,1,1 shared=0x%x '
           'interleave=1 traversal=%d subgrid=0 gridid=0' % (block, disp, disp, shared, traversal))
    line = 'node %s %s %s %s %s' % (nid, elf, kname, ' '.join(args), hdr)
    info = {
        'kernel': kname, 'W': W, 'R': R, 'in_dtype': in_dtype,
        'out_dtype': out_dtype, 'scale_dtype': scale_dtype,
        'in_bytes': W * R * _SZ[in_dtype], 'out_bytes': W * R * _SZ[out_dtype],
        'in_fmt': in_fmt, 'out_fmt': out_fmt,
        'rows_per_block': rpb, 'block': block, 'dispatch': disp,
    }
    return line, info


def plan_text(W, R, in_dtype='f16', out_dtype='i8', scale_dtype=None, elf='quant.elf',
              buf_scale_bytes=256, buf_zp_bytes=256, block=None, rows_per_block=None):
    scale_dtype = in_dtype if scale_dtype is None else scale_dtype
    line, info = node_line('q1', elf, W, R, in_dtype, out_dtype, scale_dtype,
                           block=block, rows_per_block=rows_per_block)
    plan = '\n'.join([
        'buf in %d in' % info['in_bytes'],
        'buf out %d out' % info['out_bytes'],
        'buf scale %d in' % buf_scale_bytes,
        'buf zp %d in' % buf_zp_bytes,
        line,
    ]) + '\n'
    return plan, info


def _adb(*a, check=True, timeout=60):
    r = subprocess.run([ADB, '-s', SERIAL, *a], capture_output=True, text=True,
                       timeout=timeout)
    if check and r.returncode != 0:
        raise RuntimeError('adb %r rc=%d\n%s\n%s' % (a, r.returncode, r.stdout[-500:], r.stderr[-500:]))
    return r


def push_elf(dev_dir=DEV_DIR):
    _adb('shell', 'mkdir -p ' + dev_dir, check=False)
    src = ELF_SRC if os.path.exists(ELF_SRC) else ELF_FALLBACK
    _adb('push', src, dev_dir + '/quant.elf')
    _adb('push', RUNNER, dev_dir + '/xmnpu_kgraph_run')
    return src


def run_plan(W, R, x, scale, zp, in_dtype='f16', out_dtype='i8', scale_dtype=None,
             dev=False, dev_dir=DEV_DIR, block=None, rows_per_block=None, timeout=30, tag='t',
             keep_tmp=None):
    """Run one quant node on device (or local-only plan generation)."""
    scale_dtype = in_dtype if scale_dtype is None else scale_dtype
    x = np.ascontiguousarray(x.astype(_NP[in_dtype])).reshape(R, W)
    scale = float(scale); zp = int(zp)
    sb, zb = make_scale_zp(scale, zp, scale_dtype, out_dtype)
    plan, info = plan_text(W, R, in_dtype, out_dtype, scale_dtype, block=block,
                           rows_per_block=rows_per_block)
    info.update({'plan': plan, 'scale': scale, 'zp': zp})
    if not dev:
        info['exp'] = quant_ref(x, scale, zp, out_dtype)
        return info
    tmp = keep_tmp or tempfile.mkdtemp(prefix='xnpq_')
    os.makedirs(tmp, exist_ok=True)
    open(os.path.join(tmp, 'plan.xkg'), 'w').write(plan)
    open(os.path.join(tmp, 'in.bin'), 'wb').write(x.tobytes())
    open(os.path.join(tmp, 'scale.bin'), 'wb').write(sb)
    open(os.path.join(tmp, 'zp.bin'), 'wb').write(zb)
    push_elf(dev_dir)
    rem = dev_dir + '/' + tag
    _adb('shell', 'mkdir -p ' + rem, check=False)
    for f in ['plan.xkg', 'in.bin', 'scale.bin', 'zp.bin']:
        _adb('push', os.path.join(tmp, f), rem + '/' + f)
    sh = ('su -c "{ flock -x 0; cd %s && LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 '
          'timeout %d ../xmnpu_kgraph_run --plan plan.xkg --elf-dir .. '
          '--in-file in:in.bin --in-file scale:scale.bin --in-file zp:zp.bin '
          '--out-file out:out.bin; } 0< %s"'
          % (rem, timeout, DEV_LOCK))
    r = _adb('shell', sh, check=False, timeout=timeout + 30)
    out_local = os.path.join(tmp, 'out.bin')
    if os.path.exists(out_local):
        os.remove(out_local)
    _adb('pull', rem + '/out.bin', out_local, check=False)
    info['stdout'] = r.stdout
    info['stderr'] = r.stderr
    info['rc'] = r.returncode
    info['tmp'] = tmp
    if os.path.exists(out_local):
        got = np.frombuffer(open(out_local, 'rb').read(), dtype=_NP[out_dtype])
        info['out_bytes_file'] = len(open(out_local, 'rb').read())
        info['got'] = got
        exp = quant_ref(x, scale, zp, out_dtype, in_dtype, scale_dtype).reshape(-1)
        info['exp'] = exp
        if got.size == exp.size:
            info['ndiff'] = int(np.count_nonzero(got != exp))
            diff = np.abs(got.astype(np.int64) - exp.astype(np.int64))
            info['maxerr'] = int(diff.max()) if diff.size else 0
        else:
            info['ndiff'] = None
    return info


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description='stock dense quant kernel probes')
    ap.add_argument('--W', type=int, default=8)
    ap.add_argument('--R', type=int, default=4)
    ap.add_argument('--in-dtype', default='f16', choices=['f16', 'f32'])
    ap.add_argument('--scale-dtype', default=None, choices=['f16', 'f32'])
    ap.add_argument('--out-dtype', default='i8', choices=['i8', 'u8', 'i16', 'u16'])
    ap.add_argument('--scale', type=float, default=0.5)
    ap.add_argument('--zp', type=int, default=0)
    ap.add_argument('--block', type=int, default=None)
    ap.add_argument('--pattern', default='random')
    ap.add_argument('--local-only', action='store_true')
    a = ap.parse_args(argv)
    rng = np.random.default_rng(0)
    n = a.W * a.R
    if a.pattern == 'random':
        x = (rng.integers(0, 12, size=n) - 6) * (1.0 / 16.0)
    elif a.pattern == 'ties':
        x = (np.arange(n) % 32 - 16) * 0.0625
    else:
        x = (rng.integers(0, 4096, size=n) - 2048) * 0.0005
    r = run_plan(a.W, a.R, x, a.scale, a.zp, a.in_dtype, a.out_dtype, a.scale_dtype,
                 dev=not a.local_only, block=a.block)
    print('kernel', r['kernel'], 'plan:')
    print(r['plan'])
    if 'got' in r:
        print('rc=%d ndiff=%s maxerr=%s out_file_bytes=%s' % (
            r['rc'], r.get('ndiff'), r.get('maxerr'), r.get('out_bytes_file')))
        print((r['stdout'] + r['stderr'])[-1200:])
    return 0


if __name__ == '__main__':
    sys.exit(main())
