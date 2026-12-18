#!/usr/bin/env python3
"""Host-side helpers for stock convSplitHW raw-kernel nodes (xmnpu graph compiler).

Generates the 20 xparams (5 structs + 15 u32) from the formulas in
notes/xmnpu-conv-raw.md, the i8 weight reorder (wdst) and SDP buffers, and a
plan `node ...` line for tools/npu/out/xmnpu_kgraph_run.

Public API:
  conv_node_params(H, W, C, OC, KH, KW, pad=1, stride=1, dtype='f16',
                   per_channel=True, padval=0, sdp_n=None, p17=None, p18=None) -> dict
       {'s': [bytes s0..s4], 'scalars': [p5..p19], 'OH':OH, 'OW':OW,
        'in_size':..., 'w_size':..., 'out_size':..., 'sdp_size':...}
  i8_reorder(w, KH, KW, C, OC) -> bytes   # w: numpy int8 [OC,KH,KW,C] or bytes
  sdp_plan(...) -> dict  # SDP chunked layout / resolved operands / p17,p18,n
  make_sdp(dtype, per_tensor=True, xs=1.0, xb=0.0, cs=1.0, ...,
           p17=None, p18=None, OC=None) -> bytes
  node_line(...) -> str

SDP (s4) layout, device-probed in notes/xmnpu-mvs-probe.md §1:
  64B header = 16 floats [h_xs, h_xb, 1, 0, 1, h_cs, h_cb, 0...] (ew/act are
  inert; 1/0/1 kept for compatibility).  Per-OC arrays are stored in 32-float
  (128B) slots, 32-channel chunks, active arrays in order xs, xb, cs, cb:
    offset_float(a_idx, chunk g) = 16 + (g * n_active + a_idx) * 32
  p17 (dequant): 1=xs scalar, 2=xs arr, 3=xs=1+xb scalar, 4=xs=1+xb arr,
                 5=xs+xb scalar, 6=xs scalar+xb arr, 7=xs arr+xb scalar,
                 8=xs+xb arr.  p18 (quant): symmetric for cs/cb.
  SDP TMA box limit is 256 floats (1KB); larger layouts are rejected.
"""
import struct

SDP_MAX_FLOATS = 256

def align(x, a):
    return (x + a - 1) // a * a

def _is_seq(v):
    return hasattr(v, '__len__') and not isinstance(v, (str, bytes, bytearray))

def _xs_arr(p): return p in (2, 7, 8)
def _xb_arr(p): return p in (4, 6, 8)
def _cs_arr(p): return p in (2, 7, 8)
def _cb_arr(p): return p in (4, 6, 8)

def _infer_mode(x, b):
    sx, sb = _is_seq(x), _is_seq(b)
    if sx and sb:
        return 8
    if sx:
        return 7
    if sb:
        return 6
    return 5

def sdp_n_floats(p17, p18, OC):
    """Number of float slots in the s4 SDP buffer for modes p17/p18."""
    n_active = sum([_xs_arr(p17), _xb_arr(p17), _cs_arr(p18), _cb_arr(p18)])
    if n_active == 0:
        return 16
    if OC is None:
        raise ValueError('SDP per-OC arrays need OC or array values')
    chunks = (int(OC) + 31) // 32
    return 16 + 32 * chunks * n_active

def sdp_plan(dtype='i8', per_tensor=True, xs=1.0, xb=0.0, cs=1.0, cb=0.0,
             p17=None, p18=None, OC=None):
    """Resolve SDP modes and build the chunked 64B-header + slot layout.

    Returns a dict with keys p17, p18, OC, xs/xb/cs/cb (float scalar or list of
    OC floats), arrays [(name, vals_list)], header, chunks, n_active, n, bytes.
    """
    if p17 is None:
        if _is_seq(xs) or _is_seq(xb):
            p17 = _infer_mode(xs, xb)
        elif per_tensor:
            p17 = 5
        else:
            raise ValueError('per-channel SDP needs xs/xb array (or explicit p17)')
    if p18 is None:
        if _is_seq(cs) or _is_seq(cb):
            p18 = _infer_mode(cs, cb)
        else:
            p18 = 5
    p17, p18 = int(p17), int(p18)
    if p17 not in range(1, 9):
        raise ValueError('SDP p17=%r not in 1..8' % (p17,))
    if p18 not in range(1, 9):
        raise ValueError('SDP p18=%r not in 1..8' % (p18,))
    # infer / validate OC from any sequence-valued operand
    for v in (xs, xb, cs, cb):
        if _is_seq(v):
            if OC is None:
                OC = len(v)
            elif len(v) != int(OC):
                raise ValueError('SDP array length %d != OC %d' % (len(v), int(OC)))
    if OC is not None:
        OC = int(OC)
        if OC < 1:
            raise ValueError('SDP OC=%d must be >= 1' % OC)
    def arr_val(v, name):
        nonlocal OC
        if _is_seq(v):
            vals = [float(x) for x in v]
            if OC is None:
                OC = len(vals)
            if len(vals) != OC:
                raise ValueError('SDP %s array length %d != OC %d' % (name, len(vals), OC))
            return vals
        if OC is None:
            raise ValueError('per-channel SDP %s needs OC or an array' % name)
        return [float(v)] * OC
    def scalar_val(v, name, mode, which):
        if _is_seq(v):
            raise ValueError('SDP p%s=%d expects scalar %s (got array)' % (mode, which, name))
        return float(v)
    # p17 -> xs / xb
    if _xs_arr(p17):
        xs_r = arr_val(xs, 'xs'); h_xs = 0.0
    elif p17 in (3, 4):
        scalar_val(xs, 'xs', 17, p17); xs_r = 1.0; h_xs = 1.0
    else:
        xs_r = scalar_val(xs, 'xs', 17, p17); h_xs = xs_r
    if _xb_arr(p17):
        xb_r = arr_val(xb, 'xb'); h_xb = 0.0
    elif p17 in (1, 2):
        scalar_val(xb, 'xb', 17, p17); xb_r = 0.0; h_xb = 0.0
    else:
        xb_r = scalar_val(xb, 'xb', 17, p17); h_xb = xb_r
    # p18 -> cs / cb
    if _cs_arr(p18):
        cs_r = arr_val(cs, 'cs'); h_cs = 0.0
    elif p18 in (3, 4):
        scalar_val(cs, 'cs', 18, p18); cs_r = 1.0; h_cs = 1.0
    else:
        cs_r = scalar_val(cs, 'cs', 18, p18); h_cs = cs_r
    if _cb_arr(p18):
        cb_r = arr_val(cb, 'cb'); h_cb = 0.0
    elif p18 in (1, 2):
        scalar_val(cb, 'cb', 18, p18); cb_r = 0.0; h_cb = 0.0
    else:
        cb_r = scalar_val(cb, 'cb', 18, p18); h_cb = cb_r
    arrays = []
    if _xs_arr(p17): arrays.append(('xs', xs_r))
    if _xb_arr(p17): arrays.append(('xb', xb_r))
    if _cs_arr(p18): arrays.append(('cs', cs_r))
    if _cb_arr(p18): arrays.append(('cb', cb_r))
    n_active = len(arrays)
    chunks = 0 if n_active == 0 else (OC + 31) // 32
    n = 16 + 32 * chunks * n_active
    if n > SDP_MAX_FLOATS:
        raise ValueError('SDP buffer needs %d floats (%d chunk(s) x %d active array(s)) > %d floats (1KB s4 TMA box limit); reduce OC or per-OC arrays'
                         % (n, chunks, n_active, SDP_MAX_FLOATS))
    b = bytearray(4 * n)
    struct.pack_into('<15f', b, 0, h_xs, h_xb, 1.0, 0.0, 1.0, h_cs, h_cb,
                     0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    for a_idx, (name, vals) in enumerate(arrays):
        for g in range(chunks):
            base_f = 16 + (g * n_active + a_idx) * 32
            jmax = min(32, OC - 32 * g)
            struct.pack_into('<%df' % jmax, b, 4 * base_f, *vals[32 * g:32 * g + jmax])
    return {'p17': p17, 'p18': p18, 'OC': OC, 'xs': xs_r, 'xb': xb_r,
            'cs': cs_r, 'cb': cb_r, 'arrays': arrays,
            'header': [h_xs, h_xb, 1.0, 0.0, 1.0, h_cs, h_cb],
            'chunks': chunks, 'n_active': n_active, 'n': n, 'bytes': bytes(b)}

def kprime(dtype, C, OC, KH, KW):
    if dtype == 'i8':
        return KH * align(KW * C, 32)
    if C % 16 == 0 and OC % 16 == 0:
        return KH * KW * C
    return align(KH * KW * C, 32)

def _u16s(buf, off, vals):
    buf[off:off+2] = struct.pack('<H', vals[0] & 0xffff)
    buf[off+2:off+4] = struct.pack('<H', vals[1] & 0xffff)
    buf[off+4:off+6] = struct.pack('<H', vals[2] & 0xffff)

def tma_struct(dtype, role, dims, dims2, padval=0):
    """role: 0=in, 1=weight, 2=out, 3=sdp. 64 bytes, VA at 0x15..0x19 left 0."""
    b = bytearray(64)
    is_i8 = dtype == 'i8'
    w0 = {0: (0x19 if is_i8 else 0x1a),
          1: (0x39 if is_i8 else 0x3a),
          2: (0x59 if is_i8 else 0x5a),
          3: 0x7b}[role]
    b[0] = w0
    b[1] = 0
    b[2] = 0x20 if role == 1 else 0
    b[3] = 0x04 if role == 3 else 0x05
    b[4] = padval & 0xff if role == 0 else 0
    _u16s(b, 0x08, dims)
    _u16s(b, 0x0e, dims)
    b[0x14] = 0x01
    # 0x15..0x19 = 5-byte device VA placeholder
    _u16s(b, 0x1a, dims2)
    b[0x20] = 0x01
    b[0x21] = 0x01
    _u16s(b, 0x22, dims2)
    return bytes(b)

def conv_s3(C, OC, KH, OW, OH, Wp, Hp, dtype):
    b = bytearray(56)
    v = (16 * KH) & 0xff
    b[0] = v; b[1] = v; b[2] = 0
    b[3] = 0x52 if dtype == 'f16' else 0x20
    struct.pack_into('<I', b, 4, 0x04000000)
    struct.pack_into('<I', b, 8, 0x00001041)
    _u16s(b, 0x0e, (C, Wp, Hp))
    _u16s(b, 0x14, (OC, OW, OH))
    b[0x1a] = 0x01; b[0x1b] = 0x01
    _u16s(b, 0x1c, (OC, OW, OH))
    return bytes(b)

def conv_node_params(H, W, C, OC, KH, KW, pad=1, stride=1, dtype='f16',
                     per_channel=True, padval=0, sdp_n=None, p17=None, p18=None):
    is_i8 = dtype == 'i8'
    Bpp = 1 if is_i8 else 2
    Hp = H + 2 * pad
    Wp = W + 2 * pad
    OH = (Hp - KH) // stride + 1
    OW = (Wp - KW) // stride + 1
    Kp = kprime(dtype, C, OC, KH, KW)
    s0 = tma_struct(dtype, 0, (C, W, H), (C, Wp, Hp), padval)
    s1 = tma_struct(dtype, 1, (Kp, OC, 1), (Kp, OC, 1))
    s2 = tma_struct(dtype, 2, (OC, OW, OH), (OC, OW, OH))
    # SDP TMA dims: N floats (16 = 64B header only).  n grows by 32-float slots
    # per active per-OC array (see sdp_plan); s4 TMA box limit is 256 floats.
    if p17 is None:
        p17 = 7 if per_channel else 5
    if p18 is None:
        p18 = 5
    if not is_i8:
        p17 = p18 = 0
    if sdp_n is None:
        n = sdp_n_floats(p17, p18, OC) if is_i8 else 16
    else:
        n = int(sdp_n)
    if n > SDP_MAX_FLOATS:
        raise ValueError('SDP TMA box %d floats > %d floats (1KB limit) for p17=%d p18=%d OC=%d'
                         % (n, SDP_MAX_FLOATS, p17, p18, OC))
    s4 = tma_struct(dtype, 3, (n, 1, 1), (n, 1, 1))
    s3 = conv_s3(C, OC, KH, OW, OH, Wp, Hp, dtype)
    A = 32 if is_i8 else 16
    p5 = Hp * C * align(Wp, A) * Bpp
    p6 = OH * align(OW * OC * Bpp, 512)
    p7 = OC * Kp * Bpp
    scalars = [p5, p6, p7, OH, OW, Hp, Wp,
               (-pad) & 0xffffffff, (-pad) & 0xffffffff,
               stride, stride, 1 if is_i8 else 0,
               p17 if is_i8 else 0,
                p18 if is_i8 else 0,
                0 if is_i8 else 1]
    assert len(scalars) == 15
    in_size = Hp * Wp * C * Bpp
    w_size = OC * Kp * Bpp
    out_size = OH * OW * OC * Bpp
    sdp_size = n * 4 if is_i8 else 0
    return {
        's': [s0, s1, s2, s3, s4], 'scalars': scalars, 'OH': OH, 'OW': OW,
        'Hp': Hp, 'Wp': Wp, 'Kp': Kp, 'in_size': in_size, 'w_size': w_size,
        'out_size': out_size, 'sdp_size': sdp_size,
    }

def i8_reorder(w, KH, KW, C, OC):
    """Reorder logical int8 weight [OC,KH,KW,C] -> xnnl wdst layout (see note)."""
    if hasattr(w, 'tobytes'):
        raw = bytes(w.astype('int8').tobytes())
    else:
        raw = bytes(w)
    assert len(raw) == OC * KH * KW * C, (len(raw), OC, KH, KW, C)
    Krow = KW * C
    Krow_pad = align(Krow, 32)
    Kp = KH * Krow_pad
    out = bytearray(OC * Kp)
    for kh in range(KH):
        for kb in range(Krow_pad // 32):
            for oc in range(OC):
                src0 = oc * KH * Krow + kh * Krow + kb * 32
                dst0 = ((kh * (Krow_pad // 32) + kb) * OC + oc) * 32
                for j in range(32):
                    k = kb * 32 + j
                    if k < Krow:
                        out[dst0 + j] = raw[src0 + j]
    return bytes(out)

def make_sdp(dtype, per_tensor=True, xs=1.0, xb=0.0, cs=1.0, ews=1.0, ewb=0.0, acts=1.0, cb=0.0,
             p17=None, p18=None, OC=None):
    """Build SDP buffer for i8 convSplitHW using the device-probed layout.

    Header 64B=16 floats [xs, xb, 1, 0, 1, cs, cb, 0...]; per-OC arrays in
    32-float slots grouped by 32-channel chunks in order xs, xb, cs, cb:
    offset_float(a_idx, chunk) = 16 + (chunk * n_active + a_idx) * 32.
    Legacy per_tensor=True maps to p17=5, p18=5.  per_tensor=False maps to
    p17=7,p18=5 when xs is a list (old 192B behavior for OC<=32 is byte-equal).
    See sdp_plan() for p17/p18 mode table and operands (xs/xb/cs/cb).
    """
    if p17 is None:
        if _is_seq(xs) or _is_seq(xb):
            p17 = _infer_mode(xs, xb)
        else:
            p17 = 5 if per_tensor else 7
    if p18 is None:
        if _is_seq(cs) or _is_seq(cb):
            p18 = _infer_mode(cs, cb)
        else:
            p18 = 5
    plan = sdp_plan('i8', per_tensor, xs=xs, xb=xb, cs=cs, cb=cb,
                    p17=p17, p18=p18, OC=OC)
    b = bytearray(plan['bytes'])
    if ews != 1.0 or ewb != 0.0 or acts != 1.0:
        # header slots 2..4 are inert on device (verified: 1/0/1 baseline)
        struct.pack_into('<3f', b, 8, float(ews), float(ewb), float(acts))
    return bytes(b)

def node_line(nid, elf, kernel, H, W, C, OC, KH, KW, pad=1, stride=1, dtype='f16',
              per_channel=True, buf_in='in', buf_w='w', buf_out='out', buf_sdp='sdp',
              padval=0, sdp_n=None, p17=None, p18=None):
    p = conv_node_params(H, W, C, OC, KH, KW, pad, stride, dtype, per_channel,
                         padval, sdp_n, p17, p18)
    args = []
    roles = [buf_in, buf_w, buf_out]
    for i, r in enumerate(roles):
        args.append('arg=va5:%s:%s' % (p['s'][i].hex(), r))
    args.append('arg=raw:%s:1' % p['s'][3].hex())
    if dtype == 'i8':
        args.append('arg=va5:%s:%s' % (p['s'][4].hex(), buf_sdp))
    else:
        args.append('arg=raw:%s:1' % p['s'][4].hex())
    args += ['arg=u32:%d' % v for v in p['scalars']]
    g = ('block=32,1,1 dispatch=1 grid=1 shared=0x20000 interleave=1 traversal=0 '
         'subgrid=0 gridid=0')
    return 'node %s %s %s %s %s' % (nid, elf, kernel, ' '.join(args), g), p

def selftest_tpl(dirpath='artifacts/xmnpu/conv_raw'):
    import os, glob
    # config table from tools/npu/scripts/conv_matrix.sh
    cfg = {
        'f16_3x3_p1': dict(H=16, W=16, C=16, OC=16, KH=3, KW=3, pad=1, dtype='f16', per_channel=False),
        'f16_3x3_p0': dict(H=16, W=16, C=16, OC=16, KH=3, KW=3, pad=0, dtype='f16', pc=False),
        'f16_3x3_p2': dict(H=16, W=16, C=16, OC=16, KH=3, KW=3, pad=2, dtype='f16', pc=False),
        'f16_5x5_p2': dict(H=16, W=16, C=16, OC=16, KH=5, KW=5, pad=2, dtype='f16', pc=False),
        'f16_2x2_p0': dict(H=16, W=16, C=16, OC=16, KH=2, KW=2, pad=0, dtype='f16', pc=False),
        'f16_1x1_p1': dict(H=16, W=16, C=16, OC=16, KH=1, KW=1, pad=1, dtype='f16', pc=False),
        'f16_1x1_p0': dict(H=16, W=16, C=16, OC=16, KH=1, KW=1, pad=0, dtype='f16', pc=False),
        'f16_3x3_p1_h8w16': dict(H=8, W=16, C=16, OC=16, KH=3, KW=3, pad=1, dtype='f16', pc=False),
        'f16_3x3_p1_h16w8': dict(H=16, W=8, C=16, OC=16, KH=3, KW=3, pad=1, dtype='f16', pc=False),
        'f16_3x3_p1_oc8': dict(H=16, W=16, C=16, OC=8, KH=3, KW=3, pad=1, dtype='f16', pc=False),
        'f16_1x1_p0_oc8': dict(H=16, W=16, C=16, OC=8, KH=1, KW=1, pad=0, dtype='f16', pc=False),
        'f16_3x3_p1_padval3': dict(H=16, W=16, C=16, OC=16, KH=3, KW=3, pad=1, dtype='f16', pc=False, padval=3),
        'i8_3x3_p1': dict(H=16, W=16, C=16, OC=16, KH=3, KW=3, pad=1, dtype='i8', pc=True),
        'i8_3x3_p1_oc32': dict(H=16, W=16, C=16, OC=32, KH=3, KW=3, pad=1, dtype='i8', pc=True),
        'i8_1x1_p0': dict(H=16, W=16, C=16, OC=16, KH=1, KW=1, pad=0, dtype='i8', pc=True),
        'i8_3x3_p1_h8w16': dict(H=8, W=16, C=16, OC=16, KH=3, KW=3, pad=1, dtype='i8', pc=True),
        'i8_3x3_p1_pertensor': dict(H=16, W=16, C=16, OC=16, KH=3, KW=3, pad=1, dtype='i8', pc=False),
    }
    def parse_tpl(path):
        b = open(path, 'rb').read(); off = 4
        ver, n = struct.unpack_from('<II', b, off); off += 8
        disp = struct.unpack_from('<3I', b, off); thd = struct.unpack_from('<3I', b, off+12)
        grid = struct.unpack_from('<3I', b, off+24); base = struct.unpack_from('<3I', b, off+36)
        off += 48
        shared, subg, gridi, inter, itrav, res = struct.unpack_from('<6I', b, off); off += 24
        ps = []
        for i in range(n):
            sz, ty = struct.unpack_from('<II', b, off); off += 8
            ps.append((ty, b[off:off+sz])); off += sz
        return ps
    ok = bad = 0
    for name, c in cfg.items():
        fn = os.path.join(dirpath, 'tpl_%s.tpl' % name)
        if not os.path.exists(fn):
            print('skip', name); continue
        ps = parse_tpl(fn)
        p = conv_node_params(c['H'], c['W'], c['C'], c['OC'], c['KH'], c['KW'], c['pad'], 1,
                             c['dtype'], c.get('pc', c.get('per_channel', False)), c.get('padval', 0))
        errs = []
        for i in range(5):
            ty, data = ps[i]
            mine = bytearray(p['s'][i])
            t = bytearray(data)
            # zero the VA fields (0x15..0x19) for comparison
            for k in range(0x15, 0x1a):
                if k < len(mine): mine[k] = 0
                if k < len(t): t[k] = 0
            if bytes(mine) != bytes(t):
                # find diff
                diffs = [(k, mine[k], t[k]) for k in range(min(len(mine), len(t))) if mine[k] != t[k]]
                errs.append('s%d len %d/%d diff %s' % (i, len(mine), len(t), diffs[:8]))
        for i in range(5, 20):
            ty, data = ps[i]
            v = struct.unpack('<I', data)[0] if len(data) == 4 else None
            if v != p['scalars'][i-5]:
                errs.append('p%d mine=%s tpl=%s' % (i, p['scalars'][i-5], v))
        if errs:
            bad += 1; print('MISMATCH', name, errs[:3])
        else:
            ok += 1
    print('template selftest: ok=%d bad=%d' % (ok, bad))
    return 0 if bad == 0 else 1

if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == '--check-tpl':
        sys.exit(selftest_tpl(sys.argv[2] if len(sys.argv) > 2 else 'artifacts/xmnpu/conv_raw'))
    print(__doc__)
