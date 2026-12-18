#!/usr/bin/env python3
"""FSR4-conv SDP (stock convSplitHW epilogue) raw probes on device.

Injects arbitrary 64B-header + array SDP payloads and p17 (dequant mode) /
p18 (quant mode) / p16 / p19 flags directly as raw xparams into a stock
convSplitHW node, bypassing xmnl planner.  Goal: establish field-level
semantics of the epilogue descriptor (per-OC xScale/xBias/cScale/cBias
arrays, ew/act fields, clamp/rounding) for the FSR4 p3/p6/p9/p11/p13 paths.

Usage (device must be online; flock serialized):
  tools/mlvenv/bin/python tools/xmnpu_fsr402_sdp_probe.py --phase modes
  tools/mlvenv/bin/python tools/xmnpu_fsr402_sdp_probe.py --phase fields
"""
import argparse, os, shutil, struct, subprocess, sys
import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(WS, 'tools'))
import xmnpu_conv_ops as CO

ADB = os.environ.get('ADB', '/usr/bin/adb')
SERIAL = os.environ.get('SERIAL', '192.168.233.158:5555')
RUNNER = os.path.join(WS, 'tools/npu/out/xmnpu_kgraph_run')
CONV_ELF = os.path.join(WS, 'artifacts/xmnpu/conv_raw/conv_16x16_c16_oc16_3x3_f16.elf')
ELF_NAME = 'convSplitHW.elf'
DEV_DIR = '/data/local/tmp/fsr4_npu/xmnpu/mvs'
DEV_LOCK = '/data/local/tmp/fsr4_npu/.devlock'
TMP = '/tmp/xmnpu_mvs_sdp'


def adb(*a, check=True):
    r = subprocess.run([ADB, '-s', SERIAL, *a], capture_output=True, text=True)
    if check and r.returncode != 0:
        raise SystemExit('ADB FAIL %s: %s %s' % (a, r.stdout[-400:], r.stderr[-400:]))
    return r


def f32s(vals):
    return struct.pack('<%df' % len(vals), *vals)


def mk_node(nid, p, scalars, in_name, w_name, out_name, sdp_name, elf=ELF_NAME,
            kernel='convSplitHW', sdp_va=True):
    s = p['s']
    args = ['arg=va5:%s:%s' % (s[0].hex(), in_name),
            'arg=va5:%s:%s' % (s[1].hex(), w_name),
            'arg=va5:%s:%s' % (s[2].hex(), out_name),
            'arg=raw:%s:1' % s[3].hex(),
            ('arg=va5:%s:%s' % (s[4].hex(), sdp_name)) if sdp_va else ('arg=raw:%s:1' % s[4].hex())]
    args += ['arg=u32:%d' % v for v in scalars]
    g = ('block=32,1,1 dispatch=1 grid=1 shared=0x20000 interleave=1 traversal=0 '
         'subgrid=0 gridid=0')
    return 'node %s %s %s %s %s' % (nid, elf, kernel, ' '.join(args), g)


def base_x(H=4, W=4, C=16, OC=None):
    """x[0,0,c] = c+1, rest 0; identity weight -> acc[oc]=oc+1 at (0,0)."""
    OC = C if OC is None else OC
    x = np.zeros((H, W, C), dtype=np.int8)
    for c in range(C):
        x[0, 0, c] = c + 1
    w = np.zeros((OC, 1, 1, C), dtype=np.int8)   # [OC,KH,KW,C]
    for c in range(min(C, OC)):
        w[c, 0, 0, c] = 1
    return x, w


def plan_run(name, H, W, C, OC, KH, KW, pad, dtype, cases, dev=True, x0=None, w0=None, sdp_va=None):
    """cases: list of dict(out, sdp(bytes), p16,p17,p18,p19, x?(bytes), w?(bytes))."""
    d = os.path.join(TMP, name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    if x0 is None or w0 is None:
        x0, w0 = base_x(H, W, C, OC)
    if dtype == 'i8':
        xb, wb = x0.tobytes(), CO.i8_reorder(w0, KH, KW, C, OC)
        per_ch = True
    else:
        xb, wb = x0.astype(np.float16).tobytes(), w0.astype(np.float16).tobytes()
        per_ch = False
    p = CO.conv_node_params(H, W, C, OC, KH, KW, pad, 1, dtype, per_ch, 0,
                            sdp_n=max(len(c['sdp']) // 4 for c in cases))
    sp = list(p['scalars'])
    lines = ['# xmnpu_fsr402_sdp_probe %s' % name]
    sizes = {}
    def addbuf(n, size, kind):
        sizes[n] = size
        lines.append('buf %s %d %s' % (n, size, kind))
    xsz = len(xb) + 4096
    wsz = len(wb) + 4096
    addbuf('x', xsz, 'in')
    addbuf('w', wsz, 'in')
    for c in cases:
        ysz = H * W * OC * (2 if dtype == 'f16' else 1) + 4096
        ssz = len(c['sdp']) + 4096
        addbuf(c['out'], ysz, 'out')
        addbuf(c['out'] + '__sdp', ssz, 'in')
    for i, c in enumerate(cases):
        sc = list(sp)
        sc[11] = c.get('p16', 1 if dtype == 'i8' else 0)
        sc[12] = c.get('p17', 7 if per_ch else 0)
        sc[13] = c.get('p18', 5 if dtype == 'i8' else 0)
        sc[14] = c.get('p19', 0 if dtype == 'i8' else 1)
        nid = 'n%d_%s' % (i, c['out'])
        lines.append(mk_node(nid, p, sc, 'x', 'w', c['out'], c['out'] + '__sdp', sdp_va=((dtype == 'i8') if sdp_va is None else sdp_va)))
    plan = '\n'.join(lines) + '\n'
    # write plan + files padded to plan sizes
    open(os.path.join(d, 'plan.xkg'), 'w').write(plan)
    def pad(fn, raw, size):
        with open(os.path.join(d, fn), 'wb') as f:
            f.write(raw + b'\x00' * (size - len(raw)))
    pad('x.bin', xb, xsz)
    pad('w.bin', wb, wsz)
    for c in cases:
        pad(c['out'] + '__sdp.bin', c['sdp'], sizes[c['out'] + '__sdp'])
    if not dev:
        return d, None
    rem = DEV_DIR + '/' + name
    adb('shell', 'mkdir -p ' + rem, check=False)
    adb('push', RUNNER, rem + '/xmnpu_kgraph_run')
    adb('push', CONV_ELF, rem + '/' + ELF_NAME)
    adb('push', os.path.join(d, 'plan.xkg'), rem + '/plan.xkg')
    adb('push', os.path.join(d, 'x.bin'), rem + '/x.bin')
    adb('push', os.path.join(d, 'w.bin'), rem + '/w.bin')
    args = ['--in-file', 'x:x.bin', '--in-file', 'w:w.bin']
    for c in cases:
        n = c['out'] + '__sdp'
        adb('push', os.path.join(d, n + '.bin'), rem + '/' + n + '.bin')
        args += ['--in-file', '%s:%s.bin' % (n, n)]
    for c in cases:
        args += ['--out-file', '%s:out_%s.bin' % (c['out'], c['out'])]
    sh = ('su -c "{ flock -x 0; cd %s && LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 '
          'timeout 40 ./xmnpu_kgraph_run --plan plan.xkg --elf-dir . %s; } 0< %s"'
          % (rem, ' '.join(args), DEV_LOCK))
    r = adb('shell', sh, check=False)
    outs = {}
    for c in cases:
        got = os.path.join(d, 'out_%s.bin' % c['out'])
        if os.path.exists(got):
            os.remove(got)
        rr = adb('pull', rem + '/out_%s.bin' % c['out'], got, check=False)
        if os.path.exists(got):
            outs[c['out']] = open(got, 'rb').read()
    if r.returncode != 0 or not outs:
        print('RUN rc=%d got=%d/%d' % (r.returncode, len(outs), len(cases)))
        for l in (r.stdout + r.stderr).splitlines()[:20]:
            print('  |', l)
    return d, outs


def pattern_sdp(n=256):
    v = [0.0] * n
    v[0], v[1], v[2], v[3], v[4], v[5], v[6] = 1.0, 0.5, 1.0, 0.0, 1.0, 1.0, 0.0
    for i in range(16, n):
        v[i] = 0.015625 * (i - 15)      # 1/64 * (i-15), unique
    return f32s(v), v


def decode_y(got, OC=16, dtype='i8'):
    a = np.frombuffer(got[:4 * 4 * OC * (2 if dtype == 'f16' else 1)], dtype=(np.float16 if dtype == 'f16' else np.int8))
    if dtype == 'f16':
        return a.reshape(4, 4, OC)[0, 0].astype(float).tolist()
    return a.reshape(4, 4, OC)[0, 0].astype(int).tolist()


def phase_modes(dev=True):
    pat, v = pattern_sdp(256)
    acc = np.arange(1, 17)
    cases = []
    for p17 in range(1, 9):
        cases.append(dict(out='a%d' % p17, sdp=pat, p17=p17, p18=1, p19=0))
    for p18 in range(1, 9):
        cases.append(dict(out='q%d' % p18, sdp=pat, p17=5, p18=p18, p19=0))
    d, outs = plan_run('sdp_modes', 4, 4, 16, 16, 1, 1, 0, 'i8', cases, dev)
    if outs is None:
        return
    print('acc =', acc.tolist())
    print('pat[16..] : i=16 -> %.4f, step %.4f' % (v[16], v[17] - v[16]))
    for c in cases:
        n = c['out']
        if n not in outs:
            print('%s: NO OUTPUT' % n); continue
        y = decode_y(outs[n])
        # for pure scale/xb probes also show implied ratio
        print('%s p17=%d p18=%d : %s' % (n, c['p17'], c['p18'], y))


def phase_fields(dev=True):
    """Simple scalar baselines and clamping / rounding probes."""
    def sdp(hdr, arr=()):
        return f32s(list(hdr) + list(arr))
    cases = []
    # baseline scalar affine: xs, xb, ews, ewb, acts, cs, cb
    cases.append(dict(out='base', sdp=sdp([0.5, 1.0, 1, 0, 1, 0.5, 2] + [0] * 9),
                      p17=5, p18=5, p19=0))
    # clamp range check: huge cs positive/negative
    cases.append(dict(out='clhi', sdp=sdp([100.0, 0, 1, 0, 1, 1.0, 0] + [0] * 9),
                      p17=5, p18=5, p19=0))
    cases.append(dict(out='cllo', sdp=sdp([-100.0, 0, 1, 0, 1, 1.0, 0] + [0] * 9),
                      p17=5, p18=5, p19=0))
    # cb semantics with saturation: acc=16, xs=10,cs=1,cb=-100
    cases.append(dict(out='cbsat', sdp=sdp([10.0, 0, 1, 0, 1, 1.0, -100] + [0] * 9),
                      p17=5, p18=5, p19=0))
    # ew/act fields: scalar ews/ewb/acts nonzero, xs=0.5,xb=0,cs=1
    cases.append(dict(out='ew', sdp=sdp([0.5, 0, 3.0, 4.0, 6.0, 1.0, 0] + [0] * 9),
                      p17=5, p18=5, p19=0))
    d, outs = plan_run('sdp_fields', 4, 4, 16, 16, 1, 1, 0, 'i8', cases, dev)
    if outs is None:
        return
    for c in cases:
        n = c['out']
        print('%s: %s' % (n, decode_y(outs[n]) if n in outs else 'NO OUTPUT'))



def pattern2(n, step=1.0 / 256.0):
    """Header xs=1,xb=0.5,cs=1,cb=0; floats[i>=16] = (i-15)*step."""
    v = [0.0] * n
    v[0], v[1], v[2], v[3], v[4], v[5], v[6] = 1.0, 0.5, 1.0, 0.0, 1.0, 1.0, 0.0
    for i in range(16, n):
        v[i] = (i - 15) * step
    return f32s(v), v


def _rne_int(x):
    """numpy round-half-even vectorized on float64 -> int."""
    return np.rint(np.asarray(x, dtype=np.float64)).astype(np.int64)


def phase_layout(dev=True):
    """Infer per-chn array slot size/order for OC=8/16/32/64 via p17=8 and p18=8.

    SDP TMA N kept <= 256 floats (1024 B); 272-float s4 loads as zeros (TMA box
    limit).  For OC=64 n=144 covers xs+xb (p17=8) and cs+cb (p18=8) separately.
    """
    n = 144
    pat, v = pattern2(n, step=1.0 / 32.0)
    vv = np.array(v)
    for OC in (8, 16, 32, 64):
        x = np.zeros((4, 4, 16), dtype=np.int64)
        for c in range(16):
            x[0, 0, c] = c + 1
        acc = np.array([x[0, 0, oc] if oc < 16 else 0 for oc in range(OC)], dtype=np.float64)
        cases = [
            dict(out='d17', sdp=pat, p17=8, p18=1, p19=0),
            dict(out='q18', sdp=pat, p17=5, p18=8, p19=0),
        ]
        d, outs = plan_run('sdp_layout_oc%d' % OC, 4, 4, 16, OC, 1, 1, 0, 'i8', cases, dev)
        if outs is None:
            continue
        for tag, acc_v, d_vals in (('d17', acc, None), ('q18', None, acc + 0.5)):
            if tag not in outs:
                print('OC=%d %s NO OUTPUT' % (OC, tag)); continue
            y = np.array(decode_y(outs[tag], OC=OC))
            found = []
            if tag == 'd17':
                for a in range(16, 16 + 32):
                    xs = vv[a:a + OC]
                    if len(xs) < OC: break
                    for b in range(16, n - OC + 1):
                        xb = vv[b:b + OC]
                        pred = np.clip(_rne_int(acc_v * xs + xb), -128, 127)
                        if np.array_equal(pred, y):
                            found.append((a, b))
            else:
                for c in range(16, n - OC + 1):
                    cs = vv[c:c + OC]
                    for b in range(16, n - OC + 1):
                        cb = vv[b:b + OC]
                        pred = np.clip(_rne_int(d_vals * cs + cb), -128, 127)
                        if np.array_equal(pred, y):
                            found.append((c, b))
            # report distinct first/second elements, biased toward canonical a/c=16
            aa = sorted(set(f[0] for f in found))
            bb = sorted(set(f[1] for f in found))
            a16 = sorted(set(f[1] for f in found if f[0] == 16))
            print('OC=%2d %s: y[:8]=%s matches first=%s second=%s (first=16 -> second=%s)' % (
                OC, tag, y[:8].tolist(), aa[:8], bb[:8], a16[:8]))


def phase_index(dev=True):
    """Exact per-OC array element index map: y = arr_index - 144 (cs=1, cb=-128).

    xs: p17=7 (xs array + xb scalar) with w[:,0,0,0]=1, x[0,0,0]=1 -> acc=1.
    xb: p17=6 (xs scalar 0 + xb array) -> acc irrelevant.
    SDP: header[1]=0, header[5]=1, header[6]=-128; floats[i>=16]=i-16.
    """
    n = 256
    v = [0.0] * n
    for i in range(16, n):
        v[i] = float(i - 16)
    sdp = f32s([0.0, 0.0, 1.0, 0.0, 1.0, 1.0, -128.0] + [0.0] * 9 + v[16:])
    x = np.zeros((4, 4, 16), dtype=np.int8); x[0, 0, 0] = 1
    w = np.zeros((64, 1, 1, 16), dtype=np.int8); w[:, 0, 0, 0] = 1
    for OC in (8, 16, 32, 64):
        cases = [
            dict(out='xsidx', sdp=sdp, p17=7, p18=5, p19=0),
            dict(out='xbidx', sdp=sdp, p17=6, p18=5, p19=0),
        ]
        d, outs = plan_run('sdp_index_oc%d' % OC, 4, 4, 16, OC, 1, 1, 0, 'i8', cases, dev, x, w[:OC])
        for tag in ('xsidx', 'xbidx'):
            if not outs or tag not in outs:
                print('OC=%d %s NO OUTPUT' % (OC, tag)); continue
            y = np.array(decode_y(outs[tag], OC=OC))
            print('OC=%d %s idx-144: %s' % (OC, tag, (y + 144).tolist()))


def phase_layout2(dev=True):
    """Exact index map of arrays when multiple arrays enabled:
    xb (p17=8) and cb (p18=8) plus header/cs notes."""
    n = 256
    v = [0.0] * n
    for i in range(16, n):
        v[i] = float(i - 144)          # v[16]=-128 .. v[255]=111, exact int8
    sdp = f32s([0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0] + [0.0] * 9 + v[16:])
    x = np.zeros((4, 4, 16), dtype=np.int8); x[0, 0, 0] = 1
    w = np.zeros((64, 1, 1, 16), dtype=np.int8)
    for OC in (8, 16, 32, 64):
        cases = [
            dict(out='xb8', sdp=sdp, p17=8, p18=5, p19=0),
            dict(out='cb8', sdp=sdp, p17=5, p18=8, p19=0),
        ]
        d, outs = plan_run('sdp_layout2_oc%d' % OC, 4, 4, 16, OC, 1, 1, 0, 'i8', cases, dev, x, w[:OC])
        for tag in ('xb8', 'cb8'):
            if not outs or tag not in outs:
                print('OC=%d %s NO OUTPUT' % (OC, tag)); continue
            y = np.array(decode_y(outs[tag], OC=OC))
            print('OC=%d %s idx=y+144: %s' % (OC, tag, (y + 144).tolist()))


def phase_f16s(dev=True):
    """f16-input kernel (p16=0): scalar-only SDP modes with N=16 floats."""
    def sdp(vals):
        b = f32s(vals + [0.0] * (16 - len(vals)))
        return b
    h = [0.5, 1.0, 3.0, 4.0, 6.0, 2.0, 0.25] + [0.0] * 9
    z = [0.0] * 16
    cases = [dict(out='base', sdp=sdp(z), p16=0, p17=0, p18=0, p19=1),
             dict(out='p19_0', sdp=sdp(z), p16=0, p17=0, p18=0, p19=0),
             dict(out='p19_0_p17_5', sdp=sdp(h), p16=0, p17=5, p18=0, p19=0)]
    for v in range(1, 9):
        cases.append(dict(out='p17_%d' % v, sdp=sdp(h), p16=0, p17=v, p18=0, p19=1))
        cases.append(dict(out='p18_%d' % v, sdp=sdp(h), p16=0, p17=0, p18=v, p19=1))
    d, outs = plan_run('sdp_f16s', 4, 4, 16, 16, 1, 1, 0, 'f16', cases, dev)
    if not outs:
        return
    for c in cases:
        tag = c['out']
        if tag not in outs:
            print('%s: NO OUTPUT' % tag); continue
        got = outs[tag]
        f = np.frombuffer(got[:4 * 4 * 16 * 2], dtype=np.float16).reshape(4, 4, 16)[0, 0].astype(float)
        b = np.frombuffer(got[:4 * 4 * 16], dtype=np.int8).reshape(4, 4, 16)[0, 0].astype(int)
        print('%-12s f16[:8]=%s i8[:8]=%s' % (tag, np.round(f[:8], 4).tolist(), b[:8].tolist()))


def phase_f16(dev=True):
    """f16 output with SDP: does p17 dequant affine / per-chn bias work?"""
    def sdp(hdr, arr=()):
        return f32s(list(hdr) + list(arr))
    hdr = [0.5, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0] + [0.0] * 9
    # array slot 32 floats; xs at 16.., xb at 48.., cs at 80.., cb at 112..
    arr80 = [0.0] * 144
    for i in range(16, 144):
        arr80[i] = (i - 15) / 256.0
    cases = [
        dict(out='f_base', sdp=b'\x00' * 64, p16=0, p17=0, p18=0, p19=1),
        dict(out='f_p17_5', sdp=sdp(hdr), p16=0, p17=5, p18=0, p19=1),
        dict(out='f_p17_5_p18_5', sdp=sdp(hdr), p16=0, p17=5, p18=5, p19=1),
        dict(out='f_p17_6', sdp=sdp(hdr, [0.0] * 64), p16=0, p17=6, p18=0, p19=1),
        dict(out='f_p17_7', sdp=sdp(hdr, [0.0] * 64), p16=0, p17=7, p18=0, p19=1),
        dict(out='f_p17_8', sdp=f32s([1.0, 0.5, 1.0, 0.0, 1.0, 1.0, 0.0] + [0.0] * 9 + arr80[16:]), p16=0, p17=8, p18=0, p19=1),
        dict(out='f_p17_7_p18_7', sdp=sdp([0.0, 0.5, 1.0, 0.0, 1.0, 1.0, 0.0] + [0.0] * 9 + arr80[16:]), p16=0, p17=7, p18=7, p19=1),
        dict(out='f_p19_0', sdp=sdp(hdr), p16=0, p17=5, p18=0, p19=0),
    ]
    d, outs = plan_run('sdp_f16', 4, 4, 16, 16, 1, 1, 0, 'f16', cases, dev)
    if outs is None:
        return
    for c in cases:
        n = c['out']
        if n in outs:
            print('%s (p17=%d,p18=%d,p19=%d): %s' % (n, c['p17'], c['p18'], c['p19'], decode_y(outs[n], dtype='f16')))
        else:
            print('%s: NO OUTPUT' % n)


def phase_scalar(dev=True):
    """Scalar cb rounding position and mode semantics."""
    def sdp(hdr):
        return f32s(list(hdr) + [0.0] * 9)
    cases = [
        # acc*0.2: acc7 -> 1.4 ; +cb 0.3 pre => RNE(1.7)=2 ; post => RNE(1.4)+0.3=1.3 -> RNE 1 / trunc 1
        dict(out='cb_pre', sdp=sdp([0.2, 0.0, 1, 0, 1, 1.0, 0.3]), p17=5, p18=5),
        dict(out='cb_half', sdp=sdp([0.2, 0.0, 1, 0, 1, 1.0, 0.5]), p17=5, p18=5),
        dict(out='cb_half_p18_3', sdp=sdp([1.0, 0.0, 1, 0, 1, 1.0, 0.5]), p17=5, p18=3),
        dict(out='p17_1_ignores_xb', sdp=sdp([0.5, 5.0, 1, 0, 1, 1.0, 0.0]), p17=1, p18=1),
        dict(out='p17_3_bias_only', sdp=sdp([5.0, 0.5, 1, 0, 1, 1.0, 0.0]), p17=3, p18=1),
        dict(out='p18_1_ignores_cs', sdp=sdp([1.0, 0.0, 1, 0, 1, 0.25, 0.0]), p17=5, p18=1),
        dict(out='p18_3_bias_only', sdp=sdp([1.0, 0.0, 1, 0, 1, 9.0, 0.5]), p17=5, p18=3),
        # p19=1 on i8 (output flag experiment)
        dict(out='i8_p19_1', sdp=sdp([1.0, 0.0, 1, 0, 1, 1.0, 0.0]), p17=5, p18=5, p19=1),
        # p17=0/p18=0 on i8
        dict(out='i8_p17_0', sdp=sdp([1.0, 0.0, 1, 0, 1, 1.0, 0.0]), p17=0, p18=0, p19=0),
        # p17=5,p18=0 on i8
        dict(out='i8_p18_0', sdp=sdp([0.5, 1.0, 1, 0, 1, 1.0, 0.0]), p17=5, p18=0, p19=0),
    ]
    d, outs = plan_run('sdp_scalar', 4, 4, 16, 16, 1, 1, 0, 'i8', cases, dev)
    if outs is None:
        return
    for c in cases:
        n = c['out']
        print('%s: %s' % (n, decode_y(outs[n]) if n in outs else 'NO OUTPUT'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', default='modes',
                    choices=['modes', 'fields', 'layout', 'f16', 'scalar', 'index', 'layout2', 'f16s'])
    ap.add_argument('--local-only', action='store_true')
    a = ap.parse_args()
    if a.phase == 'modes':
        phase_modes(dev=not a.local_only)
    elif a.phase == 'fields':
        phase_fields(dev=not a.local_only)
    elif a.phase == 'layout':
        phase_layout(dev=not a.local_only)
    elif a.phase == 'f16':
        phase_f16(dev=not a.local_only)
    elif a.phase == 'scalar':
        phase_scalar(dev=not a.local_only)
    elif a.phase == 'index':
        phase_index(dev=not a.local_only)
    elif a.phase == 'layout2':
        phase_layout2(dev=not a.local_only)
    elif a.phase == 'f16s':
        phase_f16s(dev=not a.local_only)


if __name__ == '__main__':
    main()
