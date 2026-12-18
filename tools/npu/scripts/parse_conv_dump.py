#!/usr/bin/env python3
"""Parse [convdump] logs from conv_dump_shim (xnnl convSplitHW probe runs).

Usage:
  parse_conv_dump.py <log-or-dir> [--full]

Extracts the midaKernelNodeParams + 20 xparams that libxnnl passes to
midaSubgraphAddKernelNode for convSplitHW, decodes the TMA-like descriptors
and struct3 / scalar fields into a compact table.
"""
import os
import re
import sys

STRUCT_RE = re.compile(r'^\s*struct(\d)\s+([0-9a-f]{4}):((?:\s+[0-9a-f]{2})+)')
P_RE = re.compile(r'\[convdump\]\s+p\[(\d+)\]\s+data=(\S+)\s+size=(\d+)\s+type=(\d+)')
U32_RE = re.compile(r'u32=0x([0-9a-f]{8})')
RESULT_RE = re.compile(r'RESULT\s+(\S+)')
CREATE_RE = re.compile(r'xnnlConvCreateGraph -> (\d+)')
PROBE_RE = re.compile(r'^probe: (.*)$')
CFG_RE = re.compile(r'^=== (\S+) :')


def parse(path):
    d = {'name': os.path.basename(path), 'structs': {}, 'scalars': {}, 'params': {},
         'result': '?', 'create': '?', 'cfg': ''}
    in_block = False
    cur_p = None
    with open(path, 'r', errors='replace') as f:
        for line in f:
            line = line.rstrip('\n')
            m = CFG_RE.match(line)
            if m:
                d['name'] = m.group(1)
            m = PROBE_RE.match(line)
            if m and not d['cfg']:
                d['cfg'] = m.group(1)
            m = RESULT_RE.search(line)
            if m:
                d['result'] = m.group(1)
            m = CREATE_RE.search(line)
            if m:
                d['create'] = m.group(1)
            if 'AddKernelNode sub=' in line:
                in_block = True
                d['structs'] = {}
                d['scalars'] = {}
                d['params'] = {}
                d['node'] = line
                cur_p = None
                continue
            if not in_block:
                continue
            if 'AddKernelNode ->' in line:
                in_block = False
                cur_p = None
                continue
            if '[convdump]   dispatch=' in line:
                d['dispatch_line'] = line
            if '[convdump]   shared=' in line:
                d['shared_line'] = line
            m = P_RE.search(line)
            if m:
                cur_p = int(m.group(1))
                d['params'][cur_p] = {'ptr': m.group(2), 'size': int(m.group(3)),
                                      'type': int(m.group(4)), 'raw': bytearray(),
                                      'u32': []}
                continue
            m = STRUCT_RE.match(line)
            if m:
                sidx = int(m.group(1))
                off = int(m.group(2), 16)
                bs = bytes(int(x, 16) for x in m.group(3).split())
                d['structs'].setdefault(sidx, bytearray())
                s = d['structs'][sidx]
                if len(s) < off:
                    s.extend(b'\0' * (off - len(s)))
                s[off:off + len(bs)] = bs
                continue
            if cur_p is not None:
                m = U32_RE.search(line)
                if m:
                    d['scalars'][cur_p] = int(m.group(1), 16)
                elif 'raw' in line and cur_p >= 5:
                    # raw bytes of a u32 param of unexpected size
                    pass
    return d


def u16(b, off):
    return b[off] | (b[off + 1] << 8)


def u32(b, off):
    return int.from_bytes(b[off:off + 4], 'little')


def u64(b, off):
    return int.from_bytes(b[off:off + 8], 'little')


def tma_summary(b):
    if len(b) < 64:
        return f'short({len(b)})'
    sp = lambda o: tuple(u16(b, o + 2 * i) for i in range(3))
    va = int.from_bytes(b[21:26], 'little')
    return (f'w0=0x{u64(b, 0):010x} fmt={b[0] & 7} gid={(b[0] >> 5) & 7} '
            f'p1={sp(8)} p2={sp(14)} va=0x{va:x} p3={sp(26)} tail={b[32:64].hex()}')


def struct3_summary(b):
    if len(b) < 56:
        return f'short({len(b)})'
    sp = lambda o: tuple(u16(b, o + 2 * i) for i in range(3))
    return (f'[0..3]={b[0]:02x} {b[1]:02x} {b[2]:02x} {b[3]:02x} '
            f'[4..7]=0x{u32(b, 4):08x} [8..b]=0x{u32(b, 8):08x} [c..d]=0x{u16(b, 0xc):04x} '
            f'p1={sp(0x0e)} p2={sp(0x14)} mid={b[0x1a]:02x}{b[0x1b]:02x} p3={sp(0x1c)} '
            f'tail28..={b[0x22:0x38].hex()}')


def show(d, full=False):
    print(f'== {d["name"]}  create={d["create"]} result={d["result"]}')
    if d['cfg']:
        print(f'   cfg: {d["cfg"]}')
    if 'dispatch_line' in d:
        print('  ', d['dispatch_line'].split('] ', 1)[-1])
        print('  ', d.get('shared_line', '').split('] ', 1)[-1])
    for i in range(5):
        if i in d['structs']:
            b = bytes(d['structs'][i])
            if i == 3:
                print(f'   s3({len(b)}B): {struct3_summary(b)}')
            else:
                print(f'   s{i}({len(b)}B): {tma_summary(b)}')
    sc = d['scalars']
    if sc:
        print('   scalars: ' + ' '.join(f'p{k}={sc[k]}(0x{sc[k]:x})' for k in sorted(sc)))
    if full:
        for i in range(5):
            if i in d['structs']:
                b = bytes(d['structs'][i])
                print(f'   -- struct{i} raw --')
                for off in range(0, len(b), 16):
                    print(f'     {off:04x}: {b[off:off+16].hex(" ")}')


def main():
    args = sys.argv[1:]
    full = '--full' in args
    args = [a for a in args if not a.startswith('--')]
    if not args:
        print(__doc__)
        return 1
    paths = []
    for a in args:
        if os.path.isdir(a):
            for fn in sorted(os.listdir(a)):
                if fn.endswith('.log'):
                    paths.append(os.path.join(a, fn))
        else:
            paths.append(a)
    for p in paths:
        show(parse(p), full)
    return 0


if __name__ == '__main__':
    sys.exit(main())
