#!/usr/bin/env python3
"""Convert a conv_dump_shim log into a binary node template for xmnpu_conv_raw.

Usage: conv_dump_to_tpl.py <dump.log> <out.tpl>

Template format (little endian):
  char   magic[4] = "CRTP"
  u32    version = 1
  u32    nparam
  u32    dispatch[3], thdblk[3], grid[3], base[3]
  u32    sharedMemBytes, subGridId, gridId, interleave, traversal
  for each param i in 0..nparam-1:
    u32 size
    u32 type
    u8  data[size]
Type-1 params are the struct bytes from the shim dump; type-0 params are the
u32 scalar values (size 4).
"""
import os
import re
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parse_conv_dump import parse  # noqa: E402

DISP_RE = re.compile(r'dispatch=\{(\d+),(\d+),(\d+)\} thdblk=\{(\d+),(\d+),(\d+)\} '
                     r'base=\{(\d+),(\d+),(\d+)\} grid=\{(\d+),(\d+),(\d+)\}')
SHARED_RE = re.compile(r'shared=(\d+) reserved34=(\d+) subGridId=(\d+) gridId=(\d+) '
                       r'interleave=(\d+) traversal=(\d+)')


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return 1
    log, outp = sys.argv[1], sys.argv[2]
    d = parse(log)
    m = DISP_RE.search(d.get('dispatch_line', ''))
    s = SHARED_RE.search(d.get('shared_line', ''))
    if not m or not s:
        print(f'error: no AddKernelNode geometry in {log}', file=sys.stderr)
        return 1
    g = [int(x) for x in m.groups()]
    dispatch, thdblk, base, grid = g[0:3], g[3:6], g[6:9], g[9:12]
    shared, _res, subgid, gridid, interleave, traversal = [int(x) for x in s.groups()]
    nparam = max(max(d['structs'].keys(), default=-1), max(d['scalars'].keys(), default=-1)) + 1
    if nparam != 20:
        print(f'warn: nparam={nparam} (expected 20)', file=sys.stderr)
    blob = bytearray()
    blob += b'CRTP'
    blob += struct.pack('<I', 1)
    blob += struct.pack('<I', nparam)
    for arr in (dispatch, thdblk, grid, base):
        blob += struct.pack('<3I', *arr)
    blob += struct.pack('<6I', shared, subgid, gridid, interleave, traversal, 0)
    for i in range(nparam):
        if i in d['structs']:
            data = bytes(d['structs'][i])
            ptype = 1
        elif i in d['scalars']:
            data = struct.pack('<I', d['scalars'][i])
            ptype = 0
        else:
            print(f'error: param {i} missing in {log}', file=sys.stderr)
            return 1
        blob += struct.pack('<II', len(data), ptype)
        blob += data
    with open(outp, 'wb') as f:
        f.write(blob)
    print(f'wrote {outp}: nparam={nparam} dispatch={dispatch} thdblk={thdblk} grid={grid} '
          f'base={base} shared={shared} subgid={subgid} gridid={gridid} il={interleave} tr={traversal}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
