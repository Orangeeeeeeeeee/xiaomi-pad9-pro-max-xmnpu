#!/usr/bin/env python3
"""Build a minimal qemu-aarch64 rootfs overlay from the extracted yingtian images.
Libraries are host-absolute symlinks (safe for qemu-user: paths are opened by the host)."""
import os, subprocess, glob, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
ROOTFS = os.path.join(ROOT, 'tools/npu/rootfs')
VENDOR = os.path.join(ROOT, 'rom/vendor_root/lib64')
SYSTEM_DIRS = [os.path.join(ROOT, 'rom/system_root/system/lib64'),
               os.path.join(ROOT, 'rom/system_root/system_ext/lib64'),
               os.path.join(ROOT, 'rom/system_root/product/lib64'),
               os.path.join(ROOT, 'rom/system_root/lib64')]
BOOT = os.path.join(ROOT, 'rom/system_root/system/lib64/bootstrap')
SEEDS = sys.argv[1:] or [
    'libtim-vx.so', 'libovxlib.so', 'libOpenVX.so', 'libOpenVXU.so', 'libVSC.so',
    'libCLC.so', 'libGAL.so', 'libArchModelSw.so', 'libNNArchPerf.so', 'libNBGlinker.so',
    'libNPURuntime.so', 'libNPURuntime_wrapper.so', 'libNNVXCBinary.so', 'libOvx12VXCBinary.so',
    'libovxlib.so', 'libxnn.so', 'libxnn_runtime.so', 'libxnnapi.so', 'libxnn_mapping.so',
]
def realpath(p):
    while os.path.islink(p):
        t = os.readlink(p)
        p = t if os.path.isabs(t) else os.path.join(os.path.dirname(p), t)
    return p
def needed(p):
    out = subprocess.run(['readelf', '-d', p], capture_output=True, text=True).stdout
    return [l.split('[')[1].split(']')[0] for l in out.splitlines() if '(NEEDED)' in l]
EXTRA = [os.path.join(ROOT, 'tools/npu/build/timvx-install/lib')]
def find(son):
    for d in EXTRA + [VENDOR] + SYSTEM_DIRS:
        p = os.path.join(d, son)
        if os.path.exists(p): return p
    p = os.path.join(BOOT, son)
    if os.path.exists(p): return p
    return None
for d in ['system/bin/bootstrap', 'system/lib64', 'vendor/lib64', 'vendor/etc/npu/compiler', 'linkerconfig', 'data/local/tmp', 'tmp']:
    os.makedirs(os.path.join(ROOTFS, d), exist_ok=True)
# linker64: real bootstrap binary
ldr = os.path.join(ROOTFS, 'system/bin/linker64')
if os.path.lexists(ldr): os.unlink(ldr)
os.symlink(os.path.join(ROOT, 'rom/system_root/system/bin/bootstrap/linker64'), ldr)
open(os.path.join(ROOTFS, 'linkerconfig/ld.config.txt'), 'w').write('')
seen = set(); q = list(SEEDS); placed = {}
while q:
    son = q.pop(0)
    if son in seen: continue
    seen.add(son)
    p = find(son)
    if not p:
        print('  [not found]', son); continue
    p = realpath(p)
    # All libs go to /system/lib64 so the default linker namespace finds them.
    dest = os.path.join(ROOTFS, 'system/lib64', son)
    if os.path.lexists(dest): os.unlink(dest)
    os.symlink(p, dest)
    placed[son] = p
    for n in needed(p):
        if n not in seen: q.append(n)
# config + headers
cfg = os.path.join(ROOT, 'rom/vendor_root/etc/npu/compiler/VIP9000NANOQI_MP6_PID0X1000002B.config')
dest = os.path.join(ROOTFS, 'vendor/etc/npu/compiler/VIP9000NANOQI_MP6_PID0X1000002B.config')
if os.path.lexists(dest): os.unlink(dest)
os.symlink(cfg, dest)
inc = os.path.join(ROOT, 'rom/vendor_root/etc/npu/compiler/include/CL/cl_viv_vx_ext.h')
if os.path.exists(inc):
    d = os.path.join(ROOTFS, 'vendor/etc/npu/compiler/include/CL'); os.makedirs(d, exist_ok=True)
    dest = os.path.join(d, 'cl_viv_vx_ext.h')
    if os.path.lexists(dest): os.unlink(dest)
    os.symlink(inc, dest)
print('placed', len(placed), 'libs')
for s in sorted(placed): print(' ', s)
