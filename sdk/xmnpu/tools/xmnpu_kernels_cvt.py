#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""xmnpu CVT 内核库（0x744/0x754/0x756/0x758 家族，4B lane 模型）.

lane 模型：每个元素占 4 字节槽（与图编译器 quant 输出风格一致）：
  f32 -> f16 : 写低 16 位 f16（高 16 位保持原值）
  f16 -> f32 : 读低 16 位 f16 -> 完整 f32
  f32 -> s32/u32 -> f32, s8/u8(低字节) -> f32
构建: python3 tools/xmnpu_kernels_cvt.py --build
"""
import argparse, hashlib, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import xmnpu_asm as A
from xmnpu_cvt_ops import cvt

SREG=16; VREG=16; ARG_SLOTS=[0,2,4]
def make_args(): return A.make_arg(ARG_SLOTS, dtype=3)
def kdef(name, a): return A.kernel_def(name, a, sreg=SREG, vreg=VREG, arg=make_args())
def cvt_kernel(name, dst_dt, src_dt):
    a = A.copykernel_asm(elem_bytes=4,
        post_sync=[cvt(0,0,dst_dt,src_dt), A.sync(), A.nop(), A.sync()])
    return kdef(name, a)

def build_kernels():
    return [
        cvt_kernel("f32ToF16Kernel","f16","f32"),
        cvt_kernel("f16ToF32Kernel","f32","f16"),
        cvt_kernel("f32ToS32Kernel","s32","f32"),
        cvt_kernel("s32ToF32Kernel","f32","s32"),
        cvt_kernel("f32ToU32Kernel","u32","f32"),
        cvt_kernel("u32ToF32Kernel","f32","u32"),
        cvt_kernel("s8ToF32Kernel","f32","s8"),
        cvt_kernel("u8ToF32Kernel","f32","u8"),
    ]

def build(outdir=None):
    outdir = outdir or os.path.join(ROOT, "artifacts/xmnpu/kernels")
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "asm_cvt.elf")
    ks = build_kernels()
    A.write_elf(path, ks, module_name="xmnpu_cvt.mida")
    d = open(path,"rb").read()
    print("%s (%d B md5 %s): %s" % (path, len(d), hashlib.md5(d).hexdigest(), ", ".join(k.name for k in ks)))
    return path

if __name__ == "__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--build",action="store_true"); a=ap.parse_args()
    if a.build: build()
