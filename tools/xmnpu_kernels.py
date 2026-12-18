#!/usr/bin/env python3
"""xmnpu 自写内核集合 (基于 tools/xmnpu_asm.py 的 DSL).

所有内核共享 copyKernel 的 ABI 骨架 (sreg=16, vreg=2, 3 个内联参数):
  arg slot 0 = out ptr (u64)
  arg slot 2 = in  ptr (u64)
  arg slot 4 = len     (u64, 元素个数/循环次数)
  arg slot 6 = in2 ptr (u64, 仅四参数内核使用)

已真机验证的内核 (见 notes/xmnpu-asm.md):
  copyKernel        out[i] = in[i]                      (基线 fnv64 daa42181fdb068bb)
  zeroKernel        out[i] = 0                          (0x88 换成 NOP)
  fillKernelAB/A5   out[i] = 0xAB / 0xA5                (NOP load + MOVI vreg,0xAB + sync)
  stride2Kernel     out[i] = in[i] 仅当 i % 2 == 0
  stride3Kernel     out[k*stride] = in[k*stride] (k=0..len-1; 其余不动)
  branchKernel      同 copyKernel, 但 d44/d54 用标签回填验证 PC 基址
                    (d44 -> epilogue, d54 -> store 跳过一条 NOP; 输出与基线一致)
  copyF32Kernel     f32 拷贝: b4=0x00, low=0x0400080x, s6=4, len=N -> N*4 字节
  copyF16Kernel     f16 拷贝: b4=0x50, low=0x0200080x, s6=2, len=N -> N*2 字节
  memovKernel       显式地址最小内核 (kc-isa2 §5.3): out[0]=in[0], 仅 naive VA
                    out=0x1000/in=0x2000; 演示 VMEM low b0=sreg 寻址语义
  absF32Kernel      out[i] = fabsf(in[i]) (f32): 702/0a 清符号位
  notU8Kernel       out[i] = ~in[i] (u8): 702/05 按位取反
  addU8Kernel       out[i] = (in[i]+1)&0xff: 602/14 int ADD (v1=movi_v(1))
  subU8Kernel       out[i] = (in[i]-1)&0xff: 602/1a int SUB (v1=movi_v(1))
  addF32Kernel      out[0:len*4] = 5.0f (2.0+3.0): 602/01 f32 ADD, 输入被忽略
  mulF32Kernel      out[0:len*4] = 6.0f (2.0*3.0): 602/00 f32 MUL, 输入被忽略

说明 (kc-isa2 真机修正): VMEM low byte0 是地址 sreg 号 (不是 arg slot);
  s0/s2 分别由 d02/06 从参数流 0x6000/0x6002 载入 out/in VA. 4 参数 ABI 本身
  可用 (copy4Test), 但读第 4 个参数流 [0x6006] 会挂起 (StreamSync=14), 待解.
  前 4 参 kernel 的 slot6 失败其实是 s6 被 stride 的 movi_s 覆盖.

注意: 真机运行必须走 flock 锁 (见 notes/xmnpu-asm.md 的命令模板)。
"""
import argparse
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xmnpu_asm as A
import xmnpu_elf

# 参数槽: out(0), in(2), len(4) 都是 8 字节 -> dtype=3 (8B)
COPY_ARG_SLOTS = [0, 2, 4]
COPY4_ARG_SLOTS = [0, 2, 4, 6]
SREG = 16
VREG = 2

# 真机验证元数据 (len=300, --arg ptr:out:4096:out --arg ptr:in:4096:in --arg u64:300,
# --dispatch 1 --block 128 --traversal 1; 完整对拍见 tools/verify_kernels.py)
KERNEL_META = {
    "copyKernel": {
        "elf": "asm_copyKernel.elf", "args": "out,in,len",
        "semantics": "out[i]=in[i], i<len (u8)",
        "fnv64": "daa42181fdb068bb", "changed_vs_0x55": 298,
        "out_md5": "a5c002e7cf590a6916989b179bc1c3be",
    },
    "zeroKernel": {
        "elf": "asm_kernels.elf", "args": "out,in,len",
        "semantics": "out[i]=0, i<len (u8)",
        "fnv64": "5dc22e7e8f4065cf", "changed_vs_0x55": 300,
        "out_md5": "0a83dcb003cbe89e4760cbcb6ec8038d",
    },
    "fillKernelAB": {
        "elf": "asm_kernels.elf", "args": "out,in,len",
        "semantics": "out[i]=0xAB, i<len (u8)",
        "fnv64": "69cba90516ad7dfb", "changed_vs_0x55": 300,
        "out_md5": "47bd7709470472e27201dd02b6e2c856",
    },
    "fillKernelA5": {
        "elf": "asm_kernels.elf", "args": "out,in,len",
        "semantics": "out[i]=0xA5, i<len (u8)",
        "fnv64": "210a35793c9fc6e3", "changed_vs_0x55": 300,
        "out_md5": "33c96b8c644a77348ae6cb5145ce49b3",
    },
    "stride2Kernel": {
        "elf": "asm_kernels.elf", "args": "out,in,len",
        "semantics": "out[k*2]=in[k*2], k<len (u8, s6=2 字节步长)",
        "fnv64": "f90f850d46fbe8db", "changed_vs_0x55": 297,
        "out_md5": "5df4f80c9af3a27266933e115c675f57",
    },
    "stride3Kernel": {
        "elf": "asm_kernels.elf", "args": "out,in,len",
        "semantics": "out[k*3]=in[k*3], k<len (u8, s6=3 字节步长)",
        "fnv64": "d744ad7177b7cf5f", "changed_vs_0x55": 299,
        "out_md5": "6d73cd7c2398671642e32434331a23a4",
    },
    "branchKernel": {
        "elf": "asm_kernels.elf", "args": "out,in,len",
        "semantics": "同 copyKernel; d44/d54 标签回填 (PC 基址) 验证",
        "fnv64": "daa42181fdb068bb", "changed_vs_0x55": 298,
        "out_md5": "a5c002e7cf590a6916989b179bc1c3be",
    },
    "copyF32Kernel": {
        "elf": "asm_kernels.elf", "args": "out,in,len",
        "semantics": "f32 拷贝 out[0:len*4]=in[0:len*4] (b4=0x00, b3=4, s6=4)",
        "fnv64": "e73698511e0e15a3", "changed_vs_0x55": 1195,
        "out_md5": "5abdf359225385cb056f26ff40f54a8d",
    },
    "copyF16Kernel": {
        "elf": "asm_kernels.elf", "args": "out,in,len",
        "semantics": "f16 拷贝 out[0:len*2]=in[0:len*2] (b4=0x50, b3=2, s6=2)",
        "fnv64": "1fdbc923495c4ea3", "changed_vs_0x55": 597,
        "out_md5": "93592967249c381b75db7634ac1ecfa2",
    },
    "memovKernel": {
        "elf": "asm_kernels.elf", "args": "out,in,len",
        "semantics": "out[0]=in[0] (显式 VA s0=0x1000/s7=0x2000, naive 分配器专用)",
        "fnv64": "844dbe58656153dd", "changed_vs_0x55": 1,
        "out_md5": "ec63480ee199c37fced4be7d57dc866d",
    },
    "absF32Kernel": {
        "elf": "asm_kernels.elf", "args": "out,in,len",
        "semantics": "f32 绝对值 out[i]=fabsf(in[i]) (702/0a 清符号位, len*4 字节)",
        "fnv64": "2a3229433f730fa3", "changed_vs_0x55": 1195,
        "out_md5": "3178c4ee7f1b0523b9d60e9ef9aa42b1",
    },
    "notU8Kernel": {
        "elf": "asm_kernels.elf", "args": "out,in,len",
        "semantics": "u8 按位取反 out[i]=~in[i] (702/05, len 字节)",
        "fnv64": "fd505db6f3a5c1df", "changed_vs_0x55": 299,
        "out_md5": "bea8b5870efa0a992168f8dba1ac8deb",
    },
    "addU8Kernel": {
        "elf": "asm_kernels.elf", "args": "out,in,len",
        "semantics": "u8 加 1 out[i]=(in[i]+1)&0xff (602/14 int ADD, v1=1; len 字节)",
        "fnv64": "426530cf3b83f833", "changed_vs_0x55": 299,
        "out_md5": "c230f5fd0bda47df38f98853396dfc3a",
    },
    "subU8Kernel": {
        "elf": "asm_kernels.elf", "args": "out,in,len",
        "semantics": "u8 减 1 out[i]=(in[i]-1)&0xff (602/1a int SUB, v1=1; len 字节)",
        "fnv64": "1580ee9577a2015f", "changed_vs_0x55": 299,
        "out_md5": "5c4119aa96e2362ebe98da314796c517",
    },
    "addF32Kernel": {
        "elf": "asm_kernels.elf", "args": "out,in,len",
        "semantics": "f32 常量加法 2.0+3.0=5.0f 填 out[0:len*4] (602/01 f32 ADD; 忽略输入)",
        "fnv64": "2dee6bba8f58c573", "changed_vs_0x55": 1200,
        "out_md5": "d2d53f6fd105a188ed8e41e0aae947e7",
    },
    "mulF32Kernel": {
        "elf": "asm_kernels.elf", "args": "out,in,len",
        "semantics": "f32 常量乘法 2.0*3.0=6.0f 填 out[0:len*4] (602/00 f32 MUL; 忽略输入)",
        "fnv64": "53f81860d67b7a73", "changed_vs_0x55": 1200,
        "out_md5": "0dc92b6fdf376595cb966de70c89ac21",
    },
}


def copy_args():
    return A.make_arg(COPY_ARG_SLOTS, dtype=3)


def copy4_args():
    return A.make_arg(COPY4_ARG_SLOTS, dtype=3)


def copy_kernel(name: str = "copyKernel", stride: int = 1, **kw):
    a = A.copykernel_asm(stride=stride, **kw)
    return A.kernel_def(name, a, sreg=SREG, vreg=VREG, arg=copy_args())


def zero_kernel(name: str = "zeroKernel"):
    """out[0..len) = 0; 把 0x88 的 VMEM load 换成 NOP, v0 保持 0."""
    a = A.copykernel_asm(replace_load=A.nop())
    return A.kernel_def(name, a, sreg=SREG, vreg=VREG, arg=copy_args())


def fill_kernel(const: int, name: str = None, load_nop: bool = True):
    """out[0..len) = const & 0xff (1 字节元素, 取 imm32 每 lane 低字节).

    指令序列: [NOP 或 load]; sync; 702 b4=02 reg=0 imm32 (MOVI vreg); sync; store.
    实测 0xab -> 全 0xab, 0x11223344 -> 全 0x44 (低字节).
    """
    if name is None:
        name = "fillKernel%02X" % (const & 0xFF)
    a = A.copykernel_asm(
        replace_load=(A.nop() if load_nop else None),
        post_sync=[A.movi_v(0, const & 0xFFFFFFFF, b4=0x02), A.sync()],
    )
    return A.kernel_def(name, a, sreg=SREG, vreg=VREG, arg=copy_args())


def stride_kernel(stride: int, name: str = None):
    """out[i] = in[i] 当且仅当 i % stride == 0; 其余 out 字节不动 (保持 0x55)."""
    if name is None:
        name = "stride%dKernel" % stride
    a = A.copykernel_asm(stride=stride)
    return A.kernel_def(name, a, sreg=SREG, vreg=VREG, arg=copy_args())


def branch_kernel(name: str = "branchKernel"):
    """copyKernel 骨架 + 标签回填的 d44 (早退) / d54 (无条件跳过 NOP).

    验证汇编器对 d44/d54 的 PC 基址回填: d44@0x78 -> epilogue (imm=15),
    d54@sync 后 -> store (imm=2, 跳过一条 NOP). 动态行为应与 copyKernel 完全一致.
    """
    a = A.copykernel_asm(branch_test=True)
    return A.kernel_def(name, a, sreg=SREG, vreg=VREG, arg=copy_args())


def typed_copy_kernel(elem_bytes: int, name: str = None):
    """连续拷贝 elem_bytes 字节元素: len 个元素 -> len*elem_bytes 字节.

    u8: b4=0x30,s6=1; f16: b4=0x50,s6=2; f32: b4=0x00,s6=4 (kc-isa2 真机配方).
    """
    if name is None:
        name = {1: "copyKernel", 2: "copyF16Kernel", 4: "copyF32Kernel"}[elem_bytes]
    if elem_bytes == 1:
        a = A.copykernel_asm()
    else:
        a = A.copykernel_asm(elem_bytes=elem_bytes)
    return A.kernel_def(name, a, sreg=SREG, vreg=VREG, arg=copy_args())


def memov_kernel(name: str = "memovKernel"):
    """kc-isa2 probe5 验证的显式地址最小内核: out[0] = in[0], 其余不动.

    prologue 0..14 原样 (流/访存配置); d44 早退 (len==0 -> EXIT); body:
      movi_s s0,0x1000; movi_s s7,0x2000; load v0<-[s7]; sync; store [s0]<-v0; EXIT.
    注意: 依赖 naive 分配器固定 VA (out=0x1000, in=0x2000), 仅作语义演示;
    通用拷贝请用 copyKernel 的指针流模式.
    """
    a = A.Asm()
    a.words_raw(A.COPY_KERNEL_WORDS[:15])
    a.br_d44("exit", base="pc")          # d44 PC 基址, len==0 早退
    a.movi_s(0, 0x1000)                  # s0 = out VA
    a.movi_s(7, 0x2000)                  # s7 = in VA
    a.vmem_load(0, sreg=7, b4=0x30)      # v0 <- [s7]
    a.sync()
    a.vmem_store(0, sreg=0, b4=0x30)     # [s0] <- v0
    a.label("exit")
    a.exit()
    return A.kernel_def(name, a, sreg=SREG, vreg=VREG, arg=copy_args())


def unary_kernel(b4: int, elem_bytes: int, name: str):
    """copyKernel 骨架 + sync 后对 v0 做 0x702 向量一元运算 (b4=0x05 NOT / 0x0a ABS).

    序列: [load]; sync; 702<b4> reg=0 src=0; sync; store.
    已验证: absF32Kernel (elem=4, b4=0x0a), notU8Kernel (elem=1, b4=0x05);
    0x702 一元运算按 32-bit lane 作用, u8 模式只写回低字节 ~in[i].
    """
    a = A.copykernel_asm(
        elem_bytes=elem_bytes,
        post_sync=[A.vec_unary(b4, reg=0, src=0), A.sync()],
    )
    return A.kernel_def(name, a, sreg=SREG, vreg=VREG, arg=copy_args())


def abs_f32_kernel(name: str = "absF32Kernel"):
    return unary_kernel(0x0A, 4, name)


def not_u8_kernel(name: str = "notU8Kernel"):
    return unary_kernel(0x05, 1, name)


def binary_const_kernel(b4: int, elem_bytes: int, const_imm: int, name: str,
                        ignore_in: bool = False):
    """copyKernel 骨架 + 0x602 向量二元运算: v0 <- op(v0, v1), v1=movi_v(const).

    序列: [load]; movi_v(1,const); sync; 602<b4> reg=0 srcA=0 srcB=1; sync; store.
    真机 p28 配方 (kc-isa2): v1 装载后需 sync 再 op602, op 后需 sync 再 store.
    ignore_in=True 时用 movi_v(0, const_imm) 替换 load (测试纯常量 f32 ALU).
    """
    a = A.copykernel_asm(
        elem_bytes=elem_bytes,
        replace_load=(A.movi_v(0, const_imm & 0xFFFFFFFF, b4=0x02) if ignore_in else None),
        pre_store=[A.movi_v(1, const_imm & 0xFFFFFFFF, b4=0x02)],
        post_sync=[A.vec_binary(b4, reg=0, src_a=0, src_b=1), A.sync()],
    )
    return A.kernel_def(name, a, sreg=SREG, vreg=VREG, arg=copy_args())


def add_u8_kernel(name: str = "addU8Kernel"):
    """out[i] = (in[i] + 1) & 0xff: 0x602/14 int32 ADD (v1=movi_v(1))."""
    return binary_const_kernel(0x14, 1, 1, name)


def sub_u8_kernel(name: str = "subU8Kernel"):
    """out[i] = (in[i] - 1) & 0xff: 0x602/1a int32 SUB (v1=movi_v(1))."""
    return binary_const_kernel(0x1A, 1, 1, name)


def _f32_const_op_kernel(b4: int, va: float, vb: float, name: str):
    """忽略输入: v0=movi_v(va), v1=movi_v(vb), 602 op -> out[i]=va op vb (f32)."""
    import struct
    a_bits = struct.unpack("<I", struct.pack("<f", va))[0]
    b_bits = struct.unpack("<I", struct.pack("<f", vb))[0]
    a = A.copykernel_asm(
        elem_bytes=4,
        replace_load=A.movi_v(0, a_bits, b4=0x02),
        pre_store=[A.movi_v(1, b_bits, b4=0x02)],
        post_sync=[A.vec_binary(b4, reg=0, src_a=0, src_b=1), A.sync()],
    )
    return A.kernel_def(name, a, sreg=SREG, vreg=VREG, arg=copy_args())


def add_f32_kernel(name: str = "addF32Kernel"):
    """f32 常量加法: out[0:len*4] = 5.0f (2.0+3.0, 0x602/01; 输入被忽略)."""
    return _f32_const_op_kernel(0x01, 2.0, 3.0, name)


def mul_f32_kernel(name: str = "mulF32Kernel"):
    """f32 常量乘法: out[0:len*4] = 6.0f (2.0*3.0, 0x602/00; 输入被忽略)."""
    return _f32_const_op_kernel(0x00, 2.0, 3.0, name)


def kernel_set():
    return [
        zero_kernel(),
        fill_kernel(0xAB, "fillKernelAB"),
        fill_kernel(0xA5, "fillKernelA5"),
        stride_kernel(2, "stride2Kernel"),
        stride_kernel(3, "stride3Kernel"),
        branch_kernel(),
        typed_copy_kernel(4),
        typed_copy_kernel(2),
        memov_kernel(),
        abs_f32_kernel(),
        not_u8_kernel(),
        add_u8_kernel(),
        sub_u8_kernel(),
        add_f32_kernel(),
        mul_f32_kernel(),
    ]


def build_modules(outdir: str):
    """写出两个模块 ELF, 返回 (path, [kernel names])."""
    os.makedirs(outdir, exist_ok=True)
    p1 = os.path.join(outdir, "asm_copyKernel.elf")
    A.write_elf(p1, [copy_kernel()], module_name="xmnpu_asm_copy.mida")
    ks = kernel_set()
    p2 = os.path.join(outdir, "asm_kernels.elf")
    A.write_elf(p2, ks, module_name="xmnpu_asm_kernels.mida")
    return [(p1, ["copyKernel"]), (p2, [k.name for k in ks])]


def _selftest():
    a = A.copykernel_asm()
    assert a.resolve() == A.COPY_KERNEL_WORDS
    # 各内核 text 形状检查
    zk = zero_kernel()
    assert len(zk.text) == 256  # copyKernel 32 words, 128B 对齐
    assert zk.text == A.copykernel_asm(replace_load=A.nop()).bytes(align=128)
    fk = fill_kernel(0xAB)
    fw = [int.from_bytes(fk.text[i:i + 8], "little") for i in range(0, len(fk.text), 8)]
    assert fw[17] == A.nop() and A.movi_v(0, 0xAB, b4=0x02) in fw
    # 插入 post_sync 后 epilogue 移到 idx30: d44 必须由标签回填为 imm=15 (len==0 早退)
    assert fw[15] == A.branch_d44_imm(30 - 15) == A.branch_d44_imm(15)
    sk = stride_kernel(2)
    assert int.from_bytes(sk.text[0x80:0x88], "little") == A.movi_s(6, 2)
    assert len(copy4_args()) == 8
    # 探针: load_sreg/store_sreg 只改 VMEM low byte0 (地址 sreg 号)
    p6 = A.copykernel_asm(load_sreg=6, store_sreg=6)
    assert p6.resolve()[17] == A.vmem_load(0, sreg=6, b4=0x30)
    assert p6.resolve()[17] == A.vmem_load(0, 0x01000806, 0x30)
    # branchKernel: d44/d54 标签回填为 PC 基址
    bk = branch_kernel()
    bw = [int.from_bytes(bk.text[i:i + 8], "little") for i in range(0, 256, 8)]
    assert bw[15] == A.branch_d44_imm(30 - 15)   # epilogue 因插入 2 词后移到 idx30
    assert bw[19] == A.branch_d54_imm(2)         # store 在 idx21, 跳过 idx20 NOP
    # 类型化拷贝 text 形状
    fk4 = typed_copy_kernel(4)
    f4w = [int.from_bytes(fk4.text[i:i + 8], "little") for i in range(0, 256, 8)]
    assert f4w[16] == A.movi_s(6, 4) and f4w[17] == A.word(0x800, 0x00, 0x04000802, reg=0, b5l=0xF)
    assert f4w[19] == A.word(0x820, 0x00, 0x04000800, reg=0, b5l=0xF)
    fk2 = typed_copy_kernel(2)
    f2w = [int.from_bytes(fk2.text[i:i + 8], "little") for i in range(0, 256, 8)]
    assert f2w[16] == A.movi_s(6, 2) and f2w[17] == A.word(0x800, 0x50, 0x02000802, reg=0, b5l=0xF)
    assert f2w[19] == A.word(0x820, 0x50, 0x02000800, reg=0, b5l=0xF)
    # memovKernel: d44 标签早退到 EXIT (idx21 -> imm=6), body 5 条
    mv = memov_kernel()
    mw = [int.from_bytes(mv.text[i:i + 8], "little") for i in range(0, 256, 8)]
    assert mw[15] == A.branch_d44_imm(6) and mw[16] == A.movi_s(0, 0x1000)
    assert mw[17] == A.movi_s(7, 0x2000) and mw[18] == A.vmem_load(0, sreg=7, b4=0x30)
    assert mw[19] == A.sync() and mw[20] == A.vmem_store(0, sreg=0, b4=0x30)
    assert mw[21] == A.exit_()
    # 一元向量内核: absF32Kernel (elem=4, b4=0x0a) / notU8Kernel (elem=1, b4=0x05)
    ak = abs_f32_kernel()
    aw = [int.from_bytes(ak.text[i:i + 8], "little") for i in range(0, len(ak.text), 8)]
    assert aw[17] == A.vmem_load(0, sreg=2, b4=0x00)
    assert aw[18] == A.sync() and aw[19] == A.vec_unary(0x0A, 0, 0) and aw[20] == A.sync()
    assert aw[21] == A.vmem_store(0, sreg=0, b4=0x00)
    assert aw[15] == A.branch_d44_imm(30 - 15)  # epilogue 移到 idx30
    assert A.vec_unary(0x0A, 0, 0) == A.word(0x702, 0x0A, 0x100, reg=0, b5l=0xF)
    nk = not_u8_kernel()
    nw = [int.from_bytes(nk.text[i:i + 8], "little") for i in range(0, len(nk.text), 8)]
    assert nw[17] == A.vmem_load(0, sreg=2, b4=0x30)
    assert nw[19] == A.vec_unary(0x05, 0, 0) and nw[21] == A.vmem_store(0, sreg=0, b4=0x30)
    # 二元向量运算 (0x602): addU8/subU8 带输入; addF32/mulF32 纯常量 (忽略输入)
    assert A.vec_binary(0x14, reg=0, src_a=0, src_b=1) == A.word(0x602, 0x14, 0x1100, reg=0, b5l=0xF)
    assert A.vec_binary(0x1A, reg=2, src_a=3, src_b=4, mode=0) == A.word(0x602, 0x1A, 0x4003, reg=2, b5l=0xF)
    uk = add_u8_kernel()
    uw = [int.from_bytes(uk.text[i:i + 8], "little") for i in range(0, len(uk.text), 8)]
    assert uw[17] == A.vmem_load(0, sreg=2, b4=0x30) and uw[18] == A.movi_v(1, 1, 0x02)
    assert uw[19] == A.sync() and uw[20] == A.vec_binary(0x14, 0, 0, 1)
    assert uw[21] == A.sync() and uw[22] == A.vmem_store(0, sreg=0, b4=0x30)
    assert uw[15] == A.branch_d44_imm(31 - 15)  # epilogue 移到 idx31 (插 3 词)
    sk2 = sub_u8_kernel()
    sw2 = [int.from_bytes(sk2.text[i:i + 8], "little") for i in range(0, len(sk2.text), 8)]
    assert sw2[18] == A.movi_v(1, 1, 0x02) and sw2[20] == A.vec_binary(0x1A, 0, 0, 1)
    ak2 = add_f32_kernel()
    aw2 = [int.from_bytes(ak2.text[i:i + 8], "little") for i in range(0, len(ak2.text), 8)]
    assert aw2[17] == A.movi_v(0, 0x40000000, 0x02)     # 2.0f 替换 load
    assert aw2[18] == A.movi_v(1, 0x40400000, 0x02)     # 3.0f
    assert aw2[19] == A.sync() and aw2[20] == A.vec_binary(0x01, 0, 0, 1)
    assert aw2[21] == A.sync() and aw2[22] == A.vmem_store(0, sreg=0, b4=0x00)
    mk2 = mul_f32_kernel()
    mw2 = [int.from_bytes(mk2.text[i:i + 8], "little") for i in range(0, len(mk2.text), 8)]
    assert mw2[20] == A.vec_binary(0x00, 0, 0, 1)
    # ELF 可回读
    for kd in [copy_kernel()] + kernel_set():
        data = A.build_elf([kd], module_name="t.mida")
        e = xmnpu_elf.MidaElf.parse(data) if hasattr(xmnpu_elf.MidaElf, "parse") else xmnpu_elf.MidaElf.load_bytes(data)
        assert [k.name for k in e.kernels] == [kd.name]
        assert e.kernels[0].text == kd.text
    print("xmnpu_kernels selftest: OK (%d kernels)" % (1 + len(kernel_set())))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outdir", default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "artifacts/xmnpu/kernels"))
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--meta", action="store_true", help="打印已真机验证内单元数据")
    args = ap.parse_args()
    if args.selftest:
        _selftest()
        return
    if args.meta:
        print("%-15s %-16s %-17s %-7s %-32s %s" % (
            "kernel", "elf", "fnv64", "changed", "out_md5", "args/semantics"))
        for name, m in KERNEL_META.items():
            print("%-15s %-16s %-17s %-7d %-32s %s" % (
                name, m["elf"], m["fnv64"], m["changed_vs_0x55"], m["out_md5"],
                "%s | %s" % (m["args"], m["semantics"])))
        return
    for path, names in build_modules(args.outdir):
        data = open(path, "rb").read()
        print("%s (%d bytes, md5 %s): %s" % (
            path, len(data), hashlib.md5(data).hexdigest(), ", ".join(names)))
    _selftest()


if __name__ == "__main__":
    main()
