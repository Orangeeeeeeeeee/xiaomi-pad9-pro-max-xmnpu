#!/usr/bin/env python3
"""xmnpu 向量 ALU 内核生成/真机验证 (kc-asm; 与 kc-tiler 的 xmnpu_kernels_tile.py 独立).

覆盖:
  - 0x602 二元向量 ALU 常量探针内核: f32/int32 的 ADD/SUB/MUL/MIN/MAX
  - 0x600 f16 二元向量 ALU (同 0x602 字段布局, b4=00 mul / 01 add / 02 min / 03 max)
  - u8 clamp (min(max(x,0x20),0xC0)) 与 u8 乘 3 (0x602/0e int MUL)
  - reluU8Kernel: mode=0 sreg 立即数操作数 (602/1e low=0x0003, d20/01 s3=0x20)
  - 追加 (kc-isa2 §10): f32 SUB 配方 (602/14 翻符号位 + 602/01 add)、negF32、
    relu/relu6/clamp f32 (mode=0 sreg)、f16 对应 (600/01/02/03/00/1a, mode=0 sreg)、
    700/0a f16 ABS、602/0a f32→f16x2 pack、602/0c 低16打包
  - 子操作更正 (kc-asm 真机 probe3/4): 0x602/1b 恒返回 srcA (非 MIN);
    1c=U32 MIN, 1d=S32 MIN, 1e=U32 MAX, 1f=S32 MAX.
所有内核统一签名 out,in,len (--arg ptr:out:4096:out --arg ptr:in:4096:in --arg u64:300),
len=300 时写出 300 个元素 (u8 300B / f16 600B / 32-bit 1200B).

用法:
  python3 tools/xmnpu_kernels_alu.py --selftest           # 本地编码/布局自检
  python3 tools/xmnpu_kernels_alu.py --build              # 生成 artifacts/xmnpu/kernels/asm_alu.elf
  python3 tools/xmnpu_kernels_alu.py --verify             # build + 真机对拍 (flock+su+timeout 12)
  python3 tools/xmnpu_kernels_alu.py --verify --only f16AddKernel,i32AddKernel
"""
import argparse
import hashlib
import os
import re
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import xmnpu_asm as A  # noqa: E402

SREG = 16
# 注意: srcB=v2 要求内核声明的 vreg 数 > 2 (kdef vreg=2 时访问 v2 -> StreamSync=14;
# kc-asm probe2 实测). 这里统一给 16 个 vreg.
VREG = 16
ARG_SLOTS = [0, 2, 4]
DEVICE = "192.168.233.158:5555"
REMOTE_DIR = "/data/local/tmp/fsr4_npu/xmnpu"
LOCK = "/data/local/tmp/fsr4_npu/.devlock"
LD_PATH = "/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64"
BUF_SIZE = 4096
SENTINEL = 0x55
ELF_NAME = "asm_alu.elf"
LOCAL_DIR = "/tmp/kc-asm-alu"


def make_args():
    return A.make_arg(ARG_SLOTS, dtype=3)


def kdef(name, a):
    return A.kernel_def(name, a, sreg=SREG, vreg=VREG, arg=make_args())


def alu(op, b4, reg=0, sa=0, sb=1, mode=1, b5l=0xF):
    """通用 0x602/0x600 二元 ALU 字: low=(sb<<12)|(mode<<8)|sa."""
    return A.word(op, b4, ((sb & 0xF) << 12) | ((mode & 0xF) << 8) | (sa & 0xF),
                  reg=reg, b5l=b5l)


def const_op_kernel(name, op, b4, elem_bytes, va, vb):
    """忽略输入: v0=movi_v(va), v1=movi_v(vb), op(v0,v1)->v0, store (len 次)."""
    a = A.copykernel_asm(
        elem_bytes=elem_bytes,
        replace_load=A.movi_v(0, va & 0xFFFFFFFF, 0x02),
        pre_store=[A.movi_v(1, vb & 0xFFFFFFFF, 0x02)],
        post_sync=[alu(op, b4, 0, 0, 1), A.sync()],
    )
    return kdef(name, a)


def clamp_u8_kernel(name="clampU8Kernel", lo=0x20, hi=0xC0):
    """out[i] = min(max(in[i], lo), hi): 602/1e U32 MAX then 602/1c U32 MIN."""
    a = A.copykernel_asm(
        elem_bytes=1,
        pre_store=[A.movi_v(1, lo, 0x02), A.movi_v(2, hi, 0x02)],
        post_sync=[alu(0x602, 0x1E, 0, 0, 1), A.sync(),
                   alu(0x602, 0x1C, 0, 0, 2), A.sync()],
    )
    return kdef(name, a)


def mul_u8_kernel(name="mulU8Kernel", k=3):
    """out[i] = (in[i] * k) & 0xff: 602/0e int MUL, v1=movi_v(k)."""
    a = A.copykernel_asm(
        elem_bytes=1,
        pre_store=[A.movi_v(1, k, 0x02)],
        post_sync=[alu(0x602, 0x0E, 0, 0, 1), A.sync()],
    )
    return kdef(name, a)


def relu_u8_kernel(name="reluU8Kernel", lo=0x20):
    """out[i] = max_u32(in[i], lo): 602/1e mode=1 (v1=movi_v(lo), v0=max(v0,v1)).

    不用 mode=0 sreg 版本 (kc-isa2 用 s3=lo 可跑通), 统一走 mode=1 vreg 常量,
    避免 copyKernel 循环内 sreg 被基础设施占用/覆盖 (见 s4/s5 陷阱)。
    """
    a = A.copykernel_asm(
        elem_bytes=1,
        pre_store=[A.movi_v(1, lo)],
        post_sync=[A.vec_binary(0x1E, reg=0, src_a=0, src_b=1), A.sync()],
    )
    return kdef(name, a)


def sub_f32_kernel(name="subF32Kernel"):
    """out=2.0f-3.0f=-1.0f: kc-isa2 §10.3 配方 (无硬件 f32 SUB).

    v2=movi_v(0x80000000); 602/14 v2=v2+v1(=3.0f 位型) → 0xC0400000=-3.0f;
    602/01 v0=v0+v2 → -1.0f=0xbf800000.
    """
    a = A.copykernel_asm(
        elem_bytes=4,
        replace_load=A.movi_v(0, 0x40000000),
        pre_store=[A.movi_v(1, 0x40400000), A.movi_v(2, 0x80000000)],
        post_sync=[alu(0x602, 0x14, reg=2, sa=2, sb=1), A.sync(),
                   alu(0x602, 0x01, reg=0, sa=0, sb=2), A.sync()],
    )
    return kdef(name, a)


def neg_f32_kernel(name="negF32Kernel"):
    """out[i] = -in[i] (f32 符号位翻转): 602/14 v0 = v0(位型) + 0x80000000."""
    a = A.copykernel_asm(
        elem_bytes=4,
        pre_store=[A.movi_v(1, 0x80000000)],
        post_sync=[alu(0x602, 0x14, reg=0, sa=0, sb=1), A.sync()],
    )
    return kdef(name, a)


def relu_f32_kernel(name="reluF32Kernel"):
    """out = max_f32(-2.0f, 0.0f) = 0.0f via mode=1 v1=0."""
    a = A.copykernel_asm(
        elem_bytes=4,
        replace_load=A.movi_v(0, 0xC0000000),
        pre_store=[A.movi_v(1, 0x00000000)],
        post_sync=[A.vec_binary(0x03, reg=0, src_a=0, src_b=1), A.sync()],
    )
    return kdef(name, a)


def relu6_f32_kernel(name="relu6F32Kernel"):
    """out = min_f32(max_f32(7.0f, 0.0f), 6.0f) = 6.0f."""
    a = A.copykernel_asm(
        elem_bytes=4,
        replace_load=A.movi_v(0, 0x40E00000),
        pre_store=[A.movi_v(1, 0x00000000), A.movi_v(2, 0x40C00000)],
        post_sync=[A.vec_binary(0x03, reg=0, src_a=0, src_b=1), A.sync(),
                   A.vec_binary(0x02, reg=0, src_a=0, src_b=2), A.sync()],
    )
    return kdef(name, a)


def clamp_f32_kernel(name="clampF32Kernel"):
    """out = min_f32(max_f32(2.5f, 1.0f), 2.0f) = 2.0f."""
    a = A.copykernel_asm(
        elem_bytes=4,
        replace_load=A.movi_v(0, 0x40200000),
        pre_store=[A.movi_v(1, 0x3F800000), A.movi_v(2, 0x40000000)],
        post_sync=[A.vec_binary(0x03, reg=0, src_a=0, src_b=1), A.sync(),
                   A.vec_binary(0x02, reg=0, src_a=0, src_b=2), A.sync()],
    )
    return kdef(name, a)


def relu6_f16_kernel(name="relu6F16Kernel"):
    """out = min_f16(max_f16(7.0h, 0.0h), 6.0h) = 6.0h (0x4600)."""
    a = A.copykernel_asm(
        elem_bytes=2,
        replace_load=A.movi_v(0, 0x47004700),
        pre_store=[A.movi_v(1, 0x00000000), A.movi_v(2, 0x46004600)],
        post_sync=[A.vec_binary_600(0x03, reg=0, src_a=0, src_b=1), A.sync(),
                   A.vec_binary_600(0x02, reg=0, src_a=0, src_b=2), A.sync()],
    )
    return kdef(name, a)


def sub_f16_kernel(name="subF16Kernel"):
    """out=2.0h-3.0h=-1.0h (0xbc00): 600/00 v3=3.0h*(-1.0h)=-3.0h; 600/01 v0=2.0h+v3."""
    a = A.copykernel_asm(
        elem_bytes=2,
        replace_load=A.movi_v(0, 0x40004000),
        pre_store=[A.movi_v(1, 0xBC00BC00), A.movi_v(2, 0x42004200)],
        post_sync=[A.vec_binary_600(0x00, reg=3, src_a=2, src_b=1), A.sync(),
                   A.vec_binary_600(0x01, reg=0, src_a=0, src_b=3), A.sync()],
    )
    return kdef(name, a)


def i16_sub_kernel(name="i16SubKernel"):
    """out=0x4000-0x4200=0xFE00 (int16 打包 SUB via 600/1a)."""
    a = A.copykernel_asm(
        elem_bytes=2,
        replace_load=A.movi_v(0, 0x40004000),
        pre_store=[A.movi_v(1, 0x42004200)],
        post_sync=[A.vec_binary_600(0x1A, reg=0, src_a=0, src_b=1), A.sync()],
    )
    return kdef(name, a)


def pack_f32_f16_kernel(name="packF32F16Kernel"):
    """602/0a: v2 = (f16(3.0f)<<16)|f16(2.0f) = 0x42004000 (存 4B)."""
    a = A.copykernel_asm(
        elem_bytes=4,
        replace_load=A.movi_v(0, 0x40000000),
        pre_store=[A.movi_v(1, 0x40400000)],
        post_sync=[A.vec_binary(0x0A, reg=0, src_a=0, src_b=1), A.sync()],
    )
    return kdef(name, a)


def pack_low16_kernel(name="packLow16Kernel"):
    """602/0c: v0 = (srcB[15:0]<<16)|srcA[15:0] = 0x44442222 (存 4B)."""
    a = A.copykernel_asm(
        elem_bytes=4,
        replace_load=A.movi_v(0, 0x11112222),
        pre_store=[A.movi_v(1, 0x33334444)],
        post_sync=[A.vec_binary(0x0C, reg=0, src_a=0, src_b=1), A.sync()],
    )
    return kdef(name, a)


def abs_f16_kernel(name="absF16Kernel"):
    """out[i] = abs_f16(in[i]): 700/0a 清每个 16-bit lane 符号位 (len*2 字节)."""
    a = A.copykernel_asm(
        elem_bytes=2,
        post_sync=[A.vec_unary_f16(0x0A, reg=0, src=0), A.sync()],
    )
    return kdef(name, a)


def build_kernels():
    ks = [
        const_op_kernel("i32AddKernel", 0x602, 0x14, 4, 10, 20),   # 30
        const_op_kernel("i32SubKernel", 0x602, 0x1A, 4, 10, 20),   # -10
        const_op_kernel("i32MulKernel", 0x602, 0x0E, 4, 10, 20),   # 200
        const_op_kernel("i32MinKernel", 0x602, 0x1C, 4, 10, 20),   # 10 (U32 MIN)
        const_op_kernel("i32MaxKernel", 0x602, 0x1E, 4, 10, 20),   # 20
        const_op_kernel("f16AddKernel", 0x600, 0x01, 2, 0x40004000, 0x42004200),  # 5.0
        const_op_kernel("f16MulKernel", 0x600, 0x00, 2, 0x40004000, 0x42004200),  # 6.0
        const_op_kernel("f16MinKernel", 0x600, 0x02, 2, 0x40004000, 0x42004200),  # 2.0
        const_op_kernel("f16MaxKernel", 0x600, 0x03, 2, 0x40004000, 0x42004200),  # 3.0
        clamp_u8_kernel(),
        mul_u8_kernel(),
        relu_u8_kernel(),
        sub_f32_kernel(),
        neg_f32_kernel(),
        relu_f32_kernel(),
        relu6_f32_kernel(),
        clamp_f32_kernel(),
        relu6_f16_kernel(),
        sub_f16_kernel(),
        i16_sub_kernel(),
        pack_f32_f16_kernel(),
        pack_low16_kernel(),
        abs_f16_kernel(),
    ]
    return ks


def in_pattern(n):
    return bytes((i * 37 + 11) & 0xFF for i in range(n))


def base_out():
    return bytearray([SENTINEL] * BUF_SIZE)


def expect_const_bytes(chunk, n_elems):
    o = base_out()
    o[:len(chunk) * n_elems] = chunk * n_elems
    return bytes(o)


def expected_map(n=300):
    """kernel name -> 4096B 期望输出 (len=n)."""
    i32 = lambda v: struct.pack("<i", v)

    def pat_bytes(data: bytes, out_len: int | None = None):
        o = base_out()
        o[:len(data) if out_len is None else out_len] = data
        return bytes(o)

    def u8_pat(fn):
        return pat_bytes(bytes(fn(b) for b in in_pattern(n)))

    def half_pat(fn):
        """in 按 2 字节元素处理; fn(h) -> h'."""
        src = in_pattern(n * 2)
        out = bytearray()
        for i in range(n):
            h = struct.unpack_from("<H", src, 2 * i)[0]
            out += struct.pack("<H", fn(h))
        return pat_bytes(bytes(out))

    def f32_flip_sign():
        """对前 n*4 字节: 每个 4B 小端 f32 的符号位 (byte3 bit7) 翻转."""
        src = bytearray(in_pattern(n * 4))
        for i in range(3, len(src), 4):
            src[i] ^= 0x80
        return pat_bytes(bytes(src))

    return {
        "i32AddKernel": expect_const_bytes(i32(30), n),
        "i32SubKernel": expect_const_bytes(i32(-10), n),
        "i32MulKernel": expect_const_bytes(i32(200), n),
        "i32MinKernel": expect_const_bytes(i32(10), n),
        "i32MaxKernel": expect_const_bytes(i32(20), n),
        "f16AddKernel": expect_const_bytes(struct.pack("<H", 0x4500), n),
        "f16MulKernel": expect_const_bytes(struct.pack("<H", 0x4600), n),
        "f16MinKernel": expect_const_bytes(struct.pack("<H", 0x4000), n),
        "f16MaxKernel": expect_const_bytes(struct.pack("<H", 0x4200), n),
        "clampU8Kernel": u8_pat(lambda b: min(max(b, 0x20), 0xC0)),
        "mulU8Kernel": u8_pat(lambda b: (b * 3) & 0xFF),
        "reluU8Kernel": u8_pat(lambda b: max(b, 0x20)),
        "subF32Kernel": expect_const_bytes(struct.pack("<I", 0xBF800000), n),
        "negF32Kernel": f32_flip_sign(),
        "reluF32Kernel": expect_const_bytes(struct.pack("<I", 0x00000000), n),
        "relu6F32Kernel": expect_const_bytes(struct.pack("<I", 0x40C00000), n),
        "clampF32Kernel": expect_const_bytes(struct.pack("<I", 0x40000000), n),
        "relu6F16Kernel": expect_const_bytes(struct.pack("<H", 0x4600), n),
        "subF16Kernel": expect_const_bytes(struct.pack("<H", 0xBC00), n),
        "i16SubKernel": expect_const_bytes(struct.pack("<H", 0xFE00), n),
        "packF32F16Kernel": expect_const_bytes(struct.pack("<I", 0x42004000), n),
        "packLow16Kernel": expect_const_bytes(struct.pack("<I", 0x44442222), n),
        "absF16Kernel": half_pat(lambda h: h & 0x7FFF),
    }


def fnv64(data):
    h = 1469598103934665603
    for b in data:
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def _selftest():
    # 组装器编码检查
    assert A.vec_binary(0x14, 0, 0, 1) == A.word(0x602, 0x14, 0x1100, reg=0, b5l=0xF)
    assert A.vec_binary_600(0x01, 0, 0, 1) == A.word(0x600, 0x01, 0x1100, reg=0, b5l=0xF)
    assert A.vec_move_512(0, 2) == A.word(0x512, 0x00, 0x2000, reg=0, b5l=0xF)
    assert A.vec_move_524(0, 5) == A.word(0x524, 0x00, 0x0005, reg=0, b5l=0xF)
    assert A.vec_binary_s(0x1E, 0, 3, 0) == A.word(0x602, 0x1E, 0x0003, reg=0, b5l=0xF)
    assert A.vec_unary_f16(0x0A, 0, 1) == A.word(0x700, 0x0A, 0x101, reg=0, b5l=0xF)
    ks = build_kernels()
    assert len(ks) == 23
    for kd in ks:
        assert len(kd.text) % 128 == 0
    ex = expected_map(300)
    assert set(ex) == {k.name for k in ks}
    for name, exp in ex.items():
        assert len(exp) == BUF_SIZE
    # 布局: i32AddKernel 有 replace_load=movi_v + pre_store=movi_v + post_sync=(alu,sync)
    kd = ks[0]
    w = [int.from_bytes(kd.text[i:i + 8], "little") for i in range(0, len(kd.text), 8)]
    assert w[17] == A.movi_v(0, 10, 0x02) and w[18] == A.movi_v(1, 20, 0x02)
    assert w[19] == A.sync() and w[20] == A.word(0x602, 0x14, 0x1100, reg=0, b5l=0xF)
    assert w[21] == A.sync() and w[22] == A.vmem_store(0, sreg=0, b4=0x00)
    print("xmnpu_kernels_alu selftest: OK (%d kernels)" % len(ks))


def build(outdir=None):
    outdir = outdir or os.path.join(ROOT, "artifacts/xmnpu/kernels")
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, ELF_NAME)
    ks = build_kernels()
    A.write_elf(path, ks, module_name="xmnpu_alu.mida")
    data = open(path, "rb").read()
    print("%s (%d bytes, md5 %s): %s" % (
        path, len(data), hashlib.md5(data).hexdigest(), ", ".join(k.name for k in ks)))
    return path


def adb(args, **kw):
    return subprocess.run(["adb", "-s", DEVICE] + list(args), capture_output=True, **kw)


def verify(only=None, outdir=None):
    outdir = outdir or os.path.join(ROOT, "artifacts/xmnpu/kernels")
    path = build(outdir)
    if only:
        names = [s for s in only.split(",") if s]
    else:
        names = [k.name for k in build_kernels()]
    st = adb(["get-state"], text=True)
    if st.returncode != 0 or st.stdout.strip() != "device":
        print("adb device not ready:", st.stdout, st.stderr)
        return 2
    r = adb(["push", path, REMOTE_DIR + "/" + ELF_NAME], text=True)
    if r.returncode != 0:
        print("push failed:", r.stdout, r.stderr)
        return 2
    cmds = []
    for name in names:
        rb = "alu_%s.bin" % name
        cmds.append(
            "echo ====CASE:%s; timeout 12 ./xmnpu_elf_run --elf %s --kernel %s "
            "--arg ptr:out:4096:out --arg ptr:in:4096:in --arg u64:300 "
            "--dispatch 1 --block 128 --traversal 1 --out-file out:%s"
            % (name, ELF_NAME, name, rb))
    inner = "( flock -x 0; cd %s; export LD_LIBRARY_PATH=%s; %s; ) 0< %s" % (
        REMOTE_DIR, LD_PATH, "; ".join(cmds), LOCK)
    shell_arg = 'su -c "%s"' % inner
    r = adb(["shell", shell_arg], text=True, timeout=300)
    out = r.stdout + "\n" + r.stderr
    blocks = {}
    cur = None
    for line in out.splitlines():
        m = re.match(r"====CASE:(\S+)\s*$", line)
        if m:
            cur = m.group(1)
            blocks[cur] = []
        elif cur is not None:
            blocks[cur].append(line)
    os.makedirs(LOCAL_DIR, exist_ok=True)
    ex = expected_map(300)
    ok_all = True
    npass = 0
    print("%-4s %-16s %-17s %-4s %-32s %s" % ("res", "kernel", "fnv64", "chg", "out_md5", "note"))
    for name in names:
        text = "\n".join(blocks.get(name, []))
        rb = "alu_%s.bin" % name
        p = adb(["exec-out", "su", "-c", "cat %s/%s" % (REMOTE_DIR, rb)])
        data = p.stdout
        problems = []
        if len(data) != BUF_SIZE:
            problems.append("pull size %d != %d" % (len(data), BUF_SIZE))
        else:
            exp = ex[name]
            if data != exp:
                first = next((i for i, (a, b) in enumerate(zip(data, exp)) if a != b), -1)
                problems.append("bytes mismatch at %d (got %02x want %02x)" % (
                    first, data[first], exp[first]))
        if "LaunchGraphAsync=0 StreamSync=0 DeviceSync=0" not in text:
            problems.append("sync/launch line not OK")
        m = re.search(r"buf out\s+va=0x[0-9a-f]+ size=\d+ fnv64=([0-9a-f]{16}) changed_vs_0x55=(\d+)", text)
        if not m:
            problems.append("runner fnv line missing")
        else:
            lfnv = "%016x" % fnv64(data) if len(data) == BUF_SIZE else "-"
            if m.group(1) != lfnv:
                problems.append("runner fnv %s != local %s" % (m.group(1), lfnv))
        if len(data) == BUF_SIZE:
            with open(os.path.join(LOCAL_DIR, rb), "wb") as f:
                f.write(data)
            lfnv = "%016x" % fnv64(data)
            lch = sum(1 for b in data if b != SENTINEL)
            lmd5 = hashlib.md5(data).hexdigest()
        else:
            lfnv, lch, lmd5 = "-", -1, "-"
        if problems:
            ok_all = False
        else:
            npass += 1
        print("%-4s %-16s %-17s %-4d %-32s %s" % (
            "PASS" if not problems else "FAIL", name, lfnv, lch, lmd5, "; ".join(problems)))
    print("xmnpu_kernels_alu verify: %d/%d PASS" % (npass, len(names)))
    return 0 if ok_all else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--outdir", default="")
    args = ap.parse_args()
    if args.selftest:
        _selftest()
        return 0
    if args.verify:
        return verify(args.only or None, args.outdir or None)
    if args.build:
        _selftest()
        build(args.outdir or None)
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
