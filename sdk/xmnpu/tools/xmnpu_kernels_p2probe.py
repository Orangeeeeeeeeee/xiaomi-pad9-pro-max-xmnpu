#!/usr/bin/env python3
"""P2 探针内核构造器（task-75，阶段 1 本地闭环；禁止未经放行的真机执行）.

背景
----
P2（TileIR loop / 多 tile）需要先验证 ISA/ABI 的两个缺口（见
notes/xmnpu-p2-loop-research.md 与 notes/xmnpu-p2-probes.md）：

  * P-M1  ALU-only 计数循环（不重发 TMA；用 kc-asm task-74 解码的 copyKernel
          d00 循环骨架 + 已验证 ALU；原型 ELF 逐字节一致，见 `build_pm1_alu_loop`）。
  * P-L1  同 3 描述符静态多 pass（TMA box<=512 降级版；见
          `build_pl1_desc_pack_f32`）。

阶段 1（本文件）状态：
  * `build_pm1_alu_loop`         : P-M1-loop 正式探针（vf=kc-asm 原型，sha256
          `6502085d..`，48 words，VMEM 默认 launch block=128）；本地可构造，待复核。
  * `build_pl1_desc_pack_f32`    : P-L1-pack 正式探针（rows 偶数、width=256、2 行/块=
          512 元素；TMA box=512 不大于 512；body 两段 `_pass_body`，第二段
          base_a=base_c=+1024B；in-place 单缓冲 A==C 可选）。
  * `build_pm1_alu_repeat_ref`   : 阶段 0 展开参考（保留离线，不发射 ELF）。
  * `build_pl1_two_row_f32`      : 阶段 0 4 描述符草稿（未验证绑定语义，不发射 ELF）。

本模块不修改任何既有工具；不调用设备。真机执行在阶段 2 由
`tools/xmnpu_p2_probes.py` 在 lead 放行 + kc-guard 复核后实现。
"""
from __future__ import annotations

import hashlib
import struct
import sys

import xmnpu_tileir as T
from xmnpu_tileir import A, INT_ADD, KERNEL_ARG, KERNEL_INFO, PREFIX_LEN, RAMP_WORD, \
    SUFFIX_START, V1_ABI, IO_DT, TileIRError, _V1Emitter, _presave_words, \
    stock_words, v1_config


class P2ProbeError(Exception):
    """P2 探针构造/校验错误."""


# 4 描述符 inline 参数编码：slot 0,2,4 为 8B 描述符，slot 6,7 为 u32 标量，
# slot 8 为第 4 个 8B 描述符（inline 参数流 word 8,9）。KERNEL_ARG 的 slot8 原为
# u32（0x0208），这里改成 0x0308（8B）。
KERNEL_ARG_4DESC = A.make_arg_raw([0x0300, 0x0302, 0x0304, 0x0206, 0x0207, 0x0308])

# 第 4 个描述符绑定对（候选；来自 stock DemoAdd 的 c00/50 + c00/20 配对模式）
BIND4_SLOT = 8
BIND4_SREG = 16   # c00/50 reg（DemoAdd A/B 绑定用 s16）
BIND4_VREG = 2    # c00/20 reg（DemoAdd B/C 绑定用 v2）

# kc-asm task-74 原型（/tmp/kc_asm_alu_loop/alu_loop_probe.elf）的 sha256；
# build_pm1_alu_loop 重建结果必须逐字节一致。
PM1_LOOP_PROTOTYPE_SHA = \
    "6502085dd8f78a51cc0e60b8126d295fb33d1b1cd29bd849a52f6763d8a22ba2"
PM1_LOOP_KERNEL = "aluLoopProbe"
PM1_LOOP_MODULE = "kc.alu.loop.mida"
PM1_LOOP_DEFAULT_LEN = 8

# P-L1-pack 默认参数：p6=1.5 (f32 0x3FC00000)，p7=-0.25 (f32 0xBE800000)。
PL1_P6_BITS = 0x3FC00000
PL1_P7_BITS = 0xBE800000
PACK_WIDTH = 256          # 2 行/块 × 256 = 512 元素 = 1 个 TMA box 行
PACK_BOX = 512


def _word(op, b4=0, low=0, reg=None):
    return A.word(op, b4, low, reg=reg)


def bind_desc_pair(slot, sreg=16, vreg=2):
    """stock 描述符绑定对：c00/50 读 inline 槽 → c00/20 安装/绑定（候选语义）."""
    if slot % 2 or slot > 0xFE:
        raise P2ProbeError("descriptor slot must be even, got %r" % (slot,))
    return [
        A.word(0xC00, 0x50, low=0x800 + slot, reg=sreg),
        A.word(0xC00, 0x20, low=0x20800 + slot, reg=vreg),
    ]


def _pass_emitter(cfg, base_a=0, base_b=0, base_c=0):
    """返回一个 _V1Emitter 子类实例：在 build_offsets 后给偏移 vreg 加基址."""
    class _PassEmitter(_V1Emitter):
        def __init__(self, cfg_in):
            super().__init__(cfg_in)
            self.base_a = base_a
            self.base_b = base_b
            self.base_c = base_c

        def _add_base(self, reg, base):
            self.emit(A.movi_v(11, base))
            self.emit(A.vec_binary(INT_ADD, reg=reg, src_a=reg, src_b=11, mode=1))

        def build_offsets(self):
            super().build_offsets()
            if self.base_a:
                self._add_base(8, self.base_a)
            if self.base_b:
                self._add_base(9, self.base_b)
            if self.base_c:
                self._add_base(10, self.base_c)
    return _PassEmitter(cfg)


def _pass_body(func, base_a=0, base_b=0, base_c=0, tid=None,
               emit_tail_sync=True):
    """生成单 pass body（head=RAMP + offsets + expr + flush + 可选转换 + store）.

    实现复用 `_build_body_v1` 的语义，但通过自定义 emitter 注入窗口基址偏移。
    emit_tail_sync=True 时以 `a20; SYNC7(1,0,0,7); SYNC3(2,0,0,3)` 结束（v1）；
    emit_tail_sync=False 时到 `a20` 即止（v2 非末段 pass 不发射 SYNC7/SYNC3，
    见 notes §4.2b/§4.5）。
    """
    cfg = v1_config(func)
    em = _pass_emitter(cfg, base_a=base_a, base_b=base_b, base_c=base_c)
    head = [A.movi_v(1, 0), RAMP_WORD]
    em.build_offsets()
    reg = em.eval_expr(func.expr, dst=1)
    em.flush()
    if em.comp == "f32" and cfg["out_dt"] in ("u8", "i8"):
        lo, hi = T.OUT_CLAMP_F32[cfg["out_dt"]]
        for aop, bound in (("max", lo), ("min", hi)):
            em.emit(A.movi_v(2, em._imm(bound)))
            em.emit(A.vec_binary(T.ALU_OPS[aop][0], reg=reg, src_a=reg, src_b=2, mode=1))
        em.emit(A.word(0x756, 0x0C, 0x0100 | reg, reg=reg))
        em.emit(A.sync()); em.emit(A.nop()); em.emit(A.sync())
    # store：v0 = v10（C 窗口偏移），a20 T=0 → SYNC7 → SYNC3
    em.emit(A.sync())
    em.emit(A.movi_v(11, 0))
    em.emit(A.vec_binary(INT_ADD, reg=0, src_a=10, src_b=11, mode=1))
    low = (em.odt["b3"] << 24) | 0x100000
    em.emit(A.word(0xA20, em.odt["b4"], low, reg=reg, b5l=0))
    if emit_tail_sync:
        em.emit(A.sync(0x01, 0, 0, 7))
        em.emit(A.sync(0x02, 0, 0, 3))
    return head + em.w, cfg




def _write_if_changed(path, data):
    """仅在内容变化时写文件（避免覆盖未变的历史证据字节/mtime）."""
    try:
        with open(path, "rb") as fh:
            if fh.read() == data:
                return False
    except OSError:
        pass
    with open(path, "wb") as fh:
        fh.write(data)
    return True


def _compile_kernel(name, words, arg_raw, out_dir=None, write=True):
    """把 words 打成 ELF（与 TileIR v1 相同的 ABI/info/control 参数）."""
    text = struct.pack("<%dQ" % len(words), *words)
    kdef = A.kernel_def(name, text, sreg=32, vreg=16, arg=arg_raw,
                        dsmem=0, abi=V1_ABI, info=KERNEL_INFO,
                        control_raw=0x2630, mode_raw=0x18, align=128)
    elfb = A.build_elf([kdef], module_name=name + ".mida")
    sha = hashlib.sha256(elfb).hexdigest()
    meta = {"kernel": name, "words": len(words),
            "elf_text_words": len(kdef.text) // 8, "sha256": sha}
    if write:
        if out_dir is None:
            raise P2ProbeError("out_dir required when write=True")
        import os
        os.makedirs(out_dir, exist_ok=True)
        elfn = "probe_%s_%s.elf" % (name, sha[:10])
        _write_if_changed(os.path.join(out_dir, elfn), elfb)
        meta["elf"] = elfn
        meta["elf_bytes"] = len(elfb)
    return elfb, meta


def _tma_arg(buf, fmt, gid, p1, p2, p3):
    return "arg=tma:%s:%d:%d:%s:%s:%s" % (buf, fmt, gid, p1, p2, p3)


def _tma_geom(W, R, stride, box_w=None):
    """TMA 参数串三件套：P1={stride,R,1} P2={stride,R,1,1} P3={box,1,1,1}."""
    box = W if box_w is None else box_w
    p1 = "%d,%d,1" % (stride, R)
    p2 = "%d,%d,1,1" % (stride, R)
    p3 = "%d,1,1,1" % box
    return p1, p2, p3


# ---------------------------------------------------------------------------
# P-M1：ALU-only 重复（展开参考；计数循环版待 kc-asm 解码 d00）
# ---------------------------------------------------------------------------
def make_alu_repeat_func(n_rep=3, width=512, rows=1):
    """单次 load，对 v1 连续 n_rep 次 `mul v1, param6`（展开参考）."""
    expr = T.ld("a")
    for _ in range(int(n_rep)):
        expr = T.mul(expr, T.param(6))
    f = T.pointwise("probe_pm1_alu_repeat", "f32", width * rows, expr,
                    width=width, rows=rows, in_dtype="f32", out_dtype="f32",
                    compute="f32", params=[6], stride_a=width, stride_c=width)
    return f




def build_pm1_alu_repeat_ref(n_rep=3, width=512, rows=1, out_dir=None, write=True):
    """P-M1 展开参考内核（验证模板可构造 + 数值参考；非计数循环）."""
    f = make_alu_repeat_func(n_rep=n_rep, width=width, rows=rows)
    cfg = v1_config(f)
    body, _ = _pass_body(f)
    st = stock_words()
    pre = _presave_words(cfg["params"])
    words = pre + st[:PREFIX_LEN] + body + st[SUFFIX_START:]
    if words[len(pre) + PREFIX_LEN + len(body):] != st[SUFFIX_START:]:
        raise P2ProbeError("pm1 suffix mismatch")
    elfb, meta = _compile_kernel("ProbeAluRepeatN%d" % n_rep, words, KERNEL_ARG,
                                 out_dir=out_dir, write=write)
    meta.update({
        "probe": "P-M1-ref", "n_rep": n_rep, "W": width, "R": rows,
        "dispatch": rows, "body_words": len(body), "total_words": len(words),
        "args": _default_args(width, rows, width, [("6", 0x3F800000), ("7", 0)]),
        "note": "unrolled ALU reference; counted-loop variant pending kc-asm d00 decode",
    })
    return meta


def pm1_loop_args(length=PM1_LOOP_DEFAULT_LEN):
    """P-M1-loop 的 plan VMEM 参数：out 指针、in 指针（未用）、u64 元素个数."""
    length = int(length)
    if not (1 <= length <= 1024):
        raise P2ProbeError("pm1 loop length must be 1..1024 (probe buffer), got %r"
                           % (length,))
    return ["arg=ptr:out", "arg=ptr:in", "arg=u64:%d" % length]


def build_pm1_alu_loop(out_dir=None, write=True):
    """P-M1-loop 正式探针：kc-asm 原型的计数循环 ELF（重建逐字节一致）.

    结构（48 words，2168? 见测试：ELF 1696B，text 384B/48 words）：
      * `copykernel_asm` 生成 d00 计数循环骨架（计数在 inline 参数 u64 slot4；
        `d00/13` 读计数、`d02/13` 更新、`d4c/02` 回跳）；
      * pre_prologue：`v4=0`、`v12=1.0f`、sync（每块入口一次）；
      * pre_store：`602/01 v4 += v12`、sync、`512/00 v0=v4`（循环体内每元素）；
      * 语义：out[i] = float32(i+1)（i=0..len-1），len 为运行时 u64 参数；
        `in` 未使用；len*4 之外的输出字节保持 buffer 初始值（零初始化探针）。
    原型来源：kc-asm task-74（/tmp/kc_asm_alu_loop/alu_loop_probe.elf），语义与
    notes/xmnpu-p2-loop-semantics.md 一致。重建 sha 必须等于原型 sha。
    """
    asm = A.copykernel_asm(
        elem_bytes=4, stride=4,
        pre_prologue=[A.movi_v(4, 0), A.movi_v(12, 0x3F800000), A.sync()],
        pre_store=[A.vec_binary(0x01, reg=4, src_a=4, src_b=12),
                   A.sync(), A.vec_move_512(reg=0, src=4)])
    arg_raw = A.make_arg([0, 2, 4], dtype=3)
    kd = A.kernel_def(PM1_LOOP_KERNEL, asm, sreg=16, vreg=16, arg=arg_raw)
    elfb = A.build_elf([kd], module_name=PM1_LOOP_MODULE)
    sha = hashlib.sha256(elfb).hexdigest()
    if sha != PM1_LOOP_PROTOTYPE_SHA:
        raise P2ProbeError(
            "aluLoopProbe reconstruction drifted: sha=%s != prototype %s"
            % (sha, PM1_LOOP_PROTOTYPE_SHA))
    words = len(kd.text) // 8
    if words != 48 or len(elfb) != 1696:
        raise P2ProbeError("aluLoopProbe layout drift: words=%d elf=%dB"
                           % (words, len(elfb)))
    meta = {
        "probe": "P-M1-loop", "kernel": PM1_LOOP_KERNEL,
        "module": PM1_LOOP_MODULE, "words": words, "total_words": words,
        "elf_bytes": len(elfb), "sha256": sha,
        "k_arg": arg_raw.hex(), "prototype_sha256": PM1_LOOP_PROTOTYPE_SHA,
        "prototype_match": True,
        "args": pm1_loop_args(PM1_LOOP_DEFAULT_LEN),
        "default_len": PM1_LOOP_DEFAULT_LEN,
        "launch": {"block": [128, 1, 1], "dispatch": [1, 1, 1],
                   "traversal": 1, "shared": 0x20000},
        "semantics": "out[i]=float32(i+1), i<len; in unused; tail bytes untouched",
    }
    if write:
        import os
        if out_dir is None:
            raise P2ProbeError("out_dir required when write=True")
        os.makedirs(out_dir, exist_ok=True)
        elfn = "probe_%s_%s.elf" % (PM1_LOOP_KERNEL, sha[:10])
        _write_if_changed(os.path.join(out_dir, elfn), elfb)
        meta["elf"] = elfn
    return meta


# ---------------------------------------------------------------------------
# P-L1 同描述符多 pass：打包多行（2 行/块；box<=512 降级版）
# ---------------------------------------------------------------------------
def build_pl1_desc_pack_f32(rows, width=PACK_WIDTH, n_pass=2, stride=None,
                            p6_bits=PL1_P6_BITS, p7_bits=PL1_P7_BITS,
                            out_dir=None, write=True, in_place=True):
    """同一 3 描述符、静态 2-pass 的打包行内核（f32；TMA box=512 降级版）.

    几何（阶段 1，按 lead/kc-asm/kc-guard 意见降级，不再用 box>512）：
      * rows 偶数、width=256：2 行打包为 1 个 512 元素 TMA tile 行；
      * TMA：P1=`512,R/2,1`、P2=`512,R/2,1,1`、P3=`512,1,1,1`（box=512 <= 512）；
        stride=512 元素，dispatch=R/2，block=512；
      * body = 两段 `_pass_body`（每段独立 RAMP/偏移/load/ALU/sync/store/SYNC7+SYNC3）：
          pass0（base=0）    : 对窗口元素 0..511 计算 f0(x)=x*p6+p7，
                               lane 0..255 落在打包行前半（原行 2k）；
          pass1（base=+1024B）: 对窗口元素 256..767 计算 f1(x)=x*p7+p6，
                               lane 0..255 落在打包行后半（原行 2k+1）。
        第二段 lane>=256 的 a00 偏移在 A 窗口 8KB（2048 f32）内、a20 偏移越出
        TMA box=2048B（写到 C 窗口 2048..3068B），后缀 TMA store 只输出前 2048B。
      * 由于 TMA load/store 由 prefix/suffix 单次完成，本探针验证的是“同一组
        3 描述符 + 连续两段 pass 的窗口偏移/SYNC 复用 + 后缀单次 store 输出
        两段拼接结果”，不是 GMEM 重载。
      * in_place=True：A/B/C 三个描述符都指向同一缓冲 `t`（A==C；B 未用）。
        False：分别用 `a`/`b`/`c`（与 v1 标准节点一致）。默认 True 为阶段 1 计划。
    未验证点：多段 body 的 SYNC/TMA 交互（kc-guard 需新模板 `multi_tma_pass_v1`）。
    """
    rows = int(rows)
    width = int(width)
    rpb = 2
    if int(n_pass) != 2:
        raise P2ProbeError("P-L1-pack stage-1 requires n_pass=2 (got %r)" % (n_pass,))
    if width != PACK_WIDTH:
        raise P2ProbeError("P-L1-pack requires width=%d (2x%d=512; got %d)"
                           % (PACK_WIDTH, PACK_WIDTH, width))
    if rows < 2 or rows % 2:
        raise P2ProbeError("rows must be even and >=2 for pack probe (got %d)" % rows)
    if stride is None:
        stride = PACK_BOX
    if int(stride) != PACK_BOX:
        raise P2ProbeError("P-L1-pack requires stride=%d (got %r)" % (PACK_BOX, stride))
    Rblk = rows // rpb
    if Rblk > 65535:
        raise P2ProbeError("pack rows/2=%d exceeds TMA u16 rows limit" % Rblk)
    ea = IO_DT["f32"]["elem"]
    # 两段不同 affine：f0 = a*p6+p7，f1 = a*p7+p6（验证第二段真正执行并写后半）
    expr0 = T.add(T.mul(T.ld("a"), T.param(6)), T.param(7))
    expr1 = T.add(T.mul(T.ld("a"), T.param(7)), T.param(6))
    f0 = T.pointwise("probe_pl1_pack_p0", "f32", width, expr0, width=width, rows=1,
                     in_dtype="f32", out_dtype="f32", compute="f32",
                     params=[6, 7], stride_a=stride, stride_c=stride)
    f1 = T.pointwise("probe_pl1_pack_p1", "f32", width, expr1, width=width, rows=1,
                     in_dtype="f32", out_dtype="f32", compute="f32",
                     params=[6, 7], stride_a=stride, stride_c=stride)
    cfg = v1_config(f0)
    base = width * ea  # 256*4 = 1024B
    b0, _ = _pass_body(f0, base_a=0, base_c=0)
    b1, _ = _pass_body(f1, base_a=base, base_c=base)
    body = b0 + b1
    st = stock_words()
    pre = _presave_words(cfg["params"])
    words = pre + st[:PREFIX_LEN] + body + st[SUFFIX_START:]
    if words[len(pre):len(pre) + PREFIX_LEN] != st[:PREFIX_LEN]:
        raise P2ProbeError("prefix mismatch")
    if words[len(pre) + PREFIX_LEN + len(body):] != st[SUFFIX_START:]:
        raise P2ProbeError("suffix mismatch")
    elfb, meta = _compile_kernel("ProbePackRowF32", words, KERNEL_ARG,
                                 out_dir=out_dir, write=write)
    p1, p2, p3 = _tma_geom(PACK_BOX, Rblk, PACK_BOX, box_w=PACK_BOX)
    bufs = ("t", "t", "t") if in_place else ("a", "b", "c")
    args = [
        _tma_arg(bufs[0], 3, 0, p1, p2, p3),
        _tma_arg(bufs[1], 3, 1, p1, p2, p3),
        _tma_arg(bufs[2], 3, 2, p1, p2, p3),
        "arg=u32:%d" % (int(p6_bits) & 0xFFFFFFFF),
        "arg=u32:%d" % (int(p7_bits) & 0xFFFFFFFF),
        "arg=u32:0",
    ]
    meta.update({
        "probe": "P-L1-pack", "W": width, "R": rows, "stride": PACK_BOX,
        "tile_w": PACK_BOX, "rows_per_block": rpb, "dispatch": Rblk,
        "n_pass": 2, "in_place": bool(in_place),
        "buffers": list(bufs), "buf_bytes": rows * width * 4,
        "p6_bits": int(p6_bits) & 0xFFFFFFFF, "p7_bits": int(p7_bits) & 0xFFFFFFFF,
        "body_words": len(body), "total_words": len(words),
        "args": args, "tma": {"p1": p1, "p2": p2, "p3": p3},
        "exprs": ["a*p6+p7", "a*p7+p6"], "pass_base_bytes": [0, base],
        "note": "box=512 (<=512); same 3 TMA descriptors, 2-pass body, "
                "offset +1024B second pass; TMA load/store single-shot "
                "in prefix/suffix (not GMEM reload)",
    })
    return meta


def simulate_pl1_pack_windows(x, p6, p7, width=PACK_WIDTH, box=PACK_BOX):
    """CPU 窗口模型：按 TMA 几何模拟 pass0/pass1 对 A/C SMEM 窗口的读写.

    仅用于本地验证 v2 C 布局自洽（不是指令级仿真）。几何固定为 P-L1-pack
    （2 行/块 × width=256 = 512 元素 box；dispatch=rows/2）：
      * block b 的 TMA load 把全局行 2b,2b+1（512 f32）装入 A 窗口 [0,512)；
      * pass0 lane l∈[0,512) 读 A[l]（a00 T=8 偏移 0）→ 计算 f0 → 写 C[l]
        （a20 偏移 0；全部 512 元素，含覆盖行 1 的 pass0 初值）；
      * pass1 lane l 读 A[256+l]（a00 偏移 +1024B = +256 元素；l>=256 越出
        A box，视为未定义，不参与输出）；计算 f1 后写 C[256+l]（a20 偏移
        +1024B）；l<256 落在 C[256,512)（覆盖行 1），l>=256 写 C[512,768)
        越出 C box（TMA store 不读）；
      * TMA store 只输出 C[0,512)（box=2048B/block × 2 blocks = 4096B）。
    因此每个 block 的最终输出 = [f0(row 2b), f1(row 2b+1)]；与
    `ref_pl1_pack_f32` 一致。返回 (out_array, details)。
    """
    import numpy as np
    x = np.asarray(x, dtype=np.float32)
    rows, w = x.shape
    if w != int(width) or rows % 2 or int(box) != 2 * int(width):
        raise P2ProbeError("simulate_pl1_pack_windows requires shape (even,%d) "
                           "and box=%d (got %r, box=%r)"
                           % (width, 2 * width, x.shape, box))
    p6 = np.float32(p6)
    p7 = np.float32(p7)
    out = np.empty_like(x)
    lane = np.arange(int(box), dtype=np.int64)
    for b in range(rows // 2):
        a_win = x[2 * b:2 * b + 2].reshape(-1).copy()  # 512 f32
        c_win = np.zeros(3 * int(box), dtype=np.float32)  # 允许越界观察
        # pass0：lane 0..511 读 A[0..511]，写 C[0..511]
        p0 = np.add(np.multiply(a_win[lane], p6, dtype=np.float32), p7,
                    dtype=np.float32)
        c_win[lane] = p0
        # pass1：lane 0..511 读 A[256+lane]（>511 越界→0 建模），写 C[256+lane]
        src = np.zeros_like(lane, dtype=np.float32)
        n_ok = int(box) - int(width)  # 256
        src[:n_ok] = a_win[int(width):]
        p1 = np.add(np.multiply(src, p7, dtype=np.float32), p6,
                    dtype=np.float32)
        c_win[int(width) + lane] = p1
        out[2 * b] = c_win[:int(box)][:int(width)]
        out[2 * b + 1] = c_win[int(width):int(box)]
    details = {"box_elems": int(box), "box_bytes": int(box) * 4,
               "blocks": rows // 2, "store_bytes": rows * w * 4,
               "pass0_c_range": [0, int(box) * 4],
               "pass1_c_range": [int(width) * 4, (int(box) + int(width)) * 4],
               "pass1_store_visible": [int(width) * 4, int(box) * 4]}
    return out, details


def build_pl1_desc_pack_v2_f32(rows, width=PACK_WIDTH, stride=None,
                               p6_bits=PL1_P6_BITS, p7_bits=PL1_P7_BITS,
                               out_dir=None, write=True, in_place=True):
    """P-L1-pack v2：非末段 pass 到 a20 即止（无 SYNC7/SYNC3），仅末段收尾.

    与 v1 的唯一差异：body = pass0(20w, 无 sync7/sync3) + pass1(26w, 末尾
    a20; sync7; sync3)；body 总 46w（[64,110)），stock suffix 紧接在 word 110
    （`d4c/06`），逻辑 154 words、128B 对齐补 6 NOP = 160 words。几何/描述符/
    参数/期望输出与 v1 完全相同（相同 3 TMA descriptor in-place 单缓冲 t、
    box=512、dispatch=2、2 行/块、pass1 base +1024B）。

    模板：`multi_tma_pass_v2`（kc-guard 复核 + SHA 入册前不真机）。
    """
    rows = int(rows)
    width = int(width)
    if width != PACK_WIDTH:
        raise P2ProbeError("P-L1-pack-v2 requires width=%d (got %d)"
                           % (PACK_WIDTH, width))
    if rows < 2 or rows % 2:
        raise P2ProbeError("rows must be even and >=2 for pack v2 (got %d)" % rows)
    if stride is None:
        stride = PACK_BOX
    if int(stride) != PACK_BOX:
        raise P2ProbeError("P-L1-pack-v2 requires stride=%d (got %r)"
                           % (PACK_BOX, stride))
    Rblk = rows // 2
    if Rblk > 65535:
        raise P2ProbeError("pack v2 rows/2=%d exceeds TMA u16 rows limit" % Rblk)
    ea = IO_DT["f32"]["elem"]
    expr0 = T.add(T.mul(T.ld("a"), T.param(6)), T.param(7))
    expr1 = T.add(T.mul(T.ld("a"), T.param(7)), T.param(6))
    f0 = T.pointwise("probe_pl1_pack_p0", "f32", width, expr0, width=width, rows=1,
                     in_dtype="f32", out_dtype="f32", compute="f32",
                     params=[6, 7], stride_a=stride, stride_c=stride)
    f1 = T.pointwise("probe_pl1_pack_p1", "f32", width, expr1, width=width, rows=1,
                     in_dtype="f32", out_dtype="f32", compute="f32",
                     params=[6, 7], stride_a=stride, stride_c=stride)
    cfg = v1_config(f0)
    base = width * ea
    b0, _ = _pass_body(f0, base_a=0, base_c=0, emit_tail_sync=False)
    b1, _ = _pass_body(f1, base_a=base, base_c=base, emit_tail_sync=True)
    if len(b0) != 20 or len(b1) != 26:
        raise P2ProbeError("pack v2 pass lengths drifted: %d/%d (want 20/26)"
                           % (len(b0), len(b1)))
    body = b0 + b1
    st = stock_words()
    pre = _presave_words(cfg["params"])
    words = pre + st[:PREFIX_LEN] + body + st[SUFFIX_START:]
    if len(pre) != 9 or len(words) != 154:
        raise P2ProbeError("pack v2 logical layout drift: pre=%d total=%d"
                           % (len(pre), len(words)))
    body_start = len(pre) + PREFIX_LEN
    suf_idx = body_start + len(body)
    if suf_idx != 110 or words[suf_idx:suf_idx + 44] != st[SUFFIX_START:]:
        raise P2ProbeError("pack v2 suffix must start at word 110")
    # 结构不变量（本地证明，不依赖 guard）
    store_w = A.word(0xA20, 0x00, 0x04100000, reg=1, b5l=0)
    if body[19] != store_w:
        raise P2ProbeError("pack v2 pass0 must end with a20 (body[19])")
    if body[43] != store_w:
        raise P2ProbeError("pack v2 pass1 must end with a20 (body[43])")
    if body[44] != A.sync(0x01, 0, 0, 7) or body[45] != A.sync(0x02, 0, 0, 3):
        raise P2ProbeError("pack v2 must end with sync7;sync3 (body[44:46])")
    if words[suf_idx] != st[SUFFIX_START]:
        raise P2ProbeError("pack v2 suffix must immediately follow sync7+sync3")
    if A.sync(0x01, 0, 0, 7) in body[:44] or A.sync(0x02, 0, 0, 3) in body[:44]:
        raise P2ProbeError("pack v2 found mid-body sync7/sync3")
    if body.count(A.sync(0x01, 0, 0, 7)) != 1 or body.count(A.sync(0x02, 0, 0, 3)) != 1:
        raise P2ProbeError("pack v2 body sync7/sync3 count != 1")
    elfb, meta = _compile_kernel("ProbePackRowF32V2", words, KERNEL_ARG,
                                 out_dir=out_dir, write=write)
    p1, p2, p3 = _tma_geom(PACK_BOX, Rblk, PACK_BOX, box_w=PACK_BOX)
    bufs = ("t", "t", "t") if in_place else ("a", "b", "c")
    args = [
        _tma_arg(bufs[0], 3, 0, p1, p2, p3),
        _tma_arg(bufs[1], 3, 1, p1, p2, p3),
        _tma_arg(bufs[2], 3, 2, p1, p2, p3),
        "arg=u32:%d" % (int(p6_bits) & 0xFFFFFFFF),
        "arg=u32:%d" % (int(p7_bits) & 0xFFFFFFFF),
        "arg=u32:0",
    ]
    meta.update({
        "probe": "P-L1-pack-v2", "kernel": "ProbePackRowF32V2", "variant": "v2",
        "template": "multi_tma_pass_v2",
        "W": width, "R": rows, "stride": PACK_BOX,
        "tile_w": PACK_BOX, "rows_per_block": 2, "dispatch": Rblk,
        "n_pass": 2, "in_place": bool(in_place),
        "buffers": list(bufs), "buf_bytes": rows * width * 4,
        "p6_bits": int(p6_bits) & 0xFFFFFFFF, "p7_bits": int(p7_bits) & 0xFFFFFFFF,
        "body_words": len(body), "total_words": len(words),
        "args": args, "tma": {"p1": p1, "p2": p2, "p3": p3},
        "exprs": ["a*p6+p7", "a*p7+p6"], "pass_base_bytes": [0, base],
        "pass_words": {"pass0": 20, "pass1": 26},
        "pass_sync_tail": {"pass0": False, "pass1": True},
        "word_layout": {
            "presave": [0, 9], "prefix": [9, 64],
            "pass0": [64, 84], "pass1": [84, 110],
            "suffix": [110, 154], "nop_pad": [154, 160],
        },
        "key_word_idx": {
            "pass0_a00": 72, "pass0_a20": 83,
            "pass1_a00": 96, "pass1_a20": 107,
            "sync7": 108, "sync3": 109, "suffix_d4c06": 110,
            "suffix_c00": [116, 117],
        },
        "c_layout": {
            "box_elems": PACK_BOX, "box_bytes": PACK_BOX * 4,
            "blocks": Rblk, "store_bytes": Rblk * PACK_BOX * 4,
            "pass0_c_bytes": [0, PACK_BOX * 4],
            "pass1_c_bytes": [base, base + PACK_BOX * 4],
            "pass1_visible_c_bytes": [base, PACK_BOX * 4],
        },
        "note": "v2: non-final pass ends at a20 (no sync7/sync3); final pass "
                "a20;sync7;sync3 immediately before stock suffix d4c/06; "
                "geometry/args/expected identical to v1",
    })
    # 统一 words 字段（_compile_kernel 仅记录 words）
    meta["words"] = len(words)
    return meta


# ---------------------------------------------------------------------------
# P-L1 静态多描述符：4 描述符 2 行/块（候选绑定语义草稿）
# ---------------------------------------------------------------------------
def build_pl1_two_row_f32(rows, width, stride=None, p6_bits=0x3F800000,
                          p7_bits=0, out_dir=None, write=True):
    """4 描述符 2 行/块草稿（f32 affine）.

    假设（未验证）：描述符按绑定顺序映射窗口 0x0000/0x2000/0x4000/0x6000。
      desc0(slot0, prefix)  = 行 2b 输入   ↔ A 窗口(0x0000) load
      desc1(slot2, prefix)  = 行 2b+1 输入 ↔ B 窗口(0x2000) load
      desc2(slot4, suffix)  = 行 2b 输出   ↔ C 窗口(0x4000) store
      desc3(slot8, body 内) = 行 2b+1 输出 ↔ 0x6000 store（v10 基址 patched +0x2000）
    body = 行0 (a) + 第4对 c00 绑定 + 行1 (b)。未验证点：绑定顺序↔窗口、
    第 4 对 c00 的 reg 字段/安装时机、同一窗口复用、TMA 描述符 gid=3。
    """
    rows = int(rows)
    width = int(width)
    if rows % 2:
        raise P2ProbeError("rows must be even for two-row probe (got %d)" % rows)
    if not (1 <= width <= 512):
        raise P2ProbeError("width must be 1..512 for two-row probe")
    if stride is None:
        stride = width
    ea = IO_DT["f32"]["elem"]
    expr_a = T.add(T.mul(T.ld("a"), T.param(6)), T.param(7))
    expr_b = T.add(T.mul(T.ld("b"), T.param(6)), T.param(7))
    fa = T.pointwise("probe_pl1_row0", "f32", width, expr_a, width=width, rows=1,
                     in_dtype="f32", out_dtype="f32", compute="f32",
                     params=[6, 7], stride_a=stride, stride_c=stride)
    fb = T.pointwise("probe_pl1_row1", "f32", width, expr_b, width=width, rows=1,
                     in_dtype="f32", out_dtype="f32", compute="f32",
                     params=[6, 7], stride_a=stride, stride_c=stride)
    cfg = v1_config(fa)
    body0, _ = _pass_body(fa)
    body1, _ = _pass_body(fb, base_c=0x2000)   # C 基址 0x4000 → 0x6000
    bind4 = bind_desc_pair(BIND4_SLOT, sreg=BIND4_SREG, vreg=BIND4_VREG)
    body = body0 + bind4 + body1
    st = stock_words()
    pre = _presave_words(cfg["params"])
    words = pre + st[:PREFIX_LEN] + body + st[SUFFIX_START:]
    if words[len(pre):len(pre) + PREFIX_LEN] != st[:PREFIX_LEN]:
        raise P2ProbeError("prefix mismatch")
    if words[len(pre) + PREFIX_LEN + len(body):] != st[SUFFIX_START:]:
        raise P2ProbeError("suffix mismatch")
    elfb, meta = _compile_kernel("ProbeTwoRowF32", words, KERNEL_ARG_4DESC,
                                 out_dir=out_dir, write=write)
    R2 = rows // 2
    p1, p2, p3 = _tma_geom(width, R2, stride)
    args = [
        _tma_arg("a", 3, 0, p1, p2, p3),
        _tma_arg("b", 3, 1, p1, p2, p3),
        _tma_arg("c", 3, 2, p1, p2, p3),
        "arg=u32:%d" % p6_bits,
        "arg=u32:%d" % p7_bits,
        _tma_arg("d", 3, 3, p1, p2, p3),
    ]
    meta.update({
        "probe": "P-L1-4desc", "W": width, "R": rows, "stride": stride,
        "rows_per_block": 2, "dispatch": R2, "body_words": len(body),
        "total_words": len(words), "args": args,
        "tma": {"p1": p1, "p2": p2, "p3": p3},
        "note": "unverified: descriptor binding order->window and 4th c00 pair; "
                "requires kc-asm/kc-guard confirmation before device",
    })
    return meta


# ---------------------------------------------------------------------------
# 数值参考（与内核语义对应；仅本地 numpy，不是 bit-exact 指令模型）
# ---------------------------------------------------------------------------
def _f32(x):
    import numpy as np
    return np.asarray(x, dtype=np.float32)


def ref_pm1_alu_repeat(a, p6, n_rep):
    import numpy as np
    out = _f32(a)
    k = _f32(p6)
    for _ in range(int(n_rep)):
        out = out * k
    return out


def ref_affine_f32(a, p6, p7):
    return _f32(a) * _f32(p6) + _f32(p7)


def bits_to_f32(bits):
    """把 f32 位型（u32）转成 numpy.float32 标量."""
    import numpy as np
    return np.frombuffer(struct.pack("<I", int(bits) & 0xFFFFFFFF),
                         dtype="<f4")[0]


def ref_pm1_alu_loop_out(length=PM1_LOOP_DEFAULT_LEN, buf_bytes=4096):
    """P-M1-loop 期望输出缓冲（零初始化缓冲；前 length 个 f32 = 1.0..length）.

    返回 float32 数组（长度 buf_bytes//4）；调用方按字节比较。只做本地参考。
    """
    import numpy as np
    length = int(length)
    if not (1 <= length <= 1024):
        raise P2ProbeError("pm1 loop length must be 1..1024, got %r" % (length,))
    if buf_bytes % 4 or buf_bytes < length * 4:
        raise P2ProbeError("pm1 loop buf_bytes=%r too small for length=%d"
                           % (buf_bytes, length))
    out = np.zeros(buf_bytes // 4, dtype=np.float32)
    out[:length] = np.arange(1, length + 1, dtype=np.float32)
    return out


def ref_pl1_pack_f32(x, p6, p7, width=PACK_WIDTH):
    """P-L1-pack 参考语义（f32，逐位 numpy 顺序：乘后加，每行仅在 float32 域）.

    x: (rows, width) float32，rows 偶数。
    每个 512 元素块（2 行）：
      row 2k   : f0(x[2k])   = (x[2k] * p6) + p7
      row 2k+1 : f1(x[2k+1]) = (x[2k+1] * p7) + p6
    numpy float32 运算（np.float32 标量）与设备 f32 602/00(mul)+602/01(add) 顺序一致。
    """
    import numpy as np
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != int(width):
        raise P2ProbeError("ref_pl1_pack_f32 expects shape (rows,%d), got %r"
                           % (width, x.shape))
    rows = x.shape[0]
    if rows < 2 or rows % 2:
        raise P2ProbeError("ref_pl1_pack_f32 rows must be even >=2, got %d" % rows)
    p6 = np.float32(p6)
    p7 = np.float32(p7)
    out = np.empty_like(x)
    out[0::2] = np.add(np.multiply(x[0::2], p6, dtype=np.float32), p7,
                       dtype=np.float32)
    out[1::2] = np.add(np.multiply(x[1::2], p7, dtype=np.float32), p6,
                       dtype=np.float32)
    return out


def _default_args(width, rows, stride, params):
    p1, p2, p3 = _tma_geom(width, rows, stride)
    args = [
        _tma_arg("a", 3, 0, p1, p2, p3),
        _tma_arg("b", 3, 1, p1, p2, p3),
        _tma_arg("c", 3, 2, p1, p2, p3),
    ]
    for _, bits in params:
        args.append("arg=u32:%d" % bits)
    args.append("arg=u32:0")
    return args


# ---------------------------------------------------------------------------
# 自检
# ---------------------------------------------------------------------------
def self_test(write=False, out_dir=None):
    """离线自检：构造阶段 1 两个正式探针、核对结构与几何；不触设备."""
    import numpy as np
    results = []
    mloop = build_pm1_alu_loop(out_dir=out_dir, write=write)
    out = ref_pm1_alu_loop_out(8, 4096)
    assert out[:8].tolist() == [1.0 + i for i in range(8)] and not out[8:].any()
    results.append(mloop)

    mp = build_pl1_desc_pack_f32(rows=4, width=256, out_dir=out_dir, write=write)
    # 阶段 1 几何断言：box=512、stride=512、dispatch=rows/2、in-place 单缓冲 t
    assert mp["tma"]["p1"] == "512,2,1" and mp["tma"]["p2"] == "512,2,1,1"
    assert mp["tma"]["p3"] == "512,1,1,1" and mp["dispatch"] == 2
    assert mp["in_place"] and mp["buffers"] == ["t", "t", "t"]
    assert int(mp["tma"]["p3"].split(",")[0]) <= 512
    x = np.linspace(-2.0, 2.0, 4 * 256, dtype=np.float32).reshape(4, 256)
    p6, p7 = bits_to_f32(PL1_P6_BITS), bits_to_f32(PL1_P7_BITS)
    y = ref_pl1_pack_f32(x, p6, p7)
    assert y.dtype == np.float32 and np.isfinite(y).all()
    assert np.array_equal(y[0::2], np.float32(x[0::2] * p6 + p7))
    assert np.array_equal(y[1::2], np.float32(x[1::2] * p7 + p6))
    results.append(mp)

    # P-L1-pack v2：非末段无 sync7/sync3，仅末段 a20;sync7;sync3 + suffix d4c/06
    mp2 = build_pl1_desc_pack_v2_f32(rows=4, width=256, out_dir=out_dir, write=write)
    assert mp2["probe"] == "P-L1-pack-v2" and mp2["kernel"] == "ProbePackRowF32V2"
    assert mp2["body_words"] == 46 and mp2["total_words"] == 154
    assert mp2["word_layout"] == {
        "presave": [0, 9], "prefix": [9, 64], "pass0": [64, 84],
        "pass1": [84, 110], "suffix": [110, 154], "nop_pad": [154, 160]}
    assert int(mp2["tma"]["p3"].split(",")[0]) <= 512
    assert mp2["c_layout"]["box_bytes"] == 2048
    assert mp2["c_layout"]["store_bytes"] == 4096
    out_sim, det = simulate_pl1_pack_windows(x, p6, p7)
    assert np.array_equal(out_sim, y), "window sim != ref"
    assert det["box_bytes"] == 2048 and det["blocks"] == 2
    assert det["pass1_store_visible"] == [1024, 2048]
    results.append(mp2)

    # 阶段 0 展开参考保留可构造（不写盘、不发射）
    mr = build_pm1_alu_repeat_ref(n_rep=3, width=512, rows=2, write=False)
    assert mr["probe"] == "P-M1-ref"
    results.append(mr)
    return results


if __name__ == "__main__":
    import json
    for m in self_test(write="--write" in sys.argv):
        print(json.dumps(m, ensure_ascii=False))
