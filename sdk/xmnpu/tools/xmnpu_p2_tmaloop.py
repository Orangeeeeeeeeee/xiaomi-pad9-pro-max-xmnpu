#!/usr/bin/env python3
"""P-L2a（task-87）最小 TMA-in-loop 候选内核构造器与本地仿真.

目标：在**不继承 v1/v2 单核多 pass TMA 失败路线**的前提下，给出一个
`tma_loop_v1` 最小候选探针（A/C 两描述符 + u64 count@slot4，计数循环内每轮
`a00` TMA load → load-wait → f32 ALU → sync → `a20` TMA store → 偏移推进），
供 kc-guard 契约评审和后续真机单次窗口使用。

重要声明（fail-closed / device_verified=false）：
  * 本模块只做离线构造、静态自检、numpy 参考与纯 Python simulate；**不调用设备**。
  * 描述符槽/窗口映射假设来自 stock DemoAdd/concatFloat：slot0→A 窗口 0x0000，
    slot2→C 窗口 0x2000；`c00/50 low=0x800+slot` + `c00/20 low=0x20800+slot`。
    该 2 描述符窗口映射尚未真机验证。
  * 「每轮 ALU 推进偏移 vreg 即可推进 TMA 全局坐标」是候选机制（与 stock
    concatFloat 循环形态相似），未真机验证；TMA descriptor 全局坐标是否随窗口
    偏移/自动重载推进仍需 P-L2a 真机确认。
  * 不生成 `d4c/06`（stock 固定段终止 marker，不是分支/屏障）；不生成 `f00`；
    不生成 `d02/06`（VMEM 指针流专用）；不使用 >2 描述符；box<=512。
  * 循环尾沿用已验证的 copyKernel 计数骨架（d02/13 0xc004 + d4c/02 回跳），
    早退仍走 d44/02 → d00/21 epilogue；循环退出后加一次 SYNC7+SYNC3 排空 store。
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xmnpu_asm as A  # noqa: E402
import xmnpu_elf as E  # noqa: E402


class TmaLoopError(Exception):
    """P-L2a 候选构造/校验错误."""


DEFAULT_WIDTH = 512          # lanes / TMA box elements (硬上限 512)
DEFAULT_LANES = 512
TMA_BOX_MAX = 512
WINDOW_A_BASE = 0x0000
WINDOW_C_BASE = 0x2000        # 候选：slot2（第二描述符）→ 0x2000 窗口
WINDOW_BYTES = 0x2000
# Stock TMA 微码体固定起止标记（DemoAdd word54/68、TileIR v1 同一字形）：
# stock 的 a00/a20 体均夹在两个 d4c/06 之间；同步 7/3 收尾后紧邻 suffix 的 d4c/06。
D4C06_WORD = 0xD4C00F0600000000

KERNEL_NAME = "ProbeTmaLoopF32"
MODULE_NAME = "probe_p2_tmaloop.mida"

# 2 描述符 A@slot0 / C@slot2 + u64 count@slot4，均 8B。
# 对应 plan：arg=tma:a ... arg=tma:c ... arg=u64:N（按 KERNEL_ARG 顺序装入）。
KERNEL_ARG = A.make_arg_raw([0x0300, 0x0302, 0x0304])

# 沿用 TileIR v1 已验证 ABI（sreg32/vreg16/dsmem128/control 0x2630/mode 0x18/info7）。
V1_ABI = A.make_abi(32, 16, 128, control_raw=0x2630, mode_raw=0x18)
KERNEL_INFO = A.make_info(7)

# 描述符绑定对（来自 stock DemoAdd/concatFloat 的固定序列形态）
# A: slot0 → c00/50 s16 low=0x800 ; c00/20 v0 low=0x20800
# C: slot2 → c00/50 s16 low=0x802 ; c00/20 v2 low=0x20802
A_BIND = (0, 16, 0)
C_BIND = (2, 16, 2)

# 本模板 guard 契约草案（给 kc-guard2；非强制，写入 notes/测试）
TMA_LOOP_CONTRACT = {
    "template": "tma_loop_v1",
    "status": "candidate_local_only",
    "device_verified": False,
    "abi": {
        "sreg": 32, "vreg": 16, "dsmem": 128,
        "control_raw": 0x2630, "mode_raw": 0x18, "info_word2": 7,
        "arg_raw": [0x0300, 0x0302, 0x0304],
        "args": ["tma A (slot0, gid0)", "tma C (slot2, gid1)", "u64 count (slot4)"],
    },
    "loop": {
        "kind": "counted_loop_v1 skeleton",
        "count_slot": 4,
        "counter_read": "d02/13 low=0x6004 初读 / 0xc004 更新",
        "branch": "d4c/02 回跳 loop（PC 基址）",
        "early_exit": "d44/02（s247 条件，PC 基址）→ d00/21 epilogue → EXIT",
    },
    "tma": {
        "descriptors": ["A@slot0/window 0x0000 (未真机验证)", "C@slot2/window 0x2000 (未真机验证)"],
        "window_bytes": WINDOW_BYTES,
        "box_max": TMA_BOX_MAX,
        "sync": ["d60/01 b5l=4 (a00 load wait)", "d60/01 b5l=1 (ALU→store)", "SYNC7(1,0,0,7)+SYNC3(2,0,0,3) (循环后 store 排空)"],
        "markers": ["d4c/06 @body-start (idx% before loop; stock prefix word54)",
                    "d4c/06 @body-end (after SYNC7+SYNC3; stock suffix word68)"],
        "advance": "每轮 ALU (602/14 int32 add) 推进 A/C 偏移 vreg（+stride_bytes/iter）；候选机制未真机验证",
    },
    "forbidden": [
        "extra d4c/06 (only the two fixed stock markers allowed)", "f00", "d02/06", "d54",
        "multi-pass TMA", ">2 descriptors", "box>512",
        "new d00 control semantics (d00/13 remains counter read/write only)",
    ],
    "unverified": [
        "slot2→0x2000 窗口映射", "循环内 a00/a20 重复调用是否自动推进全局 TMA 坐标",
        "每轮仅偏移 vreg 是否足以产生 count 个独立输出行", "循环后 SYNC7+SYNC3 是否足够排空所有 store",
    ],
}


def _bind_pair(slot: int, sreg: int, vreg: int) -> list[int]:
    return [
        A.word(0xC00, 0x50, low=0x800 + slot, reg=sreg),
        A.word(0xC00, 0x20, low=0x20000 + 0x800 + slot, reg=vreg),
    ]


def build_words(width: int = DEFAULT_WIDTH, stride_bytes: int | None = None) -> list[int]:
    """构造最小 2-descriptor TMA 计数循环内核 words（f32；width=512）."""
    if width != 512:
        raise TmaLoopError("P-L2a f32 探针固定 width=512（当前 %r）" % (width,))
    if stride_bytes is None:
        stride_bytes = width * 4
    if not (0 < stride_bytes <= 8192 and stride_bytes % 4 == 0):
        raise TmaLoopError("stride_bytes 必须在 (0,8192] 且 4 字节对齐: %r" % (stride_bytes,))
    a = A.Asm()

    # 0) stock copyKernel 计数 prologue（words 0..14；早退分支在 15 用标签回填）
    for w in A.COPY_KERNEL_WORDS[:15]:
        a.emit(w)
    a.br_d44("early_exit", base="pc")           # word 15；len==0 早退（跳过绑定/循环）

    # 1) 描述符绑定（仅 len>0 执行；stock c00 绑定对）
    for w in _bind_pair(*A_BIND):
        a.emit(w)
    for w in _bind_pair(*C_BIND):
        a.emit(w)

    # 2) 入口 setup（循环外一次）：lane ramp / f32 偏移 / 步长 / +1.0 常数
    a.movi_v(1, 0)
    a.op_(0x602, 0x33, low=0x1100, reg=0)       # RAMP：v0 = lane i
    a.vec_binary(0x14, reg=4, src_a=0, src_b=0, mode=1)  # v4 = 2*i
    a.vec_binary(0x14, reg=4, src_a=4, src_b=4, mode=1)  # v4 = 4*i (A 字节偏移)
    a.movi_v(5, WINDOW_C_BASE)
    a.vec_binary(0x14, reg=5, src_a=4, src_b=5, mode=1)  # v5 = 0x2000 + 4*i (C 偏移)
    a.movi_v(12, stride_bytes)                  # 每轮字节步长
    a.movi_v(13, 0x3F800000)                   # f32 1.0

    # 3) TMA body 起标记（stock prefix word54 同形；必须夹住 a00/a20 体）
    a.emit(D4C06_WORD)
    # 计数循环体
    a.label("loop")
    a.emit(A.word(0xA00, 0x00, (4 << 24) | 0x100000 | (4 << 12), reg=1, b5l=0))  # a00 f32 A, off v4
    a.sync(0x01, 0, 0, 4)                       # load wait（d60/01 b5l=4）
    a.vec_binary(0x01, reg=1, src_a=1, src_b=13, mode=1)  # v1 = v1 + 1.0f
    a.sync()                                    # ALU → store 同步（d60/01 b5l=1）
    a.movi_v(11, 0)
    a.vec_binary(0x14, reg=0, src_a=5, src_b=11, mode=1)  # v0 = C offset
    a.emit(A.word(0xA20, 0x00, 0x04100000, reg=1, b5l=0))  # a20 f32 store C
    # 偏移推进（每轮 +stride_bytes）
    a.vec_binary(0x14, reg=4, src_a=4, src_b=12, mode=1)
    a.vec_binary(0x14, reg=5, src_a=5, src_b=12, mode=1)
    # stock/copyKernel 计数尾（不发射 d02/06）
    a.movi_s_short(12, 7)
    a.movi_s_short(13, 7)
    a.s_alu(0xD02, 0x13, 0xC004, b6l=0xF, b5h=0xA)
    a.br_d4c("loop", base="pc")

    # 4) 循环正常退出：排空 TMA store
    a.label("exit_loop")
    a.sync(0x01, 0, 0, 7)
    a.sync(0x02, 0, 0, 3)
    # 5) TMA body 止标记（stock suffix word68 同形；紧邻收尾 sync7+sync3）
    a.emit(D4C06_WORD)

    # 6) 公共 epilogue（早退/正常退出都到 d00/21 → EXIT）
    a.label("early_exit")
    a.s_alu(0xD00, 0x21, 0x80F7, b6l=0xF, b5h=7)
    a.exit()
    a.nop()
    a.nop()
    return a.words_list()


def build_elf(width: int = DEFAULT_WIDTH, stride_bytes: int | None = None,
              write: bool = False, out_dir: str | None = None) -> tuple[bytes, dict]:
    """构造 ELF 与元数据；write=True 时写入 out_dir（默认 artifacts/xmnpu/p2tmaloop）."""
    words = build_words(width=width, stride_bytes=stride_bytes)
    kd = A.kernel_def(KERNEL_NAME, A.Asm.from_words(words) if hasattr(A.Asm, "from_words")
                      else _words_to_asm(words), sreg=32, vreg=16, arg=KERNEL_ARG,
                      dsmem=128, abi=V1_ABI, info=KERNEL_INFO,
                      control_raw=0x2630, mode_raw=0x18, align=128)
    elfb = A.build_elf([kd], module_name=MODULE_NAME)
    sha = hashlib.sha256(elfb).hexdigest()
    meta = {
        "probe": "P-L2a", "template": "tma_loop_v1",
        "device_verified": False, "verified": ["local_structure", "local_simulate"],
        "kernel": KERNEL_NAME, "mode": "candidate_local_only",
        "width": width, "stride_bytes": int(stride_bytes if stride_bytes is not None else width * 4),
        "count_slot": 4, "descriptors": ["A@0", "C@2"],
        "windows": {"A": WINDOW_A_BASE, "C": WINDOW_C_BASE},
        "box_max": TMA_BOX_MAX,
        "args": ["arg=tma:a:3:0:512,2,1:512,2,1,1:512,1,1,1",
                 "arg=tma:c:3:1:512,2,1:512,2,1,1:512,1,1,1", "arg=u64:2"],
        "words": len(words), "elf_bytes": len(elfb), "sha256": sha,
        "linux_elf_name": "probe_%s_%s.elf" % (KERNEL_NAME, sha[:10]),
        "contract": TMA_LOOP_CONTRACT,
    }
    if write:
        if out_dir is None:
            out_dir = os.path.join("artifacts", "xmnpu", "p2tmaloop")
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, meta["linux_elf_name"]), "wb") as fh:
            fh.write(elfb)
    return elfb, meta


def _words_to_asm(words: list[int]) -> A.Asm:
    a = A.Asm()
    a.words_raw(words)
    return a


def gen_plan(elf_name: str, count: int = 2) -> str:
    """生成最小 .xkg plan 文本（buf a/c 各 count*512 f32；dispatch=1）."""
    if not (1 <= int(count) <= 4):
        raise TmaLoopError("count must be 1..4 (buffer/window probe); got %r" % (count,))
    count = int(count)
    n = count * DEFAULT_WIDTH * 4
    p1 = "%d,%d,1" % (DEFAULT_WIDTH, count)
    p2 = "%d,%d,1,1" % (DEFAULT_WIDTH, count)
    p3 = "%d,1,1,1" % (TMA_BOX_MAX,)
    lines = [
        "# xmnpu P-L2a tma_loop_v1 probe plan (task-87, local-only / device_verified=false)",
        "# probe=P-L2a kernel=%s count=%d" % (KERNEL_NAME, count),
        "buf a %d zero" % n,
        "buf c %d zero" % n,
        "node n0 %s %s arg=tma:a:3:0:%s:%s:%s arg=tma:c:3:1:%s:%s:%s arg=u64:%d "
        "block=512 dispatch=1 traversal=0 shared=0x20000"
        % (elf_name, KERNEL_NAME, p1, p2, p3, p1, p2, p3, count),
    ]
    return "\n".join(lines) + "\n"


def make_input(count: int = 2, width: int = DEFAULT_WIDTH):
    """确定性 f32 输入 [count, width]（不依赖 numpy 也可测试）."""
    import numpy as np
    rng = np.random.default_rng(20261222)
    return rng.standard_normal((int(count), int(width))).astype(np.float32)


def simulate(x, count: int, stride_bytes: int | None = None):
    """纯 Python/numpy 语义模型（候选机制）：out[r,i] = f32(x[r,i] + 1.0).

    同时检查 A/C 窗口边界（offset 必须落在 8KiB 窗口内；A 起点 0，C 起点 0x2000）。
    """
    import numpy as np
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] != int(count):
        raise TmaLoopError("input shape %r != [count=%d, width]" % (x.shape, count))
    if stride_bytes is None:
        stride_bytes = DEFAULT_WIDTH * 4
    for r in range(int(count)):
        a_off = r * int(stride_bytes)
        c_off = WINDOW_C_BASE + r * int(stride_bytes)
        if a_off < 0 or a_off + DEFAULT_WIDTH * 4 > WINDOW_BYTES:
            raise TmaLoopError("A window overflow at iter %d: off=%d" % (r, a_off))
        if c_off < WINDOW_C_BASE or c_off + DEFAULT_WIDTH * 4 > WINDOW_C_BASE + WINDOW_BYTES:
            raise TmaLoopError("C window overflow at iter %d: off=0x%x" % (r, c_off))
    return (x + np.float32(1.0)).astype(np.float32)


def interpret_elf(elfb: bytes, count: int, x) -> tuple[object, list[str]]:
    """校验 ELF 结构/recipe 并执行 numpy 语义仿真（不触设备）."""
    m = E.MidaElf.parse(elfb)
    if not m.kernels:
        raise TmaLoopError("ELF has no kernels")
    k = m.kernels[0]
    words = [int.from_bytes(k.text[i:i + 8], "little")
             for i in range(0, len(k.text), 8)]
    issues = check_words(words)
    if issues:
        raise TmaLoopError("ELF structure check failed: " + "; ".join(issues))
    y = simulate(x, count)
    return y, words


def check_words(words: list[int]) -> list[str]:
    """严格结构性检查（返回 issue 列表）；供测试/guard 草案共用."""
    def op_of(x: int) -> int:
        return ((x >> 56) << 4) | ((x >> 52) & 0xF)

    def b4_of(x: int) -> int:
        return (x >> 32) & 0xFF

    def disp20(x: int) -> int:
        v = x & 0xFFFFF
        return v - 0x100000 if (v & 0x80000) else v

    issues: list[str] = []
    w = list(words)
    if len(w) < 40:
        return ["kernel too short (%d words)" % len(w)]
    if w[:15] != A.COPY_KERNEL_WORDS[:15]:
        issues.append("prologue words[0:15] != copyKernel verified prologue")
    # early d44 at idx15 (label early_exit)
    if op_of(w[15]) != 0xD44:
        issues.append("word15 is not d44 early branch")
    epi_idx = None
    for i, x in enumerate(w):
        if op_of(x) == 0xD00 and b4_of(x) == 0x21 and (x & 0xFFFFFF) == 0x80F7:
            epi_idx = i
            break
    if epi_idx is None:
        issues.append("missing d00/21 epilogue")
    elif 15 + disp20(w[15]) != epi_idx:
        issues.append("d44 early branch target %d != epilogue %d"
                      % (15 + disp20(w[15]), epi_idx))
    # binding pairs: find c00/50 + c00/20
    binds = []
    for i in range(len(w) - 1):
        op = op_of(w[i])
        b4 = b4_of(w[i])
        if op == 0xC00 and b4 == 0x50:
            op2 = op_of(w[i + 1])
            b42 = b4_of(w[i + 1])
            if op2 == 0xC00 and b42 == 0x20:
                binds.append(((w[i] & 0xFFFFFF), (w[i + 1] & 0xFFFFFF)))
    if binds != [(0x800, 0x20800), (0x802, 0x20802)]:
        issues.append("descriptor bindings != A(slot0)/C(slot2) stock pairs: %r" % (binds,))
    # a00 / a20 occurrences with f32 low
    a00 = [(i, w[i]) for i in range(len(w)) if op_of(w[i]) == 0xA00]
    a20 = [(i, w[i]) for i in range(len(w)) if op_of(w[i]) == 0xA20]
    if len(a00) != 1 or len(a20) != 1:
        issues.append("expected exactly one a00 and one a20 (got %d/%d)" % (len(a00), len(a20)))
    else:
        if (a00[0][1] >> 32) & 0xFF != 0x00 or (a00[0][1] & 0xFFFFFFFF) != 0x04104000:
            issues.append("a00 not f32 A offset v4: %016x" % a00[0][1])
        if (a20[0][1] >> 32) & 0xFF != 0x00 or (a20[0][1] & 0xFFFFFFFF) != 0x04100000:
            issues.append("a20 not f32 C offset v0: %016x" % a20[0][1])
    # load wait d60/01 b5l=4 between a00 and a20
    if a00 and a20:
        middle = w[a00[0][0] + 1:a20[0][0]]
        if not any(op_of(x) == 0xD60
                   and b4_of(x) == 0x01 and ((x >> 40) & 0xF) == 4
                   for x in middle):
            issues.append("missing d60/01 b5l=4 load wait between a00 and a20")
    # TMA body markers: exactly two fixed stock d4c/06 words, bracketing the
    # a00/a20 body and immediately following the trailing SYNC7+SYNC3.
    marker_idx = [i for i, x in enumerate(w) if x == D4C06_WORD]
    if len(marker_idx) != 2:
        issues.append("expected exactly 2 fixed d4c/06 body markers, got %d"
                      % len(marker_idx))
    else:
        if a00 and marker_idx[0] != a00[0][0] - 1:
            issues.append("d4c/06 body-start marker not immediately before a00")
        end_idx = marker_idx[1]
        s3_idx = end_idx - 1
        s7_idx = end_idx - 2
        sync3 = (s3_idx >= 0 and op_of(w[s3_idx]) == 0xD60
                 and b4_of(w[s3_idx]) == 0x02 and ((w[s3_idx] >> 40) & 0xF) == 3)
        sync7 = (s7_idx >= 0 and op_of(w[s7_idx]) == 0xD60
                 and b4_of(w[s7_idx]) == 0x01 and ((w[s7_idx] >> 40) & 0xF) == 7)
        if not (sync7 and sync3):
            issues.append("missing adjacent SYNC7+SYNC3 before body-end marker")
        elif marker_idx[1] != s3_idx + 1:
            issues.append("d4c/06 body-end marker not immediately after SYNC3")
    # forbidden opcodes / markers
    ops = [op_of(x) for x in w]
    for i in range(len(w) - 1):
        op = ops[i]
        if op == 0xF00:
            issues.append("forbidden f00 at idx %d" % i)
        if op == 0xD02 and ((w[i] >> 32) & 0xFF) == 0x06:
            issues.append("forbidden d02/06 (VMEM pointer stream) at idx %d" % i)
    # counted loop tail d02/13 0xc004 + d4c/02 backedge
    if not any(ops[i] == 0xD02 and ((w[i] >> 32) & 0xFF) == 0x13
               and (w[i] & 0xFFFFFF) == 0xC004 for i in range(len(w))):
        issues.append("missing d02/13 0xc004 counter update")
    back_idx = next((i for i, x in enumerate(w)
                     if op_of(x) == 0xD4C and b4_of(x) == 0x02), None)
    if back_idx is None:
        issues.append("missing d4c/02 loop backedge")
    else:
        loop_idx = next((i for i, x in enumerate(w) if op_of(x) == 0xA00), None)
        if loop_idx is None or back_idx + disp20(w[back_idx]) != loop_idx:
            issues.append("d4c/02 backedge target %d != loop %r"
                          % (back_idx + disp20(w[back_idx]), loop_idx))
    # last non-NOP instruction must be d00/21 then EXIT before padding
    nonpad = [x for x in w if x != A.NOP_WORD]
    if not nonpad or nonpad[-1] != A.EXIT_WORD:
        issues.append("kernel must end (non-NOP) with EXIT")
    if len(nonpad) >= 2:
        prev = nonpad[-2]
        if not (op_of(prev) == 0xD00 and b4_of(prev) == 0x21 and (prev & 0xFFFFFF) == 0x80F7):
            issues.append("instruction before EXIT is not d00/21 0x80f7 epilogue")
    return issues


def write_artifacts(out_dir: str = None, count: int = 2) -> dict:
    """写入新目录下的候选 ELF/plan/input/expected/meta（不改已有 p2probes 产物）."""
    if out_dir is None:
        out_dir = os.path.join("artifacts", "xmnpu", "p2tmaloop")
    os.makedirs(out_dir, exist_ok=True)
    elfb, meta = build_elf(write=True, out_dir=out_dir)
    meta["plan"] = "pl2a_tmaloop.xkg"
    meta["count"] = int(count)
    meta["input_file"] = "pl2a_tmaloop.input.bin"
    meta["expected_file"] = "pl2a_tmaloop.expected.bin"
    x = make_input(count=count, width=DEFAULT_WIDTH)
    y = simulate(x, count=count)
    plan = gen_plan(meta["linux_elf_name"], count=count)
    with open(os.path.join(out_dir, meta["plan"]), "w") as fh:
        fh.write(plan)
    with open(os.path.join(out_dir, meta["input_file"]), "wb") as fh:
        fh.write(x.astype("<f4").tobytes())
    with open(os.path.join(out_dir, meta["expected_file"]), "wb") as fh:
        fh.write(y.astype("<f4").tobytes())
    with open(os.path.join(out_dir, "pl2a_tmaloop.meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2, sort_keys=True)
    meta["out_dir"] = out_dir
    return meta


def main(argv=None) -> int:
    import argparse
    p = argparse.ArgumentParser(description="P-L2a tma_loop_v1 offline probe builder")
    p.add_argument("--emit", action="store_true", help="写产物到 artifacts/xmnpu/p2tmaloop")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--count", type=int, default=2)
    args = p.parse_args(argv)
    if args.emit:
        meta = write_artifacts(out_dir=args.out_dir, count=args.count)
        print(json.dumps({k: meta[k] for k in
                          ("probe", "template", "kernel", "sha256", "words",
                           "elf_bytes", "linux_elf_name", "plan", "count")},
                         ensure_ascii=False, sort_keys=True))
    else:
        elfb, meta = build_elf()
        print("kernel=%s words=%d bytes=%d sha256=%s device_verified=%s"
              % (meta["kernel"], meta["words"], meta["elf_bytes"], meta["sha256"],
                 meta["device_verified"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
