#!/usr/bin/env python3
"""xmnpu Tile IR v0：小 IR → xmnpu_asm → .mida ELF 代码生成（kc-elem, task-45）.

目标（P2 内核代码生成第一步）：
  从 Tile IR 生成 xmnpu 汇编并打包 .mida ELF，至少覆盖
    * f32/f16 通用逐点：add / sub / mul / min / max / relu / clamp / neg / abs，
      任意元素数（行宽 W<=512，R=ceil(N/W) 个 block，尾部 padding）；
    * 一维规约：sum / max / min（in-place 旋转重载 fold，W=512，尾部由调用方补
      identity 元素），用于 pooling / global pool / softmax stage1 的基元。
  每个 Tile IR 函数经代码生成 → xmnpu_asm 编码 → .mida ELF，并由
  tools/xmnpu_guard.py 严格校验（新 ELF 需 kc-guard 走 SHA-256 白名单）。

硬件/内核模板（见 notes/xmnpu-isa-tile-smem.md、notes/xmnpu-multiblock.md）：
  * 以 stock DemoAddKernel（112 words）为骨架：words[0:55] 为 prologue/描述符
    设置（含分支 idx12→word50，二者都在插入点之前，保持不动），words[68:112]
    为尾部（含分支 idx72→word96，源/目标同时平移，位移不变；idx54/68 的
    `d4c/06` 为无相对目标块结束控制）。中间 words[55:68] 是 body，可自由生成，
    长度可变（唯一跨 body 的分支是 idx72 且源/目标在后缀内同移）。
  * body 头部固定：word55 `movi_v(v1, dtcode)`（f32=2, f16=1），
    word56 `602/33 r0 low=0x1100`（v0 = ramp = lane*k 的字节偏移）。
  * ABI 同 DemoAdd：sreg=32 vreg=3 dsmem=128KB ctrl=0x2630 mode=0x18,
    .k_info word2=7, .k_arg=[0x0300,0x0302,0x0304,0x0206,0x0207,0x0208]
    （slot0/2/4 = 8B TMA 描述符 A/B/C；slot6/7/8 = u32）。
  * TMA：P1={W,R,1} P2={W,R,1,1} P3={W,1,1,1}，block=512，dispatch=R，
    shared=0x20000，traversal=0；每 block 处理一行（datas 连续，行步长 W*elem）。
  * 数据通道：a00 = TMA-load 一行到 dsmem 并按偏移 vreg gather 到 vreg；
    a20 = 按偏移 vreg scatter vreg 到 dsmem 再 TMA-store 到 GMEM。
    A 窗口基址 0x0（偏移 = ramp），B 窗口 0x2000（偏移 = 0x2000+ramp），
    C 窗口 0x4000（偏移 = 0x4000+ramp）。sync d60/01 b5l=4 在 load 后、
    b5l=7 在 store 后；d60/02 b5l=3 在块尾。

Tile IR v0 表达式（JSON 可序列化）：
  {"op":"const","value":v}
  {"op":"load","tensor":"a"|"b"}
  {"op":"add"|"sub"|"mul"|"min"|"max","a":e1,"b":e2}
  {"op":"relu","a":e}        -> max(e, 0)
  {"op":"clamp","a":e,"lo":lo,"hi":hi} -> min(max(e,lo),hi)
  {"op":"neg","a":e}         -> 0 - e
  {"op":"abs","a":e}         -> max(e, -e)（v0 限制：仅叶子，见下）
  也接受整数字面量（自动转 float）。

  v0 代码生成限制（2 个数据 vreg v1/v2 + 1 个 ramp/偏移 vreg v0，均 4-bit 字段；
  sub-op 等只用真机已验证/待本次真机首验的编码）：
    - 二元运算的右操作数必须是叶子（load/const）；左操作数可以是复合表达式
      （左倾链）；可交换运算会自动交换以把 load b 放到右边（B 只能编码进 v2）。
    - `abs`（以及被取负的 min/max 的右操作数）仅支持叶子。
    - `load b` 作为唯一表达式（直接输出 B）支持（store 走 v2 分支，新编码待验证）。
  超出限制时抛 TileIRError 并给出诊断，而不是静默生成错误代码。

规约（kind="reduce"）：
  * in-place：A 与 C 描述符必须指向同一个 buffer（每 block 行 r 相同）；
    R=ceil(N/512) 个 block，行宽 512；调用方需把尾部 padding 为 identity
    （sum: 0，max: -inf，min: +inf）。块内 fold：对 s=1,2,4,...,256：
      store acc → sync7 → reload 同一行并用非回绕偏移 gather 移位 s 个 lane →
      sync4 → acc = op(acc, shifted)；lane 0 每阶段只依赖合法 lane，最终
      lane 0 = 整行 512 元素的树形归约（平衡二叉树顺序）；其它 lane 内容未定义
      （可能为 garbage）。输出结果位于每行首元素：out[r*512] (r=0..R-1)。
  * 只使用已验证的 a00/a20/sync 编码 + 602/1a int SUB（用于从 v0 派生移位
    偏移）；若真机验证失败见 notes/xmnpu-tileir.md 的备选方案。

Tile IR v1（task-48，逐点增强；默认字段保持 v0 行为不变）：
  * 新字段（均可选）：in_dtype/out_dtype（f32/f16/u8/i8）、compute
    （auto/f32/f16/int）、params（槽位 6/7 的运行时 f32 标量，kernel 参数
    u32 传位型，经 s 槽搬运到 v13/v14）、rows（显式行数，需 n==rows*width）、
    stride_a/stride_b/stride_c（行步长，默认 width；TMA P1/P2[0]=stride，
    P3[0]=width）。
  * 表达式新节点：{"op":"param","slot":6|7}（运行时标量，仅 compute=f32）。
  * compute 语义：f32/f16 与 v0 相同（f16 以 f32 计算后单次舍入；f16 compute
    仅 f16→f16）；int 计算用于 u8/i8（add/sub/mul/neg + u8 的 relu/clamp/
    min/max；i8 min/max 未验证故拒绝）。CVT：f16/u8/i8 load → f32 用 758
    家族（b4=02/08/09），f32 计算 → f16 输出用 744/0c（RNE）。
  * 输入/输出类型可不同（如 f16 输入 f32 计算 f16 输出；u8 输入 f32 计算
    f32 输出；f32 输入 f32 计算 f16 输出）。f32 计算 → u8/i8 输出无已验证
    tile CVT，校验时拒绝（走 stock quant 节点）。
  * v1 使用 3 个描述符（A/B/C 同 v0 的 3 个 TMA arg 槽）与 vreg=16 的 ABI；
    偏移 vreg 变为 v8=A、v9=B、v10=C（字节偏移，窗口 0x0/0x2000/0x4000），
    v0=lane 索引，常量 v13/v14，零 v15；表达式用寄存器池 v3..v7,v11,v12。
    有运行时参数时 body 之前插入 stock bcast 同款 presave（v15=0 后经
    mode=0 的 602/14 把 s6/s7 搬到 v13/v14，再恢复 s6/s7=0）。

命令行：
  python3 tools/xmnpu_tileir.py selftest            # 编码自检（不需要设备）
  python3 tools/xmnpu_tileir.py build --out DIR     # 生成示例 ELF
  python3 tools/xmnpu_tileir.py interp FUNC.json IN.bin OUT.bin
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import xmnpu_asm as A  # noqa: E402
import xmnpu_kernels_tile as KT  # noqa: E402

STOCK_DEMO = KT.STOCK_DEMO_ADD
STOCK_KERNEL = "DemoAddKernel"
PREFIX_LEN = 55
SUFFIX_START = 68
KERNEL_ABI = A.make_abi(32, 3, 128, control_raw=0x2630, mode_raw=0x18)
KERNEL_INFO = A.make_info(7)
KERNEL_ARG = A.make_arg_raw([0x0300, 0x0302, 0x0304, 0x0206, 0x0207, 0x0208])
DEFAULT_OUT_DIR = os.path.join(REPO, "artifacts", "xmnpu", "tileir")
MAX_ROWS = 65535
# task-59 ①：v1 pointwise 允许按逻辑行宽 >512（≤65535）；TO.node_nodes/GC 自动列向
# 分 tile（TMA 尾块 box 截断）。v0 与 reduce 仍限 512。
MAX_WIDTH = 65535

# dtype 表（见 xmnpu_kernels_tile.DTYPES；tile 内 f16/f32）
DT = {
    "f32": dict(r1=2, b4=0x00, b3=4, family=0x602, elem=4, tma_fmt=3,
                lanes=512, npdt=np.float32),
    "f16": dict(r1=1, b4=0x50, b3=2, family=0x600, elem=2, tma_fmt=2,
                lanes=512, npdt=np.float16),
}
# f32/f16 浮点 ALU: (b4, low 额外位)
ALU_OPS = {
    "add": (0x01, 0x000000),
    "sub": (0x01, 0x400000),   # low bit22 = negate srcB -> A-B
    "mul": (0x00, 0x000000),
    "min": (0x02, 0x000000),
    "max": (0x03, 0x000000),
}
# Tile IR v1 数据类型表（a00/a20 字段与 TMA fmt；与 DT 的 f32/f16 一致）
IO_DT = {
    "f32": dict(r1=2, b4=0x00, b3=4, family=0x602, elem=4, tma_fmt=3,
                lanes=512, npdt=np.float32),
    "f16": dict(r1=1, b4=0x50, b3=2, family=0x600, elem=2, tma_fmt=2,
                lanes=512, npdt=np.float16),
    "u8": dict(r1=0, b4=0x30, b3=1, family=0x602, elem=1, tma_fmt=1,
               lanes=512, npdt=np.uint8),
    "i8": dict(r1=0, b4=0x30, b3=1, family=0x602, elem=1, tma_fmt=1,
               lanes=512, npdt=np.int8),
}
# int 计算 ALU（602 家族，b4；与 700/10 mode=0 一致。u8/i8 仅 add/sub/mul；
# u8 额外 min/max 已验证；i8 min/max 未验证故校验拒绝）
INT_ALU = {
    "u8": {"add": 0x14, "sub": 0x1a, "mul": 0x0e, "min": 0x02, "max": 0x03},
    "i8": {"add": 0x14, "sub": 0x1a, "mul": 0x0e},
}
CVT_TO_F32 = {"f16": 0x02, "u8": 0x08, "i8": 0x09}    # 758 b4
CVT_F32_TO_F16 = 0x0C                                 # 744 b4（RNE）
# Tile IR v2（task-56）：f32→s32 RNE（756 b4=0x0c）+ s32 饱和 min/max（602/1d,1f）
CVT_F32_TO_S32 = 0x0C                                 # 756 b4（RNE，Inf→0x7fffffff，NaN→0）
SAT_MIN = 0x1D                                        # 602 min s32（imm 在 vreg）
SAT_MAX = 0x1F                                        # 602 max s32（imm 在 vreg）
# v2（task-56）：f32→u8/i8 用 f32 域 clamp（真机验证配方：notes/xmnpu-isa-quant.md §0）
# 再 756/0c rint → 1B store 低字节（u8 255/0；i8 127/-128）。
OUT_CLAMP_F32 = {"u8": (0.0, 255.0), "i8": (-128.0, 127.0)}
# 运行时按行参数数组（rowparam）：B 窗口 TMA 载入 [R, kW] f32，每 lane 偏移同址广播
ROWPARAM_MAX_W = 512
V1_FIELDS = ("in_dtype", "out_dtype", "compute", "params", "rows",
             "stride_a", "stride_b", "stride_c", "row_tiles")
V1_ABI = A.make_abi(32, 16, 128, control_raw=0x2630, mode_raw=0x18)
COMMUTATIVE = ("add", "mul", "min", "max")
REDUCE_KINDS = ("sum", "max", "min")
REDUCE_ALU = {"sum": "add", "max": "max", "min": "min"}
# reduce v1 (task-56)：f32/f16 任意 in/out/compute 组合 + mean + 紧凑标量输出
REDUCE2_KINDS = ("sum", "max", "min", "mean")
REDUCE2_ALU = {"sum": "add", "max": "max", "min": "min", "mean": "add"}
# int32 运算（602 家族，b4）：add=0x14, sub=0x1a, or=0x31；f32/f16 内核均用 0x602 家族
INT_ADD = 0x14
INT_SUB = 0x1A
INT_OR = 0x31
RAMP_WORD = A.op_(0x602, 0x33, low=0x1100, reg=0)   # stock DemoAdd word 56


class TileIRError(Exception):
    """Tile IR 校验/代码生成错误（带可读诊断）."""


# ---------------------------------------------------------------------------
# 表达式构造器（JSON dict）
# ---------------------------------------------------------------------------
def c(v):
    return {"op": "const", "value": float(v)}


def ld(t):
    if t not in ("a", "b"):
        raise TileIRError("load tensor must be 'a' or 'b', got %r" % (t,))
    return {"op": "load", "tensor": t}


def add(a, b):
    return {"op": "add", "a": a, "b": b}


def sub(a, b):
    return {"op": "sub", "a": a, "b": b}


def mul(a, b):
    return {"op": "mul", "a": a, "b": b}


def min_(a, b):
    return {"op": "min", "a": a, "b": b}


def max_(a, b):
    return {"op": "max", "a": a, "b": b}


def relu(a):
    return {"op": "relu", "a": a}


def clamp(a, lo, hi):
    return {"op": "clamp", "a": a, "lo": float(lo), "hi": float(hi)}


def neg(a):
    return {"op": "neg", "a": a}


def abs_(a):
    return {"op": "abs", "a": a}


def param(slot):
    """v1 运行时标量（核参槽位 6/7，f32 位型由 plan 的 u32 参数给出）."""
    if slot not in (6, 7):
        raise TileIRError("param slot must be 6 or 7, got %r" % (slot,))
    return {"op": "param", "slot": int(slot)}


def rowparam(index):
    """v2 运行时按行参数（f32，param 缓冲行 r 的第 index 个元素，广播到 512 lanes）.

    参数缓冲形状 [R, kW] f32（kW = max(index)+1，连续行跨度 kW），经 B 窗口
    TMA 描述符（gid=1，box=kW）载入；每 lane 读同一 SMEM 地址（0x2000+4*index）。
    仅 compute='f32'，且同一表达式不得 load tensor 'b'（共用 B 窗口）。
    """
    if isinstance(index, bool) or not isinstance(index, int):
        raise TileIRError("rowparam index must be int, got %r" % (index,))
    if not (0 <= index < ROWPARAM_MAX_W):
        raise TileIRError("rowparam index must be 0..%d, got %r" % (ROWPARAM_MAX_W - 1, index))
    return {"op": "rowparam", "index": int(index)}


def _walk_loads(node, acc):
    if isinstance(node, dict):
        if node.get("op") == "load":
            acc.add(node["tensor"])
        for v in node.values():
            if isinstance(v, (dict, list)):
                _walk_loads(v, acc)
    elif isinstance(node, list):
        for v in node:
            _walk_loads(v, acc)


def _walk_params(node, acc):
    if isinstance(node, dict):
        if node.get("op") == "param":
            s = node.get("slot")
            if isinstance(s, int) and not isinstance(s, bool):
                acc.add(s)
        for v in node.values():
            if isinstance(v, (dict, list)):
                _walk_params(v, acc)
    elif isinstance(node, list):
        for v in node:
            _walk_params(v, acc)


def _walk_rowparams(node, acc):
    if isinstance(node, dict):
        if node.get("op") == "rowparam":
            idx = node.get("index")
            if isinstance(idx, int) and not isinstance(idx, bool):
                acc.add(idx)
            else:
                acc.add(-1)
        for v in node.values():
            if isinstance(v, (dict, list)):
                _walk_rowparams(v, acc)
    elif isinstance(node, list):
        for v in node:
            _walk_rowparams(v, acc)


def _validate_expr(node, where="expr"):
    if not isinstance(node, dict) or "op" not in node:
        raise TileIRError("%s: expression node must be a dict with 'op'" % where)
    op = node["op"]
    if op == "const":
        v = node.get("value")
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            raise TileIRError("%s: const value must be a number" % where)
        if not np.isfinite(float(v)):
            raise TileIRError("%s: const value must be finite (got %r)" % (where, v))
        return
    if op == "load":
        if node.get("tensor") not in ("a", "b"):
            raise TileIRError("%s: load tensor must be 'a' or 'b'" % where)
        return
    if op == "relu":
        _validate_expr(node.get("a"), where + ".a")
        return
    if op == "neg" or op == "abs":
        _validate_expr(node.get("a"), where + ".a")
        return
    if op == "clamp":
        for k in ("lo", "hi"):
            if not isinstance(node.get(k), (int, float)) or isinstance(node.get(k), bool):
                raise TileIRError("%s: clamp needs numeric lo/hi" % where)
        if float(node["lo"]) > float(node["hi"]):
            raise TileIRError("%s: clamp lo > hi" % where)
        _validate_expr(node.get("a"), where + ".a")
        return
    if op in ALU_OPS:
        _validate_expr(node.get("a"), where + ".a")
        _validate_expr(node.get("b"), where + ".b")
        return
    raise TileIRError("%s: unknown expr op %r" % (where, op))


def _validate_expr_v1(node, comp, in_dt, out_dt, where="expr"):
    """v1 表达式校验：按 compute 类型约束常量范围/算子集合/CVT 路径."""
    if not isinstance(node, dict) or "op" not in node:
        raise TileIRError("%s: expression node must be a dict with 'op'" % where)
    op = node["op"]
    if op == "const":
        v = node.get("value")
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            raise TileIRError("%s: const value must be a number" % where)
        if not np.isfinite(float(v)):
            raise TileIRError("%s: const value must be finite (got %r)" % (where, v))
        if comp == "int":
            iv = float(v)
            if not iv.is_integer():
                raise TileIRError("%s: int compute const must be integral, got %r" % (where, v))
            if in_dt == "u8" and not (0 <= iv <= 255):
                raise TileIRError("%s: u8 const out of range 0..255: %r" % (where, v))
            if in_dt == "i8" and not (-128 <= iv <= 127):
                raise TileIRError("%s: i8 const out of range -128..127: %r" % (where, v))
        elif comp == "f16":
            if not np.isfinite(np.float16(v)):
                raise TileIRError("%s: const %r overflows f16" % (where, v))
        else:
            if not np.isfinite(np.float32(v)):
                raise TileIRError("%s: const %r overflows f32" % (where, v))
        return
    if op == "load":
        if node.get("tensor") not in ("a", "b"):
            raise TileIRError("%s: load tensor must be 'a' or 'b'" % where)
        return
    if op == "param":
        slot = node.get("slot")
        if isinstance(slot, bool) or not isinstance(slot, int) or slot not in (6, 7):
            raise TileIRError("%s: param slot must be 6 or 7, got %r" % (where, slot))
        if comp != "f32":
            raise TileIRError("%s: runtime param requires compute='f32' (got %r)" % (where, comp))
        return
    if op == "rowparam":
        idx = node.get("index")
        if isinstance(idx, bool) or not isinstance(idx, int) or not (0 <= idx < ROWPARAM_MAX_W):
            raise TileIRError("%s: rowparam index must be int 0..%d, got %r"
                              % (where, ROWPARAM_MAX_W - 1, idx))
        if comp != "f32":
            raise TileIRError("%s: rowparam requires compute='f32' (got %r)" % (where, comp))
        return
    if op == "relu":
        # int compute u8/i8 都支持：u8 用 602/03 max 原生；i8 用
        # 758/09(i8→f32) + 602/03 + 756/0c(f32→s32) 安全链（见 _V1Emitter._i8_minmax）
        _validate_expr_v1(node.get("a"), comp, in_dt, out_dt, where + ".a")
        return
    if op == "neg":
        _validate_expr_v1(node.get("a"), comp, in_dt, out_dt, where + ".a")
        return
    if op == "abs":
        if comp == "int":
            raise TileIRError("%s: abs not supported in int compute (use compute='f32')" % where)
        _validate_expr_v1(node.get("a"), comp, in_dt, out_dt, where + ".a")
        return
    if op == "clamp":
        for k in ("lo", "hi"):
            if not isinstance(node.get(k), (int, float)) or isinstance(node.get(k), bool):
                raise TileIRError("%s: clamp needs numeric lo/hi" % where)
        if float(node["lo"]) > float(node["hi"]):
            raise TileIRError("%s: clamp lo > hi" % where)
        if comp == "int":
            for k in ("lo", "hi"):
                iv = float(node[k])
                if in_dt == "u8":
                    if not iv.is_integer() or not (0 <= iv <= 255):
                        raise TileIRError("%s: clamp %s must be integer 0..255 for u8 compute" % (where, k))
                else:
                    if not iv.is_integer() or not (-128 <= iv <= 127):
                        raise TileIRError("%s: clamp %s must be integer -128..127 for i8 compute" % (where, k))
        _validate_expr_v1(node.get("a"), comp, in_dt, out_dt, where + ".a")
        return
    if op in ALU_OPS:
        if comp == "int":
            if op not in ("add", "sub", "mul", "min", "max"):
                raise TileIRError("%s: %r unsupported in int compute" % (where, op))
        _validate_expr_v1(node.get("a"), comp, in_dt, out_dt, where + ".a")
        _validate_expr_v1(node.get("b"), comp, in_dt, out_dt, where + ".b")
        return
    raise TileIRError("%s: unknown expr op %r" % (where, op))


# ---------------------------------------------------------------------------
# Tile IR 函数
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class TileFunc:
    name: str
    kind: str                      # "pointwise" | "reduce"
    dtype: str                     # "f32" | "f16"（v1 也可 u8/i8）
    n: int                         # 逻辑元素数（1D flat）
    expr: dict | None = None       # kind=pointwise
    reduce_kind: str | None = None  # kind=reduce: "sum"|"max"|"min"
    width: int = 512               # 每行元素数（v1 pointwise <=MAX_WIDTH; v0/reduce 512）
    uses_b: bool = False           # pointwise 是否 load b
    uses_a: bool = True
    notes: str = ""
    # ---- v1 可选字段（全为 None/空 时行为与 v0 完全一致） ----
    in_dtype: str | None = None
    out_dtype: str | None = None
    compute: str | None = None
    params: list | None = None     # 运行时标量槽位（6/7）
    rows: int | None = None        # 显式行数（需 n == rows*width）
    stride_a: int | None = None    # 行步长（元素；默认 width）
    stride_b: int | None = None
    stride_c: int | None = None
    row_tiles: int | None = None   # v2c 尝试已否定：>1 一律拒绝（TMA box 多行重叠，见 validate）

    def to_dict(self):
        return dataclasses.asdict(self)

    @staticmethod
    def from_dict(d):
        names = {f.name for f in dataclasses.fields(TileFunc)}
        return TileFunc(**{k: d[k] for k in d if k in names})

    def validate(self):
        if self.kind not in ("pointwise", "reduce"):
            raise TileIRError("kind must be 'pointwise' or 'reduce', got %r" % (self.kind,))
        if self.dtype not in DT and self.dtype not in IO_DT:
            raise TileIRError("dtype must be one of %s, got %r" % (sorted(set(DT) | set(IO_DT)), self.dtype))
        if not isinstance(self.n, int) or self.n < 1:
            raise TileIRError("n must be positive int")
        if self.kind == "pointwise":
            if self.expr is None:
                raise TileIRError("pointwise func needs expr")
            if not isinstance(self.width, int) or isinstance(self.width, bool):
                raise TileIRError("width must be int, got %r" % (self.width,))
            # task-59 ①：v1 pointwise 支持宽行（列向多 tile 由 TO.node_nodes 展开）；
            # v0 模板与 reduce 仍只支持单 tile 512。
            lim = MAX_WIDTH if is_v1(self) else 512
            if not (1 <= self.width <= lim):
                raise TileIRError("width must be 1..%d, got %r" % (lim, self.width))
            if is_v1(self):
                self._validate_v1()
            else:
                if self.dtype not in DT:
                    raise TileIRError("v0 pointwise dtype must be f32 or f16 (got %r); u8/i8 or mixed dtypes need v1 fields" % (self.dtype,))
                _validate_expr(self.expr)
                loads = set()
                _walk_loads(self.expr, loads)
                self.uses_a = "a" in loads
                self.uses_b = "b" in loads
                if not loads:
                    raise TileIRError("pointwise expr references no input tensor (would be constant-only)")
        else:
            if is_v1(self):
                self._validate_reduce_v1()
            else:
                if self.dtype not in DT:
                    raise TileIRError("reduce dtype must be f32 or f16, got %r" % (self.dtype,))
                if self.reduce_kind not in REDUCE_KINDS:
                    raise TileIRError("reduce_kind must be one of %s" % (list(REDUCE_KINDS),))
                if self.width != 512:
                    raise TileIRError("reduce v0 requires width == 512 (got %r)" % (self.width,))
                self.uses_a = True
                self.uses_b = False
        rows = (self.n + self.width - 1) // self.width
        if rows > MAX_ROWS:
            raise TileIRError("rows=%d exceeds TMA u16 limit %d" % (rows, MAX_ROWS))
        if not self.name or not all(ch.isalnum() or ch == "_" for ch in self.name):
            raise TileIRError("name must be [A-Za-z0-9_]+")
        return self

    def _validate_v1(self):
        if self.kind != "pointwise":
            raise TileIRError("v1 fields only supported for kind='pointwise'")
        for k in ("in_dtype", "out_dtype"):
            v = getattr(self, k)
            if v is not None and v not in IO_DT:
                raise TileIRError("%s must be one of %s, got %r" % (k, list(IO_DT), v))
        in_dt = self.in_dtype or self.dtype
        out_dt = self.out_dtype or self.dtype
        if in_dt not in IO_DT or out_dt not in IO_DT:
            raise TileIRError("v1: unsupported dtype pair %r -> %r" % (in_dt, out_dt))
        used = set()
        _walk_params(self.expr, used)
        rp = set()
        _walk_rowparams(self.expr, rp)
        compute = self.compute
        if compute in (None, "auto"):
            if used or rp:
                compute = "f32"
            elif in_dt == out_dt:
                compute = "int" if in_dt in ("u8", "i8") else in_dt
            elif out_dt in ("f32", "f16"):
                compute = "f32"
            elif out_dt in ("u8", "i8"):
                # v2（task-56）：f32/f16 → u8/i8 输出转换必须 f32 计算
                compute = "f32"
            else:
                raise TileIRError("v1: cannot infer compute dtype for %r -> %r; set compute explicitly" % (in_dt, out_dt))
        if compute not in ("f32", "f16", "int"):
            raise TileIRError("v1: compute must be auto/f32/f16/int, got %r" % (compute,))
        if rp and compute != "f32":
            raise TileIRError("v1: rowparam requires compute='f32' (got %r)" % (compute,))
        if compute == "int":
            if in_dt != out_dt or in_dt not in ("u8", "i8"):
                raise TileIRError("v1: compute='int' requires in_dtype == out_dtype in (u8, i8), got %r -> %r" % (in_dt, out_dt))
            if used:
                raise TileIRError("v1: int compute does not support runtime params")
        elif compute == "f16":
            # v2b：f16 计算可输出 f16（原路）、u8/i8（758/02 f16→f32 + f32 clamp +
            # 756/0c RNE → 1B store）、f32（758/02 直接 4B store）
            if in_dt != "f16" or out_dt not in ("f16", "u8", "i8", "f32"):
                raise TileIRError("v1: compute='f16' requires in_dtype='f16' and out_dtype in f16/u8/i8/f32")
            if used:
                raise TileIRError("v1: f16 compute does not support runtime params")
        else:
            # v2（task-56）：f32 计算 → u8/i8 输出（756/0c f32→s32 + 602/1d/1f 饱和）。
            pass
        declared = set()
        for slot in (self.params or []):
            if isinstance(slot, bool) or not isinstance(slot, int) or slot not in (6, 7):
                raise TileIRError("v1: params slots must be integer 6 or 7, got %r" % (slot,))
            declared.add(slot)
        _validate_expr_v1(self.expr, compute, in_dt, out_dt, "expr")
        self.params = sorted(declared | used) or None
        if self.rows is not None:
            if isinstance(self.rows, bool) or not isinstance(self.rows, int) or self.rows < 1:
                raise TileIRError("v1: rows must be positive int")
            if self.rows > MAX_ROWS:
                raise TileIRError("rows=%d exceeds TMA u16 limit %d" % (self.rows, MAX_ROWS))
            if self.n != self.rows * self.width:
                raise TileIRError("v1: n must equal rows*width when rows is set (n=%d rows=%d width=%d)" % (self.n, self.rows, self.width))
        for k in ("stride_a", "stride_b", "stride_c"):
            sv = getattr(self, k)
            if sv is None:
                continue
            if isinstance(sv, bool) or not isinstance(sv, int) or sv < 1:
                raise TileIRError("v1: %s must be positive int" % k)
            if sv > 65535:
                raise TileIRError("v1: %s=%d exceeds TMA u16 limit" % (k, sv))
            if self.width > sv:
                raise TileIRError("v1: width=%d must be <= %s=%d" % (self.width, k, sv))
        loads = set()
        _walk_loads(self.expr, loads)
        if rp and "b" in loads:
            raise TileIRError("v1: rowparam uses the B TMA window (0x2000); expr cannot also load tensor 'b'")
        if not loads and not used and not rp:
            raise TileIRError("pointwise expr references no input tensor and no runtime param (would be constant-only)")
        self.uses_a = "a" in loads
        self.uses_b = "b" in loads
        # v2c row_tiles（task-59 ①）：真机单次验证（2026-12-21，c29 f32 rows=8 width=32
        # row_tiles=2 dispatch=4）显示 TMA 多行 box 行起点=blockIdx（单位步长）而非
        # blockIdx*rpb：block b 访问行 b..b+rpb-1（窗口行 k 在 k*W*elem），dispatch=4
        # 只写行 0..4，行 5..7 未写（0x55）；即 box rows>1 只会重叠访存，不能做不重叠
        # 多行 tile（与 notes/xmnpu-multiblock.md “p3[1] 必须=1”一致）。故 row_tiles>1
        # 明确拒绝，不再作为特性；多行仍由 dispatch=R（rows≤65535，每 block 一行）+
        # 调用方按行带拆节点实现。保留字段仅为给出清晰诊断（1 等价未给）。
        if self.row_tiles is not None:
            rpb = self.row_tiles
            if isinstance(rpb, bool) or not isinstance(rpb, int) or rpb < 1:
                raise TileIRError("v1: row_tiles must be positive int (got %r)" % (rpb,))
            if rpb == 1:
                self.row_tiles = None
            else:
                raise TileIRError(
                    "v1: row_tiles=%d is not supported: device test (2026-12-21, task-59 "
                    "c29 f32 rows=8 width=32 row_tiles=2 dispatch=4) showed TMA per-block "
                    "tile origin row = blockIdx (unit step), so box rows>1 overlaps rows "
                    "(rows 0..4 written, rows 5..7 untouched); use dispatch=R (one row per "
                    "block, rows<=65535) and split row bands/nodes on the caller side"
                    % (rpb,))
        return self


    def _validate_reduce_v1(self):
        """reduce v1：输入每行 512 元素（stride_a），输出每行 1 元素（stride_c，默认紧凑=1）."""
        if self.row_tiles is not None:
            raise TileIRError("reduce v1: row_tiles is not supported (dispatch=R per row; "
                              "TMA box rows>1 overlaps rows, see v1 validation note)")
        for k in ("in_dtype", "out_dtype"):
            v = getattr(self, k)
            if v is not None and v not in ("f32", "f16"):
                raise TileIRError("reduce %s must be 'f32' or 'f16', got %r" % (k, v))
        in_dt = self.in_dtype or self.dtype
        out_dt = self.out_dtype or self.dtype
        if in_dt not in ("f32", "f16") or out_dt not in ("f32", "f16"):
            raise TileIRError("reduce v1: unsupported dtype pair %r -> %r" % (in_dt, out_dt))
        kind = self.reduce_kind
        if kind not in REDUCE2_KINDS:
            raise TileIRError("reduce v1: reduce_kind must be one of %s" % (list(REDUCE2_KINDS),))
        comp = self.compute
        if comp in (None, "auto"):
            if kind == "mean":
                comp = "f32"
            else:
                comp = in_dt if in_dt == out_dt else "f32"
        if comp not in ("f32", "f16"):
            raise TileIRError("reduce v1: compute must be auto/f32/f16, got %r" % (comp,))
        if comp == "f16" and not (in_dt == out_dt == "f16"):
            raise TileIRError("reduce v1: compute='f16' requires in_dtype = out_dtype = 'f16'")
        if kind == "mean" and comp != "f32":
            raise TileIRError("reduce v1: mean requires compute='f32' (multiplies by f32 param slot 6)")
        if self.width != 512:
            raise TileIRError("reduce v1 requires width == 512 (got %r)" % (self.width,))
        if self.expr is not None:
            raise TileIRError("reduce func must not have expr")
        if self.rows is not None:
            if isinstance(self.rows, bool) or not isinstance(self.rows, int) or self.rows < 1:
                raise TileIRError("reduce v1: rows must be positive int")
            if self.rows > MAX_ROWS:
                raise TileIRError("rows=%d exceeds TMA u16 limit %d" % (self.rows, MAX_ROWS))
            if self.n != self.rows * self.width:
                raise TileIRError("reduce v1: n must equal rows*width (n=%d rows=%d width=%d)" % (self.n, self.rows, self.width))
        rows = self.rows if self.rows is not None else self.n // self.width
        if self.n != rows * 512:
            raise TileIRError("reduce v1: n must be an exact multiple of width=512 (n=%d); pad rows on the caller side" % (self.n,))
        if rows > MAX_ROWS:
            raise TileIRError("rows=%d exceeds TMA u16 limit %d" % (rows, MAX_ROWS))
        if self.stride_b is not None:
            raise TileIRError("reduce v1: stride_b is not used")
        for k in ("stride_a", "stride_c"):
            sv = getattr(self, k)
            if sv is None:
                continue
            if isinstance(sv, bool) or not isinstance(sv, int) or sv < 1:
                raise TileIRError("reduce v1: %s must be positive int" % k)
            if sv > 65535:
                raise TileIRError("reduce v1: %s=%d exceeds TMA u16 limit" % (k, sv))
        sa = self.stride_a if self.stride_a is not None else 512
        if sa < 512:
            raise TileIRError("reduce v1: stride_a=%d must be >= width=512" % sa)
        declared = set()
        for slot in (self.params or []):
            if isinstance(slot, bool) or not isinstance(slot, int) or slot not in (6, 7):
                raise TileIRError("reduce v1: params slots must be integer 6 or 7, got %r" % (slot,))
            declared.add(slot)
        if kind == "mean":
            declared.add(6)
        self.params = sorted(declared) or None
        self.uses_a = True
        self.uses_b = False
        return self


def is_v1(func):
    """v1 字段是否被使用（默认函数仍走 v0 路径，行为/ELF 完全不变）."""
    if any(getattr(func, k) is not None for k in V1_FIELDS):
        return True
    if func.params:
        return True
    rp = set()
    _walk_rowparams(func.expr, rp)
    return bool(rp)


def v1_config(func):
    """v1 函数的完整几何/类型配置（rows/stride/元素字节/缓冲字节数/参数槽）."""
    if not is_v1(func):
        raise TileIRError("%s: not a v1 function" % func.name)
    if func.kind == "reduce":
        return _reduce_v1_config(func)
    in_dt = func.in_dtype or func.dtype
    out_dt = func.out_dtype or func.dtype
    if in_dt not in IO_DT or out_dt not in IO_DT:
        raise TileIRError("v1: unsupported dtype pair %r -> %r" % (in_dt, out_dt))
    comp = func.compute
    if comp in (None, "auto"):
        used = set()
        _walk_params(func.expr, used)
        rp = set()
        _walk_rowparams(func.expr, rp)
        if used or rp:
            comp = "f32"
        elif in_dt == out_dt:
            comp = "int" if in_dt in ("u8", "i8") else in_dt
        else:
            comp = "f32"
    params = sorted(int(p) for p in (func.params or []))
    W = func.width
    R = func.rows if func.rows is not None else (func.n + W - 1) // W
    sa = func.stride_a if func.stride_a is not None else W
    sb = func.stride_b if func.stride_b is not None else W
    sc = func.stride_c if func.stride_c is not None else W
    loads = set()
    _walk_loads(func.expr, loads)
    uses_a = "a" in loads
    uses_b = "b" in loads
    rp = set()
    _walk_rowparams(func.expr, rp)
    uses_rp = bool(rp)
    k_w = (max(rp) + 1) if uses_rp else 0
    ea = IO_DT[in_dt]["elem"]
    ec = IO_DT[out_dt]["elem"]
    return dict(
        in_dt=in_dt, out_dt=out_dt, comp=comp, params=params,
        W=W, R=R, sa=sa, sb=sb, sc=sc, uses_a=uses_a, uses_b=uses_b,
        ea=ea, ec=ec, dispatch=R,
        uses_rowparam=uses_rp, kW=k_w,
        buf_bytes_a=((R - 1) * sa + W) * ea if uses_a else 0,
        buf_bytes_b=((R - 1) * sb + W) * ea if uses_b else 0,
        buf_bytes_c=((R - 1) * sc + W) * ec,
        buf_bytes_p=(R * k_w * 4) if uses_rp else 0,
    )


def _reduce_v1_config(func):
    """reduce v1 配置：输入每行 512 元素（stride_a），输出每行 1 元素（stride_c，默认紧凑=1）."""
    in_dt = func.in_dtype or func.dtype
    out_dt = func.out_dtype or func.dtype
    comp = func.compute
    if comp in (None, "auto"):
        if func.reduce_kind == "mean":
            comp = "f32"
        else:
            comp = in_dt if in_dt == out_dt else "f32"
    W = 512
    R = func.rows if func.rows is not None else func.n // W
    sa = func.stride_a if func.stride_a is not None else W
    sc = func.stride_c if func.stride_c is not None else 1
    params = sorted(int(p) for p in (func.params or []))
    ea = IO_DT[in_dt]["elem"]
    ec = IO_DT[out_dt]["elem"]
    return dict(
        in_dt=in_dt, out_dt=out_dt, comp=comp, params=params,
        W=W, R=R, sa=sa, sb=W, sc=sc, uses_a=True, uses_b=False,
        dispatch=R,
        ea=ea, ec=ec, is_reduce=True, kind=func.reduce_kind,
        uses_rowparam=False, kW=0,
        buf_bytes_a=((R - 1) * sa + W) * ea,
        buf_bytes_b=0,
        buf_bytes_p=0,
        buf_bytes_c=((R - 1) * sc + 1) * ec,
    )


def pointwise(name, dtype, n, expr, width=512, notes="", **kw):
    bad = sorted(set(kw) - set(V1_FIELDS))
    if bad:
        raise TileIRError("pointwise: unknown keyword(s) %s (v1 fields: %s)" % (bad, list(V1_FIELDS)))
    f = TileFunc(name=name, kind="pointwise", dtype=dtype, n=n, expr=expr,
                 width=width, notes=notes, **kw)
    return f.validate()

def reduce_fn(name, dtype, kind, n, notes=""):
    f = TileFunc(name=name, kind="reduce", dtype=dtype, n=n,
                 reduce_kind=kind, width=512, notes=notes)
    return f.validate()


def reduce_v2(name, in_dtype, out_dtype, kind, n, compute=None, rows=None,
              stride_a=None, stride_c=None, params=None, notes=""):
    """reduce v1（task-56）：f32/f16 混合、mean（乘 p6）、2D stride、紧凑标量输出 [R]."""
    f = TileFunc(name=name, kind="reduce", dtype=in_dtype, n=n,
                 reduce_kind=kind, width=512, in_dtype=in_dtype,
                 out_dtype=out_dtype, compute=compute, rows=rows,
                 stride_a=stride_a, stride_c=stride_c,
                 params=list(params) if params else None, notes=notes)
    return f.validate()


# ---------------------------------------------------------------------------
# 模板骨架
# ---------------------------------------------------------------------------
_STOCK_WORDS = None


def stock_words():
    global _STOCK_WORDS
    if _STOCK_WORDS is None:
        data = open(STOCK_DEMO, "rb").read()
        off, size = KT._section_offset(data, ".k_text." + STOCK_KERNEL)
        ws = list(struct.unpack("<%dQ" % (size // 8), data[off:off + size]))
        if len(ws) != 112:
            raise TileIRError("unexpected stock DemoAdd word count %d" % len(ws))
        _STOCK_WORDS = ws
    return _STOCK_WORDS


# ---------------------------------------------------------------------------
# 编码器
# ---------------------------------------------------------------------------
def _f32_bits(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _f16_bits(v):
    return struct.unpack("<H", struct.pack("<e", float(v)))[0]


def const_bits(dtype, v):
    """把常量归一化到 dtype 并返回广播用的 imm32（f16 用低 16 位）."""
    if dtype == "f32":
        f = float(np.float32(v))
        if not np.isfinite(f):
            raise TileIRError("const %r overflows f32" % (v,))
        return _f32_bits(f), f
    f = float(np.float16(v))
    if not np.isfinite(f):
        raise TileIRError("const %r overflows f16" % (v,))
    return _f16_bits(f), f


class _Emitter:
    def __init__(self, dtype):
        self.dtype = dtype
        self.dt = DT[dtype]
        self.b4 = self.dt["b4"]
        self.b3 = self.dt["b3"]
        self.family = self.dt["family"]
        self.w = []
        self._pending_load = False

    # -- 基础发射 --
    def emit(self, word):
        self.w.append(word & 0xFFFFFFFFFFFFFFFF)

    def load_a(self, reg):
        """a00 reg <- desc A；偏移 v0=ramp（T=0）；load 完成由 flush_loads() 统一 sync."""
        low = (self.b3 << 24) | 0x100000
        self.emit(A.word(0xA00, self.b4, low, reg=reg, b5l=0))
        self._pending_load = True

    def load_b(self):
        """B 只能编码进 v2：v2=0x2000+ramp；a00 r2 T=2；返回 v2."""
        self.emit(A.movi_v(2, 0x2000))
        self.emit(A.vec_binary(INT_ADD, reg=2, src_a=0, src_b=2, mode=1))
        low = (self.b3 << 24) | 0x102000
        self.emit(A.word(0xA00, self.b4, low, reg=2, b5l=0))
        self._pending_load = True

    def flush_loads(self):
        """在首次消费已 load 数据（ALU/store）之前发射 sync(1,0,0,4).

        stock DemoAdd 模式：A/B 两条 a00 连续发出（中间夹 offset 计算），
        再用一条 d60/01 b5l=4 同步，之后进入 ALU。"""
        if self._pending_load:
            self.emit(A.sync(0x01, 0, 0, 4))
            self._pending_load = False

    def const(self, reg, value):
        bits, norm = const_bits(self.dtype, value)
        self.emit(A.movi_v(reg, bits))
        return norm

    def alu(self, op, dest, src_a, src_b):
        self.flush_loads()
        b4, extra = ALU_OPS[op]
        if self.family == 0x600:
            w = A.vec_binary_600(b4, reg=dest, src_a=src_a, src_b=src_b, mode=1)
        else:
            w = A.vec_binary(b4, reg=dest, src_a=src_a, src_b=src_b, mode=1)
        self.emit(w | extra)

    def int_bin(self, b4, dest, src_a, src_b):
        self.emit(A.vec_binary(b4, reg=dest, src_a=src_a, src_b=src_b, mode=1))

    def store(self, reg):
        """a20: 把 vreg[reg] 按偏移 v0=ramp|0x4000 写到 desc C."""
        self.flush_loads()
        low = (self.b3 << 24) | 0x100000
        if reg == 1:
            self.emit(A.movi_v(2, 0x4000))
            self.int_bin(INT_OR, dest=0, src_a=0, src_b=2)
        else:
            self.emit(A.movi_v(1, 0x4000))
            self.int_bin(INT_OR, dest=0, src_a=0, src_b=1)
        self.emit(A.word(0xA20, self.b4, low, reg=reg, b5l=0))
        self.emit(A.sync(0x01, 0, 0, 7))
        self.emit(A.sync(0x02, 0, 0, 3))


def _is_leaf(node):
    return node["op"] in ("const", "load")


def _is_load(node, tensor):
    return node.get("op") == "load" and node.get("tensor") == tensor


class _PointwiseEmitter(_Emitter):
    """用 v1(左/累加) + v2(右/叶子) + v0(ramp) 生成逐点表达式."""

    def emit_root(self, node):
        # 直接输出 load b：store 走 v2 分支
        if _is_load(node, "b"):
            self.load_b()
            return 2
        return self.emit_left(node)

    def _emit_leaf_v2(self, node):
        if node["op"] == "const":
            self.const(2, node["value"])
        elif node["op"] == "load":
            if node["tensor"] == "a":
                self.load_a(2)
            else:
                self.load_b()
        else:
            raise TileIRError(
                "right operand of a binary op must be a leaf (const/load), "
                "got %r; Tile IR v0 has only 2 data vregs (v1,v2) - "
                "rewrite the expression left-leaning or split into two kernels" % (node.get("op"),))

    def emit_left(self, node):
        """把 node 求值到 v1（返回 1）."""
        op = node["op"]
        if op == "const":
            self.const(1, node["value"])
            return 1
        if op == "load":
            if node["tensor"] == "a":
                self.load_a(1)
                return 1
            raise TileIRError(
                "load b in left operand position: Tile IR v0 can only load B into v2; "
                "use it as the right operand of a commutative op, or as `B - X` / `X - B`")
        if op in ALU_OPS:
            self._emit_bin(op, node["a"], node["b"])
            return 1
        if op == "neg":
            self._emit_neg_left(node["a"])
            return 1
        if op == "abs":
            x = node["a"]
            if not _is_leaf(x):
                raise TileIRError(
                    "abs() of a compound expression is unsupported in Tile IR v0 "
                    "(needs the value twice); apply abs to a loaded tile/const")
            self._emit_neg_left(x)   # v1 = -x
            self._emit_leaf_v2(x)    # v2 = x
            self.alu("max", 1, 1, 2)
            return 1
        if op == "relu":
            self._emit_clamp_left(node["a"], 0.0, None)
            return 1
        if op == "clamp":
            self._emit_clamp_left(node["a"], float(node["lo"]), float(node["hi"]))
            return 1
        raise TileIRError("internal: unlowered op %r" % (op,))

    def _emit_clamp_left(self, x, lo, hi):
        """v1 = clamp(x, lo, hi)（lo 为 None 表示 -inf，即 relu）."""
        if x.get("op") == "const":
            v, _ = const_bits(self.dtype, x["value"])
            v = float(np.float32(x["value"])) if self.dtype == "f32" else float(np.float16(x["value"]))
            if lo is not None:
                v = max(v, lo)
            v = min(v, hi)
            self.const(1, v)
            return
        if _is_load(x, "b"):
            # max(lo, B) 用 v1=lo, v2=B；再 min(..., hi)
            self.const(1, 0.0 if lo is None else lo)
            self.load_b()
            self.alu("max", 1, 1, 2)
            if hi is not None:
                self.const(2, hi)
                self.alu("min", 1, 1, 2)
            return
        self.emit_left(x)
        self.const(2, 0.0 if lo is None else lo)
        self.alu("max", 1, 1, 2)
        if hi is not None:
            self.const(2, hi)
            self.alu("min", 1, 1, 2)

    def _emit_bin(self, op, a, b):
        """v1 = op(a, b)，要求结果落在 v1；右操作数必须是叶子."""
        if _is_leaf(b):
            if op == "sub" and _is_load(a, "b"):
                # B - b = (-b) + B
                self._emit_neg_left(b)
                self._emit_leaf_v2(a)
                self.alu("add", 1, 1, 2)
                return
            if op in COMMUTATIVE and _is_load(a, "b"):
                # 交换：op(b, B)，b 是叶子
                if _is_load(b, "b"):
                    raise TileIRError("b op b (both operands load b) is unsupported in Tile IR v0")
                self.emit_left(b)
                self._emit_leaf_v2(a)
                self.alu(op, 1, 1, 2)
                return
            self.emit_left(a)
            self._emit_leaf_v2(b)
            self.alu(op, 1, 1, 2)
            return
        # 右操作数是复合表达式
        if _is_load(a, "b"):
            if op in COMMUTATIVE:
                # 交换：op(b, B) -> 左 b 求值到 v1，右 B 到 v2
                self.emit_left(b)
                self._emit_leaf_v2(a)
                self.alu(op, 1, 1, 2)
                return
            # B - X = (-X) + B
            self._emit_neg_left(b)
            self._emit_leaf_v2(a)
            self.alu("add", 1, 1, 2)
            return
        if not _is_leaf(a):
            raise TileIRError(
                "both operands of %r are compound expressions; Tile IR v0 requires "
                "the right operand to be a leaf (const/load) - left-lean the expression "
                "or split into two kernels" % (op,))
        if op == "sub":
            # a - b = (-b) + a
            self._emit_neg_left(b)
            self._emit_leaf_v2(a)
            self.alu("add", 1, 1, 2)
            return
        # 可交换：op(b, a) -> 左 b 到 v1，右叶子 a 到 v2
        self.emit_left(b)
        self._emit_leaf_v2(a)
        self.alu(op, 1, 1, 2)

    def _emit_neg_left(self, node):
        """v1 = -node (node 为任意可支持表达式)."""
        op = node["op"]
        if op == "const":
            self.const(1, -float(node["value"]))
            return
        if op == "load":
            if node["tensor"] == "a":
                self.load_a(2)       # v2 = A
            else:
                self.load_b()        # v2 = B
            self.const(1, 0.0)       # v1 = 0
            self.alu("sub", 1, 1, 2)  # v1 = 0 - v2
            return
        if op == "neg":
            self.emit_left(node["a"])
            return
        if op == "abs":
            if not _is_leaf(node["a"]):
                raise TileIRError("neg(abs(compound)) unsupported in Tile IR v0")
            self.emit_left(node)
            self.const(2, 0.0)
            self.alu("sub", 1, 1, 2)  # -(abs(x))
            return
        if op not in ALU_OPS:
            raise TileIRError("cannot negate op %r" % (op,))
        a, b = node["a"], node["b"]
        if not _is_leaf(b):
            raise TileIRError(
                "negation of %r with a compound right operand is unsupported in Tile IR v0" % (op,))
        if op == "add":
            # -(a+b) = (-a) - b
            self._emit_neg_left(a)
            self._emit_leaf_v2(b)
            self.alu("sub", 1, 1, 2)
            return
        if op == "sub":
            # -(a-b) = (-a) + b
            self._emit_neg_left(a)
            self._emit_leaf_v2(b)
            self.alu("add", 1, 1, 2)
            return
        if op == "mul":
            # -(a*b) = (-a)*b
            self._emit_neg_left(a)
            self._emit_leaf_v2(b)
            self.alu("mul", 1, 1, 2)
            return
        # min/max: -min(a,b)=max(-a,-b)；右操作数必须能直接取负（const 折叠 / load a?）
        if b["op"] == "const":
            self._emit_neg_left(a)
            self.const(2, -float(b["value"]))
            self.alu("max" if op == "min" else "min", 1, 1, 2)
            return
        raise TileIRError(
            "negation of %r with a non-const right operand is unsupported in Tile IR v0" % (op,))


class _ReduceEmitter(_Emitter):
    """in-place 旋转重载 fold：v0=ramp|0x4000 固定作 store 偏移，v1=acc，v2=移位值."""

    def emit_reduce_body(self, kind):
        alu_op = REDUCE_ALU[kind]
        elem = self.dt["elem"]
        lanes = self.dt["lanes"]
        lowT0 = (self.b3 << 24) | 0x100000
        lowT2 = (self.b3 << 24) | 0x102000
        # 初始 acc = 行 r 的 512 个元素（A=desc0 window 0x0000）
        self.load_a(1)
        self.flush_loads()
        # v0 = ramp | 0x4000（C 窗口起始；store 偏移，之后保持不变）
        self.emit(A.movi_v(2, 0x4000))
        self.int_bin(INT_OR, dest=0, src_a=0, src_b=2)
        shift = 1
        while shift < lanes:
            # 1) acc 写回 C 窗口的同一行（a20 写 SMEM window C，0x4000+ramp）
            self.emit(A.word(0xA20, self.b4, lowT0, reg=1, b5l=0))
            self.emit(A.sync(0x01, 0, 0, 7))
            # 2) 移位偏移 v2 = v0 + shift*elem (仍在 C 窗口内)
            self.emit(A.movi_v(2, shift * elem))
            self.int_bin(INT_ADD, dest=2, src_a=0, src_b=2)
            # 3) 从 C 窗口按偏移 v2 gather 移位值到 v2
            #    （a00 读 SMEM 窗口：同窗口的 a20 store 对随后的 a00 可见；
            #     读 A 窗口只会拿到块起始加载的原始行，故必须走 C 窗口）
            self.emit(A.word(0xA00, self.b4, lowT2, reg=2, b5l=0))
            self._pending_load = True
            self.flush_loads()
            # 4) acc = op(acc, shifted)
            self.alu(alu_op, 1, 1, 2)
            shift <<= 1
        # 最终结果写回 C 窗口 → desc C → GMEM 行 r（仅 lane 0 有效）
        self.emit(A.word(0xA20, self.b4, lowT0, reg=1, b5l=0))
        self.emit(A.sync(0x01, 0, 0, 7))
        self.emit(A.sync(0x02, 0, 0, 3))


class _V1Emitter:
    """v1 逐点 emitter：任意表达式树（寄存器池 v3..v7,v11,v12）.

    约定：v0 = lane 索引 i；v8/v9/v10 = A/B/C 字节偏移（窗口 0x0/0x2000/0x4000）；
    v13/v14 = 运行时参数槽 6/7；v15 = 0（presave 用）。二元运算右子式和
    clamp/relu 常量各占 1 个临时寄存器（池 7 个，嵌套深度上限 7）。
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.in_dt = cfg["in_dt"]
        self.out_dt = cfg["out_dt"]
        self.comp = cfg["comp"]
        self.idt = IO_DT[self.in_dt]
        self.odt = IO_DT[self.out_dt]
        self.comp_dt = self.in_dt if self.comp == "int" else self.comp
        self.w = []
        self.pending = []
        self.pool = [3, 4, 5, 6, 7, 11, 12]

    def emit(self, word):
        self.w.append(word & 0xFFFFFFFFFFFFFFFF)

    def _alloc(self):
        if not self.pool:
            raise TileIRError("v1 expression too deep for register pool (v3..v7,v11,v12)")
        return self.pool.pop(0)

    def _free(self, r):
        if r in (1, 2, 8, 9, 10, 13, 14, 15) or r in self.pool:
            return
        self.pool.append(r)
        self.pool.sort()

    # ---- 偏移 vreg ----
    def _scale_i(self, tgt, elem):
        if elem == 1:
            self.emit(A.movi_v(tgt, 0))
            self.emit(A.vec_binary(INT_ADD, reg=tgt, src_a=0, src_b=tgt, mode=1))
        elif elem == 2:
            self.emit(A.vec_binary(INT_ADD, reg=tgt, src_a=0, src_b=0, mode=1))
        elif elem == 4:
            self.emit(A.vec_binary(INT_ADD, reg=tgt, src_a=0, src_b=0, mode=1))
            self.emit(A.vec_binary(INT_ADD, reg=tgt, src_a=tgt, src_b=tgt, mode=1))
        else:
            raise TileIRError("unsupported element size %r" % (elem,))

    def build_offsets(self):
        if self.cfg["uses_a"]:
            self._scale_i(8, self.cfg["ea"])
        if self.cfg["uses_b"]:
            self._scale_i(9, self.cfg["ea"])
            self.emit(A.movi_v(11, 0x2000))
            self.emit(A.vec_binary(INT_ADD, reg=9, src_a=9, src_b=11, mode=1))
        self._scale_i(10, self.cfg["ec"])
        self.emit(A.movi_v(11, 0x4000))
        self.emit(A.vec_binary(INT_ADD, reg=10, src_a=10, src_b=11, mode=1))

    # ---- load / CVT ----
    def _load(self, tensor, dst):
        t = 8 if tensor == "a" else 9
        low = (self.idt["b3"] << 24) | 0x100000 | (t << 12)
        self.emit(A.word(0xA00, self.idt["b4"], low, reg=dst, b5l=0))
        self.pending.append((dst, self.in_dt))

    def flush(self):
        if not self.pending:
            return
        self.emit(A.sync(0x01, 0, 0, 4))
        pend, self.pending = self.pending, []
        did_cvt = False
        for reg, idt in pend:
            if idt == self.comp_dt:
                continue
            if self.comp != "f32":
                raise TileIRError("no verified tile CVT %s->%s" % (idt, self.comp_dt))
            b4 = CVT_TO_F32.get(idt)
            if b4 is None:
                raise TileIRError("no verified tile CVT %s->f32" % idt)
            self.emit(A.word(0x758, b4, 0x0100 | reg, reg=reg))
            did_cvt = True
        if did_cvt:
            self.emit(A.sync(0x01, 0, 0, 1))

    # ---- 常量 / ALU ----
    def _imm(self, value):
        if self.comp in ("f32", "f16"):
            return const_bits(self.comp, value)[0]
        iv = int(round(float(value)))
        if self.in_dt == "u8":
            return iv & 0xFF
        return iv & 0xFF

    def _alu(self, op, dst, src_a, src_b):
        self.flush()
        if self.comp == "f16":
            b4, extra = ALU_OPS[op]
            self.emit(A.vec_binary_600(b4, reg=dst, src_a=src_a, src_b=src_b, mode=1) | extra)
        elif self.comp == "f32":
            b4, extra = ALU_OPS[op]
            self.emit(A.vec_binary(b4, reg=dst, src_a=src_a, src_b=src_b, mode=1) | extra)
        else:
            if self.in_dt == "i8" and op in ("min", "max"):
                # v2b：i8 int min/max/relu/clamp 安全链（602/1d/1f s32 min/max 探针异常，禁用）：
                #   lane 低字节按 s8 → f32（758/09，i8→f32 已验证）→ f32 min/max（602/02/03，
                #   f32 域已验证）→ f32→s32 RNE（756/0c，已验证）→ s32（值域 [-128,127]）。
                # 结果 s32 lane 低字节即正确 i8 值；后续 int ALU/存储按低字节语义一致。
                if src_a != dst:
                    raise TileIRError("i8 min/max expects dst == src_a (got %r, %r)" % (dst, src_a))
                self._i8_minmax(op, dst, src_b)
                return
            self.emit(A.vec_binary(INT_ALU[self.in_dt][op], reg=dst,
                                   src_a=src_a, src_b=src_b, mode=1))

    def _i8_minmax(self, op, dst, other):
        """i8 int min/max/relu/clamp：s8(low byte) → f32 → f32 min/max → s32 RNE."""
        cvt = CVT_TO_F32["i8"]  # 0x09：低字节按有符号 i8 → f32
        self.emit(A.sync())
        self.emit(A.word(0x758, cvt, 0x0100 | dst, reg=dst))
        if other != dst:
            self.emit(A.word(0x758, cvt, 0x0100 | other, reg=other))
        self.emit(A.sync())
        self.emit(A.vec_binary(ALU_OPS[op][0], reg=dst, src_a=dst, src_b=other, mode=1))
        self.emit(A.word(0x756, CVT_F32_TO_S32, 0x0100 | dst, reg=dst))
        self.emit(A.sync()); self.emit(A.nop()); self.emit(A.sync())

    def _const_op(self, dst, op, value):
        self.flush()
        r = self._alloc()
        self.emit(A.movi_v(r, self._imm(value)))
        self._alu(op, dst, dst, r)
        self._free(r)

    def eval_expr(self, node, dst=None):
        op = node["op"]
        if op == "param":
            src = 13 if int(node["slot"]) == 6 else 14
            if dst is None:
                return src
            if dst != src:
                self.emit(A.movi_v(dst, 0))
                self.emit(A.vec_binary(INT_ADD, reg=dst, src_a=src, src_b=dst, mode=1))
            return dst
        if dst is None:
            dst = self._alloc()
        if op == "const":
            self.emit(A.movi_v(dst, self._imm(node["value"])))
        elif op == "rowparam":
            # v2：B 窗口（0x2000）由 TMA 载入 param 行 r 的前 kW 个 f32；全 lane 读同址
            # （T=9 偏移寄存器 v9 = 0x2000 + 4*index），a00 广播到 512 lanes。
            idx = int(node["index"])
            self.flush()
            self.emit(A.movi_v(9, 0x2000 + 4 * idx))
            f32 = IO_DT["f32"]
            low = (f32["b3"] << 24) | 0x100000 | (9 << 12)
            self.emit(A.word(0xA00, f32["b4"], low, reg=dst, b5l=0))
            self.pending.append((dst, "f32"))
        elif op == "load":
            self._load(node["tensor"], dst)
        elif op == "relu":
            self.eval_expr(node["a"], dst)
            self._const_op(dst, "max", 0.0)
        elif op == "clamp":
            self.eval_expr(node["a"], dst)
            self._const_op(dst, "max", float(node["lo"]))
            self._const_op(dst, "min", float(node["hi"]))
        elif op == "neg":
            self.eval_expr(node["a"], dst)
            self.flush()
            r = self._alloc()
            self.emit(A.movi_v(r, 0))
            self._alu("sub", dst, r, dst)
            self._free(r)
        elif op == "abs":
            self.eval_expr(node["a"], dst)
            self.flush()
            r = self._alloc()
            self.emit(A.movi_v(r, 0))
            self._alu("sub", r, r, dst)
            self._alu("max", dst, dst, r)
            self._free(r)
        elif op in ALU_OPS:
            self.eval_expr(node["a"], dst)
            r = self._alloc()
            self.eval_expr(node["b"], r)
            self._alu(op, dst, dst, r)
            self._free(r)
        else:
            raise TileIRError("unknown expr op %r" % (op,))
        return dst


class _ReduceV2Emitter:
    """reduce v1 emitter（task-56）：512-lane 输入行 → 每行 1 个标量输出.

    约定：head 后 v0 = lane 下标 i；v1 = 累加器；v2 = 移位偏移/临时；
    v8 = A 行内字节偏移（i*ea）；v10 = C 窗口字节偏移（0x4000+i*ec_comp）；
    v11 = 临时；v12 = 保存的 lane 下标；v13/v14 = 运行时参数槽 6/7；v15 = 0。
    fold 复用真机验证过的旋转重载序列：a20 写 C 窗口（T=0，偏移在 v0）→
    SYNC7 → a00 T=2（偏移 v2=v10+shift*ec）读同窗口 → SYNC4 → ALU。
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.in_dt = cfg["in_dt"]
        self.out_dt = cfg["out_dt"]
        self.comp = cfg["comp"]
        self.idt = IO_DT[self.in_dt]
        self.odt = IO_DT[self.out_dt]
        self.cdt = IO_DT[self.comp]
        self.kind = cfg["kind"]
        self.w = []

    def emit(self, word):
        self.w.append(word & 0xFFFFFFFFFFFFFFFF)

    def _scale_i(self, tgt, elem):
        if elem == 1:
            self.emit(A.movi_v(tgt, 0))
            self.emit(A.vec_binary(INT_ADD, reg=tgt, src_a=0, src_b=tgt, mode=1))
        elif elem == 2:
            self.emit(A.vec_binary(INT_ADD, reg=tgt, src_a=0, src_b=0, mode=1))
        elif elem == 4:
            self.emit(A.vec_binary(INT_ADD, reg=tgt, src_a=0, src_b=0, mode=1))
            self.emit(A.vec_binary(INT_ADD, reg=tgt, src_a=tgt, src_b=tgt, mode=1))
        else:
            raise TileIRError("unsupported element size %r" % (elem,))

    def _alu(self, op, dst, src_a, src_b):
        b4, extra = ALU_OPS[op]
        if self.comp == "f16":
            self.emit(A.vec_binary_600(b4, reg=dst, src_a=src_a, src_b=src_b, mode=1) | extra)
        else:
            self.emit(A.vec_binary(b4, reg=dst, src_a=src_a, src_b=src_b, mode=1) | extra)

    def _a00(self, reg, dt, t):
        low = (dt["b3"] << 24) | 0x100000 | (t << 12)
        self.emit(A.word(0xA00, dt["b4"], low, reg=reg, b5l=0))

    def _a20(self, reg, dt):
        low = (dt["b3"] << 24) | 0x100000
        self.emit(A.word(0xA20, dt["b4"], low, reg=reg, b5l=0))

    def _set_v0_from(self, src):
        self.emit(A.movi_v(11, 0))
        self.emit(A.vec_binary(INT_ADD, reg=0, src_a=src, src_b=11, mode=1))

    def build(self):
        # head：v0 = lane 下标 i（602/33 ramp 配置用 movi_v(1,0)）
        self.emit(A.movi_v(1, 0))
        self.emit(RAMP_WORD)
        # 保存 lane 下标 i 到 v12：fold 每级把 v0 改写为 C 窗口偏移（v10），
        # 收尾 store 偏移重建时需要原始 lane 下标
        self.emit(A.movi_v(12, 0))
        self.emit(A.vec_binary(INT_ADD, reg=12, src_a=0, src_b=12, mode=1))
        # 输入行 → v1（T=8 偏移 v8=i*ea，A 窗口 0x0000；stride_a 由 TMA 描述符处理）
        self._scale_i(8, self.cfg["ea"])
        self._a00(1, self.idt, 8)
        self.emit(A.sync(0x01, 0, 0, 4))
        if self.in_dt != self.comp:
            b4 = CVT_TO_F32.get(self.in_dt)
            if b4 is None:
                raise TileIRError("no verified tile CVT %s->f32" % self.in_dt)
            self.emit(A.word(0x758, b4, 0x0100 | 1, reg=1))
            self.emit(A.sync(0x01, 0, 0, 1))
        # C 窗口偏移（compute dtype）：v10 = 0x4000 + i*ec_comp
        ec_comp = self.cdt["elem"]
        self._scale_i(10, ec_comp)
        self.emit(A.movi_v(11, 0x4000))
        self.emit(A.vec_binary(INT_ADD, reg=10, src_a=10, src_b=11, mode=1))
        op = REDUCE2_ALU[self.kind]
        shift = 1
        while shift < 512:
            # 1) acc 写 C 窗口（偏移 v0=v10）
            self._set_v0_from(10)
            self._a20(1, self.cdt)
            self.emit(A.sync(0x01, 0, 0, 7))
            # task-56 根因修复：a20 (SMEM store) -> a00 (SMEM reload) 同窗口 RAW 需
            # SYNC7 + SYNC3 双屏障（stock DecodeGRQ a20->a00 / unary 循环边界同形）；
            # 仅 SYNC7 时偶发 reload 读到上一级 C 窗口内容（约 25% 概率，row>0）。
            self.emit(A.sync(0x02, 0, 0, 3))
            # 2) 移位偏移 v2 = v10 + shift*ec_comp，从 C 窗口重载到 v2（a00 T=2）
            self.emit(A.movi_v(2, shift * ec_comp))
            self.emit(A.vec_binary(INT_ADD, reg=2, src_a=10, src_b=2, mode=1))
            self._a00(2, self.cdt, 2)
            self.emit(A.sync(0x01, 0, 0, 4))
            # 3) acc = op(acc, shifted)
            self._alu(op, 1, 1, 2)
            shift <<= 1
        if self.kind == "mean":
            # mean：sum * p6（v13 由 presave 从槽 6 载入的 f32 位型）
            self._alu("mul", 1, 1, 13)
        if self.comp == "f32" and self.out_dt == "f16":
            self.emit(A.word(0x744, CVT_F32_TO_F16, 0x0100 | 1, reg=1))
            self.emit(A.sync(0x01, 0, 0, 1))
        # 收尾：恢复 v0 = lane 下标 i（fold 中 v0 已被改写为 C 窗口偏移），
        # 再算 out 窗口偏移 v0 = 0x4000+i*ec_out；a20 out-dt；
        # SYNC7 + SYNC3 触发 C 描述符 TMA store（box=1 写回 lane0 到 out 行 r）
        self.emit(A.movi_v(11, 0))
        self.emit(A.vec_binary(INT_ADD, reg=0, src_a=12, src_b=11, mode=1))
        self._scale_i(11, self.cfg["ec"])
        self.emit(A.movi_v(2, 0x4000))
        self.emit(A.vec_binary(INT_ADD, reg=0, src_a=11, src_b=2, mode=1))
        self.emit(A.sync())
        self._a20(1, self.odt)
        self.emit(A.sync(0x01, 0, 0, 7))
        self.emit(A.sync(0x02, 0, 0, 3))
        return self.w


def _presave_words(slots):
    """把核参 u32 槽 6/7 搬到 v13/v14（stock bcast 同款 presave；s6/s7 复位为 0）."""
    pre = [A.movi_v(15, 0), A.sync()]
    for slot in slots:
        dst = 13 if slot == 6 else 14
        pre.append(A.vec_binary(INT_ADD, reg=dst, src_a=slot, src_b=15, mode=0))
        pre.append(A.sync())
    pre.append(A.movi_s(6, 0))
    pre.append(A.movi_s(7, 0))
    pre.append(A.sync())
    return pre


def _build_body_v1(func):
    """v1 body 生成：返回 (body_words, cfg).

    单行/block（TMA box 1 行，dispatch=R；row_tiles>1 已被校验拒绝，见 v1 校验注释）。
    """
    cfg = v1_config(func)
    em = _V1Emitter(cfg)
    head = [A.movi_v(1, 0), RAMP_WORD]
    em.build_offsets()
    reg = em.eval_expr(func.expr, dst=1)
    em.flush()
    if em.comp == "f32" and cfg["out_dt"] == "f16":
        em.emit(A.word(0x744, CVT_F32_TO_F16, 0x0100 | reg, reg=reg))
        em.emit(A.sync())
    elif em.comp == "f32" and cfg["out_dt"] in ("u8", "i8"):
        # v2：f32 → u8/i8 输出。配方（notes/xmnpu-isa-quant.md §0，真机验证）：
        # f32 域 clamp[min,max]（602/03 max + 602/02 min，f32 位型常数）→ 756/0c rint
        # → 1B/1B store 低字节（u8: [0,255]；i8: [-128,127] 两补码低字节）。
        lo, hi = OUT_CLAMP_F32[cfg["out_dt"]]
        for aop, bound in (("max", lo), ("min", hi)):
            em.emit(A.movi_v(2, em._imm(bound)))
            em.emit(A.vec_binary(ALU_OPS[aop][0], reg=reg, src_a=reg, src_b=2, mode=1))
        em.emit(A.word(0x756, CVT_F32_TO_S32, 0x0100 | reg, reg=reg))
        em.emit(A.sync()); em.emit(A.nop()); em.emit(A.sync())
    elif em.comp == "f16" and cfg["out_dt"] in ("u8", "i8", "f32"):
        # v2b：f16 计算结果（lanes f16）→ f32（758/02，与 load 路径同款）
        # → （u8/i8：f32 clamp + 756/0c RNE + sync nop sync）/（f32：直接 4B store）
        em.emit(A.word(0x758, CVT_TO_F32["f16"], 0x0100 | reg, reg=reg))
        em.emit(A.sync())
        if cfg["out_dt"] in ("u8", "i8"):
            lo, hi = OUT_CLAMP_F32[cfg["out_dt"]]
            for aop, bound in (("max", lo), ("min", hi)):
                em.emit(A.movi_v(2, const_bits("f32", bound)[0]))
                em.emit(A.vec_binary(ALU_OPS[aop][0], reg=reg, src_a=reg, src_b=2, mode=1))
            em.emit(A.word(0x756, CVT_F32_TO_S32, 0x0100 | reg, reg=reg))
            em.emit(A.sync()); em.emit(A.nop()); em.emit(A.sync())
    # 收尾：A.sync() → 把 C 窗口偏移（v10）拷到 v0 → a20 T=0 store → SYNC7 → SYNC3
    # （a20 用 T=0 + v0 偏移是 stock/dense/bcast/exactconv 全部真机验证过的写法）
    em.emit(A.sync())
    em.emit(A.movi_v(11, 0))
    em.emit(A.vec_binary(INT_ADD, reg=0, src_a=10, src_b=11, mode=1))
    low = (em.odt["b3"] << 24) | 0x100000
    em.emit(A.word(0xA20, em.odt["b4"], low, reg=reg, b5l=0))
    em.emit(A.sync(0x01, 0, 0, 7))
    em.emit(A.sync(0x02, 0, 0, 3))
    return head + em.w, cfg


def _build_body_reduce_v2(func):
    """reduce v1 body 生成：返回 (body_words, cfg)."""
    cfg = v1_config(func)
    em = _ReduceV2Emitter(cfg)
    return em.build(), cfg


def _build_body(func):
    dt = DT[func.dtype]
    em = (_PointwiseEmitter if func.kind == "pointwise" else _ReduceEmitter)(func.dtype)
    head = [A.movi_v(1, dt["r1"]), RAMP_WORD]
    if func.kind == "pointwise":
        reg = em.emit_root(func.expr)
        em.store(reg)
    else:
        em.emit_reduce_body(func.reduce_kind)
    return head + em.w


def kernel_words(func):
    """返回 (words, meta)：按 stock 模板拼接 prefix + 生成 body + suffix."""
    func.validate()
    st = stock_words()
    if is_v1(func):
        if func.kind == "pointwise":
            body, cfg = _build_body_v1(func)
        elif func.kind == "reduce":
            body, cfg = _build_body_reduce_v2(func)
        else:
            raise TileIRError("v1: unsupported kind %r" % (func.kind,))
        pre = _presave_words(cfg["params"]) if cfg["params"] else []
        words = pre + st[:PREFIX_LEN] + body + st[SUFFIX_START:]
        pshift = len(pre)
    else:
        body = _build_body(func)
        pre = []
        words = st[:PREFIX_LEN] + body + st[SUFFIX_START:]
        pshift = 0
    # 结构自检：prefix 分支（idx12→word50）与 suffix 相对分支（idx 72→96）保持不变
    shift = len(words) - len(st)
    assert words[pshift + 12] == st[12], "prefix branch word changed"
    off = PREFIX_LEN + len(body) - SUFFIX_START
    assert words[pshift + 72 + off] == st[72], "suffix branch word changed"
    assert words[pshift + 96 + off] == st[96]
    return words, {"body_words": len(body), "shift": shift, "total_words": len(words),
                   "presave_words": pshift}


def compile_func(func, out_dir=None, module_name=None, write=True):
    """Tile IR 函数 → .mida ELF；返回 metadata dict（含 ELF 路径/sha256/runner 参数串）."""
    func.validate()
    v1 = is_v1(func)
    cfg = v1_config(func) if v1 else None
    words, wmeta = kernel_words(func)
    text = struct.pack("<%dQ" % len(words), *words)
    kdef = A.kernel_def(func.name, text, sreg=32, vreg=16 if v1 else 3, arg=KERNEL_ARG,
                        dsmem=0, abi=V1_ABI if v1 else KERNEL_ABI, info=KERNEL_INFO,
                        control_raw=0x2630, mode_raw=0x18, align=128)
    elfb = A.build_elf([kdef], module_name=module_name or (func.name + ".mida"))
    sha = hashlib.sha256(elfb).hexdigest()
    if v1:
        W, R = cfg["W"], cfg["R"]
        ea, ec = cfg["ea"], cfg["ec"]
        meta = {
            "func": func.to_dict(),
            "kernel": func.name,
            "dtype": func.dtype,
            "kind": func.kind,
            "W": W,
            "R": R,
            "dispatch": cfg["dispatch"],
            "block": 512,
            "shared": 0x20000,
            "traversal": 0,
            "tma_fmt": IO_DT[cfg["out_dt"]]["tma_fmt"],
            "tma_fmt_in": IO_DT[cfg["in_dt"]]["tma_fmt"],
            "tma_fmt_out": IO_DT[cfg["out_dt"]]["tma_fmt"],
            "in_dtype": cfg["in_dt"],
            "out_dtype": cfg["out_dt"],
            "compute": cfg["comp"],
            "params": cfg["params"],
            "uses_a": cfg["uses_a"],
            "uses_b": cfg["uses_b"],
            "stride_a": cfg["sa"],
            "stride_b": cfg["sb"],
            "stride_c": cfg["sc"],
            "elem": ec,
            "element_bytes": ec,
            "elem_in": ea,
            "elem_out": ec,
            "buf_bytes": cfg["buf_bytes_c"],
            "buf_bytes_a": cfg["buf_bytes_a"],
            "buf_bytes_b": cfg["buf_bytes_b"],
            "buf_bytes_c": cfg["buf_bytes_c"],
            "is_reduce": bool(cfg.get("is_reduce")),
            "out_width": 1 if cfg.get("is_reduce") else W,
            "uses_rowparam": bool(cfg.get("uses_rowparam")),
            "kW": int(cfg.get("kW", 0)),
            "buf_bytes_p": int(cfg.get("buf_bytes_p", 0)),
            "stride_p": int(cfg.get("kW", 0)),
            "tma_fmt_p": 3 if cfg.get("uses_rowparam") else 0,
            "words": len(words),
            "body_words": wmeta["body_words"],
            "shift": wmeta["shift"],
            "presave_words": wmeta["presave_words"],
            "sha256": sha,
            "kernel_words_sha256": hashlib.sha256(text).hexdigest(),
            "v1": True,
        }
    else:
        W, R = func.width, (func.n + func.width - 1) // func.width
        meta = {
            "func": func.to_dict(),
            "kernel": func.name,
            "dtype": func.dtype,
            "kind": func.kind,
            "W": W,
            "R": R,
            "dispatch": R,
            "block": 512,
            "shared": 0x20000,
            "traversal": 0,
            "tma_fmt": DT[func.dtype]["tma_fmt"],
            "elem": DT[func.dtype]["elem"],
            "element_bytes": DT[func.dtype]["elem"],
            "buf_bytes": R * W * DT[func.dtype]["elem"],
            "words": len(words),
            "body_words": wmeta["body_words"],
            "shift": wmeta["shift"],
            "presave_words": 0,
            "sha256": sha,
            "kernel_words_sha256": hashlib.sha256(text).hexdigest(),
            "v1": False,
            "params": [],
        }
    if write:
        out_dir = out_dir or DEFAULT_OUT_DIR
        os.makedirs(out_dir, exist_ok=True)
        elf_path = os.path.join(out_dir, func.name + ".elf")
        with open(elf_path, "wb") as f:
            f.write(elfb)
        meta["elf_path"] = elf_path
        meta["elf_sha256"] = sha
    return meta


def param_bits(value):
    """IR 参数值 → u32 位型：f32 数值/整数→float32 位；'0x...' 或 4 字节→原始位."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        if len(raw) != 4:
            raise TileIRError("param bytes must be 4 bytes, got %d" % len(raw))
        return struct.unpack("<I", raw)[0]
    if isinstance(value, str):
        s = value.strip()
        if s.lower().startswith("0x"):
            return int(s, 16) & 0xFFFFFFFF
        return int(np.float32(float(s)).view(np.uint32))
    if isinstance(value, bool):
        raise TileIRError("param value must be number/hex string/4 bytes, got bool")
    return int(np.float32(float(value)).view(np.uint32))


def param_float(value):
    """IR 参数值 → 对应 f32 数值（用于参考解释）."""
    bits = param_bits(value)
    return float(struct.unpack("<f", struct.pack("<I", bits))[0])


def runner_args(meta, in_a="a.bin", in_b="b.bin", out_c="c.bin", buf_bytes=None,
                params=None, in_p="p.bin") -> str:
    """生成 xmnpu_elf_run --kernel ... 参数串（A/B/C 描述符 + 3 个 u32）.

    v2 rowparam 时增加 P 缓冲（[R,kW] f32）占用 desc1（B 窗口 0x2000）。
    """
    f = TileFunc.from_dict(meta["func"])
    if meta.get("v1") or is_v1(f):
        W, R = meta["W"], meta["R"]
        if f.kind == "pointwise" and W > 512:
            raise TileIRError(
                "runner_args: width=%d > 512 is a wide row (column multi-tile); "
                "compile it through xmnpu_tileir_ops.node_nodes / graph-compiler plan" % W)
        fmt_i = meta["tma_fmt_in"]
        fmt_o = meta["tma_fmt_out"]
        sa, sb, sc = meta["stride_a"], meta["stride_b"], meta["stride_c"]
        uses_a, uses_b = meta["uses_a"], meta["uses_b"]
        uses_rp = bool(meta.get("uses_rowparam"))
        ba, bb, bc = meta["buf_bytes_a"], meta["buf_bytes_b"], meta["buf_bytes_c"]
        if buf_bytes is not None:
            bc = buf_bytes
        def geo(stride):
            return ("%d,%d,1" % (stride, R), "%d,%d,1,1" % (stride, R))
        pv = params if params is not None else {}
        if f.kind == "reduce":
            # reduce v1：A 描述符=输入（box=512），C 描述符=输出（box=1，紧凑行 stride_c）
            parts = ["--kernel %s" % meta["kernel"],
                     "--buf A:%d:zero" % ba, "--in-file A:%s" % in_a,
                     "--buf C:%d:out" % bc, "--out-file C:%s" % out_c]
            p1a, p2a = geo(sa)
            p1c, p2c = geo(sc)
            p3a = "%d,1,1,1" % W
            p3c = "1,1,1,1"
            for gid, (bname, fmt, p1x, p2x, p3x) in enumerate((
                    ("A", fmt_i, p1a, p2a, p3a),
                    ("A", fmt_i, p1a, p2a, p3a),
                    ("C", fmt_o, p1c, p2c, p3c))):
                parts.append("--arg tma:%s:%d:%d:%s:%s:%s" % (bname, fmt, gid, p1x, p2x, p3x))
            if f.reduce_kind == "mean" and 6 not in pv and "6" not in pv:
                raise TileIRError("reduce mean requires runtime param slot 6 (1/denominator)")
            for slot in (6, 7, 8):
                if slot in (6, 7):
                    bits = param_bits(pv.get(slot, pv.get(str(slot), 0.0)))
                else:
                    bits = 0
                parts.append("--arg u32:%d" % bits)
            parts.append("--shared 0x20000 --dispatch %d --block 512 --traversal 0" % R)
            return " ".join(parts)
        parts = ["--kernel %s" % meta["kernel"]]
        if uses_a:
            parts.append("--buf A:%d:zero" % ba)
            parts.append("--in-file A:%s" % in_a)
        if uses_b:
            parts.append("--buf B:%d:zero" % bb)
            parts.append("--in-file B:%s" % in_b)
        if uses_rp:
            parts.append("--buf P:%d:zero" % int(meta.get("buf_bytes_p", 0)))
            parts.append("--in-file P:%s" % in_p)
        parts.append("--buf C:%d:out" % bc)
        parts.append("--out-file C:%s" % out_c)

        p3 = "%d,1,1,1" % W
        p1a, p2a = geo(sa)
        p1b, p2b = geo(sb)
        p1c, p2c = geo(sc)
        if uses_rp:
            kw = int(meta["kW"])
            p1p, p2p = "%d,%d,1" % (kw, R), "%d,%d,1,1" % (kw, R)
            p3p = "%d,1,1,1" % kw
            d0 = ("A", fmt_i, p1a, p2a, p3) if uses_a else ("P", 3, p1p, p2p, p3p)
            d1 = ("P", 3, p1p, p2p, p3p)
            d2 = ("C", fmt_o, p1c, p2c, p3)
        else:
            if uses_a:
                d0 = ("A", fmt_i, p1a, p2a, p3)
            elif uses_b:
                d0 = ("B", fmt_i, p1b, p2b, p3)
            else:
                d0 = ("C", fmt_o, p1c, p2c, p3)
            if uses_b:
                d1 = ("B", fmt_i, p1b, p2b, p3)
            elif uses_a:
                d1 = ("A", fmt_i, p1a, p2a, p3)
            else:
                d1 = ("C", fmt_o, p1c, p2c, p3)
            d2 = ("C", fmt_o, p1c, p2c, p3)
        for gid, (bname, fmt, p1x, p2x, p3x) in enumerate((d0, d1, d2)):
            parts.append("--arg tma:%s:%d:%d:%s:%s:%s" % (bname, fmt, gid, p1x, p2x, p3x))
        for slot in (6, 7, 8):
            if slot in (6, 7):
                bits = param_bits(pv.get(slot, pv.get(str(slot), 0.0)))
            else:
                bits = 0
            parts.append("--arg u32:%d" % bits)
        parts.append("--shared 0x20000 --dispatch %d --block 512 --traversal 0" % R)
        return " ".join(parts)
    W, R = meta["W"], meta["R"]
    n = buf_bytes or meta["buf_bytes"]
    fmt = meta["tma_fmt"]
    p1 = "%d,%d,1" % (W, R)
    p2 = "%d,%d,1,1" % (W, R)
    p3 = "%d,1,1,1" % W
    n_in_a = R * W * meta["elem"]
    if f.kind == "reduce":
        # in-place：A/B/C 三个描述符都指向同一 buffer X
        a = ("--kernel %s --buf X:%d:in --in-file X:%s "
             "--arg tma:X:%d:0:%s:%s:%s --arg tma:X:%d:1:%s:%s:%s --arg tma:X:%d:2:%s:%s:%s "
             "--arg u32:0 --arg u32:0 --arg u32:0 "
             "--shared 0x20000 --dispatch %d --block 512 --traversal 0 --out-file X:%s"
             % (meta["kernel"], n, in_a, fmt, p1, p2, p3, fmt, p1, p2, p3,
                fmt, p1, p2, p3, R, out_c))
        return a
    a = ("--kernel %s --buf A:%d:zero --buf B:%d:zero --buf C:%d:out "
         "--in-file A:%s " % (meta["kernel"], n, n, n, in_a))
    if f.uses_b:
        a += "--in-file B:%s " % in_b
    a += ("--arg tma:A:%d:0:%s:%s:%s --arg tma:B:%d:1:%s:%s:%s --arg tma:C:%d:2:%s:%s:%s "
          "--arg u32:0 --arg u32:0 --arg u32:0 "
          "--shared 0x20000 --dispatch %d --block 512 --traversal 0 --out-file C:%s"
          % (fmt, p1, p2, p3, fmt, p1, p2, p3, fmt, p1, p2, p3, R, out_c))
    return a


# ---------------------------------------------------------------------------
# 参考解释器（numpy）
# ---------------------------------------------------------------------------
def _fbin(op, a, b, dtype):
    if dtype == "f32":
        a32 = np.asarray(a, dtype=np.float32)
        b32 = np.asarray(b, dtype=np.float32)
        if op == "add":
            r = a32 + b32
        elif op == "sub":
            r = a32 - b32
        elif op == "mul":
            r = a32 * b32
        elif op == "min":
            r = np.minimum(a32, b32)
        elif op == "max":
            r = np.maximum(a32, b32)
        else:
            raise TileIRError("bad op %r" % (op,))
        return np.asarray(r, dtype=np.float32)
    a32 = np.asarray(a, dtype=np.float32)
    b32 = np.asarray(b, dtype=np.float32)
    if op == "add":
        r = a32 + b32
    elif op == "sub":
        r = a32 - b32
    elif op == "mul":
        r = a32 * b32
    elif op == "min":
        r = np.minimum(a32, b32)
    elif op == "max":
        r = np.maximum(a32, b32)
    else:
        raise TileIRError("bad op %r" % (op,))
    return np.asarray(r, dtype=np.float16)


def _eval_expr(node, env, dtype):
    """按 dtype 参考语义求值表达式（f16 以 f32 计算后单次舍入到 f16）."""
    npdt = DT[dtype]["npdt"]
    op = node["op"]
    if op == "const":
        bits, norm = const_bits(dtype, node["value"])
        return npdt(norm)
    if op == "load":
        return env[node["tensor"]]
    if op == "relu":
        x = _eval_expr(node["a"], env, dtype)
        return _fbin("max", x, npdt(0.0), dtype)
    if op == "clamp":
        x = _eval_expr(node["a"], env, dtype)
        return _fbin("min", _fbin("max", x, const_bits(dtype, node["lo"])[1], dtype),
                     const_bits(dtype, node["hi"])[1], dtype)
    if op == "neg":
        x = _eval_expr(node["a"], env, dtype)
        return _fbin("sub", npdt(0.0), x, dtype)
    if op == "abs":
        x = _eval_expr(node["a"], env, dtype)
        return _fbin("max", x, _fbin("sub", npdt(0.0), x, dtype), dtype)
    if op in ALU_OPS:
        a = _eval_expr(node["a"], env, dtype)
        b = _eval_expr(node["b"], env, dtype)
        return _fbin(op, a, b, dtype)
    raise TileIRError("unknown expr op %r" % (op,))


def _to_array(dtype, data, n=None):
    npdt = DT[dtype]["npdt"]
    elem = DT[dtype]["elem"]
    if isinstance(data, np.ndarray):
        arr = np.asarray(data, dtype=npdt).reshape(-1)
    elif isinstance(data, (bytes, bytearray, memoryview)):
        raw = bytes(data)
        if len(raw) % elem:
            raise TileIRError("input buffer length %d not multiple of elem %d" % (len(raw), elem))
        arr = np.frombuffer(raw, dtype=npdt).copy()
    else:
        raise TileIRError("input must be bytes or numpy array")
    if n is not None:
        if len(arr) < n:
            arr = np.concatenate([arr, np.zeros(n - len(arr), dtype=npdt)])
        elif len(arr) > n:
            arr = arr[:n]
    return arr


def _to_array_dt(dtype, data, n=None):
    """v1 输入转 in_dtype 扁平数组（支持 bytes/内存视图/ndarray）."""
    npdt = IO_DT[dtype]["npdt"]
    elem = IO_DT[dtype]["elem"]
    if isinstance(data, np.ndarray):
        arr = np.ascontiguousarray(data)
        if arr.dtype != npdt:
            if arr.dtype == np.uint8 and npdt != np.uint8:
                arr = np.frombuffer(arr.tobytes(), dtype=npdt).copy()
            else:
                arr = arr.astype(npdt)
        arr = arr.reshape(-1)
    elif isinstance(data, (bytes, bytearray, memoryview)):
        raw = bytes(data)
        if len(raw) % elem:
            raise TileIRError("input buffer length %d not multiple of elem %d" % (len(raw), elem))
        arr = np.frombuffer(raw, dtype=npdt).copy()
    else:
        raise TileIRError("input must be bytes or numpy array")
    if n is not None:
        if len(arr) < n:
            arr = np.concatenate([arr, np.zeros(n - len(arr), dtype=npdt)])
        elif len(arr) > n:
            arr = arr[:n]
    return arr


def _v1_wrap(x, in_dt):
    """int compute 参考语义：602 int ALU 为 32 位 lane（不逐 op 截 8 位）；
    存储 u8/i8 时只取低 8 位（a20 1B 宽度截断）."""
    x = np.asarray(x, dtype=np.int64) & 0xFFFFFFFF
    if in_dt == "u8":
        return x
    return np.where(x >= 0x80000000, x - 0x100000000, x)


def _r16(x):
    return np.asarray(x, dtype=np.float32).astype(np.float16).astype(np.float32)


def _v1_in_val(v, in_dt, comp):
    a = np.asarray(v)
    if comp == "int":
        if in_dt == "u8":
            return a.astype(np.int64) & 0xFF
        return a.astype(np.int64)
    return a.astype(np.float32)


def _v1_const_val(value, comp, in_dt):
    if comp == "int":
        iv = int(round(float(value)))
        return _v1_wrap(iv, in_dt) if in_dt == "u8" else np.int64(iv)
    if comp == "f16":
        return np.float32(np.float16(float(value)))
    return np.float32(const_bits("f32", value)[1])


def _s8_low(x):
    """i8 int 语义：取 s32 lane 低字节按有符号 i8 解释（对应 758/09 i8→f32）."""
    b = np.asarray(x, dtype=np.int64) & 0xFF
    return np.where(b >= 128, b - 256, b)


def _v1_bin(op, a, b, comp, in_dt):
    if comp == "int":
        if in_dt == "i8" and op in ("min", "max"):
            # v2b：i8 min/max 走 758/09(i8→f32) → f32 min/max → 756/0c；操作数按低字节 s8 解释
            a = _s8_low(a)
            b = _s8_low(b)
        if op == "add":
            r = a + b
        elif op == "sub":
            r = a - b
        elif op == "mul":
            r = a * b
        elif op == "min":
            r = np.minimum(a, b)
        elif op == "max":
            r = np.maximum(a, b)
        else:
            raise TileIRError("bad op %r" % (op,))
        return _v1_wrap(r, in_dt)
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if op == "add":
        r = a + b
    elif op == "sub":
        r = a - b
    elif op == "mul":
        r = a * b
    elif op == "min":
        r = np.minimum(a, b)
    elif op == "max":
        r = np.maximum(a, b)
    else:
        raise TileIRError("bad op %r" % (op,))
    r = np.asarray(r, dtype=np.float32)
    if comp == "f16":
        r = _r16(r)
    return r


def _v1_eval(node, env, cfg, values):
    comp = cfg["comp"]
    in_dt = cfg["in_dt"]
    out_dt = cfg["out_dt"]
    op = node["op"]
    if op == "const":
        return _v1_const_val(node["value"], comp, in_dt)
    if op == "load":
        return env[node["tensor"]]
    if op == "param":
        slot = int(node["slot"])
        if comp != "f32":
            raise TileIRError("param requires f32 compute")
        return np.float32(param_float(values.get(slot, values.get(str(slot), 0.0))))
    if op == "rowparam":
        if comp != "f32":
            raise TileIRError("rowparam requires f32 compute")
        rp = env.get("rp")
        if rp is None:
            raise TileIRError("rowparam needs runtime param buffer (inputs['param'])")
        idx = int(node["index"])
        return rp[:, idx].astype(np.float32)[:, None]
    if op == "relu":
        x = _v1_eval(node["a"], env, cfg, values)
        zero = np.int64(0) if comp == "int" else np.float32(0.0)
        if comp == "int":
            if in_dt == "i8":
                x = _s8_low(x)
            return np.maximum(x, zero)
        if comp == "f16":
            return _r16(np.maximum(x, zero))
        return np.maximum(x, zero)
    if op == "clamp":
        x = _v1_eval(node["a"], env, cfg, values)
        lo = _v1_const_val(node["lo"], comp, in_dt)
        hi = _v1_const_val(node["hi"], comp, in_dt)
        if comp == "int":
            if in_dt == "i8":
                x = _s8_low(x)
            return np.clip(x, np.int64(lo), np.int64(hi))
        r = np.minimum(np.maximum(x, lo), hi)
        return _r16(r) if comp == "f16" else np.asarray(r, dtype=np.float32)
    if op == "neg":
        x = _v1_eval(node["a"], env, cfg, values)
        if comp == "int":
            return _v1_wrap(-x, in_dt)
        r = np.float32(0.0) - x
        return _r16(r) if comp == "f16" else np.asarray(r, dtype=np.float32)
    if op == "abs":
        x = _v1_eval(node["a"], env, cfg, values)
        r = np.maximum(x, np.float32(0.0) - x)
        return _r16(r) if comp == "f16" else np.asarray(r, dtype=np.float32)
    if op in ALU_OPS:
        a = _v1_eval(node["a"], env, cfg, values)
        b = _v1_eval(node["b"], env, cfg, values)
        return _v1_bin(op, a, b, comp, in_dt)
    raise TileIRError("unknown expr op %r" % (op,))


def _rows_from_flat(arr, R, W, stride, pad_val=0):
    """从扁平数组按行步长 stride 抽 R 行、每行 W 元素（不足补 pad_val）."""
    need = (R - 1) * stride + W
    if len(arr) < need:
        arr = np.concatenate([arr, np.full(need - len(arr), pad_val, dtype=arr.dtype)])
    if stride == W:
        return arr[:R * W].reshape(R, W).copy()
    idx = (np.arange(R, dtype=np.int64)[:, None] * stride
           + np.arange(W, dtype=np.int64)[None, :])
    return arr[idx].copy()


def _v1_convert_out(res, cfg):
    out_dt = cfg["out_dt"]
    comp = cfg["comp"]
    if comp == "int":
        x = np.asarray(res, dtype=np.int64) & 0xFF
        if out_dt == "u8":
            return x.astype(np.uint8)
        return np.where(x >= 128, x - 256, x).astype(np.int8)
    if comp in ("f32", "f16") and out_dt in ("u8", "i8"):
        # v2/v2b：f32（或已按 f16 舍入的 f32）→ s32 RNE（NaN→0，±Inf/超界→s32 饱和）
        # → clamp 到 u8/i8
        x = np.asarray(res, dtype=np.float32)
        r = np.rint(x)  # RNE
        r = np.where(np.isnan(x), np.float32(0.0), r)
        r = np.where(np.isposinf(r), np.float32(2147483647.0), r)
        r = np.where(np.isneginf(r), np.float32(-2147483648.0), r)
        r = np.clip(r, np.float32(-2147483648.0), np.float32(2147483520.0))
        v = r.astype(np.int64)
        if out_dt == "u8":
            return np.clip(v, 0, 255).astype(np.uint8)
        return np.clip(v, -128, 127).astype(np.int8)
    if out_dt == "f16":
        return np.asarray(res, dtype=np.float32).astype(np.float16)
    return np.asarray(res, dtype=np.float32)


def interpret_rows(func, inputs, params=None):
    """v1 pointwise 参考解释：返回 (R, W) ndarray（out_dtype）."""
    func.validate()
    if not (func.kind == "pointwise" and is_v1(func)):
        raise TileIRError("interpret_rows is for v1 pointwise functions")
    cfg = v1_config(func)
    R, W, in_dt = cfg["R"], cfg["W"], cfg["in_dt"]
    env = {}
    in_npdt = IO_DT[in_dt]["npdt"]
    if cfg["uses_a"]:
        need = (R - 1) * cfg["sa"] + W
        arr = _to_array_dt(in_dt, inputs.get("a", b"")).reshape(-1)
        env["a"] = _v1_in_val(_rows_from_flat(arr, R, W, cfg["sa"],
                                             pad_val=in_npdt(0)).reshape(-1), in_dt, cfg["comp"]).reshape(R, W)
    if cfg["uses_b"]:
        need = (R - 1) * cfg["sb"] + W
        arr = _to_array_dt(in_dt, inputs.get("b", b"")).reshape(-1)
        env["b"] = _v1_in_val(_rows_from_flat(arr, R, W, cfg["sb"],
                                             pad_val=in_npdt(0)).reshape(-1), in_dt, cfg["comp"]).reshape(R, W)
    if cfg["params"] and not params:
        raise TileIRError("function %s needs runtime params slots %s (got none)" % (func.name, cfg["params"]))
    if cfg.get("uses_rowparam"):
        kw = cfg["kW"]
        need_p = R * kw * 4
        raw_p = inputs.get("param")
        if raw_p is None:
            raise TileIRError("function %s uses rowparam; needs inputs['param'] ([%d,%d] f32)"
                              % (func.name, R, kw))
        pv = _to_array_dt("f32", raw_p).reshape(-1)
        if len(pv) < R * kw:
            pv = np.concatenate([pv, np.zeros(R * kw - len(pv), dtype=np.float32)])
        env["rp"] = pv[:R * kw].reshape(R, kw).astype(np.float32)
    res = _v1_eval(func.expr, env, cfg, params or {})
    if res.ndim == 0:
        res = np.full((R, W), res, dtype=res.dtype)
    elif res.shape != (R, W):
        res = np.broadcast_to(res, (R, W))
    return _v1_convert_out(res, cfg).reshape(R, W)


def interpret_buffer(func, inputs, params=None, fill=0x55, size=None):
    """v1 pointwise → 完整输出缓冲（uint8，行按 stride_c 写入，其余填 fill）."""
    rows = interpret_rows(func, inputs, params)
    cfg = v1_config(func)
    R, W, sc = cfg["R"], cfg["W"], cfg["sc"]
    nbytes = cfg["buf_bytes_c"] if size is None else size
    buf = np.full(nbytes, fill & 0xFF, dtype=np.uint8)
    rb = W * cfg["ec"]
    row_bytes = np.ascontiguousarray(rows).tobytes()
    for r in range(R):
        off = r * sc * cfg["ec"]
        buf[off:off + rb] = np.frombuffer(row_bytes[r * rb:(r + 1) * rb], dtype=np.uint8)
    return buf


def interpret_reduce_rows(func, inputs, params=None):
    """reduce v1 参考解释：返回 (R,) ndarray（out_dtype；每行 1 个标量）.

    输入：inputs["a"]（或 "x"）为 in_dtype 原始字节，按 stride_a 抽 R 行 × 512
    元素（不足补恒等值：sum/mean 补 0，max 补 -inf，min 补 +inf）。fold 顺序与
    内核一致：平衡二叉树 shift=1,2,4,...,256（每一步按 compute dtype 舍入）。
    mean：折叠后用 f32 乘 param slot 6（1/denominator）。
    """
    func.validate()
    if not (func.kind == "reduce" and is_v1(func)):
        raise TileIRError("interpret_reduce_rows is for reduce v1 functions")
    cfg = v1_config(func)
    R, W, in_dt, out_dt, comp = cfg["R"], cfg["W"], cfg["in_dt"], cfg["out_dt"], cfg["comp"]
    kind = cfg["kind"]
    in_npdt = IO_DT[in_dt]["npdt"]
    ident = {"sum": 0.0, "mean": 0.0, "max": float("-inf"), "min": float("inf")}[kind]
    arr = _to_array_dt(in_dt, inputs.get("a", inputs.get("x", b""))).reshape(-1)
    need = (R - 1) * cfg["sa"] + W
    if len(arr) < need:
        arr = np.concatenate([arr, np.full(need - len(arr), in_npdt(ident), dtype=in_npdt)])
    rows = _rows_from_flat(arr[:need], R, W, cfg["sa"]).astype(np.float32)
    if comp == "f16":
        rows = rows.astype(np.float16).astype(np.float32)
    if kind in ("sum", "mean"):
        a = rows
        while a.shape[1] > 1:
            a = _fbin("add", a[:, 0::2], a[:, 1::2], comp)
        vals = a.reshape(R).astype(np.float32)
    elif kind == "max":
        vals = np.max(rows, axis=1).astype(np.float32)
    else:
        vals = np.min(rows, axis=1).astype(np.float32)
    if kind == "mean":
        if not params or (6 not in params and "6" not in params):
            raise TileIRError("reduce mean requires runtime param slot 6 (got none)")
        p6 = np.float32(param_float(params.get(6, params.get("6", 0.0))))
        vals = np.asarray(vals * p6, dtype=np.float32)
    if out_dt == "f16":
        return vals.astype(np.float16)
    return vals.astype(np.float32)


def interpret_reduce_buffer(func, inputs, params=None, fill=0x55, size=None):
    """reduce v1 → 完整输出缓冲（uint8）：行 r 的标量写在 r*stride_c 个元素处，其余 fill."""
    rows = interpret_reduce_rows(func, inputs, params)
    cfg = v1_config(func)
    R, sc, ec = cfg["R"], cfg["sc"], cfg["ec"]
    need = ((R - 1) * sc + 1) * ec
    nbytes = need if size is None else size
    buf = np.full(nbytes, fill & 0xFF, dtype=np.uint8)
    rb = rows.astype(IO_DT[cfg["out_dt"]]["npdt"]).tobytes()
    for r in range(R):
        off = r * sc * ec
        buf[off:off + ec] = np.frombuffer(rb[r * ec:(r + 1) * ec], dtype=np.uint8)
    return buf


def interpret_func(func, inputs):
    """参考解释器：返回 {"out": ndarray, ...}.

    pointwise: {"out": 1D ndarray 长度 n}（输入不足 n 补 0）。
    reduce:    {"out": 1D ndarray 长度 R*W，仅 out[r*W] 为有效归约值（其余 0）,
                "valid_positions": [r*W ...]}。
    """
    func.validate()
    if func.kind == "pointwise" and is_v1(func):
        params = inputs.get("params") if isinstance(inputs, dict) else None
        rows = interpret_rows(func, inputs, params)
        return {"out": np.ascontiguousarray(rows).reshape(-1)[:func.n]}
    if func.kind == "reduce" and is_v1(func):
        params = inputs.get("params") if isinstance(inputs, dict) else None
        vals = interpret_reduce_rows(func, inputs, params)
        return {"out": vals, "R": v1_config(func)["R"]}
    npdt = DT[func.dtype]["npdt"]
    if func.kind == "pointwise":
        n = func.n
        env = {}
        if func.uses_a:
            env["a"] = _to_array(func.dtype, inputs.get("a", b""), n)
        if func.uses_b:
            env["b"] = _to_array(func.dtype, inputs.get("b", b""), n)
        res = _eval_expr(func.expr, env, func.dtype)
        out = np.asarray(res, dtype=npdt).reshape(-1)
        if out.shape[0] != n:
            out = np.broadcast_to(out, (n,)).astype(npdt)
        return {"out": out}
    # reduce：树形归约（与内核 fold 顺序一致：平衡二叉树）
    W = 512
    R = (func.n + W - 1) // W
    x = _to_array(func.dtype, inputs.get("x", inputs.get("a", b"")), func.n)
    ident = {"sum": 0.0, "max": float("-inf"), "min": float("inf")}[func.reduce_kind]
    if len(x) < R * W:
        x = np.concatenate([x, np.full(R * W - len(x), npdt(ident), dtype=npdt)])
    rows = x.reshape(R, W)
    if func.reduce_kind == "sum":
        a = rows
        while a.shape[1] > 1:
            a = _fbin("add", a[:, 0::2], a[:, 1::2], func.dtype)
        vals = a.reshape(R)
    elif func.reduce_kind == "max":
        vals = np.max(rows.astype(np.float32 if func.dtype == "f16" else np.float32),
                      axis=1).astype(npdt)
    else:
        vals = np.min(rows.astype(np.float32), axis=1).astype(npdt)
    out = np.zeros(R * W, dtype=npdt)
    out[0::W] = vals
    return {"out": out, "valid_positions": list(range(0, R * W, W)), "R": R, "W": W}


def out_bytes(arr):
    return np.asarray(arr).tobytes()


def canonical_func_key(func):
    """归一化语义 key（不含 name/notes），用于确定性内核命名与去重."""
    func.validate()
    v1 = is_v1(func)
    cfg = v1_config(func) if v1 else None
    # task-59 ①：宽行（width>512）的 kernel body 与行宽/行数/stride 无关，key 用规范几何
    # （n=512, rows=1, width/stride=512）→ 同一 recipe 只生成一个确定性 ELF；窄行 key 不变。
    wide = bool(v1 and func.kind == "pointwise" and func.width > 512)
    d = {
        "kind": func.kind,
        "dtype": func.dtype,
        "n": 512 if wide else func.n,
        "width": 512 if wide else func.width,
        "expr": func.expr,
        "reduce_kind": func.reduce_kind,
        "uses_a": cfg["uses_a"] if v1 else func.uses_a,
        "uses_b": cfg["uses_b"] if v1 else func.uses_b,
        "v1": v1,
    }
    if v1:
        d.update({
            "in_dtype": cfg["in_dt"], "out_dtype": cfg["out_dt"],
            "compute": cfg["comp"], "params": cfg["params"],
            "rows": 1 if wide else cfg["R"], "width": 512 if wide else cfg["W"],
            "stride_a": (512 if wide else cfg["sa"]) if cfg["uses_a"] else None,
            "stride_b": (512 if wide else cfg["sb"]) if cfg["uses_b"] else None,
            "stride_c": 512 if wide else cfg["sc"],
        })
    else:
        d.update({"stride_a": None, "stride_b": None, "stride_c": None,
                  "in_dtype": None, "out_dtype": None, "compute": None,
                  "params": [], "rows": None})
    return json.dumps(d, sort_keys=True, separators=(",", ":"), default=str)


def func_kernel_name(func):
    """由归一化语义 key 生成确定性内核名（tile_<10hex>）."""
    return "tile_" + hashlib.md5(canonical_func_key(func).encode("utf-8")).hexdigest()[:10]


def named_func(func, name):
    """返回 name 替换后的副本（保留原始配置）."""
    d = func.to_dict()
    d["name"] = name
    return TileFunc.from_dict(d)


def elf_name_for_funcs(funcs):
    """集合确定性 ELF 名（含全部 kernel 的规范化 key）."""
    keys = sorted(canonical_func_key(f) for f in funcs)
    h = hashlib.md5("\n".join(keys).encode("utf-8")).hexdigest()[:12]
    return "tile_%s.elf" % h


def _kernel_def_for(func, kname):
    v1 = is_v1(func)
    words, _meta = kernel_words(func)
    text = struct.pack("<%dQ" % len(words), *words)
    return A.kernel_def(kname, text, sreg=32, vreg=16 if v1 else 3, arg=KERNEL_ARG,
                        dsmem=0, abi=V1_ABI if v1 else KERNEL_ABI, info=KERNEL_INFO,
                        control_raw=0x2630, mode_raw=0x18, align=128)


def elf_bytes_for_funcs(funcs, module_name=None, names=None):
    """把多个 TileFunc 编进同一个 ELF（每函数一个内核；内核名=func_kernel_name 或 names 指定）."""
    if not funcs:
        raise TileIRError("elf_bytes_for_funcs needs at least one function")
    kdefs = []
    seen = {}
    for i, f in enumerate(funcs):
        f.validate()
        kname = names[i] if names is not None else func_kernel_name(f)
        if kname in seen:
            continue
        seen[kname] = True
        kdefs.append(_kernel_def_for(f, kname))
    if not kdefs:
        raise TileIRError("no kernels to emit")
    if module_name is None:
        module_name = "tileir.mida"
    return A.build_elf(kdefs, module_name=module_name)


# ---------------------------------------------------------------------------
# 示例函数集合（供测试/自检）
# ---------------------------------------------------------------------------
def demo_funcs():
    fs = [
        pointwise("tileir_add_f32", "f32", 1000, add(ld("a"), ld("b")), width=256),
        pointwise("tileir_mul_f32", "f32", 512, mul(ld("a"), ld("b"))),
        pointwise("tileir_relu_f32", "f32", 300, relu(ld("a")), width=128),
        pointwise("tileir_clamp_f32", "f32", 200, clamp(ld("a"), -1.5, 2.25), width=64),
        pointwise("tileir_addc_f16", "f16", 700, add(ld("a"), c(1.5)), width=256),
        pointwise("tileir_relu_f16", "f16", 512, relu(ld("a"))),
        pointwise("tileir_neg_f32", "f32", 128, neg(ld("a")), width=64),
        pointwise("tileir_copyb_f32", "f32", 128, ld("b"), width=64),
        pointwise("tileir_sub_ba_f32", "f32", 128, sub(ld("b"), ld("a")), width=64),
        pointwise("tileir_abs_f32", "f32", 128, abs_(ld("a")), width=64),
        pointwise("tileir_axpy_f16", "f16", 1024, add(mul(ld("a"), ld("b")), c(0.5))),
        reduce_fn("tileir_reduce_sum_f32", "f32", "sum", 1024),
        reduce_fn("tileir_reduce_max_f32", "f32", "max", 512),
        reduce_fn("tileir_reduce_sum_f16", "f16", "sum", 1024),
        reduce_fn("tileir_reduce_min_f16", "f16", "min", 512),
    ]
    return fs


# ---------------------------------------------------------------------------
# 自检（离线）：编码与 stock DemoAdd 对齐
# ---------------------------------------------------------------------------
def selftest():
    st = stock_words()
    assert len(st) == 112
    assert A.movi_v(1, 2) == st[55], "dtype word mismatch"
    assert RAMP_WORD == st[56], "ramp word mismatch"
    assert A.word(0xA00, 0x00, 0x04100000, reg=1, b5l=0) == st[57], "a00 A word mismatch"
    assert A.movi_v(2, 0x2000) == st[58]
    assert A.vec_binary(INT_ADD, reg=2, src_a=0, src_b=2, mode=1) == st[59]
    assert A.word(0xA00, 0x00, 0x04102000, reg=2, b5l=0) == st[60], "a00 B word mismatch"
    assert A.sync(0x01, 0, 0, 4) == st[61]
    assert A.vec_binary(0x01, reg=1, src_a=1, src_b=2, mode=1) == st[62]
    assert A.movi_v(2, 0x4000) == st[63]
    assert A.vec_binary(INT_OR, reg=0, src_a=0, src_b=2, mode=1) == st[64]
    assert A.word(0xA20, 0x00, 0x04100000, reg=1, b5l=0) == st[65], "a20 word mismatch"
    assert A.sync(0x01, 0, 0, 7) == st[66]
    assert A.sync(0x02, 0, 0, 3) == st[67]
    assert A.sync(0x02, 0, 0, 3) == st[52]
    # f16 ALU 编码
    w = A.vec_binary_600(0x01, reg=1, src_a=1, src_b=2, mode=1)
    assert w == 0x60001F0100002101, hex(w)
    # 构造 DemoAdd 等价逐点函数必须逐字复刻 stock body（55..67）
    f = pointwise("equiv_add", "f32", 512, add(ld("a"), ld("b")))
    words, _ = kernel_words(f)
    assert words == st, "add(a,b) codegen must reproduce stock DemoAddKernel exactly"
    # 尾部 padding / rows 检查
    try:
        pointwise("too_many", "f32", 512 * 70000, ld("a"))
    except TileIRError as e:
        assert "u16" in str(e)
    else:
        raise AssertionError("expected rows limit error")
    # 输出到 /tmp 编译一个并检查 ELF 头
    m = compile_func(pointwise("selftest_add_f32", "f32", 512, add(ld("a"), ld("b"))),
                     out_dir="/tmp/xmnpu_tileir_selftest")
    assert os.path.exists(m["elf_path"]) and len(m["elf_sha256"]) == 64
    assert m["words"] == 112
    return True


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="xmnpu Tile IR v0 (kc-elem, task-45)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    b = sub.add_parser("build")
    b.add_argument("--out", default=DEFAULT_OUT_DIR)
    b.add_argument("--func", default=None, help="只编译 demo_funcs 里某个名字")
    b.add_argument("--list", action="store_true")
    it = sub.add_parser("interp")
    it.add_argument("func_json")
    it.add_argument("in_bin")
    it.add_argument("out_bin")
    it.add_argument("--in-b", default=None)
    it.add_argument("--dtype", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        selftest()
        print("tileir selftest OK")
        return 0
    if a.cmd == "build":
        fs = demo_funcs()
        if a.func:
            fs = [f for f in fs if f.name == a.func]
            if not fs:
                ap.error("unknown func %r" % a.func)
        for f in fs:
            m = compile_func(f, out_dir=a.out)
            print("%-26s kind=%-9s dtype=%s W=%d R=%d words=%d sha=%s"
                  % (f.name, f.kind, f.dtype, m["W"], m["R"], m["words"], m["elf_sha256"][:16]))
            if a.list:
                print("   args:", runner_args(m))
        print("built %d ELFs -> %s" % (len(fs), a.out))
        return 0
    if a.cmd == "interp":
        f = TileFunc.from_dict(json.load(open(a.func_json)))
        inputs = {"a": open(a.in_bin, "rb").read()}
        if a.in_b:
            inputs["b"] = open(a.in_b, "rb").read()
        if f.kind == "reduce":
            inputs = {"x": inputs["a"]}
        r = interpret_func(f, inputs)
        open(a.out_bin, "wb").write(out_bytes(r["out"]))
        print("wrote", a.out_bin, "len", len(out_bytes(r["out"])))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
