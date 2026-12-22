#!/usr/bin/env python3
"""xmnpu_tileir_loop.py — P2 Tile IR 循环/谓词接口 v1（schema、校验、canonical key、
plan args 与 guard 契约；task-90，kc-ir）。

定位
----
本模块只做**离线 IR / 接口 / 校验 / canonical 哈希 / guard 契约**，不生成 ELF、
不新建 ISA 编码、不修改 xmnpu_tileir.py / xmnpu_tilegen.py / xmnpu_tileir_ops.py /
guard.py / GC，也不接管设备。真正的循环代码生成在 kc-elem 的生成后端（后续
xmnpu_tileir_loopgen.py）与 kc-asm 的 P-L2a 探针/语义表中完成。

当前唯一建模模板：``tma_loop_v1``（待 kc-asm task-87 P-L2a 探针 PASS + kc-guard2
登记模板/SHA 后才能进入生成；本模块 **fail-closed**：模块级
``TMA_LOOP_V1_DEVICE_VERIFIED`` / ``TMA_LOOP_V1_GUARD_REGISTERED`` 默认 False，
``loop_plan_args`` 返回 ``generation_ready=False`` 与 blockers，
``assert_generation_ready`` 抛 ``E_LOOP_NOT_READY``；``assert_generation_ready``
目前在 guard 登记/设备证据落盘前永远拒绝生成）。

ABI（与 kc-asm P-L2a 候选探针一致，权威约束）
--------------------------------------------
- 2 描述符：A @ slot 0（TMA load），C @ slot 2（TMA store）；
  计数 u64 固定 @ slot 4（占 word 4/5），.k_arg raw = [0x0300, 0x0302, 0x0304]。
- 计数不能移 slot8（StreamSync=14 已证伪）；3 描述符 A/B/C 或 C@slot6 的旧候选
  **不在本模板建模**，显式 ``desc_slots`` / ``abi`` 若与此不符即报
  ``E_LOOP_ABI_SLOT`` / ``E_LOOP_ABI_DESC``（另立 ABI + 新探针后才可扩展）。
- 循环内核固定配方：a00 载入 -> d60/01 等 load -> ALU -> d60 sync -> a20 存出 ->
  推进偏移 vreg（602/14）-> copyKernel 尾（d02/13 0xc004 + d4c/02）。
- 同步初始配方：每轮 ["load_wait", "sync"]；末段 ["sync7_sync3"]（即 SYNC7(1,0,0,7)
  + SYNC3(2,0,0,3)）；prologue 只接受 []（P-L2a 候选探针无 prologue sync）。循环内 sync7/sync3、
  per-iter sink、tail_box 谓词均未真机验证：tail_box 需显式 allow_pending 才可解析
  但始终计入 blockers；per_iter sink / 循环内 sync7/3 / mask 一律拒绝。

字段（canonical 形态，JSON）
----------------------------
::

    {
      "schema": "xmnpu-tileir-loop-v1",
      "template": "tma_loop_v1",
      "name": "ProbeTmaLoopF32",
      "tiling": {
        "rows_per_block": 1,           # 每 block 行数元数据（不进入 kernel key）
        "width": 512,                  # 逻辑行宽（元素）
        "box_width": 512,              # TMA box 宽（元素, <=512, <=width）
        "row_stride_bytes": 2048,      # 行字节步长（TMA desc / 推进 delta 单位）
        "in_dtype": "f32",             # f32|f16|u8|i8
        "out_dtype": "f32"
      },
      "compute": "f32",                # auto 解析后的值: f32|f16|int
      "desc_slots": {"a": 0, "c": 2},  # 2 描述符 ABI（当前唯一允许）
      "params": {"6": 1.0, "7": 0.0},  # 可选；只允许 TileIR 标量槽 6/7
      "loop": {
        "var": "i",                    # 符号名（不进入 kernel key）
        "kind": "counted",
        "count": {"kind": "argv_u64", "slot": 4},   # 或 {"kind":"compile_time","value":N}
        "start": 0, "step": 1, "unroll": 1, "depth": 0   # 可选别名 loop.slot=4
      },
      "advance": [                     # 声明顺序即 body 中 advance op 顺序
        {"var": "row_off", "delta_bytes": 2048, "per_iter": true}
      ],
      "body": [                        # 固定形状：load -> alu -> store -> advance...
        {"op": "tma_load", "desc": "a", "advance": "row_off"},
        {"op": "alu", "expr": <TileIR v1 expr>},
        {"op": "tma_store", "desc": "c", "advance": "row_off"},
        {"op": "advance", "ref": "row_off"}
      ],
      "sync": {
        "prologue": [],
        "per_iter": ["load_wait", "sync"],
        "epilogue": ["sync7_sync3"]
      },
      "predication": {"mode": "none"}, # 或 {"mode":"external_nodes"} / (pending) tail_box
      "sink": "epilogue",              # 当前仅 epilogue；per_iter = pending
      "notes": ""                      # 可选
    }

输入别名（解析时接受，输出一律 canonical 化）：``guard_template`` -> ``template``；
``tiling.box`` -> ``box_width``；``tiling.in_elem/out_elem`` 可辅助推导 f32/f16
（1 字节元素仍需显式 in_dtype/out_dtype 以区分 u8/i8）；``loop.count`` 可用整数
（等价 compile_time）或 ``kind`` 别名 ``const`` / ``const_int`` / ``arg_u64`` /
``arg_u64_slot`` / ``u64`` / ``u64_argv4``；``p6``/``p7`` 顶层参数别名；``sync.epilogue`` 写 ["sync7","sync3"]
会被归一为 ["sync7_sync3"]；``predication`` 可写字符串 "none"/"external_nodes"。

诊断错误码（LoopIRError.diagnostic / LoopDiagnostic）
-----------------------------------------------------
E_LOOP_SCHEMA, E_LOOP_TEMPLATE, E_LOOP_NAME, E_LOOP_NOTES, E_LOOP_TILING_FIELD,
E_LOOP_TILING_BOX, E_LOOP_TILING_STRIDE, E_LOOP_TILING_ELEM, E_LOOP_DTYPE,
E_LOOP_COMPUTE, E_LOOP_ABI, E_LOOP_ABI_DESC, E_LOOP_ABI_SLOT, E_LOOP_LOOP_FIELD,
E_LOOP_COUNT_KIND, E_LOOP_COUNT_SLOT, E_LOOP_COUNT_VALUE, E_LOOP_ADVANCE_MISSING,
E_LOOP_ADVANCE_FIELD, E_LOOP_ADVANCE_PER_ITER, E_LOOP_ADVANCE_VAR,
E_LOOP_ADVANCE_DUP, E_LOOP_ADVANCE_REF, E_LOOP_ADVANCE_ORDER,
E_LOOP_ADVANCE_UNUSED, E_LOOP_BODY_FIELD, E_LOOP_BODY_OP, E_LOOP_BODY_ORDER,
E_LOOP_EXPR, E_LOOP_EXPR_TENSOR, E_LOOP_EXPR_ROWPARAM, E_LOOP_EXPR_PARAM,
E_LOOP_EXPR_NO_INPUT, E_LOOP_PARAM_FIELD, E_LOOP_PARAM_MISSING,
E_LOOP_PARAM_UNUSED, E_LOOP_PRED, E_LOOP_PRED_UNSUPPORTED,
E_LOOP_PRED_TAIL, E_LOOP_PRED_COUNT, E_LOOP_SYNC, E_LOOP_SYNC_UNVERIFIED,
E_LOOP_SYNC_TOKEN, E_LOOP_SINK, E_LOOP_PENDING, E_LOOP_NOT_READY.

公共 API
--------
- parse_loop(data_or_program, *, allow_pending=False) -> LoopProgram
- validate_loop(data_or_program, *, allow_pending=False) -> list[LoopDiagnostic]
- serialize_loop(data_or_program, *, allow_pending=False) -> str（canonical JSON）
- loop_canonical_json / loop_canonical_hash / loop_kernel_canonical /
  loop_kernel_hash / loop_kernel_key / loop_kernel_name / loop_elf_name
- loop_plan_args(program, *, allow_pending=False) -> dict
- loop_guard_contract(program=None, *, allow_pending=False) -> dict
- assert_generation_ready(program, *, allow_pending=False) -> LoopProgram
- example_loop() -> dict（P-L2a 候选行循环示例）

CLI
---
  tools/mlvenv/bin/python tools/xmnpu_tileir_loop.py --example
  tools/mlvenv/bin/python tools/xmnpu_tileir_loop.py --validate FILE.json
  tools/mlvenv/bin/python tools/xmnpu_tileir_loop.py --guard-contract [--example]
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

_TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)
import xmnpu_tileir as T  # noqa: E402

# ---------------------------------------------------------------------------
# 常量（schema / ABI / 待验证门闩）
# ---------------------------------------------------------------------------
SCHEMA = "xmnpu-tileir-loop-v1"
TEMPLATE = "tma_loop_v1"
SUPPORTED_TEMPLATES = (TEMPLATE,)
ABI_NAME = "tma_loop_v1_2desc"
ABI_DESC_SLOTS = {"a": 0, "c": 2}
ABI_COUNT_SLOT = 4
ABI_K_ARG_RAW = ["0x0300", "0x0302", "0x0304"]
ABI_3DESC_SLOT = 6

DTYPES = ("f32", "f16", "u8", "i8")
DTYPE_ELEM = {"f32": 4, "f16": 2, "u8": 1, "i8": 1}
COMPUTES = ("auto", "f32", "f16", "int")
CODE_DTYPES = ("f32", "f16", "int")  # 解析后 compute
SYNC_TOKENS = ("load_wait", "sync", "sync7", "sync3", "sync7_sync3")
PROLOGUE_SYNC_OK = ((),)
PER_ITER_SYNC_OK = ("load_wait", "sync")
EPILOGUE_SYNC_OK = ("sync7_sync3",)
PRED_MODES = ("none", "external_nodes", "tail_box", "mask")

MAX_BOX_WIDTH = 512          # TileIR v1 TMA box 上限（c29 box rows>1 失败后的已验证约束）
MAX_WIDTH = 65535            # TMA desc 宽度字段上限 / 单行逻辑宽
MAX_ROWS_PER_BLOCK = 65535
MAX_COUNT = 0x7FFFFFFF
MAX_DELTA = 0x7FFFFFFF
MAX_STRIDE_ELEMS = 65535     # TileIR v1 stride 字段上限
MAX_PARAM_SLOTS = (6, 7)     # TileIR v1 仅有的两个标量参数槽
PARAM_KEYS = ("6", "7")

# fail-closed 生成门闩：P-L2a 真机 PASS 证据与 guard 模板登记落盘前必须保持 False。
# 任何模块/序列化器不得写入这两个标志；测试也只允许在进程内 monkeypatch 做纯离线
# 正例验证，不得因此生成/部署真机内核。
TMA_LOOP_V1_DEVICE_VERIFIED = False
TMA_LOOP_V1_GUARD_REGISTERED = False

_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TOP_KEYS = {
    "schema", "template", "guard_template", "name", "notes", "tiling", "compute",
    "abi", "desc_slots", "loop", "body", "advance", "predication", "sync", "sink",
    "params", "p6", "p7",
}
_TILING_KEYS = {
    "rows_per_block", "width", "box_width", "box", "row_stride_bytes",
    "in_dtype", "out_dtype", "in_elem", "out_elem",
}
_LOOP_KEYS = {"var", "kind", "count", "slot", "start", "step", "unroll", "depth"}
_ADVANCE_KEYS = {"var", "delta_bytes", "per_iter"}
_SYNC_KEYS = {"prologue", "per_iter", "epilogue"}
_PRED_KEYS = {"mode", "tail_box_width", "iteration"}


# ---------------------------------------------------------------------------
# 诊断对象与异常
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LoopDiagnostic:
    """结构化诊断（可 JSON 序列化）。"""
    code: str
    severity: str
    path: str
    message: str
    hint: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = {"code": self.code, "severity": self.severity,
             "path": self.path, "message": self.message}
        if self.hint:
            d["hint"] = self.hint
        return d


class LoopIRError(ValueError):
    """Tile IR 循环 schema/校验错误，带 ``.diagnostic``（LoopDiagnostic）。"""

    def __init__(self, code: str, message: str, *, path: str = "",
                 hint: str = "") -> None:
        self.code = code
        self.path = path
        self.message = message
        self.hint = hint
        self.diagnostic = LoopDiagnostic(
            code=code, severity="error", path=path, message=message, hint=hint)
        self.diagnostics = [self.diagnostic]
        loc = (" " + path) if path else ""
        super().__init__("[%s]%s %s" % (code, loc, message))

    def to_dict(self) -> Dict[str, Any]:
        return self.diagnostic.to_dict()


def _fail(code: str, message: str, *, path: str = "", hint: str = "") -> None:
    raise LoopIRError(code, message, path=path, hint=hint)


# ---------------------------------------------------------------------------
# 基础校验助手
# ---------------------------------------------------------------------------
def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _need_dict(v: Any, path: str, *, code: str = "E_LOOP_TILING_FIELD",
               what: str = "object") -> Dict[str, Any]:
    if not isinstance(v, dict):
        _fail(code, "expected JSON %s, got %s" % (what, type(v).__name__), path=path)
    return v


def _check_keys(d: Dict[str, Any], allowed: set, path: str, *,
                code: str, required: Tuple[str, ...] = ()) -> None:
    unknown = sorted(set(d.keys()) - set(allowed))
    if unknown:
        _fail(code, "unknown field(s): %s" % ", ".join(str(k) for k in unknown),
              path=path, hint="allowed: %s" % ", ".join(sorted(allowed)))
    for k in required:
        if k not in d:
            _fail(code, "missing field '%s'" % k, path=(path + "." + k) if path else k)


def _int_in(v: Any, lo: int, hi: int, path: str, *, code: str, what: str) -> int:
    if not _is_int(v):
        _fail(code, "%s must be int, got %r" % (what, v), path=path)
    if v < lo or v > hi:
        _fail(code, "%s=%d out of range [%d, %d]" % (what, v, lo, hi), path=path)
    return int(v)


def _ident(v: Any, path: str, *, code: str, what: str) -> str:
    if not isinstance(v, str) or not _NAME_RE.match(v):
        _fail(code, "%s must be identifier [A-Za-z_][A-Za-z0-9_]*, got %r" % (what, v),
              path=path)
    if len(v) > 64:
        _fail(code, "%s too long (%d > 64)" % (what, len(v)), path=path)
    return v


# ---------------------------------------------------------------------------
# 各段解析
# ---------------------------------------------------------------------------
def _parse_tiling(raw: Any) -> Dict[str, Any]:
    path = "tiling"
    d = _need_dict(raw, path)
    _check_keys(d, _TILING_KEYS, path, code="E_LOOP_TILING_FIELD",
                required=("width", "row_stride_bytes"))
    if "box_width" in d and "box" in d and d["box_width"] != d["box"]:
        _fail("E_LOOP_TILING_FIELD", "box_width=%r conflicts with box=%r"
              % (d["box_width"], d["box"]), path="tiling.box")
    box_raw = d["box_width"] if "box_width" in d else d.get("box")
    if box_raw is None:
        _fail("E_LOOP_TILING_FIELD", "missing field 'box_width'",
              path="tiling.box_width")
    rows = d.get("rows_per_block", 1)
    rows = _int_in(rows, 1, MAX_ROWS_PER_BLOCK, "tiling.rows_per_block",
                   code="E_LOOP_TILING_FIELD", what="rows_per_block")
    width = _int_in(d["width"], 1, MAX_WIDTH, "tiling.width",
                    code="E_LOOP_TILING_FIELD", what="width")
    box = _int_in(box_raw, 1, MAX_BOX_WIDTH, "tiling.box_width",
                  code="E_LOOP_TILING_BOX", what="box_width")
    if box > width:
        _fail("E_LOOP_TILING_BOX", "box_width=%d must be <= width=%d" % (box, width),
              path="tiling.box_width", hint="box 是 TMA 搬运宽度，不能超过逻辑行宽")
    stride_bytes = _int_in(d["row_stride_bytes"], 1, 0x7FFFFFFF,
                           "tiling.row_stride_bytes",
                           code="E_LOOP_TILING_STRIDE", what="row_stride_bytes")

    def _dtype(field: str, elem_alias: str) -> str:
        if field in d:
            dt = d[field]
            if dt not in DTYPES:
                _fail("E_LOOP_DTYPE", "%s must be one of %s, got %r"
                      % (field, list(DTYPES), dt), path="tiling." + field)
            if elem_alias in d:
                ev = d[elem_alias]
                if not _is_int(ev) or DTYPE_ELEM[dt] != ev:
                    _fail("E_LOOP_TILING_ELEM",
                          "%s=%r conflicts with %s=%r (dtype %s has elem %d)"
                          % (field, dt, elem_alias, ev, dt, DTYPE_ELEM[dt]),
                          path="tiling." + elem_alias)
            return dt
        if elem_alias in d:
            ev = d[elem_alias]
            if ev == 4:
                return "f32"
            if ev == 2:
                return "f16"
            if ev == 1:
                _fail("E_LOOP_TILING_ELEM",
                      "%s=1 is ambiguous between u8/i8; give explicit in_dtype/out_dtype"
                      % elem_alias, path="tiling." + elem_alias)
            _fail("E_LOOP_TILING_ELEM", "%s must be 1/2/4, got %r" % (elem_alias, ev),
                  path="tiling." + elem_alias)
        _fail("E_LOOP_TILING_FIELD", "missing field '%s'" % field,
              path="tiling." + field)

    in_dtype = _dtype("in_dtype", "in_elem")
    out_dtype = _dtype("out_dtype", "out_elem")
    e_in, e_out = DTYPE_ELEM[in_dtype], DTYPE_ELEM[out_dtype]
    if stride_bytes % e_in != 0:
        _fail("E_LOOP_TILING_STRIDE",
              "row_stride_bytes=%d not divisible by in elem %d (%s)"
              % (stride_bytes, e_in, in_dtype), path="tiling.row_stride_bytes")
    if stride_bytes % e_out != 0:
        _fail("E_LOOP_TILING_STRIDE",
              "row_stride_bytes=%d not divisible by out elem %d (%s)"
              % (stride_bytes, e_out, out_dtype), path="tiling.row_stride_bytes")
    s_in = stride_bytes // e_in
    s_out = stride_bytes // e_out
    for label, s, dt in (("in", s_in, in_dtype), ("out", s_out, out_dtype)):
        if s < width or s > MAX_STRIDE_ELEMS:
            _fail("E_LOOP_TILING_STRIDE",
                  "row_stride_bytes=%d -> %s stride=%d elements, need width=%d <= stride <= %d"
                  % (stride_bytes, label, s, width, MAX_STRIDE_ELEMS),
                  path="tiling.row_stride_bytes",
                  hint="TMA desc stride 字段上限 %d；且行步长不能小于 width"
                       % MAX_STRIDE_ELEMS)
    return {
        "rows_per_block": rows, "width": width, "box_width": box,
        "row_stride_bytes": stride_bytes,
        "in_dtype": in_dtype, "out_dtype": out_dtype,
    }


def _parse_abi(root: Dict[str, Any]) -> Dict[str, int]:
    # 顶层 abi：字符串 ABI 名或 {"name":..., "desc_slots":...}
    abi_slots: Optional[Dict[str, int]] = None
    if "abi" in root:
        raw = root["abi"]
        if isinstance(raw, str):
            if raw != ABI_NAME:
                _fail("E_LOOP_ABI",
                      "unsupported abi %r; only %r (2 descriptors A@0/C@2 + u64 count@4) is modeled"
                      % (raw, ABI_NAME), path="abi")
        elif isinstance(raw, dict):
            _check_keys(raw, {"name", "desc_slots"}, "abi", code="E_LOOP_ABI")
            name = raw.get("name", ABI_NAME)
            if name != ABI_NAME:
                _fail("E_LOOP_ABI",
                      "unsupported abi name %r; only %r is modeled" % (name, ABI_NAME),
                      path="abi.name",
                      hint="3-descriptor / C@6 / decoupled-lowering ABI 需另立模板与新探针")
            if "desc_slots" in raw:
                abi_slots = _parse_desc_slots(raw["desc_slots"], "abi.desc_slots")
        else:
            _fail("E_LOOP_ABI", "abi must be string or object, got %s"
                  % type(raw).__name__, path="abi")
    top_slots = None
    if "desc_slots" in root:
        top_slots = _parse_desc_slots(root["desc_slots"], "desc_slots")
    if abi_slots is not None and top_slots is not None and abi_slots != top_slots:
        _fail("E_LOOP_ABI_SLOT", "abi.desc_slots=%r conflicts with desc_slots=%r"
              % (abi_slots, top_slots), path="desc_slots")
    return dict(abi_slots or top_slots or ABI_DESC_SLOTS)


def _parse_desc_slots(raw: Any, path: str) -> Dict[str, int]:
    if not isinstance(raw, dict):
        _fail("E_LOOP_ABI_DESC", "desc_slots must be object, got %s"
              % type(raw).__name__, path=path)
    if "b" in raw:
        _fail("E_LOOP_ABI_DESC",
              "3-descriptor ABI (slot b=%r) is not supported by tma_loop_v1; "
              "only 2 descriptors A@0/C@2 + u64 count@4" % (raw.get("b"),),
              path=path, hint="TMA-in-loop 候选 ABI = [0x0300,0x0302,0x0304]；3 描述符需另立 ABI")
    unknown = sorted(set(raw.keys()) - set(ABI_DESC_SLOTS.keys()))
    if unknown:
        _fail("E_LOOP_ABI_DESC", "unknown descriptor role(s): %s" % ", ".join(unknown),
              path=path, hint="allowed roles: a, c")
    missing = [k for k in ("a", "c") if k not in raw]
    if missing:
        _fail("E_LOOP_ABI_DESC", "missing descriptor role(s): %s" % ", ".join(missing),
              path=path)
    out: Dict[str, int] = {}
    for role, expect in ABI_DESC_SLOTS.items():
        v = raw[role]
        if not _is_int(v):
            _fail("E_LOOP_ABI_SLOT", "desc_slots.%s must be int, got %r" % (role, v),
                  path=path + "." + role)
        if v != expect:
            _fail("E_LOOP_ABI_SLOT",
                  "desc_slots.%s=%d unsupported; only A@0/C@2 is modeled (got %r)"
                  % (role, v, raw),
                  path=path + "." + role,
                  hint="C@4 与 count@4 冲突；C@6 属 3 描述符候选，未验证")
        out[role] = v
    if len(set(out.values())) != len(out):
        _fail("E_LOOP_ABI_SLOT", "descriptor slots collide: %r" % out, path=path)
    return out


def _parse_loop(raw: Any) -> Dict[str, Any]:
    path = "loop"
    d = _need_dict(raw, path, code="E_LOOP_LOOP_FIELD")
    _check_keys(d, _LOOP_KEYS, path, code="E_LOOP_LOOP_FIELD",
                required=("var", "count"))
    var = _ident(d["var"], "loop.var", code="E_LOOP_LOOP_FIELD", what="loop var")
    kind = d.get("kind", "counted")
    if kind != "counted":
        _fail("E_LOOP_LOOP_FIELD", "loop.kind must be 'counted', got %r" % (kind,),
              path="loop.kind", hint="首版单 counted 循环，无 while/嵌套/步长 !=1")
    start = _int_in(d.get("start", 0), 0, 0, "loop.start",
                    code="E_LOOP_LOOP_FIELD", what="start")
    step = _int_in(d.get("step", 1), 1, 1, "loop.step",
                   code="E_LOOP_LOOP_FIELD", what="step")
    unroll = _int_in(d.get("unroll", 1), 1, 1, "loop.unroll",
                     code="E_LOOP_LOOP_FIELD", what="unroll")
    depth = _int_in(d.get("depth", 0), 0, 0, "loop.depth",
                    code="E_LOOP_LOOP_FIELD", what="depth")
    loop_slot = d.get("slot", ABI_COUNT_SLOT)
    loop_slot = _int_in(loop_slot, 0, 31, "loop.slot",
                        code="E_LOOP_COUNT_SLOT", what="loop.slot")
    if loop_slot != ABI_COUNT_SLOT:
        _fail("E_LOOP_COUNT_SLOT",
              "loop.slot=%d unsupported; count must be u64@slot%d (arg_u64_slot alias)"
              % (loop_slot, ABI_COUNT_SLOT), path="loop.slot")

    cpath = "loop.count"
    craw = d["count"]
    if _is_int(craw):
        raw_c = {"kind": "compile_time", "value": craw}
    elif isinstance(craw, dict):
        raw_c = craw
    else:
        _fail("E_LOOP_COUNT_KIND", "count must be int or object, got %s"
              % type(craw).__name__, path=cpath)
    ckind = raw_c.get("kind")
    if isinstance(ckind, str):
        ck = ckind.strip().lower()
    else:
        ck = None
    if ck in ("compile_time", "const", "const_int"):
        if set(raw_c.keys()) - {"kind", "value"}:
            _fail("E_LOOP_COUNT_KIND", "unknown field(s) for compile_time count: %s"
                  % ", ".join(sorted(set(raw_c.keys()) - {"kind", "value"})), path=cpath)
        if "value" not in raw_c:
            _fail("E_LOOP_COUNT_VALUE", "compile_time count needs 'value'",
                  path=cpath + ".value")
        val = _int_in(raw_c["value"], 1, MAX_COUNT, cpath + ".value",
                      code="E_LOOP_COUNT_VALUE", what="count value")
        if loop_slot != ABI_COUNT_SLOT and "slot" in raw_c:
            _fail("E_LOOP_COUNT_SLOT",
                  "loop.slot=%d conflicts with compile_time u64@slot%d transport"
                  % (loop_slot, ABI_COUNT_SLOT), path="loop.slot")
        count = {"kind": "compile_time", "value": val}
    elif ck in ("argv_u64", "arg_u64", "arg_u64_slot", "u64", "u64_argv4"):
        if set(raw_c.keys()) - {"kind", "slot"}:
            _fail("E_LOOP_COUNT_KIND", "unknown field(s) for argv_u64 count: %s"
                  % ", ".join(sorted(set(raw_c.keys()) - {"kind", "slot"})), path=cpath)
        slot = _int_in(raw_c.get("slot", ABI_COUNT_SLOT), 0, 31, cpath + ".slot",
                       code="E_LOOP_COUNT_SLOT", what="count slot")
        if slot != ABI_COUNT_SLOT:
            _fail("E_LOOP_COUNT_SLOT",
                  "count slot=%d unsupported; must be u64@slot%d (P-L2a ABI)"
                  % (slot, ABI_COUNT_SLOT), path=cpath + ".slot",
                  hint="count@slot8 已证伪 (StreamSync=14)；count 占 word4/5, 不可移")
        if loop_slot != ABI_COUNT_SLOT:
            _fail("E_LOOP_COUNT_SLOT",
                  "loop.slot=%d conflicts with count.slot=%d"
                  % (loop_slot, slot), path="loop.slot")
        count = {"kind": "argv_u64", "slot": ABI_COUNT_SLOT}
    else:
        _fail("E_LOOP_COUNT_KIND",
              "unsupported count.kind %r; allowed compile_time/argv_u64 (slot4)"
              % (ckind,), path=cpath + ".kind")
    return {"var": var, "kind": "counted", "count": count,
            "start": start, "step": step, "unroll": unroll, "depth": depth}


def _parse_advance(raw: Any) -> List[Dict[str, Any]]:
    path = "advance"
    if raw is None:
        _fail("E_LOOP_ADVANCE_MISSING",
              "missing 'advance' list; TMA loop needs per-iteration offset advance "
              "(delta_bytes = iteration step in bytes, aligned to row bytes when per-row)",
              path=path)
    if not isinstance(raw, list) or not raw:
        _fail("E_LOOP_ADVANCE_MISSING",
              "advance must be non-empty list of {var,delta_bytes,per_iter}", path=path)
    out: List[Dict[str, Any]] = []
    seen = set()
    for idx, item in enumerate(raw):
        p = "%s[%d]" % (path, idx)
        d = _need_dict(item, p, code="E_LOOP_ADVANCE_FIELD", what="advance entry")
        _check_keys(d, _ADVANCE_KEYS, p, code="E_LOOP_ADVANCE_FIELD",
                    required=("var", "delta_bytes"))
        v = _ident(d["var"], p + ".var", code="E_LOOP_ADVANCE_VAR",
                   what="advance var")
        if v in seen:
            _fail("E_LOOP_ADVANCE_DUP", "duplicate advance var %r" % v, path=p + ".var")
        seen.add(v)
        delta = _int_in(d["delta_bytes"], 1, MAX_DELTA, p + ".delta_bytes",
                        code="E_LOOP_ADVANCE_FIELD", what="delta_bytes")
        per_iter = d.get("per_iter", True)
        if per_iter is not True:
            _fail("E_LOOP_ADVANCE_PER_ITER",
                  "advance.per_iter must be true (per-iteration offset advance); got %r"
                  % (per_iter,), path=p + ".per_iter",
                  hint="pre/post-only advance 未在 P-L2a 语义表验证，不要静默降级")
        out.append({"var": v, "delta_bytes": delta, "per_iter": True})
    return out


def _normalize_expr(expr: Any, path: str) -> Dict[str, Any]:
    if hasattr(expr, "to_dict"):
        expr = expr.to_dict()
    if not isinstance(expr, dict):
        _fail("E_LOOP_EXPR", "alu expr must be TileIR expr object/dict, got %s"
              % type(expr).__name__, path=path)
    try:
        expr = copy.deepcopy(expr)
    except Exception as exc:  # pragma: no cover - 防御性
        _fail("E_LOOP_EXPR", "alu expr not copyable: %s" % exc, path=path)
    return expr


def _walk_expr(node: Any, path: str, used: set, state: Dict[str, Any]) -> None:
    if not isinstance(node, dict):
        return
    op = node.get("op")
    _EXPR_KEYS = {
        "const": {"op", "value"},
        "load": {"op", "tensor"},
        "param": {"op", "slot"},
        "rowparam": {"op", "index"},
        "relu": {"op", "a"},
        "neg": {"op", "a"},
        "abs": {"op", "a"},
        "clamp": {"op", "a", "lo", "hi"},
    }
    if not isinstance(op, str):
        _fail("E_LOOP_EXPR", "expr node needs string 'op', got %r" % (op,), path=path)
    if op in T.ALU_OPS:
        allowed = {"op", "a", "b"}
    else:
        allowed = _EXPR_KEYS.get(op)
    if allowed is not None:
        unknown = sorted(set(node.keys()) - allowed)
        if unknown:
            _fail("E_LOOP_EXPR", "unknown field(s) %s for expr op %r (allowed: %s)"
                  % (unknown, op, sorted(allowed)), path=path)
    if op == "load":
        if node.get("tensor") != "a":
            _fail("E_LOOP_EXPR_TENSOR",
                  "loop alu expr may load only tensor 'a' (TMA load buffer), got %r"
                  % (node.get("tensor"),), path=path,
                  hint="tma_loop_v1 单输入 a、单输出 c；tensor 'b' 需另一套 TMA/描述符")
        state["load_a"] = True
    elif op == "rowparam":
        _fail("E_LOOP_EXPR_ROWPARAM",
              "rowparam is not supported in loop alu expr (needs per-row param TMA / row_params)"
              , path=path, hint="P-L2a 行循环只支持标量 params 槽 6/7")
    elif op == "param":
        slot = node.get("slot")
        if slot not in MAX_PARAM_SLOTS:
            _fail("E_LOOP_EXPR_PARAM",
                  "param slot must be 6 or 7 (TileIR v1 scalar slots), got %r" % (slot,),
                  path=path)
        used.add(slot)
    for k, v in node.items():
        if k in ("op", "tensor", "slot"):
            continue
        if isinstance(v, dict):
            _walk_expr(v, path + "." + k, used, state)
        elif isinstance(v, list):
            for i, x in enumerate(v):
                if isinstance(x, dict):
                    _walk_expr(x, "%s.%s[%d]" % (path, k, i), used, state)


def _parse_params(root: Dict[str, Any], used: set) -> Dict[str, float]:
    raw: Dict[str, Any] = {}
    if "params" in root:
        p = root["params"]
        if not isinstance(p, dict):
            _fail("E_LOOP_PARAM_FIELD", "params must be object mapping '6'/'7' -> number",
                  path="params")
        for k, v in p.items():
            ks = str(k)
            if ks in raw:
                _fail("E_LOOP_PARAM_FIELD", "duplicate params key %r" % (k,),
                      path="params")
            raw[ks] = v
    for alias, key in (("p6", "6"), ("p7", "7")):
        if alias in root:
            if key in raw and raw[key] != root[alias]:
                _fail("E_LOOP_PARAM_FIELD", "%s=%r conflicts with params['%s']=%r"
                      % (alias, root[alias], key, raw[key]), path=alias)
            raw[key] = root[alias]
    bad = sorted(set(raw.keys()) - set(PARAM_KEYS))
    if bad:
        _fail("E_LOOP_PARAM_FIELD", "unsupported params slot(s): %s (only 6/7)"
              % ", ".join(bad), path="params")
    out: Dict[str, float] = {}
    for k in sorted(raw.keys(), key=lambda s: int(s)):
        v = raw[k]
        if not _is_num(v):
            _fail("E_LOOP_PARAM_FIELD", "params['%s'] must be finite number, got %r"
                  % (k, v), path="params." + k)
        out[k] = float(v)
    missing = sorted(used - {int(k) for k in out})
    if missing:
        _fail("E_LOOP_PARAM_MISSING",
              "expr uses param slot(s) %s but params does not define them"
              % missing, path="params")
    unused = sorted({int(k) for k in out} - used)
    if unused:
        _fail("E_LOOP_PARAM_UNUSED",
              "params defines unused slot(s) %s (expr references %s)"
              % (unused, sorted(used) or "none"), path="params")
    return out


def _parse_alu(expr_obj: Any, root: Dict[str, Any], tiling: Dict[str, Any],
               comp_raw: str, path: str) -> Tuple[Dict[str, Any], str, Dict[str, float]]:
    expr = _normalize_expr(expr_obj, path)
    used: set = set()
    state = {"load_a": False}
    _walk_expr(expr, path, used, state)
    if not state["load_a"]:
        _fail("E_LOOP_EXPR_NO_INPUT",
              "alu expr must load tensor 'a' at least once (no constant-only/param-only body)",
              path=path)
    params = _parse_params(root, used)
    e_in = DTYPE_ELEM[tiling["in_dtype"]]
    s_in = tiling["row_stride_bytes"] // e_in
    s_out = tiling["row_stride_bytes"] // DTYPE_ELEM[tiling["out_dtype"]]
    try:
        fn = T.pointwise(
            "loop_alu", tiling["out_dtype"], tiling["box_width"], expr,
            width=tiling["box_width"], in_dtype=tiling["in_dtype"],
            out_dtype=tiling["out_dtype"], compute=comp_raw,
            params=sorted(used), rows=1, stride_a=s_in, stride_c=s_out,
        )
    except T.TileIRError as exc:
        _fail("E_LOOP_EXPR", "TileIR v1 alu expression/geometry rejected: %s" % exc,
              path=path)
    try:
        compute = T.v1_config(fn)["comp"]
    except T.TileIRError as exc:
        _fail("E_LOOP_EXPR", "TileIR v1 alu config rejected: %s" % exc, path=path)
    return expr, compute, params


def _parse_body(raw: Any, adv_vars: List[str]) -> Tuple[List[Dict[str, Any]], Dict[str, Any], int]:
    path = "body"
    if not isinstance(raw, list) or not raw:
        _fail("E_LOOP_BODY_ORDER",
              "body must be non-empty list [tma_load, alu, tma_store, advance...]",
              path=path)
    allowed = {
        "tma_load": {"op", "desc", "advance"},
        "tma_store": {"op", "desc", "advance"},
        "alu": {"op", "expr"},
        "advance": {"op", "ref"},
    }
    parsed: List[Dict[str, Any]] = []
    alu_index = -1
    for idx, item in enumerate(raw):
        p = "%s[%d]" % (path, idx)
        d = _need_dict(item, p, code="E_LOOP_BODY_FIELD", what="body op")
        if "op" not in d:
            _fail("E_LOOP_BODY_FIELD", "missing field 'op'", path=p + ".op")
        op = d["op"]
        if op not in allowed:
            _fail("E_LOOP_BODY_OP", "unknown body op %r; allowed tma_load/alu/tma_store/advance"
                  % (op,), path=p + ".op")
        _check_keys(d, allowed[op], p, code="E_LOOP_BODY_FIELD")
        if op in ("tma_load", "tma_store"):
            _check_keys(d, allowed[op], p, code="E_LOOP_BODY_FIELD",
                        required=("desc", "advance"))
            desc = d["desc"]
            want = "a" if op == "tma_load" else "c"
            if desc != want:
                _fail("E_LOOP_ABI_DESC",
                      "%s desc must be %r (2-descriptor ABI A@0/C@2), got %r"
                      % (op, want, desc), path=p + ".desc")
            adv = d["advance"]
            if not isinstance(adv, str) or adv not in adv_vars:
                _fail("E_LOOP_ADVANCE_REF",
                      "%s references undeclared advance var %r (declared: %s)"
                      % (op, adv, adv_vars), path=p + ".advance")
            parsed.append({"op": op, "desc": desc, "advance": adv})
        elif op == "alu":
            if "expr" not in d:
                _fail("E_LOOP_BODY_FIELD", "missing field 'expr'", path=p + ".expr")
            if alu_index >= 0:
                _fail("E_LOOP_BODY_ORDER", "multiple alu ops in loop body; exactly one supported",
                      path=p)
            alu_index = idx
            parsed.append({"op": "alu", "expr": d["expr"]})
        else:
            _check_keys(d, allowed[op], p, code="E_LOOP_BODY_FIELD", required=("ref",))
            ref = d["ref"]
            if not isinstance(ref, str) or ref not in adv_vars:
                _fail("E_LOOP_ADVANCE_REF",
                      "advance op references undeclared var %r (declared: %s)"
                      % (ref, adv_vars), path=p + ".ref")
            parsed.append({"op": "advance", "ref": ref})
    # 固定形状：tma_load -> alu -> tma_store -> advance（声明顺序）
    expected_ops = ["tma_load", "alu", "tma_store"] + ["advance"] * len(adv_vars)
    got_ops = [b["op"] for b in parsed]
    if got_ops != expected_ops:
        _fail("E_LOOP_BODY_ORDER",
              "body op order %r != required %r (single TMA load -> ALU -> TMA store -> advance...)"
              % (got_ops, expected_ops), path=path,
              hint="P-L2a 语义表只验证了这一固定序列；多段 alu/load/store 需后续模板")
    adv_refs = [b["ref"] for b in parsed if b["op"] == "advance"]
    if adv_refs != adv_vars:
        _fail("E_LOOP_ADVANCE_ORDER",
              "advance op refs %r must follow declared advance order %r"
              % (adv_refs, adv_vars), path=path)
    used_by_tma = set()
    for b in parsed:
        if b["op"] in ("tma_load", "tma_store"):
            used_by_tma.add(b["advance"])
    unused = [v for v in adv_vars if v not in used_by_tma]
    if unused:
        _fail("E_LOOP_ADVANCE_UNUSED",
              "advance var(s) %s never referenced by tma_load/tma_store" % unused,
              path="advance")
    return parsed, parsed[alu_index]["expr"], alu_index


def _parse_predication(raw: Any, *, allow_pending: bool,
                       loop: Dict[str, Any], box_width: int) -> Tuple[Dict[str, Any], List[str]]:
    path = "predication"
    pending: List[str] = []
    if raw is None:
        return {"mode": "none"}, pending
    if isinstance(raw, str):
        raw = {"mode": raw}
    d = _need_dict(raw, path, code="E_LOOP_PRED", what="predication")
    if "mode" not in d:
        _fail("E_LOOP_PRED", "missing field 'mode'", path=path + ".mode")
    mode = d["mode"]
    if not isinstance(mode, str) or mode not in PRED_MODES:
        _fail("E_LOOP_PRED", "predication.mode must be one of %s, got %r"
              % (list(PRED_MODES), mode), path=path + ".mode")
    if mode == "mask":
        _fail("E_LOOP_PRED_UNSUPPORTED",
              "predication mask is reserved/rejected in loop v1 (dynamic mask not in P-L2a)",
              path=path + ".mode", hint="使用 none 或 external_nodes（行切分/尾节点外置）")
    if mode in ("none", "external_nodes"):
        _check_keys(d, {"mode"}, path, code="E_LOOP_PRED")
        return {"mode": mode}, pending
    # tail_box
    if set(d.keys()) - _PRED_KEYS:
        _fail("E_LOOP_PRED", "unknown field(s) for tail_box: %s"
              % ", ".join(sorted(set(d.keys()) - _PRED_KEYS)), path=path)
    if "tail_box_width" not in d:
        _fail("E_LOOP_PRED_TAIL", "tail_box predication needs 'tail_box_width'",
              path=path + ".tail_box_width")
    if not allow_pending:
        _fail("E_LOOP_PENDING",
              "predication mode 'tail_box' is not yet verified for tma_loop_v1 "
              "(needs P-L2a tail probe + guard template); pass allow_pending=True to "
              "parse/inspect only (stays blocked from generation)",
              path=path + ".mode", hint="G4：未验证的尾块谓词不得静默生成")
    if loop["count"]["kind"] != "compile_time":
        _fail("E_LOOP_PRED_COUNT",
              "tail_box predication requires compile_time count (static tail); runtime "
              "argv_u64 count unsupported", path="loop.count.kind")
    tw = _int_in(d["tail_box_width"], 1, box_width, path + ".tail_box_width",
                 code="E_LOOP_PRED_TAIL", what="tail_box_width")
    if tw >= box_width:
        _fail("E_LOOP_PRED_TAIL",
              "tail_box_width=%d must be < box_width=%d (otherwise not a tail)"
              % (tw, box_width), path=path + ".tail_box_width")
    iteration = d.get("iteration", "last")
    if iteration != "last":
        _fail("E_LOOP_PRED_TAIL",
              "only iteration='last' tail_box supported in v1, got %r" % (iteration,),
              path=path + ".iteration")
    pending.append("predication:tail_box")
    return {"mode": "tail_box", "tail_box_width": tw, "iteration": "last"}, pending


def _sync_token(t: Any, path: str) -> str:
    if not isinstance(t, str):
        _fail("E_LOOP_SYNC_TOKEN", "sync token must be string, got %r" % (t,), path=path)
    tok = t.strip().lower()
    if tok not in SYNC_TOKENS:
        _fail("E_LOOP_SYNC_TOKEN", "unknown sync token %r (allowed: %s)"
              % (t, list(SYNC_TOKENS)), path=path)
    return tok


def _parse_sync(raw: Any) -> Dict[str, List[str]]:
    path = "sync"
    if raw is None:
        return {"prologue": [], "per_iter": list(PER_ITER_SYNC_OK),
                "epilogue": list(EPILOGUE_SYNC_OK)}
    d = _need_dict(raw, path, code="E_LOOP_SYNC", what="sync")
    _check_keys(d, _SYNC_KEYS, path, code="E_LOOP_SYNC")
    out: Dict[str, List[str]] = {}
    for seg, p in (("prologue", "sync.prologue"), ("per_iter", "sync.per_iter"),
                   ("epilogue", "sync.epilogue")):
        raw_toks = d.get(seg, [])
        if not isinstance(raw_toks, list):
            _fail("E_LOOP_SYNC", "sync.%s must be list of tokens" % seg, path=p)
        toks = [_sync_token(x, "%s[%d]" % (p, i)) for i, x in enumerate(raw_toks)]
        out[seg] = toks

    # prologue：仅 []（P-L2a 候选探针无 prologue sync；["sync"] 属 P-M1 旧配方，
    # 未在 tma_loop_v1 验证，按 fail-closed 拒绝）
    if tuple(out["prologue"]) not in PROLOGUE_SYNC_OK:
        _fail("E_LOOP_SYNC",
              "sync.prologue must be [] for tma_loop_v1 (P-L2a has no prologue sync), got %r"
              % (out["prologue"],), path="sync.prologue",
              hint="SYNC7+SYNC3 只在 epilogue 收尾；prologue sync 未在 tma_loop_v1 验证")
    # per_iter：只接受 ["load_wait","sync"]；sync7/sync3/sync7_sync3 在循环内未验证
    if tuple(out["per_iter"]) != PER_ITER_SYNC_OK:
        if any(t in ("sync7", "sync3", "sync7_sync3", "sync4") for t in out["per_iter"]):
            _fail("E_LOOP_SYNC_UNVERIFIED",
                  "per-iteration sync %r is not verified for tma_loop_v1 loops "
                  "(SYNC7/SYNC3 only at epilogue); required per_iter=%r"
                  % (out["per_iter"], list(PER_ITER_SYNC_OK)), path="sync.per_iter",
                  hint="循环内 sync7/sync3 待 P-L2a 探针；不得静默生成")
        _fail("E_LOOP_SYNC",
              "sync.per_iter must be ['load_wait','sync'] for tma_loop_v1, got %r"
              % (out["per_iter"],), path="sync.per_iter")
    # epilogue：["sync7_sync3"] 或 ["sync7","sync3"] 归一为 ["sync7_sync3"]
    epi = out["epilogue"]
    if epi == ["sync7", "sync3"]:
        epi = ["sync7_sync3"]
    if tuple(epi) != EPILOGUE_SYNC_OK:
        _fail("E_LOOP_SYNC",
              "sync.epilogue must be ['sync7_sync3'] (SYNC7+SYNC3 at loop end), got %r"
              % (out["epilogue"],), path="sync.epilogue")
    out["epilogue"] = epi
    return out


def _parse_sink(raw: Any, *, allow_pending: bool) -> Tuple[str, List[str]]:
    path = "sink"
    pending: List[str] = []
    if raw is None:
        return "epilogue", pending
    if not isinstance(raw, str) or raw not in ("epilogue", "per_iter"):
        _fail("E_LOOP_SINK", "sink must be 'epilogue' or 'per_iter', got %r" % (raw,),
              path=path)
    if raw == "per_iter":
        if not allow_pending:
            _fail("E_LOOP_PENDING",
                  "sink='per_iter' (TMA store inside loop each iteration) is not yet "
                  "verified for tma_loop_v1; pass allow_pending=True to inspect only",
                  path=path, hint="初版只允许 sink='epilogue'")
        pending.append("sink:per_iter")
    return raw, pending


# ---------------------------------------------------------------------------
# LoopProgram
# ---------------------------------------------------------------------------
class LoopProgram:
    """已校验的 Tile IR 循环程序（不可变语义由 ``to_dict`` deepcopy 保证）。"""

    def __init__(self, data: Dict[str, Any], pending: Tuple[str, ...] = ()) -> None:
        self.data = data
        self.pending = tuple(pending)

    # ---- 便捷属性 ----
    @property
    def template(self) -> str:
        return self.data["template"]

    @property
    def name(self) -> str:
        return self.data["name"]

    @property
    def abi(self) -> Dict[str, Any]:
        return {"name": ABI_NAME, "desc_slots": dict(self.data["desc_slots"])}

    @property
    def tiling(self) -> Dict[str, Any]:
        return dict(self.data["tiling"])

    @property
    def loop(self) -> Dict[str, Any]:
        return copy.deepcopy(self.data["loop"])

    @property
    def count(self) -> Dict[str, Any]:
        return dict(self.data["loop"]["count"])

    @property
    def body(self) -> List[Dict[str, Any]]:
        return copy.deepcopy(self.data["body"])

    @property
    def advance(self) -> List[Dict[str, Any]]:
        return copy.deepcopy(self.data["advance"])

    @property
    def predication(self) -> Dict[str, Any]:
        return dict(self.data["predication"])

    @property
    def sync(self) -> Dict[str, List[str]]:
        return copy.deepcopy(self.data["sync"])

    @property
    def sink(self) -> str:
        return self.data["sink"]

    @property
    def params(self) -> Dict[str, float]:
        return dict(self.data["params"])

    # ---- 序列化 / 校验 ----
    def to_dict(self) -> Dict[str, Any]:
        return copy.deepcopy(self.data)

    def to_json(self) -> str:
        """canonical 序列化（含 name/notes/count/params 值等全部字段，sort_keys）。"""
        return _canonical_json(self.data)

    def canonical_json(self) -> str:
        return self.to_json()

    def canonical_hash(self) -> str:
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()

    def validate(self) -> "LoopProgram":
        fresh = parse_loop(self.to_dict(), allow_pending=bool(self.pending))
        # 规范化结果必须与存储数据一致（防止手工构造绕过 parse）
        if fresh.to_dict() != self.data or fresh.pending != self.pending:
            _fail("E_LOOP_SCHEMA", "LoopProgram data does not match canonical re-parse",
                  path="")
        return self

    def kernel_dict(self) -> Dict[str, Any]:
        """kernel canonical dict：不含 name/notes/count 值/params 值/rows_per_block/符号名。"""
        td = self.data
        adv_names = {a["var"]: i for i, a in enumerate(td["advance"])}
        body_k: List[Dict[str, Any]] = []
        for b in td["body"]:
            if b["op"] in ("tma_load", "tma_store"):
                body_k.append({"op": b["op"], "desc": b["desc"],
                               "advance": adv_names[b["advance"]]})
            elif b["op"] == "alu":
                body_k.append({"op": "alu", "expr": copy.deepcopy(b["expr"])})
            else:
                body_k.append({"op": "advance", "ref": adv_names[b["ref"]]})
        t = td["tiling"]
        return {
            "schema": SCHEMA,
            "template": td["template"],
            "abi": {"name": ABI_NAME, "desc_slots": dict(td["desc_slots"])},
            "tiling": {
                "width": t["width"], "box_width": t["box_width"],
                "row_stride_bytes": t["row_stride_bytes"],
                "in_dtype": t["in_dtype"], "out_dtype": t["out_dtype"],
            },
            "compute": td["compute"],
            "params_slots": sorted(int(k) for k in td["params"].keys()),
            "loop": {k: td["loop"][k] for k in ("kind", "start", "step", "unroll", "depth")},
            "advance": [{"delta_bytes": a["delta_bytes"], "per_iter": a["per_iter"]}
                        for a in td["advance"]],
            "body": body_k,
            "sync": copy.deepcopy(td["sync"]),
            "predication": copy.deepcopy(td["predication"]),
            "sink": td["sink"],
        }

    def kernel_canonical_json(self) -> str:
        return _canonical_json(self.kernel_dict())

    def kernel_hash(self) -> str:
        return hashlib.sha256(self.kernel_canonical_json().encode("utf-8")).hexdigest()

    def kernel_key(self) -> str:
        # 与 TileIR v1 canonical_func_key() 分域：loop:<template>:<sha256(kernel)>
        return "loop:%s:%s" % (self.template, self.kernel_hash())

    def kernel_name(self) -> str:
        return "loop_%s_%s" % (self.template, self.kernel_hash()[:10])

    def elf_name(self) -> str:
        return self.kernel_name() + ".elf"

    def plan_args(self, *, allow_pending: bool = False) -> Dict[str, Any]:
        return loop_plan_args(self, allow_pending=allow_pending)

    def guard_contract(self, *, allow_pending: bool = False) -> Dict[str, Any]:
        return loop_guard_contract(self, allow_pending=allow_pending)

    def generation_blockers(self) -> List[str]:
        return _generation_blockers(self)

    def __repr__(self) -> str:  # pragma: no cover - 调试友好
        return ("LoopProgram(template=%r, name=%r, kernel_key=%r, ready=%s)"
                % (self.template, self.name, self.kernel_key(),
                   not self.generation_blockers()))


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


# ---------------------------------------------------------------------------
# 主解析入口
# ---------------------------------------------------------------------------
def parse_loop(data: Any, *, allow_pending: bool = False) -> LoopProgram:
    """解析/校验 loop program；返回规范化 LoopProgram。

    - dict：完整 JSON program
    - str/bytes：JSON 文本
    - LoopProgram：校验后返回（不重复解析失败状态）
    ``allow_pending=True`` 仅允许 tail_box / sink=per_iter 进入可检视状态，
    这些程序始终带 pending_features 且被 generation 门闩阻断。
    """
    if isinstance(data, LoopProgram):
        return data.validate()
    if isinstance(data, (bytes, bytearray)):
        data = data.decode("utf-8")
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except Exception as exc:
            _fail("E_LOOP_SCHEMA", "invalid JSON: %s" % exc, path="")
    if not isinstance(data, dict):
        _fail("E_LOOP_SCHEMA", "loop program must be JSON object, got %s"
              % type(data).__name__, path="")
    _check_keys(data, _TOP_KEYS, "", code="E_LOOP_SCHEMA")
    if "schema" in data and data["schema"] != SCHEMA:
        _fail("E_LOOP_SCHEMA", "unsupported schema %r (expected %r)"
              % (data["schema"], SCHEMA), path="schema")
    # template / guard_template 别名
    tpl = data.get("template")
    tpl_alias = data.get("guard_template")
    if tpl is not None and tpl_alias is not None and tpl != tpl_alias:
        _fail("E_LOOP_TEMPLATE", "template=%r conflicts with guard_template=%r"
              % (tpl, tpl_alias), path="template")
    tpl = tpl if tpl is not None else tpl_alias
    if tpl is None:
        _fail("E_LOOP_TEMPLATE", "missing field 'template' (or guard_template)",
              path="template")
    if tpl not in SUPPORTED_TEMPLATES:
        _fail("E_LOOP_TEMPLATE",
              "unsupported template %r; supported: %s" % (tpl, list(SUPPORTED_TEMPLATES)),
              path="template", hint="alu_loop_v1 由 kc-elem loopgen 单独设计；本模块当前只建模 tma_loop_v1")
    name = data.get("name")
    if not isinstance(name, str) or not _NAME_RE.match(name) or len(name) > 64:
        _fail("E_LOOP_NAME",
              "name must be identifier [A-Za-z_][A-Za-z0-9_]* (<=64), got %r" % (name,),
              path="name")
    notes = data.get("notes", "")
    if not isinstance(notes, str):
        _fail("E_LOOP_NOTES", "notes must be string, got %s" % type(notes).__name__,
              path="notes")
    if "tiling" not in data:
        _fail("E_LOOP_TILING_FIELD", "missing field 'tiling'", path="tiling")
    tiling = _parse_tiling(data["tiling"])
    comp_raw = data.get("compute", "auto")
    if not isinstance(comp_raw, str) or comp_raw not in COMPUTES:
        _fail("E_LOOP_COMPUTE", "compute must be one of %s, got %r"
              % (list(COMPUTES), comp_raw), path="compute")
    desc_slots = _parse_abi(data)
    if "loop" not in data:
        _fail("E_LOOP_LOOP_FIELD", "missing field 'loop'", path="loop")
    loop = _parse_loop(data["loop"])
    count_slot = loop["count"].get("slot")
    if count_slot is not None and count_slot in desc_slots.values():
        _fail("E_LOOP_COUNT_SLOT",
              "count slot %d collides with descriptor slots %r" % (count_slot, desc_slots),
              path="loop.count.slot")
    advance = _parse_advance(data.get("advance"))
    adv_vars = [a["var"] for a in advance]
    if "body" not in data:
        _fail("E_LOOP_BODY_ORDER", "missing field 'body'", path="body")
    body, expr, _alu_idx = _parse_body(data["body"], adv_vars)
    expr, compute, params = _parse_alu(expr, data, tiling, comp_raw, "body.alu.expr")
    # 回填规范化后的 alu 表达式到 body（保持原顺序）
    for b in body:
        if b["op"] == "alu":
            b["expr"] = expr
    pred, pend_pred = _parse_predication(data.get("predication"), allow_pending=allow_pending,
                                         loop=loop, box_width=tiling["box_width"])
    sync = _parse_sync(data.get("sync"))
    sink, pend_sink = _parse_sink(data.get("sink"), allow_pending=allow_pending)
    pending = tuple(sorted(set(pend_pred + pend_sink)))
    norm: Dict[str, Any] = {
        "schema": SCHEMA,
        "template": tpl,
        "name": name,
        "tiling": tiling,
        "compute": compute,
        "desc_slots": desc_slots,
        "params": params,
        "loop": loop,
        "advance": advance,
        "body": body,
        "sync": sync,
        "predication": pred,
        "sink": sink,
        "notes": notes,
    }
    return LoopProgram(norm, pending)


def validate_loop(data: Any, *, allow_pending: bool = False) -> List[LoopDiagnostic]:
    """校验但不抛异常：返回诊断列表（空列表=合法；当前实现首错即停）。"""
    try:
        parse_loop(data, allow_pending=allow_pending)
    except LoopIRError as exc:
        return list(exc.diagnostics)
    return []


def serialize_loop(data: Any, *, allow_pending: bool = False) -> str:
    return parse_loop(data, allow_pending=allow_pending).to_json()


# ---------------------------------------------------------------------------
# 顶层便利函数（canonical key 等）
# ---------------------------------------------------------------------------
def loop_canonical_json(program: Any, *, allow_pending: bool = False) -> str:
    return parse_loop(program, allow_pending=allow_pending).canonical_json()


def loop_canonical_hash(program: Any, *, allow_pending: bool = False) -> str:
    return parse_loop(program, allow_pending=allow_pending).canonical_hash()


def loop_kernel_canonical(program: Any, *, allow_pending: bool = False) -> Dict[str, Any]:
    return parse_loop(program, allow_pending=allow_pending).kernel_dict()


def loop_kernel_hash(program: Any, *, allow_pending: bool = False) -> str:
    return parse_loop(program, allow_pending=allow_pending).kernel_hash()


def loop_kernel_key(program: Any, *, allow_pending: bool = False) -> str:
    return parse_loop(program, allow_pending=allow_pending).kernel_key()


def loop_kernel_name(program: Any, *, allow_pending: bool = False) -> str:
    return parse_loop(program, allow_pending=allow_pending).kernel_name()


def loop_elf_name(program: Any, *, allow_pending: bool = False) -> str:
    return parse_loop(program, allow_pending=allow_pending).elf_name()


# ---------------------------------------------------------------------------
# 生成门闩 / plan args / guard 契约
# ---------------------------------------------------------------------------
def _generation_blockers(prog: LoopProgram) -> List[str]:
    blockers: List[str] = []
    if not TMA_LOOP_V1_DEVICE_VERIFIED:
        blockers.append("P-L2a device probe not passed for template tma_loop_v1 "
                        "(TMA_LOOP_V1_DEVICE_VERIFIED=False)")
    if not TMA_LOOP_V1_GUARD_REGISTERED:
        blockers.append("guard template tma_loop_v1 not registered / no ELF SHA allowlist "
                        "(TMA_LOOP_V1_GUARD_REGISTERED=False)")
    for feat in prog.pending:
        blockers.append("pending feature not device-verified: %s" % feat)
    return blockers


def assert_generation_ready(program: Any, *, allow_pending: bool = False) -> LoopProgram:
    """生成前门闩：P-L2a 真机证据 + guard 模板登记 + 无 pending 特性，缺一即拒绝。"""
    prog = parse_loop(program, allow_pending=allow_pending)
    blockers = _generation_blockers(prog)
    if blockers:
        _fail("E_LOOP_NOT_READY",
              "tma_loop_v1 generation blocked: " + "; ".join(blockers),
              path="", hint="fail-closed：先完成 P-L2a 真机 PASS（kc-asm）、"
                            "guard 模板/SHA 登记（kc-guard2），再由生成后端接线")
    return prog


def loop_plan_args(program: Any, *, allow_pending: bool = False) -> Dict[str, Any]:
    """给 GC/lowering/plan 的循环节点参数（含 ABI、门闩状态与 blockers）。

    仅构造 plan 参数/接口描述，不写 ELF、不改 plan/GC。未通过 P-L2a/guard 前
    ``generation_ready=False``，调用方必须 fail-closed（不得执行）。
    """
    prog = parse_loop(program, allow_pending=allow_pending)
    t = prog.tiling
    blockers = _generation_blockers(prog)
    return {
        "schema": SCHEMA,
        "template": prog.template,
        "name": prog.name,
        "abi": prog.abi,
        "abi_descriptors": {
            "a": {"slot": ABI_DESC_SLOTS["a"], "k_arg_raw": ABI_K_ARG_RAW[0]},
            "c": {"slot": ABI_DESC_SLOTS["c"], "k_arg_raw": ABI_K_ARG_RAW[1]},
        },
        "count": {
            "kind": prog.count["kind"],
            "slot": ABI_COUNT_SLOT,
            "k_arg_raw": ABI_K_ARG_RAW[2],
            "value": prog.count.get("value"),
            "kernel_key_includes_value": False,
            "immediate_or_arg": "u64@slot4",
        },
        "k_arg_raw": list(ABI_K_ARG_RAW),
        "tiling": {
            "rows_per_block": t["rows_per_block"],
            "width": t["width"],
            "box_width": t["box_width"],
            "row_stride_bytes": t["row_stride_bytes"],
            "in_dtype": t["in_dtype"],
            "out_dtype": t["out_dtype"],
            "in_elem": DTYPE_ELEM[t["in_dtype"]],
            "out_elem": DTYPE_ELEM[t["out_dtype"]],
            "in_stride_elems": t["row_stride_bytes"] // DTYPE_ELEM[t["in_dtype"]],
            "out_stride_elems": t["row_stride_bytes"] // DTYPE_ELEM[t["out_dtype"]],
        },
        "advance": prog.advance,
        "loop": prog.loop,
        "compute": prog.data["compute"],
        "params": prog.params,
        "sync": prog.sync,
        "predication": prog.predication,
        "sink": prog.sink,
        "device_verified": bool(TMA_LOOP_V1_DEVICE_VERIFIED),
        "guard_registered": bool(TMA_LOOP_V1_GUARD_REGISTERED),
        "pending_features": list(prog.pending),
        "generation_ready": len(blockers) == 0,
        "blockers": blockers,
        "canonical_hash": prog.canonical_hash(),
        "kernel_hash": prog.kernel_hash(),
        "kernel_key": prog.kernel_key(),
        "kernel_name": prog.kernel_name(),
        "elf_name": prog.elf_name(),
    }


def loop_guard_contract(program: Any = None, *, allow_pending: bool = False) -> Dict[str, Any]:
    """给 kc-guard2 的模板契约（静态字段 + 可选 program 期望值）。

    contract 状态：proposed_pending_p_l2a（设备未验证，guard 不得放行）。
    """
    prog: Optional[LoopProgram] = None
    if program is not None:
        prog = parse_loop(program, allow_pending=allow_pending)
    contract: Dict[str, Any] = {
        "schema": SCHEMA,
        "template": TEMPLATE,
        "abi": ABI_NAME,
        "status": "proposed_pending_p_l2a",
        "device_verified": bool(TMA_LOOP_V1_DEVICE_VERIFIED),
        "guard_registered": bool(TMA_LOOP_V1_GUARD_REGISTERED),
        "abi_contract": {
            "desc_slots": dict(ABI_DESC_SLOTS),
            "kernel_abi": {
                "sreg": 32, "vreg": 16, "dsmem": 128,
                "control_raw": "0x2630", "mode_raw": "0x18", "info_word2": 7,
            },
            "count": {"kind": "u64", "slot": ABI_COUNT_SLOT,
                      "k_arg_raw": ABI_K_ARG_RAW[2], "words": [4, 5]},
            "k_arg_raw": list(ABI_K_ARG_RAW),
            "descriptor_windows": {"a": "0x0000", "c": "0x2000 (candidate, unverified)"},
            "binding": "c00/50 low=0x800+slot + c00/20 low=0x20800+slot (stock DemoAdd form)",
            "forbidden": [
                "count@slot8 (StreamSync=14)",
                "3-descriptor A/B/C or C@slot6 and C@slot4 for this template",
                "reusing stock counted_loop_v1 / tma_pointwise_v1 / multi_tma_pass_v1/v2",
                "d4c/06 as branch/barrier/marker; d54; f00; d02/06; new d00 control semantics "
                "(d00/13 remains counter read/write only)",
                "self-invented d00 counter arithmetic",
                "c00 binding beyond verified slots; reloading descriptors without new ABI probe",
            ],
            "candidate_unverified": [
                "C@slot2 -> window 0x2000",
                "loop a00/a20 TMA coordinate advance via offset vregs (602/14)",
                "epilogue SYNC7+SYNC3 drains all loop stores",
                "count>1 produces count distinct output rows",
            ],
        },
        "tiling_contract": {
            "box_width_max": MAX_BOX_WIDTH,
            "width_max": MAX_WIDTH,
            "rows_per_block_max": MAX_ROWS_PER_BLOCK,
            "row_stride_elems_max": MAX_STRIDE_ELEMS,
            "row_stride_bytes_alignment": "row alias base (r*row_stride_bytes) must be 16B aligned "
                                          "for a/c (kc-elem row_fallback E_ROW_ALIGN precedent)",
            "dtypes": list(DTYPES),
            "box_le_width": True,
        },
        "template_recipe": {
            "count_instructions": [
                "d02/13 low=0x6004 (init u64@slot4 <=> .k_arg 0x0304/0x0306)",
                "d44/02 early-exit branch (s247 condition, PC base) after copyKernel prologue, "
                "before descriptor binding/loop",
                "d02/13 low=0xc004 (per-iteration increment of s250 count)",
                "d4c/02 reg=fa (back-edge; not d4c/06)",
            ],
            "prologue_recipe": "copyKernel counter prologue -> d44/02 early-exit -> c00 bind "
                               "pairs A/C -> lane ramp + offset/stride setup -> loop label",
            "body_recipe": "a00 load A (offset A vreg) -> d60/01 b5l=4 (load wait) -> ALU "
                           "-> d60/01 b5l=1 (ALU->store sync) -> a20 store C (offset C vreg) "
                           "-> advance both offset vregs A=v4/C=v5 (602/14 add stride_bytes; "
                           "one shared advance var advances both or separate vars) -> "
                           "copyKernel counter tail",
            "sync_recipe": {"prologue": [[]],
                            "per_iter": list(PER_ITER_SYNC_OK),
                            "epilogue": list(EPILOGUE_SYNC_OK)},
            "tail_recipe": "SYNC7(1,0,0,7)+SYNC3(2,0,0,3) only at epilogue, immediately "
                           "followed by stock fixed-length segment terminator d4c/06",
            "tma_note": "no new ISA encoding; only existing instructions in verified order; "
                        "P-L2a probe (task-87) must pass before use",
        },
        "probe_bounds_p_l2a": {
            "kernel_module": "tools/xmnpu_p2_tmaloop.py (ProbeTmaLoopF32, local candidate)",
            "width": 512, "box_width": 512,
            "row_stride_bytes_max": 8192, "row_stride_bytes_align": 4,
            "count_local_probe": "1..4 (plan gen_plan); kernel accepts runtime u64@slot4",
            "note": "schema accepts general box<=512/width<=65535/stride<=TileIR v1 stride "
                    "bound; generated backend/guard must further restrict to verified probe "
                    "bounds (width=512, stride<=8192, 4B align) until new probes pass",
        },
        "predication_contract": {
            "supported": ["none", "external_nodes"],
            "pending": ["tail_box (requires compile_time count + P-L2a tail probe)"],
            "rejected": ["mask (reserved)"],
        },
        "sink_contract": {"supported": ["epilogue"], "pending": ["per_iter"]},
        "loop_contract": {
            "kind": "counted", "start": 0, "step": 1, "unroll": 1, "depth": 0,
            "nesting": "single loop only (depth=0)",
            "count_kinds": ["compile_time", "argv_u64@slot4"],
            "advance": "list of {var, delta_bytes, per_iter=true}; body advance ops in declared order",
        },
        "canonical_key_contract": {
            "namespace": "loop:<template>:<sha256(kernel_canonical_json)>",
            "kernel_name": "loop_<template>_<sha256[:10]>",
            "elf_name": "loop_<template>_<sha256[:10]>.elf",
            "kernel_key_includes": ["template", "abi/desc_slots", "dtypes", "width",
                                    "box_width", "row_stride_bytes", "compute",
                                    "body op order + normalized expr", "advance delta/per_iter",
                                    "sync recipe", "predication shape", "sink",
                                    "params slots (not values)"],
            "kernel_key_excludes": ["name", "notes", "count kind/value", "params values",
                                    "rows_per_block", "loop var / advance var names",
                                    "buffer VA/len", "node id", "plan arg values"],
            "separate_from": "TileIR v1 canonical_func_key() (different namespace/prefix)",
        },
        "static_checks": [
            "parse/validate LoopProgram schema + ABI + tiling + body order + expr via TileIR v1",
            "canonical round-trip: serialize_loop(parse(x)) == parse(x).to_json()",
            "kernel key independent of count value/runtime args, plan args hash distinct",
            "generation gate assert_generation_ready raises E_LOOP_NOT_READY while pending",
            "existing TileIR v1 / row_fallback / frozen plan sha unchanged",
        ],
        "negative_tests": [
            "E_LOOP_ABI_SLOT: count slot 8; desc_slots c=6 / c=4; desc role b=4",
            "E_LOOP_COUNT_SLOT: count slot != 4",
            "E_LOOP_TILING_BOX/STRIDE: box>512, box>width, stride<width, stride not divisible/too wide",
            "E_LOOP_BODY_ORDER/OP: missing load/wait/sync/etc, swapped order, unknown op",
            "E_LOOP_EXPR*: no load, tensor b, rowparam, param slot!=6/7, unsupported op, missing/unused params",
            "E_LOOP_PRED*: mask rejected, unknown mode, tail_box without allow_pending (E_LOOP_PENDING), "
            "tail_box with runtime count (E_LOOP_PRED_COUNT), tail>=box",
            "E_LOOP_SYNC*: per-iter sync7/sync3 unverified, missing epilogue sync7+sync3, bad tokens",
            "E_LOOP_SINK: per_iter pending/rejected",
            "E_LOOP_ADVANCE*: missing/empty, per_iter false, undeclared ref, wrong order, unused, duplicate",
            "E_LOOP_PENDING: pending feature never generation_ready",
            "E_LOOP_NOT_READY: assert_generation_ready while device/guard flags false or pending",
        ],
        "sha_policy": "new template namespace only; do not extend stock counted_loop_v1/"
                      "tma_pointwise_v1/multi_tma_pass_v1/v2 allowlists; separate ELF SHA "
                      "allowlist entry after P-L2a PASS + guard registration; existing "
                      "plans/ELFs unchanged until explicit opt-in path lands",
        "pending_evidence": [
            "P-L2a tma_loop_v1 probe PASS (kc-asm task-87; ABI [0x0300,0x0302,0x0304])",
            "guard template + negative tests + SHA allowlist (kc-guard2)",
            "generated backend xmnpu_tileir_loopgen.py (kc-elem) consuming this module",
        ],
    }
    if prog is not None:
        contract["expected"] = {
            "name": prog.name,
            "kernel_key": prog.kernel_key(),
            "kernel_name": prog.kernel_name(),
            "elf_name": prog.elf_name(),
            "canonical_hash": prog.canonical_hash(),
            "kernel_hash": prog.kernel_hash(),
            "epoch_elf_bytes": None,
            "blockers": _generation_blockers(prog),
        }
    return contract


# ---------------------------------------------------------------------------
# 示例
# ---------------------------------------------------------------------------
def example_loop() -> Dict[str, Any]:
    """P-L2a 候选行循环（f32, width=512, 2 描述符 A@0/C@2, count u64@4；对齐 kc-asm 探针）."""
    return {
        "schema": SCHEMA,
        "template": TEMPLATE,
        "name": "ProbeTmaLoopF32",
        "tiling": {
            "rows_per_block": 1,
            "width": 512,
            "box_width": 512,
            "row_stride_bytes": 2048,
            "in_dtype": "f32",
            "out_dtype": "f32",
        },
        "compute": "f32",
        "desc_slots": {"a": 0, "c": 2},
        "params": {},
        "loop": {
            "var": "i",
            "kind": "counted",
            "count": {"kind": "argv_u64", "slot": 4},
            "start": 0, "step": 1, "unroll": 1, "depth": 0,
        },
        "advance": [{"var": "row_off", "delta_bytes": 2048, "per_iter": True}],
        "body": [
            {"op": "tma_load", "desc": "a", "advance": "row_off"},
            {"op": "alu", "expr": {"op": "add",
                                    "a": {"op": "load", "tensor": "a"},
                                    "b": {"op": "const", "value": 1.0}}},
            {"op": "tma_store", "desc": "c", "advance": "row_off"},
            {"op": "advance", "ref": "row_off"},
        ],
        "sync": {"prologue": [], "per_iter": ["load_wait", "sync"],
                 "epilogue": ["sync7_sync3"]},
        "predication": {"mode": "none"},
        "sink": "epilogue",
        "notes": "P-L2a candidate (kc-asm task-87): TMA-in-loop row loop, 2 desc A@0/C@2 "
                 "+ u64 count@4",
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _print_json(obj: Any) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True))


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="xmnpu Tile IR loop/predication schema validator (offline, task-90)")
    ap.add_argument("--example", action="store_true", help="validate the P-L2a example")
    ap.add_argument("--validate", metavar="FILE", help="validate loop program JSON file ('-' = stdin)")
    ap.add_argument("--guard-contract", action="store_true", help="print guard contract")
    ap.add_argument("--plan-args", action="store_true", help="print plan args (for --example/--validate)")
    ap.add_argument("--allow-pending", action="store_true",
                    help="allow parsing pending features (still generation-blocked)")
    args = ap.parse_args(argv)
    try:
        prog: Optional[LoopProgram] = None
        if args.validate is not None:
            if args.validate == "-":
                text = sys.stdin.read()
            else:
                with open(args.validate, "r", encoding="utf-8") as fh:
                    text = fh.read()
            import io
            prog = parse_loop(text, allow_pending=args.allow_pending)
        elif args.example or args.guard_contract:
            prog = parse_loop(example_loop(), allow_pending=args.allow_pending)
        else:
            ap.print_help()
            return 0
        if args.validate is not None and not args.guard_contract and not args.plan_args:
            _print_json({"ok": True, "template": prog.template, "name": prog.name,
                         "canonical_hash": prog.canonical_hash(),
                         "kernel_key": prog.kernel_key(),
                         "kernel_name": prog.kernel_name(),
                         "pending_features": list(prog.pending),
                         "generation_ready": not prog.generation_blockers(),
                         "blockers": prog.generation_blockers(),
                         "program": prog.to_dict()})
        if args.guard_contract:
            _print_json(loop_guard_contract(prog, allow_pending=args.allow_pending))
        elif args.plan_args:
            _print_json(loop_plan_args(prog, allow_pending=args.allow_pending))
        elif args.example:
            _print_json({"program": prog.to_dict(),
                         "canonical_hash": prog.canonical_hash(),
                         "kernel_key": prog.kernel_key(),
                         "kernel_name": prog.kernel_name(),
                         "plan_args": loop_plan_args(prog, allow_pending=args.allow_pending)})
        return 0
    except LoopIRError as exc:
        _print_json({"ok": False, "diagnostics": [d.to_dict() for d in exc.diagnostics]})
        return 2


if __name__ == "__main__":
    sys.exit(main())
