#!/usr/bin/env python3
"""xmnpu TileIR P2 LoopGen (task-91, S2, offline).

Compile-time loop expansion and the first counted-loop template backend
(``alu_loop_v1``).  The module is deliberately narrow and fail-closed:

* ``alu_loop_v1`` emits **exactly** the P-M1-loop skeleton that was device-
  verified once (2026-12-22 06:20, len=8, block=128,1,1, dispatch=1,1,1,
  traversal=1): stock ``copyKernel`` counted loop (u64 length in arg slot 4,
  d02/13 low 0x6004/0xc004, d4c/02 back-edge, d44/02 early-exit, s247
  epilogue) with:
    - 3-word pre-prologue: ``movi_v(4, init_bits); movi_v(12, step_bits); sync``
    - 3-word pre-store hook: ``vec_binary(0x01, reg=4, src_a=4, src_b=12); sync;
      vec_move_512(reg=0, src=4)``
  No new instruction encoding, no new d00 semantics, no new sync combination
  is introduced.  ``init_bits``/``step_bits`` only vary the two ``movi_v``
  immediates (default 0 / 0x3f800000 reproduces the P-M1 ELF byte for byte).
* ``tma_loop_v1`` is fail-closed: :func:`supports` returns False and compiling
  it raises ``E_TMA_LOOP_UNVERIFIED`` until a corrected P-L2a device PASS and
  a new guard template contract exist.  The frozen P-L2a probe (task-87)
  FAILED on device (2026-12-22 12:16, c all-zero): offline root cause is that
  it only emitted the two ``c00/50`` + ``c00/20`` descriptor binds and then
  issued ``a00``/``a20`` directly.  ``a00``/``a20`` only move SMEM window tiles
  to/from vector registers; stock DemoAdd / ``t_add_f32_512`` additionally
  emit a per-descriptor setup/config block after each bind (``d20/01``,
  ``d00/23``, ``d60/02 b5l=1``, ``d00/20``, ``d00/21``, ``702/01``,
  ``502/00`` (OP50), ``702/04``, ``d20/00`` ... and ``c00/30`` in other
  kernels) plus the ``f00`` (A/B load issue) and ``f10`` (C store issue)
  triggers before/after the body.  Without ``f00`` the A window reads zero;
  without ``f10`` the C window is never written back to GMEM.  The draft
  generator below still reproduces the failed frozen bytes for forensic
  comparison only (``device_verified``/``guard_registered`` are always False;
  ``allow_unverified=True`` is the only offline escape hatch).
* :func:`compile_loop` with a :class:`xmnpu_tilegen.TileProgram` delegates to
  ``compile_tile_program(..., loops_mode="expand")`` unchanged, so default
  plans / canonical keys are untouched.
* Tiling validation mirrors the row_fallback alignment rule (``E_ROW_ALIGN``):
  a row-alias width in bytes must be 16B aligned and a loop advance must stay
  contiguous in the P-M1 f32 stride-4 model.

This generator does not register its ELFs with guard; generated ELFs must be
reviewed by kc-guard2 before any device run (see notes/xmnpu-p2-loopgen.md).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import xmnpu_asm as A
import xmnpu_tileir as T
import xmnpu_tilegen as TG

# kc-ir task-90 interface module (xmnpu_tileir_loop.py).  Imported read-only:
# loopgen never mutates its constants/flags; tma_loop_v1 stays fail-closed
# here until P-L2a device PASS + guard template registration.
try:  # pragma: no cover - the module is present in-tree since task-90 (11:27)
    import xmnpu_tileir_loop as TL
except Exception:  # pragma: no cover
    TL = None

LOOPGEN_VERSION = "p2-loopgen-s2"

#: known templates (only alu_loop_v1 is enabled; tma_loop_v1 is blocked)
TEMPLATES = ("alu_loop_v1", "tma_loop_v1")
SUPPORTED_TEMPLATES = ("alu_loop_v1",)

#: device-verified ABI / skeleton anchors (P-M1-loop, task-75 stage 2)
ALU_LOOP_ABI = "alu_vmem_loop_u64_slot4"
TMA_LOOP_ABI_CANDIDATE = "tma_loop_u64_slot4_3desc_candidate"
ALU_LOOP_BASELINE_SHA256 = (
    "6502085dd8f78a51cc0e60b8126d295fb33d1b1cd29bd849a52f6763d8a22ba2"
)
ALU_LOOP_BASELINE_KERNEL = "aluLoopProbe"
ALU_LOOP_BASELINE_MODULE = "kc.alu.loop.mida"
ALU_LOOP_WORDS = 48
ALU_LOOP_TEXT_BYTES = ALU_LOOP_WORDS * 8
ALU_LOOP_ELF_BYTES = 1696
ALU_LOOP_COUNT_SLOT = 4
ALU_LOOP_COUNT_KIND = "u64_argv4"
ALU_LOOP_DEFAULT_LEN = 8
ALU_LOOP_MAX_LEN = 1024          # P-M1 probe buffer: 4096B = 1024 * f32
ALU_LOOP_BUF_BYTES = 4096
ALU_LOOP_LAUNCH = {
    "block": (128, 1, 1),
    "dispatch": (1, 1, 1),
    "traversal": 1,
    "shared": 0x20000,
}
#: arg raw (k_arg) used by P-M1: slots 0/2/4 as u64 pointers
ALU_LOOP_K_ARG = A.make_arg([0, 2, 4], dtype=3)
#: P-M1 argument order: out, in, u64 count (count must live in slot 4)
ALU_LOOP_PLAN_ARG_ORDER = ("out", "in", "count_u64_slot4")
ALU_LOOP_SYNC_PROLOGUE = "d60 b4=1 low=0 reg=0 b5l=1"
ALU_LOOP_SYNC_HOOK = "d60 b4=1 low=0 reg=0 b5l=1"
ALU_LOOP_ALU_HOOK = "602/01 reg=4 src_a=4 src_b=12 low=0x2104 mode=1"
ALU_LOOP_MOVE_HOOK = "512 reg=0 src=4 hi16=0 b5l=0xf"
ALU_LOOP_DEFAULT_INIT_BITS = 0x00000000
ALU_LOOP_DEFAULT_STEP_BITS = 0x3F800000
#: loopgen-owned canonical schema for alu_loop_v1 (independent from kc-ir's
#: ``xmnpu-tileir-loop-v1``; kc-ir task-90 models tma_loop_v1 only).
ALU_LOOP_SCHEMA = "xmnpu-tileir-loop-alu-v1"
#: set True only after kc-guard2 registers the alu_loop_v1 template / SHAs.
ALU_LOOP_GUARD_REGISTERED = False

#: ``tma_loop_v1`` stays blocked until both conditions are met.
TMA_LOOP_VERIFIED = False
TMA_LOOP_BLOCKERS: Tuple[str, ...] = (
    "P-L2a TMA-in-loop device probe FAILED (2026-12-22 12:16, c output "
    "all-zero vs expected): offline root cause = probe emitted only the "
    "c00/50+c00/20 descriptor binds and then a00/a20; it omitted the stock "
    "per-descriptor TMA setup/config block (d20/01, d00/23, d60/02 b5l=1, "
    "d00/20, d00/21, 702/01, 502/00 (OP50), 702/04, d20/00, c00/30 in other "
    "kernels) and the f00 (load issue) / f10 (store issue) triggers; a00/a20 "
    "only move SMEM window tiles <-> vregs.  A corrected probe (task-93 "
    "P-L2a v2) with full stock TMA setup and fresh SHA/guard review is "
    "pending; the draft generator stays fail-closed.",
    "guard template contract `tma_loop_v1` is not registered (task-92 "
    "exact-SHA contract is retired/fail-closed after the device FAIL); a new "
    "contract is needed after a corrected probe PASSes",
)
#: P-L2a candidate ABI (NOT verified; kept in docstrings/notes only)
TMA_LOOP_CANDIDATE_KARG = "000302030403060400000000"  # placeholder, never emitted

# ---------------------------------------------------------------------------
# tma_loop_v1 offline draft generator (task-87 / P-L2a frozen bytes)
# ---------------------------------------------------------------------------
#: P-L2a frozen ELF (task-87, 12:08): 49 source words / 64 padded words (512B
#: text) / 2040B ELF.  Device run at 12:16 FAILED (c buffer all-zero), so this
#: generator stays offline-only (fail-closed via TMA_LOOP_VERIFIED=False).
TMA_LOOP_BASELINE_SHA256 = (
    "3bc935fea2056d05cdfce92e67db812aa572fcf470f0c3276a093ed4b80500f6"
)
TMA_LOOP_BASELINE_PLAN_SHA256 = (
    "1630b95a39172dd33333b6029f25c405c43a994679fe6068dd3e500e61ddf5da"
)
TMA_LOOP_BASELINE_KERNEL = "ProbeTmaLoopF32"
TMA_LOOP_BASELINE_MODULE = "probe_p2_tmaloop.mida"
TMA_LOOP_WORDS = 49
TMA_LOOP_PADDED_WORDS = 64
TMA_LOOP_TEXT_BYTES = 512
TMA_LOOP_ELF_BYTES = 2040
TMA_LOOP_WIDTH = 512
TMA_LOOP_DEFAULT_STRIDE_BYTES = 2048
TMA_LOOP_DEFAULT_ADDEND_BITS = 0x3F800000
TMA_LOOP_WINDOW_BYTES = 0x2000
TMA_LOOP_C_BASE = 0x2000
TMA_LOOP_D4C06_WORD = 0xD4C00F0600000000
TMA_LOOP_D4C06_INDEXES = (28, 44)
TMA_LOOP_NOP_WORD = 0xD400000000000000
TMA_LOOP_COUNT_SLOT = 4
TMA_LOOP_SCHEMA = "xmnpu-tileir-loop-tma-v1"
TMA_LOOP_V1_ABI = A.make_abi(32, 16, 128, control_raw=0x2630, mode_raw=0x18)
TMA_LOOP_V1_INFO = A.make_info(7)
TMA_LOOP_K_ARG = A.make_arg_raw([0x0300, 0x0302, 0x0304])

ALU_LOOP_NEGATIVES = (
    "count slot8 (word11 0x6008 / word32 0xc008)",
    "u32 len / dummy-arg count (StreamSync=14 in P-M1 probes)",
    "hand-crafted d00 loop forms",
    "d4c/02 back-edge target != body entry (P-M1: 33-13=20)",
    "d44/02 early-exit target != epilogue (P-M1: target 34)",
    "non d60/01 sync inside body / body sync7+sync3 / sync4 / TMA ops",
    "TMA descriptors or a00/a20/c00 in ALU-only loop body",
    "altered load/store/meta/arg fields, non-48w text, non-zero NOP padding",
    "changed plan arg order (must be out, in, u64 count) or TMA args",
    "row_fallback + loop on the same node",
)


class LoopGenError(Exception):
    """Structured LoopGen error with a stable diagnostic code."""

    def __init__(self, code: str, detail: str = ""):
        self.code = code
        self.detail = detail
        super().__init__("%s: %s" % (code, detail) if detail else code)


# ---------------------------------------------------------------------------
# data model
# ---------------------------------------------------------------------------
@dataclass
class LoopCount:
    kind: str = ALU_LOOP_COUNT_KIND
    slot: int = ALU_LOOP_COUNT_SLOT
    value: Optional[int] = None  # plan/device length; None => caller/default 8

    def resolve(self, override: Optional[int] = None) -> int:
        n = self.value if override is None else override
        if n is None:
            n = ALU_LOOP_DEFAULT_LEN
        if isinstance(n, bool) or not isinstance(n, int):
            raise LoopGenError("E_LOOP_COUNT_VALUE",
                               "count value must be int, got %r" % (n,))
        if not (1 <= n <= ALU_LOOP_MAX_LEN):
            raise LoopGenError(
                "E_LOOP_COUNT_VALUE",
                "count value %r out of P-M1 range [1, %d]"
                % (n, ALU_LOOP_MAX_LEN))
        return n


@dataclass
class LoopTiling:
    rows: int = 1
    width: int = ALU_LOOP_DEFAULT_LEN
    elem_bytes: int = 4
    in_dtype: str = "f32"
    out_dtype: str = "f32"
    row_stride_bytes: Optional[int] = None


@dataclass
class AluHook:
    init_bits: int = ALU_LOOP_DEFAULT_INIT_BITS
    step_bits: int = ALU_LOOP_DEFAULT_STEP_BITS


@dataclass
class LoopSpec:
    template: str = "alu_loop_v1"
    abi: str = ALU_LOOP_ABI
    count: LoopCount = field(default_factory=LoopCount)
    tiling: LoopTiling = field(default_factory=LoopTiling)
    alu: AluHook = field(default_factory=AluHook)
    advance: Dict[str, Any] = field(default_factory=lambda: {"kind": "none"})
    predication: Dict[str, Any] = field(default_factory=lambda: {"kind": "none"})
    row_fallback: bool = False
    loop_var: str = "i"
    depth: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "template": self.template,
            "abi": self.abi,
            "count": {"kind": self.count.kind, "slot": self.count.slot,
                      "value": self.count.value},
            "tiling": {
                "rows": self.tiling.rows, "width": self.tiling.width,
                "elem_bytes": self.tiling.elem_bytes,
                "in_dtype": self.tiling.in_dtype,
                "out_dtype": self.tiling.out_dtype,
                "row_stride_bytes": self.tiling.row_stride_bytes,
            },
            "alu": {"init_bits": self.alu.init_bits,
                    "step_bits": self.alu.step_bits},
            "advance": dict(self.advance),
            "predication": dict(self.predication),
            "row_fallback": bool(self.row_fallback),
            "loop_var": self.loop_var,
            "depth": self.depth,
        }


@dataclass
class LoopEmit:
    """Result of compiling a single tempo (``alu_kernel``) loop."""

    template: str
    abi: str
    loops_mode: str
    kernel_name: str
    module_name: str
    k_arg: bytes
    extra: Dict[str, Any]
    elf_name: str
    elf_bytes: bytes
    elf_sha256: str
    spec: LoopSpec
    notes: List[str] = field(default_factory=list)

    def plan_args(self, length: Optional[int] = None,
                  out_name: str = "out", in_name: str = "in") -> List[str]:
        """P-M1-compatible plan ``arg=`` list (out, in, u64 count)."""
        return alu_loop_plan_args(self.spec.count.resolve(length),
                                  out_name=out_name, in_name=in_name)

    def interpret(self, length: Optional[int] = None,
                  buf_bytes: int = ALU_LOOP_BUF_BYTES) -> bytes:
        return interpret_alu_loop(self.spec, count=length, buf_bytes=buf_bytes)

    # ---- kc-ir task-90 aligned canonical / plan_args / guard contract ----
    def kernel_dict(self) -> Dict[str, Any]:
        """Canonical kernel view (excludes count value, names, elf bytes)."""
        t = self.spec.tiling
        a = self.spec.alu
        return {
            "schema": ALU_LOOP_SCHEMA,
            "source": "xmnpu_tileir_loopgen",
            "template": self.template,
            "abi": {"name": self.abi, "desc_slots": {},
                    "count_slot": ALU_LOOP_COUNT_SLOT},
            "tiling": {"width": t.width, "in_dtype": t.in_dtype,
                       "out_dtype": t.out_dtype, "elem_bytes": t.elem_bytes},
            "alu": {"init_bits": a.init_bits, "step_bits": a.step_bits},
            "loop": {"kind": "counted", "start": 0, "step": 1, "unroll": 1,
                     "depth": 0},
            "count": {"kind": "argv_u64", "slot": ALU_LOOP_COUNT_SLOT},
            "kernel": {"symbol": self.kernel_name, "module": self.module_name,
                       "words": ALU_LOOP_WORDS, "k_arg": self.k_arg.hex(),
                       "k_abi": "101000002026000018000000",
                       "k_info": "000000000000000004040000"},
        }

    def canonical_json(self) -> str:
        return json.dumps(self.kernel_dict(), sort_keys=True,
                          separators=(",", ":"), ensure_ascii=True)

    def kernel_hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    def canonical_key(self) -> str:
        # namespace matches kc-ir's ``loop:<template>:<sha256>`` convention.
        return "loop:%s:%s" % (self.template, self.kernel_hash())

    def plan_args_dict(self, length: Optional[int] = None,
                       out_name: str = "out",
                       in_name: str = "in") -> Dict[str, Any]:
        """kc-ir ``loop_plan_args``-shaped dict (alu_loop_v1 subset + note)."""
        t = self.spec.tiling
        a = self.spec.alu
        args = self.plan_args(length=length, out_name=out_name,
                              in_name=in_name)
        n = self.spec.count.resolve(length)
        key = self.canonical_key()
        return {
            "schema": ALU_LOOP_SCHEMA,
            "source": "xmnpu_tileir_loopgen",
            "template": self.template,
            "name": "AluLoop",
            "abi": {"name": self.abi, "desc_slots": {}},
            "abi_descriptors": {},
            "count": {"kind": "argv_u64", "slot": ALU_LOOP_COUNT_SLOT,
                      "k_arg_raw": "0x0304", "value": None,
                      "kernel_key_includes_value": False,
                      "immediate_or_arg": "u64@slot4"},
            "k_arg_raw": [self.k_arg.hex()],
            "k_arg": self.k_arg.hex(),
            "args": list(args),
            "tiling": {"width": t.width, "rows": t.rows,
                       "in_dtype": t.in_dtype, "out_dtype": t.out_dtype,
                       "elem_bytes": t.elem_bytes},
            "alu": {"init_bits": a.init_bits, "step_bits": a.step_bits},
            "loop": {"kind": "counted", "var": self.spec.loop_var,
                     "start": 0, "step": 1, "unroll": 1, "depth": 0},
            "advance": [],
            "compute": "f32",
            "params": {},
            "sync": {"prologue": ["sync"], "per_iter": ["sync"],
                     "epilogue": []},
            "predication": {"mode": "none"},
            "sink": "vmem",
            "device_verified": self.elf_sha256 == ALU_LOOP_BASELINE_SHA256,
            "guard_registered": ALU_LOOP_GUARD_REGISTERED,
            "pending_features": [],
            "generation_ready": True,
            "blockers": ([] if ALU_LOOP_GUARD_REGISTERED else
                         ["guard template alu_loop_v1 not registered yet "
                          "(offline / plan-prep only; device run needs "
                          "kc-guard2 review + lead window)"]),
            "canonical_hash": self.kernel_hash(),
            "kernel_hash": self.kernel_hash(),
            "kernel_key": key,
            "canonical_key": key,
            "kernel_name": self.kernel_name,
            "elf_name": self.elf_name,
            "elf_sha256": self.elf_sha256,
            "count_value": n,
            "note": ("alu_loop_v1 is a loopgen-owned template; it is not "
                     "modeled by xmnpu_tileir_loop.parse_loop (tma_loop_v1 "
                     "only)"),
        }

    def guard_contract(self) -> Dict[str, Any]:
        """kc-ir ``loop_guard_contract``-shaped contract for alu_loop_v1."""
        a = self.spec.alu
        return {
            "schema": ALU_LOOP_SCHEMA,
            "source": "xmnpu_tileir_loopgen",
            "template": self.template,
            "abi": self.abi,
            "status": ("proposed_pending_guard_registration"
                       if not ALU_LOOP_GUARD_REGISTERED
                       else "registered"),
            "device_verified": self.elf_sha256 == ALU_LOOP_BASELINE_SHA256,
            "guard_registered": ALU_LOOP_GUARD_REGISTERED,
            "kernel_key": self.canonical_key(),
            "kernel_name": self.kernel_name,
            "elf_name": self.elf_name,
            "elf_sha256": self.elf_sha256,
            "abi_contract": {
                "desc_slots": {},
                "kernel_abi": ("101000002026000018000000 (sreg32/vreg16/"
                               "dsmem128/control 0x2620/mode 0x18)"),
                "count": {"kind": "argv_u64", "slot": 4,
                          "k_arg_raw": "0x0304"},
                "k_arg_raw": self.k_arg.hex(),
                "descriptor_windows": "none (alu_loop_v1 has no TMA)",
                "binding": ("plan args: arg=ptr:out arg=ptr:in arg=u64:N; "
                            "kernel symbol aluLoopProbe; module "
                            "kc.alu.loop.mida"),
                "forbidden": ["any count other than u64@slot4",
                              "slot8/u32/dummy count (P-M1 StreamSync=14)",
                              "TMA descriptors/ops in this template"],
            },
            "tiling_contract": {
                "width_max": ALU_LOOP_MAX_LEN,
                "rows_max": ALU_LOOP_MAX_LEN,
                "width_elem_bytes_alignment": 16,
                "elem_bytes": 4,
                "dtypes": "in=f32, out=f32 only (P-M1)",
            },
            "template_recipe": {
                "words": ALU_LOOP_WORDS,
                "text_bytes": ALU_LOOP_TEXT_BYTES,
                "elf_bytes": ALU_LOOP_ELF_BYTES,
                "init_word": "word0 movi_v(4, init_bits) (default 0)",
                "step_word": "word1 movi_v(12, step_bits) "
                             "(default 0x3F800000=1.0)",
                "count_load": "word11 d02/13 low=0x6004 reg=0",
                "early_exit": "word18 d44/02 target=34",
                "load": "word20 a00/30 low=0x04100000",
                "alu_hook_add": "word21 602/01 v4=v4+v12 mode=1",
                "syncs": "word2/22/24 sync(1,0,0,1) only",
                "alu_hook_move": "word23 vec_move_512(reg=0, src=4)",
                "store": "word25 a20/30 low=0x04100000",
                "count_update": "word32 d02/13 low=0xC004 reg=0",
                "backedge": "word33 d4c/02 target=20",
                "epilogue": "word34 d00/21 low=0x80F7; word35 d40/01 EXIT",
                "padding": "words36..47 NOP",
            },
            "static_checks": [
                "ELF: 1 kernel, module kc.alu.loop.mida, kernel aluLoopProbe, "
                "info 7, k_arg 000302030403, k_abi 101000002026000018000000",
                "48 words / 384B text / 1696B ELF; only word0/1 movi_v "
                "immediates; other 46 words exact P-M1 skeleton",
                "dynamic targets: d44/02@18 -> 34; d4c/02@33 -> 20; count "
                "d02/13@11 low 0x6004 and @32 low 0xC004",
                "row_fallback mutual exclusion; (width*elem_bytes)%16==0; "
                "rows*width<=1024",
                "plan arg order out,in,u64 count (1..1024); launch extra "
                "block=128,1,1 dispatch=1,1,1 traversal=1 shared=0x20000",
            ],
            "negative_tests": list(ALU_LOOP_NEGATIVES),
            "sha_policy": (
                "new template namespace only; existing stock counted_loop_v1/"
                "tma_pointwise_v1/multi_tma_pass_v1/v2 allowlists untouched; "
                "default ELF sha256 equals P-M1 device-verified "
                "6502085d...22ba2; non-default immediate recipes get per-SHA "
                "review; existing plans unchanged until opt-in integration"),
            "pending_evidence": [
                "kc-guard2 template/SHA registration for alu_loop_v1",
                "device runs for non-default init/step, other lengths and GC "
                "wrapped module (P-M1 loop len=8 only so far)",
                "GC opt-in loop= integration (S5)",
            ],
            "expected": {
                "default_sha256": ALU_LOOP_BASELINE_SHA256,
                "init_bits": a.init_bits,
                "step_bits": a.step_bits,
                "kernel": self.kernel_name,
                "module": self.module_name,
                "words": ALU_LOOP_WORDS,
                "k_arg": self.k_arg.hex(),
                "early_exit_target": 34,
                "backedge_target": 20,
            },
        }

    def summary(self) -> Dict[str, Any]:
        return {
            "template": self.template,
            "abi": self.abi,
            "loops_mode": self.loops_mode,
            "kernel_name": self.kernel_name,
            "module_name": self.module_name,
            "elf_name": self.elf_name,
            "elf_sha256": self.elf_sha256,
            "elf_bytes": len(self.elf_bytes),
            "plan_args": self.plan_args(),
            "extra": dict(self.extra),
            "spec": self.spec.to_dict(),
            "notes": list(self.notes),
        }


# ---------------------------------------------------------------------------
# normalization / validation
# ---------------------------------------------------------------------------
def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def bits_f32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", b & 0xFFFFFFFF))[0]


def _as_count(v: Any) -> LoopCount:
    if isinstance(v, LoopCount):
        return v
    if v is None:
        return LoopCount()
    if isinstance(v, dict):
        return LoopCount(kind=v.get("kind", ALU_LOOP_COUNT_KIND),
                         slot=v.get("slot", ALU_LOOP_COUNT_SLOT),
                         value=v.get("value"))
    raise LoopGenError("E_LOOP_COUNT_VALUE", "unsupported count spec %r" % (v,))


def _as_tiling(v: Any) -> LoopTiling:
    if isinstance(v, LoopTiling):
        return v
    if v is None:
        return LoopTiling()
    if isinstance(v, dict):
        return LoopTiling(
            rows=v.get("rows", 1), width=v.get("width", ALU_LOOP_DEFAULT_LEN),
            elem_bytes=v.get("elem_bytes", 4),
            in_dtype=v.get("in_dtype", "f32"),
            out_dtype=v.get("out_dtype", "f32"),
            row_stride_bytes=v.get("row_stride_bytes"))
    raise LoopGenError("E_LOOP_TILING", "unsupported tiling spec %r" % (v,))


def _as_alu(v: Any) -> AluHook:
    if isinstance(v, AluHook):
        return v
    if v is None:
        return AluHook()
    if isinstance(v, dict):
        if "init_f32" in v:
            ib = f32_bits(v["init_f32"])
        elif "init_bits" in v:
            ib = v["init_bits"]
        else:
            ib = ALU_LOOP_DEFAULT_INIT_BITS
        if "step_f32" in v:
            sb = f32_bits(v["step_f32"])
        elif "step_bits" in v:
            sb = v["step_bits"]
        else:
            sb = ALU_LOOP_DEFAULT_STEP_BITS
        return AluHook(init_bits=ib, step_bits=sb)
    raise LoopGenError("E_LOOP_ALU_BITS", "unsupported alu spec %r" % (v,))


def _as_map(v: Any, field: str) -> Dict[str, Any]:
    """Tolerant mapping coercion for advance/predication (fail-closed)."""
    if v is None:
        return {"kind": "none"}
    if isinstance(v, dict):
        return dict(v)
    raise LoopGenError("E_LOOP_PROGRAM",
                       "%s must be a mapping, got %r"
                       % (field, type(v).__name__))


def normalize_spec(spec: Any = None) -> LoopSpec:
    """Accept ``None``, a dict, or a LoopSpec and return a fresh LoopSpec."""
    if spec is None:
        return LoopSpec()
    if isinstance(spec, LoopSpec):
        return LoopSpec(
            template=spec.template, abi=spec.abi,
            count=_as_count(spec.count), tiling=_as_tiling(spec.tiling),
            alu=_as_alu(spec.alu), advance=dict(spec.advance),
            predication=dict(spec.predication),
            row_fallback=bool(spec.row_fallback),
            loop_var=spec.loop_var, depth=spec.depth)
    if isinstance(spec, dict):
        if isinstance(spec.get("spec"), (dict, LoopSpec)):
            return normalize_spec(spec["spec"])
        if "template" not in spec and "init_bits" in spec:
            # convenience: LoopSpec(alu=...) shorthand
            spec = {"alu": spec}
        return LoopSpec(
            template=spec.get("template", "alu_loop_v1"),
            abi=spec.get("abi", ALU_LOOP_ABI),
            count=_as_count(spec.get("count")),
            tiling=_as_tiling(spec.get("tiling")),
            alu=_as_alu(spec.get("alu")),
            advance=_as_map(spec.get("advance"), "advance"),
            predication=_as_map(spec.get("predication"), "predication"),
            row_fallback=bool(spec.get("row_fallback", False)),
            loop_var=spec.get("loop_var", "i"),
            depth=spec.get("depth", 0))
    raise LoopGenError("E_LOOP_PROGRAM",
                       "unsupported loop spec type %s" % type(spec).__name__)


def check_row_fallback_conflict(node: Dict[str, Any]) -> None:
    """Fail when a node asks for both row_fallback and a loop spec."""
    if not isinstance(node, dict):
        raise LoopGenError("E_LOOP_PROGRAM",
                           "node must be a dict, got %s" % type(node).__name__)
    has_rf = bool(node.get("row_fallback") or node.get("row_fallback_cfg")
                  or (isinstance(node.get("cfg"), dict)
                      and node["cfg"].get("row_fallback")))
    has_loop = node.get("loop") is not None or node.get("tile_loop") is not None
    if has_rf and has_loop:
        raise LoopGenError(
            "E_LOOP_ROW_FALLBACK_CONFLICT",
            "node %r requests both row_fallback and loop/tile_loop; "
            "row_fallback and alu_loop_v1 are mutually exclusive"
            % (node.get("id"),))


def validate_alignment(width: int, elem_bytes: int = 4,
                       row_stride_bytes: Optional[int] = None,
                       label: str = "loop") -> None:
    """Equivalent of the row_fallback ``E_ROW_ALIGN`` compile-time rule."""
    if (isinstance(width, bool) or not isinstance(width, int)
            or width < 1 or isinstance(elem_bytes, bool)
            or not isinstance(elem_bytes, int) or elem_bytes < 1):
        raise LoopGenError("E_LOOP_TILING",
                           "%s: invalid width/elem_bytes %r/%r"
                           % (label, width, elem_bytes))
    off = width * elem_bytes
    if off % 16:
        raise LoopGenError(
            "E_ROW_ALIGN",
            "%s width=%d elem_bytes=%d row offset %d bytes is not 16B aligned"
            % (label, width, elem_bytes, off))
    if row_stride_bytes is not None:
        if row_stride_bytes != off:
            raise LoopGenError(
                "E_LOOP_TILING",
                "%s: row_stride_bytes=%r must equal contiguous row bytes %d"
                % (label, row_stride_bytes, off))
        if row_stride_bytes % 16:
            raise LoopGenError(
                "E_ROW_ALIGN",
                "%s: row_stride_bytes=%d is not 16B aligned"
                % (label, row_stride_bytes))


IRC_SCHEMA = "xmnpu-tileir-loop-v1"


def is_kcir_loop(obj: Any) -> bool:
    """True for kc-ir task-90 ``LoopProgram`` or canonical/raw loop dict."""
    if TL is None:
        return False
    if isinstance(obj, TL.LoopProgram):
        return True
    return (isinstance(obj, dict)
            and (obj.get("schema") == IRC_SCHEMA
                 or (obj.get("template") == "tma_loop_v1"
                     and "tiling" in obj and "body" in obj)))


def parse_kcir_loop(obj: Any, *, allow_pending: bool = False):
    """Validate via kc-ir ``parse_loop``; raise LoopGenError on diagnostics.

    Read-only: never flips kc-ir's generation flags; ``supports`` for any valid
    kc-ir loop stays False and emit paths raise ``E_TMA_LOOP_UNVERIFIED``.
    """
    if TL is None:
        raise LoopGenError("E_TMA_LOOP_UNVERIFIED",
                           "kc-ir xmnpu_tileir_loop module unavailable")
    try:
        return TL.parse_loop(obj, allow_pending=allow_pending)
    except TL.LoopIRError as exc:
        diags = getattr(exc, "diagnostics", None) or []
        detail = "; ".join(
            "%s at %s: %s" % (getattr(d, "code", "?"), getattr(d, "path", ""),
                              getattr(d, "message", d))
            for d in diags) or str(exc)
        raise LoopGenError("E_LOOP_INVALID", detail) from exc


def kcir_loop_status(obj: Any) -> Dict[str, Any]:
    """Read-only status of a kc-ir loop program (blockers / kernel key)."""
    prog = parse_kcir_loop(obj)
    return {
        "template": prog.template,
        "kernel_key": prog.kernel_key(),
        "kernel_name": prog.kernel_name(),
        "elf_name": prog.elf_name(),
        "canonical_hash": prog.canonical_hash(),
        "generation_ready": False,
        "blockers": list(prog.generation_blockers()),
        "pending_features": list(prog.pending),
    }


def cross_module_contract() -> Dict[str, Any]:
    """Alignment summary between loopgen S2 and kc-ir task-90 (read-only)."""
    out: Dict[str, Any] = {
        "loopgen_version": LOOPGEN_VERSION,
        "kc_ir_available": TL is not None,
        "kc_ir_schema": IRC_SCHEMA,
        "kc_ir_templates": [],
        "loopgen_templates": list(TEMPLATES),
        "loopgen_supported_templates": list(SUPPORTED_TEMPLATES),
        "kc_ir_tma_device_verified": False,
        "kc_ir_tma_guard_registered": False,
        "interop": {},
    }
    if TL is not None:
        out["kc_ir_templates"] = list(getattr(TL, "SUPPORTED_TEMPLATES",
                                              ("tma_loop_v1",)))
        out["kc_ir_tma_device_verified"] = bool(
            getattr(TL, "TMA_LOOP_V1_DEVICE_VERIFIED", False))
        out["kc_ir_tma_guard_registered"] = bool(
            getattr(TL, "TMA_LOOP_V1_GUARD_REGISTERED", False))
        try:
            prog = TL.parse_loop(TL.example_loop())
            out["interop"] = {
                "example_kernel_key": prog.kernel_key(),
                "example_kernel_name": prog.kernel_name(),
                "example_elf_name": prog.elf_name(),
                "supports_kcir_example": supports(prog),
            }
        except Exception as exc:  # noqa: BLE001
            out["interop"] = {"error": str(exc)}
    return out


def validate_loop_spec(spec: Any = None) -> LoopSpec:
    """Validate and normalize a LoopSpec (fail-closed).

    kc-ir LoopProgram / canonical dicts are detected *before*
    ``normalize_spec`` (they have a different schema: advance is a list,
    predication/body objects, etc.) and always raise
    ``E_TMA_LOOP_UNVERIFIED`` (valid) or ``E_LOOP_INVALID`` (malformed).
    """
    if is_kcir_loop(spec):
        prog = parse_kcir_loop(spec)
        raise LoopGenError(
            "E_TMA_LOOP_UNVERIFIED",
            "kc-ir loop %s (%s) is blocked: %s"
            % (prog.name, prog.template,
               "; ".join(prog.generation_blockers())))
    if isinstance(spec, dict) and spec.get("source") == "xmnpu_tileir_loopgen":
        spec = spec.get("spec", spec)
    if is_kcir_loop(spec):
        prog = parse_kcir_loop(spec)
        raise LoopGenError(
            "E_TMA_LOOP_UNVERIFIED",
            "kc-ir loop %s (%s) is blocked: %s"
            % (prog.name, prog.template,
               "; ".join(prog.generation_blockers())))
    s = normalize_spec(spec)
    if s.template not in TEMPLATES:
        raise LoopGenError("E_LOOP_TEMPLATE",
                           "unknown template %r (known: %s)"
                           % (s.template, ", ".join(TEMPLATES)))
    if s.template == "tma_loop_v1" or s.abi == TMA_LOOP_ABI_CANDIDATE:
        raise LoopGenError(
            "E_TMA_LOOP_UNVERIFIED",
            "tma_loop_v1 is disabled: " + "; ".join(TMA_LOOP_BLOCKERS))
    if s.row_fallback:
        raise LoopGenError(
            "E_LOOP_ROW_FALLBACK_CONFLICT",
            "LoopSpec(row_fallback=True) is invalid: loops and row_fallback "
            "are mutually exclusive")
    if s.abi != ALU_LOOP_ABI:
        raise LoopGenError(
            "E_LOOP_ABI",
            "alu_loop_v1 requires abi=%r, got %r" % (ALU_LOOP_ABI, s.abi))
    # ---- count: only u64 @ arg slot 4 (P-M1-verified) ----
    if s.count.kind != ALU_LOOP_COUNT_KIND or s.count.slot != ALU_LOOP_COUNT_SLOT:
        raise LoopGenError(
            "E_LOOP_COUNT_SLOT",
            "alu_loop_v1 only supports count kind=%s slot=%d (got kind=%r "
            "slot=%r); u32/dummy/slot8 count variants are rejected (P-M1: "
            "StreamSync=14)" % (ALU_LOOP_COUNT_KIND, ALU_LOOP_COUNT_SLOT,
                                s.count.kind, s.count.slot))
    s.count.resolve()
    # ---- tiling / alignment / dtype ----
    t = s.tiling
    if (t.in_dtype != "f32" or t.out_dtype != "f32" or t.elem_bytes != 4):
        raise LoopGenError(
            "E_LOOP_DTYPE",
            "alu_loop_v1 skeleton is f32-only (elem_bytes=4); got in=%r "
            "out=%r elem_bytes=%r" % (t.in_dtype, t.out_dtype, t.elem_bytes))
    if (isinstance(t.rows, bool) or not isinstance(t.rows, int)
            or isinstance(t.width, bool) or not isinstance(t.width, int)
            or t.rows < 1 or t.width < 1):
        raise LoopGenError("E_LOOP_TILING",
                           "rows/width must be positive ints, got %r/%r"
                           % (t.rows, t.width))
    if t.rows * t.width > ALU_LOOP_MAX_LEN:
        raise LoopGenError(
            "E_LOOP_TILING",
            "rows*width=%d exceeds P-M1 probe capacity %d f32 elements"
            % (t.rows * t.width, ALU_LOOP_MAX_LEN))
    validate_alignment(t.width, t.elem_bytes, t.row_stride_bytes,
                       label="alu_loop_v1 tiling")
    if t.rows > 1 and t.rows * t.width > ALU_LOOP_MAX_LEN:
        raise LoopGenError("E_LOOP_TILING", "rows*width too large")
    # ---- advance / predication: not implemented in S2 ----
    if (s.advance or {}).get("kind", "none") != "none":
        raise LoopGenError(
            "E_LOOP_ADVANCE",
            "advance.kind=%r is not supported by alu_loop_v1 S2 (only "
            "kind='none'; pointer streaming is done by the stock copyKernel "
            "skeleton)" % (s.advance.get("kind"),))
    if (s.predication or {}).get("kind", "none") != "none":
        raise LoopGenError(
            "E_LOOP_PREDICATION",
            "predication.kind=%r is not supported by alu_loop_v1 S2 "
            "(only kind='none'; boundary tail via early-exit d44/02 in the "
            "stock skeleton)" % (s.predication.get("kind"),))
    if s.loop_var != "i" or s.depth != 0:
        raise LoopGenError(
            "E_LOOP_TILING",
            "alu_loop_v1 S2 supports a single flat loop var 'i' depth 0 "
            "(got var=%r depth=%r)" % (s.loop_var, s.depth))
    for name, val in (("init_bits", s.alu.init_bits),
                      ("step_bits", s.alu.step_bits)):
        if isinstance(val, bool) or not isinstance(val, int) \
                or not (0 <= val <= 0xFFFFFFFF):
            raise LoopGenError("E_LOOP_ALU_BITS",
                               "%s must be u32, got %r" % (name, val))
    return s


def validate_node_loop(node: Dict[str, Any]) -> LoopSpec:
    """Validate a GC-style node that carries ``loop=`` and/or row_fallback."""
    check_row_fallback_conflict(node)
    lspec = node.get("loop", node.get("tile_loop"))
    if lspec is None:
        raise LoopGenError("E_LOOP_PROGRAM",
                           "node %r has no loop/tile_loop field" % (node.get("id"),))
    if isinstance(lspec, str):
        lspec = {"template": lspec}
    return validate_loop_spec(lspec)


def supports(template_or_spec: Any = None, loops_mode: Optional[str] = None) -> bool:
    """Backend capability probe; never raises for unknown/blocked templates."""
    if template_or_spec is None:
        return True
    if isinstance(template_or_spec, str):
        tpl = template_or_spec
    elif isinstance(template_or_spec, (LoopSpec, dict)):
        tpl = template_or_spec.get("template", "alu_loop_v1") \
            if isinstance(template_or_spec, dict) else template_or_spec.template
    elif isinstance(template_or_spec, TG.TileProgram):
        return loops_mode in (None, "expand")
    elif is_kcir_loop(template_or_spec):
        # kc-ir loop programs are tma_loop_v1 (P-L2a pending): read-only
        # validation succeeds, but generation is blocked -> False.
        try:
            parse_kcir_loop(template_or_spec)
        except LoopGenError:
            return False
        return False
    else:
        return False
    if tpl == "alu_loop_v1":
        return True
    if tpl == "tma_loop_v1":
        return False
    return False


def tma_loop_status() -> Dict[str, Any]:
    return {
        "template": "tma_loop_v1",
        "verified": TMA_LOOP_VERIFIED,
        "supported": False,
        "blockers": list(TMA_LOOP_BLOCKERS),
        "candidate_abi": TMA_LOOP_ABI_CANDIDATE,
        "draft_generator_ready": True,
        "draft_abi": TMA_LOOP_DRAFT_ABI,
        "baseline_sha256": TMA_LOOP_BASELINE_SHA256,
        "baseline_plan_sha256": TMA_LOOP_BASELINE_PLAN_SHA256,
        "baseline_words": TMA_LOOP_WORDS,
        "d4c06_indexes": list(TMA_LOOP_D4C06_INDEXES),
        "device_status": "FAILED_ZERO_OUTPUT_PENDING_FIX",
    }


# ---------------------------------------------------------------------------
# emitter (ALU-only counted loop, P-M1-isomorphic)
# ---------------------------------------------------------------------------
def _build_asm(init_bits: int, step_bits: int) -> "A.Asm":
    pre_prologue = [
        A.movi_v(4, init_bits),
        A.movi_v(12, step_bits),
        A.sync(),
    ]
    pre_store = [
        A.vec_binary(0x01, reg=4, src_a=4, src_b=12),
        A.sync(),
        A.vec_move_512(reg=0, src=4),
    ]
    # elem_bytes=4, stride=4: exactly the P-M1-verified copyKernel skeleton
    return A.copykernel_asm(elem_bytes=4, stride=4,
                            pre_prologue=pre_prologue, pre_store=pre_store)


def _kernel_arg() -> bytes:
    return A.make_arg([0, 2, 4], dtype=3)


def baseline_loop_words() -> List[int]:
    """Resolved 48-word P-M1 text (label targets patched, NOP padded)."""
    asm = _build_asm(ALU_LOOP_DEFAULT_INIT_BITS, ALU_LOOP_DEFAULT_STEP_BITS)
    kd = A.kernel_def(ALU_LOOP_BASELINE_KERNEL, asm, sreg=16, vreg=16,
                      arg=_kernel_arg())
    return [int.from_bytes(kd.text[i:i + 8], "little")
            for i in range(0, len(kd.text), 8)]


def emit_alu_loop(spec: Any = None) -> LoopEmit:
    """Emit the P-M1-isomorphic ``alu_loop_v1`` ELF (offline)."""
    s = validate_loop_spec(spec)
    init_bits, step_bits = s.alu.init_bits, s.alu.step_bits
    asm = _build_asm(init_bits, step_bits)
    karg = _kernel_arg()
    is_default = (init_bits == ALU_LOOP_DEFAULT_INIT_BITS
                  and step_bits == ALU_LOOP_DEFAULT_STEP_BITS)
    # The template keeps the P-M1 kernel/module names fixed for every
    # immediate recipe so the guard contract and string tables stay identical;
    # the ELF content (and therefore elf_name) still varies by text sha256.
    kname = ALU_LOOP_BASELINE_KERNEL
    mname = ALU_LOOP_BASELINE_MODULE
    kd = A.kernel_def(kname, asm, sreg=16, vreg=16, arg=karg)
    elf = A.build_elf([kd], module_name=mname)
    sha = hashlib.sha256(elf).hexdigest()
    if is_default:
        # hard invariant: the default recipe must reproduce the P-M1 ELF
        if len(elf) != ALU_LOOP_ELF_BYTES or sha != ALU_LOOP_BASELINE_SHA256:
            raise LoopGenError(
                "E_LOOP_TEMPLATE",
                "internal: default alu_loop_v1 diverged from P-M1 baseline "
                "(len=%d sha=%s)" % (len(elf), sha))
        if len(kd.text) != ALU_LOOP_TEXT_BYTES or len(asm.words) != 38:
            raise LoopGenError(
                "E_LOOP_TEMPLATE",
                "internal: P-M1 skeleton changed (asm=%d words text=%dB)"
                % (len(asm.words), len(kd.text)))
    elf_name = "loop_alu_%s.elf" % sha[:12]
    return LoopEmit(
        template="alu_loop_v1", abi=ALU_LOOP_ABI, loops_mode="alu_kernel",
        kernel_name=kname, module_name=mname, k_arg=karg,
        extra=dict(ALU_LOOP_LAUNCH), elf_name=elf_name, elf_bytes=elf,
        elf_sha256=sha, spec=s)


def alu_loop_plan_args(length: Optional[int] = None, out_name: str = "out",
                       in_name: str = "in") -> List[str]:
    """Plan args in P-M1 order: ``arg=ptr:out arg=ptr:in arg=u64:N``."""
    n = LoopCount().resolve(length)
    return ["arg=ptr:%s" % out_name, "arg=ptr:%s" % in_name,
            "arg=u64:%d" % n]


def interpret_alu_loop(spec: Any = None, count: Optional[int] = None,
                       buf_bytes: int = ALU_LOOP_BUF_BYTES) -> bytes:
    """Reference output for the P-M1 loop (sequential f32 accumulation).

    The device loop executes ``v4 = init`` once, then on every iteration
    ``v4 = v4 + step; out[i] = v4``.  Emulate the exact sequence of f32 adds.
    """
    s = validate_loop_spec(spec)
    n = s.count.resolve(count)
    if (isinstance(buf_bytes, bool) or not isinstance(buf_bytes, int)
            or buf_bytes <= 0 or buf_bytes % 4 or buf_bytes < n * 4):
        raise LoopGenError(
            "E_LOOP_TILING",
            "buf_bytes=%r must be a positive multiple of 4 >= count*4 (%d)"
            % (buf_bytes, n * 4))
    import numpy as _np
    out = _np.zeros(buf_bytes // 4, dtype="<f4")
    acc = _np.float32(bits_f32(s.alu.init_bits))
    step = _np.float32(bits_f32(s.alu.step_bits))
    with _np.errstate(over="ignore", invalid="ignore"):
        for i in range(n):
            acc = _np.float32(acc + step)
            out[i] = acc
    return out.tobytes()


# ---------------------------------------------------------------------------
# tma_loop_v1 offline draft generator (P-L2a frozen template; FAIL-CLOSED)
#
# Reconstructs the kc-asm task-87/P-L2a kernel words byte-for-byte from the
# frozen semantic constants (A@slot0 / C@slot2 + u64 count@slot4, two fixed
# stock d4c/06 body markers at idx 28/44, a00->sync4->ALU add->sync1->a20,
# advance 602/14, d02/13 counter tail, d4c/02 backedge, SYNC7+SYNC3, d00/21
# epilogue, EXIT).  The P-L2a device run produced all-zero output (2026-12-22
# 12:16); root cause (kc-asm offline + stock cross-check): missing per-
# descriptor TMA setup/config and f00/f10 triggers.  Kept as a forensic
# draft only: ``emit_tma_loop`` stays fail-closed until a corrected probe
# (task-93 P-L2a v2) PASSes AND kc-guard2 registers a fresh contract.
# ---------------------------------------------------------------------------
TMA_LOOP_DRAFT_ABI = "tma_loop_u64_slot4_2desc_tma"
_TMA_LOOP_EXTRA = {
    "block": "512",
    "dispatch": "1",
    "traversal": 0,
    "shared": 0x20000,
}


@dataclass
class TmaLoopSpec:
    """Compile-time constants of the frozen P-L2a TMA-in-loop recipe."""

    addend_bits: int = TMA_LOOP_DEFAULT_ADDEND_BITS
    stride_bytes: int = TMA_LOOP_DEFAULT_STRIDE_BYTES
    width: int = TMA_LOOP_WIDTH

    def to_dict(self) -> Dict[str, Any]:
        return {
            "template": "tma_loop_v1",
            "width": self.width,
            "stride_bytes": self.stride_bytes,
            "addend_bits": self.addend_bits,
            "in_dtype": "f32",
            "out_dtype": "f32",
            "elem_bytes": 4,
            "descriptors": ["A@slot0", "C@slot2"],
            "count": {"kind": "u64_argv4", "slot": TMA_LOOP_COUNT_SLOT},
        }


@dataclass
class TmaLoopEmit:
    """Offline draft emit of ``tma_loop_v1`` (never device-verified here)."""

    template: str
    abi: str
    loops_mode: str
    kernel_name: str
    module_name: str
    k_arg: bytes
    extra: Dict[str, Any]
    elf_name: str
    elf_bytes: bytes
    elf_sha256: str
    spec: TmaLoopSpec
    notes: List[str] = field(default_factory=list)
    device_verified: bool = False

    def plan_args(self, count: int = 2, in_name: str = "a",
                  out_name: str = "c") -> List[str]:
        return tma_loop_plan_args(count, in_name=in_name, out_name=out_name,
                                  spec=self.spec)

    def plan(self, count: int = 2, elf_name: Optional[str] = None) -> str:
        return build_tma_loop_plan(elf_name or self.elf_name, count=count,
                                   spec=self.spec)

    def interpret(self, count: int = 2, inputs: Any = None) -> bytes:
        return interpret_tma_loop(self.spec, count=count, inputs=inputs)

    def kernel_dict(self) -> Dict[str, Any]:
        s = self.spec
        return {
            "schema": TMA_LOOP_SCHEMA,
            "source": "xmnpu_tileir_loopgen",
            "template": self.template,
            "abi": {"name": self.abi, "desc_slots": {"A": 0, "C": 2},
                    "count_slot": TMA_LOOP_COUNT_SLOT},
            "tiling": {"width": s.width, "in_dtype": "f32",
                       "out_dtype": "f32", "elem_bytes": 4,
                       "stride_bytes": s.stride_bytes,
                       "window_bytes": TMA_LOOP_WINDOW_BYTES},
            "alu": {"op": "add_f32", "addend_bits": s.addend_bits},
            "loop": {"kind": "counted", "start": 0, "step": 1, "unroll": 1,
                     "depth": 0},
            "count": {"kind": "argv_u64", "slot": TMA_LOOP_COUNT_SLOT},
            "markers": {"d4c06_word": "0xD4C00F0600000000",
                        "d4c06_indexes": list(TMA_LOOP_D4C06_INDEXES)},
            "kernel": {"symbol": self.kernel_name,
                       "module": self.module_name,
                       "words": TMA_LOOP_WORDS,
                       "text_bytes": TMA_LOOP_TEXT_BYTES,
                       "elf_bytes": TMA_LOOP_ELF_BYTES,
                       "k_arg": self.k_arg.hex(),
                       "k_abi": TMA_LOOP_V1_ABI.hex(),
                       "k_info": TMA_LOOP_V1_INFO.hex()},
        }

    def canonical_json(self) -> str:
        return json.dumps(self.kernel_dict(), sort_keys=True,
                          separators=(",", ":"), ensure_ascii=True)

    def kernel_hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    def canonical_key(self) -> str:
        return "loop:%s:%s" % (self.template, self.kernel_hash())

    def guard_contract(self) -> Dict[str, Any]:
        s = self.spec
        return {
            "schema": TMA_LOOP_SCHEMA,
            "source": "xmnpu_tileir_loopgen",
            "template": self.template,
            "status": "draft_pending_probe_fix_and_guard_registration",
            "device_verified": False,
            "guard_registered": False,
            "blockers": list(TMA_LOOP_BLOCKERS),
            "kernel_key": self.canonical_key(),
            "kernel_name": self.kernel_name,
            "elf_name": self.elf_name,
            "elf_sha256": self.elf_sha256,
            "abi_contract": {
                "desc_slots": {"A": 0, "C": 2},
                "count": {"kind": "argv_u64", "slot": 4,
                          "k_arg_raw": "0x0304"},
                "k_arg_raw": self.k_arg.hex(),
                "args": self.plan_args(),
                "forbidden": ["extra d4c/06 markers",
                              "f00", "d02/06", "d54", "d44/04",
                              ">2 descriptors", "box>512",
                              "new d00 control semantics"],
            },
            "tiling_contract": {
                "width": TMA_LOOP_WIDTH,
                "elem_bytes": 4,
                "dtypes": "f32 only (A/C TMA fmt 3)",
                "stride_bytes": {"value": s.stride_bytes,
                                 "min": TMA_LOOP_WIDTH * 4,
                                 "max": TMA_LOOP_WINDOW_BYTES,
                                 "align": 4},
                "max_count": _tma_loop_max_count(s),
                "window_bytes": TMA_LOOP_WINDOW_BYTES,
            },
            "template_recipe": {
                "words": TMA_LOOP_WORDS,
                "padded_words": TMA_LOOP_PADDED_WORDS,
                "text_bytes": TMA_LOOP_TEXT_BYTES,
                "elf_bytes": TMA_LOOP_ELF_BYTES,
                "d4c06_indexes": list(TMA_LOOP_D4C06_INDEXES),
                "d4c06_note": "exactly two fixed stock markers: body start "
                              "before a00 and body end after SYNC7+SYNC3; "
                              "extra d4c/06 or branch/barrier uses forbidden",
                "a00_index": 29,
                "a20_index": 35,
                "count_read": "word8 d02/13 low=0x6004",
                "count_update": "word40 d02/13 low=0xC004",
                "backedge": "word41 d4c/02 target=29",
                "early_exit": "word15 d44/02 target=45",
                "alu_add": "word31 602/01 v1 = v1 + v13 (addend_bits)",
                "advance": "word36/37 602/14 +stride_bytes",
                "epilogue": "word45 d00/21 0x80f7; word46 EXIT; 47/48 NOP",
                "padding": "words49..63 NOP",
            },
            "sha_policy": (
                "draft generator only; no device output or plan is promoted. "
                "Default recipe reproduces frozen P-L2a ELF sha256 %s and plan "
                "sha256 %s byte-for-byte (failed device probe, kept for "
                "offline reference). Any future probe change needs a fresh "
                "kc-guard2 review." % (TMA_LOOP_BASELINE_SHA256,
                                       TMA_LOOP_BASELINE_PLAN_SHA256)),
            "pending_evidence": [
                "P-L2a device probe FAILED (2026-12-22 12:16, c all-zero): "
                "root cause = missing per-descriptor TMA setup/config + "
                "f00 (A load) / f10 (C store) triggers; a00/a20 alone only "
                "move SMEM window tiles <-> vregs (stock DemoAdd / "
                "t_add_f32_512 reference)",
                "corrected P-L2a v2 probe (task-93, full TMA setup, new "
                "ELF/plan SHA) + device PASS in a lead-approved window",
                "kc-guard2 new template contract registration for "
                "`tma_loop_v1` (task-92 exact-SHA contract retired/fail-"
                "closed after the device FAIL)",
                "kc-ir task-90 schema alignment for generalized tma_loop_v1 "
                "(body/advance/tail predication)",
            ],
            "root_cause_offline": (
                "frozen P-L2a probe only bound A@slot0 and C@slot2 via "
                "c00/50+c00/20; stock TMA setup needs the per-descriptor "
                "config block (d20/01, d00/23, d60/02 b5l=1, d00/20, d00/21, "
                "702/01, 502/00, 702/04, d20/00, d20/01) + f00 load / f10 "
                "store triggers; without them A window reads 0 and C is "
                "never written back to GMEM"
            ),
            "stock_tma_setup_reference": [
                "stock DemoAdd / TileIR t_add_f32_512 prefix words 14..34 "
                "(A@slot0: bind 14/15, cfg 16..33, f00@34)",
                "stock DemoAdd / TileIR t_add_f32_512 prefix words 36..49 "
                "(B@slot2: bind 36/37, cfg 38..48, f00@49)",
                "stock DemoAdd / TileIR t_add_f32_512 suffix words 74..95 "
                "(C@slot4: bind 74/75, cfg 76..94, f10@95)",
            ],
            "expected": {
                "default_sha256": TMA_LOOP_BASELINE_SHA256,
                "default_plan_sha256": TMA_LOOP_BASELINE_PLAN_SHA256,
                "stride_bytes": s.stride_bytes,
                "addend_bits": s.addend_bits,
                "max_count": _tma_loop_max_count(s),
            },
        }

    def summary(self) -> Dict[str, Any]:
        return {
            "template": self.template,
            "abi": self.abi,
            "loops_mode": self.loops_mode,
            "kernel_name": self.kernel_name,
            "module_name": self.module_name,
            "elf_name": self.elf_name,
            "elf_sha256": self.elf_sha256,
            "elf_bytes": len(self.elf_bytes),
            "plan_args": self.plan_args(),
            "extra": dict(self.extra),
            "spec": self.spec.to_dict(),
            "device_verified": False,
            "notes": list(self.notes),
        }


def _tma_loop_max_count(spec: TmaLoopSpec) -> int:
    return 1 + (TMA_LOOP_WINDOW_BYTES - TMA_LOOP_WIDTH * 4) // spec.stride_bytes


def validate_tma_loop_spec(spec: Any = None) -> TmaLoopSpec:
    """Validate compile-time constants for the frozen P-L2a recipe."""
    if spec is None:
        s = TmaLoopSpec()
    elif isinstance(spec, TmaLoopSpec):
        s = TmaLoopSpec(addend_bits=spec.addend_bits,
                        stride_bytes=spec.stride_bytes, width=spec.width)
    elif isinstance(spec, dict):
        if "row_fallback" in spec and spec.get("row_fallback"):
            raise LoopGenError(
                "E_LOOP_ROW_FALLBACK_CONFLICT",
                "tma_loop_v1 draft cannot combine with row_fallback")
        if spec.get("template", "tma_loop_v1") != "tma_loop_v1":
            raise LoopGenError(
                "E_LOOP_TEMPLATE",
                "tma_loop_v1 draft only supports template='tma_loop_v1' "
                "(got %r)" % (spec.get("template"),))
        if spec.get("abi", TMA_LOOP_DRAFT_ABI) not in (TMA_LOOP_DRAFT_ABI,
                                                       "tma_loop_v1"):
            raise LoopGenError(
                "E_LOOP_ABI",
                "tma_loop_v1 draft abi must be %r (got %r)"
                % (TMA_LOOP_DRAFT_ABI, spec.get("abi")))
        allowed = {"template", "abi", "width", "stride_bytes", "addend_bits"}
        extra = sorted(set(spec) - allowed)
        if extra:
            raise LoopGenError(
                "E_LOOP_PROGRAM",
                "tma_loop_v1 draft accepts only compile-time constants %s; "
                "unsupported field(s): %s (runtime body/advance/tail are not "
                "implemented; kc-ir schema stays fail-closed)"
                % (sorted(allowed), extra))
        s = TmaLoopSpec(
            addend_bits=spec.get("addend_bits",
                                 TMA_LOOP_DEFAULT_ADDEND_BITS),
            stride_bytes=spec.get("stride_bytes",
                                  TMA_LOOP_DEFAULT_STRIDE_BYTES),
            width=spec.get("width", TMA_LOOP_WIDTH))
    else:
        raise LoopGenError(
            "E_LOOP_PROGRAM",
            "unsupported tma_loop_v1 draft spec type %s"
            % type(spec).__name__)
    if (isinstance(s.width, bool) or not isinstance(s.width, int)
            or s.width != TMA_LOOP_WIDTH):
        raise LoopGenError(
            "E_LOOP_TILING",
            "tma_loop_v1 draft fixes width=%d f32 lanes (got %r); other "
            "widths need a future verified template" % (TMA_LOOP_WIDTH,
                                                        s.width))
    if (isinstance(s.stride_bytes, bool)
            or not isinstance(s.stride_bytes, int)
            or s.stride_bytes % 4
            or not (TMA_LOOP_WIDTH * 4 <= s.stride_bytes
                    <= TMA_LOOP_WINDOW_BYTES)):
        raise LoopGenError(
            "E_LOOP_TILING",
            "stride_bytes must be a multiple of 4 in [%d, %d] (got %r)"
            % (TMA_LOOP_WIDTH * 4, TMA_LOOP_WINDOW_BYTES, s.stride_bytes))
    if (isinstance(s.addend_bits, bool)
            or not isinstance(s.addend_bits, int)
            or not (0 <= s.addend_bits <= 0xFFFFFFFF)):
        raise LoopGenError(
            "E_LOOP_ALU_BITS",
            "addend_bits must be a u32 f32 bit pattern (got %r)"
            % (s.addend_bits,))
    return s


def _tma_loop_bind_pair(slot: int, sreg: int, vreg: int) -> List[int]:
    return [
        A.word(0xC00, 0x50, low=0x800 + slot, reg=sreg),
        A.word(0xC00, 0x20, low=0x20000 + 0x800 + slot, reg=vreg),
    ]


def _build_tma_loop_asm(spec: Any = None) -> "A.Asm":
    s = validate_tma_loop_spec(spec)
    a = A.Asm()
    for w in A.COPY_KERNEL_WORDS[:15]:
        a.emit(w)
    a.br_d44("early_exit", base="pc")
    for w in _tma_loop_bind_pair(0, 16, 0):
        a.emit(w)
    for w in _tma_loop_bind_pair(2, 16, 2):
        a.emit(w)
    a.movi_v(1, 0)
    a.op_(0x602, 0x33, low=0x1100, reg=0)
    a.vec_binary(0x14, reg=4, src_a=0, src_b=0, mode=1)
    a.vec_binary(0x14, reg=4, src_a=4, src_b=4, mode=1)
    a.movi_v(5, TMA_LOOP_C_BASE)
    a.vec_binary(0x14, reg=5, src_a=4, src_b=5, mode=1)
    a.movi_v(12, s.stride_bytes)
    a.movi_v(13, s.addend_bits)
    a.emit(TMA_LOOP_D4C06_WORD)
    a.label("loop")
    a.emit(A.word(0xA00, 0x00, (4 << 24) | 0x100000 | (4 << 12), reg=1,
                  b5l=0))
    a.sync(0x01, 0, 0, 4)
    a.vec_binary(0x01, reg=1, src_a=1, src_b=13, mode=1)
    a.sync()
    a.movi_v(11, 0)
    a.vec_binary(0x14, reg=0, src_a=5, src_b=11, mode=1)
    a.emit(A.word(0xA20, 0x00, 0x04100000, reg=1, b5l=0))
    a.vec_binary(0x14, reg=4, src_a=4, src_b=12, mode=1)
    a.vec_binary(0x14, reg=5, src_a=5, src_b=12, mode=1)
    a.movi_s_short(12, 7)
    a.movi_s_short(13, 7)
    a.s_alu(0xD02, 0x13, 0xC004, b6l=0xF, b5h=0xA)
    a.br_d4c("loop", base="pc")
    a.label("exit_loop")
    a.sync(0x01, 0, 0, 7)
    a.sync(0x02, 0, 0, 3)
    a.emit(TMA_LOOP_D4C06_WORD)
    a.label("early_exit")
    a.s_alu(0xD00, 0x21, 0x80F7, b6l=0xF, b5h=7)
    a.exit()
    a.nop()
    a.nop()
    return a


def build_tma_loop_words(spec: Any = None) -> List[int]:
    """Resolved 49-word source text of the frozen P-L2a recipe."""
    words = _build_tma_loop_asm(spec).words_list()
    if len(words) != TMA_LOOP_WORDS:
        raise LoopGenError(
            "E_LOOP_TEMPLATE",
            "internal: tma_loop_v1 draft emitted %d words (expected %d)"
            % (len(words), TMA_LOOP_WORDS))
    return words


def build_tma_loop_elf(spec: Any = None) -> Tuple[bytes, str]:
    """Build the offline draft ELF; returns ``(elf_bytes, sha256_hex)``."""
    s = validate_tma_loop_spec(spec)
    words = build_tma_loop_words(s)
    a = A.Asm()
    a.words_raw(words)
    kd = A.kernel_def(
        TMA_LOOP_BASELINE_KERNEL, a, sreg=32, vreg=16, arg=TMA_LOOP_K_ARG,
        dsmem=128, abi=TMA_LOOP_V1_ABI, info=TMA_LOOP_V1_INFO,
        control_raw=0x2630, mode_raw=0x18, align=128)
    elf = A.build_elf([kd], module_name=TMA_LOOP_BASELINE_MODULE)
    return elf, hashlib.sha256(elf).hexdigest()


def _tma_loop_check_count(count: Any, spec: TmaLoopSpec) -> int:
    if isinstance(count, bool) or not isinstance(count, int):
        raise LoopGenError("E_LOOP_COUNT_VALUE",
                           "tma_loop_v1 count must be int, got %r" % (count,))
    max_count = _tma_loop_max_count(spec)
    if not (1 <= count <= max_count):
        raise LoopGenError(
            "E_LOOP_COUNT_VALUE",
            "tma_loop_v1 count=%d out of window range [1, %d] for "
            "stride_bytes=%d (A/C window %d bytes)"
            % (count, max_count, spec.stride_bytes, TMA_LOOP_WINDOW_BYTES))
    return count


def tma_loop_plan_args(count: int = 2, in_name: str = "a",
                       out_name: str = "c", spec: Any = None) -> List[str]:
    """Plan args in P-L2a order: TMA A(gid0), TMA C(gid1), u64 count@slot4."""
    s = validate_tma_loop_spec(spec)
    count = _tma_loop_check_count(count, s)
    p1 = "%d,%d,1" % (TMA_LOOP_WIDTH, count)
    p2 = "%d,%d,1,1" % (TMA_LOOP_WIDTH, count)
    p3 = "%d,1,1,1" % (TMA_LOOP_WIDTH,)
    return [
        "arg=tma:%s:3:0:%s:%s:%s" % (in_name, p1, p2, p3),
        "arg=tma:%s:3:1:%s:%s:%s" % (out_name, p1, p2, p3),
        "arg=u64:%d" % count,
    ]


def build_tma_loop_plan(elf_name: str, count: int = 2,
                        spec: Any = None) -> str:
    """Build the P-L2a probe plan text (offline reference only)."""
    s = validate_tma_loop_spec(spec)
    count = _tma_loop_check_count(count, s)
    n = count * TMA_LOOP_WIDTH * 4
    args = " ".join(tma_loop_plan_args(count, spec=s))
    lines = [
        "# xmnpu P-L2a tma_loop_v1 probe plan (task-87, local-only / "
        "device_verified=false)",
        "# probe=P-L2a kernel=%s count=%d" % (TMA_LOOP_BASELINE_KERNEL,
                                              count),
        "buf a %d zero" % n,
        "buf c %d zero" % n,
        "node n0 %s %s %s block=512 dispatch=1 traversal=0 shared=0x20000"
        % (elf_name, TMA_LOOP_BASELINE_KERNEL, args),
    ]
    return "\n".join(lines) + "\n"


def interpret_tma_loop(spec: Any = None, count: int = 2,
                       inputs: Any = None) -> bytes:
    """Reference output for the frozen P-L2a recipe: ``out[r,i]=f32(in+addend)``."""
    s = validate_tma_loop_spec(spec)
    count = _tma_loop_check_count(count, s)
    import numpy as _np
    if inputs is None:
        rng = _np.random.default_rng(20261222)
        x = rng.standard_normal((count, TMA_LOOP_WIDTH)).astype("<f4")
    else:
        x = _np.asarray(inputs, dtype="<f4")
        if x.shape != (count, TMA_LOOP_WIDTH):
            raise LoopGenError(
                "E_LOOP_TILING",
                "tma_loop_v1 input shape %r != (%d, %d)"
                % (x.shape, count, TMA_LOOP_WIDTH))
    for r in range(count):
        off = r * s.stride_bytes
        if off + TMA_LOOP_WIDTH * 4 > TMA_LOOP_WINDOW_BYTES:
            raise LoopGenError(
                "E_LOOP_TILING",
                "row %d at offset %d + %d bytes overflows the %d-byte TMA "
                "window (stride_bytes=%d)"
                % (r, off, TMA_LOOP_WIDTH * 4, TMA_LOOP_WINDOW_BYTES,
                   s.stride_bytes))
    addend = _np.float32(bits_f32(s.addend_bits))
    with _np.errstate(over="ignore", invalid="ignore"):
        y = _np.add(x, addend, dtype=_np.float32)
    return y.astype("<f4").tobytes()


def _tma_op(w: int) -> int:
    return ((w >> 56) << 4) | ((w >> 52) & 0xF)


def _tma_b4(w: int) -> int:
    return (w >> 32) & 0xFF


def _tma_disp20(w: int) -> int:
    v = w & 0xFFFFF
    return v - 0x100000 if (v & 0x80000) else v


def validate_tma_loop_words(words: Sequence[int],
                            spec: Any = None) -> Dict[str, Any]:
    """Static validation of P-L2a draft words (mirrors the kc-asm probe check).

    Returns a dict with ``ok``/``issues`` plus the structural facts used by
    tests and the future guard contract.  Unknown/mutated bytes are rejected;
    only the two fixed d4c/06 markers at idx 28/44 are allowed.
    """
    s = validate_tma_loop_spec(spec)
    w = [int(x) & 0xFFFFFFFFFFFFFFFF for x in words]
    issues: List[str] = []
    if len(w) < TMA_LOOP_WORDS:
        return {"ok": False, "issues": ["kernel too short (%d words)" % len(w)],
                "spec": s.to_dict()}
    if len(w) > TMA_LOOP_PADDED_WORDS:
        issues.append("too many words (%d > %d)" % (len(w),
                                                    TMA_LOOP_PADDED_WORDS))
    pad = w[TMA_LOOP_WORDS:]
    if any(x != A.NOP_WORD for x in pad):
        issues.append("padding words %d..%d must all be NOP"
                      % (TMA_LOOP_WORDS, len(w) - 1))
    src = w[:TMA_LOOP_WORDS]
    if src[:15] != [int(x) for x in A.COPY_KERNEL_WORDS[:15]]:
        issues.append("prologue words[0:15] != stock copyKernel prologue")
    d4c06 = [i for i, x in enumerate(src) if x == TMA_LOOP_D4C06_WORD]
    if tuple(d4c06) != TMA_LOOP_D4C06_INDEXES:
        issues.append("expected exactly two fixed d4c/06 markers at %s "
                      "(got %s)" % (list(TMA_LOOP_D4C06_INDEXES), d4c06))
    a00 = [i for i, x in enumerate(src) if _tma_op(x) == 0xA00]
    a20 = [i for i, x in enumerate(src) if _tma_op(x) == 0xA20]
    if a00 != [29]:
        issues.append("expected exactly one a00 at idx29 (got %s)" % a00)
    if a20 != [35]:
        issues.append("expected exactly one a20 at idx35 (got %s)" % a20)
    binds = [i for i, x in enumerate(src)
             if _tma_op(x) == 0xC00 and _tma_b4(x) in (0x50, 0x20)]
    if binds != [16, 17, 18, 19]:
        issues.append("descriptor binds must be c00/50,20 pairs at idx16..19 "
                      "(got %s)" % binds)
    # forbidden opcodes in the body region (prefix words 0..14 are stock)
    for i in range(15, len(src)):
        x = src[i]
        op = _tma_op(x)
        if op == 0xF00:
            issues.append("forbidden f00 at idx %d" % i)
        if op == 0xD54:
            issues.append("forbidden d54 at idx %d" % i)
        if op == 0xD44 and _tma_b4(x) == 0x04:
            issues.append("forbidden d44/04 at idx %d" % i)
        if op == 0xD02 and _tma_b4(x) == 0x06:
            issues.append("forbidden d02/06 (VMEM pointer stream) at idx %d"
                          % i)
        if op == 0xD60 and i not in (30, 32, 42, 43):
            issues.append("unexpected sync d60 at idx %d (allowed only "
                          "30/32/42/43 in body)" % i)
        if op == 0xD4C and x != TMA_LOOP_D4C06_WORD \
                and _tma_b4(x) not in (0x02, 0x06):
            issues.append("unexpected d4c at idx %d" % i)
    if len(src) > 15 and _tma_op(src[15]) == 0xD44:
        tgt = 15 + _tma_disp20(src[15])
        if tgt != 45:
            issues.append("d44 early exit target %d != 45" % tgt)
    else:
        issues.append("word15 is not d44 early branch")
    back = None
    for i in range(15, len(src)):
        if _tma_op(src[i]) == 0xD4C and _tma_b4(src[i]) == 0x02:
            back = i
    if back is None:
        issues.append("missing d4c/02 loop backedge")
    else:
        tgt = back + _tma_disp20(src[back])
        if tgt != 29:
            issues.append("d4c/02 backedge target %d != 29" % tgt)
    expected = build_tma_loop_words(s)
    first_diff = None
    for i in range(min(len(src), len(expected))):
        if src[i] != expected[i]:
            first_diff = i
            break
    if first_diff is not None:
        issues.append("word %d differs from frozen P-L2a recipe template "
                      "(expected %016x got %016x)"
                      % (first_diff, expected[first_diff], src[first_diff]))
    elif len(src) != len(expected):
        issues.append("source words count %d != %d" % (len(src),
                                                       len(expected)))
    ok = not issues
    return {
        "ok": ok,
        "issues": issues,
        "words": len(src),
        "padded_words": len(w),
        "d4c06_indexes": d4c06,
        "early_exit_target": (15 + _tma_disp20(src[15])
                              if len(src) > 15 else None),
        "backedge_target": (back + _tma_disp20(src[back])
                            if back is not None else None),
        "first_diff": first_diff,
        "spec": s.to_dict(),
        "default": (s.addend_bits == TMA_LOOP_DEFAULT_ADDEND_BITS
                    and s.stride_bytes == TMA_LOOP_DEFAULT_STRIDE_BYTES),
    }


def validate_tma_loop_elf(elf_bytes: bytes,
                          spec: Any = None) -> Dict[str, Any]:
    """Validate an offline ``tma_loop_v1`` draft ELF; never promotes it."""
    import xmnpu_elf as E
    s = validate_tma_loop_spec(spec)
    try:
        m = E.MidaElf.parse(elf_bytes)
    except Exception as exc:  # noqa: BLE001
        raise LoopGenError("E_LOOP_TEMPLATE",
                           "not a parseable .mida ELF: %s" % exc)
    if len(m.kernels) != 1:
        raise LoopGenError("E_LOOP_TEMPLATE",
                           "tma_loop_v1 draft ELF must hold exactly 1 kernel "
                           "(got %d)" % len(m.kernels))
    k = m.kernels[0]
    if m.module_name != TMA_LOOP_BASELINE_MODULE:
        raise LoopGenError(
            "E_LOOP_TEMPLATE",
            "module_name must stay %r (got %r)"
            % (TMA_LOOP_BASELINE_MODULE, m.module_name))
    if k.name != TMA_LOOP_BASELINE_KERNEL:
        raise LoopGenError(
            "E_LOOP_TEMPLATE",
            "kernel name must stay %r (got %r)"
            % (TMA_LOOP_BASELINE_KERNEL, k.name))
    if k.arg != TMA_LOOP_K_ARG:
        raise LoopGenError(
            "E_LOOP_ARG",
            "k_arg must stay %s (A@slot0, C@slot2, u64 count@slot4); got %s"
            % (TMA_LOOP_K_ARG.hex(), k.arg.hex()))
    if k.abi != TMA_LOOP_V1_ABI:
        raise LoopGenError("E_LOOP_ABI",
                           "k_abi differs from P-L2a V1 ABI (sreg32/vreg16/"
                           "dsmem128/control 0x2630/mode 0x18)")
    if k.info != TMA_LOOP_V1_INFO:
        raise LoopGenError("E_LOOP_TEMPLATE",
                           "k_info differs from P-L2a info 7")
    if len(k.text) != TMA_LOOP_TEXT_BYTES:
        raise LoopGenError(
            "E_LOOP_TEMPLATE",
            "k_text must be %d bytes / %d padded words (got %d bytes)"
            % (TMA_LOOP_TEXT_BYTES, TMA_LOOP_PADDED_WORDS, len(k.text)))
    words = [int.from_bytes(k.text[i:i + 8], "little")
             for i in range(0, len(k.text), 8)]
    info = validate_tma_loop_words(words, spec=s)
    if not info["ok"]:
        raise LoopGenError(
            "E_LOOP_TEMPLATE",
            "tma_loop_v1 draft structure check failed: "
            + "; ".join(info["issues"]))
    sha = hashlib.sha256(elf_bytes).hexdigest()
    if info.get("default"):
        if len(elf_bytes) != TMA_LOOP_ELF_BYTES or sha != TMA_LOOP_BASELINE_SHA256:
            raise LoopGenError(
                "E_LOOP_TEMPLATE",
                "default tma_loop_v1 draft must equal frozen P-L2a ELF "
                "(len=%d sha=%s)" % (len(elf_bytes), sha))
    info.update({
        "sha256": sha,
        "elf_bytes": len(elf_bytes),
        "elf_name": "probe_%s_%s.elf" % (TMA_LOOP_BASELINE_KERNEL,
                                         sha[:10]),
        "kernel_name": k.name,
        "module_name": m.module_name,
        "k_arg": k.arg.hex(),
        "k_abi": k.abi.hex(),
        "k_info": k.info.hex(),
        "device_verified": False,
    })
    return info


def emit_tma_loop(spec: Any = None, *, allow_unverified: bool = False
                  ) -> TmaLoopEmit:
    """Offline draft emit of ``tma_loop_v1`` (fail-closed by default).

    ``allow_unverified=True`` is for offline byte-equality tests only: it
    returns a draft emit whose ``device_verified`` stays False.  Compile paths
    (``compile_loop``/``LoopBackend``) never use it and stay blocked.
    """
    s = validate_tma_loop_spec(spec)
    if not TMA_LOOP_VERIFIED and not allow_unverified:
        raise LoopGenError(
            "E_TMA_LOOP_UNVERIFIED",
            "tma_loop_v1 is disabled: " + "; ".join(TMA_LOOP_BLOCKERS))
    elf, sha = build_tma_loop_elf(s)
    is_default = (s.addend_bits == TMA_LOOP_DEFAULT_ADDEND_BITS
                  and s.stride_bytes == TMA_LOOP_DEFAULT_STRIDE_BYTES)
    if is_default and (len(elf) != TMA_LOOP_ELF_BYTES
                       or sha != TMA_LOOP_BASELINE_SHA256):
        raise LoopGenError(
            "E_LOOP_TEMPLATE",
            "internal: default tma_loop_v1 draft diverged from P-L2a frozen "
            "ELF (len=%d sha=%s)" % (len(elf), sha))
    elf_name = "probe_%s_%s.elf" % (TMA_LOOP_BASELINE_KERNEL, sha[:10])
    return TmaLoopEmit(
        template="tma_loop_v1", abi=TMA_LOOP_DRAFT_ABI, loops_mode="tma_kernel",
        kernel_name=TMA_LOOP_BASELINE_KERNEL,
        module_name=TMA_LOOP_BASELINE_MODULE, k_arg=TMA_LOOP_K_ARG,
        extra=dict(_TMA_LOOP_EXTRA), elf_name=elf_name, elf_bytes=elf,
        elf_sha256=sha, spec=s, device_verified=False,
        notes=["offline draft only: P-L2a device probe failed (all-zero c); "
               "do not run without kc-guard2 contract + lead device window"])


# ---------------------------------------------------------------------------
# static template validator (mirrors what kc-guard2's alu_loop_v1 contract
# must enforce; useful for offline negative tests before guard lands)
# ---------------------------------------------------------------------------
ALU_LOOP_WORD_LAYOUT = {
    "pre_movi_init": 0,      # movi_v(4, init_bits)
    "pre_movi_step": 1,      # movi_v(12, step_bits)
    "pre_sync": 2,           # d60/01 sync
    "count_load": 11,        # d02/13 low 0x6004 (arg slot 4)
    "early_exit": 18,        # d44/02 -> epilogue (target 34)
    "load": 20,              # a00 load (streamed pointer)
    "alu_hook_add": 21,      # 602/01 reg=4 src=4 src=12
    "sync_after_alu": 22,    # d60/01 sync
    "alu_hook_move": 23,     # 512/00 reg=0 src=4
    "sync_before_store": 24,  # d60/01 sync
    "store": 25,             # a20 store (streamed pointer)
    "count_update": 32,      # d02/13 low 0xc004 (arg slot 4)
    "backedge": 33,          # d4c/02 -> body entry (33-13=20)
    "epilogue_d00": 34,      # d00/21 s247
    "exit": 35,              # d40/01 exit
    "nop_start": 36,         # 36..47 must be stock NOP
}
_ALU_LOOP_TMA_OPS = (0x800, 0x820, 0xC00)


def _signed20(w: int) -> int:
    v = w & 0xFFFFF
    return v - 0x100000 if v & 0x80000 else v


def _movi_shape_ok(w: int, reg: int) -> bool:
    imm = w & 0xFFFFFFFF
    return w == A.movi_v(reg, imm)


def validate_alu_loop_words(words: Sequence[int]) -> Dict[str, Any]:
    """Strict check of the 48-word P-M1 skeleton (offline; no device).

    Only words 0/1 (pre_prologue ``movi_v`` immediates) may vary.  Branch
    targets are additionally verified dynamically (d44 -> 34, d4c -> 20).
    """
    ws = [int(w) & 0xFFFFFFFFFFFFFFFF for w in words]
    if len(ws) != ALU_LOOP_WORDS:
        raise LoopGenError(
            "E_LOOP_TEMPLATE",
            "alu_loop_v1 text must be exactly %d words (got %d)"
            % (ALU_LOOP_WORDS, len(ws)))
    if not _movi_shape_ok(ws[0], 4):
        raise LoopGenError("E_LOOP_ALU_BITS",
                           "word0 must be movi_v(4, init_bits)")
    if not _movi_shape_ok(ws[1], 12):
        raise LoopGenError("E_LOOP_ALU_BITS",
                           "word1 must be movi_v(12, step_bits)")
    init_bits = ws[0] & 0xFFFFFFFF
    step_bits = ws[1] & 0xFFFFFFFF
    asm = _build_asm(init_bits, step_bits)
    kd = A.kernel_def(ALU_LOOP_BASELINE_KERNEL, asm, sreg=16, vreg=16,
                      arg=_kernel_arg())
    expected = [int.from_bytes(kd.text[i:i + 8], "little")
                for i in range(0, len(kd.text), 8)]
    for i, (w, e) in enumerate(zip(ws, expected)):
        if w == e:
            continue
        op = w >> 52
        if i in (ALU_LOOP_WORD_LAYOUT["count_load"],
                 ALU_LOOP_WORD_LAYOUT["count_update"]):
            raise LoopGenError(
                "E_LOOP_COUNT_SLOT",
                "word %d: count access must stay u64 slot4 "
                "(0x6004/0xc004); slot8/u32 count variants are rejected" % i)
        if i in (ALU_LOOP_WORD_LAYOUT["early_exit"],
                 ALU_LOOP_WORD_LAYOUT["backedge"]):
            raise LoopGenError(
                "E_LOOP_BRANCH",
                "word %d: branch/target differs from the P-M1 skeleton" % i)
        if i in (ALU_LOOP_WORD_LAYOUT["load"], ALU_LOOP_WORD_LAYOUT["store"]):
            raise LoopGenError(
                "E_LOOP_BODY",
                "word %d: streamed load/store must stay the P-M1 a00/a20 "
                "stream form" % i)
        if i in (ALU_LOOP_WORD_LAYOUT["alu_hook_add"],
                 ALU_LOOP_WORD_LAYOUT["alu_hook_move"]):
            if op in _ALU_LOOP_TMA_OPS:
                raise LoopGenError(
                    "E_LOOP_TMA_IN_ALU",
                    "word %d: TMA op 0x%x is forbidden in alu_loop_v1" % (i, op))
            raise LoopGenError(
                "E_LOOP_BODY",
                "word %d: ALU hook differs from 602/01 add + 512 move" % i)
        if i in (ALU_LOOP_WORD_LAYOUT["pre_sync"],
                 ALU_LOOP_WORD_LAYOUT["sync_after_alu"],
                 ALU_LOOP_WORD_LAYOUT["sync_before_store"]):
            raise LoopGenError(
                "E_LOOP_SYNC",
                "word %d: only the approved d60/01 sync is allowed in "
                "alu_loop_v1 (no sync7/3/4 in body)" % i)
        if i >= ALU_LOOP_WORD_LAYOUT["nop_start"]:
            raise LoopGenError(
                "E_LOOP_PADDING",
                "word %d: NOP padding must be stock NOP word" % i)
        if op in _ALU_LOOP_TMA_OPS or (op == 0xD60 and ((w >> 40) & 0xF) == 4):
            raise LoopGenError(
                "E_LOOP_TMA_IN_ALU",
                "word %d: TMA op is forbidden in alu_loop_v1" % i)
        raise LoopGenError(
            "E_LOOP_TEMPLATE",
            "word %d differs from the P-M1 skeleton (0x%016x)" % (i, w))
    # dynamic branch-target checks (P-M1: d44 @18 -> 34; d4c @33 -> 20)
    early = ws[ALU_LOOP_WORD_LAYOUT["early_exit"]]
    back = ws[ALU_LOOP_WORD_LAYOUT["backedge"]]
    if not ((early >> 52) == 0xD44 and ((early >> 32) & 0xFF) == 0x02):
        raise LoopGenError("E_LOOP_BRANCH", "word18 must stay d44/02 early exit")
    if ALU_LOOP_WORD_LAYOUT["early_exit"] + _signed20(early) != 34:
        raise LoopGenError(
            "E_LOOP_BRANCH",
            "d44/02 early-exit target must resolve to epilogue word 34 "
            "(got %d)" % (18 + _signed20(early)))
    if not ((back >> 52) == 0xD4C and ((back >> 32) & 0xFF) == 0x02):
        raise LoopGenError("E_LOOP_BRANCH", "word33 must stay d4c/02 back-edge")
    if ALU_LOOP_WORD_LAYOUT["backedge"] + _signed20(back) != 20:
        raise LoopGenError(
            "E_LOOP_BRANCH",
            "d4c/02 back-edge target must resolve to body entry word 20 "
            "(got %d)" % (33 + _signed20(back)))
    # count access words: d02/13 slot 4 (0x6004 load, 0xc004 update)
    for idx, low in ((11, 0x6004), (32, 0xC004)):
        w = ws[idx]
        if (w >> 52) != 0xD02 or ((w >> 32) & 0xFF) != 0x13 \
                or (w & 0xFFFFF) != low:
            raise LoopGenError(
                "E_LOOP_COUNT_SLOT",
                "word %d must be d02/13 low 0x%x (u64 slot4)" % (idx, low))
    # epilogue d00/21 s247
    ep = ws[34]
    if (ep >> 52) != 0xD00 or ((ep >> 32) & 0xFF) != 0x21:
        raise LoopGenError("E_LOOP_TEMPLATE",
                           "word34 must be the stock d00/21 epilogue")
    return {
        "init_bits": init_bits,
        "step_bits": step_bits,
        "words": len(ws),
        "text_bytes": len(ws) * 8,
        "is_pm1_default": (init_bits == ALU_LOOP_DEFAULT_INIT_BITS
                           and step_bits == ALU_LOOP_DEFAULT_STEP_BITS),
        "early_exit_target": 34,
        "backedge_target": 20,
    }


def validate_alu_loop_elf(elf_bytes: bytes) -> Dict[str, Any]:
    """Validate an ``alu_loop_v1`` ELF against the P-M1 static skeleton."""
    import xmnpu_elf as E
    try:
        m = E.MidaElf.parse(elf_bytes)
    except Exception as exc:  # noqa: BLE001
        raise LoopGenError("E_LOOP_TEMPLATE",
                           "not a parseable .mida ELF: %s" % exc)
    if len(m.kernels) != 1:
        raise LoopGenError("E_LOOP_TEMPLATE",
                           "alu_loop_v1 ELF must hold exactly 1 kernel (got %d)"
                           % len(m.kernels))
    k = m.kernels[0]
    if m.module_name != ALU_LOOP_BASELINE_MODULE:
        raise LoopGenError(
            "E_LOOP_TEMPLATE",
            "module_name must stay %r (got %r)"
            % (ALU_LOOP_BASELINE_MODULE, m.module_name))
    if k.name != ALU_LOOP_BASELINE_KERNEL:
        raise LoopGenError(
            "E_LOOP_TEMPLATE",
            "kernel name must stay %r (got %r)"
            % (ALU_LOOP_BASELINE_KERNEL, k.name))
    base_asm = _build_asm(ALU_LOOP_DEFAULT_INIT_BITS,
                          ALU_LOOP_DEFAULT_STEP_BITS)
    base_kd = A.kernel_def(ALU_LOOP_BASELINE_KERNEL, base_asm, sreg=16,
                           vreg=16, arg=_kernel_arg())
    if k.arg != _kernel_arg():
        raise LoopGenError(
            "E_LOOP_ARG",
            "k_arg must stay %s (out ptr slot0, in ptr slot2, u64 count "
            "slot4); got %s" % (_kernel_arg().hex(), k.arg.hex()))
    if k.abi != base_kd.abi:
        raise LoopGenError("E_LOOP_ABI",
                           "k_abi differs from sreg=16/vreg=16 baseline")
    if k.info != base_kd.info:
        raise LoopGenError("E_LOOP_TEMPLATE",
                           "k_info differs from baseline")
    if len(k.text) != ALU_LOOP_TEXT_BYTES:
        raise LoopGenError(
            "E_LOOP_TEMPLATE",
            "k_text must be %d bytes / %d words (got %d bytes)"
            % (ALU_LOOP_TEXT_BYTES, ALU_LOOP_WORDS, len(k.text)))
    words = [int.from_bytes(k.text[i:i + 8], "little")
             for i in range(0, len(k.text), 8)]
    info = validate_alu_loop_words(words)
    sha = hashlib.sha256(elf_bytes).hexdigest()
    if info["is_pm1_default"] and sha != ALU_LOOP_BASELINE_SHA256:
        raise LoopGenError(
            "E_LOOP_TEMPLATE",
            "default recipe must equal P-M1 ELF sha %s (got %s)"
            % (ALU_LOOP_BASELINE_SHA256, sha))
    info.update({
        "sha256": sha,
        "elf_bytes": len(elf_bytes),
        "elf_name": "loop_alu_%s.elf" % sha[:12],
        "kernel_name": k.name,
        "module_name": m.module_name,
        "k_arg": k.arg.hex(),
    })
    return info


# ---------------------------------------------------------------------------
# backend facade / compile entry points
# ---------------------------------------------------------------------------
def compile_loop(program: Any, *, loops_mode: Optional[str] = None) -> Any:
    """Compile a TileProgram (compile-time expand) or LoopSpec (alu_kernel).

    * ``TileGen.TileProgram``: returns ``TileEmit`` from
      ``xmnpu_tilegen.compile_tile_program(..., loops_mode="expand")``; this is
      the default path used by GC and leaves canonical keys / plans unchanged.
    * ``LoopSpec`` / dict: ``loops_mode`` defaults to ``"alu_kernel"`` and
      returns :class:`LoopEmit`.  ``tma_loop_v1`` fails closed with
      ``E_TMA_LOOP_UNVERIFIED``.
    """
    if isinstance(program, TG.TileProgram):
        mode = "expand" if loops_mode is None else loops_mode
        if mode != "expand":
            raise LoopGenError(
                "E_LOOP_MODE",
                "TileProgram only supports loops_mode='expand' in loopgen S2 "
                "(got %r); alu_loop_v1 kernels are compiled from LoopSpec"
                % (mode,))
        return TG.compile_tile_program(program, loops_mode="expand")
    if is_kcir_loop(program):
        # validate first so malformed kc-ir programs report diagnostics; valid
        # tma_loop_v1 stays blocked by P-L2a/guard (never emits an ELF here).
        prog = parse_kcir_loop(program)
        raise LoopGenError(
            "E_TMA_LOOP_UNVERIFIED",
            "kc-ir loop %s (%s) is blocked: %s"
            % (prog.name, prog.template,
               "; ".join(prog.generation_blockers())))
    if isinstance(program, (LoopSpec, dict)):
        mode = "alu_kernel" if loops_mode is None else loops_mode
        if mode not in ("alu_kernel",):
            raise LoopGenError(
                "E_LOOP_MODE",
                "LoopSpec requires loops_mode='alu_kernel' (got %r); use a "
                "TileProgram for compile-time expand" % (mode,))
        return emit_alu_loop(program)
    raise LoopGenError("E_LOOP_PROGRAM",
                       "unsupported program type %s" % type(program).__name__)


class LoopBackend:
    """Minimal backend facade aligned with kc-ir TileBackend/supports shape."""

    name = "loopgen"
    version = LOOPGEN_VERSION

    def supports(self, program_or_template: Any,
                 loops_mode: Optional[str] = None) -> bool:
        return supports(program_or_template, loops_mode=loops_mode)

    def status(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "templates": list(TEMPLATES),
            "supported_templates": list(SUPPORTED_TEMPLATES),
            "blocked_templates": ["tma_loop_v1"],
            "tma_loop_v1": tma_loop_status(),
            "alu_loop_v1_baseline_sha256": ALU_LOOP_BASELINE_SHA256,
            "alu_loop_v1_device_runs": 1,
        }

    def compile(self, program: Any, loops_mode: Optional[str] = None) -> Any:
        return compile_loop(program, loops_mode=loops_mode)


# ---------------------------------------------------------------------------
# selftest / CLI (offline only; never touches device or guard)
# ---------------------------------------------------------------------------
def selftest(verbose: bool = True) -> int:
    checks = 0

    def ok(cond: bool, msg: str) -> None:
        nonlocal checks
        if not cond:
            raise AssertionError("selftest failed: " + msg)
        checks += 1

    # 1) default recipe reproduces P-M1 ELF byte for byte
    em = emit_alu_loop()
    ok(em.elf_sha256 == ALU_LOOP_BASELINE_SHA256, "baseline sha")
    ok(len(em.elf_bytes) == ALU_LOOP_ELF_BYTES, "baseline size")
    ok(em.elf_name == "loop_alu_%s.elf" % ALU_LOOP_BASELINE_SHA256[:12],
       "elf name")
    ok(em.plan_args() == ["arg=ptr:out", "arg=ptr:in", "arg=u64:8"],
       "plan args")
    ok(em.plan_args(5) == ["arg=ptr:out", "arg=ptr:in", "arg=u64:5"],
       "plan args override")
    ok(A.make_arg([0, 2, 4], dtype=3) == em.k_arg, "k_arg")

    # 2) interpret matches P-M1 expected
    ref = em.interpret(8)
    ok(len(ref) == 4096, "ref len")
    ok(struct.unpack("<8f", ref[:32]) == (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0),
       "ref values")
    ok(ref[32:] == b"\x00" * (4096 - 32), "ref tail zeros")
    ok(interpret_alu_loop({"alu": {"init_f32": 1.0, "step_f32": 0.5}}, count=3)[:12]
       == struct.pack("<3f", 1.5, 2.0, 2.5), "sequential f32 accumulation")

    # 3) supports / tma_loop_v1 blocked
    be = LoopBackend()
    ok(be.supports("alu_loop_v1") is True, "supports alu")
    ok(be.supports("tma_loop_v1") is False, "tma blocked supports")
    ok(be.supports(LoopSpec(template="tma_loop_v1")) is False, "tma spec blocked")
    try:
        emit_alu_loop({"template": "tma_loop_v1"})
        ok(False, "tma should raise")
    except LoopGenError as e:
        ok(e.code == "E_TMA_LOOP_UNVERIFIED", "tma error code")

    # 4) negative checks (code + presence)
    negatives = [
        ({"template": "bogus"}, "E_LOOP_TEMPLATE"),
        ({"abi": "wrong"}, "E_LOOP_ABI"),
        ({"count": {"kind": "u64_argv4", "slot": 8}}, "E_LOOP_COUNT_SLOT"),
        ({"count": {"kind": "u32_argv4", "slot": 4}}, "E_LOOP_COUNT_SLOT"),
        ({"count": {"value": 0}}, "E_LOOP_COUNT_VALUE"),
        ({"count": {"value": 1025}}, "E_LOOP_COUNT_VALUE"),
        ({"tiling": {"width": 7}}, "E_ROW_ALIGN"),
        ({"tiling": {"width": 8, "rows": 200}}, "E_LOOP_TILING"),
        ({"tiling": {"width": 8, "in_dtype": "f16"}}, "E_LOOP_DTYPE"),
        ({"advance": {"kind": "delta_bytes", "delta": 4}}, "E_LOOP_ADVANCE"),
        ({"predication": {"kind": "mask"}}, "E_LOOP_PREDICATION"),
        ({"row_fallback": True}, "E_LOOP_ROW_FALLBACK_CONFLICT"),
        ({"alu": {"init_bits": 0x100000000}}, "E_LOOP_ALU_BITS"),
        ({"loop_var": "j"}, "E_LOOP_TILING"),
    ]
    for spec, code in negatives:
        try:
            validate_loop_spec(spec)
            ok(False, "negative %r must raise %s" % (spec, code))
        except LoopGenError as e:
            ok(e.code == code, "negative %r expected %s got %s (%s)"
               % (spec, code, e.code, e))

    # 5) row_fallback mutual exclusion on node fields
    try:
        validate_node_loop({"id": "n0", "row_fallback": True,
                            "loop": {"template": "alu_loop_v1"}})
        ok(False, "conflict must raise")
    except LoopGenError as e:
        ok(e.code == "E_LOOP_ROW_FALLBACK_CONFLICT", "conflict code")
    try:
        check_row_fallback_conflict({"id": "n0", "loop": "alu_loop_v1"})
        ok(True, "loop-only node ok")
    except LoopGenError:
        ok(False, "loop-only node must pass")
    ok(validate_node_loop({"id": "n0", "loop": {"template": "alu_loop_v1"}})
       .template == "alu_loop_v1", "validate node loop")

    # 6) non-default immediate recipe: deterministic, same 48w skeleton
    em2 = emit_alu_loop({"alu": {"init_f32": 1.0, "step_f32": 0.5}})
    ok(len(em2.elf_bytes) == ALU_LOOP_ELF_BYTES, "nondefault size")
    ok(em2.elf_sha256 != em.elf_sha256, "nondefault sha differs")
    ok(em2.elf_sha256 == emit_alu_loop(
        {"alu": {"init_bits": f32_bits(1.0), "step_bits": f32_bits(0.5)}})
       .elf_sha256, "nondefault deterministic")
    # words identical to baseline except the two movi_v immediates
    w1 = _build_asm(0, ALU_LOOP_DEFAULT_STEP_BITS).words
    w2 = _build_asm(f32_bits(1.0), f32_bits(0.5)).words
    diff = [i for i, (x, y) in enumerate(zip(w1, w2)) if x != y]
    ok(diff == [0, 1], "only pre_prologue immediates differ: %r" % (diff,))

    # 7) static template validator (words + ELF) incl. one mutation
    v = validate_alu_loop_elf(em.elf_bytes)
    ok(v["is_pm1_default"] and v["sha256"] == ALU_LOOP_BASELINE_SHA256,
       "validate default ELF")
    v2 = validate_alu_loop_elf(em2.elf_bytes)
    ok(v2["init_bits"] == f32_bits(1.0)
       and v2["step_bits"] == f32_bits(0.5), "validate nondefault ELF")
    words = baseline_loop_words()
    bad = list(words)
    bad[11] = A.word(0xD02, 0x13, 0x6008, reg=0)
    try:
        validate_alu_loop_words(bad)
        ok(False, "slot8 count mutation must fail")
    except LoopGenError as e:
        ok(e.code == "E_LOOP_COUNT_SLOT", "slot8 count mutation code")

    # 8) row_fallback alignment parity (E_ROW_ALIGN on non 16B aligned rows)
    validate_alignment(4, 4)   # 16B ok
    validate_alignment(8, 4)   # 32B ok (P-M1)
    try:
        validate_alignment(1, 4)
        ok(False, "W=1 f32 should fail E_ROW_ALIGN")
    except LoopGenError as e:
        ok(e.code == "E_ROW_ALIGN", "align code")
    try:
        validate_alignment(7, 4)
        ok(False, "W=7 f32 should fail E_ROW_ALIGN")
    except LoopGenError as e:
        ok(e.code == "E_ROW_ALIGN", "align code 2")

    if verbose:
        print("loopgen selftest: %d checks PASS (version=%s)" % (checks,
                                                                 LOOPGEN_VERSION))
    return checks


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="xmnpu TileIR LoopGen (offline)")
    ap.add_argument("--selftest", action="store_true",
                    help="run offline self-check")
    ap.add_argument("--emit-elf", metavar="DIR", default=None,
                    help="write the default alu_loop_v1 ELF to DIR (offline)")
    ap.add_argument("--init-f32", type=float, default=None)
    ap.add_argument("--step-f32", type=float, default=None)
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        selftest(verbose=True)
        return 0
    if args.emit_elf:
        spec = {}
        if args.init_f32 is not None or args.step_f32 is not None:
            spec["alu"] = {}
            if args.init_f32 is not None:
                spec["alu"]["init_f32"] = args.init_f32
            if args.step_f32 is not None:
                spec["alu"]["step_f32"] = args.step_f32
        em = emit_alu_loop(spec)
        os.makedirs(args.emit_elf, exist_ok=True)
        path = os.path.join(args.emit_elf, em.elf_name)
        with open(path, "wb") as f:
            f.write(em.elf_bytes)
        print("wrote %s (%d bytes, sha256 %s)" % (path, len(em.elf_bytes),
                                                  em.elf_sha256))
        if args.summary:
            import json
            print(json.dumps(em.summary(), ensure_ascii=False, indent=2))
        return 0
    if args.summary:
        import json
        print(json.dumps(emit_alu_loop().summary(), ensure_ascii=False, indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
