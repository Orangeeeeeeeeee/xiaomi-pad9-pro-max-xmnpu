#!/usr/bin/env python3
"""xmnpu P2 E1: pure-VMEM zero-trip / counted-copy offline probe candidate.

This is the **offline candidate** stage for E1, not a device approval and not a
TMA loop.  The kernel is the stock, device-verified ``copyKernel`` 32-word
skeleton, rebuilt through ``xmnpu_asm.copykernel_asm()`` (the DSL path that is
byte-for-byte identical to the verified stock ELF when stock names are used).
Only the module and kernel names are changed, and they are deliberately the
same lengths as the stock names so the two ELFs have the same 1560-byte size
and the raw byte diff is only the name strings (same 32 text words, same ABI,
same info and same arg stream).

E1 semantics under test (to be proven by a separately approved device window;
offline expected values are CPU-reference expectations, not a simulation):

  * copyKernel copies u8 elements: 1 element = 1 byte.
  * ``len`` is a u64 at inline argument slot 4 (``arg=u64:N``).
  * N in {0, 1, 2} only.  N=0 must take the stock ``d44/02`` early exit and
    leave the whole 8-byte output buffer at the 0x55 canary.  N=1/2 copies
    the first 1/2 bytes and leaves the rest of the buffer untouched.

No TMA descriptor, a00/a20/f00/f10 word, C_SETUP, new d00 family word or
unknown literal is introduced.  All 32 instruction words are checked against
the stock ELF and ``xmnpu_asm.COPY_KERNEL_WORDS``.

Offline only: this module performs no device, adb, push, network, subprocess or
shell access.  Artifacts go to ``artifacts/xmnpu/p2e1/``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
from typing import Any, Dict, List, Optional, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import xmnpu_asm as A
import xmnpu_elf as E


# ---------------------------------------------------------------------------
# Pinned baseline and candidate names
# ---------------------------------------------------------------------------
ARTIFACT_DIR = os.path.join(_ROOT, "artifacts", "xmnpu", "p2e1")
STOCK_ELF = os.path.join(_ROOT, "artifacts", "xmnpu", "kernels", "asm_copyKernel.elf")
STOCK_ELF07 = os.path.join(_ROOT, "artifacts", "mac-analysis", "kernels", "elf07_copyKernel.elf")

STOCK_ELF_SHA256 = "b635c78773c08b631fa6a1c1c572f2570d23614eca54e38a3e73c6de6e9ec449"
STOCK_ELF07_SHA256 = "79fb48098b69033b63a2d97a15031b278fe3fe067b72b5195a82eae6c3fd29c3"
STOCK_MODULE_NAME = "xmnpu_asm_copy.mida"
STOCK_KERNEL_NAME = "copyKernel"
STOCK_KERNEL_TEXT_SHA256 = "902a0ee8ef76fb0e810482eb905eb1576f26062c3fb8b440f6d27c3b658f04b0"

# Same lengths as stock names on purpose (module 19 bytes, kernel 10 bytes):
# the candidate ELF keeps the stock 1560-byte size and the only differing raw
# bytes are the name strings.
KERNEL_NAME = "e1VmemLoop"
MODULE_NAME = "p2e1_vmem_loop.mida"
ELF_NAME = "e1_vmem_loop.elf"
INDEX_NAME = "index.json"

ELF_SHA256 = "4d94ea9aeda6c26c030de4683199ddc3aeff88346100c75a3105a6fa921feed1"
ELF_SIZE = 1560
ELF_DIFF_BYTES = 61

COUNTS = (0, 1, 2)
ARG_SLOTS = (0, 2, 4)
ARG_DTYPE = 3  # 8-byte inline argument
SREG = 16
VREG = 2
DSMEM = 0
CONTROL_RAW = 0x2620
MODE_RAW = 0x18

ABI_HEX = "100200002026000018000000"
INFO_HEX = "000000000000000004040000"
ARG_HEX = "000302030403"

BUF_BYTES = 8
CANARY = 0x55
# Fixed, deterministic, non-zero, non-canary, all distinct bytes.
INPUT_BYTES = bytes((0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF))
INPUT_SHA256 = hashlib.sha256(INPUT_BYTES).hexdigest()

ALLOWED_OPS_TEXT = (
    "stock copyKernel 32-word VMEM skeleton only; no TMA descriptor / "
    "f00 / f10 / a00 / a20 / C_SETUP / new d00-family / unknown literal"
)

WORD_ROLES = (
    "stock verified prologue prefix15 (TEMPLATE_COPY_PREFIX15)",
    "stock verified prologue prefix15 (TEMPLATE_COPY_PREFIX15)",
    "stock verified prologue prefix15 (TEMPLATE_COPY_PREFIX15)",
    "stock verified prologue prefix15 (TEMPLATE_COPY_PREFIX15)",
    "stock verified prologue prefix15 (TEMPLATE_COPY_PREFIX15)",
    "stock verified prologue prefix15 (TEMPLATE_COPY_PREFIX15)",
    "stock verified prologue prefix15 (TEMPLATE_COPY_PREFIX15)",
    "stock verified prologue prefix15 (TEMPLATE_COPY_PREFIX15)",
    "stock verified prologue prefix15 (TEMPLATE_COPY_PREFIX15)",
    "stock verified prologue prefix15 (TEMPLATE_COPY_PREFIX15)",
    "stock verified prologue prefix15 (TEMPLATE_COPY_PREFIX15)",
    "stock verified prologue prefix15 (TEMPLATE_COPY_PREFIX15)",
    "stock verified prologue prefix15 (TEMPLATE_COPY_PREFIX15)",
    "stock verified prologue prefix15 (TEMPLATE_COPY_PREFIX15)",
    "stock verified prologue prefix15 (TEMPLATE_COPY_PREFIX15)",
    "d44/02 count==0 early-exit guard -> epilogue word 28",
    "body: movi_s s6=1 (u8 byte stride)",
    "body: VMEM load in -> v0 (b4=0x30 u8, address sreg s2)",
    "body: canonical sync",
    "body: VMEM store v0 -> out (b4=0x30 u8, address sreg s0)",
    "stock loop tail: word 20",
    "stock loop tail: word 21",
    "stock loop tail: word 22",
    "stock loop tail: word 23",
    "stock loop tail: word 24",
    "stock loop tail: word 25",
    "stock loop tail: word 26 (d02/13 0xc004 count refresh)",
    "d4c/02 back-edge -> body word 17",
    "epilogue d00/21 0x80f7",
    "EXIT",
    "NOP padding",
    "NOP padding",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str) -> str:
    with open(path, "rb") as fh:
        return sha256_bytes(fh.read())


def require_count(count: Any) -> int:
    """Accept only the three E1 count values, strictly as ints (not bool)."""
    if isinstance(count, bool) or not isinstance(count, int):
        raise ValueError("count must be an int in {0,1,2}, got %r" % (count,))
    if count not in COUNTS:
        raise ValueError("count must be in {0,1,2}, got %r" % (count,))
    return count


def plan_name(count: int) -> str:
    return "e1_count%d.plan" % require_count(count)


def input_name(count: int) -> str:
    return "e1_count%d.input.bin" % require_count(count)


def expected_name(count: int) -> str:
    return "e1_count%d.expected.bin" % require_count(count)


def meta_name(count: int) -> str:
    return "e1_count%d.meta.json" % require_count(count)


def make_count_arg() -> bytes:
    """The exact stock inline-arg stream: slots 0,2,4 each dtype=3 (u64)."""
    arg = A.make_arg(ARG_SLOTS, dtype=ARG_DTYPE, mode=0)
    if arg.hex() != ARG_HEX:
        raise RuntimeError("arg stream mismatch: %s != %s" % (arg.hex(), ARG_HEX))
    return arg


def build_words() -> List[int]:
    """Build the 32 stock copyKernel words through the xmnpu_asm DSL."""
    text = A.copykernel_asm().bytes(align=128)
    if len(text) != 256:
        raise RuntimeError("unexpected copyKernel text length %d" % len(text))
    words = list(struct.unpack("<32Q", text))
    if words != list(A.COPY_KERNEL_WORDS):
        raise RuntimeError("DSL copyKernel words differ from COPY_KERNEL_WORDS")
    return words


def build_kernel_def(name: str = KERNEL_NAME):
    return A.kernel_def(
        name,
        A.copykernel_asm(),
        SREG,
        VREG,
        arg=make_count_arg(),
        dsmem=DSMEM,
        control_raw=CONTROL_RAW,
        mode_raw=MODE_RAW,
    )


def build_elf() -> bytes:
    return A.build_elf([build_kernel_def(KERNEL_NAME)], module_name=MODULE_NAME)


def build_plan(count: int) -> str:
    n = require_count(count)
    return (
        "# xmnpu P2 E1 pure-VMEM zero-trip/counted-copy offline probe\n"
        f"# status: OFFLINE_ONLY_NOT_APPROVED; count={n}; unit=u8; out=8B canary=0x55\n"
        "buf out 8 out\n"
        "buf in 8 zero\n"
        f"node n0 {ELF_NAME} {KERNEL_NAME} arg=ptr:out arg=ptr:in arg=u64:{n}\n"
    )


_PLAN_RE = re.compile(
    r"\A# xmnpu P2 E1 pure-VMEM zero-trip/counted-copy offline probe\n"
    r"# status: OFFLINE_ONLY_NOT_APPROVED; count=(\d+); unit=u8; out=8B canary=0x55\n"
    r"buf out 8 out\n"
    r"buf in 8 zero\n"
    r"node n0 e1_vmem_loop\.elf e1VmemLoop arg=ptr:out arg=ptr:in arg=u64:(\d+)\n\Z"
)


def validate_plan_text(text: str) -> List[str]:
    """Strict canonical-plan check for the three E1 cases.

    This is stronger than the current generic guard plan policy: it rejects
    any TMA token, u32+dummy or slot-8 argument, count outside {0,1,2},
    wrong buffer capacity/init, missing/extra node and truncation.
    """
    errors: List[str] = []
    if not isinstance(text, str):
        return ["plan text is not str"]
    low = text.lower()
    for bad in ("tma", "a00", "a20", "f00", "f10", "c_setup", "d60"):
        # 'a00'/'a20' etc. are not expected anywhere in the canonical plan;
        # do not false-positive on the digit-only count fields.
        if re.search(r"(?<![0-9a-z])%s(?![0-9a-z])" % re.escape(bad), low):
            errors.append("prohibited TMA/token %r in plan" % bad)
    if "dummy" in low or "u32" in low:
        errors.append("u32/dummy count form is forbidden")
    if not text.endswith("\n"):
        errors.append("plan truncated (missing final newline)")
    m = _PLAN_RE.match(text)
    if m:
        c1, c2 = int(m.group(1)), int(m.group(2))
        if c1 not in COUNTS:
            errors.append("count %d not in {0,1,2}" % c1)
        if c1 != c2:
            errors.append("plan count mismatch between header/node")
    else:
        # Classify common invalid count values for a useful diagnostic.
        cm = re.search(r"arg=u64:(-?\d+)", text)
        if cm and int(cm.group(1)) not in COUNTS:
            errors.append("count %s not in {0,1,2}" % cm.group(1))
        elif re.search(r"arg=u64:\d+", text) is None:
            errors.append("plan has no canonical arg=u64:<count> line")
        else:
            errors.append("plan is not a canonical E1 count0/1/2 plan")
    return errors


def validate_plan_file(path: str, count: int) -> List[str]:
    errors: List[str] = []
    try:
        raw = open(path, "rb").read()
        text = raw.decode("utf-8")
    except Exception as exc:  # noqa: BLE001
        return ["cannot read plan %s: %s" % (path, exc)]
    errors.extend(validate_plan_text(text))
    if not errors and raw != build_plan(count).encode("utf-8"):
        errors.append("plan bytes are not byte-identical to canonical build_plan")
    return errors


def make_input() -> bytes:
    return bytes(INPUT_BYTES)


def cpu_reference_out(count: int, input_bytes: bytes = INPUT_BYTES) -> bytes:
    """CPU reference for the E1 output contract (u8 elements; 8-byte buffer).

    This is the *expected* behavior contract for E1, not a VMEM simulation.
    """
    n = require_count(count)
    if not isinstance(input_bytes, (bytes, bytearray)):
        raise ValueError("input_bytes must be bytes")
    if len(input_bytes) != BUF_BYTES:
        raise ValueError("input must be exactly %d bytes" % BUF_BYTES)
    out = bytearray([CANARY] * BUF_BYTES)
    out[:n] = bytes(input_bytes[:n])
    return bytes(out)


def make_expected(count: int) -> bytes:
    return cpu_reference_out(count, make_input())


def check_elf_bytes(data: bytes, expected_sha: Optional[str] = ELF_SHA256) -> List[str]:
    """Local strict validator for the candidate ELF (32 words + metadata)."""
    errors: List[str] = []
    if not isinstance(data, (bytes, bytearray)):
        return ["ELF data is not bytes"]
    data = bytes(data)
    if expected_sha is not None and sha256_bytes(data) != expected_sha:
        errors.append("ELF sha256 %s != pinned %s" % (sha256_bytes(data), expected_sha))
    if len(data) != ELF_SIZE:
        errors.append("ELF size %d != %d" % (len(data), ELF_SIZE))
    try:
        elf = E.MidaElf.parse(data)
    except Exception as exc:  # noqa: BLE001
        return errors + ["ELF parse failed: %s" % exc]
    if elf.module_name != MODULE_NAME:
        errors.append("module name %r != %r" % (elf.module_name, MODULE_NAME))
    if len(elf.kernels) != 1:
        errors.append("kernel count %d != 1" % len(elf.kernels))
    if not elf.kernels:
        return errors
    k = elf.kernels[0]
    if k.name != KERNEL_NAME:
        errors.append("kernel name %r != %r" % (k.name, KERNEL_NAME))
    if k.text != A.copykernel_asm().bytes(align=128):
        errors.append("kernel text differs from stock copyKernel words")
    if len(k.text) != 256:
        errors.append("kernel text length %d != 256" % len(k.text))
    if sha256_bytes(k.text) != STOCK_KERNEL_TEXT_SHA256:
        errors.append("kernel text sha256 %s != stock %s"
                      % (sha256_bytes(k.text), STOCK_KERNEL_TEXT_SHA256))
    if k.abi.hex() != ABI_HEX:
        errors.append("ABI %s != %s" % (k.abi.hex(), ABI_HEX))
    if k.info.hex() != INFO_HEX:
        errors.append("INFO %s != %s" % (k.info.hex(), INFO_HEX))
    if k.arg.hex() != ARG_HEX:
        errors.append("ARG %s != %s" % (k.arg.hex(), ARG_HEX))
    if k.dsmem != DSMEM:
        errors.append("dsmem %d != %d" % (k.dsmem, DSMEM))
    if data != build_elf():
        errors.append("ELF is not byte-identical to deterministic build_elf()")
    # Reject any TMA/other op word injected by mutation.
    for idx, w in enumerate(struct.unpack("<%dQ" % (len(k.text) // 8), k.text)):
        if w not in A.COPY_KERNEL_WORDS:
            errors.append("word %d 0x%016x is not from the stock 32-word set" % (idx, w))
    return errors


def check_stock_contract() -> Dict[str, Any]:
    """Verify stock pins, DSL rebuild identity, and the elf07 reference."""
    out: Dict[str, Any] = {}
    if not os.path.isfile(STOCK_ELF):
        raise RuntimeError("stock ELF missing: %s" % STOCK_ELF)
    stock = open(STOCK_ELF, "rb").read()
    if sha256_bytes(stock) != STOCK_ELF_SHA256:
        raise RuntimeError("stock ELF sha256 mismatch")
    se = E.MidaElf.parse(stock)
    if se.module_name != STOCK_MODULE_NAME or len(se.kernels) != 1:
        raise RuntimeError("stock ELF module/kernel layout mismatch")
    sk = se.kernels[0]
    if sk.name != STOCK_KERNEL_NAME:
        raise RuntimeError("stock kernel name mismatch")
    words = build_words()
    if list(struct.unpack("<32Q", sk.text)) != words:
        raise RuntimeError("stock text words differ from DSL build_words()")
    if sha256_bytes(sk.text) != STOCK_KERNEL_TEXT_SHA256:
        raise RuntimeError("stock kernel text hash mismatch")
    if sk.abi.hex() != ABI_HEX or sk.info.hex() != INFO_HEX:
        raise RuntimeError("stock ABI/INFO mismatch")
    if sk.arg.hex() != ARG_HEX or sk.dsmem != DSMEM:
        raise RuntimeError("stock ARG/dsmem mismatch")
    rebuilt = A.build_elf(
        [build_kernel_def(STOCK_KERNEL_NAME)],
        module_name=STOCK_MODULE_NAME,
    )
    if rebuilt != stock:
        raise RuntimeError("stock-named DSL rebuild is not byte-identical to stock ELF")
    out["stock_elf_sha256"] = STOCK_ELF_SHA256
    out["stock_size"] = len(stock)
    out["stock_module"] = STOCK_MODULE_NAME
    out["stock_kernel"] = STOCK_KERNEL_NAME
    out["stock_kernel_text_sha256"] = STOCK_KERNEL_TEXT_SHA256
    out["stock_words_32_equal"] = True
    out["stock_named_rebuild_byte_identical"] = True

    if os.path.isfile(STOCK_ELF07):
        e7 = open(STOCK_ELF07, "rb").read()
        if sha256_bytes(e7) != STOCK_ELF07_SHA256:
            raise RuntimeError("elf07_copyKernel sha256 mismatch")
        m7 = E.MidaElf.parse(e7)
        if len(m7.kernels) < 9 or m7.kernels[8].name != STOCK_KERNEL_NAME:
            raise RuntimeError("elf07 kernel[8] is not copyKernel")
        k7 = m7.kernels[8]
        if list(struct.unpack("<32Q", k7.text)) != words:
            raise RuntimeError("elf07 copyKernel words differ")
        if k7.abi.hex() != ABI_HEX or k7.info.hex() != INFO_HEX \
                or k7.arg.hex() != ARG_HEX or k7.dsmem != DSMEM:
            raise RuntimeError("elf07 copyKernel metadata differs")
        out["elf07_sha256"] = STOCK_ELF07_SHA256
        out["elf07_kernel8_equal"] = True
    return out


def build_elf_diff() -> Dict[str, Any]:
    """Raw ELF byte diff between stock and candidate (expected: names only)."""
    stock = open(STOCK_ELF, "rb").read()
    cand = build_elf()
    if len(stock) != len(cand):
        return {
            "size_equal": False,
            "stock_size": len(stock),
            "candidate_size": len(cand),
            "raw_diff_possible": False,
        }
    idxs = [i for i, (a, b) in enumerate(zip(stock, cand)) if a != b]
    ranges: List[Dict[str, Any]] = []
    if idxs:
        start = prev = idxs[0]
        for i in idxs[1:]:
            if i != prev + 1:
                ranges.append({
                    "offset": "0x%x" % start,
                    "end": "0x%x" % prev,
                    "length": prev - start + 1,
                    "stock_hex": stock[start:prev + 1].hex(),
                    "candidate_hex": cand[start:prev + 1].hex(),
                })
                start = i
            prev = i
        ranges.append({
            "offset": "0x%x" % start,
            "end": "0x%x" % prev,
            "length": prev - start + 1,
            "stock_hex": stock[start:prev + 1].hex(),
            "candidate_hex": cand[start:prev + 1].hex(),
        })
    sm, cm = E.MidaElf.parse(stock), E.MidaElf.parse(cand)
    sk, ck = sm.kernels[0], cm.kernels[0]
    return {
        "stock_size": len(stock),
        "candidate_size": len(cand),
        "size_equal": True,
        "byte_diff_count": len(idxs),
        "diff_ranges": ranges,
        "kernel_text_equal": sk.text == ck.text,
        "abi_equal": sk.abi == ck.abi,
        "info_equal": sk.info == ck.info,
        "arg_equal": sk.arg == ck.arg,
        "dsmem_equal": sk.dsmem == ck.dsmem,
        "module_name": {"stock": sm.module_name, "candidate": cm.module_name},
        "kernel_name": {"stock": sk.name, "candidate": ck.name},
        "note": (
            "Same-length rename only: module xmnpu_asm_copy.mida -> "
            "p2e1_vmem_loop.mida (19 B) and kernel copyKernel -> e1VmemLoop "
            "(10 B); 32 text words, ABI, INFO, ARG and dsmem are equal."
        ),
    }


# ---------------------------------------------------------------------------
# Manifest / artifact construction
# ---------------------------------------------------------------------------
def _json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def build_guard_proposal() -> Dict[str, Any]:
    plan_shas = {str(n): sha256_bytes(build_plan(n).encode("utf-8")) for n in COUNTS}
    exp_shas = {str(n): sha256_bytes(make_expected(n)) for n in COUNTS}
    return {
        "proposed_by": "kc-asm task-13 (offline; guard NOT modified)",
        "recommended_elf_template": "counted_loop_v1",
        "recommended_plan_policy": "p2_e1_vmem_loop_v1 (new exact-SHA plan policy; proposed only)",
        "why": (
            "Kernel body/ABI/args are stock copyKernel; existing "
            "template --contract counted_loop_v1 accepts the 32 words, but the "
            "generic plan guard does not whitelist the count literal, canary or "
            "three plan SHAs. Register exact ELF SHA only after review, and add "
            "a small plan/case policy (or enforce in the E1 window wrapper)."
        ),
        "elf_sha256_whitelist": {ELF_SHA256: "counted_loop_v1"},
        "plan_sha256_whitelist": plan_shas,
        "expected_sha256_by_count": exp_shas,
        "field_whitelist": {
            "elf_size": ELF_SIZE,
            "module": MODULE_NAME,
            "kernel": KERNEL_NAME,
            "kernel_count": 1,
            "word_count": 32,
            "kernel_text_sha256": STOCK_KERNEL_TEXT_SHA256,
            "words": "all 32 words equal stock COPY_KERNEL_WORDS / TEMPLATE_COPY_PREFIX15+body+TAIL7+epilogue+EXIT+NOP",
            "abi_hex": ABI_HEX,
            "info_hex": INFO_HEX,
            "arg_hex": ARG_HEX,
            "arg_slots": list(ARG_SLOTS),
            "arg_dtype": ARG_DTYPE,
            "arg_mode": 0,
            "dsmem": DSMEM,
            "control_raw": "0x2620",
            "mode_raw": "0x18",
            "no_tma_ops": ALLOWED_OPS_TEXT,
            "count": {
                "binding": "arg=u64:<count> at slot 4; word5 high 32 bits zero",
                "allowed_values": list(COUNTS),
                "reject": ["u32+dummy", "slot 8", "count<0", "count>2", "missing/extra arg"],
            },
            "buffers": {
                "out": {"size": BUF_BYTES, "init_token": "out", "init_byte": "0x55"},
                "in": {"size": BUF_BYTES, "init_token": "zero", "loaded_by": "--in-file in:<input>"},
            },
            "input_sha256": INPUT_SHA256,
            "compare_range": "out[0:8] entire declared 8-byte buffer; not just written bytes",
            "expected_rule": "out = [0x55]*8; out[:count] = input[:count]",
            "unit_width": "u8: 1 element = 1 byte (stock copyKernel semantics)",
        },
        "required_negative_tests": [
            "count outside {0,1,2} / negative / non-int -> reject",
            "arg=u32:<count> + dummy, slot 8, missing or extra arg -> reject",
            "wrong buffer capacity (out/in != 8), out init != out, truncated plan -> reject",
            "TMA word/descriptor or unknown token injected into plan/ELF -> reject",
            "any of the 32 words or any ABI/INFO/ARG/dsmem metadata byte tampered -> reject",
            "unknown ELF/plan/input/expected SHA, wrong kernel/module name, extra kernel -> reject",
            "unregistered default template lookup -> TEMPLATE_SHA_UNKNOWN hard error (expected, not a shard failure)",
        ],
        "strict_precheck_note": (
            "Current guard: `template --contract counted_loop_v1` passes strict; "
            "`elf` and `plan` base checks also pass strict (so do not claim "
            "unregistered means base elf/plan fail); `template` with no "
            "contract fails TEMPLATE_SHA_UNKNOWN until SHA registration. "
            "Observed commands/results are recorded in the task note."
        ),
    }


def build_meta(count: int) -> Dict[str, Any]:
    n = require_count(count)
    plan_bytes = build_plan(n).encode("utf-8")
    inp = make_input()
    exp = make_expected(n)
    return {
        "schema": "xmnpu-p2-e1-vmem-loop-meta-v1",
        "status": "OFFLINE_ONLY_NOT_DEVICE_APPROVED",
        "task": "Team task-13 (P2 E1 pure-VMEM offline candidate)",
        "case": "count%d" % n,
        "count": n,
        "kernel": KERNEL_NAME,
        "module": MODULE_NAME,
        "elf": ELF_NAME,
        "elf_sha256": ELF_SHA256,
        "elf_size": ELF_SIZE,
        "plan": plan_name(n),
        "plan_sha256": sha256_bytes(plan_bytes),
        "input": input_name(n),
        "input_sha256": sha256_bytes(inp),
        "input_len": len(inp),
        "input_hex": inp.hex(),
        "expected": expected_name(n),
        "expected_sha256": sha256_bytes(exp),
        "expected_len": len(exp),
        "expected_hex": exp.hex(),
        "compare": {
            "buffer": "out",
            "offset": 0,
            "length": BUF_BYTES,
            "full_declared_buffer": True,
            "rule": "out = [0x55]*8; out[:count] = input[:count]",
        },
        "canary": "0x55",
        "unit_width": {
            "element_bytes": 1,
            "dtype": "u8",
            "evidence": (
                "tools/xmnpu_kernels.py KERNEL_META copyKernel: "
                "out[i]=in[i], i<len (u8); notes/xmnpu-asm.md:187-189,203-215"
            ),
        },
        "count_binding": {
            "slot": 4,
            "width": "u64",
            "dtype_bits": ARG_DTYPE,
            "arg_hex": ARG_HEX,
            "plan_arg": "arg=u64:%d" % n,
            "word5_high32_zero": True,
        },
        "abi_hex": ABI_HEX,
        "info_hex": INFO_HEX,
        "arg_hex": ARG_HEX,
        "dsmem": DSMEM,
        "kernel_text_sha256": STOCK_KERNEL_TEXT_SHA256,
        "words_equal_stock": True,
        "tma_words": False,
        "suggested_runner_args": [
            "timeout", "30",
            "/data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run",
            "--plan", plan_name(n),
            "--elf-dir", ".",
            "--in-file", "in:%s" % input_name(n),
            "--out-file", "out:%s.out.bin" % ("e1_count%d" % n),
        ],
        "guard": {
            "recommended_template": "counted_loop_v1",
            "registration_state": "UNREGISTERED_OFFLINE_ONLY",
            "strict_precheck": (
                "template --contract counted_loop_v1: PASS; default template: "
                "TEMPLATE_SHA_UNKNOWN until exact-SHA registration; "
                "elf/plan base checks currently PASS"
            ),
        },
    }


def build_artifacts_dict(out_dir: Optional[str] = None) -> Dict[str, Any]:
    """Return deterministic artifact mapping (filename -> bytes) + manifest."""
    if out_dir is None:
        out_dir = ARTIFACT_DIR
    stock = check_stock_contract()
    diff = build_elf_diff()
    elf_bytes = build_elf()
    if sha256_bytes(elf_bytes) != ELF_SHA256:
        raise RuntimeError("candidate ELF sha256 changed: %s" % sha256_bytes(elf_bytes))
    elf_errors = check_elf_bytes(elf_bytes)
    if elf_errors:
        raise RuntimeError("candidate ELF self-check failed: %s" % elf_errors)
    if diff.get("byte_diff_count") != ELF_DIFF_BYTES:
        raise RuntimeError("unexpected ELF byte diff count: %r" % diff.get("byte_diff_count"))
    files: Dict[str, bytes] = {ELF_NAME: elf_bytes}
    cases: List[Dict[str, Any]] = []
    for n in COUNTS:
        p = build_plan(n).encode("utf-8")
        i = make_input()
        e = make_expected(n)
        m = _json_bytes(build_meta(n))
        files[plan_name(n)] = p
        files[input_name(n)] = i
        files[expected_name(n)] = e
        files[meta_name(n)] = m
        cases.append({
            "count": n,
            "plan": plan_name(n),
            "plan_sha256": sha256_bytes(p),
            "input": input_name(n),
            "input_sha256": sha256_bytes(i),
            "expected": expected_name(n),
            "expected_sha256": sha256_bytes(e),
            "meta": meta_name(n),
            "meta_sha256": sha256_bytes(m),
            "compare_bytes": BUF_BYTES,
            "compare_range": "out[0:8] full declared buffer",
            "input_hex": i.hex(),
            "expected_hex": e.hex(),
        })
    files["index.json"] = b""  # filled below after index is built
    file_shas = {k: sha256_bytes(v) for k, v in files.items() if k != "index.json"}
    index: Dict[str, Any] = {
        "schema": "xmnpu-p2-e1-vmem-loop-index-v1",
        "task": "Team task-13 (P2 E1 pure-VMEM offline candidate)",
        "status": "OFFLINE_ONLY_NOT_DEVICE_APPROVED",
        "no_device_access": True,
        "design": {
            "semantics": (
                "stock copyKernel 32-word VMEM u8 copy; len = element count = "
                "bytes; count=0 full 8-byte canary (0x55); count=1/2 copies first "
                "1/2 bytes and leaves the rest of the 8-byte output buffer at canary"
            ),
            "unit_width": "u8 (1 element = 1 byte)",
            "count_binding": "u64 inline arg slot 4 (arg raw 000302030403); count in {0,1,2}",
            "input_hex": INPUT_BYTES.hex(),
            "input_sha256": INPUT_SHA256,
            "input_len": BUF_BYTES,
            "canary": "0x55 (runner `buf out 8 out` init)",
            "compare_range": "full declared output buffer out[0:8] (8 bytes)",
            "word_allowlist": ALLOWED_OPS_TEXT,
        },
        "stock_baseline": stock,
        "candidate": {
            "elf": ELF_NAME,
            "sha256": ELF_SHA256,
            "size": ELF_SIZE,
            "module": MODULE_NAME,
            "kernel": KERNEL_NAME,
            "kernel_count": 1,
            "word_count": 32,
            "kernel_text_sha256": STOCK_KERNEL_TEXT_SHA256,
            "words_equal_stock": True,
            "abi_hex": ABI_HEX,
            "info_hex": INFO_HEX,
            "arg_hex": ARG_HEX,
            "arg_slots": list(ARG_SLOTS),
            "arg_dtype": ARG_DTYPE,
            "arg_mode": 0,
            "dsmem": DSMEM,
            "control_raw": "0x2620",
            "mode_raw": "0x18",
            "words_hex": ["0x%016x" % w for w in build_words()],
            "word_roles": list(WORD_ROLES),
            "elf_diff": diff,
        },
        "cases": cases,
        "files": {k: file_shas[k] for k in sorted(file_shas)},
        "guard_proposal": build_guard_proposal(),
        "negative_cases": [
            "count outside {0,1,2}, bool/float/str/negative count -> ValueError",
            "u32+dummy, slot8, wrong arg order/missing/extra -> plan validator reject",
            "wrong buffer capacity/init, truncated plan, extra node/TMA token -> reject",
            "any word or ABI/INFO/ARG/dsmem tamper -> ELF validator/guard reject",
            "unknown/mismatched ELF/plan/input/expected SHA -> reject",
            "unregistered default template lookup -> TEMPLATE_SHA_UNKNOWN (hard)",
        ],
        "unresolved": [
            "E1 hardware behavior not executed in this task; requires lead-approved single window.",
            "Generic guard plan policy does not enforce count/plan whitelist; see guard_proposal (not modified here).",
            "Offline CPU reference models expected canary/copy behavior only; no VMEM simulator was used.",
        ],
    }
    idx_bytes = _json_bytes(index)
    files["index.json"] = idx_bytes
    index["_index_sha256"] = sha256_bytes(idx_bytes)  # not written into itself
    index.pop("_index_sha256")
    return {"files": files, "index": index}


def emit_all(out_dir: Optional[str] = None) -> Dict[str, Any]:
    if out_dir is None:
        out_dir = ARTIFACT_DIR
    os.makedirs(out_dir, exist_ok=True)
    built = build_artifacts_dict(out_dir)
    files = built["files"]
    # Remove stale expected outputs from a previous run of this tool only.
    expected_names = set(files)
    for fn in os.listdir(out_dir):
        if fn.startswith("e1_count") or fn in (ELF_NAME, INDEX_NAME):
            if fn not in expected_names:
                os.remove(os.path.join(out_dir, fn))
    for fn in sorted(files):
        with open(os.path.join(out_dir, fn), "wb") as fh:
            fh.write(files[fn])
    return built["index"]


def check_artifacts(out_dir: Optional[str] = None) -> List[str]:
    if out_dir is None:
        out_dir = ARTIFACT_DIR
    errors: List[str] = []
    if not os.path.isdir(out_dir):
        return ["artifact directory missing: %s" % out_dir]
    try:
        built = build_artifacts_dict(out_dir)
    except Exception as exc:  # noqa: BLE001
        return ["rebuild failed: %s" % exc]
    files = built["files"]
    for fn in sorted(files):
        path = os.path.join(out_dir, fn)
        if not os.path.isfile(path):
            errors.append("missing artifact %s" % fn)
            continue
        raw = open(path, "rb").read()
        if raw != files[fn]:
            errors.append("artifact %s is not byte-identical to deterministic rebuild" % fn)
        if fn != INDEX_NAME and sha256_bytes(raw) != built["index"]["files"].get(fn):
            errors.append("artifact %s sha mismatch in index" % fn)
    # Extra files in out_dir are not part of the pinned manifest.
    for fn in sorted(os.listdir(out_dir)):
        if fn not in files:
            errors.append("unexpected file in artifact dir: %s" % fn)
    try:
        idx = json.loads(open(os.path.join(out_dir, INDEX_NAME), encoding="utf-8").read())
    except Exception as exc:  # noqa: BLE001
        return errors + ["index.json unreadable: %s" % exc]
    for c in idx.get("cases", []):
        n = c.get("count")
        if n not in COUNTS:
            errors.append("index case count invalid: %r" % (n,))
            continue
        for key in ("plan", "input", "expected", "meta"):
            fn = c.get(key)
            sh = c.get(key + "_sha256")
            path = os.path.join(out_dir, fn)
            if not os.path.isfile(path) or sha256_file(path) != sh:
                errors.append("case %s %s sha mismatch" % (n, key))
        e = open(os.path.join(out_dir, c["expected"]), "rb").read()
        if e != make_expected(n):
            errors.append("case %s expected bytes differ from CPU reference" % n)
        if len(e) != BUF_BYTES:
            errors.append("case %s expected length != %d" % (n, BUF_BYTES))
        ptxt = open(os.path.join(out_dir, c["plan"]), encoding="utf-8").read()
        perr = validate_plan_text(ptxt)
        if perr:
            errors.append("case %s plan invalid: %s" % (n, perr))
    elf_path = os.path.join(out_dir, ELF_NAME)
    if os.path.isfile(elf_path):
        errors.extend(check_elf_bytes(open(elf_path, "rb").read()))
    else:
        errors.append("missing %s" % ELF_NAME)
    for req in (
        "e1_count0.plan", "e1_count1.plan", "e1_count2.plan",
        "e1_count0.input.bin", "e1_count1.input.bin", "e1_count2.input.bin",
        "e1_count0.expected.bin", "e1_count1.expected.bin", "e1_count2.expected.bin",
        "e1_count0.meta.json", "e1_count1.meta.json", "e1_count2.meta.json",
        ELF_NAME, INDEX_NAME,
    ):
        if not os.path.isfile(os.path.join(out_dir, req)):
            errors.append("missing required artifact %s" % req)
    return errors


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="xmnpu P2 E1 pure-VMEM offline probe candidate (no device access)"
    )
    ap.add_argument("--emit", action="store_true", help="write artifacts/xmnpu/p2e1")
    ap.add_argument("--check", action="store_true", help="rebuild and verify artifacts")
    ap.add_argument("--out-dir", default=None, help="override artifacts/xmnpu/p2e1")
    ap.add_argument("--json", action="store_true", help="print index JSON")
    args = ap.parse_args(argv)
    if not args.emit and not args.check:
        ap.print_help()
        return 2
    out_dir = args.out_dir or ARTIFACT_DIR
    if args.emit:
        idx = emit_all(out_dir)
        if args.json:
            print(json.dumps(idx, ensure_ascii=False, indent=2, sort_keys=True))
    if args.check:
        errors = check_artifacts(out_dir)
        if errors:
            for e in errors:
                print("FAIL: %s" % e)
            return 1
        print("P2 E1 artifacts OK: %s" % out_dir)
        print("  ELF %s sha256=%s size=%d" % (ELF_NAME, ELF_SHA256, ELF_SIZE))
        print("  ELF diff vs stock: %d bytes (same-length module/kernel rename only)"
              % ELF_DIFF_BYTES)
        print("  stock kernel text sha256=%s (32/32 words equal)"
              % STOCK_KERNEL_TEXT_SHA256)
        for n in COUNTS:
            print("  count=%d plan=%s expected=%s (%s) input=%s"
                  % (n, sha256_bytes(build_plan(n).encode("utf-8"))[:12],
                     sha256_bytes(make_expected(n))[:12],
                     make_expected(n).hex(), INPUT_SHA256[:12]))
        if not args.json:
            print("  OFF-LINE ONLY: NOT DEVICE-APPROVED; no device access performed")
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
