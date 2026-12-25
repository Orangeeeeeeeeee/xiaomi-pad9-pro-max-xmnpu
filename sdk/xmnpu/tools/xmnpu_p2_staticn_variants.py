#!/usr/bin/env python3
"""Host-only static N-row TMA variant generator (P2 loop8 safe alternative).

Generates N-row TMA kernels (N=1..8) with NO runtime count, NO backedge,
NO word8 d44 change, NO B box8/AB2b, NO new descriptor ABI.  Each variant is
cropped from the device-PASS static8/S1h skeleton so only the first N rows are
loaded/stored; A/C TMA box height is the compile-time constant N.

N=8 is byte-for-byte the already device-PASS static8 ELF/plan (reused
verbatim).  N<8 variants are new ELF/plan SHAs and must pass offline
structural checks + CPU reference before any device consideration.

Offline only.  No device/adb/ssh/network access is performed here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
from typing import Any, Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import numpy as np

import xmnpu_asm as A
import xmnpu_elf as E
import xmnpu_p2_tmaloop_v5 as V5


class StaticNError(ValueError):
    """Fail-closed validation error for a static N-row variant."""


STATICN_DIR = os.path.join(_ROOT, "artifacts", "xmnpu", "p2staticn")
V5_DIR = os.path.join(_ROOT, "artifacts", "xmnpu", "p2tmaloop_v5")

PROBE = "P-L2a-staticN"
MIN_N = 1
MAX_N = 8
WIDTH = 512
ROWS = MAX_N  # storage width of the static8 reference input
DSTEM_UNITS = 128
DSMEM_BYTES = 131072
SREG = 28
VREG = 11
CONTROL_RAW = 0x2620
MODE_RAW = 0x18
INFO_RAW = 7
ARG_RAW = (0x0300, 0x0302, 0x0204, 0x0205)
KERNEL_ARG = A.make_arg_raw(list(ARG_RAW))
STATIC8_ELF_SHA256 = "61bfad37a38e5e5a8c14f56db9a8209d43247045590ced9482f29f7fffcf7cde"
STATIC8_EVIDENCE = "evidence_20261223_132237"


def _validate_n(n: Any) -> int:
    if isinstance(n, bool) or not isinstance(n, int):
        raise StaticNError("N must be an integer (1..%d), got %r" % (MAX_N, n))
    if n < MIN_N:
        raise StaticNError("N=%d rejected: need at least 1 row" % n)
    if n > MAX_N:
        raise StaticNError("N=%d exceeds bounded maximum %d" % (n, MAX_N))
    return n


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_staticn_words(n: int) -> list[int]:
    """Build the N-row static TMA kernel words.

    N=8 returns V5.build_static8_words() byte-for-byte.  N<8 crops the
    static8 load/store rows so only rows 0..N-1 remain; trailing rows'
    a00/a20 groups are removed.  No NOP padding beyond a 16-word boundary.
    """
    n = _validate_n(n)
    if n == MAX_N:
        return list(V5.build_static8_words())
    w = V5.build_static8_words()
    # Load block: keep first N a00 groups (a00 + movi + add) + final sync.
    load_section = w[36:38 + 3 * n] + [w[62]]
    # Store block: keep first N (ADD + a20) groups; non-last rows keep
    # their movi/add/sync4, last row keeps sync7+sync3.
    store_section: list[int] = []
    for r in range(n):
        base = 63 + 5 * r
        store_section.append(w[base])      # ADD
        store_section.append(w[base + 1])  # a20
        if r < n - 1:
            store_section.extend(w[base + 2:base + 5])
        else:
            store_section.extend(w[100:102])  # sync7 + sync3
    out = w[:36] + load_section + store_section + w[102:]
    while len(out) % 16:
        out.append(V5.A.nop())
    return out


def check_staticn_words(n: int, words: list[int]) -> list[str]:
    n = _validate_n(n)
    issues: list[str] = []

    def chk(cond: bool, msg: str) -> None:
        if not cond:
            issues.append(msg)

    try:
        exp = build_staticn_words(n)
    except Exception as e:  # noqa: BLE001
        return ["cannot build reference words: %r" % (e,)]
    chk(list(words) == exp, "words must equal build_staticn_words(%d)" % n)
    if n == MAX_N:
        try:
            chk(list(words) == V5.build_static8_words(),
                "N=8 words must equal static8 words")
        except Exception as e:  # noqa: BLE001
            issues.append("static8 reference unavailable: %r" % (e,))
    # No runtime-count / conditional-loop hazards (structural).
    chk(not any(V5._op_of(w) == 0xD02 for w in words),
        "no d02 word may appear")
    chk(not any(V5._op_of(w) in (0xD4C, 0xD54) and V5._b4_of(w) == 0x02
                for w in words),
        "no d4c/d54 b4=0x02 conditional-loop word may appear")
    a00s = [i for i, x in enumerate(words) if ((x >> 52) & 0xFFF) == 0xA00]
    a20s = [i for i, x in enumerate(words) if ((x >> 52) & 0xFFF) == 0xA20]
    chk(len(a00s) == n, "a00 count %d != N %d" % (len(a00s), n))
    chk(len(a20s) == n, "a20 count %d != N %d" % (len(a20s), n))
    chk(len(words) % 16 == 0, "word count %d not multiple of 16" % len(words))
    # Retained static8 setup constants (N<8 still carries 8-row f00/f10 values;
    # geometry is declared by plan/P3, not yet proven to drive TMA access).
    chk(len(words) > 29 and words[29] == 0xF00000000001700C,
        "f00 word must remain static8 value 0xf00000000001700c")
    f10s = [x for x in words if x == 0xF10000000000100C]
    chk(len(f10s) == 1, "expected exactly one f10 word 0xf10000000000100c, got %d"
        % len(f10s))
    # d44 branch count and targets retained from static8.
    d44s = [x for x in words if ((x >> 52) & 0xFFF) == 0xD44]
    chk(len(d44s) == 2, "expected 2 d44 words, got %d" % len(d44s))
    chk(sorted(x & 0xFFFF for x in d44s) == [0x17, 0x18],
        "d44 branch targets must be 0x17 and 0x18")
    # sync count scales with N (static8 has 16 for N=8).
    d60s = [x for x in words if ((x >> 52) & 0xFFF) == 0xD60]
    chk(len(d60s) == n + 8,
        "expected %d d60 sync words, got %d" % (n + 8, len(d60s)))
    # N=8 exact static8 checks reuse v5 check.
    if n == MAX_N:
        try:
            v5_issues = V5.check_static8_words(words)
            for it in v5_issues:
                issues.append("static8 check: " + it)
        except Exception as e:  # noqa: BLE001
            issues.append("static8 check unavailable: %r" % (e,))
    return issues


def kernel_name(n: int) -> str:
    n = _validate_n(n)
    if n == MAX_N:
        return V5.STATIC8_KERNEL
    return "ProbeStaticNRow%dF32" % n


def module_name(n: int) -> str:
    n = _validate_n(n)
    if n == MAX_N:
        return V5.STATIC8_MODULE
    return "probe_p2_staticn_n%d.mida" % n


def template_name(n: int) -> str:
    n = _validate_n(n)
    if n == MAX_N:
        return V5.STATIC8_TEMPLATE
    return "gemm_probe_static_nrow%d_f32" % n


def geom(n: int) -> str:
    n = _validate_n(n)
    return "512,%d,1:512,%d,1,1:512,%d,1,1" % (n, n, n)


def build_staticn_elf(n: int) -> tuple[bytes, dict[str, Any]]:
    n = _validate_n(n)
    # N=8: reuse the already device-PASS static8 ELF/plan byte-for-byte.
    if n == MAX_N:
        elfb, v5meta = V5.build_elf("static8", write=False)
        meta = dict(v5meta)
        meta["probe"] = PROBE
        meta["variant"] = "staticn_n%d" % n
        meta["template"] = template_name(n)
        meta["kernel"] = kernel_name(n)
        meta["module"] = module_name(n)
        meta["staticn_n"] = n
        meta["offline_only"] = True
        meta["device_verified"] = False
        meta["device_allowed"] = False
        meta["words_identical_to_static8"] = True
        meta["elf_identical_to_static8"] = True
        meta["plan_identical_to_static8"] = True
        meta["plan_name"] = "staticn_n8.xkg"
        meta["input_file"] = "staticn_n8.input.bin"
        meta["expected_file"] = "staticn_n8.expected.bin"
        meta["meta_file"] = "meta_staticn_n8.json"
        meta["buf_bytes"] = MAX_N * WIDTH * 4
        meta["geom"] = geom(MAX_N)
        meta["args"] = [
            "arg=tma:a:3:0:%s" % geom(MAX_N),
            "arg=tma:c:3:1:%s" % geom(MAX_N),
            "arg=u32:0", "arg=u32:0",
        ]
        return elfb, meta

    words = build_staticn_words(n)
    issues = check_staticn_words(n, words)
    if issues:
        raise StaticNError("staticn words invalid: " + "; ".join(issues))
    a = A.Asm()
    a.words_raw(words)
    abi = A.make_abi(SREG, VREG, DSTEM_UNITS, control_raw=CONTROL_RAW,
                     mode_raw=MODE_RAW)
    kd = A.kernel_def(
        kernel_name(n), a, sreg=SREG, vreg=VREG, arg=KERNEL_ARG,
        dsmem=DSMEM_BYTES, abi=abi, info=A.make_info(INFO_RAW),
        control_raw=CONTROL_RAW, mode_raw=MODE_RAW, align=128)
    if len(kd.text) != len(words) * 8:
        raise StaticNError("kernel text bytes %d != %d"
                           % (len(kd.text), len(words) * 8))
    mbuild = E.MidaElf(module_name=module_name(n))
    mbuild.syms = [
        E.Sym("", 0, 0, "undef", 0, 0),
        E.Sym(module_name(n), 4, 0, "abs", 0, 0),
        E.Sym(kernel_name(n), 0x12, 0, "ktext:" + kernel_name(n), 0,
              len(kd.text)),
        E.Sym("llvm.xmnpu.kernel.%s.dsmem" % kernel_name(n), 0x01, 0, "bss",
              0, DSMEM_BYTES),
    ]
    mbuild.kernels = [
        E.Kernel(name=kd.name, text=kd.text, abi=kd.abi, info=kd.info,
                 arg=kd.arg, dsmem=kd.dsmem)
    ]
    elfb = mbuild.build()
    ch_issues = check_staticn_elf(n, elfb, words)
    if ch_issues:
        raise StaticNError("built ELF invalid: " + "; ".join(ch_issues))
    sha = _sha256_bytes(elfb)
    elf_name = "probe_%s_%s.elf" % (kernel_name(n), sha[:10])
    plan = gen_plan(n, elf_name)
    x = make_input(n)
    exp = simulate(n, x)
    buf_bytes = n * WIDTH * 4
    meta = {
        "probe": PROBE,
        "variant": "staticn_n%d" % n,
        "template": template_name(n),
        "offline_only": True,
        "device_candidate": False,
        "device_verified": False,
        "device_allowed": False,
        "device_status": "offline only; no device execution",
        "desc": "static %d-row TMA pointwise +1.0f (cropped from static8/S1h)" % n,
        "verified": [
            "local_structure",
            "local_cpu_simulate",
            "static8_word_level_crop_diff",
        ],
        "kernel": kernel_name(n),
        "module": module_name(n),
        "width": WIDTH,
        "rows": n,
        "count": None,
        "mode": "static_n_row",
        "words": len(words),
        "text_bytes": len(kd.text),
        "elf_bytes": len(elfb),
        "sha256": sha,
        "elf_name": elf_name,
        "plan_name": "staticn_n%d.xkg" % n,
        "plan_sha256": hashlib.sha256(plan.encode()).hexdigest(),
        "input_file": "staticn_n%d.input.bin" % n,
        "input_sha256": hashlib.sha256(x.astype("<f4").tobytes()).hexdigest(),
        "expected_file": "staticn_n%d.expected.bin" % n,
        "expected_sha256": hashlib.sha256(exp.astype("<f4").tobytes()).hexdigest(),
        "meta_file": "meta_staticn_n%d.json" % n,
        "abi": {
            "sreg": SREG,
            "vreg": VREG,
            "dsmem_units": DSTEM_UNITS,
            "control_raw": CONTROL_RAW,
            "mode_raw": MODE_RAW,
            "info_word2": INFO_RAW,
            "arg_raw": [0x0300, 0x0302, 0x0204, 0x0205],
        },
        "abi_hex": kd.abi.hex(),
        "arg_hex": kd.arg.hex(),
        "info_hex": kd.info.hex(),
        "abi_dsmem_units": DSTEM_UNITS,
        "dsmem_bss_bytes": DSMEM_BYTES,
        "descriptors": ["A@0", "C@2"],
        "count_slot": None,
        "buf_bytes": buf_bytes,
        "geom": geom(n),
        "args": [
            "arg=tma:a:3:0:%s" % geom(n),
            "arg=tma:c:3:1:%s" % geom(n),
            "arg=u32:0", "arg=u32:0",
        ],
        "guard_contract": "staticn_n%d: cropped static8/S1h skeleton; offline only; "
                          "no runtime count/backedge/d44 change; N rows fixed at "
                          "compile time; guard registration pending lead approval."
                          % n,
        "risk_notes": [
            "N<8 ELF is NOT registered in production guard; run guard strict and "
            "record findings before any device consideration.",
            "Output contract: only rows 0..N-1 are defined; no implicit zero/canary "
            "for rows >= N because C box height is N.",
        ],
        "staticn_n": n,
        "words_identical_to_static8": False,
        "elf_identical_to_static8": False,
        "plan_identical_to_static8": False,
        "crop_note": "load/store rows 0..%d kept from static8; rows %d..7 removed; "
                     "word8 d44 retained; no new descriptor ABI."
                     % (n - 1, n),
    }
    # stash plan text in meta for artifact generation (not written to meta file)
    meta["_plan_text"] = plan
    return elfb, meta


def check_staticn_elf(n: int, elfb: bytes,
                      words: Optional[list[int]] = None) -> list[str]:
    n = _validate_n(n)
    issues: list[str] = []

    def chk(cond: bool, msg: str) -> None:
        if not cond:
            issues.append(msg)

    try:
        m = E.MidaElf.parse(elfb)
    except Exception as e:  # noqa: BLE001
        return ["ELF parse failed: %r" % (e,)]
    if words is None:
        try:
            words = build_staticn_words(n)
        except Exception as e:  # noqa: BLE001
            return ["cannot build reference words: %r" % (e,)]
    chk(len(m.kernels) == 1, "ELF must contain exactly 1 kernel, got %d"
        % len(m.kernels))
    ks = [k for k in m.kernels if k.name == kernel_name(n)]
    chk(len(ks) == 1, "ELF must contain kernel %s" % kernel_name(n))
    if len(ks) != 1:
        return issues
    k = ks[0]
    chk(len(k.text) == len(words) * 8,
        "kernel text must be %d bytes, got %d" % (len(words) * 8, len(k.text)))
    if len(k.text) == len(words) * 8:
        ws = list(struct.unpack("<%dQ" % len(words), k.text))
        chk(ws == list(words), "kernel words must equal reference")
        chk(not any(V5._op_of(w) == 0xD02 for w in ws),
            "no d02 word may appear")
        chk(not any(V5._op_of(w) in (0xD4C, 0xD54)
                    and V5._b4_of(w) == 0x02 for w in ws),
            "no d4c/d54 b4=0x02 conditional-loop word may appear")
        a00s = [i for i, x in enumerate(ws) if ((x >> 52) & 0xFFF) == 0xA00]
        a20s = [i for i, x in enumerate(ws) if ((x >> 52) & 0xFFF) == 0xA20]
        chk(len(a00s) == n, "a00 count %d != N %d" % (len(a00s), n))
        chk(len(a20s) == n, "a20 count %d != N %d" % (len(a20s), n))
        for it in check_staticn_words(n, list(ws)):
            issues.append("word-check: " + it)
    exp_arg = KERNEL_ARG
    exp_abi = A.make_abi(SREG, VREG, DSTEM_UNITS, control_raw=CONTROL_RAW,
                         mode_raw=MODE_RAW)
    chk(k.arg == exp_arg, "k_arg mismatch: %s" % k.arg.hex())
    chk(k.abi == exp_abi, "k_abi mismatch: %s" % k.abi.hex())
    chk(k.info == A.make_info(INFO_RAW), "k_info mismatch: %s" % k.info.hex())
    chk(k.dsmem == DSMEM_BYTES, "k.dsmem must be %d, got %d"
        % (DSMEM_BYTES, k.dsmem))
    has_dsmem_sym = any(
        s.name == "llvm.xmnpu.kernel.%s.dsmem" % kernel_name(n)
        and s.info == 0x01 and s.kind == "bss" and s.size == DSMEM_BYTES
        for s in m.syms)
    chk(has_dsmem_sym, "dsmem bss symbol missing/wrong")
    if n == MAX_N:
        try:
            static8_issues = V5.check_static8_words(words)
            for it in static8_issues:
                issues.append("static8 check: " + it)
        except Exception as e:  # noqa: BLE001
            issues.append("static8 check unavailable: %r" % (e,))
    return issues


def make_input(n: int):
    n = _validate_n(n)
    x = V5.make_input("static8")
    return np.ascontiguousarray(x[:n].copy(), dtype=np.float32)


def simulate(n: int, x):
    n = _validate_n(n)
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != n or arr.shape[1] != WIDTH:
        raise StaticNError("input shape %r != [%d, %d]" % (arr.shape, n, WIDTH))
    return (arr + np.float32(1.0)).astype(np.float32)


def gen_plan(n: int, elf_name: Optional[str] = None) -> str:
    n = _validate_n(n)
    if elf_name is None:
        _, meta = build_staticn_elf(n)
        elf_name = meta["elf_name"]
    if n == MAX_N:
        return V5.gen_plan("static8", elf_name)
    g = geom(n)
    buf_bytes = n * WIDTH * 4
    lines = [
        "# xmnpu P-L2a staticN probe N=%d (no device loop; offline artifact)" % n,
        "# static %d-row TMA pointwise +1.0f; compile-time N, no runtime counter"
        % n,
        "# device_verified=false; offline_only=true",
        "buf a %d zero" % buf_bytes,
        "buf c %d zero" % buf_bytes,
        "node n0 %s %s arg=tma:a:3:0:%s arg=tma:c:3:1:%s arg=u32:0 arg=u32:0 "
        "block=512 dispatch=1 traversal=0 shared=0x20000"
        % (elf_name, kernel_name(n), g, g),
    ]
    return "\n".join(lines) + "\n"


def check_plan(n: int, text: str, elf_name: Optional[str] = None) -> list[str]:
    issues: list[str] = []

    def chk(cond: bool, msg: str) -> None:
        if not cond:
            issues.append(msg)

    try:
        n = _validate_n(n)
    except StaticNError as e:
        return [str(e)]
    g = geom(n)
    buf_bytes = n * WIDTH * 4
    lines = [l.split("#", 1)[0].strip() for l in text.splitlines()]
    lines = [l for l in lines if l]
    bufs = [l for l in lines if l.startswith("buf ")]
    nodes = [l for l in lines if l.startswith("node ")]
    chk(len(bufs) == 2, "expected 2 buffers, got %d" % len(bufs))
    chk(len(nodes) == 1, "expected 1 node, got %d" % len(nodes))
    chk(bufs == ["buf a %d zero" % buf_bytes, "buf c %d zero" % buf_bytes],
        "buffer lines exact: %r" % bufs)
    if len(nodes) != 1:
        return issues
    parts = nodes[0].split()
    chk(parts[0] == "node" and parts[1] == "n0", "node id must be n0")
    if elf_name is not None:
        chk(parts[2] == elf_name, "ELF basename mismatch: %s" % parts[2])
    chk(parts[3] == kernel_name(n), "kernel name mismatch: %s" % parts[3])
    args = [p for p in parts if p.startswith("arg=")]
    chk(args == [
        "arg=tma:a:3:0:%s" % g,
        "arg=tma:c:3:1:%s" % g,
        "arg=u32:0", "arg=u32:0",
    ], "node args mismatch: %r" % args)
    chk("shared=0x20000" in parts, "shared=0x20000 required")
    chk("block=512" in parts, "block=512 required")
    chk("dispatch=1" in parts, "dispatch=1 required")
    chk("traversal=0" in parts, "traversal=0 required")
    chk(not any(p.startswith("deps=") for p in parts), "no deps/backedge allowed")
    chk(not any("u64" in p for p in parts), "no u64 count arg allowed")
    return issues


def build_artifacts() -> dict[str, Any]:
    files: dict[str, bytes] = {}
    variants: dict[str, Any] = {}
    for n in range(MIN_N, MAX_N + 1):
        elfb, meta = build_staticn_elf(n)
        # remove internal plan text from meta file
        plan_text = meta.pop("_plan_text", None)
        if plan_text is None:
            plan_text = gen_plan(n, meta["elf_name"])
        elf_name = meta["elf_name"]
        plan_name = meta["plan_name"]
        in_name = meta["input_file"]
        exp_name = meta["expected_file"]
        meta_name = meta["meta_file"]
        files[elf_name] = elfb
        files[plan_name] = plan_text.encode()
        x = make_input(n)
        exp = simulate(n, x)
        files[in_name] = x.astype("<f4").tobytes()
        files[exp_name] = exp.astype("<f4").tobytes()
        files[meta_name] = (json.dumps(meta, indent=2, sort_keys=True) + "\n").encode()
        variants[str(n)] = {
            "n": n,
            "elf_sha256": meta["sha256"],
            "elf_name": elf_name,
            "plan_sha256": meta["plan_sha256"],
            "plan_name": plan_name,
            "input_sha256": meta["input_sha256"],
            "input_name": in_name,
            "expected_sha256": meta["expected_sha256"],
            "expected_name": exp_name,
            "meta_name": meta_name,
            "kernel": meta["kernel"],
            "module": meta["module"],
            "template": meta["template"],
            "buf_bytes": meta.get("buf_bytes", n * WIDTH * 4),
            "geom": meta.get("geom", geom(n)),
            "args": meta.get("args", [
                "arg=tma:a:3:0:%s" % geom(n),
                "arg=tma:c:3:1:%s" % geom(n),
                "arg=u32:0", "arg=u32:0",
            ]),
            "words": meta["words"],
            "elf_identical_to_static8": meta.get("elf_identical_to_static8", False),
            "plan_identical_to_static8": meta.get("plan_identical_to_static8", False),
            "words_identical_to_static8": meta.get("words_identical_to_static8", False),
        }
    index = {
        "schema": "xmnpu-p2-staticn-index-1",
        "probe": PROBE,
        "offline_only": True,
        "device_verified": False,
        "device_allowed": False,
        "min_n": MIN_N,
        "max_n": MAX_N,
        "width": WIDTH,
        "static8_device_pass_reference": {
            "elf_sha256": STATIC8_ELF_SHA256,
            "evidence": STATIC8_EVIDENCE,
            "note": "N=8 variant is byte-for-byte the device-PASS static8 ELF/plan.",
        },
        "variants": variants,
        "risk_notes": [
            "Host-only generated artifacts; no device execution.",
            "N<8 variants are new SHAs, not registered in production guard.",
            "No runtime count, backedge, word8 d44 change, B box8, or new descriptor ABI.",
            "Output contract: only rows 0..N-1 are defined (C box height = N).",
        ],
    }
    files["index.json"] = (json.dumps(index, indent=2, sort_keys=True) + "\n").encode()
    return {"index": index, "files": files, "variants": variants}


def emit_all(out_dir: Optional[str] = None) -> dict[str, Any]:
    # Default writes under the repository artifacts/ tree (side effect).
    # Tests and ad-hoc checks should pass a /tmp directory explicitly.
    out_dir = out_dir or STATICN_DIR
    os.makedirs(out_dir, exist_ok=True)
    built = build_artifacts()
    for name, data in built["files"].items():
        with open(os.path.join(out_dir, name), "wb") as fh:
            fh.write(data)
    return built["index"]


def check_artifacts(out_dir: Optional[str] = None) -> list[str]:
    out_dir = out_dir or STATICN_DIR
    issues: list[str] = []
    built = build_artifacts()
    for name, data in built["files"].items():
        p = os.path.join(out_dir, name)
        if not os.path.isfile(p):
            issues.append("missing artifact: %s" % name)
            continue
        with open(p, "rb") as fh:
            got = fh.read()
        if got != data:
            issues.append("artifact mismatch/reproducibility: %s" % name)
    if os.path.isdir(out_dir):
        extra = set(os.listdir(out_dir)) - set(built["files"].keys())
        if extra:
            issues.append("unexpected files in artifact dir: %r" % sorted(extra))
    idx_path = os.path.join(out_dir, "index.json")
    try:
        idx_on_disk = json.load(open(idx_path, "r", encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        issues.append("index.json read failed: %r" % (e,))
        idx_on_disk = {}
    for n in range(MIN_N, MAX_N + 1):
        v = built["variants"][str(n)]
        elf_name = v["elf_name"]
        plan_name = v["plan_name"]
        plan_path = os.path.join(out_dir, plan_name)
        if os.path.isfile(plan_path):
            text = open(plan_path, encoding="utf-8").read()
            for it in check_plan(n, text, elf_name):
                issues.append("staticn_n%d plan: %s" % (n, it))
        # CPU reference from disk
        ip = os.path.join(out_dir, v["input_name"])
        ep = os.path.join(out_dir, v["expected_name"])
        if os.path.isfile(ip) and os.path.isfile(ep):
            x = np.frombuffer(open(ip, "rb").read(), dtype="<f4").reshape(n, WIDTH).copy()
            y = simulate(n, x)
            if open(ep, "rb").read() != y.astype("<f4").tobytes():
                issues.append("staticn_n%d expected mismatch vs CPU ref" % n)
        # ELF from disk
        ep_elf = os.path.join(out_dir, elf_name)
        if os.path.isfile(ep_elf):
            for it in check_staticn_elf(n, open(ep_elf, "rb").read()):
                issues.append("staticn_n%d elf: %s" % (n, it))
    # N=8 byte-identical to static8
    n8 = built["variants"]["8"]
    n8_elf_path = os.path.join(out_dir, n8["elf_name"])
    if os.path.isfile(n8_elf_path):
        static8_elfb, _ = V5.build_elf("static8", write=False)
        if open(n8_elf_path, "rb").read() != static8_elfb:
            issues.append("N=8 ELF not byte-identical to static8")
    return issues


def static_reference_check() -> list[str]:
    issues: list[str] = []
    try:
        V5._check_stock_embedding()
    except Exception as e:  # noqa: BLE001
        issues.append("stock embedding failed: %r" % (e,))
    try:
        issues.extend(V5.check_static8_words(V5.build_static8_words()))
    except Exception as e:  # noqa: BLE001
        issues.append("static8 reference failed: %r" % (e,))
    # N=8 exact
    try:
        if build_staticn_words(8) != V5.build_static8_words():
            issues.append("staticn N=8 words != static8 words")
    except Exception as e:  # noqa: BLE001
        issues.append("staticn N=8 word check failed: %r" % (e,))
    return issues


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="xmnpu P2 static N-row TMA variant generator (offline only)")
    ap.add_argument("--emit", action="store_true", help="write artifacts")
    ap.add_argument("--check", action="store_true", help="reproduce + validate artifacts")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--stock-check", action="store_true",
                    help="verify stock/static8 reference")
    args = ap.parse_args(argv)
    if args.stock_check:
        issues = static_reference_check()
        if issues:
            print("\n".join(issues))
            return 1
        print("staticn stock/static8 reference OK; static8 sha=%s"
              % STATIC8_ELF_SHA256)
        return 0
    if args.emit:
        idx = emit_all(args.out_dir)
        print("emitted %d variants, N=8 ELF sha=%s -> %s" % (
            len(idx["variants"]), idx["variants"]["8"]["elf_sha256"],
            args.out_dir or STATICN_DIR))
        return 0
    if args.check:
        issues = check_artifacts(args.out_dir)
        if issues:
            print("CHECK FAIL:")
            for it in issues:
                print(" -", it)
            return 1
        print("staticn artifact check OK: 8 variants, ELF + plans + inputs/expected reproduced")
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
