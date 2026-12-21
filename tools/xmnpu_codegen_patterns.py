#!/usr/bin/env python3
"""xmnpu 生成式内核 ISA 模式分析 + 安全模板生成器 (task-51 / P2-CODEGEN-ISA).

Host-only tooling.  Never touches a device.  Two parts:

1. ``analyze_corpus`` / ``analyze``: scans .mida ELF files in artifacts/ with
   the same host parser used by tools/xmnpu_guard.py and summarizes observed
   control-flow / sync / scalar instruction patterns (counts, loop back-edges,
   branch predecessor forms, sync variants, TMA descriptors).
2. Safe codegen templates:
   - ``counted_loop_v1``: stock copyKernel/fillKernel counted-loop skeleton
     (runtime length in s4/s5; verified prologue/loop/epilogue; canonical sync).
     Generators: ``copy_loop_kernel``, ``fill_loop_kernel``.
   - ``tma_pointwise_v1``: stock DemoAdd/bcast TMA pointwise recipe
     (TMA load -> sync(b4=1,b5l=4) -> compute -> TMA store -> SYNC7+SYNC3).
     ``tma_pointwise_template_kernel_def`` returns the stock verified kernel
     definition (no new ELF is emitted for it; its words/metadata equal the
     device-verified stock template).

Template contracts are enforced by ``tools/xmnpu_guard.py`` (``validate_template_words``,
``validate_template_elf``, CLI ``template``).  Generated probe ELFs are written
under ``artifacts/xmnpu/codegen_probe/`` by ``emit-probes`` and pass
``validate_elf(..., strict=True, waiver=False)`` (no SHA waiver needed).

See notes/xmnpu-isa-codegen-patterns.md for evidence, verified/unverified
boundaries and reproduction commands.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TOOLS = os.path.dirname(os.path.abspath(__file__))
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import xmnpu_asm as A          # noqa: E402
import xmnpu_guard as G        # noqa: E402

TOOL_VERSION = "1.0"
DEMOADD_ELF = os.path.join(ROOT, "artifacts", "mac-analysis", "kernels",
                           "elf22_DemoAddKernel.elf")
PROBE_DIR = os.path.join(ROOT, "artifacts", "xmnpu", "codegen_probe")
COPY_PROBE_ELF = os.path.join(PROBE_DIR, "copy_loop_probe.elf")
FILL_PROBE_ELF = os.path.join(PROBE_DIR, "fill_loop_probe.elf")
CORPUS_JSON = os.path.join(PROBE_DIR, "corpus_patterns.json")
MANIFEST_JSON = os.path.join(PROBE_DIR, "manifest.json")

_CONTRACT_BY_PROBE_FILE = {
    "copy_loop_probe.elf": "counted_loop_v1",
    "fill_loop_probe.elf": "counted_loop_v1",
}


# ---------------------------------------------------------------------------
# Safe template generators (host only)
# ---------------------------------------------------------------------------

def _copy_meta() -> Tuple[bytes, bytes, bytes]:
    abi = A.make_abi(16, 2, dsmem=0, control_raw=0x2620, mode_raw=0x18)
    info = A.make_info(0x404)
    arg = A.make_arg([0, 2, 4], dtype=3)
    return abi, info, arg


def _typed_name(prefix: str, elem_bytes: int) -> str:
    dt = {1: "u8", 2: "f16", 4: "f32"}.get(elem_bytes)
    if dt is None:
        raise ValueError("elem_bytes must be 1, 2 or 4")
    return "%s_%s" % (prefix, dt)


def copy_loop_kernel(name: Optional[str] = None, elem_bytes: int = 1,
                     stride: Optional[int] = None) -> A.KernelDef:
    """Generate the counted-loop typed copy template kernel (stock skeleton).

    Uses ``xmnpu_asm.copykernel_asm`` (verified stock copyKernel words, with
    stride defaulting to elem_bytes).  Metadata equals stock copyKernel:
    sreg=16, vreg=2, control=0x2620, mode=0x18, info w2=0x404, arg slots
    [0, 2, 4] u64 inline (out, in, len).
    """
    if name is None:
        name = _typed_name("copy_loop", elem_bytes)
    asm = A.copykernel_asm(elem_bytes=elem_bytes, stride=stride)
    abi, info, arg = _copy_meta()
    return A.KernelDef(name=name, text=asm.bytes(align=128), abi=abi,
                       info=info, arg=arg)


def fill_loop_kernel(name: Optional[str] = None, elem_bytes: int = 1,
                     value: int = 0xAB, stride: Optional[int] = None) -> A.KernelDef:
    """Generate the counted-loop typed fill template kernel (stock skeleton).

    Body replaces the VMEM load with a NOP and inserts
    ``movi_v(v0, value); sync`` after the canonical sync before the store.
    Same ABI/info/arg contract as :func:`copy_loop_kernel`.
    """
    if name is None:
        name = _typed_name("fill_loop", elem_bytes)
    asm = A.copykernel_asm(
        replace_load=A.nop(),
        post_sync=[A.movi_v(0, int(value) & 0xFFFFFFFF), A.sync()],
        elem_bytes=elem_bytes,
        stride=stride,
    )
    abi, info, arg = _copy_meta()
    return A.KernelDef(name=name, text=asm.bytes(align=128), abi=abi,
                       info=info, arg=arg)


def probe_kernels() -> Dict[str, List[A.KernelDef]]:
    """Return the audited probe kernels grouped by probe ELF file name."""
    return {
        "copy_loop_probe.elf": [
            copy_loop_kernel("copy_loop_u8", 1),
            copy_loop_kernel("copy_loop_f16", 2),
            copy_loop_kernel("copy_loop_f32", 4),
        ],
        "fill_loop_probe.elf": [
            fill_loop_kernel("fill_loop_u8", 1, value=0xAB),
            fill_loop_kernel("fill_loop_f16", 2, value=0x3C00),
            fill_loop_kernel("fill_loop_f32", 4, value=0x3F800000),
        ],
    }


def tma_pointwise_template_kernel_def(name: str = "DemoAddKernel") -> A.KernelDef:
    """Return the stock device-verified TMA pointwise add kernel definition.

    The words and .k_* metadata are read from
    ``artifacts/mac-analysis/kernels/elf22_DemoAddKernel.elf`` (f32 add with
    two TMA loads -> wait(1,4) -> vector add -> TMA store -> SYNC7/SYNC3).
    This is the reference for ``tma_pointwise_v1``; no new ELF file is emitted
    (the stock ELF is already a baseline-reviewed artifact).
    """
    raws = G._extract_kernel_raws(DEMOADD_ELF).get("DemoAddKernel")
    if not raws:
        raise RuntimeError("stock DemoAddKernel not found in %s" % DEMOADD_ELF)
    return A.KernelDef(name=name, text=bytes(raws["text"]),
                       abi=bytes(raws["abi"]), info=bytes(raws["info"]),
                       arg=bytes(raws["arg"]))


def build_probe_elf_bytes(kernels: Sequence[A.KernelDef],
                          module_name: str = "codegen_probe_loop.mida") -> bytes:
    return A.build_elf(list(kernels), module_name=module_name)


def emit_probes(out_dir: str = PROBE_DIR) -> Dict[str, Any]:
    """Write copy/fill counted-loop probe ELFs + manifest.json (host only)."""
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    groups = probe_kernels()
    manifest: Dict[str, Any] = {
        "schema": "xmnpu.codegen_probe.v1",
        "tool": "xmnpu_codegen_patterns", "version": TOOL_VERSION,
        "task": "task-51 kc-codegen-isa (P2-CODEGEN-ISA)",
        "contracts": {
            "copy_loop_probe.elf": "counted_loop_v1",
            "fill_loop_probe.elf": "counted_loop_v1",
            "tma_pointwise_v1": {
                "reference_elf": "artifacts/mac-analysis/kernels/elf22_DemoAddKernel.elf",
                "note": "stock DemoAddKernel is the verified tma_pointwise_v1 "
                        "reference; no new TMA ELF is emitted by this task "
                        "(SHA not added to notes/xmnpu-guard.md)",
            },
        },
        "elfs": [],
        "device_probe": {
            "status": "not run",
            "reason": "requires explicit lead approval (minimal probe, lock + timeout); "
                      "these ELFs reuse the device-verified stock copyKernel loop "
                      "skeleton and DemoAdd TMA sequences",
        },
    }
    for fname, kernels in groups.items():
        data = build_probe_elf_bytes(kernels)
        path = os.path.join(out_dir, fname)
        with open(path, "wb") as fh:
            fh.write(data)
        sha = hashlib.sha256(data).hexdigest()
        ent = {
            "path": os.path.relpath(path, ROOT).replace(os.sep, "/"),
            "size": len(data), "sha256": sha,
            "module_name": "codegen_probe_loop.mida",
            "contract": "counted_loop_v1",
            "kernels": [],
        }
        for kd in kernels:
            words = len(kd.text) // 8
            raw = words
            ent["kernels"].append({
                "name": kd.name, "words": raw, "bytes": len(kd.text),
                "abi": kd.abi.hex(), "info": kd.info.hex(), "arg": kd.arg.hex(),
                "variant": "fill" if kd.name.startswith("fill_") else "copy",
                "body_words": 5 if kd.name.startswith("fill_") else 3,
                "skeleton": "stock copyKernel prefix(15)+guard+d44/02 / "
                            "loop tail7 / epilogue / EXIT + NOP pad",
                "evidence": "stock copyKernel skeleton device-verified in "
                            "notes/xmnpu-asm.md; probe ELF itself not device-run "
                            "without lead approval",
            })
        manifest["elfs"].append(ent)
        manifest.setdefault("shas", {})[fname] = sha
    mpath = os.path.join(out_dir, "manifest.json")
    with open(mpath, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    return manifest


# ---------------------------------------------------------------------------
# Corpus analyzer
# ---------------------------------------------------------------------------

def _iter_elf_files(roots: Sequence[str], include_probe: bool = False) -> List[str]:
    out: List[str] = []
    for root in roots:
        root = os.path.abspath(root)
        if os.path.isfile(root):
            if root.endswith(".elf"):
                out.append(root)
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames.sort()
            if not include_probe:
                rel = os.path.relpath(dirpath, ROOT).replace(os.sep, "/")
                if rel == "artifacts/xmnpu/codegen_probe":
                    dirnames[:] = []
                    continue
            for fn in sorted(filenames):
                if fn.endswith(".elf"):
                    out.append(os.path.join(dirpath, fn))
    return out


def _hx(v: int) -> str:
    return "0x%x" % v


def _classify_branch(op: int, b4: int, low: int, idx: int, exits: set) -> Optional[Dict[str, Any]]:
    if (op, b4) not in ((0xD44, 0x02), (0xD4C, 0x02), (0xD54, 0x02)):
        return None
    tgt = idx + G._signed20(low)
    if tgt < 0:
        where = "oob_low"
    elif tgt == idx:
        where = "self"
    elif tgt < idx:
        where = "backward"
    else:
        where = "forward"
    return {
        "form": "0x%x/02" % op,
        "reg": "0x%x" % ((0 if op == 0xD54 else (0xFA if op == 0xD4C else 0xF7))),
        "idx": idx, "target": tgt, "where": where,
        "target_is_exit": tgt in exits,
    }


def analyze_corpus(roots: Optional[Sequence[str]] = None,
                   include_probe: bool = False,
                   file_list: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Scan ELF corpus and summarize observed codegen patterns.

    Host-only; default roots = [<repo>/artifacts].  The task-51 probe
    directory ``artifacts/xmnpu/codegen_probe`` is excluded by default so the
    corpus statistics are reproducible against the baseline artifact corpus.
    Pass ``file_list`` (repo-relative or absolute paths, e.g. the committed
    ``corpus_patterns.json["file_list"]``) to pin the scan to a frozen snapshot
    independent of later artifacts added by other tasks.
    """
    if roots is None:
        roots = [os.path.join(ROOT, "artifacts")]
    if file_list is not None:
        files = []
        for f in file_list:
            pth = f if os.path.isabs(f) else os.path.join(ROOT, f)
            if os.path.isfile(pth) and pth.endswith(".elf"):
                files.append(os.path.abspath(pth))
    else:
        files = _iter_elf_files(roots, include_probe=include_probe)
    ctrl_forms: Counter = Counter()
    branch_total = 0
    branch_by_where: Counter = Counter()
    branch_by_form_where: Counter = Counter()
    branch_target_exit: Counter = Counter()
    branch_pred: Counter = Counter()
    branch_pred_by_form: Dict[str, Counter] = defaultdict(Counter)
    back_edge_combos: Counter = Counter()
    back_edges = 0
    branches_per_kernel: Dict[str, int] = {}
    sync_variant_total: Counter = Counter()
    sync_status_total: Counter = Counter()
    sync_lows: Dict[str, Counter] = defaultdict(Counter)
    sync_ctx: Counter = Counter()
    ctrl_total: Counter = Counter()
    scalar_freq: Counter = Counter()
    op_b4_freq: Counter = Counter()
    branch_by_reg: Counter = Counter()
    kernels_with_loops = 0
    multi_back_kernels = 0
    loop_overlap_pairs = 0
    examples: List[Dict[str, Any]] = []
    kernels_total = 0
    words_total = 0
    files_total = 0
    files_parsed = 0
    parse_errors: List[Dict[str, str]] = []
    kernels_no_text = 0

    for path in files:
        files_total += 1
        rel = os.path.relpath(path, ROOT).replace(os.sep, "/")
        try:
            raw_elf = G._parse_elf_raw_cached(path)
            files_parsed += 1
        except Exception as exc:  # noqa: BLE001 - report parse errors in output
            parse_errors.append({"path": rel, "error": "%s: %s" % (
                type(exc).__name__, exc)})
            continue
        try:
            raws = G._extract_kernel_raws(path)
        except Exception as exc:  # noqa: BLE001
            parse_errors.append({"path": rel, "error": "extract: %s" % exc})
            continue
        if not raws:
            kernels_no_text += 1
            continue
        for kn in sorted(raws):
            text = (raws[kn] or {}).get("text") or b""
            if not text or len(text) % 8:
                kernels_no_text += 1
                continue
            kernels_total += 1
            ws = list(struct.unpack("<%dQ" % (len(text) // 8), text))
            words_total += len(ws)
            exits = {i for i, w in enumerate(ws)
                     if (lambda f: f["op"] == 0xD40 and f["b4"] == 0x01 and f["low"] == 0)(G._decode_word(w))}
            local_back: List[Tuple[int, int, str]] = []
            local_branches = 0
            for i, w in enumerate(ws):
                f = G._decode_word(w)
                op, b4, low, reg, b5l = f["op"], f["b4"], f["low"], f["reg"], f["b5l"]
                op_b4_freq["0x%x/0x%x" % (op, b4)] += 1
                if op in (0xD44, 0xD4C, 0xD54):
                    ctrl_total["0x%x/%02x" % (op, b4)] += 1
                elif op == 0xD60:
                    ctrl_total["0xd60/%02x" % b4] += 1
                elif op in (0xD00, 0xD02, 0xD20, 0xD22, 0xD34, 0xD40):
                    scalar_freq["0x%x/%02x" % (op, b4)] += 1
                br = _classify_branch(op, b4, low, i, exits)
                if br is not None:
                    local_branches += 1
                    branch_total += 1
                    branch_by_where[br["where"]] += 1
                    branch_by_form_where[(br["form"], br["where"])] += 1
                    branch_by_reg[(br["form"], "0x%x" % reg)] += 1
                    if br["target_is_exit"]:
                        branch_target_exit[br["form"]] += 1
                    if br["where"] == "backward":
                        local_back.append((br["target"], i, br["form"] + "/" + "0x%x" % reg))
                    # previous non-NOP op/b4 before a branch
                    for j in range(i - 1, max(-1, i - 6), -1):
                        pf = G._decode_word(ws[j])
                        if not (pf["op"] == 0xD40 and pf["b4"] == 0x00):
                            pk = "0x%x/0x%x" % (pf["op"], pf["b4"])
                            branch_pred[pk] += 1
                            branch_pred_by_form[br["form"]][pk] += 1
                            break
                if op == 0xD60:
                    sv = G.classify_sync_word(w)
                    key = "b4=0x%x,b5l=0x%x" % (b4, b5l)
                    sync_variant_total[key] += 1
                    sync_status_total[sv["status"]] += 1
                    sync_lows[key][_hx(low)] += 1
                    # context: preceding op/b4 (immediately previous instruction)
                    if i > 0:
                        pf = G._decode_word(ws[i - 1])
                        sync_ctx["prev:0x%x/0x%x->b%x/l%x" % (
                            pf["op"], pf["b4"], b4, b5l)] += 1
                cf = G.classify_control_word(w)
                if cf is not None:
                    key = "0x%x/%02x" % (op, b4)
                    if b4 in (0x04, 0x06) or not cf.get("form_ok", True):
                        ctrl_forms["%s%s" % (key, "" if cf.get("form_ok") else ":badform")] += 1
                if op in (0xD44, 0xD4C, 0xD54) and b4 == 2 and op != 0xD54:
                    pass
            if local_back:
                kernels_with_loops += 1
                if len(local_back) > 1:
                    multi_back_kernels += 1
                back_edges += len(local_back)
                for target, idx, form in local_back:
                    back_edge_combos[form] += 1
                # crude loop interval overlap count (pairs, not distinct loops)
                for ai in range(len(local_back)):
                    a0, a1, _ = local_back[ai]
                    for bi in range(ai + 1, len(local_back)):
                        b0, b1, _ = local_back[bi]
                        if max(a0, b0) <= min(a1, b1):
                            loop_overlap_pairs += 1
                if len(examples) < 12:
                    examples.append({
                        "path": rel, "kernel": kn, "words": len(ws),
                        "back_edges": len(local_back),
                        "loops": [{"target": a, "branch_idx": b, "form": c}
                                  for a, b, c in local_back[:8]],
                    })
            branches_per_kernel[rel + "::" + kn] = local_branches

    scalar_freq_sorted = sorted(scalar_freq.items(), key=lambda kv: (-kv[1], kv[0]))
    branch_pred_top = sorted(branch_pred.items(), key=lambda kv: (-kv[1], kv[0]))[:20]
    branch_where_json = {"forward": branch_by_where.get("forward", 0),
                         "backward": branch_by_where.get("backward", 0),
                         "self": branch_by_where.get("self", 0),
                         "oob_low": branch_by_where.get("oob_low", 0)}
    branch_forms_json: Dict[str, Dict[str, Any]] = {}
    for form in ("0xd44/02", "0xd4c/02", "0xd54/02"):
        regs = {k[1]: v for k, v in branch_by_reg.items() if k[0] == form}
        branch_forms_json[form] = {
            "total": sum(regs.values()),
            "by_reg": regs,
            "forward": branch_by_form_where.get((form, "forward"), 0),
            "backward": branch_by_form_where.get((form, "backward"), 0),
            "target_exit": branch_target_exit.get(form, 0),
            "self": branch_by_form_where.get((form, "self"), 0),
            "oob_low": branch_by_form_where.get((form, "oob_low"), 0),
        }
    sync_variants_json = {
        k: {"count": v, "lows": dict(sync_lows[k].most_common()),
            "verified": k == "b4=0x1,b5l=0x1"}
        for k, v in sorted(sync_variant_total.items())
    }
    out = {
        "schema": "xmnpu.isa_codegen_patterns.v1",
        "tool": "xmnpu_codegen_patterns", "version": TOOL_VERSION,
        "task": "task-51 kc-codegen-isa",
        "roots": [os.path.relpath(os.path.abspath(r), ROOT).replace(os.sep, "/")
                  if os.path.abspath(r).startswith(ROOT) else r for r in roots],
        "include_probe": bool(include_probe),
        "file_list": [os.path.relpath(f, ROOT).replace(os.sep, "/") for f in files],
        "counts": {
            "files_elf": files_total, "files_parsed": files_parsed,
            "parse_errors": len(parse_errors),
            "kernels": kernels_total, "words": words_total,
            "kernels_no_text": kernels_no_text,
            "kernels_with_loops": kernels_with_loops,
            "multi_back_kernels": multi_back_kernels,
            "back_edges": back_edges,
            "loop_interval_overlap_pairs": loop_overlap_pairs,
        },
        "branches": {
            "total": branch_total, "where": branch_where_json,
            "forms": branch_forms_json,
            "back_edge_combos": dict(sorted(back_edge_combos.items())),
            "pred_op_b4_top": [{"op_b4": k, "count": v} for k, v in branch_pred_top],
            "pred_op_b4_by_form": {
                f: [{"op_b4": k, "count": v}
                    for k, v in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:12]]
                for f, c in sorted(branch_pred_by_form.items())
            },
        },
        "sync": {
            "total": sum(sync_variant_total.values()),
            "status": dict(sorted(sync_status_total.items())),
            "variants": sync_variants_json,
            "prev_op_context_top": [{"context": k, "count": v}
                                    for k, v in sorted(sync_ctx.items(),
                                                       key=lambda kv: (-kv[1], kv[0]))[:20]],
        },
        "control": {
            "total_by_op_b4": dict(sorted(ctrl_total.items())),
            "markers": dict(sorted(ctrl_forms.items())),
        },
        "op_b4_freq": dict(sorted(op_b4_freq.items(),
                                  key=lambda kv: (-kv[1], kv[0]))),
        "scalar_top": [{"op_b4": k, "count": v} for k, v in scalar_freq_sorted[:60]],
        "loop_examples": examples,
        "parse_error_list": parse_errors[:20],
    }
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _cmd_analyze(args: argparse.Namespace) -> int:
    roots = args.root if args.root else None
    file_list = None
    if args.file_list:
        with open(args.file_list, encoding="utf-8") as fh:
            obj = json.load(fh)
        if isinstance(obj, dict):
            file_list = obj.get("file_list")
        elif isinstance(obj, list):
            file_list = obj
        if not isinstance(file_list, list):
            raise SystemExit("--file-list needs JSON with a 'file_list' array")
    data = analyze_corpus(roots, include_probe=args.include_probe,
                          file_list=file_list)
    text = json.dumps(data, indent=args.indent, ensure_ascii=False, sort_keys=False)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
        print("corpus patterns -> %s" % args.out)
    else:
        print(text)
    if args.summary:
        c = data["counts"]
        b = data["branches"]
        print("SUMMARY files=%d parsed=%d kernels=%d words=%d loops=%d/"
              "multi_back=%d back_edges=%d overlap_pairs=%d branches=%s "
              "sync=%s" % (
                  c["files_elf"], c["files_parsed"], c["kernels"], c["words"],
                  c["kernels_with_loops"], c["multi_back_kernels"],
                  c["back_edges"], c["loop_interval_overlap_pairs"],
                  b["where"], data["sync"]["status"]))
    return 0


def _cmd_emit(args: argparse.Namespace) -> int:
    manifest = emit_probes(args.out_dir)
    print("emitted %d probe ELF(s) -> %s" % (
        len(manifest["elfs"]), os.path.abspath(args.out_dir)))
    for ent in manifest["elfs"]:
        print("  %s sha256=%s" % (ent["path"], ent["sha256"]))
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    d = os.path.abspath(args.dir)
    ok = True
    results: List[Dict[str, Any]] = []
    for fname in sorted(_CONTRACT_BY_PROBE_FILE):
        p = os.path.join(d, fname)
        contract = _CONTRACT_BY_PROBE_FILE[fname]
        if not os.path.isfile(p):
            ok = False
            results.append({"path": p, "contract": contract,
                            "ok": False, "error": "missing file"})
            continue
        rep = G.validate_template_elf(p, contract=contract, strict=True,
                                      waiver=False)
        results.append({
            "path": os.path.relpath(p, ROOT).replace(os.sep, "/"),
            "contract": contract, "ok": rep.ok, "sha256": rep.sha256,
            "errors": rep.codes("ERROR"), "warnings": rep.codes("WARN"),
            "waived": rep.waived_count,
            "findings": [f.to_dict() for f in rep.findings],
        })
        ok = ok and rep.ok
    # registered TMA stock reference (already baseline-reviewed)
    for p, contract in ((DEMOADD_ELF, "tma_pointwise_v1"),
                        (os.path.join(ROOT, "artifacts", "xmnpu", "kernels",
                                      "bcast_f16.elf"), "tma_pointwise_v1")):
        rep = G.validate_template_elf(p, contract=contract, strict=True,
                                      waiver=True)
        results.append({
            "path": os.path.relpath(p, ROOT).replace(os.sep, "/"),
            "contract": contract, "ok": rep.ok, "sha256": rep.sha256,
            "errors": rep.codes("ERROR"), "warnings": rep.codes("WARN"),
            "waived": rep.waived_count,
        })
        ok = ok and rep.ok
    if args.json:
        print(json.dumps({"tool": "xmnpu_codegen_patterns", "ok": ok,
                          "results": results}, indent=2, ensure_ascii=False))
    else:
        for r in results:
            print("TEMPLATE %s [%s] %s waived=%s errors=%s" % (
                r["path"], r["contract"], "PASS" if r["ok"] else "FAIL",
                r.get("waived", 0), r.get("errors", r.get("error"))))
        print("TEMPLATE CHECK: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="xmnpu_codegen_patterns.py",
        description="xmnpu ISA codegen pattern analyzer + safe template generators "
                    "(host only; no device access)")
    ap.add_argument("--version", action="version", version="0.1 " + TOOL_VERSION)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze", help="scan ELF corpus and dump pattern JSON")
    a.add_argument("--root", action="append", default=None,
                   help="root file/dir to scan (repeatable; default artifacts/)")
    a.add_argument("--out", default=None, help="write JSON to this path")
    a.add_argument("--include-probe", action="store_true",
                   help="include artifacts/xmnpu/codegen_probe ELFs")
    a.add_argument("--file-list", default=None,
                   help="pin scan to file_list from a corpus_patterns.json "
                        "(or a JSON array of repo-relative paths)")
    a.add_argument("--indent", type=int, default=2)
    a.add_argument("--summary", action="store_true")
    e = sub.add_parser("emit-probes", help="emit copy/fill counted-loop probe ELFs")
    e.add_argument("--out-dir", default=PROBE_DIR)
    c = sub.add_parser("check-probes", help="validate probe ELFs + TMA stock refs")
    c.add_argument("--dir", default=PROBE_DIR)
    c.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "analyze":
        return _cmd_analyze(args)
    if args.cmd == "emit-probes":
        return _cmd_emit(args)
    if args.cmd == "check-probes":
        return _cmd_check(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
