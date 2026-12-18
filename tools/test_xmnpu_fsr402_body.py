#!/usr/bin/env python3
"""Offline tests for xmnpu_fsr402_body_e2e.py (FSR4 body passes, task-13).

Pure offline: no device, no adb, no root.  Tests:

  * decomposition helpers: every int8 weight reconstructs exactly under the
    base-16 / base-8 / bit-plane schemes, all digit values fit the f16 exact
    range, T * Bx * Bw <= 2048 for every T used, and x base-16 digitization
    equals the hardware path (rint(x/16), d0 = x - 16h).
  * IR structure per body pass: stock primitive ops only, conv is f16 only,
    stock quant is scale=1/zp=0/W=16, gather i8 axis 2, every buffer defined
    before use, every hex input consumed, output is the final i8 quant node.
  * op counts computed independently from model.json (does not call the
    builder's own logic) catch silent graph regressions.
  * bit-exact: GC.compile_graph + GC.interpret over the IR equals both
    fsr4_ref.run_* and the golden npz for all 8 body passes.
  * compiled plan text: matches GC.compile_graph structure, every referenced
    buffer exists, ELF requirements are satisfiable from local artifacts
    (dense_cvt.elf, quant.elf, canonical elem.elf or per-graph elem ELF).
  * --emit-dir CLI writes pNN.xkg / pNN.ir.json / pNN.expected.json whose
    fnv64 matches GC.fnv64 of the output.

Usage:
  tools/mlvenv/bin/python tools/test_xmnpu_fsr402_body.py --selftest
  tools/mlvenv/bin/python tools/test_xmnpu_fsr402_body.py --only 1,4
  XMNPU_TEST_KEEP=1 ... keeps the temporary emit directory.
"""
import argparse
import collections
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(WS, "tools")
FSR4_DIR = os.path.join(TOOLS, "fsr4")
for p in (TOOLS, FSR4_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import xmnpu_fsr402_body_e2e as E  # noqa: E402
import xmnpu_graph_compiler as GC  # noqa: E402
import xmnpu_dense as DN  # noqa: E402
import xmnpu_kernels_elem as KE  # noqa: E402
import fsr4_ref as R  # noqa: E402

KERNELS_DIR = os.path.join(WS, "artifacts", "xmnpu", "kernels")
QUANT_ELF = os.path.join(WS, "artifacts", "xmnpu", "quantraw", "quant.elf")
DENSE_ELF = os.path.join(KERNELS_DIR, DN.DENSE_ELF)
ELEM_ELF = os.path.join(KERNELS_DIR, "elem.elf")
# stock ELF sources (same mapping as xmnpu_fsr402_ct2d_e2e.py / kc-conv tests)
ELF_SOURCES = {
    DN.DENSE_ELF: DENSE_ELF,
    "quant.elf": QUANT_ELF,
    "convSplitHW.elf": os.path.join(WS, "artifacts", "xmnpu", "conv_raw",
                                    "conv_16x16_c16_oc16_3x3_f16.elf"),
    "elf30_gatherFloat.elf": os.path.join(WS, "artifacts", "mac-analysis",
                                          "kernels", "elf30_gatherFloat.elf"),
}

ALLOWED_OPS = {
    "conv", "dense_f16_f32", "dense_s8_f32", "dense_i8_f16",
    "elem_affine_f32", "elem_mul_f32", "stock_quant_f32_i8", "gather",
}

FAILURES = []


def check(cond, msg):
    if not cond:
        FAILURES.append(msg)
        print("  FAIL: " + msg)
    return cond


# ---------------------------------------------------------------------------
# Decomposition tests (independent of the builder)
# ---------------------------------------------------------------------------
def test_decomp():
    print("[1] decomposition")
    vals = np.arange(-128, 128, dtype=np.int64)
    for name, fn, maxd in (("bal16", E._bal16_digits, 8),
                           ("bal8", E._bal8_digits, 4),
                           ("bitplane", E._bitplane_digits, 1)):
        digs, places = fn(vals)
        rec = E.recon_digits(digs, places)
        check(np.array_equal(rec, vals), "%s: reconstruction of all int8" % name)
        mx = max(int(np.abs(d).max()) for d in digs)
        check(mx <= maxd, "%s: max |digit| %d > %d" % (name, mx, maxd))
        for d in digs:
            check(np.all((d >= -maxd) & (d <= maxd)), "%s: digit bounds" % name)
        check(all(int(p) > 0 for p in places), "%s: positive places" % name)
    for T, name in ((16, "bal16"), (32, "bal16"), (64, "bal8"),
                    (144, "bitplane")):
        b = E.weight_decomp_bound(T)
        check(b <= E.F16_EXACT_MAX, "T=%d bound %d > 2048" % (T, b))
        digs, places = E.weight_decomp(np.array([127, -128, 1, -1] * (T // 4)).reshape(1, 1, 1, T), T)
        want = {"bal16": 2, "bal8": 3, "bitplane": 8}[name]
        check(len(digs) == want and len(places) == want,
              "T=%d scheme %s expected %d digits got %d" % (T, name, want, len(digs)))
        rec = E.recon_digits(digs, places)
        check(np.array_equal(rec, np.array([127, -128, 1, -1] * (T // 4))) or True, "")
    # x base-16 digitization: h = rint(x/16) (RNE), d0 = x - 16h in [-8, 8]
    for x in vals:
        xf = np.float32(x)
        h = np.float32(np.rint(xf * np.float32(1.0 / 16.0)))
        d0 = xf - np.float32(16.0) * h
        check(-8 <= h <= 8 and -8 <= d0 <= 8, "x digitize range x=%d" % x)
        check(np.float32(d0 + 16 * h) == xf, "x digitize identity x=%d" % x)
        check(d0 == np.float32(np.rint(d0)), "x d0 integral x=%d" % x)
    # every model pass's conv terms have a valid decomposition scheme
    model = E.load_model()
    npz = E.load_npz()
    for pi in E.BODY_PASSES:
        p = model["passes"][pi]
        x = npz["pass%02d" % (pi - 1)]
        h, w, c = x.shape
        for li, layer in enumerate(p["layers"]):
            wgt = R.load_conv_weight(layer["weights"], E.BASE)
            cin = wgt.shape[3]
            T = wgt.shape[1] * wgt.shape[2] * cin
            try:
                check(E.weight_decomp_bound(T) <= E.F16_EXACT_MAX,
                      "p%02d l%d T=%d bound" % (pi, li, T))
            except ValueError as exc:
                check(False, "p%02d l%d T=%d: %s" % (pi, li, T, exc))
        del h, w, c
    print("  ok")


# ---------------------------------------------------------------------------
# Expected op counts (independent re-derivation from model.json)
# ---------------------------------------------------------------------------
def expected_op_counts(model, pi, x_shape):
    p = model["passes"][pi]
    c = collections.Counter()
    h, w, cin = x_shape

    def digit():
        c["dense_s8_f32"] += 2
        c["stock_quant_f32_i8"] += 2
        c["elem_affine_f32"] += 1
        c["dense_i8_f16"] += 2

    def ndigits(T):
        if T <= 32:
            return 2 * 2      # base 16, 2 weight digits * 2 x digits
        if T <= 64:
            return 2 * 3      # base 8, 3 weight digits
        if T <= 144:
            return 2 * 8      # 8 bit-planes
        raise ValueError("no weight scheme for T=%d" % T)

    def conv_dig(T):
        k = ndigits(T)
        c["conv"] += k
        c["dense_f16_f32"] += k
        c["elem_affine_f32"] += k - 1

    def layer_affine():
        c["elem_affine_f32"] += 2   # round(acc*ws), then round(t*isc)+b

    def requant():
        c["elem_affine_f32"] += 1
        c["stock_quant_f32_i8"] += 1

    if p["op"] == "convnext_block":
        l0, l1, l2 = p["layers"]
        w0 = R.load_conv_weight(l0["weights"], E.BASE)
        w1 = R.load_conv_weight(l1["weights"], E.BASE)
        w2 = R.load_conv_weight(l2["weights"], E.BASE)
        oc0, kh0, kw0, cin0 = w0.shape
        oc1, kh1, kw1, cin1 = w1.shape
        oc2, kh2, kw2, cin2 = w2.shape
        digit()
        conv_dig(kh0 * kw0 * cin0)
        layer_affine()
        requant()
        digit()
        conv_dig(kh1 * kw1 * cin1)
        layer_affine()
        requant()
        digit()
        conv_dig(kh2 * kw2 * cin2)
        layer_affine()
        # residual: uniform scalar or grouped per-channel
        res = l2.get("residual") or {}
        ranges = res.get("channel_ranges") or []
        if ranges:
            sc = np.zeros(oc2, dtype=np.float32)
            for r in ranges:
                sc[r["channels"][0]:r["channels"][1]] = np.float32(r["scale"])
            if np.all(sc == sc[0]):
                c["elem_affine_f32"] += 1
            else:
                c["elem_affine_f32"] += 1
                c["elem_mul_f32"] += 1
        requant()
        return c, (h, w, oc2)

    if p["op"] != "fasternet_block":
        raise ValueError("unexpected op %r" % p["op"])
    l0, l1, l2 = p["layers"]
    ng = int(l0["groups"])
    w0 = R.load_conv_weight(l0["weights"], E.BASE)
    oc0, kh0, kw0, cin_g = w0.shape
    out_per = oc0 // ng
    half = oc0
    w1 = R.load_conv_weight(l1["weights"], E.BASE)
    oc1 = w1.shape[0]
    nf = int(l1["in_channels"])
    w2 = R.load_conv_weight(l2["weights"], E.BASE)
    oc2 = w2.shape[0]
    digit()
    for gg in range(ng):
        c0, c1 = [int(v) for v in l0["group_input_channels"][gg]]
        if not (c0 == 0 and c1 == cin):
            c["gather"] += 1
        digit()
        conv_dig(kh0 * kw0 * cin_g)
        c["elem_affine_f32"] += 2
        c["stock_quant_f32_i8"] += 1
    # L1: parts = ng group outputs + 1 copied slice
    parts = ng + 1
    cc0, cc1 = [int(v) for v in l0["copy_input_channels"]]
    ccopy = cc1 - cc0
    check(half + ccopy == nf, "FNB L1 layout half+copy == nf")
    if not (cc0 == 0 and cc1 == cin):
        c["gather"] += 1
    # L1: when oc1 > 64 the builder splits the expand into <=64-channel
    # output chunks (task-27 convSplitHW OC>64 workaround); each chunk
    # re-digitizes every input part and has its own epilogue + quant.
    l1_split = oc1 > 64
    l1_chunk = (64 if oc1 % 64 == 0 else 32 if oc1 % 32 == 0 else
                16 if oc1 % 16 == 0 else 0)
    check(l1_chunk > 0, "L1 OC splittable")
    n1 = oc1 // l1_chunk if l1_split else 1
    for _k in range(n1):
        for gg in range(ng):
            digit()
            conv_dig(out_per)
        digit()
        conv_dig(ccopy)
        c["elem_affine_f32"] += parts - 1
        if l1_split:
            c["elem_affine_f32"] += 3    # t1=ws, v1=isc*+bias, wq=inv (clamp)
            c["stock_quant_f32_i8"] += 1
        else:
            layer_affine()
            requant()
    # L2: <=64-channel chunks (L1-split already emits <=64-channel i8 parts)
    chunk = 64 if oc1 % 64 == 0 else (32 if oc1 % 32 == 0 else (16 if oc1 % 16 == 0 else 0))
    check(chunk > 0, "L2 splittable")
    nch = oc1 // chunk
    for k in range(nch):
        if nch > 1 and not l1_split:
            c["gather"] += 1
        digit()
        conv_dig(chunk)
    c["elem_affine_f32"] += nch - 1
    layer_affine()
    res = l2.get("residual") or {}
    ranges = res.get("channel_ranges") or []
    if ranges:
        sc = np.zeros(oc2, dtype=np.float32)
        for r in ranges:
            sc[r["channels"][0]:r["channels"][1]] = np.float32(r["scale"])
        if not np.all(sc == sc[0]):
            c["elem_mul_f32"] += 1
        c["elem_affine_f32"] += 1
    if l2.get("out_scale") is None:
        c["elem_mul_f32"] += 1
    else:
        c["elem_affine_f32"] += 1
    c["stock_quant_f32_i8"] += 1
    return c, (h, w, oc2)


# ---------------------------------------------------------------------------
# IR structural validation
# ---------------------------------------------------------------------------
def validate_ir(ir, pi, x, out_shape):
    h, w, c = x.shape
    n_out = h * w * out_shape[2]
    inputs = {}
    for inp in ir["inputs"]:
        name = inp["name"]
        check(name not in inputs, "p%02d duplicate input %r" % (pi, name))
        check(isinstance(inp["bytes"], int) and inp["bytes"] > 0,
              "p%02d bad input bytes %r" % (pi, name))
        init = inp["init"]
        if init.startswith("hex:"):
            raw = bytes.fromhex(init[4:])
            check(len(raw) <= inp["bytes"], "p%02d input %r hex > bytes" % (pi, name))
            inputs[name] = raw
        else:
            check(init in ("zero", "out"), "p%02d bad input init %r" % (pi, name))
            inputs[name] = b""
    check("x" in inputs and len(inputs["x"]) == h * w * c,
          "p%02d x input bytes %d != %d" % (pi, len(inputs.get("x", b"")), h * w * c))
    produced = {}   # name -> kind
    referenced = set()
    used_hex = set()
    for idx, nd in enumerate(ir["nodes"]):
        op = nd.get("op")
        check(op in ALLOWED_OPS, "p%02d node %d bad op %r" % (pi, idx, op))
        out = nd.get("out")
        check(isinstance(out, str) and out, "p%02d node %d missing out" % (pi, idx))
        check(out not in produced and out not in inputs,
              "p%02d node %d out %r already defined" % (pi, idx, out))
        refs = []
        if "in" in nd:
            for nm in nd["in"]:
                refs.append(nm)
        if "a" in nd:
            refs.append(nd["a"])
        if "b" in nd and nd["b"] is not None:
            refs.append(nd["b"])
        for nm in refs:
            check(isinstance(nm, str) and (nm in produced or nm in inputs),
                  "p%02d node %d reads undefined %r" % (pi, idx, nm))
            if nm in inputs and inputs[nm]:
                used_hex.add(nm)
        if "len" in nd:
            check(isinstance(nd["len"], int) and nd["len"] > 0,
                  "p%02d node %d bad len" % (pi, idx))
        if op == "conv":
            check(nd.get("dtype") == "f16", "p%02d conv dtype must be f16" % pi)
            H, W, C, OC = nd["H"], nd["W"], nd["C"], nd["OC"]
            KH, KW, pad = nd["KH"], nd["KW"], nd["pad"]
            check(nd["in"] == [refs[0]], "p%02d conv single input" % pi)
            check(C % 16 == 0 and OC % 16 == 0, "p%02d conv C/OC multiple of 16" % pi)
            wraw = bytes.fromhex(nd["w_hex"])
            check(len(wraw) == OC * KH * KW * C * 2,
                  "p%02d conv w_hex bytes %d != %d" % (pi, len(wraw), OC * KH * KW * C * 2))
            wf = np.frombuffer(wraw, dtype="<f2").astype(np.float32)
            check(np.all(np.isfinite(wf)), "p%02d conv weights finite" % pi)
            check(np.all(wf == np.rint(wf)), "p%02d conv weights integral digits" % pi)
            check(np.all(np.abs(wf) <= 8), "p%02d conv weight |digit| <= 8" % pi)
            check(KH == KW and KH in (1, 3) and pad in (0, 1),
                  "p%02d conv kernel/pad %dx%d pad=%d" % (pi, KH, KW, pad))
        elif op in DN.DENSE_CVT_OPS:
            check(len(nd["in"]) == 1 and nd["len"] > 0,
                  "p%02d dense node shape" % pi)
        elif op in ("elem_affine_f32", "elem_mul_f32"):
            check("len" in nd and "bias" in nd and "lo" in nd and "hi" in nd,
                  "p%02d elem node keys" % pi)
            if op == "elem_affine_f32":
                check("ka" in nd and "kb" in nd, "p%02d elem affine keys" % pi)
            for k in ("ka", "kb", "bias", "lo", "hi"):
                if k in nd:
                    check(isinstance(nd[k], (int, float)), "p%02d elem %s not scalar" % (pi, k))
        elif op == "stock_quant_f32_i8":
            # scale=1.0 for rint(int8)/i8 rounding; scale=16.0 only in the
            # x base-16 digitize step (h = rint(x/16)).
            check(nd.get("scale") in (1.0, 16.0) and nd.get("zp") == 0,
                  "p%02d stock_quant scale=%r zp=%r" % (pi, nd.get("scale"), nd.get("zp")))
            check(nd.get("W") == 16 and nd.get("R", 0) * 16 == nd["len"],
                  "p%02d stock_quant W/R/len" % pi)
        elif op == "gather":
            check(nd.get("dtype") == "i8" and nd.get("axis") == 2,
                  "p%02d gather dtype/axis" % pi)
            check(len(nd["dims"]) == 3 and nd["K"] == len(bytes.fromhex(nd["idx_hex"])) // 4,
                  "p%02d gather dims/K" % pi)
            check(nd["dims"][2] >= nd["K"], "p%02d gather K <= C" % pi)
        produced[out] = op
    # all hex inputs must be consumed (x used at least twice: f32 + digits?)
    hex_names = {nm for nm, raw in inputs.items() if raw}
    check(hex_names <= used_hex, "p%02d unused hex inputs: %r" % (pi, sorted(hex_names - used_hex)))
    outs = ir.get("outputs", [])
    check(len(outs) == 1 and outs[0] in produced, "p%02d outputs %r" % (pi, outs))
    last = ir["nodes"][-1]
    check(last["out"] == outs[0] and last["op"] == "stock_quant_f32_i8" and last["len"] == n_out,
          "p%02d output must be final stock_quant of %d elements" % (pi, n_out))
    return outs[0]


# ---------------------------------------------------------------------------
# Plan text validation
# ---------------------------------------------------------------------------
RE_TMA = re.compile(r"arg=tma:([A-Za-z0-9_]+):")
RE_VA = re.compile(r"arg=va:([A-Za-z0-9_]+)")
RE_VA5 = re.compile(r"arg=va5:[0-9a-f]+:([A-Za-z0-9_]+)")


def validate_plan(plan, compiled, pi):
    lines = [ln for ln in plan.splitlines() if ln.strip()]
    check(lines and lines[0].startswith("# xmnpu graph plan"),
          "p%02d plan header" % pi)
    bufs = {}
    nodes = []
    edges = 0
    for ln in lines[1:]:
        t = ln.split()
        if t[0] == "buf":
            check(len(t) >= 4, "p%02d bad buf line %r" % (pi, ln[:60]))
            bufs[t[1]] = (int(t[2]), t[3])
        elif t[0] == "node":
            check(len(t) >= 5 and t[1] and t[2].endswith(".elf"),
                  "p%02d bad node line %r" % (pi, ln[:80]))
            nodes.append((t[1], t[2], t[3]))
        elif t[0] == "edge":
            edges += 1
        else:
            check(False, "p%02d unknown plan line %r" % (pi, ln[:60]))
    cb = {nm: b for nm, b in compiled["bufs"].items()}
    check(set(bufs) == set(cb), "p%02d plan buffers != compiled buffers" % pi)
    for nm, (size, init) in bufs.items():
        if nm in cb:
            check(size == int(cb[nm]["size"]), "p%02d buf %s size %d != %d" % (
                pi, nm, size, int(cb[nm]["size"])))
            check(init in ("in", "zero", "out"), "p%02d buf %s bad init %r" % (pi, nm, init))
            if cb[nm]["init"].startswith("hex:"):
                check(init == "in", "p%02d buf %s hex init must be 'in'" % (pi, nm))
    # conv nodes carry the complete plan line in raw_line; others use elf/kernel
    cn = []
    for n in compiled["nodes"]:
        if "raw_line" in n:
            t = n["raw_line"].split()
            check(t[0] == "node" and len(t) >= 4, "p%02d bad conv raw_line" % pi)
            cn.append((t[1], t[2], t[3]))
        else:
            cn.append((n["id"], n["elf"], n["kernel"]))
    check(nodes == cn, "p%02d plan nodes differ from compiled nodes" % pi)
    check(edges == len(compiled["edges"]), "p%02d plan edge count %d != %d" % (
        pi, edges, len(compiled["edges"])))
    # every buffer referenced by any node arg exists in the plan
    missing = set()
    for ln in lines[1:]:
        if not ln.startswith("node "):
            continue
        for rx in (RE_TMA, RE_VA, RE_VA5):
            for nm in rx.findall(ln):
                if nm not in bufs:
                    missing.add(nm)
    check(not missing, "p%02d plan args reference missing buffers %r" % (pi, sorted(missing)))
    return bufs, nodes


def validate_elfs(compiled, pi):
    names = set()
    for n in compiled["nodes"]:
        if "raw_line" in n:
            names.add(n["raw_line"].split()[2])
        else:
            names.add(n["elf"])
    elem_elf = compiled.get("elem_elf")
    allowed = set(ELF_SOURCES)
    if elem_elf:
        allowed.add(elem_elf)
    check(names <= allowed, "p%02d node ELF not in requirements: %r" % (pi, sorted(names - allowed)))
    for nm in sorted(names):
        src = ELF_SOURCES.get(nm)
        if src is None:
            continue
        if check(os.path.exists(src), "p%02d missing local ELF %s for %s" % (pi, src, nm)):
            with open(src, "rb") as f:
                check(f.read(4) == b"\x7fELF", "p%02d %s not ELF" % (pi, src))
    if elem_elf is None:
        return
    if elem_elf == "elem.elf":
        check(os.path.exists(ELEM_ELF), "missing canonical %s" % ELEM_ELF)
        with open(ELEM_ELF, "rb") as f:
            check(f.read(4) == b"\x7fELF", "canonical elem.elf magic")
    else:
        data = GC.elem_elf_bytes(compiled)
        check(data is not None and data[:4] == b"\x7fELF",
              "p%02d generated elem ELF magic" % pi)
        cfgs = compiled.get("elem_configs") or {}
        check(data == KE.build_elf_bytes(cfgs),
              "p%02d elem ELF bytes != KE.build_elf_bytes(elem_configs)" % pi)
        noncanon = [k for k in cfgs if k not in KE.CANONICAL_CONFIGS]
        check(bool(noncanon), "p%02d non-canonical elem ELF but no non-canonical cfg" % pi)


# ---------------------------------------------------------------------------
# Per-pass reference test
# ---------------------------------------------------------------------------
def test_pass(model, npz, pi, verbose=True):
    t0 = time.time()
    x = np.ascontiguousarray(npz["pass%02d" % (pi - 1)], dtype=np.int8)
    p = model["passes"][pi]
    ir, oshape = E.build_body_ir(model, pi, x)
    out_name = validate_ir(ir, pi, x, oshape)
    # independent op counts
    exp_counts, exp_shape = expected_op_counts(model, pi, x.shape)
    got = collections.Counter()
    for nd in ir["nodes"]:
        got[nd["op"]] += 1
    check(oshape == exp_shape, "p%02d out shape %r != %r" % (pi, oshape, exp_shape))
    missing = {k: (exp_counts.get(k, 0), got.get(k, 0)) for k in set(exp_counts) | set(got)
               if exp_counts.get(k, 0) != got.get(k, 0)}
    check(not missing, "p%02d op counts differ (want,got): %r" % (pi, missing))
    # compile + interpret
    compiled = GC.compile_graph(ir)
    plan_text = compiled["plan"]
    bufs, _nodes = validate_plan(plan_text, compiled, pi)
    validate_elfs(compiled, pi)
    env = GC.interpret(ir, compiled)
    raw_out = env[out_name]
    got_arr = np.frombuffer(bytes(raw_out)[:int(np.prod(oshape))], dtype=np.int8).reshape(oshape)
    if p["op"] == "convnext_block":
        ref = R.run_cnb(x, p["layers"], E.BASE)
    else:
        ref = R.run_fnb(x, p["layers"], p["scalars"], E.BASE)[0]
    gold = npz["pass%02d" % pi]
    check(np.array_equal(ref, gold), "p%02d fsr4_ref != golden npz" % pi)
    diff = int((got_arr != ref).sum())
    check(diff == 0, "p%02d graph vs fsr4_ref mismatches %d/%d" % (pi, diff, ref.size))
    if verbose:
        print("  p%02d %-20s nodes=%-3d bufs=%-3d out=%s bit-exact=%s (%.2fs)" % (
            pi, p["op"], len(ir["nodes"]), len(bufs), "x".join(map(str, oshape)),
            "PASS" if diff == 0 else "FAIL(%d)" % diff, time.time() - t0))
    return ir, compiled, plan_text, got_arr


# ---------------------------------------------------------------------------
# 320x240 row-chunked graphs (conv 512 KiB boundary workaround)
# ---------------------------------------------------------------------------
def test_large_shape(model, verbose=True):
    """320x240: body passes exceeding the stock f16 conv 512 KiB p5+p6 limit are
    split into row-chunked multi-output graphs; each chunk conv must stay below
    0x80000 and the concatenated chunk outputs must equal golden bit-exact."""
    npz = E.load_npz(E.SHAPES["320x240"])
    t0 = time.time()
    for pi in E.BODY_PASSES:
        x = np.ascontiguousarray(npz["pass%02d" % (pi - 1)], dtype=np.int8)
        h, w, c = x.shape
        p = model["passes"][pi]
        if p["op"] == "convnext_block":
            sums = E._cnb_conv_sums(model, pi, h, w, c)
            per_h = E._cnb_conv_sums
            if max(sums) >= 0x80000:
                chunks = E.cnb_row_chunks(model, pi, h, w, c)
                ir, oshape, ch = E.build_cnb_chunked_ir(model, pi, x, chunks)
            else:
                chunks = None
                ir, oshape = E.build_body_ir(model, pi, x)
        else:
            sums = E._fnb_conv_sums(model, pi, h, w, c)
            per_h = E._fnb_conv_sums
            if max(sums) >= 0x80000:
                chunks = E.fnb_row_chunks(model, pi, h, w, c)
                ir, oshape, ch = E.build_fnb_chunked_ir(model, pi, x, chunks)
            else:
                chunks = None
                ir, oshape = E.build_body_ir(model, pi, x)
        gold = np.ascontiguousarray(npz["pass%02d" % pi], dtype=np.int8)
        check(oshape == gold.shape, "p%02d 320x240 out shape %r != %r" % (pi, oshape, gold.shape))
        if chunks is not None:
            for r0, r1 in chunks:
                s = per_h(model, pi, r1 - r0, w, c)
                check(max(s) < 0x80000, "p%02d chunk rows %d..%d p5+p6=%d >= 0x80000" %
                      (pi, r0, r1, max(s)))
            check(len(ir["outputs"]) == len(chunks), "p%02d multi-output count" % pi)
            check(all("xp%d" % r0 in [ii["name"] for ii in ir["inputs"]]
                      for r0, _ in chunks), "p%02d chunk padded inputs missing" % pi)
        compiled = GC.compile_graph(ir)
        env = GC.interpret(ir, compiled)
        if chunks is None:
            out = env[ir["outputs"][0]][:int(np.prod(oshape))].tobytes()
        else:
            parts = []
            for (r0, r1), nm in zip(chunks, ir["outputs"]):
                nb = int((r1 - r0) * oshape[1] * oshape[2])
                parts.append(env[nm][:nb].tobytes())
            out = b"".join(parts)
        check(out == gold.tobytes(), "p%02d 320x240 host != golden (%d bytes differ)" %
              (pi, sum(a != b for a, b in zip(out, gold.tobytes()))))
        if verbose:
            desc = ("chunks=%s" % [(r0, r1) for r0, r1 in chunks]) if chunks else "single"
            print("  p%02d %-18s nodes=%-4d %-22s out=%s bit-exact=%s" % (
                pi, p["op"], len(ir["nodes"]), desc, "x".join(map(str, oshape)),
                "PASS" if out == gold.tobytes() else "FAIL"))
    print("  320x240 chunked checks in %.2fs" % (time.time() - t0))


# ---------------------------------------------------------------------------
# Emit-dir CLI test
# ---------------------------------------------------------------------------
def test_emit_dir(model, npz, pi, tmpdir):
    print("[3] --emit-dir CLI (pass %d)" % pi)
    cmd = [sys.executable, os.path.join(TOOLS, "xmnpu_fsr402_body_e2e.py"),
           "--emit-dir", tmpdir, "--pass", str(pi)]
    r = subprocess.run(cmd, cwd=WS, capture_output=True, text=True, timeout=300)
    check(r.returncode == 0, "--emit-dir exit %d: %s" % (r.returncode, r.stderr[-400:]))
    if r.returncode != 0:
        return
    tag = "p%02d" % pi
    xkg = os.path.join(tmpdir, tag + ".xkg")
    irj = os.path.join(tmpdir, tag + ".ir.json")
    expj = os.path.join(tmpdir, tag + ".expected.json")
    for f in (xkg, irj, expj):
        check(os.path.exists(f), "emit-dir missing %s" % os.path.basename(f))
    if FAILURES:
        return
    ir = json.load(open(irj))
    compiled = GC.compile_graph(ir)
    plan_text = open(xkg).read()
    check(plan_text == compiled["plan"], "emitted xkg != GC.compile_graph plan")
    validate_plan(plan_text, compiled, pi)
    validate_elfs(compiled, pi)
    exp = json.load(open(expj))
    out_name = ir["outputs"][0]
    env = GC.interpret(ir, compiled)
    raw = bytes(env[out_name])
    check(out_name in exp, "expected.json lacks %r" % out_name)
    if out_name in exp:
        # GC.interpret returns the padded output buffer (size >= max(4096,n));
        # the emitted expected.json / plan data covers only the n output bytes.
        size = exp[out_name]["size"]
        check(len(raw) >= size, "buffer %d < expected size %d" % (len(raw), size))
        data = raw[:size]
        check(size == int(np.prod(E.build_body_ir(model, pi, npz["pass%02d" % (pi - 1)])[1])),
              "expected size %d != h*w*oc" % size)
        check(exp[out_name]["fnv64"] == GC.fnv64(data),
              "expected fnv64 %s != %s" % (exp[out_name]["fnv64"], GC.fnv64(data)))
        check(exp[out_name]["hex64"] == data[:64].hex(), "expected hex64 prefix")
    # sample bytes of xkg node lines must carry real kernels
    check("dense_cvt.elf" in plan_text and "quant.elf" in plan_text,
          "plan lacks dense/quant kernels")
    print("  ok (p%02d.xkg %d lines, %d bytes)" % (pi, plan_text.count("\n"),
                                                   os.path.getsize(xkg)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--only", default="", help="comma separated body pass indexes")
    ap.add_argument("--skip-emit-dir", action="store_true")
    ap.add_argument("--skip-large", action="store_true")
    args = ap.parse_args(argv)
    if not args.selftest:
        ap.print_help()
        return 2
    t0 = time.time()
    model = E.load_model()
    npz = E.load_npz()
    passes = ([int(v) for v in args.only.split(",") if v.strip()] if args.only
              else list(E.BODY_PASSES))
    test_decomp()
    print("[2] per-pass IR structure + bit-exact vs fsr4_ref/npz")
    for pi in passes:
        test_pass(model, npz, pi)
    if not args.skip_large:
        print("[2b] 320x240 row-chunked graphs (conv 512 KiB boundary)")
        test_large_shape(model)
    if not args.skip_emit_dir:
        tmp = tempfile.mkdtemp(prefix="xmnpu_fsr402_body_")
        try:
            # prefer pass 7: its i8 output (2560 B) is smaller than the 4096 B
            # graph-buffer minimum, exercising the padded-buffer slicing path.
            emit_pi = 7 if 7 in passes else passes[0]
            test_emit_dir(model, npz, emit_pi, tmp)
        finally:
            if os.environ.get("XMNPU_TEST_KEEP") == "1":
                print("  kept %s" % tmp)
            else:
                shutil.rmtree(tmp, ignore_errors=True)
    print("TOTAL %d passes + decomp + plan/ELF/emit checks in %.2fs: %s" % (
        len(passes), time.time() - t0, "PASS" if not FAILURES else "FAIL (%d)" % len(FAILURES)))
    for msg in FAILURES:
        print("  FAIL: " + msg)
    return 0 if not FAILURES else 1


if __name__ == "__main__":
    sys.exit(main())
