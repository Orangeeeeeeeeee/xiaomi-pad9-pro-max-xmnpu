#!/usr/bin/env python3
"""FSR4 4.0.2 p9/p11/p13 真 exact CT2D 端到端测试 (kc-fsr402-exact-ct2d, task-17).

离线 (默认): fsr4_ref.run_fnb_ct2d / run_cnb_ct2d 真 exact 输出对拍
  tools/xmnpu_fsr402_exact_ct2d.py 生成的图编译器 IR (GC.interpret):
    * 64x40: p9/p11 (FNB body + CT2D + skip + 两半/per-tensor inv scale + stock quant)
             p13 (CNB body + CT2D + f16 两次舍入)
    * 320x240: 同 3 pass; body 行分块 (p11/p13 单块 conv 超 512KiB) + host 拼回;
      另测列分块 (设备 gather K<=64 路径) 本地 0 mismatch
    * 额外随机 seed (默认 seed 1) 两个分辨率同样 0 mismatch; 离线用单块 IR.
  以及图结构检查: exactconv 节点/B=pack_ct2d_weights、f32 gather 交错、epilogue
  节点链、plan 中 TMA buffer 名绑定、无 "arg=tma:A/B/C:" 占位遗留.

真机 (--verify): kgraph runner + flock .devlock 执行同一批图, 对拍
  fsr4_ref 真 exact 与本机 interpret (0 mismatch, 逐字节一致).
  默认 64x40 与 320x240 (seed None) + 64x40 seed1; 320x240 设备用列分块 (Wc=32/8)
  与 body 行分块.

用法:
  tools/mlvenv/bin/python tools/test_xmnpu_fsr402_exact_ct2d.py
  tools/mlvenv/bin/python tools/test_xmnpu_fsr402_exact_ct2d.py --verify
  tools/mlvenv/bin/python tools/test_xmnpu_fsr402_exact_ct2d.py --verify --shape 64x40 --extra-seed 1
  tools/mlvenv/bin/python tools/test_xmnpu_fsr402_exact_ct2d.py --local-only --extra-seed 7
"""
import argparse
import os
import sys

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(WS, "tools/fsr4"), os.path.join(WS, "tools")]

import xmnpu_fsr402_exact_ct2d as CT  # noqa: E402


def _plan_checks(ir, meta, comp, tag, device_limits=False):
    plan = comp["plan"]
    nodes = [n["op"] for n in ir["nodes"]]
    need = ["exactconv", "gather", "dense_s8_f32"] if meta["out_dtype"] == "i8" else [
        "exactconv", "gather", "dense_f32_f16", "tile_add_f16"]
    for op in need:
        if op not in nodes:
            return "%s: node chain missing %s" % (tag, op)
    if meta["out_dtype"] == "i8":
        if "stock_quant_f32_i8" not in nodes or "elem_mul_f32" not in nodes \
                or "elem_affine_f32" not in nodes:
            return "%s: epilogue nodes missing" % tag
    ex = [n for n in ir["nodes"] if n["op"] == "exactconv"]
    if len(ex) != len(meta["chunks"]):
        return "%s: exactconv nodes %d != chunks %d" % (tag, len(ex), len(meta["chunks"]))
    for n in ex:
        a, b, out = n["in"][0], n["in"][1], n["out"]
        for want in ("arg=tma:%s:" % a, "arg=tma:%s:" % b, "arg=tma:%s:" % out):
            if want not in plan:
                return "%s: exactconv plan missing %s" % (tag, want)
    for bad in ("arg=tma:A:", "arg=tma:B:", "arg=tma:C:"):
        if bad in plan:
            return "%s: unbound placeholder %s" % (tag, bad)
    if device_limits:
        for n in ir["nodes"]:
            if n["op"] == "gather" and n["K"] > 64:
                return "%s: gather K=%d > 64 (device limit)" % (tag, n["K"])
    # exactconv spec 检查
    for n in ex:
        s = n["spec"]
        if s["phases"] != 1 or s["phase_base"] != 0:
            return "%s: CT2D spec must be phases=1/base=0" % tag
        if s["in_kind"] != "s8" or s["w_kind"] != "s8" or s["out_kind"] != "f32":
            return "%s: CT2D spec kinds wrong %r" % (tag, s)
    return None


def check_pass(shape, seed, idx, chunked_cols=False, verbose=True):
    rec, ir, meta, comp, env = CT.run_local_pass(
        idx, shape, seed=seed, chunked_cols=chunked_cols, verbose=False)
    tag = "%s%s p%d%s" % (shape, "" if seed is None else " seed%d" % seed, idx,
                          " chunked-cols" if chunked_cols else "")
    err = _plan_checks(ir, meta, comp, tag, device_limits=chunked_cols)
    if err:
        return False, err
    if rec["mismatch"] != 0:
        return False, "%s: mismatch=%d/%d vs fsr4_ref exact" % (
            tag, rec["mismatch"], rec["total"])
    if verbose:
        print("[PASS] %s: 0/%d vs fsr4_ref exact; shape=%s chunks=%d nodes=%d kernel=%s"
              % (tag, rec["total"], tuple(rec["out_shape"]), rec["chunks"],
                 rec["nodes"], rec["kernel"]))
    return True, "%s 0/%d" % (tag, rec["total"])


def run_local_tests(shapes=("64x40", "320x240"), extra_seed=1, verbose=True):
    ok = 0
    bad = []
    cases = []
    for sh in shapes:
        for seed in (None, extra_seed):
            for idx in CT.CT2D_PASSES:
                cases.append((sh, seed, idx, False))
        # 列分块本地路径: 320x240 (W2=40 -> Wc=32/8); 64x40 也覆盖.
        for idx in CT.CT2D_PASSES:
            cases.append((sh, None, idx, True))
    for sh, seed, idx, cc in cases:
        good, msg = check_pass(sh, seed, idx, chunked_cols=cc, verbose=verbose)
        if good:
            ok += 1
        else:
            bad.append(msg)
    print("RESULT: %d/%d PASS (offline; use --verify for device verification)"
          % (ok, ok + len(bad)))
    for m in bad:
        print("  FAIL:", m)
    return not bad, ok, len(bad)


def run_device_tests(shapes=("64x40", "320x240"), extra_seed=1, verbose=True):
    ok = 0
    bad = []
    cases = []
    for sh in shapes:
        cases.append((sh, None))
        if sh == "64x40" and extra_seed is not None:
            cases.append((sh, extra_seed))
    for sh, seed in cases:
        try:
            rec = CT.verify_device(sh, seed=seed, verbose=verbose)
        except SystemExit as e:
            bad.append("%s%s: exit %s" % (sh, seed, e))
            continue
        for pn, pr in rec["passes"].items():
            tag = "%s%s %s" % (sh, "" if seed is None else " seed%d" % seed, pn)
            if pr.get("error"):
                bad.append("%s: %s" % (tag, pr["error"]))
                continue
            if pr["mismatch_vs_ref"] != 0:
                bad.append("%s: device vs_ref=%d/%d" % (tag, pr["mismatch_vs_ref"], pr["total"]))
                continue
            if pr["device_vs_host_elems"] != 0:
                bad.append("%s: device vs host elems=%d" % (tag, pr["device_vs_host_elems"]))
                continue
            ok += 1
            if verbose:
                print("[PASS] %s device: vs_ref=0/%d dev_vs_host=0 fnv64=%s chunks=%d nodes=%d"
                      % (tag, pr["total"], pr["device_fnv64"], pr["chunks"], pr["nodes"]))
    print("RESULT: %d/%d PASS (device bit-exact vs fsr4_ref exact)" % (ok, ok + len(bad)))
    for m in bad:
        print("  FAIL:", m)
    return not bad, ok, len(bad)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--local-only", action="store_true", help="只跑离线 interpret 测试")
    ap.add_argument("--verify", action="store_true", help="真机验证 (adb + flock)")
    ap.add_argument("--shape", default="both", choices=("64x40", "320x240", "both"))
    ap.add_argument("--extra-seed", type=int, default=1)
    ap.add_argument("--no-extra-seed", action="store_true")
    a = ap.parse_args(argv)
    shapes = ("64x40", "320x240") if a.shape == "both" else (a.shape,)
    extra = None if a.no_extra_seed else a.extra_seed
    if a.verify:
        ok, _, _ = run_device_tests(shapes=shapes, extra_seed=extra)
    else:
        ok, _, _ = run_local_tests(shapes=shapes, extra_seed=extra)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
