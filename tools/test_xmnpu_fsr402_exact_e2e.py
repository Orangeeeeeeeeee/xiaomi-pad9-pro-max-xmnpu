#!/usr/bin/env python3
"""FSR4 4.0.2 p0/p3/p6 真 exact 端到端测试 (kc-fsr402-exact-e2e, task-15).

离线 (默认): 用 fsr4_ref 真 exact 输出对拍 tools/xmnpu_fsr402_exact_e2e.py 构造的
  图编译器 IR (interpret):
    * 64x40: p0 (phase_deint_f16 + exactconv P0 + elem_affine + stock_quant)
             p3 (exactconv P3 + elem_mul + stock_quant)
             p6 (exactconv P6A + P6B + tile_add + 2x elem_affine + elem_mul + stock_quant)
    * 320x240: 同样 3 个 pass; p0 因 W*C>2048 使用 host EO.pack_a
    * 额外随机 seed (默认 seed 1) 两分辨率同样 0 mismatch
  以及 exactconv 节点 TMA buffer 名绑定/plan 结构等基本检查。

真机 (--verify): 用 kgraph runner + flock .devlock 执行同一批图, 对拍
  fsr4_ref 真 exact 与本机 interpret 输出 (0 mismatch, 逐字节一致).
  `--extra-seed N` 同时测 seed N.

用法:
  tools/mlvenv/bin/python tools/test_xmnpu_fsr402_exact_e2e.py
  tools/mlvenv/bin/python tools/test_xmnpu_fsr402_exact_e2e.py --verify
  tools/mlvenv/bin/python tools/test_xmnpu_fsr402_exact_e2e.py --verify --shape 64x40 --extra-seed 1
"""
import argparse
import os
import sys

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(WS, "tools/fsr4"), os.path.join(WS, "tools")]

import fsr4_ref as R  # noqa: E402
import xmnpu_fsr402_exact_e2e as E2E  # noqa: E402
import xmnpu_graph_compiler as GC  # noqa: E402

EXPECTED_NODES = {
    0: ["phase_deint_f16", "exactconv", "elem_affine_f32", "stock_quant_f32_i8"],
    3: ["exactconv", "elem_mul_f32", "stock_quant_f32_i8"],
    6: ["exactconv", "exactconv", "tile_add_f32", "elem_affine_f32",
        "elem_affine_f32", "elem_mul_f32", "stock_quant_f32_i8"],
}


def check_pass(shape, seed, idx, verbose=True):
    model, base, x_in, res = E2E.load_case(shape, seed=seed)
    b = E2E.run_local_pass(idx, model, base, x_in, res, shape)
    tag = "%s%s p%d" % (shape, "" if seed is None else " seed%d" % seed, idx)
    nodes = [n["op"] for n in b["ir"]["nodes"]]
    exp = EXPECTED_NODES[idx]
    if idx == 0 and shape == "320x240":
        exp = ["exactconv", "elem_affine_f32", "stock_quant_f32_i8"]
    if nodes != exp:
        return False, "%s: node chain %r != %r" % (tag, nodes, exp)
    if shape == "64x40" and idx == 0 and b["comp"].get("phase_elf") is None:
        return False, "%s: p0 64x40 应走 phase_deint_f16 生成 phase ELF" % tag
    if shape == "320x240" and idx == 0 and b["comp"].get("phase_elf") is not None:
        return False, "%s: p0 320x240 W*C>2048 不应调用 phase 内核" % tag
    plan = b["comp"]["plan"]
    for n in b["ir"]["nodes"]:
        if n["op"] == "exactconv":
            a, bb, out = n["in"][0], n["in"][1], n["out"]
            for want in ("arg=tma:%s:" % a, "arg=tma:%s:" % bb, "arg=tma:%s:" % out):
                if want not in plan:
                    return False, "%s: exactconv plan 缺少 %s" % (tag, want)
            for bad in ("arg=tma:A:", "arg=tma:B:", "arg=tma:C:"):
                if bad in plan and (a != "A" and bb != "B" and out != "C"):
                    return False, "%s: exactconv plan 仍含未绑定 %s" % (tag, bad)
    if b["mismatch"] != 0:
        return False, "%s: mismatch=%d/%d vs fsr4_ref exact" % (tag, b["mismatch"], b["total"])
    if verbose:
        print("[PASS] %s: 0/%d mismatch vs fsr4_ref exact; nodes=%s; elem=%s phase=%s"
              % (tag, b["total"], "->".join(nodes), b["comp"].get("elem_elf"),
                 b["comp"].get("phase_elf")))
    return True, "%s 0/%d" % (tag, b["total"])


def run_local_tests(shapes=("64x40", "320x240"), extra_seed=1, verbose=True):
    ok = 0
    bad = []
    cases = []
    for sh in shapes:
        for seed in (None, extra_seed):
            for idx in (0, 3, 6):
                cases.append((sh, seed, idx))
    for sh, seed, idx in cases:
        good, msg = check_pass(sh, seed, idx, verbose=verbose)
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
    for sh in shapes:
        for seed in (None, extra_seed):
            try:
                rec = E2E.verify_device(sh, seed=seed, verbose=verbose)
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
                if pr["device_vs_host_bytes"] != 0:
                    bad.append("%s: device vs host bytes=%d" % (tag, pr["device_vs_host_bytes"]))
                    continue
                ok += 1
                if verbose:
                    print("[PASS] %s device: vs_ref=0/%d dev_vs_host=0 fnv64=%s"
                          % (tag, pr["total"], pr["device_vs_host_fnv64"]))
    print("RESULT: %d/%d PASS (device)" % (ok, ok + len(bad)))
    for m in bad:
        print("  FAIL:", m)
    return not bad, ok, len(bad)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify", action="store_true", help="真机验证 (需要 adb + root)")
    ap.add_argument("--local", action="store_true", help="离线测试 (默认行为)")
    ap.add_argument("--shape", default="both", choices=("64x40", "320x240", "both"))
    ap.add_argument("--extra-seed", type=int, default=1)
    a = ap.parse_args(argv)
    shapes = ("64x40", "320x240") if a.shape == "both" else (a.shape,)
    if a.verify and not a.local:
        good, _, _ = run_device_tests(shapes, extra_seed=a.extra_seed)
    else:
        good, _, _ = run_local_tests(shapes, extra_seed=a.extra_seed)
    if not good:
        sys.exit(1)


if __name__ == "__main__":
    main()
