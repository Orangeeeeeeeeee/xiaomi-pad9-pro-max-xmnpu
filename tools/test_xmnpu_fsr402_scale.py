#!/usr/bin/env python3
"""FSR4 4.0.2 全链独立复核 + 480x360+ 分辨率扩展性测试 (task-20, kc-fsr402-verify).

用法:
  tools/mlvenv/bin/python tools/test_xmnpu_fsr402_scale.py --selftest
  tools/mlvenv/bin/python tools/test_xmnpu_fsr402_scale.py --shapes 480x360 --local
  tools/mlvenv/bin/python tools/test_xmnpu_fsr402_scale.py --shapes 480x360 --verify
  tools/mlvenv/bin/python tools/test_xmnpu_fsr402_scale.py --constraints --shapes 480x360,640x480,960x544,1920x1080
  tools/mlvenv/bin/python tools/test_xmnpu_fsr402_scale.py --full-review   # kc-conv full.py 复核 (若存在)
  tools/mlvenv/bin/python tools/test_xmnpu_fsr402_scale.py --perf

检查内容:
  1. 参考独立生成 (fsr4_ref.make_input + run_model; 非读 golden npz), 与 golden npz
     交叉核对一致.
  2. 逐 pass 独立图 (exact_e2e / body_e2e / exact_ct2d 组件) + inline 链:
     每 pass 输入来自上一 pass 的图输出; 与 fsr4_ref 对应 pass 输出 bit-exact.
  3. 约束检查: body/CT 每块 conv p5+p6<0x80000 (0x80000 阈值), CT gather K<=64,
     exactconv n_pix%R==0 (p6 480x360 已知问题, 用列分块兜底).
  4. 跳过: 跳连 p5->p9 / p2->p11 在组件的 per-pass IR 里以 hex 静态嵌入 (p9/p11
     的 skip 来自 chained 图输出), 全链单 plan 的 skip 边由 kc-conv full.py 负责,
     本模块 --full-review 复核之.
  5. 设备真机 (可选): 每 pass plan 持 .devlock 串行跑 runner, 与 host + ref 逐字节.
  6. 性能: 汇总已测设备耗时 -> 1080p 外推/瓶颈.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(WS, "tools/fsr4"), os.path.join(WS, "tools")]

import xmnpu_fsr402_review as RV  # noqa: E402

DEFAULT_SHAPES = ["64x40", "320x240", "480x360"]
LARGE_SHAPES = ["480x360", "640x480", "960x544", "1920x1080"]


def _print_cons(shape, cons, verbose=True):
    if not verbose:
        return
    print("== constraints %s" % shape)
    for k in sorted(cons):
        d = cons[k]
        kind = d["kind"]
        if kind == "body":
            print("  %s body  in=%s out=%s chunks=%d rows=%s l1_split=%s "
                  "max_conv=%d/chunk=%d ok=%s" %
                  (k, d["in_shape"], d["out_shape"], d["n_chunks"],
                   d["chunk_heights"][:4] + (["..."] if d["n_chunks"] > 4 else []),
                   d["l1_split"], d["max_conv_sum"], d["max_conv_sum_per_chunk"],
                   d["chunk_ok"]))
        elif kind == "ct":
            print("  %s ct    in=%s out=%s rows=%d cols=%d branches=%d "
                  "max_blocks=%d total_blocks=%d conv/chunk=%d ok=%s K=%d K_ok=%s "
                  "l1_split=%s" %
                  (k, d["in_shape"], d["out_shape"], d["n_rows_chunks"],
                   d["n_col_chunks"], d["n_branches"], d["max_blocks"],
                   d["total_blocks"], d["max_conv_sum_per_chunk"], d["chunk_ok"],
                   d["gather_interleave_K"], d["gather_K_ok"], d["l1_split"]))
        elif kind == "ee":
            extra = ""
            if "geometry_ok" in d:
                extra = " OC=%d R=%d n_pix=%d rem=%d geom_ok=%s" % (
                    d["exactconv_OC"], d["exactconv_R"], d["n_pix"],
                    d["n_pix_mod_R"], d["geometry_ok"])
                if "geometry_fallback" in d:
                    fb = d["geometry_fallback"]
                    extra += " fallback=%s" % fb["reason"]
            print("  %s ee    in=%s out=%s host_pack_a=%s%s" %
                  (k, d["in_shape"], d["out_shape"],
                   d.get("host_pack_a", d.get("host_pack")), extra))


def test_constraints(shape, seed=None, verbose=True):
    """参考生成 + 约束/分块分析, 返回错误列表."""
    rec = RV.build_reference(shape, seed=seed, verbose=verbose)
    cons = RV.analyze_shape(rec)
    errs = []
    for k, d in cons.items():
        if d["kind"] in ("body", "ct"):
            if not d["chunk_ok"]:
                errs.append("%s: max conv per chunk %d >= 0x80000" %
                            (k, d["max_conv_sum_per_chunk"]))
            if d["kind"] == "ct" and not d["gather_K_ok"]:
                errs.append("%s: gather interleave K=%d > 64" %
                            (k, d["gather_interleave_K"]))
            if d["kind"] == "ct":
                for cc in d["col_chunks"]:
                    if cc[1] - cc[0] <= 0 or cc[1] - cc[0] > 32:
                        errs.append("%s: col chunk %r out of (0,32]" % (k, cc))
        if d["kind"] == "ee" and d.get("host_pack_a"):
            if d["pass"] == 0 and d.get("phase_window_elems", 0) > 2048:
                # phase_deint_f16 组件窗口限制 W*16<=2048; 大分辨率只能 host pack
                # (记录为 info, 不是错误; 全链设备运行依赖 host 预打包或 i8/f16 新打包路径)
                pass
            elif d["pass"] in (3, 6):
                pass  # s8 无 phase 内核, host pack 已知缺口 (全链由 kc-conv full.py 处理)
    # ee pass 的 stock_quant 行数检查 (device probe: R>32767 时行>=32768 损坏,
    # review.build_pass_ir 通过增大 W 降低 R 保持平坦布局; 此处确认修复后全部合规)
    qinfo = {}
    for idx in RV.EE_PASSES:
        b = RV.build_pass_ir(rec, idx)
        bad = [int(n["R"]) for n in b["ir"]["nodes"]
               if n.get("op", "").startswith("stock_quant_") and int(n.get("R", 0)) > 32767]
        bigw = [int(n["W"]) for n in b["ir"]["nodes"]
                if n.get("op", "").startswith("stock_quant_") and int(n.get("W", 0)) > 1024]
        qinfo["p%02d" % idx] = {"quant_rows_fixed": int(b.get("quant_rows_fixed", 0)),
                                "bad_R": bad, "bad_W": bigw}
        if bad or bigw:
            errs.append("p%02d stock_quant rows: R>32767 %r / W>1024 %r" % (idx, bad, bigw))
    if verbose:
        print("  ee quant rows: %s" % json.dumps(qinfo, ensure_ascii=False))
    _print_cons(shape, cons, verbose)
    RV.save_result(shape, "constraints_seed%d" % rec["seed"], cons)
    return rec, cons, errs


def test_chain(shape, seed=None, passes=RV.ALL_PASSES, save=True, verbose=True):
    """inline 链: 每 pass 图输出 -> 下一 pass 图输入; 与 fsr4_ref 逐 pass bit-exact."""
    rec = RV.build_reference(shape, seed=seed, verbose=verbose)
    cons = RV.analyze_shape(rec)
    t0 = time.time()
    out, produced = RV.run_chain(rec, passes=passes, verbose=verbose)
    dt = round(time.time() - t0, 2)
    errs = []
    for k, r in out["passes"].items():
        if r["mismatch"]:
            errs.append("%s mismatch=%d/%d first=%r" %
                        (k, r["mismatch"], r["total"], r["first_mismatch"]))
        if not r["chain_input_ok"]:
            errs.append("%s chain_input_ok=False %r" %
                        (k, r["chain_input_mismatch"]))
    if out["final"]["mismatch"]:
        errs.append("final mismatch=%d/%d" %
                    (out["final"]["mismatch"], out["final"]["total"]))
    out["constraints"] = cons
    out["elapsed_s"] = dt
    out["ref_seconds"] = rec["ref_seconds"]
    out["golden"] = rec.get("golden")
    if save:
        RV.save_result(shape, "chain_seed%d" % rec["seed"], out)
    if verbose:
        print("[chain] %s seed=%d 14 pass ok=%s elapsed=%ss json=%s" %
              (shape, rec["seed"], out["ok"], dt,
               os.path.join(RV.RESULT_DIR, "results_%s.json" % shape)))
    return rec, out, errs


def test_extra_seed(shape, seed, verbose=True):
    """额外 seed 复跑链 (扩展性/稳定性)."""
    rec, out, errs = test_chain(shape, seed=seed, save=True, verbose=verbose)
    return rec, out, errs


def test_device(shape, seed=None, passes=RV.ALL_PASSES, timeout_s=240,
                verbose=True):
    """设备真机: 每 pass 图 (用 host 链式图输出做输入) 持锁跑 runner, 比对."""
    rec = RV.build_reference(shape, seed=seed, verbose=verbose)
    _, out, errs = test_chain(shape, seed=seed, save=False, verbose=False)
    if errs:
        return {"ok": False, "errs": ["local chain failed: " + "; ".join(errs[:3])]}
    # 重新 build 链式 produced (用参考等价; 输入均为 hex 静态嵌入)
    produced = {i: np.asarray(rec["res"][i]) for i in range(14)}
    RV.push_elfs()
    res = {"name": shape, "seed": rec["seed"], "passes": {}, "ok": True}
    for idx in passes:
        chained = {k: v for k, v in produced.items() if k != idx}
        # build_pass_ir 只取本 pass 的 producer, 传全量等价
        r = RV.verify_pass_device(rec, idx, chained=chained, timeout_s=timeout_s,
                                  verbose=verbose)
        res["passes"]["p%02d" % idx] = r
        if r["mismatch_vs_ref"] or r["device_vs_host_elems"]:
            res["ok"] = False
            errs.append("p%02d device mismatch vs ref=%d dev_vs_host=%d" %
                        (idx, r["mismatch_vs_ref"], r["device_vs_host_elems"]))
    res["elapsed_s"] = None
    RV.save_result(shape, "device_seed%d" % rec["seed"], res)
    return {"ok": res["ok"], "errs": errs, "res": res}


def test_full_review(shapes=("64x40", "320x240", "480x360"), verbose=True):
    """只读复核 kc-conv tools/xmnpu_fsr402_full.py (若已存在).

    优先调用 F.evaluate_local(shape) (64x40: 单图全 14 pass; 320x240/480x360:
    逐 pass 静态链), 检查逐 pass/final 是否 bit-exact; 再检查全链图 IR
    (skip 边 / hex 输入 / 节点数 / plan 大小).
    """
    path = os.path.join(WS, "tools/xmnpu_fsr402_full.py")
    if not os.path.exists(path):
        if verbose:
            print("[full-review] SKIP: %s 不存在 (kc-conv task-19 尚未落地)" % path)
        return {"ok": None, "errs": [], "info": {"available": False}}
    import importlib.util
    spec = importlib.util.spec_from_file_location("xmnpu_fsr402_full", path)
    F = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(F)
    info = {"available": True, "file": path,
            "attrs": [a for a in dir(F) if not a.startswith("_")]}
    errs = []
    for shape in shapes:
        rec = RV.build_reference(shape, verbose=verbose)
        if not hasattr(F, "evaluate_local"):
            errs.append("%s: full.py 未找到 evaluate_local 入口" % shape)
            continue
        r = F.evaluate_local(shape, verbose=False)
        rows = r.get("passes", [])
        bad = [x for x in rows if x.get("element_mismatch", x.get("mismatch", 0))]
        ent = {
            "entry": "evaluate_local", "mode": r.get("mode"),
            "all_zero": r.get("all_zero"),
            "final_mismatch": r.get("final_mismatch"),
            "final_bits": r.get("final_bits"),
            "final_ref_bits": r.get("final_ref_bits"),
            "passes": len(rows),
            "nodes": r.get("nodes"), "plan_bytes": r.get("plan_bytes"),
            "elem_elf": r.get("elem_elf"), "phase_elf": r.get("phase_elf"),
        }
        info[shape] = ent
        if not r.get("all_zero"):
            errs.append("%s: evaluate_local all_zero=False (%d bad passes)" %
                        (shape, len(bad)))
        # IR 结构检查: 64x40 单图 build_full_ir(model, x_in, base_path)
        if hasattr(F, "build_full_ir") and hasattr(F, "EC"):
            try:
                model, base_path, x_in, _res = F.EC.load_case(shape, seed=rec["seed"])
                got = F.build_full_ir(model, x_in, base_path)
                ir = got[0] if isinstance(got, tuple) else got
                hex_in = [it for it in ir.get("inputs", [])
                          if str(it.get("init", "")).startswith("hex:")]
                skip_hex = [it["name"] for it in hex_in
                            if "skip" in str(it.get("name", "")).lower()]
                big_hex = [it["name"] for it in hex_in
                           if int(it.get("bytes", 0)) >= 4096]
                ent["ir"] = {
                    "inputs": len(ir.get("inputs", [])),
                    "hex_inputs": len(hex_in),
                    "hex_bytes": sum(int(it.get("bytes", 0)) for it in hex_in),
                    "big_hex_names": big_hex[:12],
                    "skip_hex": skip_hex,
                    "nodes": len(ir.get("nodes", [])),
                    "outputs": ir.get("outputs"),
                }
                # 大 hex 输入是静态常量 (x / phase 权重 / bias / mvec 等) 属正常;
                # 只有 skip 输入被 hex 静态嵌入才应告警 (skip 应为图中边).
                if skip_hex:
                    errs.append("%s: skip 输入以 hex 静态嵌入而非图边: %r" %
                                (shape, skip_hex[:6]))
            except FileNotFoundError as e:
                # 环境/夹具缺失时保留为显式 skipped，不误判为 IR 结构错误。
                ent["ir"] = {"skipped": "missing fixture/env: %s" % repr(e)[:160]}
            except Exception as e:  # noqa: BLE001
                msg = repr(e)[:200]
                ent["ir"] = {"error": msg}
                errs.append("%s: IR 审查异常: %s" % (shape, msg))
    if verbose:
        print("[full-review] ok=%s errs=%s" % (not errs, errs[:5]))
        for shape in shapes:
            if shape in info:
                print("  %s: %s" % (shape, json.dumps(info[shape], ensure_ascii=False)[:320]))
    RV.save_result("full_review", "review", {"ok": not errs, "errs": errs, "info": info})
    return {"ok": not errs, "errs": errs, "info": info}


def _extract_full_output(got, rec):
    """从 full 模块返回值里提取最终 pass13 输出 (ndarray)."""
    ref = np.asarray(rec["res"][13])
    if isinstance(got, np.ndarray):
        return got if got.shape == ref.shape else None
    if isinstance(got, (bytes, bytearray)):
        if len(got) >= ref.nbytes:
            return np.frombuffer(bytes(got[:ref.nbytes]), dtype=ref.dtype).reshape(ref.shape)
    if isinstance(got, dict):
        for key in ("y", "out", "output", "final", "p13", "pass13", "13", "result"):
            if key in got:
                r = _extract_full_output(got[key], rec)
                if r is not None:
                    return r
        # 常见: dict(passes={...}, outputs={...})
        for key in ("outputs", "passes", "env"):
            if key in got and isinstance(got[key], dict):
                sub = {str(k): v for k, v in got[key].items()}
                for k in ("13", "p13", "pass13", "pass_13"):
                    if k in sub:
                        r = _extract_full_output(sub[k], rec)
                        if r is not None:
                            return r
    if isinstance(got, (list, tuple)):
        for v in got:
            r = _extract_full_output(v, rec)
            if r is not None:
                return r
    return None


def perf_report(verbose=True):
    """汇总 device/本地结果 -> 1080p 外推与瓶颈."""
    import glob
    files = sorted(glob.glob(os.path.join(RV.RESULT_DIR, "results_*.json")))
    data = {}
    skipped = []
    for f in files:
        name = os.path.basename(f)[len("results_"):-len(".json")]
        try:
            data[name] = json.load(open(f))
        except Exception as e:
            msg = "%s: %s" % (os.path.basename(f), repr(e)[:200])
            skipped.append(msg)
            print("[perf-report] SKIP unreadable %s" % msg)
            continue
    table = {}
    for shape in ("64x40", "320x240", "480x360"):
        for key, val in data.get(shape, {}).items():
            if not key.startswith("device_seed"):
                continue
            w, h, _ = RV.parse_shape(shape)
            for pk, pr in val.get("passes", {}).items():
                ms = pr.get("device_ms")
                if ms is not None:
                    table.setdefault(pk, {})[shape] = {
                        "ms": ms, "nodes": pr.get("nodes"),
                        "chunks": pr.get("n_chunks"),
                        "area_mp": w * h / 1e6}
    report = {"device_timings": table}
    if skipped:
        report["skipped_files"] = skipped
    # 1080p 外推: 按面积比缩放
    if table:
        for base_shape in ("480x360", "320x240"):
            w0, h0, _ = RV.parse_shape(base_shape)
            if not all(base_shape in table.get("p%02d" % i, {}) for i in range(14)):
                continue
            ratio = (1920 * 1080) / (w0 * h0)
            ext = {}
            for i in range(14):
                pk = "p%02d" % i
                ext[pk] = round(table[pk][base_shape]["ms"] * ratio, 1)
            total = round(sum(ext.values()), 1)
            srt = sorted(ext.items(), key=lambda kv: -kv[1])
            report["extrapolate_1080p_from_%s" % base_shape] = {
                "ratio": ratio, "per_pass_ms": ext, "total_ms": total,
                "bottleneck_top5": srt[:5]}
            break
    if verbose:
        print(json.dumps(report, indent=1, ensure_ascii=False))
    RV.save_result("perf", "report", report)
    return report


def _selftest(verbose=True):
    """快速自测: 64x40 全链 + 320x240 全链 + 约束(小/中 shape)."""
    t0 = time.time()
    errs = []
    for shape in ("64x40", "320x240"):
        _, cons, e = test_constraints(shape, verbose=verbose)
        errs += ["%s %s" % (shape, x) for x in e]
        _, out, e = test_chain(shape, verbose=verbose)
        errs += ["%s %s" % (shape, x) for x in e]
    print("[selftest] %s (%.1fs) errs=%d %s" %
          ("PASS" if not errs else "FAIL", time.time() - t0, len(errs), errs[:5]))
    return not errs


def _selftest_large(verbose=True):
    """480x360 全链自测 (含 p6 列分块兜底)."""
    t0 = time.time()
    errs = []
    _, cons, e = test_constraints("480x360", verbose=verbose)
    errs += ["480x360 " + x for x in e]
    _, out, e = test_chain("480x360", verbose=verbose)
    errs += ["480x360 " + x for x in e]
    print("[selftest-large] %s (%.1fs) errs=%d %s" %
          ("PASS" if not errs else "FAIL", time.time() - t0, len(errs), errs[:5]))
    return not errs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--shapes", default=",".join(DEFAULT_SHAPES))
    ap.add_argument("--seed", type=int, default=None,
                    help="override seed for --local/--constraints")
    ap.add_argument("--local", action="store_true", help="逐 pass inline 链 local")
    ap.add_argument("--constraints", action="store_true",
                    help="仅约束/分块分析 (默认与 --local 同做)")
    ap.add_argument("--verify", action="store_true", help="设备真机逐 pass 验证")
    ap.add_argument("--verify-passes", default="all")
    ap.add_argument("--full-review", action="store_true")
    ap.add_argument("--perf", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--selftest-large", action="store_true")
    ap.add_argument("--extra-seed", action="store_true",
                    help="额外 seed=1 复跑 --local 的 shapes")
    ap.add_argument("--skip-large", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return 0 if _selftest() else 1
    if a.selftest_large:
        return 0 if _selftest_large() else 1
    shapes = [s.strip() for s in a.shapes.split(",") if s.strip()]
    if a.full_review:
        r = test_full_review(shapes)
        if r["ok"] is None:
            return 2
        return 0 if r["ok"] else 1
    if a.perf:
        perf_report()
        return 0
    errs = []
    if not (a.constraints or a.local or a.verify or a.extra_seed):
        a.constraints = True
        a.local = True
    for shape in shapes:
        if a.constraints:
            _, _, e = test_constraints(shape, seed=a.seed)
            errs += ["%s %s" % (shape, x) for x in e]
        if a.local:
            _, _, e = test_chain(shape, seed=a.seed)
            errs += ["%s %s" % (shape, x) for x in e]
        if a.extra_seed:
            _, _, e = test_extra_seed(shape, seed=1)
            errs += ["%s seed1 %s" % (shape, x) for x in e]
        if a.verify and not a.skip_large:
            passes = (RV.ALL_PASSES if a.verify_passes == "all" else
                      tuple(int(v) for v in a.verify_passes.split(",")))
            r = test_device(shape, seed=a.seed, passes=passes)
            errs += ["%s %s" % (shape, x) for x in r.get("errs", [])]
    if errs:
        print("FAIL (%d):" % len(errs))
        for e in errs:
            print("  -", e)
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
