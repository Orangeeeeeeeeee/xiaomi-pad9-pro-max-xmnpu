#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""xmnpu_p4_evidence.py 的自包含测试（无设备、无网络、只读真实仓库）。

覆盖：
  * 小型合成 JSON fixtures：正常计数、历史 dry_run/fail 冲突、缺失字段/缺失证据文件、
    不同 run/模型集合的可比性判定、JSON/Markdown 输出稳定；
  * 真实仓库数据 smoke（只读）：计数 17=15 f16+2 int8、合成 5、非目标 1，
    历史标记、可比性、缺口、缺失文件为空、models.json 哈希不变（证明只读）；
  * py_compile 两个文件。

运行：tools/mlvenv/bin/python tools/test_xmnpu_p4_evidence.py
"""
import hashlib
import json
import os
import py_compile
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import xmnpu_p4_evidence as P  # noqa: E402

PASSED = []
FAILED = []
TMP_BASE = os.environ.get("TMPDIR") or tempfile.gettempdir()


def check(cond, msg=""):
    if not cond:
        raise AssertionError(msg or "check failed")


def test(fn):
    PASSED.append(fn)
    return fn


# ---------------------------------------------------------------------------
# fixture 构造
# ---------------------------------------------------------------------------

def _w(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1)
        fh.write("\n")


def build_fixture(repo):
    """构造最小合成仓库：6 模型（f16 pass / int8 pass / 非CNN pass / local fail /
    无 e2e 字段 / 引用缺失证据文件），3 个 bench 快照，ORT CPU 基线。"""
    rep = os.path.join(repo, "models", "reports")
    tol_f16 = {"basis": "atol_rtol", "gate": "atol_rtol", "atol": 0.02, "rtol": 0.02,
               "strict_ulp_required": False}
    tol_exact = {"basis": "bitwise_exact", "gate": "bitwise_exact", "atol": 0.0, "rtol": 0.0,
                 "strict_ulp_required": False}
    models = {
        "a": {  # 真实 f16，device pass
            "suite": "M1",
            "e2e": {"authority": "final_e2e_report", "report": "models/reports/m1_a.json",
                    "mode": "device", "status": "pass", "ok": True, "precision": "f16",
                    "device_max_abs": 0.01, "device_max_ulp": 2.0, "device_fail_count": 0,
                    "tolerance": tol_f16},
            "tolerance": tol_f16,
        },
        "b_int8": {  # 真实 int8，当前逐位一致；带 dry_run/fail 历史快照
            "suite": "extended",
            "e2e": {"authority": "final_e2e_evidence", "report": "models/reports/int8_b_result.json",
                    "mode": "device", "status": "pass", "ok": True, "precision": "exact",
                    "device_max_abs": 0.0, "device_max_ulp": None, "device_fail_count": 0,
                    "tolerance": tol_exact},
            "e2e_report": "models/reports/m1_b_int8.json",
            "e2e_history_20261222": {"mode": "local", "status": "fail", "precision": "f32"},
            "tolerance": tol_exact,
        },
        "c": {  # 合成非 CNN，独立门禁 pass
            "suite": None,
            "e2e": {"authority": "p4_noncnn_device_evidence",
                    "report": "models/reports/p4_noncnn_matrix.json",
                    "evidence": "models/reports/p4_c_evidence.json",
                    "device_result": "models/reports/p4_c_device_result.json",
                    "mode": "device", "status": "pass", "ok": True, "precision": "f16",
                    "device_max_abs": 0.001, "device_max_ulp": 1.0, "device_fail_count": 0,
                    "tolerance": dict(tol_f16, atol=0.02, rtol=0.02)},
        },
        "d": {  # v1 非目标 local fail
            "suite": "extended",
            "e2e": {"authority": "final_e2e_report", "report": "models/reports/m1_d.json",
                    "mode": "local", "status": "fail", "ok": False, "precision": "f16",
                    "device_max_abs": None, "device_max_ulp": None, "device_fail_count": None,
                    "tolerance": tol_f16},
        },
        "e": {},  # 缺失字段：无 e2e -> unclassified
        "f": {  # 引用不存在的证据文件 -> missing_files
            "suite": "M1",
            "e2e": {"authority": "final_e2e_report", "report": "models/reports/m1_f_missing.json",
                    "mode": "device", "status": "pass", "ok": True, "precision": "f16",
                    "device_max_abs": 0.02, "device_max_ulp": 3.0, "device_fail_count": 0,
                    "tolerance": tol_f16},
        },
    }
    manifest = {
        "generated_at": "2026-12-20T00:00:00Z",
        "e2e_updated_at": "2026-12-20T00:00:00Z",
        "device_pass_counts": {
            "as_of": "2026-12-20", "registry_model_count": 6, "total_device_pass": 4,
            "real_model_device_pass": 3, "real_f16_v1_targets": 2, "real_int8_whole_graph": 1,
            "synthetic_noncnn_separate_gate": 1, "non_goal_local_fail": 1, "note": "fixture",
        },
        "e2e_summary": {
            "status_counts": {"device_pass": 4, "local_fail": 1, "blocked": 0, "pending": 0},
            "v1_f16_targets": {"target_count": 2, "device_pass_count": 2, "all_pass": True},
        },
        "models": models,
    }
    _w(os.path.join(repo, "models", "models.json"), manifest)
    # f16 证据
    _w(os.path.join(rep, "m1_a.json"),
        {"id": "a", "mode": "device", "status": "pass", "ok": True,
         "checks": {"device": {"max_abs": 0.01, "max_ulp": 2.0, "fail_count": 0, "ok": True}}})
    _w(os.path.join(rep, "m1_d.json"), {"id": "d", "mode": "local", "status": "fail", "ok": False})
    # int8 历史 + 当前证据
    _w(os.path.join(rep, "m1_b_int8.json"),
        {"id": "b_int8", "mode": "dry_run", "status": "fail", "ok": False,
         "generated_at": "2026-12-21T03:00:00Z"})
    _w(os.path.join(rep, "m1_b_int8_history_local_fail_ort_golden_0708.json"),
        {"id": "b_int8", "mode": "local", "status": "fail", "ok": False,
         "generated_at": "2026-12-20T09:00:00Z"})
    _w(os.path.join(rep, "int8_b_result.json"),
        {"ok": True, "timestamp": "20261223_120000",
         "compare": {"match": True, "max_abs": 0.0, "diff_count": 0}})
    # 非 CNN 证据
    _w(os.path.join(rep, "p4_noncnn_matrix.json"), {"schema": "xmnpu.p4.noncnn_matrix.v1",
                                                    "models": {"c": {"id": "c"}}})
    _w(os.path.join(rep, "p4_c_evidence.json"),
        {"schema": "xmnpu.p4.noncnn.evidence.v1", "interpret": {"max_abs": 0.001, "max_ulp": 1.0, "ok": True}})
    _w(os.path.join(rep, "p4_c_device_result.json"),
        {"ok": True, "run": {"compare": {"max_abs": 0.001, "fail_count": 0}}})
    # bench 快照：x 与 y 完全同源（可比）；z 不同时间/模型集合/来源（不可比）
    def bench(gen, ids, rdir, path):
        _w(os.path.join(rep, path), {
            "schema": "xmnpu.p4_bench.v1", "tool": "xmnpu_bench", "version": "1.0",
            "generated_at": gen, "kind": "offline_aggregate_of_existing_device_reports",
            "device_access": False, "reports_dir": rdir,
            "models": [{"id": i, "ok": True, "status": "pass"} for i in ids],
            "summary": {"models_requested": ids, "models_loaded": len(ids), "models_ok": len(ids),
                        "status_counts": {"device_pass": len(ids)},
                        "stats": {"plan_bytes": {"count": len(ids), "sum": 100 * len(ids),
                                                 "median": 100, "max": 100},
                                  "graph_core_ms": {"count": len(ids), "sum": 5.0 * len(ids),
                                                   "median": 5.0, "max": 5.0}}},
        })
    bench("2026-12-20T01:00:00Z", ["a", "b_int8"], "/tmp/r1", "p4_bench_x.json")
    bench("2026-12-20T01:00:00Z", ["a", "b_int8"], "/tmp/r1", "p4_bench_y.json")
    bench("2026-12-21T02:00:00Z", ["a"], "/tmp/r2", "p4_bench_z.json")
    # ORT CPU 基线（无 GPU）
    _w(os.path.join(rep, "ort_cpu_baseline.json"), {
        "schema": "xmnpu.ort_cpu_baseline.v1", "generated_at": "2026-12-20T05:00:00Z",
        "run_mode": "host_onnxruntime_cpu_baseline",
        "ort": {"version": "1.32.0", "execution_provider": "CPUExecutionProvider",
                "providers_used": ["CPUExecutionProvider"],
                "available_providers": ["CPUExecutionProvider"]},
        "selected_models": ["a", "b_int8"], "limits": ["fixture"],
    })
    return repo


def make_fixture_repo():
    d = tempfile.mkdtemp(prefix="p4_evidence_fixture_", dir=TMP_BASE)
    return build_fixture(d)


# ---------------------------------------------------------------------------
# 测试
# ---------------------------------------------------------------------------

@test
def test_fixture_normal_counts():
    repo = make_fixture_repo()
    try:
        r = P.analyze(repo, generated_at="2026-12-26T00:00:00Z", as_of="fixture0")
        c = r["counts"]
        check(c["consistent_with_declared"], c["mismatches"])
        rec = c["recomputed"]
        check(rec["registry_model_count"] == 6, rec)
        check(rec["real_f16_device_pass"] == 2, rec)       # a, f
        check(rec["real_int8_device_pass"] == 1, rec)      # b_int8
        check(rec["real_model_device_pass"] == 3, rec)
        check(rec["synthetic_noncnn_device_pass"] == 1, rec)  # c
        check(rec["local_fail_non_goal"] == 1, rec)        # d
        check(rec["total_device_pass"] == 4, rec)          # a+b+c+f
        check(rec["unclassified"] == 1, rec)               # e
        by_id = {row["id"]: row for row in r["models"]}
        check(by_id["a"]["class"] == P.CLASS_REAL_F16, by_id["a"]["class"])
        check(by_id["b_int8"]["class"] == P.CLASS_REAL_INT8, by_id["b_int8"]["class"])
        check(by_id["c"]["class"] == P.CLASS_SYNTHETIC_NONCNN, by_id["c"]["class"])
        check(by_id["d"]["class"] == P.CLASS_LOCAL_FAIL, by_id["d"]["class"])
        check(by_id["e"]["class"] == P.CLASS_UNCLASSIFIED, by_id["e"]["class"])
        check(by_id["a"]["has_max_ulp"] is True, by_id["a"])
        check(by_id["b_int8"]["has_max_ulp"] is False, by_id["b_int8"])
        check(by_id["a"]["max_abs"] == 0.01, by_id["a"])
        check(by_id["b_int8"]["diff_count"] == 0, by_id["b_int8"])  # 来自证据文件 compare
    finally:
        shutil.rmtree(repo, ignore_errors=True)


@test
def test_fixture_history_dry_run_conflict():
    repo = make_fixture_repo()
    try:
        r = P.analyze(repo, generated_at="2026-12-26T00:00:00Z", as_of="fixture0")
        flags = {h["id"]: h for h in r["history_flags"]}
        check("b_int8" in flags, list(flags))
        h = flags["b_int8"]
        check(h["flag"] == "historical_fail_superseded_by_bitwise_exact", h["flag"])
        # 历史快照：dry_run fail 文件 + history 文件 + models.json e2e_history
        srcs = {(s["source"], s["mode"], s["status"]) for s in h["historical_snapshots"]}
        check(("e2e_report_file", "dry_run", "fail") in srcs, srcs)
        check(("report_file", "local", "fail") in srcs, srcs)
        check(("models_json_history", "local", "fail") in srcs, srcs)
        cur = h["current_evidence"]
        check(cur["exists"] is True, cur)
        check(cur["compare"]["max_abs"] == 0.0 and cur["compare"]["diff_count"] == 0, cur)
        # 非 int8 模型不产生历史标记
        check(all(h2["id"] == "b_int8" for h2 in r["history_flags"]), r["history_flags"])
    finally:
        shutil.rmtree(repo, ignore_errors=True)


@test
def test_fixture_missing_fields_and_files():
    repo = make_fixture_repo()
    try:
        r = P.analyze(repo, generated_at="2026-12-26T00:00:00Z", as_of="fixture0")
        by_id = {row["id"]: row for row in r["models"]}
        # e：无 e2e -> unclassified，不编造任何值
        check(by_id["e"]["class"] == P.CLASS_UNCLASSIFIED, by_id["e"])
        check(by_id["e"]["status"] is None and by_id["e"]["max_abs"] is None, by_id["e"])
        check(by_id["e"]["device_pass"] is False, by_id["e"])
        # f：引用缺失证据文件 -> missing_files + evidence_check 标记
        check(by_id["f"]["evidence_check"]["status"] == "file_not_found", by_id["f"]["evidence_check"])
        paths = [m["path"] for m in r["missing_files"]]
        check(any("m1_f_missing.json" in p for p in paths), paths)
        # 缺口：strict ULP / A/B / ORT GPU / xnnl 均标记
        gap_ids = {g["id"] for g in r["gaps"]}
        check({"strict_ulp_coverage", "same_precision_device_ab", "ort_gpu_baseline", "xnnl_baseline"}
              <= gap_ids, gap_ids)
    finally:
        shutil.rmtree(repo, ignore_errors=True)


@test
def test_fixture_comparability():
    repo = make_fixture_repo()
    try:
        r = P.analyze(repo, generated_at="2026-12-26T00:00:00Z", as_of="fixture0")
        ver = {(os.path.basename(v["a"]), os.path.basename(v["b"])): v
               for v in r["performance_snapshots"]["comparability"]}
        xy = ver[("p4_bench_x.json", "p4_bench_y.json")]
        check(xy["comparable"] is True, xy)
        xz = ver[("p4_bench_x.json", "p4_bench_z.json")]
        check(xz["comparable"] is False, xz)
        joined = " ".join(xz["reasons"])
        check("generated_at differs" in joined, xz["reasons"])
        check("model set differs" in joined, xz["reasons"])
        check("source reports_dir differs" in joined, xz["reasons"])
        # provenance 字段齐全
        b = {os.path.basename(x["path"]): x for x in r["performance_snapshots"]["bench_snapshots"]}
        xb = b["p4_bench_x.json"]
        check(xb["generated_at"] == "2026-12-20T01:00:00Z", xb)
        check(xb["model_ids"] == ["a", "b_int8"], xb)
        check(xb["totals"]["plan_bytes"]["sum"] == 200, xb["totals"])
        check(xb["totals"]["graph_core_ms"]["sum"] == 10.0, xb["totals"])
    finally:
        shutil.rmtree(repo, ignore_errors=True)


@test
def test_output_stability_json_and_md():
    repo = make_fixture_repo()
    try:
        r1 = P.analyze(repo, generated_at="2026-12-26T00:00:00Z", as_of="fixture0")
        r2 = P.analyze(repo, generated_at="2026-12-26T00:00:00Z", as_of="fixture0")
        j1 = json.dumps(r1, ensure_ascii=False, indent=2, sort_keys=True)
        j2 = json.dumps(r2, ensure_ascii=False, indent=2, sort_keys=True)
        check(j1 == j2, "JSON 输出不稳定")
        m1 = P.render_markdown(r1)
        m2 = P.render_markdown(r2)
        check(m1 == m2, "Markdown 输出不稳定")
        check("## 1." in m1 and "## 2." in m1 and "## 5." in m1, "Markdown 缺少章节")
    finally:
        shutil.rmtree(repo, ignore_errors=True)


@test
def test_cli_writes_json_and_md():
    repo = make_fixture_repo()
    outdir = tempfile.mkdtemp(prefix="p4_evidence_cli_", dir=TMP_BASE)
    try:
        jp = os.path.join(outdir, "sub", "ev.json")
        mp = os.path.join(outdir, "sub", "ev.md")
        rc = subprocess.run(
            [sys.executable, os.path.join(HERE, "xmnpu_p4_evidence.py"),
             "--repo-root", repo, "--json", jp, "--md", mp,
             "--generated-at", "2026-12-26T00:00:00Z", "--as-of", "fixture0", "--quiet"],
            capture_output=True, text=True, timeout=120,
        )
        check(rc.returncode == 0, rc.stderr)
        check(os.path.exists(jp) and os.path.exists(mp), (jp, mp))
        with open(jp, encoding="utf-8") as fh:
            d = json.load(fh)
        check(d["schema"] == P.SCHEMA, d.get("schema"))
        check(d["counts"]["recomputed"]["real_model_device_pass"] == 3, d["counts"])
        with open(mp, encoding="utf-8") as fh:
            md = fh.read()
        check("P4 证据矩阵" in md and "fixture0" in md, md[:200])
        # 致命错误路径：repo root 无 models.json -> rc=2
        bad = tempfile.mkdtemp(prefix="p4_evidence_bad_", dir=TMP_BASE)
        try:
            rc2 = subprocess.run(
                [sys.executable, os.path.join(HERE, "xmnpu_p4_evidence.py"), "--repo-root", bad],
                capture_output=True, text=True, timeout=60,
            )
            check(rc2.returncode == 2, rc2.returncode)
        finally:
            shutil.rmtree(bad, ignore_errors=True)
    finally:
        shutil.rmtree(repo, ignore_errors=True)
        shutil.rmtree(outdir, ignore_errors=True)


@test
def test_real_repo_smoke_readonly():
    """真实仓库 smoke（只读）：计数/历史/可比性/缺口/缺失文件 + models.json 哈希不变。"""
    manifest_path = os.path.join(ROOT, "models", "models.json")
    with open(manifest_path, "rb") as fh:
        before = hashlib.sha256(fh.read()).hexdigest()
    r = P.analyze(ROOT, generated_at="2026-12-26T00:00:00Z", as_of="smoke")
    with open(manifest_path, "rb") as fh:
        after = hashlib.sha256(fh.read()).hexdigest()
    check(before == after, "models.json 被修改（违反只读）")
    c = r["counts"]
    rec = c["recomputed"]
    check(rec["registry_model_count"] == 23, rec)
    check(rec["real_f16_device_pass"] == 15, rec)
    check(rec["real_int8_device_pass"] == 2, rec)
    check(rec["real_model_device_pass"] == 17, rec)
    check(rec["synthetic_noncnn_device_pass"] == 5, rec)
    check(rec["local_fail_non_goal"] == 1, rec)
    check(rec["total_device_pass"] == 22, rec)
    check(c["consistent_with_declared"], c["mismatches"])
    # 历史标记：两个 int8 模型均为“历史 fail 被逐位一致证据取代”
    flags = {h["id"]: h for h in r["history_flags"]}
    check(set(flags) == {"mobilenetv2_int8", "shufflenetv2_int8"}, list(flags))
    for h in flags.values():
        check(h["flag"] == "historical_fail_superseded_by_bitwise_exact", h)
        check(h["current_evidence"]["compare"]["diff_count"] == 0, h)
        srcs = {(s["source"], s["mode"], s["status"]) for s in h["historical_snapshots"]}
        check(("e2e_report_file", "dry_run", "fail") in srcs, (h["id"], srcs))
    # 证据复核：全部 ok（无 mismatch/missing）
    bad = [row["id"] for row in r["models"]
           if row["evidence_check"].get("status") not in ("ok", "not_checked")]
    check(not bad, bad)
    check(r["missing_files"] == [], r["missing_files"])
    # 可比性：p4_bench(12-21) vs p4_device_bench(12-22) 不可直接比较
    ver = r["performance_snapshots"]["comparability"]
    check(len(ver) >= 1, ver)
    notcomp = [v for v in ver if not v["comparable"]]
    check(len(notcomp) >= 1, ver)
    joined = " ".join(notcomp[0]["reasons"])
    check("generated_at differs" in joined or "source reports_dir differs" in joined, notcomp[0])
    # 缺口
    gap_ids = {g["id"] for g in r["gaps"]}
    check({"strict_ulp_coverage", "same_precision_device_ab", "ort_gpu_baseline", "xnnl_baseline"}
          <= gap_ids, gap_ids)
    # Markdown 可渲染且含关键口径句
    md = P.render_markdown(r)
    check("不宣告任何新 PASS" in md, md[:300])
    check("bitwise_exact" in md, "markdown 缺少 int8 口径")


@test
def test_py_compile_ok():
    for f in (os.path.join(HERE, "xmnpu_p4_evidence.py"),
              os.path.join(HERE, "test_xmnpu_p4_evidence.py")):
        py_compile.compile(f, doraise=True)


def main():
    for i, fn in enumerate(PASSED, 1):
        try:
            fn()
            print("PASS %d/%d %s" % (i, len(PASSED), fn.__name__))
        except Exception as exc:  # noqa: BLE001
            import traceback
            print("FAIL %d/%d %s: %s" % (i, len(PASSED), fn.__name__, exc))
            traceback.print_exc()
            FAILED.append((fn.__name__, str(exc)))
    print("=" * 70)
    print("test_xmnpu_p4_evidence: %d/%d passed" % (len(PASSED) - len(FAILED), len(PASSED)))
    if FAILED:
        for name, err in FAILED:
            print("  FAILED %s: %s" % (name, err))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())