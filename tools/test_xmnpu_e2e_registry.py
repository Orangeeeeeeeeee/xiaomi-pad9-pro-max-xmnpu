#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""自包含的 23 模型 e2e 注册表一致性测试（无设备、无需 models/ 大文件资产）。

CI 干净 clone 只有已入库的 models/models.json（23 模型清单）与 tools/ 源码，
没有 prepared/ONNX/golden 资产；完整 test_xmnpu_e2e_model.py 中依赖这些资产的
用例无法在干净 clone 运行。本测试只做不依赖资产的契约检查：

* models/models.json（23 模型）与 xmnpu_e2e_model 注册表顺序/ID/suite 对齐；
* 默认 M1 5 个（TARGET_MODELS）与 extended 18 个（EXTENDED_MODELS）划分；
* P4 新增 5 个非 CNN 模型位于 manifest 末尾，suite=extended、host registry
  声明 f16 atol=rtol=0.02、strict_ulp 未通过，且不进入 v1 的 15/18 device 矩阵；
* `--list-models` 离线输出 23 条 JSON；
 * `e2e_summary` / 各模型 `e2e` 与 23 模型证据快照一致（22 pass + tinyyolov3 历史
   local fail），并保留 2026-12-22 的 18 模型历史快照；
 * 计数口径（2026-12-26 Round92）：真实模型真机通过 = 15 f16 + 2 int8 = 17；
   5 个合成非 CNN 单列（独立设备门禁）不计入 17；`device_pass_counts` 与
   `e2e_summary.real_model_device_pass`/`synthetic_noncnn_device_pass` 一致；
 * int8 与非 CNN 的 e2e report/evidence/device_result 均为
  `models/reports/` 下的已入库 JSON，存在、可解析且 sha256/字段与快照一致。

运行：tools/mlvenv/bin/python tools/test_xmnpu_e2e_registry.py
"""
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import xmnpu_e2e_model as E  # noqa: E402

PASSED = []
FAILED = []
MANIFEST = os.path.join(ROOT, "models", "models.json")


def check(cond, msg=""):
    if not cond:
        raise AssertionError(msg or "check failed")


def test(fn):
    PASSED.append(fn)
    return fn


@test
def test_manifest_and_registry_align():
    with open(MANIFEST, encoding="utf-8") as fh:
        manifest = json.load(fh)
    ids = list(manifest["models"].keys())
    check(len(ids) == 23, len(ids))
    check(manifest.get("model_count") == 23, manifest.get("model_count"))
    check(ids == E.ALL_MODELS, (ids, E.ALL_MODELS))
    check(ids == list(E.MODEL_SPECS.keys()), "MODEL_SPECS order differs from manifest")
    rows = E.registry_rows()
    check([r["id"] for r in rows] == ids, "registry_rows order differs from manifest")
    for mid, row in zip(ids, rows):
        spec = E.MODEL_SPECS[mid]
        check(row["suite"] == spec["suite"], (mid, row["suite"], spec["suite"]))
        check(row["model_path"] == spec["model_path"], mid)
        check(row["golden_path"] == spec["golden_path"], mid)
        io_keys = ("name", "shape", "dtype", "layout")
        for kind in ("inputs", "outputs"):
            got = [{k: x.get(k) for k in io_keys} for x in row[kind]]
            want = [{k: x.get(k) for k in io_keys} for x in spec[kind]]
            check(got == want, (mid, kind, got, want))
    suites = {}
    for row in rows:
        suites[row["suite"]] = suites.get(row["suite"], 0) + 1
    check(suites == {"M1": 5, "extended": 18}, suites)
    m1 = [r["id"] for r in rows if r["suite"] == "M1"]
    ext = [r["id"] for r in rows if r["suite"] == "extended"]
    check(len(E.TARGET_MODELS) == 5 and sorted(E.TARGET_MODELS) == sorted(m1),
          (E.TARGET_MODELS, m1))
    check(len(E.EXTENDED_MODELS) == 18 and sorted(E.EXTENDED_MODELS) == sorted(ext),
          (len(E.EXTENDED_MODELS), ext))


@test
def test_p4_noncnn_registry_declaration():
    check(E.P4_NONCNN_MODELS == [
        "mlp_tabular", "attn_pool", "wide_deep_rec",
        "seq_tagging_mlp", "embedding_lookup",
    ], E.P4_NONCNN_MODELS)
    check(E.ALL_MODELS[-5:] == E.P4_NONCNN_MODELS, E.ALL_MODELS[-5:])
    check(len(E.P4_NONCNN_ULP_DIAGNOSTIC) == 5, E.P4_NONCNN_ULP_DIAGNOSTIC)
    for mid in E.P4_NONCNN_MODELS:
        spec = E.MODEL_SPECS[mid]
        check(spec["suite"] == "extended", (mid, spec["suite"]))
        check(mid not in E.TARGET_MODELS and mid in E.EXTENDED_MODELS, mid)
        check(spec["model_path"] == "models/prepared/%s.onnx" % mid, mid)
        check(spec["golden_path"] == "models/golden/%s.npz" % mid, mid)
        tol = spec["tolerance"]
        check(tol.get("precision") == "f16", (mid, tol.get("precision")))
        check(tol.get("gate") == "atol_rtol", (mid, tol.get("gate")))
        check(tol.get("basis") == "atol_rtol", (mid, tol.get("basis")))
        check(tol.get("atol") == 0.02 and tol.get("rtol") == 0.02, (mid, tol))
        check(tol.get("declared") is True and tol.get("provisional") is False, (mid, tol))
        check(tol.get("strict_ulp_required") is False, (mid, tol))
        check(tol.get("quantized") is False, (mid, tol))
        ev = tol.get("evidence") or {}
        check(ev.get("strict_ulp_passed") is False, (mid, ev))
        check(ev.get("max_ulp_diagnostic") == E.P4_NONCNN_ULP_DIAGNOSTIC[mid], (mid, ev))
        check("5/5" in str(ev.get("device_default_gate", "")), (mid, ev))
        check("separate" in str(ev.get("device_default_gate", "")).lower(), (mid, ev))
        check("not the original 18" in str(ev.get("device_default_gate", "")).lower(),
              (mid, ev))


@test
def test_list_models_cli_is_asset_free_and_ordered():
    proc = subprocess.run(
        [sys.executable, os.path.join(HERE, "xmnpu_e2e_model.py"), "--list-models"],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        timeout=60,
    )
    check(proc.returncode == 0, proc.stderr[-500:])
    rows = json.loads(proc.stdout)
    check(isinstance(rows, list) and len(rows) == 23, type(rows))
    check([r["id"] for r in rows] == E.ALL_MODELS, "list-models order mismatch")
    suites = {}
    for row in rows:
        suites[row["suite"]] = suites.get(row["suite"], 0) + 1
    check(suites == {"M1": 5, "extended": 18}, suites)
    check([r["id"] for r in rows[-5:]] == E.P4_NONCNN_MODELS, rows[-5:])


@test
def test_e2e_summary_metadata_matches_registry():
    with open(MANIFEST, encoding="utf-8") as fh:
        manifest = json.load(fh)
    models = manifest["models"]
    ids = list(models.keys())
    summary = manifest["e2e_summary"]
    check(summary.get("model_count") == 23, summary.get("model_count"))
    check(str(summary.get("updated_at", "")).startswith("2026-12-25"), summary.get("updated_at"))
    check("final E2E truth" in str(summary.get("authority", "")), summary.get("authority"))
    check("does NOT assert v1.0 gates complete" in str(summary.get("next_gate", "")),
          summary.get("next_gate"))
    check(summary.get("status_counts") == {
        "device_pass": 22, "local_fail": 1, "blocked": 0, "pending": 0,
    }, summary.get("status_counts"))
    device_pass = sorted(x for x in ids if x != "tinyyolov3")
    check(sorted(summary.get("device_pass_models", [])) == device_pass,
          summary.get("device_pass_models"))
    check(summary.get("local_fail_models") == ["tinyyolov3"], summary.get("local_fail_models"))
    hist = manifest.get("e2e_summary_history_20261222")
    check(isinstance(hist, dict) and hist.get("model_count") == 18,
          (type(hist), (hist or {}).get("model_count")))
    for mid in ids:
        e2e = models[mid].get("e2e")
        check(isinstance(e2e, dict), (mid, "missing e2e"))
        want = "pass" if mid in device_pass else "fail"
        check(e2e.get("status") == want, (mid, e2e.get("status"), want))
        check(e2e.get("ok") is (want == "pass"), (mid, e2e.get("ok")))
        if mid in ("mobilenetv2_int8", "shufflenetv2_int8"):
            check(e2e.get("mode") == "device" and e2e.get("device_pass") is True, mid)
            check(e2e.get("precision") == "exact", (mid, e2e.get("precision")))
            check(e2e.get("tolerance", {}).get("basis") == "bitwise_exact", mid)
            check(e2e.get("device_compare_match") is True, (mid, "compare"))
            check(e2e.get("device_max_abs") == 0.0 and e2e.get("device_fail_count") == 0, mid)
            check(e2e.get("device_attempts") == 1 and e2e.get("device_retry") is False, mid)
            check(e2e.get("device_guard", {}).get("ok") is True, (mid, e2e.get("device_guard")))
            check(e2e.get("device_guard", {}).get("errors") == 0, (mid, e2e.get("device_guard")))
            check(e2e.get("health_boot_id_unchanged") is True, mid)
            check(e2e.get("device_output_sha256")
                  == e2e.get("expected_output_sha256") and bool(e2e.get("expected_output_sha256")),
                  (mid, "output sha"))
            check(isinstance(e2e.get("plan_sha256"), str) and len(e2e["plan_sha256"]) == 64, mid)
            check(isinstance(e2e.get("plan_bytes"), int) and e2e["plan_bytes"] > 0, mid)
            check(isinstance(models[mid].get("e2e_history_20261222"), dict), mid)
        if mid in E.P4_NONCNN_MODELS:
            check(e2e.get("mode") == "device" and e2e.get("device_pass") is True, mid)
            check(e2e.get("suite") == "extended" and e2e.get("precision") == "f16", (mid, e2e))
            tol = e2e.get("tolerance", {})
            check(tol.get("basis") == "atol_rtol" and tol.get("gate") == "atol_rtol", (mid, tol))
            check(tol.get("atol") == 0.02 and tol.get("rtol") == 0.02, (mid, tol))
            check(tol.get("strict_ulp_required") is False, (mid, tol))
            check(e2e.get("report") == "models/reports/p4_noncnn_matrix.json", (mid, e2e.get("report")))
            check(e2e.get("device_fail_count") == 0, (mid, e2e.get("device_fail_count")))
            check(isinstance(e2e.get("plan_sha256"), str) and len(e2e["plan_sha256"]) == 64, mid)
            check(isinstance(e2e.get("plan_bytes"), int) and e2e["plan_bytes"] > 0, mid)
    p4 = summary.get("p4_noncnn", {})
    check(p4.get("models") == E.P4_NONCNN_MODELS, p4.get("models"))
    check(p4.get("host_compile_interpret_pass") == 5 and p4.get("device_pass") == 5, p4)
    check(sorted(p4.get("device_results", {}).keys()) == sorted(E.P4_NONCNN_MODELS),
          p4.get("device_results"))
    int8 = summary.get("p1d_int8_whole_graph", {})
    check(isinstance(int8, dict) and int8, "missing p1d_int8_whole_graph")
    check("mobilenetv2_int8" in str(int8) and "shufflenetv2_int8" in str(int8),
          sorted(int8.keys()))
    counts = manifest.get("device_pass_counts", {})
    check(counts.get("registry_model_count") == 23 and counts.get("total_device_pass") == 22, counts)
    check(counts.get("real_model_device_pass") == 17
          and counts.get("real_f16_v1_targets") == 15
          and counts.get("real_int8_whole_graph") == 2, counts)
    check(counts.get("synthetic_noncnn_separate_gate") == 5
          and counts.get("non_goal_local_fail") == 1, counts)
    check(counts.get("real_model_device_pass")
          == counts.get("real_f16_v1_targets", 0) + counts.get("real_int8_whole_graph", 0), counts)
    breakdown = summary.get("status_breakdown", {})
    check(breakdown == {
        "f16_v1_targets_device_pass": 15, "int8_whole_graph_device_pass": 2,
        "p4_noncnn_device_gate_pass": 5, "non_goal_diagnostic_local_fail": 1,
    }, breakdown)
    real = summary.get("real_model_device_pass", {})
    synth = summary.get("synthetic_noncnn_device_pass", {})
    check(real.get("count") == 17 and real.get("f16_v1_targets") == 15
          and real.get("int8_whole_graph") == 2, real)
    check(synth.get("count") == 5, synth)
    check(counts.get("real_model_device_pass") == real.get("count"), (counts, real))
    check(counts.get("synthetic_noncnn_separate_gate") == synth.get("count"), (counts, synth))
    check(str(summary.get("clarified_at", "")).startswith("2026-12-26"), summary.get("clarified_at"))
    note = str(manifest.get("non_v1_diagnostic_note", ""))
    check("NOT counted" in note and "15 f16 + 2 int8 = 17" in note, note)
    check("NOT counted in 17" in str(summary.get("note", "")), summary.get("note"))
    non_v1_note = str(summary.get("report_consistency", {}).get("non_v1_report_note", ""))
    check("counted as real-model device pass" in non_v1_note, non_v1_note)


@test
def test_e2e_evidence_files_are_tracked_and_consistent():
    with open(MANIFEST, encoding="utf-8") as fh:
        manifest = json.load(fh)
    models = manifest["models"]
    summary = manifest["e2e_summary"]

    def load(rel):
        check(isinstance(rel, str) and rel.startswith("models/reports/"), rel)
        path = os.path.join(ROOT, rel)
        check(os.path.isfile(path), rel)
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    def sha(rel):
        check(isinstance(rel, str) and rel.startswith("models/reports/"), rel)
        path = os.path.join(ROOT, rel)
        check(os.path.isfile(path), rel)
        with open(path, "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()

    tracking = summary.get("evidence_tracking") or {}
    check(tracking.get("dir") == "models/reports/e2e_evidence_20261223", tracking)

    int8_ids = ("mobilenetv2_int8", "shufflenetv2_int8")
    for mid in int8_ids:
        e2e = models[mid]["e2e"]
        result = load(e2e["report"])
        check(result.get("ok") is True, (mid, "result ok"))
        check(result.get("plan_sha") == e2e.get("plan_sha256"), (mid, "plan sha"))
        check(result.get("attempts") == 1 and result.get("retry") is False, (mid, "attempts"))
        compare = result.get("compare") or {}
        check(compare.get("match") is True and compare.get("max_abs") == 0.0, (mid, compare))
        check(e2e.get("report_sha256") == sha(e2e["report"]), (mid, "report sha"))
        check(str(e2e.get("report_source", "")).startswith("artifacts/"), (mid, "source"))
        ev = summary["p1d_int8_whole_graph"]["evidence"][mid]
        check(ev.get("evidence_result") == e2e["report"], (mid, "summary evidence result"))
        check(ev.get("evidence_result_sha256") == sha(ev["evidence_result"]), (mid, "summary sha"))
        check(str(ev.get("evidence_plan", "")).startswith("artifacts/"), (mid, "plan remains artifacts"))

    p4 = summary["p4_noncnn"]
    host_summary = load(p4["evidence"])
    check(p4.get("evidence_sha256") == sha(p4["evidence"]), "noncnn summary sha")
    check(str(p4.get("evidence_source", "")).startswith("artifacts/"), "noncnn summary source")
    for mid in E.P4_NONCNN_MODELS:
        e2e = models[mid]["e2e"]
        ev = load(e2e["evidence"])
        dr = load(e2e["device_result"])
        check((ev.get("model") or {}).get("id") == mid, (mid, "evidence model"))
        check(dr.get("ok") is True and dr.get("ran") is True and dr.get("model") == mid, mid)
        check(dr.get("plan_sha256") == e2e.get("plan_sha256"), (mid, "device plan sha"))
        compare = (dr.get("run") or {}).get("compare") or {}
        check(compare.get("pass") is True and compare.get("fail_count") == 0, (mid, compare))
        check(host_summary["models"][mid]["plan_sha256"] == e2e.get("plan_sha256"), (mid, "summary plan sha"))
        check(e2e.get("evidence_sha256") == sha(e2e["evidence"]), (mid, "evidence sha"))
        check(e2e.get("device_result_sha256") == sha(e2e["device_result"]), (mid, "device sha"))
        check(p4["device_results"][mid] == e2e["device_result"], (mid, "summary device path"))
        check(p4["device_result_sha256"][mid] == sha(p4["device_results"][mid]), (mid, "summary device sha"))

    for mid, model in models.items():
        e2e = model.get("e2e") or {}
        for key in ("report", "evidence", "device_result"):
            val = e2e.get(key)
            if val is not None:
                check(str(val).startswith("models/reports/"), (mid, key, val))
                check(os.path.isfile(os.path.join(ROOT, val)), (mid, key, val))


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
    print("test_xmnpu_e2e_registry: %d/%d passed" % (len(PASSED) - len(FAILED), len(PASSED)))
    if FAILED:
        for name, err in FAILED:
            print("  FAILED %s: %s" % (name, err))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
