#!/usr/bin/env python3
"""P4 非 CNN / 异形状模型覆盖矩阵测试（无设备、无私有工具链）。

覆盖 5 个本地导出的非 CNN / 异形状模型：dry-run（`--analyze-only` 的 P1
lowering 干跑探测）、P1 compile（f16）、interpret（与 golden 对比）、以及
P0 诊断。至少 3 个模型必须能编译并解释一致；当前已知缺口（rank-3 输入、
Gather lowering）记录在矩阵里，不伪造通过。

用法：
  tools/mlvenv/bin/python tools/test_xmnpu_noncnn.py
  tools/mlvenv/bin/python tools/test_xmnpu_noncnn.py --quiet
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import xmnpu_compile as XC  # noqa: E402
import xmnpu_e2e_model as E  # noqa: E402
import xmnpu_model_lib as ML  # noqa: E402

MODELS = [
    "mlp_tabular",
    "attn_pool",
    "wide_deep_rec",
    "seq_tagging_mlp",
    "embedding_lookup",
]
# seq_tagging_mlp passes with P1 rank-3 [N,L,C] graph inputs
# (Flatten/Gemm/Reshape); embedding_lookup passes with P1 Gather runtime int64
# indices lowered by a u8 copy2d low-word -> int32 conversion into the stock
# gather node (see notes/xmnpu-p1-lowering-gaps.md).
EXPECTED_PASS = ["mlp_tabular", "attn_pool", "wide_deep_rec", "seq_tagging_mlp",
                 "embedding_lookup"]
EXPORTER = os.path.join(ROOT, "models", "export_noncnn_models.py")
MATRIX_PATH = os.path.join(ROOT, "models", "reports", "p4_noncnn_matrix.json")


class Checker:
    def __init__(self, quiet=False):
        self.passed = 0
        self.failed = 0
        self.quiet = quiet
        self.failures = []

    def check(self, name, cond, detail=""):
        if cond:
            self.passed += 1
            if not self.quiet:
                print("PASS  %s" % name)
        else:
            self.failed += 1
            self.failures.append((name, str(detail)))
            print("FAIL  %s  %s" % (name, detail))
        return bool(cond)


def _raw(mid):
    return os.path.join(ROOT, "models", "onnx", mid + ".onnx")


def ensure_assets():
    """确保原始 ONNX / prepared / golden 存在；缺失时按仓库机制重建。"""
    missing = [mid for mid in MODELS if not os.path.exists(_raw(mid))]
    if missing:
        subprocess.run([sys.executable, EXPORTER, "--only", ",".join(missing)],
                       check=True, cwd=ROOT)
    doc = ML.load_json(ML.MODELS_JSON_PATH, {"models": {}}) or {"models": {}}
    need_build = False
    for mid in MODELS:
        ent = (doc.get("models") or {}).get(mid)
        if not ent or not ent.get("prepared"):
            need_build = True
            break
        if not os.path.exists(os.path.join(ROOT, ent["prepared"]["path"])):
            need_build = True
            break
    if need_build:
        ML.build_models_json(only=MODELS, quiet=True)
    doc = ML.load_json(ML.MODELS_JSON_PATH, {"models": {}}) or {"models": {}}
    need_oracle = False
    for mid in MODELS:
        ent = (doc.get("models") or {}).get(mid)
        if (not ent or ent.get("status") != "oracle_ok"
                or not os.path.exists(ML.preferred_golden_path(mid))):
            need_oracle = True
            break
    if need_oracle:
        ML.run_oracle_for_models(only=MODELS, quiet=True, rebuild=False)


def _error_message(lo):
    return str((lo.get("error") or {}).get("message") or "")


def dry_run_and_compile(mid):
    raw = _raw(mid)
    row = {"id": mid, "onnx": os.path.relpath(raw, ROOT)}

    # 1) --analyze-only 干跑：导入/校验/P1 lowering 探测（不生成 plan）
    an_dir = tempfile.mkdtemp(prefix="xmnpu_p4_dry_%s_" % mid)
    try:
        an = XC.compile_model(raw, out_dir=an_dir, precision="f16", lowering="p1",
                              analyze_only=True)
        alo = an.report.get("lowering") or {}
        row["dry_run"] = {
            "status": an.status,
            "analysis_ok": True,
            "lowering_supported": bool(alo.get("supported")),
            "error": _error_message(alo),
            "unsupported_ops": alo.get("unsupported_ops") or [],
            "unsupported_nodes": alo.get("unsupported_nodes") or [],
            "diagnostics": [
                {"code": d.code, "severity": d.severity, "message": d.message}
                for d in an.diagnostics
            ],
        }
    except Exception as exc:  # noqa: BLE001
        row["dry_run"] = {"status": "exception", "analysis_ok": False,
                          "error": "%s: %s" % (type(exc).__name__, exc)}

    # 2) P1 compile（f16，默认 lowering=auto 等价 p1）
    c_dir = tempfile.mkdtemp(prefix="xmnpu_p4_compile_%s_" % mid)
    try:
        res = XC.compile_model(raw, out_dir=c_dir, precision="f16", lowering="p1")
        lo = res.report.get("lowering") or {}
        row["compile"] = {
            "status": res.status,
            "ok": res.status == "ok",
            "error": _error_message(lo),
            "unsupported_ops": lo.get("unsupported_ops") or [],
            "unsupported_nodes": lo.get("unsupported_nodes") or [],
            "legacy_ops": lo.get("legacy_ops") or [],
            "plan_bytes": int(lo.get("plan_bytes") or 0),
        }
    except Exception as exc:  # noqa: BLE001
        res = None
        row["compile"] = {"status": "exception", "ok": False,
                          "error": "%s: %s" % (type(exc).__name__, exc)}

    # 3) P0 诊断（仅用于缺口清单；P0 不是 v1.0 新模型的主路径）
    p0_dir = tempfile.mkdtemp(prefix="xmnpu_p4_p0_%s_" % mid)
    try:
        p0 = XC.compile_model(raw, out_dir=p0_dir, precision="f32", lowering="p0")
        p0lo = p0.report.get("lowering") or {}
        row["p0"] = {"status": p0.status, "error": _error_message(p0lo),
                     "unsupported_ops": p0lo.get("unsupported_ops") or []}
    except Exception as exc:  # noqa: BLE001
        row["p0"] = {"status": "exception", "error": "%s: %s" % (type(exc).__name__, exc)}

    # 4) interpret：仅当 P1 compile 成功
    if res is not None and res.status == "ok":
        try:
            golden = ML.load_golden_npz(ML.preferred_golden_path(mid))
            work = tempfile.mkdtemp(prefix="xmnpu_p4_interpret_%s_" % mid)
            parts = E.extract_compile_parts(res, raw, work)
            contract = E.build_io_contract(parts["io_layout"], golden["inputs"],
                                           golden["outputs"], precision="f16")
            binding = E.bind_io_buffers(contract, parts["compiled"], parts["legacy_ir"])
            rr = E.run_local(contract, golden["inputs"], golden["outputs"], binding,
                             parts["compiled"], parts["legacy_ir"], precision="f16",
                             model_id=mid)
            row["interpret"] = {
                "ran": bool(rr.get("ran")),
                "ok": bool(rr.get("ok")),
                "max_abs": None if rr.get("max_abs") is None else float(rr["max_abs"]),
                "max_ulp": None if rr.get("max_ulp") is None else float(rr["max_ulp"]),
                "tolerance": rr.get("tolerance"),
            }
        except Exception as exc:  # noqa: BLE001
            row["interpret"] = {"ran": False, "ok": False,
                                "error": "%s: %s" % (type(exc).__name__, exc)}
    else:
        row["interpret"] = {"ran": False, "ok": False,
                            "skipped": "P1 compile did not produce a plan"}
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description="xmnpu P4 非 CNN 模型覆盖矩阵测试")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    # interpret 的 f16 逐点内核在 NumPy 侧会对全 f16 缓冲做溢出探测，结果已由
    # run_local 的容差门控校验；这里只屏蔽无关的诊断噪声。
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ck = Checker(quiet=args.quiet)
    ensure_assets()

    doc = ML.load_json(ML.MODELS_JSON_PATH, {"models": {}}) or {"models": {}}
    manifest = ML.load_json(os.path.join(ROOT, "models", "manifest.json"),
                            {"models": {}}) or {"models": {}}

    verify_rows = {r["id"]: r for r in ML.verify_golden(only=MODELS)}
    rows = {}
    for mid in MODELS:
        ent = (doc.get("models") or {}).get(mid) or {}
        man = (manifest.get("models") or {}).get(mid) or {}
        ck.check("%s: models.json entry oracle_ok" % mid, ent.get("status") == "oracle_ok",
                 ent.get("status"))
        ck.check("%s: prepared opset 13" % mid,
                 (ent.get("prepared") or {}).get("opset") == 13,
                 (ent.get("prepared") or {}).get("opset"))
        lic = str(ent.get("license", "")).lower()
        ck.check("%s: license recorded" % mid,
                 "in-repo generated" in lic and "no third-party" in lic
                 and "no separate license" in lic, ent.get("license"))
        src = ent.get("source") or {}
        ck.check("%s: source origin/generator" % mid,
                 src.get("origin") == "local_export"
                 and src.get("generator") == "models/export_noncnn_models.py", src)
        ck.check("%s: manifest source/license" % mid,
                 str(man.get("source", "")).startswith("local_export:")
                 and man.get("license") == ent.get("license"), man)
        ck.check("%s: manifest sha256 matches raw onnx" % mid,
                 bool(man.get("sha256"))
                 and man.get("sha256") == ML.sha256_file(_raw(mid)),
                 man.get("sha256"))
        v = verify_rows.get(mid) or {}
        ck.check("%s: golden reproducible (inputs + ORT oracle)" % mid,
                 v.get("status") == "ok", v)

        row = dry_run_and_compile(mid)
        row["golden"] = {
            "path": ML.rel_path(ML.preferred_golden_path(mid)),
            "status": v.get("status"),
            "golden_source": v.get("golden_source") or (ML.load_golden_npz(
                ML.preferred_golden_path(mid)).get("meta") or {}).get("golden_source"),
            "op_counts": ent.get("op_counts") or {},
            "inputs": ent.get("inputs") or [],
            "outputs": ent.get("outputs") or [],
        }
        rows[mid] = row

        dr = row["dry_run"]
        ck.check("%s: dry-run analyze-only returned" % mid,
                 dr.get("status") == "analyze_only", dr.get("status"))
        if not dr.get("lowering_supported"):
            ck.check("%s: dry-run gap has diagnostic" % mid,
                     bool(dr.get("error") or dr.get("unsupported_ops")), dr)
        comp = row["compile"]
        if not comp.get("ok"):
            ck.check("%s: compile gap is diagnostic (not crash)" % mid,
                     comp.get("status") == "lowering_unsupported"
                     and bool(comp.get("error") or comp.get("unsupported_ops")),
                     comp)
        ck.check("%s: P0 diagnostic present" % mid,
                 row["p0"].get("status") in ("lowering_unsupported", "exception")
                 and bool(row["p0"].get("error") or row["p0"].get("unsupported_ops")),
                 row["p0"])

    passed = [mid for mid in MODELS if rows[mid]["compile"].get("ok")
              and rows[mid]["interpret"].get("ok")]
    for mid in EXPECTED_PASS:
        ck.check("%s: expected compile+interpret pass" % mid, mid in passed, rows[mid])
    ck.check("at least 3 non-CNN models compile+interpret",
             len(passed) >= 3, passed)
    emb = rows["embedding_lookup"]
    ck.check("embedding_lookup: runtime int64 Gather indices lower to "
             "copy2d+gather and interpret passes",
             emb["compile"].get("ok") and emb["interpret"].get("ok")
             and emb["compile"].get("legacy_ops") == ["copy2d", "gather"], emb)

    matrix = {
        "schema": "xmnpu.p4.noncnn_matrix.v1",
        "target": "xmnpu v1.0, precision=f16, lowering=p1",
        "dry_run_note": "xmnpu_compile has no --dry-run flag; --analyze-only probes "
                        "lowering feasibility without materializing a plan",
        "models": rows,
        "summary": {
            "compile_interpret_pass": passed,
            "compile_only": sorted(set(r["id"] for r in rows.values()
                                        if r["compile"].get("ok"))
                                   - set(passed)),
            "gaps": {
                mid: {
                    "dry_run": rows[mid]["dry_run"].get("error") or "",
                    "compile": rows[mid]["compile"].get("error") or "",
                    "unsupported_ops": rows[mid]["compile"].get("unsupported_ops") or [],
                }
                for mid in MODELS
                if not (rows[mid]["compile"].get("ok") and rows[mid]["interpret"].get("ok"))
            },
        },
    }
    os.makedirs(os.path.dirname(MATRIX_PATH), exist_ok=True)
    with open(MATRIX_PATH, "w", encoding="utf-8") as f:
        json.dump(matrix, f, ensure_ascii=False, indent=2)
        f.write("\n")
    if not args.quiet:
        print("\n%-18s %-13s %-13s %-13s %-10s %-8s %s" % (
            "model", "dry-run", "compile-p1", "interpret", "max_abs", "max_ulp", "gap"))
        for mid in MODELS:
            r = rows[mid]
            interp = "PASS" if r["interpret"].get("ok") else (
                "SKIP" if not r["interpret"].get("ran") else "FAIL")
            ma = r["interpret"].get("max_abs")
            mu = r["interpret"].get("max_ulp")
            gap = r["compile"].get("error") or r["dry_run"].get("error") or ""
            print("%-18s %-13s %-13s %-13s %-10s %-8s %s" % (
                mid,
                "supported" if r["dry_run"].get("lowering_supported") else "unsupported",
                r["compile"].get("status", "?"), interp,
                "%.2e" % ma if ma is not None else "-",
                "%.1f" % mu if mu is not None else "-",
                gap.split(";")[0][:70]))
        print("\nMATRIX  %s" % ML.rel_path(MATRIX_PATH))
    print("SUMMARY  %d passed, %d failed (compile+interpret: %s)" % (
        ck.passed, ck.failed, ",".join(passed) or "-"))
    if ck.failed:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
