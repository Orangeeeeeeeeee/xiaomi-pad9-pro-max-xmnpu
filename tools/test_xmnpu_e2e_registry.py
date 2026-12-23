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
* `--list-models` 离线输出 23 条 JSON。

运行：tools/mlvenv/bin/python tools/test_xmnpu_e2e_registry.py
"""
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
