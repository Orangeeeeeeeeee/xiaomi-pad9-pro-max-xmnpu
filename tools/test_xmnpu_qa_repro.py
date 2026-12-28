#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tools/xmnpu_qa_repro.py 自测（合成仓库树，不依赖真实大夹具；主机离线）。

覆盖：
- 全部齐备 exit 0；缺 QA 入口/缺模型/缺 npz/计数不足 → MISSING/INSUFF 与 exit 1；
- --json schema 字段（schema/ok/root/fixtures_root/items/missing 及 item 必备字段）；
- --fixtures-root 只读回退（ok_via_fixtures，exit 0）；
- --print-setup 输出建议命令但不创建任何文件（树快照前后一致）；
- 脚本无副作用（运行前后树快照一致）；
- 异常路径（不可读目录）不崩溃，记为 error；
- --print-setup 缺 --target-root → exit 2；
- driver_test_names 解析 QA 驱动 TESTS 名单（合成驱动 + 主仓 smoke）。

运行：tools/mlvenv/bin/python tools/test_xmnpu_qa_repro.py
可选：--smoke-main-repo  针对主仓做只读 smoke（非硬性通过断言；worktree 缺夹具属预期）

注意：临时树用 tempfile（遵循 TMPDIR）；运行前建议 export TMPDIR 到 /vol1 下路径
（R109/R110 先例）。测试结束清理全部临时目录。
"""
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import xmnpu_qa_repro as T  # noqa: E402

PY = sys.executable
TOOL = os.path.join(HERE, "xmnpu_qa_repro.py")

PASSED = []
FAILED = []


def check(name, cond, detail=""):
    if cond:
        PASSED.append(name)
        print("[PASS] %s" % name)
    else:
        FAILED.append(name)
        print("[FAIL] %s %s" % (name, detail))


def run_tool(args):
    r = subprocess.run([PY, TOOL] + args, capture_output=True, text=True, timeout=120)
    return r.returncode, r.stdout, r.stderr


def make_file(path, content=b"x", executable=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(content)
    if executable:
        os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def build_repo(base, complete=True):
    """构造合成仓库树。complete=False 时只建 git 跟踪内容（26 测试脚本），无夹具。"""
    os.makedirs(base, exist_ok=True)
    for name in T.QA_TEST_SCRIPTS:
        make_file(os.path.join(base, "tools", "test_xmnpu_%s.py" % name), b"# stub\n")
    if complete:
        make_file(os.path.join(base, "artifacts/xmnpu/qa/run_local_tests.py"),
                  b'#!/usr/bin/env python3\nTESTS = [\n    ("conv_graph", ["x"], 1, "n"),\n]\n')
        make_file(os.path.join(base, "tools/mlvenv/bin/python"), b"#!stub", executable=True)
        for i in range(4):
            make_file(os.path.join(base, "tools/fsr4/tests/ref_%d.npz" % i), b"npz")
        make_file(os.path.join(base, "tools/npu/out/xmnpu_kgraph_run"), b"bin", executable=True)
        make_file(os.path.join(base, "artifacts/xmnpu/kernels/exactconv.elf"), b"elf")
        make_file(os.path.join(base, "artifacts/mac-analysis/kernels/elf30_gatherFloat.elf"), b"elf")
        make_file(os.path.join(base, "artifacts/xmnpu/tileir/manifest.json"), b"{}")
        for i in range(23):
            make_file(os.path.join(base, "models/prepared/m%d.onnx" % i), b"onnx")
        for i in range(27):
            make_file(os.path.join(base, "models/golden/g%d.npz" % i), b"npz")
    return base


def snapshot(base):
    """树快照：(相对路径, 是否目录, 大小)。用于无副作用断言。"""
    out = []
    for dirpath, dirnames, filenames in os.walk(base):
        for n in sorted(dirnames):
            p = os.path.join(dirpath, n)
            out.append((os.path.relpath(p, base), True, -1))
        for n in sorted(filenames):
            p = os.path.join(dirpath, n)
            try:
                sz = os.path.getsize(p)
            except OSError:
                sz = -1
            out.append((os.path.relpath(p, base), False, sz))
    return sorted(out)


def item_by_id(results, iid):
    for r in results:
        if r["id"] == iid:
            return r
    return None


def json_of(stdout):
    return json.loads(stdout)


# ---------------------------------------------------------------- 测试用例

def test_complete_exit0(tmp):
    base = build_repo(os.path.join(tmp, "complete"))
    rc, out, err = run_tool(["--root", base, "--json"])
    d = json_of(out)
    check("complete_exit0_rc", rc == 0, "rc=%s err=%s" % (rc, err[:200]))
    check("complete_exit0_ok", d["ok"] is True, "ok=%s missing=%s" % (d["ok"], d["missing"]))
    check("complete_exit0_all_ok",
          all(r["status"] == "ok" for r in d["items"]),
          "non-ok: %s" % [(r["id"], r["status"]) for r in d["items"] if r["status"] != "ok"])


def test_missing_qa_entry(tmp):
    base = build_repo(os.path.join(tmp, "no_entry"))
    os.remove(os.path.join(base, "artifacts/xmnpu/qa/run_local_tests.py"))
    rc, out, err = run_tool(["--root", base, "--json"])
    d = json_of(out)
    it = item_by_id(d["items"], "qa_entry")
    check("missing_entry_rc1", rc == 1, "rc=%s" % rc)
    check("missing_entry_status", it["status"] == "missing", "status=%s" % it["status"])
    check("missing_entry_in_missing_list", "qa_entry" in d["missing"], "missing=%s" % d["missing"])


def test_missing_models(tmp):
    base = build_repo(os.path.join(tmp, "no_models"))
    shutil.rmtree(os.path.join(base, "models/prepared"))
    rc, out, err = run_tool(["--root", base, "--json"])
    d = json_of(out)
    it = item_by_id(d["items"], "models_prepared")
    check("missing_models_rc1", rc == 1, "rc=%s" % rc)
    check("missing_models_status", it["status"] == "missing", "status=%s" % it["status"])
    check("missing_models_count0", it["count"] == 0, "count=%s" % it["count"])


def test_missing_npz(tmp):
    base = build_repo(os.path.join(tmp, "no_npz"))
    d = os.path.join(base, "tools/fsr4/tests")
    for n in os.listdir(d):
        os.remove(os.path.join(d, n))
    rc, out, err = run_tool(["--root", base, "--json"])
    j = json_of(out)
    it = item_by_id(j["items"], "fsr4_tests_npz")
    check("missing_npz_rc1", rc == 1, "rc=%s" % rc)
    check("missing_npz_status", it["status"] == "missing", "status=%s" % it["status"])


def test_insufficient_count(tmp):
    base = build_repo(os.path.join(tmp, "few_models"))
    d = os.path.join(base, "models/prepared")
    keep = sorted(os.listdir(d))[:10]
    for n in os.listdir(d):
        if n not in keep:
            os.remove(os.path.join(d, n))
    rc, out, err = run_tool(["--root", base, "--json"])
    j = json_of(out)
    it = item_by_id(j["items"], "models_prepared")
    check("insufficient_rc1", rc == 1, "rc=%s" % rc)
    check("insufficient_status", it["status"] == "insufficient", "status=%s" % it["status"])
    check("insufficient_count10", it["count"] == 10 and it["expected"] == 23,
          "count=%s expected=%s" % (it["count"], it["expected"]))


def test_json_schema(tmp):
    base = build_repo(os.path.join(tmp, "schema"))
    rc, out, err = run_tool(["--root", base, "--json"])
    d = json_of(out)
    check("json_schema_field", d.get("schema") == T.SCHEMA, "schema=%r" % d.get("schema"))
    for k in ("ok", "root", "fixtures_root", "items", "missing"):
        check("json_key_%s" % k, k in d, "缺 %s" % k)
    need = ("id", "path", "exists", "count", "expected", "status", "remediation")
    bad = [r["id"] for r in d["items"] if any(k not in r for k in need)]
    check("json_item_fields", not bad, "缺字段: %s" % bad)
    check("json_root_abs", os.path.isabs(d["root"]), "root=%s" % d["root"])


def test_fixtures_root_fallback(tmp):
    clean = build_repo(os.path.join(tmp, "clean"), complete=False)
    fixtures = build_repo(os.path.join(tmp, "fixtures"))
    rc, out, err = run_tool(["--root", clean, "--fixtures-root", fixtures, "--json"])
    d = json_of(out)
    check("fixtures_rc0", rc == 0, "rc=%s err=%s" % (rc, err[:200]))
    check("fixtures_ok", d["ok"] is True, "missing=%s" % d["missing"])
    it = item_by_id(d["items"], "qa_entry")
    check("fixtures_via_status", it["status"] == "ok_via_fixtures", "status=%s" % it["status"])
    check("fixtures_via_flag", it["via_fixtures"] is True, "via=%s" % it["via_fixtures"])
    check("fixtures_resolved_in_fixtures", it["resolved"].startswith(fixtures),
          "resolved=%s" % it["resolved"])
    ts = item_by_id(d["items"], "qa_test_scripts")
    check("fixtures_scripts_from_root", ts["status"] == "ok" and ts["via_fixtures"] is False,
          "status=%s via=%s" % (ts["status"], ts["via_fixtures"]))


def test_print_setup_no_create(tmp):
    clean = build_repo(os.path.join(tmp, "pt_clean"), complete=False)
    fixtures = build_repo(os.path.join(tmp, "pt_fixtures"))
    before = snapshot(clean)
    rc, out, err = run_tool(["--print-setup", "--target-root", clean,
                            "--fixtures-root", fixtures])
    after = snapshot(clean)
    check("printsetup_rc", rc in (0, 1), "rc=%s err=%s" % (rc, err[:200]))
    check("printsetup_suggests_ln", "ln -s" in out, "无 ln -s 建议")
    check("printsetup_no_target_create", before == after, "树发生变化（创建了文件/symlink）")
    links = [rel for rel, isdir, _ in after if not isdir and rel.startswith("artifacts")]
    check("printsetup_no_symlink_files", not links, "出现 artifacts 下文件: %s" % links)


def test_print_setup_requires_target(tmp):
    base = build_repo(os.path.join(tmp, "pt_req"))
    rc, out, err = run_tool(["--print-setup", "--root", base])
    check("printsetup_no_target_rc2", rc == 2, "rc=%s" % rc)
    check("printsetup_no_target_stderr", "target-root" in err, "stderr=%s" % err[:200])


def test_no_side_effects(tmp):
    base = build_repo(os.path.join(tmp, "sidefx"))
    before = snapshot(base)
    run_tool(["--root", base])
    run_tool(["--root", base, "--json"])
    fixtures = build_repo(os.path.join(tmp, "sidefx_fix"))
    run_tool(["--root", base, "--fixtures-root", fixtures])
    run_tool(["--print-setup", "--target-root", base, "--fixtures-root", fixtures])
    after = snapshot(base)
    check("no_side_effects", before == after, "树快照不一致")


def test_error_path_no_crash(tmp):
    base = build_repo(os.path.join(tmp, "errpath"))
    bad = os.path.join(base, "models/prepared")
    os.chmod(bad, 0)
    try:
        rc, out, err = run_tool(["--root", base, "--json"])
        d = json_of(out)
        it = item_by_id(d["items"], "models_prepared")
        check("error_no_crash_rc", rc in (0, 1), "rc=%s（不应为崩溃码）err=%s" % (rc, err[:200]))
        check("error_status", it["status"] == "error", "status=%s" % it["status"])
        check("error_no_traceback", "Traceback" not in err, "stderr 含 Traceback")
    finally:
        os.chmod(bad, 0o755)


def test_driver_names_synthetic(tmp):
    base = build_repo(os.path.join(tmp, "drv"))
    names = T.driver_test_names(os.path.join(base, "artifacts/xmnpu/qa/run_local_tests.py"))
    check("driver_names_parse", names == ["conv_graph"], "names=%s" % names)
    check("driver_names_missing", T.driver_test_names(os.path.join(base, "nope.py")) is None,
          "应为 None")


def test_builtin_list_matches_driver(tmp, main_repo=None):
    """内置 26 项名单：合成树计数 + （若主仓驱动存在）与驱动 TESTS 名单比对。"""
    check("builtin_26", len(T.QA_TEST_SCRIPTS) == 26 and len(set(T.QA_TEST_SCRIPTS)) == 26,
          "n=%d" % len(T.QA_TEST_SCRIPTS))
    drv = os.path.join(main_repo, "artifacts/xmnpu/qa/run_local_tests.py") if main_repo else None
    if drv and os.path.isfile(drv):
        names = T.driver_test_names(drv)
        check("builtin_vs_main_driver", names == T.QA_TEST_SCRIPTS,
              "驱动 %d 项 vs 内置 26 项；差异=%s" % (
                  len(names or []),
                  set(names or []) ^ set(T.QA_TEST_SCRIPTS)))
    else:
        print("[SKIP] builtin_vs_main_driver（主仓 QA 驱动不存在，无法比对）")


def find_main_repo():
    """定位主仓：worktree 位于 <主仓>/.worktrees/<name> 下；若直接在主仓运行则 ROOT 即主仓。"""
    drv_rel = os.path.join("artifacts", "xmnpu", "qa", "run_local_tests.py")
    if os.path.isfile(os.path.join(ROOT, drv_rel)):
        return ROOT
    cand = os.path.dirname(os.path.dirname(ROOT))
    if os.path.isfile(os.path.join(cand, drv_rel)):
        return cand
    return None


def smoke_main_repo():
    """针对主仓的只读 smoke（非硬性通过断言：worktree/主仓夹具状态可能变化）。"""
    main_repo = find_main_repo()
    if not main_repo:
        print("[SKIP] smoke_main_repo（未定位到主仓 QA 驱动，跳过）")
        return
    rc, out, err = run_tool(["--root", main_repo, "--json"])
    if rc not in (0, 1) or "Traceback" in err:
        check("smoke_main_repo", False, "rc=%s err=%s" % (rc, err[:300]))
        return
    d = json_of(out)
    n_ok = sum(1 for r in d["items"] if r["status"] in ("ok", "ok_via_fixtures"))
    print("[INFO] smoke_main_repo: rc=%s ok=%s 齐备 %d/%d missing=%s" % (
        rc, d["ok"], n_ok, len(d["items"]), d["missing"]))
    check("smoke_main_repo_schema", d.get("schema") == T.SCHEMA and len(d["items"]) == len(T.CHECKS),
          "schema/items 异常")


def main():
    t0 = time.time()
    tmp = tempfile.mkdtemp(prefix="xmnpu_qa_repro_test_")
    tmpdir = os.environ.get("TMPDIR", "")
    if not tmpdir.startswith("/vol1"):
        print("[WARN] TMPDIR 未在 /vol1 下（%r）；建议 export TMPDIR=/vol1/... 后重跑（R109/R110 先例）"
              % tmpdir)
    smoke = "--smoke-main-repo" in sys.argv[1:]
    try:
        test_complete_exit0(tmp)
        test_missing_qa_entry(tmp)
        test_missing_models(tmp)
        test_missing_npz(tmp)
        test_insufficient_count(tmp)
        test_json_schema(tmp)
        test_fixtures_root_fallback(tmp)
        test_print_setup_no_create(tmp)
        test_print_setup_requires_target(tmp)
        test_no_side_effects(tmp)
        test_error_path_no_crash(tmp)
        test_driver_names_synthetic(tmp)
        test_builtin_list_matches_driver(tmp, find_main_repo())
        if smoke:
            smoke_main_repo()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        check("tmp_cleaned", not os.path.exists(tmp), "临时目录未清理: %s" % tmp)
    dt = round(time.time() - t0, 2)
    print("RESULT %d/%d PASS, %.2fs" % (len(PASSED), len(PASSED) + len(FAILED), dt))
    if FAILED:
        print("FAILS:", FAILED)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())