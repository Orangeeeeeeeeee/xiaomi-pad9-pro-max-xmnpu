#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""test_xmnpu_doc_counts.py — xmnpu_doc_counts.py 的自包含测试（任务 Q8）。

用临时目录构造 tools/notes/sdk 结构，校验：
  - 顶层计数口径（tools *.py / notes *.md / notes 顶层全部文件）；
  - git tracked 与 disk 的区分（临时 git repo 中 tracked < disk）；
  - du_bytes 与 file_bytes 的口径差异；
  - --expected 匹配 / 不匹配 / 无效；
  - JSON 稳定（两次运行字节一致、键排序、无时间戳）；
  - 只读语义（运行前后文件清单与哈希不变，不产生 __pycache__）；
  - 错误路径（缺目录、无效 expected、非法 --extra-dir）与退出码；
  - 真实仓库 smoke（仅断言一致性关系/非零，不写死当前计数）。

运行：tools/mlvenv/bin/python tools/test_xmnpu_doc_counts.py
"""

import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True  # 导入被测模块时不产生 __pycache__

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(ROOT, "tools")
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import xmnpu_doc_counts as DC

CLI = os.path.join(TOOLS, "xmnpu_doc_counts.py")

# 任务指定 TMPDIR（已确认不在任何 git 仓库内）；缺失时回退默认。
_TMP_BASE = os.environ.get("TMPDIR") or \
    "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_qwen_doc_count_tool"


def _mkdtemp(prefix):
    try:
        os.makedirs(_TMP_BASE, exist_ok=True)
        return tempfile.mkdtemp(prefix=prefix, dir=_TMP_BASE)
    except OSError:
        return tempfile.mkdtemp(prefix=prefix)


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _git(cwd, *args):
    return subprocess.run(["git", "-C", cwd] + list(args),
                          capture_output=True, text=True, timeout=60)


def _make_project(root, git_init=False, track="sdk/xmnpu/top.txt"):
    """构造 tools/notes/sdk 结构。

    tools: a.py b.py c.py（3 个顶层 .py）+ README.md（非 .py）+ sub/d.py（非顶层）
    notes: n1.md n2.md（2 个 .md）+ n3.txt（非 .md）+ subdir/deep.md（非顶层）
    sdk/xmnpu: top.txt（10B）+ sub/nested.txt（20B）
    git_init=True 时 git init 并仅 add track（默认 sdk/xmnpu/top.txt）→ tracked=1。
    """
    for n in ("a.py", "b.py", "c.py"):
        _write(os.path.join(root, "tools", n), "x\n")
    _write(os.path.join(root, "tools", "README.md"), "r\n")
    _write(os.path.join(root, "tools", "sub", "d.py"), "y\n")

    _write(os.path.join(root, "notes", "n1.md"), "m\n")
    _write(os.path.join(root, "notes", "n2.md"), "m\n")
    _write(os.path.join(root, "notes", "n3.txt"), "t\n")
    _write(os.path.join(root, "notes", "subdir", "deep.md"), "d\n")

    _write(os.path.join(root, "sdk", "xmnpu", "top.txt"), "A" * 10)
    _write(os.path.join(root, "sdk", "xmnpu", "sub", "nested.txt"), "B" * 20)

    if git_init:
        r = _git(root, "init", "-q")
        assert r.returncode == 0, r.stderr
        if track:
            r = _git(root, "add", track)
            assert r.returncode == 0, r.stderr


@contextlib.contextmanager
def _tmp_project(git_init=False, track="sdk/xmnpu/top.txt"):
    d = _mkdtemp("dc_test_")
    try:
        _make_project(d, git_init=git_init, track=track)
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _run_cli(args, cwd=None):
    return subprocess.run([sys.executable, CLI] + list(args),
                          capture_output=True, text=True, timeout=180, cwd=cwd)


def _snapshot(root):
    """只读校验用：记录 root 下全部文件/目录清单与文件哈希。"""
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        for name in sorted(dirnames) + sorted(filenames):
            fp = os.path.join(dirpath, name)
            rel = os.path.relpath(fp, root)
            if os.path.isdir(fp):
                out.append((rel, "dir", ""))
            else:
                with open(fp, "rb") as f:
                    out.append((rel, "file", hashlib.sha256(f.read()).hexdigest()))
    return sorted(out)


# ---------------------------------------------------------------------------
# 口径计数
# ---------------------------------------------------------------------------

def test_top_level_ext_matching():
    d = _mkdtemp("dc_ext_")
    try:
        os.makedirs(os.path.join(d, "tools"))
        _write(os.path.join(d, "tools", "lower.py"), "a")
        _write(os.path.join(d, "tools", "UPPER.PY"), "b")   # 大小写敏感，不计
        os.makedirs(os.path.join(d, "tools", "dir.py"))      # 目录，不计
        assert DC.count_top_level(os.path.join(d, "tools"), ext=".py") == 1
        assert DC.count_top_level(os.path.join(d, "tools")) == 2  # 全部文件（lower.py, UPPER.PY）
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_counts_basic():
    with _tmp_project() as d:
        res = DC.collect_counts(d)
        c = res["counts"]
        assert c["tools_top_level_py"]["value"] == 3
        assert c["notes_md"]["value"] == 2
        assert c["notes_top_level_files"]["value"] == 3
        sdk = c["sdk_xmnpu"]
        assert sdk["disk"]["count"] == 2
        assert sdk["disk"]["file_bytes"] == 30
        assert sdk["tracked"]["status"] in ("ok", "unavailable")
        if sdk["du"]["status"] == "ok":
            assert sdk["du"]["du_bytes"] >= sdk["disk"]["file_bytes"]


def test_unavailable_when_git_du_missing():
    orig = DC._which
    DC._which = lambda name: None  # 模拟 git/du 均不可用
    try:
        with _tmp_project() as d:
            res = DC.collect_counts(d)
            sdk = res["counts"]["sdk_xmnpu"]
            assert sdk["tracked"]["status"] == "unavailable"
            assert "git" in sdk["tracked"]["reason"]
            assert sdk["du"]["status"] == "unavailable"
            assert "du" in sdk["du"]["reason"]
            # disk 为纯 Python，不依赖 git/du
            assert sdk["disk"]["status"] == "ok"
            assert sdk["disk"]["count"] == 2
    finally:
        DC._which = orig


def test_tracked_vs_disk_git_repo():
    with _tmp_project(git_init=True) as d:
        res = DC.collect_counts(d)
        sdk = res["counts"]["sdk_xmnpu"]
        assert sdk["tracked"]["status"] == "ok"
        assert sdk["tracked"]["count"] == 1          # 仅 top.txt 被跟踪
        assert sdk["tracked"]["file_bytes"] == 10
        assert sdk["disk"]["count"] == 2             # top.txt + sub/nested.txt
        assert sdk["disk"]["file_bytes"] == 30
        assert sdk["tracked"]["count"] < sdk["disk"]["count"]


# ---------------------------------------------------------------------------
# --expected 比对
# ---------------------------------------------------------------------------

def test_expected_match():
    with _tmp_project(git_init=True) as d:
        p1 = _run_cli(["--json", "--root", d])
        assert p1.returncode == 0, p1.stderr
        result = json.loads(p1.stdout)

        exp = _mkdtemp("dc_exp_")
        try:
            full = os.path.join(exp, "full.json")
            with open(full, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False)
            p2 = _run_cli(["--json", "--root", d, "--expected", full])
            assert p2.returncode == 0, p2.stderr
            payload = json.loads(p2.stdout)
            assert payload["expected_match"] is True
            assert payload["diffs"] == []
            assert payload["result"] == result

            # 仅 counts 子集也应匹配
            part = os.path.join(exp, "part.json")
            with open(part, "w", encoding="utf-8") as f:
                json.dump({"counts": result["counts"]}, f, ensure_ascii=False)
            p3 = _run_cli(["--json", "--root", d, "--expected", part])
            assert p3.returncode == 0, p3.stderr
            assert json.loads(p3.stdout)["expected_match"] is True
        finally:
            shutil.rmtree(exp, ignore_errors=True)


def test_expected_mismatch():
    with _tmp_project(git_init=True) as d:
        p1 = _run_cli(["--json", "--root", d])
        result = json.loads(p1.stdout)
        result["counts"]["sdk_xmnpu"]["disk"]["count"] += 1  # 人为制造差异

        exp = _mkdtemp("dc_exp_")
        try:
            path = os.path.join(exp, "bad.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False)
            p2 = _run_cli(["--json", "--root", d, "--expected", path])
            assert p2.returncode == 1, p2.stderr
            payload = json.loads(p2.stdout)
            assert payload["expected_match"] is False
            assert len(payload["diffs"]) >= 1
            paths = [dd["path"] for dd in payload["diffs"]]
            assert "counts.sdk_xmnpu.disk.count" in paths
        finally:
            shutil.rmtree(exp, ignore_errors=True)


def test_expected_invalid():
    with _tmp_project() as d:
        exp = _mkdtemp("dc_exp_")
        try:
            garbage = os.path.join(exp, "garbage.json")
            with open(garbage, "w", encoding="utf-8") as f:
                f.write("not json {")
            assert _run_cli(["--root", d, "--expected", garbage]).returncode == 2

            arr = os.path.join(exp, "arr.json")
            with open(arr, "w", encoding="utf-8") as f:
                f.write("[1, 2]")
            assert _run_cli(["--root", d, "--expected", arr]).returncode == 2

            assert _run_cli(["--root", d, "--expected",
                            os.path.join(exp, "nonexistent.json")]).returncode == 2
        finally:
            shutil.rmtree(exp, ignore_errors=True)


# ---------------------------------------------------------------------------
# 错误路径与退出码
# ---------------------------------------------------------------------------

def test_missing_directory():
    d = _mkdtemp("dc_missing_")
    try:
        p = _run_cli(["--root", d])  # 无 tools/notes/sdk
        assert p.returncode == 2
        assert "missing_directory" in p.stderr
    finally:
        shutil.rmtree(d, ignore_errors=True)
    assert _run_cli(["--root", "/nonexistent_xyz_root_q8"]).returncode == 2


def test_bad_extra_dir_format():
    with _tmp_project() as d:
        p = _run_cli(["--root", d, "--extra-dir", "no_equals_sign"])
        assert p.returncode == 2
        assert "bad_args" in p.stderr


# ---------------------------------------------------------------------------
# JSON 稳定性 + 只读语义
# ---------------------------------------------------------------------------

def test_json_stability():
    with _tmp_project(git_init=True) as d:
        p1 = _run_cli(["--json", "--root", d])
        p2 = _run_cli(["--json", "--root", d])
        assert p1.returncode == 0 and p2.returncode == 0
        assert p1.stdout == p2.stdout  # 字节一致（无时间戳）
        result = json.loads(p1.stdout)
        assert set(result.keys()) == {"schema_version", "root", "counts", "extra_dirs"}
        # 规范化键排序：重新 dump 应完全一致
        assert p1.stdout.rstrip("\n") == json.dumps(
            result, ensure_ascii=False, sort_keys=True, indent=2)


def test_readonly():
    with _tmp_project(git_init=True) as d:
        before = _snapshot(d)
        p1 = _run_cli(["--json", "--root", d])
        assert p1.returncode == 0, p1.stderr
        result = json.loads(p1.stdout)

        exp = _mkdtemp("dc_exp_")
        try:
            path = os.path.join(exp, "e.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"counts": result["counts"]}, f, ensure_ascii=False)
            p2 = _run_cli(["--root", d, "--expected", path])
            assert p2.returncode == 0, p2.stderr
        finally:
            shutil.rmtree(exp, ignore_errors=True)

        after = _snapshot(d)
        assert before == after  # 文件清单与哈希不变
        assert not any("__pycache__" in rel for rel, _kind, _h in after)


# ---------------------------------------------------------------------------
# --extra-dir
# ---------------------------------------------------------------------------

def test_extra_dir_outside_repo():
    with _tmp_project() as d:  # d 不在 git 仓库 → extra tracked 应 unavailable
        extra = _mkdtemp("dc_extra_")
        try:
            _write(os.path.join(extra, "e1.txt"), "E" * 5)
            _write(os.path.join(extra, "sub", "e2.txt"), "F" * 7)
            p = _run_cli(["--json", "--root", d, "--extra-dir", "extra=" + extra])
            assert p.returncode == 0, p.stderr
            result = json.loads(p.stdout)
            ex = result["extra_dirs"]["extra"]
            assert ex["disk"]["count"] == 2
            assert ex["disk"]["file_bytes"] == 12
            assert ex["tracked"]["status"] == "unavailable"
        finally:
            shutil.rmtree(extra, ignore_errors=True)


def test_extra_dir_inside_repo_tracked():
    with _tmp_project(git_init=True) as d:
        extra = os.path.join(d, "extra_in")
        _write(os.path.join(extra, "g1.txt"), "G" * 3)
        _write(os.path.join(extra, "g2.txt"), "H" * 4)
        r = _git(d, "add", "extra_in/g1.txt")
        assert r.returncode == 0, r.stderr
        p = _run_cli(["--json", "--root", d, "--extra-dir", "extra_in=" + extra])
        assert p.returncode == 0, p.stderr
        result = json.loads(p.stdout)
        ex = result["extra_dirs"]["extra_in"]
        assert ex["disk"]["count"] == 2
        assert ex["disk"]["file_bytes"] == 7
        assert ex["tracked"]["status"] == "ok"
        assert ex["tracked"]["count"] == 1
        assert ex["tracked"]["file_bytes"] == 3


def test_api_matches_cli():
    with _tmp_project(git_init=True) as d:
        api = DC.collect_counts(d)
        p = _run_cli(["--json", "--root", d])
        assert p.returncode == 0, p.stderr
        assert api == json.loads(p.stdout)


# ---------------------------------------------------------------------------
# 真实仓库 smoke（仅断言一致性关系，不写死当前计数）
# ---------------------------------------------------------------------------

def test_real_repo_smoke():
    p = _run_cli(["--json"])  # 默认 root = 当前仓库
    assert p.returncode == 0, p.stderr
    result = json.loads(p.stdout)
    assert os.path.isdir(result["root"])
    c = result["counts"]
    assert c["tools_top_level_py"]["value"] > 0
    assert c["notes_md"]["value"] > 0
    assert c["notes_md"]["value"] <= c["notes_top_level_files"]["value"]
    sdk = c["sdk_xmnpu"]
    assert sdk["disk"]["count"] > 0
    assert sdk["disk"]["file_bytes"] > 0
    t = sdk["tracked"]
    if t["status"] == "ok":
        assert t["count"] <= sdk["disk"]["count"]
        assert t["file_bytes"] <= sdk["disk"]["file_bytes"]
    u = sdk["du"]
    if u["status"] == "ok":
        assert u["du_bytes"] >= sdk["disk"]["file_bytes"]


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except Exception as exc:
                failed += 1
                print("FAIL", name, repr(exc))
    raise SystemExit(1 if failed else 0)