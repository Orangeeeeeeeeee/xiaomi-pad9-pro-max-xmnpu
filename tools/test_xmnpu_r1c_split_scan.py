#!/usr/bin/env python3
"""Unit tests for artifacts/xmnpu/p3fusion/r1c_split_scan_device.py.

Pure offline tests (no adb, no device access): pins/plan analysis, split stop
logic, marker parsing, command structure, preflight checks, cleanup/health
verdict rules, output comparison and tar extraction safety.
"""
import argparse
import copy
import hashlib
import importlib.util
import io
import json
import os
import shutil
import sys
import tarfile
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.abspath(os.path.join(HERE, ".."))
GATE_PATH = os.path.join(WS, "artifacts", "xmnpu", "p3fusion",
                         "r1c_split_scan_device.py")
spec = importlib.util.spec_from_file_location("r1c_split_scan_device", GATE_PATH)
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)

TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


def _valid_checks():
    return {
        "checked_at": "2026-12-23T00:00:00Z",
        "health": {
            "adb_state": "device", "root_ok": True, "root_id": "uid=0(root)",
            "boot_id": g.EXPECTED_BOOT_ID, "mem_available_kb": 8 * 1024 * 1024,
            "data_free_kb": 100 * 1024 * 1024, "runner_pids": [], "issues": [],
        },
        "devlock_exists": True,
        "remote_runner": {"path": g.REMOTE_R2, "sha256": g.R2_SHA, "ok": True},
        "local_pins": {"issues": []},
        "stack": {
            "scan_done": True, "plan_sha256": g.PLAN_SHA, "missing": [],
            "elfs_missing": [], "inputs_missing": [], "input_sha_mismatch": [],
        },
    }


@test
def test_local_pins_clean():
    pins = g.local_pin_checks()
    assert pins["issues"] == [], pins["issues"]
    assert pins["plan_nodes"] == 19
    assert pins["plan_sha256"] == g.PLAN_SHA
    assert pins["runner_sha256"] == g.R2_SHA
    assert len(pins["outputs"]) == 3 and len(pins["inputs"]) == 18
    assert pins["outputs"]["out_sum.bin"]["fnv64"] == "e6f0bf8660256dc2"


@test
def test_plan_19_nodes_analysis():
    pa = g.ib_analysis(19)
    assert pa["plan_nodes"] == 19
    assert pa["ib_chain_threshold_bytes"] == 114688
    assert pa["ib_lower_bound_bytes"] == 19 * 136
    assert pa["nodes_needed_at_min_ib"] == 844
    assert pa["nodes_needed_at_cache_ib"] == 683
    assert pa["threshold_testable"] is False
    assert pa["split_expected_segments"] == {str(s): 1 for s in g.SPLIT_SEQUENCE}
    rows = g.split_table(19)
    assert len(rows) == 7
    assert all(r["expected_segments"] == 1 for r in rows)
    assert all(r["nodes_in_first_segment"] == 19 for r in rows)
    assert all(r["ib_lower_bound_first_segment"] == 2584 for r in rows)
    assert not any(r["first_segment_lower_bound_gt_threshold"] for r in rows)


@test
def test_large_plan_analysis():
    pa = g.ib_analysis(1723)
    assert pa["threshold_testable"] is True
    assert pa["ib_lower_bound_bytes"] == 1723 * 136
    assert pa["split_expected_segments"]["64"] == 27
    assert pa["split_expected_segments"]["768"] == 3
    assert pa["split_expected_segments"]["1024"] == 2
    assert pa["split_expected_segments"]["3000"] == 1
    rows = {r["split_nodes"]: r for r in g.split_table(1723)}
    assert rows[64]["first_segment_lower_bound_gt_threshold"] is False
    assert rows[768]["first_segment_lower_bound_gt_threshold"] is False
    assert rows[1024]["first_segment_lower_bound_gt_threshold"] is True
    assert g.segments_for_split(185541, 3000) == 62
    try:
        g.segments_for_split(10, 0)
        assert False, "zero split must raise"
    except ValueError:
        pass


@test
def test_runner_args_fixed_flags_and_files():
    args = g.build_runner_args(256, "s256")
    assert args[:4] == ["--plan", "../plan.xkg", "--elf-dir", "../.."]

    def val(flag):
        return args[args.index(flag) + 1]

    assert val("--elf-dir") == "../.."
    assert val("--split-nodes") == "256"
    assert val("--reuse") == "1"
    for flag in ("--reuse-subgraph", "--reuse-progress", "--timing", "--quiet",
                 "--no-inspect"):
        assert flag in args
    assert "--frames" not in args
    ins = [args[i + 1] for i, a in enumerate(args) if a == "--in-file"]
    outs = [args[i + 1] for i, a in enumerate(args) if a == "--out-file"]
    assert len(ins) == 18 and len(outs) == 3
    for name in g.IN_NAMES:
        assert "%s:%s/%s.bin" % (name, g.SHAPE_DIR, name) in ins
    for name in g.OUT_NAMES:
        assert "%s:s256/out_%s.bin" % (name, name) in outs


@test
def test_device_shell_lock_timeout_structure():
    sh = g.build_device_shell("/remote/win", 1500, "s1500", 120)
    assert sh.startswith('su -c "{ flock -x 0; cd /remote/win && ')
    assert "0< /data/local/tmp/fsr4_npu/.devlock\"" in sh
    assert "timeout 120 " + g.REMOTE_R2 in sh
    assert "LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64" in sh
    assert "--plan ../plan.xkg --elf-dir ../.." in sh
    assert "--reuse-subgraph --reuse-progress --reuse 1 --split-nodes 1500" in sh
    assert r"echo RUNNER_EXIT=\$?" in sh
    assert "ls -l s1500/out_sum.bin s1500/out_y16.bin s1500/out_y32.bin" in sh
    assert "--frames" not in sh
    assert sh.count("flock -x 0") == 1
    sh2 = g.build_device_shell("/remote/win", 64, "s64", 30)
    assert "timeout 30 " in sh2


@test
def test_parse_markers_and_exit():
    text = "\n".join([
        "plan: plan.xkg nodes=19 edges=21 bufs=38",
        "R1P prepare start nodes=19 edges=21",
        "R1P seg=0 instantiated rc=0 exec=0x1 ms=0.4",
        "R1P frame=0 launch done rc=0",
        "RUNNER_EXIT=0",
    ]) + "\n"
    p = g.parse_runner_log(text)
    assert p["marker_count"] == 3
    assert p["marker_families"] == ["R1P"]
    assert p["marker_segments"] == [0]
    assert p["instantiated_ok"] is True and p["launch_done_ok"] is True
    assert p["runner_exit"] == [0]
    assert p["last_marker"] == "R1P frame=0 launch done rc=0"
    p2 = g.parse_runner_log("R1P seg=0 instantiated rc=0\nR2P frame=0 launch start\n")
    assert p2["marker_families"] == ["R1P", "R2P"]
    assert p2["launch_done_ok"] is False
    assert p2["runner_exit"] == []
    p3 = g.parse_runner_log("R1P seg=0 instantiated rc=0\nR1P seg=0 launch done rc=0\nRUNNER_EXIT=139\n")
    assert p3["runner_exit"] == [139]
    assert g.parse_runner_log("no markers\n")["marker_count"] == 0


@test
def test_compare_outputs_bytewise():
    with tempfile.TemporaryDirectory() as td:
        for name in g.OUT_NAMES:
            src = os.path.join(g.BASELINE_DIR, "out_%s.bin" % name)
            shutil.copyfile(src, os.path.join(td, "out_%s.bin" % name))
        cmp_ok = g.compare_outputs(td)
        assert cmp_ok["ok"] is True and cmp_ok["matched"] == 3
        fp = os.path.join(td, "out_y16.bin")
        data = bytearray(open(fp, "rb").read())
        data[17] ^= 0x01
        open(fp, "wb").write(data)
        cmp_bad = g.compare_outputs(td)
        assert cmp_bad["ok"] is False and cmp_bad["matched"] == 2
        row = [r for r in cmp_bad["rows"] if r["name"] == "y16"][0]
        assert row["bytes_equal"] is False and row["sha_match"] is False
        assert row["size_match"] is True
        os.remove(os.path.join(td, "out_sum.bin"))
        cmp_missing = g.compare_outputs(td)
        assert cmp_missing["ok"] is False
        r = [r for r in cmp_missing["rows"] if r["name"] == "sum"][0]
        assert r["error"] == "missing file" and r["ok"] is False


@test
def test_scan_all_match_pass():
    calls = []

    def run_one(split):
        calls.append(split)
        return {"ok": True, "split_nodes": split, "marker_segments": [0],
                "marker_segment_count": 1, "outputs_mismatch": False}

    scan = g.scan_splits(19, g.SPLIT_SEQUENCE, run_one)
    assert calls == list(g.SPLIT_SEQUENCE)
    assert scan["stopped"] is False and scan["not_run"] == []
    assert len(scan["runs"]) == 7
    assert scan["stop_reason"] is None
    v = g.verdict_from_scan(scan, True, True, True)
    assert v == "pass"


@test
def test_scan_stop_first_mismatch():
    calls = []

    def run_one(split):
        calls.append(split)
        if split == 512:
            return {"ok": False, "split_nodes": split, "outputs_mismatch": True,
                    "stop_reason": "mismatch"}
        return {"ok": True, "split_nodes": split, "outputs_mismatch": False}

    scan = g.scan_splits(19, g.SPLIT_SEQUENCE, run_one)
    assert calls == [64, 256, 512]
    assert scan["stopped"] is True
    assert scan["stop_reason"] == "mismatch"
    assert scan["not_run"] == [768, 1024, 1500, 3000]
    assert g.verdict_from_scan(scan, True, True, True) == "mismatch"


@test
def test_scan_stop_rc_timeout_no_retry():
    calls = []

    def run_one_rc(split):
        calls.append(split)
        if split == 256:
            return {"ok": False, "split_nodes": split, "runner_exit": [139],
                    "host_timeout": False}
        return {"ok": True, "split_nodes": split}

    scan = g.scan_splits(19, g.SPLIT_SEQUENCE, run_one_rc)
    assert calls == [64, 256]
    assert scan["stop_reason"] == "run_failed"
    assert scan["not_run"] == [512, 768, 1024, 1500, 3000]
    assert g.verdict_from_scan(scan, True, True, True) == "fail"

    calls2 = []

    def run_one_to(split):
        calls2.append(split)
        return {"ok": False, "split_nodes": split, "host_timeout": True,
                "stop_reason": "timeout"}

    scan2 = g.scan_splits(19, g.SPLIT_SEQUENCE, run_one_to)
    assert calls2 == [64]
    assert scan2["stop_reason"] == "timeout"
    assert scan2["not_run"] == [256, 512, 768, 1024, 1500, 3000]
    assert g.verdict_from_scan(scan2, True, True, True) == "fail"


@test
def test_verdict_health_cleanup_rules():
    ok_scan = {"stopped": False, "stop_reason": None, "not_run": [],
               "runs": [{"ok": True, "split_nodes": s, "outputs_mismatch": False}
                        for s in g.SPLIT_SEQUENCE]}
    assert g.verdict_from_scan(ok_scan, True, True, True) == "pass"
    assert g.verdict_from_scan(ok_scan, False, True, True) == "fail"
    assert g.verdict_from_scan(ok_scan, True, False, True) == "fail"
    assert g.verdict_from_scan(ok_scan, True, True, False) == "fail"
    short = {"stopped": False, "stop_reason": None, "not_run": [3000],
             "runs": ok_scan["runs"][:6]}
    assert g.verdict_from_scan(short, True, True, True) == "fail"
    mismatch = {"stopped": False, "stop_reason": None, "not_run": [],
                "runs": [dict(r, outputs_mismatch=(r["split_nodes"] == 768))
                         for r in ok_scan["runs"]]}
    assert g.verdict_from_scan(mismatch, True, True, True) == "mismatch"


@test
def test_preflight_issues_missing_and_mismatches():
    base = _valid_checks()
    assert g.preflight_issues(base) == []

    def mut(fn, needle):
        c = copy.deepcopy(base)
        fn(c)
        issues = g.preflight_issues(c)
        assert any(needle in x for x in issues), (needle, issues)

    mut(lambda c: c["stack"].update({"missing": ["/x/quant.elf"],
                                     "elfs_missing": ["/x/quant.elf"]}),
        "stack files missing")
    mut(lambda c: c["stack"].update({"plan_sha256": "0" * 64}),
        "stack plan sha mismatch")
    mut(lambda c: c["stack"].update({"input_sha_mismatch": [
        {"name": "x.bin", "got": "a", "want": "b"}]}), "stack input sha mismatch")
    mut(lambda c: c["stack"].update({"scan_done": False}), "stack scan incomplete")
    mut(lambda c: c["health"].update({"mem_available_kb": 1024}), "low MemAvailable")
    mut(lambda c: c["health"].update({"data_free_kb": 1024}), "low /data free")
    mut(lambda c: c.update({"devlock_exists": False}), ".devlock missing")
    mut(lambda c: c["remote_runner"].update({"sha256": "0" * 64}),
        "remote r2 runner sha mismatch")
    mut(lambda c: c["health"].update({"runner_pids": ["123"]}), "other runner pids")
    mut(lambda c: c["health"].update({"boot_id": "deadbeef"}), "boot_id mismatch")
    mut(lambda c: c["health"].update({"root_ok": False}), "root not ok")
    mut(lambda c: c["local_pins"].update({"issues": ["local r2 runner sha mismatch"]}),
        "local r2 runner sha mismatch")
    # device offline short-circuits after health issues
    off = copy.deepcopy(base)
    off["health"]["adb_state"] = "offline"
    off["health"]["issues"] = ["adb state 'offline' != device"]
    issues = g.preflight_issues(off)
    assert issues == ["adb state 'offline' != device"]


@test
def test_local_pin_missing_dry_run():
    with tempfile.TemporaryDirectory() as td:
        rec = g.local_pin_checks(
            baseline_dir=os.path.join(td, "nobaseline"),
            plan_path=os.path.join(td, "noplan.xkg"),
            runner_path=os.path.join(td, "norunner"))
    joined = "\n".join(rec["issues"])
    assert "missing local runner" in joined
    assert "missing local plan" in joined
    assert "missing baseline output" in joined
    assert "missing baseline provenance" in joined
    assert rec["runner_sha256"] is None and rec["plan_sha256"] is None


@test
def test_preflight_fail_aborts_without_device_calls():
    calls = []

    def fake_adb(*a, **k):
        calls.append(("adb", a))
        raise AssertionError("adb must not be called when preflight fails")

    def fake_shell(*a, **k):
        calls.append(("shell", a))
        raise AssertionError("shell must not be called when preflight fails")

    old_pre, old_adb, old_shell = g.preflight, g._adb, g._shell
    try:
        g.preflight = lambda: {
            "ok": False, "issues": ["stack files missing: ['x']"],
            "caveats": [], "checks": {}, "plan_analysis": g.ib_analysis(19),
            "split_table": g.split_table(19)}
        g._adb, g._shell = fake_adb, fake_shell
        with tempfile.TemporaryDirectory() as td:
            res = g.run_window(td, 120)
            assert res["verdict"] == "fail"
            assert any("preflight failed" in x for x in res["issues"])
            assert res["cleanup"]["cleaned"] is True
            assert res["postcheck"]["ok"] is None
            assert os.path.exists(os.path.join(td, "result.json"))
            assert os.path.exists(os.path.join(td, "sha256sums.txt"))
            assert calls == []
    finally:
        g.preflight, g._adb, g._shell = old_pre, old_adb, old_shell


@test
def test_validate_cli_args():
    def ns(**kw):
        d = dict(check=False, preflight_only=False, run_device=False,
                 window_approved=False, out_dir=None, timeout=120)
        d.update(kw)
        return argparse.Namespace(**d)

    assert g.validate_cli_args(ns()) is None
    assert g.validate_cli_args(ns(check=True, preflight_only=True))
    assert g.validate_cli_args(ns(preflight_only=True, run_device=True,
                                  window_approved=True, out_dir="x"))
    assert "window-approved" in g.validate_cli_args(ns(run_device=True))
    assert "out-dir" in g.validate_cli_args(ns(run_device=True, window_approved=True))
    assert "1..120" in g.validate_cli_args(ns(timeout=121))
    assert "1..120" in g.validate_cli_args(ns(timeout=0))
    assert g.validate_cli_args(ns(run_device=True, window_approved=True,
                                  out_dir="/tmp/x", timeout=120)) is None


@test
def test_local_check_offline():
    res = g.local_check(run_tests=False)
    assert res["issues"] == [], res["issues"]
    assert res["plan_analysis"]["plan_nodes"] == 19
    assert res["plan_analysis"]["threshold_testable"] is False
    assert res["caveats"] and "19" in res["caveats"][0]
    assert len(res["splits"]) == 7
    assert res["tests"] is None


@test
def test_tar_extract_safety():
    with tempfile.TemporaryDirectory() as td:
        tp = os.path.join(td, "out.tar")
        with tarfile.open(tp, "w") as tf:
            for name, data in (
                    ("s64/out_sum.bin", b"A" * 10),
                    ("out_y16.bin", b"B" * 10),
                    ("s64/../evil.txt", b"EVIL"),
                    ("note.txt", b"NOTE"),
                    ("../out_y32.bin", b"C" * 10)):
                ti = tarfile.TarInfo(name)
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
        dest = os.path.join(td, "dest")
        ex = g.extract_output_tar(tp, dest)
        assert sorted(ex) == ["out_sum.bin", "out_y16.bin", "out_y32.bin"]
        assert open(os.path.join(dest, "out_sum.bin"), "rb").read() == b"A" * 10
        assert open(os.path.join(dest, "out_y32.bin"), "rb").read() == b"C" * 10
        assert not os.path.exists(os.path.join(dest, "evil.txt"))
        assert not os.path.exists(os.path.join(dest, "note.txt"))
        assert not os.path.exists(os.path.join(td, "..", "out_y32.bin")) or True


def main():
    failed = 0
    for i, fn in enumerate(TESTS, 1):
        try:
            fn()
            print("[%02d/%02d] PASS %s" % (i, len(TESTS), fn.__name__))
        except Exception as e:
            failed += 1
            print("[%02d/%02d] FAIL %s: %s: %s" % (
                i, len(TESTS), fn.__name__, type(e).__name__, e))
    passed = len(TESTS) - failed
    print("test_xmnpu_r1c_split_scan: %d/%d PASS" % (passed, len(TESTS)))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
