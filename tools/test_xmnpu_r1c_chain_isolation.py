#!/usr/bin/env python3
"""Host/offline tests for the R1c IB-chain isolation stack and device gate.

No adb/device access is performed.  Run:
    tools/mlvenv/bin/python tools/test_xmnpu_r1c_chain_isolation.py
"""
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[1]
GATE_PATH = WS / "artifacts" / "xmnpu" / "p3fusion" / "r1c_chain_isolation_device.py"
STACK = WS / "artifacts" / "xmnpu" / "p3fusion" / "r1c_chain_isolation"
BUILD_PATH = STACK / "build_chain_stack.py"

spec = importlib.util.spec_from_file_location("r1c_chain_gate", str(GATE_PATH))
G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_stack_pins():
    for rname, local, want_sha, want_bytes in G.REMOTE_STACK_FILES:
        assert os.path.exists(local), local
        assert sha(local) == want_sha, (rname, sha(local), want_sha)
        if want_bytes is not None:
            assert os.path.getsize(local) == want_bytes, rname
    assert sha(G.LOCAL_ONNX) == G.ONNX_SHA
    assert sha(G.LOCAL_Y) == G.Y_SHA
    assert sha(G.LOCAL_R2) == G.R2_SHA
    assert sha(G.LOCAL_ELF) == G.ELF_SHA
    pins = G.local_pin_checks()
    assert pins["issues"] == [], pins["issues"]


def test_onnx_structure_and_determinism():
    import onnx
    m = onnx.load(str(G.LOCAL_ONNX))
    ops = [n.op_type for n in m.graph.node]
    assert len(ops) == 1500 and set(ops) == {"Add"}, (len(ops), set(ops))
    assert len(m.graph.initializer) == 1
    init = m.graph.initializer[0]
    assert init.name == "c" and list(init.dims) == [1, 512]
    # ONNX I/O is FLOAT16 (TensorProto.FLOAT16 == 10).
    assert m.graph.input[0].type.tensor_type.elem_type == 10
    assert m.graph.output[0].type.tensor_type.elem_type == 10
    assert [d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim] == [1, 512]
    assert [d.dim_value for d in m.graph.output[0].type.tensor_type.shape.dim] == [1, 512]
    # Rebinding build_onnx must reproduce the exact pinned ONNX bytes.
    bspec = importlib.util.spec_from_file_location("chain_builder", str(BUILD_PATH))
    B = importlib.util.module_from_spec(bspec)
    bspec.loader.exec_module(B)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "rebuild.onnx"
        B.build_onnx(p)
        assert sha(p) == G.ONNX_SHA, "builder ONNX not deterministic"


def test_plan_structure_and_buffers():
    bufs, nodes, edges = G._load_plan_local(G.LOCAL_PLAN)
    assert (nodes, edges, len(bufs)) == (1500, 1499, 1502), (nodes, edges, len(bufs))
    assert bufs["x"] == {"size": 9216, "init": "in"}
    assert bufs["c"] == {"size": 9216, "init": "in"}
    assert bufs["y"] == {"size": 4096, "init": "out"}
    assert len([n for n in bufs if n.startswith("a")]) == 1499


def test_expected_output_numpy_recompute():
    xb = Path(G.LOCAL_X).read_bytes()
    cb = Path(G.LOCAL_C).read_bytes()
    yb = Path(G.LOCAL_Y).read_bytes()
    assert len(xb) == len(cb) == 9216 and len(yb) == 4096
    assert xb[1024:] == b"\x00" * 8192
    assert cb[1024:] == b"\x00" * 8192
    x = np.frombuffer(xb[:1024], dtype=np.float16)
    c = np.frombuffer(cb[:1024], dtype=np.float16)
    acc = x.copy()
    for _ in range(1500):
        acc = (acc + c).astype(np.float16)
    assert acc.tobytes() == yb[:1024]
    assert yb[1024:] == b"\x55" * 3072
    exact = (x.astype(np.float64) + 1500 * 0.0625).astype(np.float16).reshape(1, -1)
    assert np.array_equal(acc.reshape(1, -1), exact)
    assert np.all(np.isfinite(acc)) and float(np.max(acc)) < 128.0


def test_builder_numeric_bytes():
    bspec = importlib.util.spec_from_file_location("chain_builder2", str(BUILD_PATH))
    B = importlib.util.module_from_spec(bspec)
    bspec.loader.exec_module(B)
    xb, cb, yb = B.build_numeric()
    assert xb == Path(G.LOCAL_X).read_bytes()[:1024]
    assert cb == Path(G.LOCAL_C).read_bytes()[:1024]
    assert yb == Path(G.LOCAL_Y).read_bytes()[:1024]


def test_meta_consistency():
    meta = json.loads(Path(G.LOCAL_META).read_text())
    assert meta["plan"]["sha256"] == G.PLAN_SHA
    assert meta["plan"]["bytes"] == G.PLAN_BYTES
    assert meta["plan"]["nodes"] == 1500 and meta["plan"]["edges"] == 1499
    assert meta["onnx"]["sha256"] == G.ONNX_SHA
    assert meta["kernel"]["elf_sha256"] == G.ELF_SHA
    assert meta["kernel"]["get_kernel_ib_bytes"] == 264
    assert meta["files"]["input_x.bin"]["sha256"] == G.X_SHA
    assert meta["files"]["input_c.bin"]["sha256"] == G.C_SHA
    assert meta["files"]["expected_y.bin"]["sha256"] == G.Y_SHA
    assert meta["expected_scan"]["splits"] == list(G.SPLIT_SEQUENCE)
    assert meta["expected_scan"]["expected_first_failure"] == 512
    assert meta["ib_chain_model"]["threshold_bytes"] == 114688


def test_ib_split_model():
    pa = G.plan_analysis()
    assert pa["threshold_testable"] is True
    assert pa["total_ib_est_bytes_single_segment"] == 396000
    assert pa["total_ib_min_bytes_single_segment"] == 204000
    assert pa["min_chains_est"] == 4 and pa["min_chains_lower_bound"] == 2
    assert pa["first_predicted_cross_split"] == 512
    rows = {r["split_nodes"]: r for r in pa["splits"]}
    assert rows[256]["segments"] == 6 and rows[256]["max_segment_nodes"] == 256
    assert rows[256]["expected_outcome_actual_ib"] == "match_expected"
    assert rows[256]["crosses_chain_threshold_actual_ib"] is False
    for s, nseg, mx in ((512, 3, 512), (768, 2, 768), (1024, 2, 1024),
                        (1500, 1, 1500), (2048, 1, 1500), (3000, 1, 1500)):
        assert rows[s]["segments"] == nseg, (s, rows[s]["segments"], nseg)
        assert rows[s]["max_segment_nodes"] == mx, (s, rows[s]["max_segment_nodes"], mx)
        assert rows[s]["expected_outcome_actual_ib"] == "mismatch_expected"
    assert rows[768]["crosses_chain_threshold_min_ib"] is False
    assert rows[1024]["crosses_chain_threshold_min_ib"] is True
    assert pa["single_segment_split_3000"]["chains_est"] == 4


def test_runner_args():
    base = G.build_runner_args("baseline")
    assert base[:8] == ["--plan", "../plan.xkg", "--elf-dir", "..",
                        "--in-file", "x:../x.bin", "--in-file", "c:../c.bin"]
    assert "y:baseline/out_y.bin" in base
    for flag in ("--reuse-stream", "--reuse-progress", "--timing", "--quiet",
                 "--no-inspect", "--split-nodes"):
        assert flag in base, flag
    assert base[base.index("--reuse") + 1] == "1"
    assert base[base.index("--split-nodes") + 1] == "3000"
    assert "--reuse-subgraph" not in base
    scan = G.build_runner_args("scan", 512)
    assert "y:s512/out_y.bin" in scan
    assert "--reuse-subgraph" in scan and "--reuse-stream" not in scan
    assert scan[scan.index("--split-nodes") + 1] == "512"
    assert scan[scan.index("--reuse") + 1] == "1"
    for flag in ("--reuse-progress", "--timing", "--quiet", "--no-inspect"):
        assert flag in scan
    try:
        G.build_runner_args("bogus", 1)
        raise AssertionError("bogus kind accepted")
    except ValueError:
        pass


def test_device_shell_lock_timeout():
    sh = G.build_device_shell("/data/local/tmp/fsr4_npu/xmnpu/fsr402_chain1500/run_x",
                              "s512/out_y.bin", G.build_runner_args("scan", 512), 120)
    assert "flock -x 0" in sh
    assert "0< /data/local/tmp/fsr4_npu/.devlock" in sh
    assert "timeout 120 " in sh and G.REMOTE_R2 in sh
    assert "cd /data/local/tmp/fsr4_npu/xmnpu/fsr402_chain1500/run_x" in sh
    assert "LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64" in sh
    assert "RUNNER_EXIT=" in sh and "s512/out_y.bin" in sh
    assert "su -c " in sh


def test_parse_runner_log():
    r1p = "\n".join([
        "R1P prepare start nodes=1500 edges=1499",
        "R1P seg=0 start=0 len=256 subgraph_created",
        "R1P seg=0 instantiated rc=0 exec=0x1 ms=1.0",
        "R1P seg=1 start=256 len=256 subgraph_created",
        "R1P seg=1 instantiated rc=0 exec=0x2 ms=1.1",
        "R1P frame launch done rc=0 ms=10",
        "RUNNER_EXIT=0",
    ])
    p = G.parse_runner_log(r1p)
    assert p["runner_exit"] == [0]
    assert p["marker_segments"] == [0, 1] and p["marker_segment_count"] == 2
    assert p["instantiated_rc0_count"] == 2 and p["instantiated_all_rc0"] is True
    assert p["launch_done_rc0_count"] == 1 and p["launch_done_all_rc0"] is True
    assert p["marker_families"] == ["R1P"]
    bad = r1p.replace("R1P seg=1 instantiated rc=0", "R1P seg=1 instantiated rc=7")
    q = G.parse_runner_log(bad)
    assert q["instantiated_all_rc0"] is False and q["instantiated_rc0_count"] == 1
    r2 = "\n".join([
        "R2P frame seg=0 instantiated rc=0 exec=0x1 ms=2.0",
        "R2P frame launch done rc=0 ms=3.0",
        "RUNNER_EXIT=0",
    ])
    r = G.parse_runner_log(r2)
    assert r["marker_families"] == ["R2P"] and r["launch_done_all_rc0"] is True
    assert r["marker_segments"] == [0] and r["instantiated_rc0_count"] == 1
    empty = G.parse_runner_log("")
    assert empty["last_marker"] is None and empty["instantiated_ok"] is False
    assert empty["launch_done_ok"] is False and empty["runner_exit"] == []


def test_compare_bytes():
    with tempfile.TemporaryDirectory() as td:
        exp = Path(td) / "expected_y.bin"
        got = Path(td) / "got.bin"
        data = Path(G.LOCAL_Y).read_bytes()
        exp.write_bytes(data)
        got.write_bytes(data)
        c = G.compare_bytes(str(exp), str(got))
        assert c["ok"] is True and c["first_mismatch_offset"] is None
        assert c["mismatch_bytes"] == 0 and c["got_sha256"] == G.Y_SHA
        assert c["got_fnv64"] == c["expected_fnv64"]
        mut = bytearray(data)
        mut[1024] = 0x00
        mut[2000] ^= 0xFF
        got.write_bytes(bytes(mut))
        c2 = G.compare_bytes(str(exp), str(got))
        assert c2["ok"] is False
        assert c2["first_mismatch_offset"] == 1024 and c2["mismatch_bytes"] == 2
        got.write_bytes(data[:-1])
        c3 = G.compare_bytes(str(exp), str(got))
        assert c3["ok"] is False and c3["got_bytes"] == 4095
        assert c3["first_mismatch_offset"] == 4095


def _ok_run(split, mismatch=False):
    return {"split_nodes": split, "run_ok": True, "outputs_mismatch": mismatch}


def test_classify_scan():
    pa = G.plan_analysis()
    r = G.classify_scan(pa, [_ok_run(256, False), _ok_run(512, True)], False)
    assert r["first_mismatch_split"] == 512 and r["hypothesis_reproduced"] is True
    assert r["outcome"] == "mismatch_expected"
    r = G.classify_scan(pa, [_ok_run(s, False) for s in G.SPLIT_SEQUENCE], True)
    assert r["first_mismatch_split"] is None and r["hypothesis_reproduced"] is False
    assert r["outcome"] == "not_reproduced"
    r = G.classify_scan(pa, [_ok_run(256, True)], False)
    assert r["first_mismatch_split"] == 256 and r["hypothesis_reproduced"] is False
    assert r["unexpected_early_mismatch"] is True and r["outcome"] == "mismatch_unexpected"
    r = G.classify_scan(pa, [{"split_nodes": 256, "run_ok": False,
                              "outputs_mismatch": None}], False)
    assert r["outcome"] == "run_failed" and r["hypothesis_reproduced"] is False
    r = G.classify_scan(pa, [_ok_run(256, False)], False)
    assert r["outcome"] == "partial" and r["hypothesis_reproduced"] is False


def test_verdict_matrix():
    st = {"first_mismatch_split": 512, "hypothesis_reproduced": True}
    ok_b = {"run_ok": True, "outputs_mismatch": False}
    bad_b = {"run_ok": True, "outputs_mismatch": True}
    runs_match = [_ok_run(256, False)]
    runs_mismatch = [_ok_run(256, False), _ok_run(512, True)]
    assert G.verdict_for_window(False, ok_b, runs_match, st, True, True, False) == "fail"
    assert G.verdict_for_window(True, {"run_ok": False}, [], st, True, True, False) == "fail"
    assert G.verdict_for_window(True, bad_b, [], st, True, True, False) == "baseline_mismatch"
    assert G.verdict_for_window(True, ok_b, runs_match, st, True, True, False) == "mismatch"
    assert G.verdict_for_window(True, ok_b, runs_match, {"first_mismatch_split": 512},
                                True, True, False) == "mismatch"
    assert G.verdict_for_window(True, ok_b, runs_mismatch, {"first_mismatch_split": 512},
                                True, True, False) == "mismatch"
    assert G.verdict_for_window(True, ok_b, runs_match, {"first_mismatch_split": None},
                                True, True, True) == "not_reproduced"
    assert G.verdict_for_window(True, ok_b, runs_match, {"first_mismatch_split": None},
                                False, True, True) == "fail"
    assert G.verdict_for_window(True, ok_b, runs_match, {"first_mismatch_split": None},
                                True, False, True) == "fail"
    assert G.verdict_for_window(True, ok_b, [{"split_nodes": 256, "run_ok": False}],
                                {"first_mismatch_split": None}, True, True, False) == "fail"


def test_validate_cli_args():
    class A:
        check = False
        preflight_only = False
        run_device = True
        window_approved = False
        out_dir = None
        timeout = 120
    a = A()
    assert "without --window-approved" in G.validate_cli_args(a)
    a.window_approved = True
    assert "requires --out-dir" in G.validate_cli_args(a)
    with tempfile.TemporaryDirectory() as td:
        Path(td, "x.txt").write_text("x")
        a.out_dir = td
        assert "not empty" in G.validate_cli_args(a)
        empty = tempfile.mkdtemp()
        a.out_dir = empty
        assert G.validate_cli_args(a) is None
        os.rmdir(empty)
    a.timeout = 121
    a.out_dir = tempfile.mkdtemp()
    assert "timeout must be" in G.validate_cli_args(a)
    a.timeout = 120
    a.run_device = False
    a.preflight_only = True
    a.check = True
    assert "cannot be combined" in G.validate_cli_args(a)
    a.check = False
    a.run_device = True
    assert "mutually exclusive" in G.validate_cli_args(a)
    os.rmdir(a.out_dir)


def test_local_check_offline():
    res = G.local_check(run_tests=False)
    assert res["issues"] == [], res["issues"]
    assert res["plan_analysis"]["threshold_testable"] is True
    assert res["tests"] is None


def test_no_device_without_approval():
    # Must refuse before touching adb; use a bogus ADB to prove no invocation needed.
    env = dict(os.environ)
    env["ADB"] = "/nonexistent/adb-should-not-run"
    for args in (["--run-device"], ["--run-device", "--out-dir", "/tmp/nope"],
                 ["--check", "--run-device"]):
        r = subprocess.run([sys.executable, str(GATE_PATH)] + args,
                           capture_output=True, text=True, env=env, timeout=30)
        assert r.returncode == 2, (args, r.returncode, r.stderr)
        assert "adb" not in (r.stderr or "").lower()


def test_safe_tar_extract():
    import tarfile
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        tar = tdp / "x.tar"
        payload = tdp / "out_y.bin"
        payload.write_bytes(b"hello")
        with tarfile.open(tar, "w") as tf:
            tf.add(str(payload), arcname="s256/out_y.bin")
        got = G._extract_one_from_tar(str(tar), str(tdp / "out"),
                                      "out_y.bin")
        assert got is None or Path(got).read_bytes() == b"hello"
        dest = tdp / "out"
        dest.mkdir()
        got = G._extract_one_from_tar(str(tar), str(dest), "out_y.bin")
        assert got and Path(got).read_bytes() == b"hello"
        # Wrong basename must not extract anything.
        assert G._extract_one_from_tar(str(tar), str(dest), "other.bin") is None


def test_gate_help_and_compile():
    compile(Path(GATE_PATH).read_text(), str(GATE_PATH), "exec")
    r = subprocess.run([sys.executable, str(GATE_PATH), "--help"],
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 0 and "--preflight-only" in r.stdout
    assert "--run-device" in r.stdout and "--window-approved" in r.stdout


def main():
    tests = [(k, v) for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    failed = []
    for name, fn in tests:
        try:
            fn()
            print("PASS %s" % name)
        except Exception as e:
            import traceback
            failed.append((name, e))
            print("FAIL %s: %s: %s" % (name, type(e).__name__, e))
            traceback.print_exc()
    print("test_xmnpu_r1c_chain_isolation: %d/%d %s" % (
        len(tests) - len(failed), len(tests), "PASS" if not failed else "FAIL"))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
