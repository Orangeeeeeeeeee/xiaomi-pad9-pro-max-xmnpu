#!/usr/bin/env python3
"""Host-side runner lifecycle tests (Phase A.4)."""
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_xmnpu_kgraph_runner_cli as base

SRC = base.SRC


def build(tmp: Path):
    mock_c = tmp / "mock_libxnumd.c"
    mock_c.write_text(base.MOCK_LIB_C)
    mock_so = tmp / "libmockxnumd.so"
    base.run(["g++", "-shared", "-fPIC", "-O2", "-o", str(mock_so), str(mock_c)])
    runner = tmp / "xmnpu_kgraph_run_host"
    base.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", str(SRC), "-ldl", "-o",
              str(runner)])
    elf = tmp / "dummy.elf"
    elf.write_bytes(b"\x7fELF" + b"\0" * 124)
    inp = tmp / "in.bin"
    inp.write_bytes(bytes((i * 37 + 11) & 0xff for i in range(16)))

    seed_plan = tmp / "r2m_plan.xkg"
    seed_plan.write_text(
        "buf in 16 in\n"
        "buf out 16 out\n"
        "buf tmp 16 zero\n"
        "node n0 dummy.elf k0 arg=ptr:in arg=ptr:out\n"
        "node n1 dummy.elf k2 arg=ptr:tmp\n")
    seed_base = [str(runner), "--lib", str(mock_so), "--elf-dir", str(tmp),
                 "--plan", str(seed_plan), "--in-file", "in:" + str(inp)]

    r1_plan = tmp / "r1_plan.xkg"
    r1_plan.write_text(
        "buf tmp 16 zero\n"
        "buf out 16 out\n"
        "node n0 dummy.elf k2 arg=ptr:tmp\n"
        "node n1 dummy.elf k0 arg=ptr:tmp arg=ptr:out deps=n0\n"
        "edge n0 n1\n")
    base_r1 = [str(runner), "--lib", str(mock_so), "--elf-dir", str(tmp),
               "--plan", str(r1_plan)]
    return runner, mock_so, inp, seed_base, base_r1


def test_frames_success_r2p_markers_teardown(tmp, seed_base, inp):
    out_list = tmp / "lifecycle_out_list.txt"
    out_list.write_text("out %s\n" % (tmp / "lifecycle" / "frame{frame}" / "frame{frame}_out.bin"))
    stats = tmp / "stats_lifecycle.json"
    env = dict(os.environ)
    env["MOCK_EMULATE"] = "1"
    env["MOCK_STATS_PATH"] = str(stats)
    p = base.run(seed_base + ["--out-list", str(out_list), "--frames", "2",
                             "--reuse-stream", "--reuse-progress", "--timing", "--quiet",
                             "--split-nodes", "1", "--frame-seed", "42"], env=env)
    assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)
    for k in range(2):
        got = (tmp / "lifecycle" / ("frame%d" % k) / ("frame%d_out.bin" % k)).read_bytes()
        assert got == base.seeded_in_bytes(42 + k, str(inp), 16), (k, got.hex())
    assert "R2P frame=0 input seed=42 mode=seeded preloaded=0" in p.stderr
    assert "R2P frame=1 input seed=43 mode=seeded preloaded=0" in p.stderr
    for k in range(2):
        assert ("R2P frame=%d done rc=0" % k) in p.stderr
    assert "R2P frames done ok=2 requested=2 rc=0" in p.stderr
    r2p = [ln for ln in p.stderr.splitlines() if ln.startswith("R2P ")]
    assert r2p[-1] == "R2P end frames_ok=2 requested=2 rc=0", r2p[-3:]
    st = base.read_mock_stats(stats)
    assert st["g_create"] == 4 and st["g_add"] == 4 and st["g_inst"] == 4
    assert st["g_launch"] == 4 and st["g_destroy"] == 4 and st["exec_destroy"] == 4
    assert st["mem_alloc"] == 3 and st["mem_free"] == 3
    assert st["mod_loads"] == 1 and st["mod_unloads"] == 1
    print("PASS test_frames_success_r2p_markers_teardown")


def test_budget_rejection(tmp, base_r1):
    stats = tmp / "stats_budget_lifecycle.json"
    env = dict(os.environ)
    env["MOCK_STATS_PATH"] = str(stats)
    env["MOCK_EMULATE"] = "1"
    p = base.run(base_r1 + ["--out-file", "out:" + str(tmp / "r1_b_{frame}.bin"),
                           "--reuse", "2", "--reuse-fd-budget", "1",
                           "--reuse-progress", "--timing"], check=False, env=env)
    assert p.returncode == 12, (p.returncode, p.stdout, p.stderr)
    assert "reuse handle budget exceeded before segment 0" in p.stderr
    assert "budget_refused" in p.stderr
    assert "budget" not in p.stdout.lower()
    st = base.read_mock_stats(stats)
    assert st["g_create"] == 1 and st["g_add"] == 2
    assert st["g_inst"] == 0 and st["g_launch"] == 0 and st["exec_destroy"] == 0
    assert st["g_destroy"] == 1
    assert st["mem_alloc"] == 2 and st["mem_free"] == 2
    assert st["mod_loads"] == 1 and st["mod_unloads"] == 1
    assert not list(tmp.glob("r1_b_*_0.bin"))
    print("PASS test_budget_rejection")


def test_instantiate_failure_cleanup(tmp, seed_base):
    out_list = tmp / "inst_fail_out_list.txt"
    out_list.write_text("out %s\n" % (tmp / "instfail" / "frame{frame}" / "frame{frame}_out.bin"))
    stats = tmp / "stats_inst_fail.json"
    env = dict(os.environ)
    env["MOCK_STATS_PATH"] = str(stats)
    env["MOCK_FAIL_INSTANTIATE_AT"] = "3"
    p = base.run(seed_base + ["--out-list", str(out_list), "--frames", "2",
                             "--reuse-stream", "--reuse-progress", "--timing",
                             "--split-nodes", "1", "--frame-seed", "5"],
                check=False, env=env)
    assert p.returncode == 7, (p.returncode, p.stdout, p.stderr)
    assert "R2P frame=1 launch done rc=7" in p.stderr
    assert "R2P frames done ok=1 requested=2 rc=7" in p.stderr
    r2p = [ln for ln in p.stderr.splitlines() if ln.startswith("R2P ")]
    assert r2p[-1] == "R2P end frames_ok=1 requested=2 rc=7", r2p[-3:]
    st = base.read_mock_stats(stats)
    assert st["g_create"] == 3 and st["g_add"] == 3 and st["g_inst"] == 3
    assert st["g_launch"] == 2 and st["g_destroy"] == 3
    assert st["exec_destroy"] == 2
    assert st["mem_alloc"] == 3 and st["mem_free"] == 3
    assert st["mod_loads"] == 1 and st["mod_unloads"] == 1
    assert (tmp / "instfail" / "frame0" / "frame0_out.bin").exists()
    assert not (tmp / "instfail" / "frame1").exists()
    print("PASS test_instantiate_failure_cleanup")


def test_launch_failure_cleanup(tmp, seed_base):
    out_list = tmp / "launch_fail_out_list.txt"
    out_list.write_text("out %s\n" % (tmp / "launchfail" / "frame{frame}" / "frame{frame}_out.bin"))
    stats = tmp / "stats_launch_fail.json"
    env = dict(os.environ)
    env["MOCK_STATS_PATH"] = str(stats)
    env["MOCK_FAIL_LAUNCH_AT"] = "3"
    p = base.run(seed_base + ["--out-list", str(out_list), "--frames", "2",
                             "--reuse-stream", "--reuse-progress", "--timing",
                             "--split-nodes", "1", "--frame-seed", "5"],
                check=False, env=env)
    assert p.returncode == 8, (p.returncode, p.stdout, p.stderr)
    assert "R2P frame=0 done rc=0" in p.stderr
    assert "R2P frame=1 launch done rc=8" in p.stderr
    assert "R2P frames done ok=1 requested=2 rc=8" in p.stderr
    r2p = [ln for ln in p.stderr.splitlines() if ln.startswith("R2P ")]
    assert r2p[-1] == "R2P end frames_ok=1 requested=2 rc=8", r2p[-3:]
    st = base.read_mock_stats(stats)
    assert st["g_create"] == 3 and st["g_add"] == 3 and st["g_inst"] == 3
    assert st["g_launch"] == 3 and st["g_destroy"] == 3
    assert st["exec_destroy"] == 3
    assert st["mem_alloc"] == 3 and st["mem_free"] == 3
    assert st["mod_loads"] == 1 and st["mod_unloads"] == 1
    assert (tmp / "launchfail" / "frame0" / "frame0_out.bin").exists()
    assert not (tmp / "launchfail" / "frame1").exists()
    print("PASS test_launch_failure_cleanup")


def _space_free_tmp_root():
    """Pick a writable space-free dir for the out-list fixture.

    The runner's list parser treats whitespace as the separator, so a TMPDIR
    containing spaces would truncate the generated --out-list paths.  This is
    a property of the fixture, not of the runner under test: keep the fixture
    in a space-free directory instead of weakening the parser assertions.
    """
    for cand in ("/tmp", "/var/tmp"):
        if os.path.isdir(cand) and os.access(cand, os.W_OK) and " " not in cand:
            return cand
    fallback = tempfile.gettempdir()
    if " " not in fallback:
        return fallback
    raise AssertionError("no space-free writable temp dir for out-list fixture")


def main():
    assert SRC.exists(), SRC
    tmp = Path(tempfile.mkdtemp(prefix="xmnpu_kgraph_lifecycle_test_",
                                dir=_space_free_tmp_root()))
    try:
        runner, mock_so, inp, seed_base, base_r1 = build(tmp)
        test_frames_success_r2p_markers_teardown(tmp, seed_base, inp)
        test_budget_rejection(tmp, base_r1)
        test_instantiate_failure_cleanup(tmp, seed_base)
        test_launch_failure_cleanup(tmp, seed_base)
        print("test_xmnpu_kgraph_runner_lifecycle: 4/4 PASS")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
