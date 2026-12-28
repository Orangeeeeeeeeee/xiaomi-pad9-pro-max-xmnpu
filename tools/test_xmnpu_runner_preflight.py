import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(ROOT, "tools")
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import xmnpu_compile as XC
import xmnpu_runner_preflight as RP


def _plan(n: int) -> str:
    lines = ["buf a 16 in", "buf b 16 out"]
    for i in range(n):
        lines.append("node n%d elf arg=u32:1 arg=tma:a:3:0:1x1" % i)
    return "\n".join(lines) + "\n"


def test_small_plan_no_segmentation():
    rep = RP.preflight(_plan(3), frames=1, open_fds=10)
    assert rep["ok"] is True and rep["rc"] == 0
    assert rep["segments"] == []
    assert rep["segment_count"] == 1
    assert "--split-nodes" not in rep["runner_command"]
    assert rep["handle_budget"]["status"] == "ok"
    assert "{frame}" in rep["runner_command"]


def test_forced_segmentation_and_command():
    rep = RP.preflight(_plan(4), split_nodes=2, frames=3, frame_seed=7,
                       open_fds=10, elf_dir="elfs", plan_name="p.xkg")
    assert rep["ok"] is True
    assert len(rep["segments"]) == 2
    assert rep["segments"][0]["nodes"] == 2
    assert rep["runner_args"] == ["--split-nodes", "2", "--no-inspect"]
    assert "--split-nodes 2 --no-inspect" in rep["runner_command"]
    assert "--frames 3" in rep["runner_command"]
    assert "--frame-seed 7" in rep["runner_command"]
    assert "--reuse-stream" in rep["runner_command"]
    assert "--out-file" in rep["runner_command"]
    assert "{frame}" in rep["runner_command"]
    assert rep["runner_argv"][rep["runner_argv"].index("--elf-dir") + 1] == "elfs"


def test_consistency_with_compile_segmentation():
    plan = _plan(5)
    seg = XC.compute_plan_segmentation(plan, split_nodes=2)
    rep = RP.preflight(plan, split_nodes=2)
    assert rep["segments"] == seg["segments"]
    assert rep["runner_args"] == seg["runner_args"]
    assert rep["plan"]["nodes"] == seg["plan_nodes"]
    assert rep["plan"]["arg_bytes_est"] == seg["plan_arg_bytes_est"]


def test_budget_exceeded_rc_12():
    rep = RP.preflight(_plan(4), split_nodes=2, open_fds=32700)
    assert rep["ok"] is False
    assert rep["rc"] == 12
    assert rep["handle_budget"]["status"] == "budget_exceeded"
    assert "handle budget exceeded" in " ".join(rep["issues"])


def test_budget_not_checked_without_open_fds():
    rep = RP.preflight(_plan(4), split_nodes=2)
    assert rep["ok"] is True
    assert rep["handle_budget"]["status"] == "not_checked"
    assert rep["handle_budget"]["open_fds"] is None


def test_reuse_subgraph_budget_need():
    rep = RP.preflight(_plan(4), split_nodes=2, reuse_stream=False,
                       reuse_subgraph=True, open_fds=10)
    assert rep["handle_budget"]["mode"] == "reuse_subgraph"
    assert rep["handle_budget"]["need"] == RP.SUBGRAPH_HANDLE_NEED
    assert "--reuse-subgraph" in rep["runner_command"]
    assert "--reuse-stream" not in rep["runner_command"]


def test_rlimit_budget():
    rep = RP.preflight(_plan(4), split_nodes=2, rlimit_nofile=1000, open_fds=950)
    assert rep["rc"] == 12
    assert rep["handle_budget"]["budget"] == 936


def test_invalid_frames():
    rep = RP.preflight(_plan(2), frames=0)
    assert rep["ok"] is False and rep["rc"] == 2
    assert any("frames" in x for x in rep["issues"])


def test_invalid_split_nodes():
    rep = RP.preflight(_plan(2), split_nodes=-1)
    assert rep["ok"] is False and rep["rc"] == 2


def test_mutually_exclusive_reuse_modes():
    rep = RP.preflight(_plan(2), reuse_stream=True, reuse_subgraph=True)
    assert rep["ok"] is False
    assert any("mutually exclusive" in x for x in rep["issues"])


def test_load_plan_from_file_and_dict():
    plan = _plan(2)
    d = tempfile.mkdtemp(prefix="kc_preflight_")
    path = os.path.join(d, "plan.xkg")
    with open(path, "w", encoding="utf-8") as f:
        f.write(plan)
    rep_file = RP.preflight(path)
    assert rep_file["plan"]["nodes"] == 2
    report = {"compiled": {"plan": plan}}
    rep_dict = RP.preflight(report)
    assert rep_dict["plan"]["nodes"] == 2
    json_path = os.path.join(d, "report.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f)
    rep_json = RP.preflight(json_path)
    assert rep_json["plan"]["nodes"] == 2


def test_custom_outputs_template():
    rep = RP.preflight(_plan(2), outputs=["p0_out", "p1_out"],
                       out_template="out/{name}_{frame}.bin")
    assert "p0_out:out/p0_out_{frame}.bin" in rep["runner_command"]
    assert "p1_out:out/p1_out_{frame}.bin" in rep["runner_command"]


def test_cli_json_and_budget():
    plan = _plan(4)
    d = tempfile.mkdtemp(prefix="kc_preflight_cli_")
    path = os.path.join(d, "plan.xkg")
    with open(path, "w", encoding="utf-8") as f:
        f.write(plan)
    out_json = os.path.join(d, "preflight.json")
    proc = subprocess.run(
        [sys.executable, os.path.join(TOOLS, "xmnpu_runner_preflight.py"), path,
         "--split-nodes", "2", "--frames", "2", "--frame-seed", "5",
         "--open-fds", "10", "--json", "--out", out_json],
        cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr[-2000:]
    doc = json.loads(proc.stdout)
    assert doc["ok"] is True
    assert doc["rc"] == 0
    assert os.path.exists(out_json)
    assert "{frame}" in doc["runner_command"]


def test_cli_budget_exit_12():
    plan = _plan(4)
    d = tempfile.mkdtemp(prefix="kc_preflight_cli2_")
    path = os.path.join(d, "plan.xkg")
    with open(path, "w", encoding="utf-8") as f:
        f.write(plan)
    proc = subprocess.run(
        [sys.executable, os.path.join(TOOLS, "xmnpu_runner_preflight.py"), path,
         "--split-nodes", "2", "--open-fds", "32700"],
        cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 12


def test_reuse_fd_budget_zero_means_unset():
    # C++ runner semantics: explicit 0 == unset -> rlimit/default fallback.
    assert RP._compute_reuse_fd_budget(reuse_fd_budget=0) == 32704
    assert RP._compute_reuse_fd_budget(rlimit_nofile=1000, reuse_fd_budget=0) == 936
    assert RP._compute_reuse_fd_budget(rlimit_nofile=128, reuse_fd_budget=0) == 64
    assert RP._compute_reuse_fd_budget(rlimit_nofile=129, reuse_fd_budget=0) == 65
    # None and positive overrides keep their previous behavior.
    assert RP._compute_reuse_fd_budget() == 32704
    assert RP._compute_reuse_fd_budget(rlimit_nofile=1000, reuse_fd_budget=512) == 512


def test_reuse_fd_budget_invalid_values():
    for bad in (-1, -32, 1.5, "5", True):
        try:
            RP._compute_reuse_fd_budget(reuse_fd_budget=bad)
        except RP.RunnerPreflightError:
            pass
        else:
            raise AssertionError("expected RunnerPreflightError for %r" % (bad,))


def test_preflight_reuse_fd_budget_zero_ok():
    rep = RP.preflight(_plan(4), reuse_fd_budget=0, open_fds=0)
    assert rep["ok"] is True and rep["rc"] == 0
    hb = rep["handle_budget"]
    assert hb["budget"] == 32704 and hb["status"] == "ok"
    rep2 = RP.preflight(_plan(4), reuse_fd_budget=0, rlimit_nofile=1000, open_fds=0)
    assert rep2["ok"] is True and rep2["rc"] == 0
    assert rep2["handle_budget"]["budget"] == 936


def test_preflight_reuse_fd_budget_negative_rejected():
    # preflight() propagates RunnerPreflightError for invalid budgets
    # (check_handle_budget re-validates; existing behavior preserved).
    try:
        RP.preflight(_plan(2), reuse_fd_budget=-1)
    except RP.RunnerPreflightError as exc:
        assert "reuse_fd_budget" in str(exc)
    else:
        raise AssertionError("expected RunnerPreflightError for reuse_fd_budget=-1")


if __name__ == "__main__":
    # Minimal local runner for direct execution.
    import types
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
