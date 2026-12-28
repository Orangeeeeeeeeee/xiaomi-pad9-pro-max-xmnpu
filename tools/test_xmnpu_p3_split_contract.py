#!/usr/bin/env python3
"""P2/P3 auto-split threshold contract test (host-only, no device).

Locks the single 4096-node / 3000-segment contract shared by four layers:
  - xmnpu_compile.compute_plan_segmentation (trigger + segment sizing)
  - xmnpu_runner_preflight.preflight (handle budget uses largest segment)
  - xmnpu_e2e_model.stage_device_artifacts (adds --split-nodes to runner args)
  - xmnpu_guard.validate_plan (non-blocking, non-waivable WARN > 4096)

Threshold semantics are intentionally unchanged by this test: it only makes
cross-layer drift visible, and is safe to run in a worktree without models/.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import xmnpu_compile as XC  # noqa: E402
import xmnpu_e2e_model as E  # noqa: E402
import xmnpu_guard as G  # noqa: E402
import xmnpu_runner_preflight as RP  # noqa: E402

PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS %s" % name)
    else:
        FAIL += 1
        print("FAIL %s %s" % (name, detail))


def _seg_plan(n: int) -> str:
    lines = ["buf a 16 in", "buf b 16 out"]
    for i in range(n):
        lines.append("node n%d elf arg=u32:1 arg=tma:a:3:0:1x1" % i)
    return "\n".join(lines) + "\n"


def _guard_plan(n: int) -> str:
    lines = ["buf in 4096 in", "buf zout 4096 out"]
    lines += ["node z%d asm_kernels.elf zeroKernel arg=ptr:zout "
              "arg=ptr:in arg=u64:300" % i for i in range(n)]
    return "\n".join(lines) + "\n"


def _stage_plan(n: int) -> str:
    lines = ["buf in_x 128 in", "buf v_y 512 out"]
    lines += ["node n%d demo_add_f16 add" % i for i in range(n)]
    return "\n".join(lines) + "\n"


def _write(tmp: str, name: str, text: str) -> str:
    path = os.path.join(tmp, name)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return path


def _stage(tmp: str, tag: str, plan: str):
    d = os.path.join(tmp, tag)
    os.makedirs(d, exist_ok=True)
    pp = _write(d, "plan.xkg", plan)
    x = np.arange(4, dtype=np.float16).reshape(1, 1, 2, 2)
    contract = E.build_io_contract(None, {"x": x}, {"y": x}, precision="f16")
    binding = {"inputs": {"x": {"buffer": "in_x"}},
               "outputs": {"y": {"buffer": "v_y"}}}
    return E.stage_device_artifacts(tag, d, pp, plan, {}, contract, binding, {"x": x})


def main() -> int:
    tmp = tempfile.mkdtemp(prefix="xmnpu_p3_split_contract_")
    try:
        # 1) constants agree across compile / guard / preflight threshold.
        check("compile_threshold_4096", XC.PLAN_SPLIT_NODE_THRESHOLD == 4096,
              XC.PLAN_SPLIT_NODE_THRESHOLD)
        check("compile_segment_3000", XC.PLAN_SPLIT_SEGMENT_NODES == 3000,
              XC.PLAN_SPLIT_SEGMENT_NODES)
        check("guard_threshold_matches_compile",
              G.PLAN_LARGE_INSTANTIATE_THRESHOLD == XC.PLAN_SPLIT_NODE_THRESHOLD)
        check("guard_warn_nonwaivable",
              "PLAN_LARGE_INSTANTIATE" in G.NONWAIVABLE_CODES)

        # 2) segmentation boundary.
        p4096, p4097 = _seg_plan(4096), _seg_plan(4097)
        s4096 = XC.compute_plan_segmentation(p4096)
        s4097 = XC.compute_plan_segmentation(p4097)
        check("seg_4096_not_triggered",
              s4096["triggered"] is False and s4096["split_nodes"] == 0
              and s4096["runner_args"] == [], s4096.get("reason"))
        check("seg_4097_split_3000",
              s4097["triggered"] is True and s4097["split_nodes"] == 3000
              and s4097["segment_count"] == 2
              and [s["nodes"] for s in s4097["segments"]] == [3000, 1097]
              and s4097["runner_args"] == ["--split-nodes", "3000", "--no-inspect"])
        check("seg_thresholds_boundary",
              XC.compute_plan_segmentation(p4097, node_threshold=4097)["triggered"]
              is False)

        # 3) preflight mirrors segmentation and budgets the largest segment.
        for n, plan in ((4096, p4096), (4097, p4097)):
            rep = RP.preflight(plan, open_fds=0)
            if n == 4096:
                check("preflight_4096_no_split",
                      rep["ok"] and rep["runner_args"] == []
                      and "--split-nodes" not in rep["runner_command"]
                      and rep["handle_budget"]["segment_nodes"] == 4096)
            else:
                check("preflight_4097_split_3000",
                      rep["ok"] and rep["runner_args"] ==
                      ["--split-nodes", "3000", "--no-inspect"]
                      and rep["handle_budget"]["segment_nodes"] == 3000
                      and rep["handle_budget"]["need"] == 3000 * 4 + 16)

        # 4) e2e staging injects exactly the same args and manifest fields.
        st4096 = _stage(tmp, "stage4096", _stage_plan(4096))
        st4097 = _stage(tmp, "stage4097", _stage_plan(4097))
        check("stage_4096_no_split",
              st4096["plan_node_count"] == 4096 and st4096["split_nodes"] == 0
              and "--split-nodes" not in st4096["runner_args"], st4096["runner_args"])
        check("stage_4097_split_3000",
              st4097["plan_node_count"] == 4097 and st4097["split_nodes"] == 3000
              and st4097["runner_args"][-3:] ==
              ["--split-nodes", "3000", "--no-inspect"], st4097["runner_args"])
        for tag, n in (("stage4096", 4096), ("stage4097", 4097)):
            man = json.load(open(os.path.join(tmp, tag, "device", "manifest.json"),
                                 encoding="utf-8"))
            check("stage_manifest_%d" % n,
                  man["plan_node_count"] == n and man["split_nodes"] ==
                  (0 if n == 4096 else 3000), man)

        # 5) guard warns at 4097, silent at 4096, never blocks or waives.
        g4096 = G.validate_plan(_write(tmp, "g4096.plan", _guard_plan(4096)),
                                strict=True, waiver=True)
        g4097 = G.validate_plan(_write(tmp, "g4097.plan", _guard_plan(4097)),
                                strict=True, waiver=True)
        check("guard_4096_silent",
              g4096.ok and not g4096.has_code("PLAN_LARGE_INSTANTIATE")
              and g4096.warnings == [], g4096.text())
        check("guard_4097_warn_nonblocking",
              g4097.ok and g4097.errors == []
              and g4097.has_code("PLAN_LARGE_INSTANTIATE", "WARN")
              and not g4097.has_code("PLAN_LARGE_INSTANTIATE", "WARN", waived=True),
              g4097.text())
        msg = [f.message for f in g4097.warnings
               if f.code == "PLAN_LARGE_INSTANTIATE"][0]
        check("guard_4097_message_split_3000",
              "above the 4096-node auto-split threshold" in msg
              and "split-nodes 3000" in msg, msg)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("\nSUMMARY %d passed, %d failed" % (PASS, FAIL))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
