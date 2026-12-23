#!/usr/bin/env python3
"""Offline tests for tools/xmnpu_int8_ops_proto.py (task-106).

Run: tools/mlvenv/bin/python tools/test_xmnpu_int8_ops_proto.py
No device access; verifies plan-level node counts and byte-exact outputs against
the ONNX ReferenceEvaluator goldens via GC.compile_graph/GC.interpret.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xmnpu_int8_ops_proto as P


def main():
    res = P.run_all_models(write=False)
    sh = res["shuffle"]; rm = res["reduce_mean"]; mp = res["maxpool"]
    assert sh["blocks"] == 13, sh
    assert sh["copy2d_nodes"] == 3416, sh
    assert sh["plan_nodes"] == 3416, sh
    assert sh["sh_mismatch"] == 0, sh["details"]
    assert sh["split_mismatch"] == 0, sh["details"]
    # per-block counts: B=58/116/232 -> 120/236/468
    assert [d["copy2d_nodes"] for d in sh["details"]] == \
        [120, 120, 120] + [236] * 7 + [468] * 3, sh["details"]
    assert all(d["sh_mismatch"] == 0 and d["spl0_mismatch"] == 0
               and d["spl1_mismatch"] == 0 for d in sh["details"])
    assert rm["mismatch"] == 0 and rm["elements"] == 1024, rm
    assert rm["plan_nodes"] == 160 and rm["ir_nodes"] == 111, rm
    assert (rm["copy2d_nodes"], rm["add_nodes"], rm["div_nodes"]) == (98, 48, 14), rm
    assert mp["mismatch"] == 0 and mp["out_bytes"] == 75264, mp
    assert mp["plan_nodes"] == 17 and mp["ir_nodes"] == 17, mp
    assert (mp["gather_nodes"], mp["max_nodes"]) == (9, 8), mp
    assert res["total_nodes"] == 3416 + 160 + 17, res
    print("test_xmnpu_int8_ops_proto: PASS (shuffle 3416 nodes/13 blocks, "
          "reduce 160 nodes, maxpool 17 nodes; all mismatch 0)")


if __name__ == "__main__":
    main()
