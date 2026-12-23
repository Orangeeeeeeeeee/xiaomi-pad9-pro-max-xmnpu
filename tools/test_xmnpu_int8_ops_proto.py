#!/usr/bin/env python3
"""Offline tests for tools/xmnpu_int8_ops_proto.py (task-106 + QAdd/QConv).

Run: tools/mlvenv/bin/python tools/test_xmnpu_int8_ops_proto.py
No device access; verifies plan-level node counts and byte-exact outputs against
the ONNX ReferenceEvaluator goldens via GC.compile_graph/GC.interpret.
QLinearAdd layers are additionally checked over all 65,536 (a,b) u8 pairs.
QConv layers are checked in replicated and broadcast weight modes.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xmnpu_int8_ops_proto as P


def main():
    res = P.run_all_models(write=False)
    sh = res["shuffle"]; rm = res["reduce_mean"]; mp = res["maxpool"]
    qa = res["qadd"]; qc = res["qconv"]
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
    # QLinearAdd: 12 layers (11 mobile + 1 shuffle), 149 plan nodes each,
    # 65,536 exhaustive pairs per layer
    assert qa["layers"] == 12, qa
    assert qa["elements"] == 218384, qa
    assert qa["mismatch"] == 0, qa["details"]
    assert qa["exhaustive_mismatch"] == 0, qa["details"]
    assert qa["exhaustive_pairs_per_layer"] == 65536, qa
    assert qa["plan_nodes"] == 1788 and qa["ir_nodes"] == 1788, qa
    assert [d["plan_nodes"] for d in qa["details"]] == [149] * 12, qa["details"]
    # QConv: 108 layers (52 mobile + 56 shuffle), 0 mismatch
    assert qc["layers"] == 108, qc
    assert qc["elements"] == 8628312, qc
    assert qc["mismatch"] == 0, [d for d in qc["details"] if d["mismatch"]]
    assert qc["w_mode"] == "replicated", qc
    assert qc["exact_nodes"] == 1710 and qc["copy2d_nodes"] == 145834, qc
    assert qc["spans"] == 1392, qc
    assert qc["plan_nodes"] == 257431 and qc["ir_nodes"] == 256834, qc
    assert max(d["plan_nodes"] for d in qc["details"]) == 16831, qc["details"]
    # QConv broadcast weight mode (full models)
    qcb = P.verify_qconv(P.S.load_models(["mobile", "shuffle"]),
                         w_mode="broadcast")
    assert qcb["layers"] == 108, qcb
    assert qcb["mismatch"] == 0, [d for d in qcb["details"] if d["mismatch"]]
    assert qcb["elements"] == 8628312, qcb
    assert qcb["plan_nodes"] == 257431 and qcb["ir_nodes"] == 256834, qcb
    assert res["total_nodes"] == 3416 + 160 + 17 + 1788 + 257431, res
    print("test_xmnpu_int8_ops_proto: PASS (shuffle 3416 nodes/13 blocks, "
          "reduce 160 nodes, maxpool 17 nodes, qadd 1788 nodes/12 layers, "
          "qconv 257431 nodes/108 layers; all mismatch 0)")


if __name__ == "__main__":
    main()
