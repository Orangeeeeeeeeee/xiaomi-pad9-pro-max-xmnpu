#!/usr/bin/env python3
"""Phase-2 host-side convgen combo coverage (offline, no device)."""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import xmnpu_convgen as CG
import test_xmnpu_convgen as T

passed = failed = 0
def check(name, cond, detail=""):
    global passed, failed
    if cond:
        passed += 1; print("PASS  %s" % name)
    else:
        failed += 1; print("FAIL  %s  %s" % (name, detail))
    return bool(cond)

def case_group_nonsquare_asym_dilation():
    rng = np.random.default_rng(20251225)
    H, W, C, OC = 9, 7, 12, 10
    KH, KW = 3, 2
    group = 2
    x = rng.standard_normal((H, W, C)).astype(np.float16)
    w = (rng.standard_normal((OC, C // group, KH, KW)) * 0.1).astype(np.float16)
    stride = (1, 2)
    dilation = (2, 1)
    pads = (2, 1, 0, 3)
    frag = CG.conv_f16("x", "gcombo", H, W, C, OC, w, KH=KH, KW=KW,
                       stride=stride, dilation=dilation, pads=pads, group=group)
    st = frag["stats"]
    OH, OW = st["OH"], st["OW"]
    got, _ = T._frag_out_f16(frag, x, OH * OW * OC)
    ref = T._ref_conv_f16(x, w, stride=stride, dilation=dilation, pads=pads, group=group)
    ok = T._check("group_nonsquare_asym_dilation",
                  got.reshape(ref.shape), ref, 2,
                  "OH=%d OW=%d Cpad=%d OCpad=%d K=%d group=%d nodes=%d" %
                  (OH, OW, st["C_pad"], st["OC_pad"], st["K"], group, len(frag["nodes"])))
    check("group_nonsquare_asym_dilation", ok)

if __name__ == "__main__":
    case_group_nonsquare_asym_dilation()
    print("\nRESULT: %d passed, %d failed" % (passed, failed))
    raise SystemExit(0 if failed == 0 else 1)
