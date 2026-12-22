#!/usr/bin/env python3
"""Local regression for the graph compiler f16 conv p5+p6+p7 (512 KiB) guard.

Boundary evidence (2026-12-21, notes/xmnpu-m1-report.md §8.1):
  H13/W224/C16/OC64 5x5 pad2: p5+p6+p7=554496 FAIL (rows 0..3 corrupt)
  H13/W224/C16/OC32 5x5 pad2: sum=342528 PASS
  H12/W224/C16/OC64 5x5 pad2: sum=518144 PASS
Earlier p0 scan (notes/xmnpu-fsr402-p0-e2e.md §3.2, f16 1x1 pad0):
  p5+p6 = 0x7F800 (51x160 16->16) passes, 0x80000 (64x128 16->16) fails
  (p7=1024 there, so the p7-inclusive bound keeps both verdicts).
  p5 = Hp*C*align16(Wp)*2, p6 = OH*align512(OW*OC*2), p7 = OC*K'*2
"""
import sys
WS = __file__.rsplit("/tools/", 1)[0]
sys.path.insert(0, WS + "/tools")
import xmnpu_graph_compiler as GC


def mk_conv(H, W, C, OC, KH=1, KW=1, pad=0, dt="f16"):
    bpp = 2 if dt == "f16" else 1
    xb = H * W * C * bpp
    wb = OC * KH * KW * C * bpp
    return {"inputs": [{"name": "x", "bytes": xb, "init": "hex:" + "00" * xb},
                       {"name": "w", "bytes": wb, "init": "hex:" + "00" * wb}],
            "nodes": [{"op": "conv", "in": ["x", "w"], "out": "y",
                       "H": H, "W": W, "C": C, "OC": OC,
                       "KH": KH, "KW": KW, "pad": pad, "dtype": dt}],
            "outputs": ["y"]}


def main():
    # (shape, should_pass)
    cases = [
        ((51, 160, 16, 16, 1, 1, 0), True),    # p5+p6+p7 = 0x7FC00 pass
        ((52, 160, 16, 16, 1, 1, 0), False),   # 0x82000 fail
        ((64, 128, 16, 16, 1, 1, 0), False),   # p5+p6=0x80000 fail (strict <)
        ((40, 160, 16, 16, 1, 1, 0), True),    # 0x64000 pass
        ((40, 128, 16, 32, 1, 1, 0), True),    # 0x78000 pass (p6 alone 320KB ok)
        ((64, 128, 16, 8, 1, 1, 0), True),     # 0x60000 pass (p5 alone 256KB ok)
        ((60, 160, 16, 16, 1, 1, 0), False),   # 0x96000 fail
        # p7 boundary: 1x1 C16 OC8 has p7=512; p5+p6 may end at 0x7FE00 (old pass).
        ((92, 97, 16, 8, 1, 1, 0), True),       # sum 0x7EA00 pass
        ((93, 97, 16, 8, 1, 1, 0), False),      # 0x7FE00+512=0x80000 fail (p7 tips it)
        # i8 is not guarded (f16 boundary only scanned); big i8 1x1 should compile
        ((64, 128, 8, 16, 1, 1, 0, "i8"), True),
        # 3x3 f16 guard uses OH/OW padded size + p7 weight buffer
        ((26, 62, 16, 16, 3, 3, 1), True),
    ]
    ok = 0
    for case in cases:
        if case[0][-1] == "i8":
            H, W, C, OC, KH, KW, pad, dt = case[0]
        else:
            H, W, C, OC, KH, KW, pad = case[0]
            dt = "f16"
        expect_pass = case[1]
        ir = mk_conv(H, W, C, OC, KH, KW, pad, dt)
        try:
            GC.compile_graph(ir)
            passed = True
            msg = "compile OK"
        except SystemExit as e:
            passed = False
            msg = str(e)
        good = (passed == expect_pass)
        ok += good
        print("%s H=%d W=%d C=%d OC=%d %dx%d pad=%d dt=%s expect=%s -> %s%s" % (
            "PASS" if good else "FAIL", H, W, C, OC, KH, KW, pad, dt,
            "accept" if expect_pass else "reject", "accept" if passed else "reject",
            "" if good or passed else " | " + msg[:100]))
    print("RESULT %d/%d" % (ok, len(cases)))
    return 0 if ok == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
