#!/usr/bin/env python3
"""Generate a Scenario Runner scenario.json for the FSR4 VGF graph.

Usage:
  python3 make_scenario.py --vgf out/fsr4_yingtian/fsr4_1080p.vgf \
      --input NHWC_inputs.npy --h 1080 --w 1920 --out scenario.json

The input file is a NumPy .npy saved with dtype float16 and shape (1,H,W,8)
(channels 0..6 are the FSR4 7-channel input, channel 7 must be 0).
"""
import argparse
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vgf", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--h", type=int, default=1080)
    ap.add_argument("--w", type=int, default=1920)
    ap.add_argument("--out", default="scenario.json")
    a = ap.parse_args()
    scen = {
        "commands": [{"dispatch_graph": {
            "bindings": [
                {"set": 0, "id": 0, "resource_ref": "NHWC_inputs"},
                {"set": 0, "id": 1, "resource_ref": "__out"},
            ],
            "graph_ref": "g"}}],
        "resources": [
            {"graph": {"uid": "g", "src": a.vgf}},
            {"tensor": {"uid": "NHWC_inputs", "dims": [1, a.h, a.w, 8],
                        "format": "VK_FORMAT_R16_SFLOAT", "shader_access": "readonly",
                        "src": a.input}},
            {"tensor": {"uid": "__out", "dims": [1, a.h, a.w, 8],
                        "format": "VK_FORMAT_R16_SFLOAT", "shader_access": "writeonly",
                        "dst": "__out.npy"}},
        ],
    }
    json.dump(scen, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
