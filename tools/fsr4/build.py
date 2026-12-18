#!/usr/bin/env python3
"""Build the FSR4 INT8 TOSA graph and compile it to VGF for Xiaomi Pad 9 Pro Max
(玄戒 O3 / Mali-G2-Ultra NX, TOSA-1.0+INT profile).

Usage:
  tools/mlvenv/bin/python tools/fsr4/build.py --h 1080 --w 1920 \
      --outdir out/fsr4_yingtian [--report out/fsr4_yingtian/validation_1080p.json]

Outputs into outdir:
  fsr4_{H}p.tosa.mlir   TOSA MLIR (input: NHWC fp16 [1,H,W,8]; output: NHWC fp16 [1,H,W,8])
  fsr4_{H}p.vgf         compiled VGF graph (Arm Model Converter 0.10.0)
  manifest_{H}p.json    provenance: sizes, sha256, tool versions, I/O contract
"""
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from lower_tosa import Lowerer  # noqa: E402
from nxhost import convert  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=int, default=1080)
    ap.add_argument("--w", type=int, default=1920)
    ap.add_argument("--outdir", default=os.path.join(ROOT, "out", "fsr4_yingtian"))
    ap.add_argument("--name", default=None)
    ap.add_argument("--report", default=None, help="validation JSON from run_full.py, referenced in manifest")
    a = ap.parse_args()
    H, W = a.h, a.w
    os.makedirs(a.outdir, exist_ok=True)
    name = a.name or f"fsr4_{H}p"
    t0 = time.time()
    L = Lowerer()
    mlir, dt, shp = L.make_model_graph(H0=H, W0=W)
    assert dt == "f16" and shp == (1, H, W, 8), (dt, shp)
    mp = os.path.join(a.outdir, f"{name}.tosa.mlir")
    open(mp, "w").write(mlir)
    wd = os.path.join("/tmp", "fsr4_build", f"{name}_{int(time.time())}")
    t = time.time()
    vgf = convert(mlir, wd, name="model")
    t_conv = time.time() - t
    vp = os.path.join(a.outdir, f"{name}.vgf")
    with open(vgf, "rb") as fi, open(vp, "wb") as fo:
        fo.write(fi.read())
    man = {
        "schema": "fsr4-yingtian-build/1",
        "generated_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "target": {
            "device": "Xiaomi Pad 9 Pro Max (yingtian, XRing O3)",
            "gpu": "Mali-G2-Ultra NX (16-core), DDK r56p0-15bet0, hardware data graph (VK_ARM_data_graph)",
            "tosa_profile": "TOSA-1.0+INT (int8 conv / int32 acc); p0 uses f32 conv+mul and p13 uses f32 cast+mul+cast; fp16 only at model input/output boundaries",
        },
        "inputs": {
            "resolution": [W, H],
            "tensor": {"name": "NHWC_inputs", "format": "VK_FORMAT_R16_SFLOAT", "shape": [1, H, W, 8],
                       "channels": ["2*Y_current-1", "2*Y_history-1", "color_distance",
                                    "2*recurrent0-1", "2*recurrent1-1", "2*recurrent2-1", "2*recurrent3-1",
                                    "padding=0"]},
        },
        "outputs": {
            "tensor": {"name": "__out", "format": "VK_FORMAT_R16_SFLOAT", "shape": [1, H, W, 8],
                       "channels": ["model_filter0", "model_filter1", "model_filter2", "model_filter3",
                                    "recurrent0", "recurrent1", "recurrent2", "recurrent3"]},
        },
        "pipeline": {"passes": 14, "int8_layers": 13, "fp16_boundary_passes": ["p0 (input conv)", "p13 (output CT2D)"]},
        "artifacts": {
            "mlir": {"file": os.path.basename(mp), "bytes": os.path.getsize(mp), "sha256": sha256(mp)},
            "vgf": {"file": os.path.basename(vp), "bytes": os.path.getsize(vp), "sha256": sha256(vp)},
        },
        "toolchain": {
            "model_converter": "Arm ML for Vulkan / Model Converter 0.10.0 (TOSA 1.0+1.1.draft -> VGF, VGF b21091b)",
            "lowering": f"tools/fsr4/lower_tosa.py ({os.path.getsize(os.path.join(HERE, 'lower_tosa.py'))} B)",
            "reference": "tools/fsr4/fsr4_ref.py (HLSL-aligned NumPy, verified bit-exact vs GLSL/Vulkan reference)",
            "host_runner": "nx/hostrun.sh (Lavapipe + libVkLayer_ML_Graph_Emulation/Tensor_Emulation) + tools/sr10",
        },
        "build_seconds": {"mlir_gen": round(t - t0, 2), "mlir_to_vgf": round(t_conv, 2)},
        "validation": None,
        "limitations": [
            "Not executed on the tablet (device unreachable); host validation uses Lavapipe + Arm ML emulation layer.",
            "Numerically equivalent to the float reference within per-pass 1 LSB / output 1 fp16 ULP; not bit-exact (int8 re-quantization amplifies rounding boundary differences: SNR ~29 dB, mean |err| ~0.0395).",
            "Open risk: the Mali-G2-Ultra NX driver may accept only the TOSA INT profile (pro_int); the p0 f32 conv/mul and p13 f32 path must be verified on device and replaced with an integer sequence if rejected.",
            "pre.hlsl (7->16ch) and post.hlsl are outside this graph; the graph boundary is the 8-channel fp16 NHWC tensor.",
        ],
    }
    if a.report:
        man["validation"] = {"report": os.path.abspath(a.report), "results": json.load(open(a.report))}
    tag = f"{H}p" if W == 1920 else f"{W}x{H}"
    mf = os.path.join(a.outdir, f"manifest_{tag}.json")
    json.dump(man, open(mf, "w"), ensure_ascii=False, indent=1)
    print(f"mlir {mp} ({os.path.getsize(mp)} B) -> vgf {vp} ({os.path.getsize(vp)} B) in {t_conv:.2f}s; manifest {mf}")


if __name__ == "__main__":
    main()
