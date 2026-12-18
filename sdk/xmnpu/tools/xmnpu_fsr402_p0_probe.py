#!/usr/bin/env python3
"""FSR4 p0 (2x2 stride2 f16 conv, 7->16) as 4 input-phase 1x1 convs on the
stock convSplitHW kernel + stock gather + tile_add_f16, device prototype.

Pipeline (all stock kernels, no xnnl graph API):
  x [40,64,7] f16
    -> gather (channel pad 7->16, idx=[0..6,0..0])          [40,64,16]
    -> gather axis=1 K=1 (rows even/odd)  x2                 [20,64,16]
    -> gather axis=2 K=1 (cols even/odd)  x4                 [20,32,16]
    -> convSplitHW f16 1x1 C=16 OC=16 pad=0 x4               [20,32,16]
    -> tile_add_f16 x3 (tree sum)                            [20,32,16]
  -> host-side quant (acc+bias)*1/out_scale -> rint_s8 -> compare npz pass00

The quantize step (f16->f32 + per-channel bias + scale + rint + clamp) needs
the dense cvt/quant kernels (kc-asm); it is done on the host here and marked
as the dependency.

Usage:
  tools/mlvenv/bin/python tools/xmnpu_fsr402_p0_probe.py --local-only
  tools/mlvenv/bin/python tools/xmnpu_fsr402_p0_probe.py            # device
"""
import argparse
import json
import os
import struct
import subprocess
import sys

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(WS, "tools"))
sys.path.insert(0, os.path.join(WS, "tools", "fsr4"))
import xmnpu_graph_compiler as GC  # noqa: E402
import xmnpu_conv_ops as CO  # noqa: E402
import fsr4_ref as R  # noqa: E402

ADB = os.environ.get("ADB", "/usr/bin/adb")
SERIAL = os.environ.get("SERIAL", "192.168.233.158:5555")
RUNNER = os.path.join(WS, "tools/npu/out/xmnpu_kgraph_run")
CONV_ELF = os.path.join(WS, "artifacts/xmnpu/conv_raw/conv_16x16_c16_oc16_3x3_f16.elf")
GATHER_ELF = os.path.join(WS, "artifacts/mac-analysis/kernels/elf30_gatherFloat.elf")
TILE_ELF = os.path.join(WS, "artifacts/xmnpu/tile/elfs/demo_add_f16_add.elf")
DEV_ROOT = "/data/local/tmp/fsr4_npu/xmnpu"
DEV_LOCK = "/data/local/tmp/fsr4_npu/.devlock"


def build_ir(x, w, H, W, C=7):
    """x: (H,W,7) f16; w: (OC,KH,KW,cin) f16 (KH=KW=2, cin=7). Returns IR."""
    OC, KH, KW, cin = w.shape
    assert H % 2 == 0 and W % 2 == 0 and cin == C
    H2, W2 = H // 2, W // 2
    xp = np.zeros((C,), np.int32)
    idx_pad = [0, 1, 2, 3, 4, 5, 6] + [0] * (16 - C)
    idx0 = np.asarray([0], dtype="<i4").tobytes().hex()
    idx1 = np.asarray([1], dtype="<i4").tobytes().hex()
    nodes = []
    n = 0
    def add(nd):
        nonlocal n
        nodes.append(nd)
        n += 1
    # 1. channel pad 7->16 (K=16)
    add({"op": "gather", "in": ["x"], "out": "xp", "dims": [H, W, C], "axis": 2,
         "K": 16, "dtype": "f16",
         "idx_hex": np.asarray(idx_pad, dtype="<i4").tobytes().hex()})
    # 2. row phase selects: [H/2, 2, W*16] axis=1 K=1
    for ky in range(2):
        add({"op": "gather", "in": ["xp"], "out": "row%d" % ky,
             "dims": [H2, 2, W * 16], "axis": 1, "K": 1, "dtype": "f16",
             "idx_hex": idx1 if ky else idx0})
    # 3. col phase selects: [H/2, W/2, 2, 16] axis=2 K=1
    for ky in range(2):
        for kx in range(2):
            add({"op": "gather", "in": ["row%d" % ky], "out": "ph%d%d" % (ky, kx),
                 "dims": [H2, W2, 2, 16], "axis": 2, "K": 1, "dtype": "f16",
                 "idx_hex": idx1 if kx else idx0})
    # 4. four 1x1 convs with phase weights (c>=7 zero)
    for ky in range(2):
        for kx in range(2):
            wp = np.zeros((OC, 1, 1, 16), np.float16)
            wp[:, 0, 0, :cin] = w[:, ky, kx, :]
            add({"op": "conv", "in": ["ph%d%d" % (ky, kx)], "out": "c%d%d" % (ky, kx),
                 "H": H2, "W": W2, "C": 16, "OC": OC, "KH": 1, "KW": 1, "pad": 0,
                 "dtype": "f16", "w_hex": wp.tobytes().hex()})
    # 5. tree sum: (c00+c01)+(c10+c11) f16
    L = H2 * W2 * 16
    add({"op": "tile_add_f16", "in": ["c00", "c01"], "out": "s0", "len": L})
    add({"op": "tile_add_f16", "in": ["c10", "c11"], "out": "s1", "len": L})
    add({"op": "tile_add_f16", "in": ["s0", "s1"], "out": "sum", "len": L})
    ir = {"inputs": [{"name": "x", "bytes": x.size * 2, "init": "hex:" + x.tobytes().hex()}],
          "nodes": nodes, "outputs": ["sum"]}
    return ir


def sim_quant(sum_f16, bias, out_scale):
    v = (sum_f16.astype(np.float32) + bias[None, None, :]) * np.float32(1.0 / out_scale)
    return R.rint_s8(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=os.path.join(WS, "tools/fsr4/tests/fsr4_ref_64x40_seed0.npz"))
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--est-bin", default="/tmp/xmnpu_p0_sum.bin")
    a = ap.parse_args()
    npz = np.load(a.ref, allow_pickle=True)
    model = json.load(open(os.path.join(WS, "tools/fsr4/model.json")))
    layer = model["passes"][0]["layers"][0]
    x = npz["input"]
    w = R.load_conv_weight(layer["weights"], os.path.join(WS, "tools/fsr4"))
    bias = R.load_bias(layer, os.path.join(WS, "tools/fsr4"))
    out_scale = np.float32(layer["out_scale"])
    H, W, C = x.shape
    OC = w.shape[0]
    print("p0: x=%s f16, w=%s, bias=%s, out_scale=%.9g" % (x.shape, w.shape, bias.shape, out_scale))

    ir = build_ir(x, w, H, W, C)
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    exp = {n: bytes(env[n]) for n in ir["outputs"]}
    L = (H // 2) * (W // 2) * 16
    got_ref = np.frombuffer(exp["sum"], dtype="<f2", count=L).reshape(H // 2, W // 2, 16)

    # numpy double-check of the same phase pipeline
    xf = x.astype(np.float32)
    wf = w.astype(np.float32)
    accs = []
    for ky in range(2):
        for kx in range(2):
            acc = np.zeros((H // 2, W // 2, OC), np.float32)
            xs = xf[ky::2, kx::2, :]
            for c0 in range(0, 7, 2):
                pp = xs[:, :, c0][..., None] * wf[:, ky, kx, c0][None, None, :]
                if c0 + 1 < 7:
                    pp = pp + xs[:, :, c0 + 1][..., None] * wf[:, ky, kx, c0 + 1][None, None, :]
                acc = acc + pp
            accs.append(acc.astype(np.float16))
    sim_sum = ((accs[0] + accs[1]).astype(np.float16) + (accs[2] + accs[3]).astype(np.float16)).astype(np.float16)
    print("host interpret(conv+gather+add) vs numpy f16 phases+tree-add: exact=%s maxabs=%.3g" % (
        np.array_equal(got_ref.view(np.uint16), sim_sum.view(np.uint16)),
        float(np.max(np.abs(got_ref.astype(np.float32) - sim_sum.astype(np.float32))))))
    q_sim = sim_quant(sim_sum, bias, out_scale)
    d = q_sim.astype(np.int32) - npz["pass00"].astype(np.int32)
    print("offline f16-phase-tree-sum + host quant vs npz pass00: mismatch=%d/%d maxerr=%d" % (
        int(np.count_nonzero(d)), d.size, int(np.abs(d).max())))
    if a.local_only:
        return

    # ---- device run ----
    case_dir = os.path.join(WS, "artifacts/xmnpu/fsr402_p0proto")
    os.makedirs(case_dir, exist_ok=True)
    open(os.path.join(case_dir, "p0.plan"), "w").write(comp["plan"])
    in_files = []
    for bn, b in comp["bufs"].items():
        if b["init"].startswith("hex:"):
            raw = bytes.fromhex(b["init"][4:])
            p = os.path.join(case_dir, bn + ".bin")
            open(p, "wb").write(raw + b"\x00" * (b["size"] - len(raw)))
            in_files.append(bn)

    def adb(*args, check=True):
        r = subprocess.run([ADB, "-s", SERIAL, *args], capture_output=True, text=True)
        if check and r.returncode != 0:
            print("ADB FAIL", args, r.stdout[-300:], r.stderr[-300:])
        return r

    rem = DEV_ROOT + "/fsr402_p0proto"
    adb("shell", "mkdir -p " + rem, check=False)
    adb("push", RUNNER, DEV_ROOT + "/xmnpu_kgraph_run")
    adb("push", CONV_ELF, DEV_ROOT + "/convSplitHW.elf")
    adb("push", GATHER_ELF, DEV_ROOT + "/elf30_gatherFloat.elf")
    adb("push", TILE_ELF, DEV_ROOT + "/demo_add_f16_add.elf")
    adb("push", os.path.join(case_dir, "p0.plan"), rem + "/plan.xkg")
    args = []
    for bn in in_files:
        adb("push", os.path.join(case_dir, bn + ".bin"), rem + "/" + bn + ".bin")
        args += ["--in-file", "%s:%s.bin" % (bn, bn)]
    args += ["--out-file", "sum:out_sum.bin"]
    sh = ('su -c "{ flock -x 0; cd %s && LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 '
          'timeout 30 ../xmnpu_kgraph_run --plan plan.xkg --elf-dir .. %s; } 0< %s"'
          % (rem, " ".join(args), DEV_LOCK))
    r = adb("shell", sh, check=False)
    print("device log tail:", (r.stdout + r.stderr)[-600:].replace("\n", " | "))
    out_local = os.path.join(case_dir, "out_sum.bin")
    if os.path.exists(out_local):
        os.remove(out_local)
    adb("pull", rem + "/out_sum.bin", out_local, check=False)
    if not os.path.exists(out_local):
        print("FAIL: no device output pulled")
        return
    gotb = open(out_local, "rb").read()
    got = np.frombuffer(gotb, dtype="<f2", count=L).reshape(H // 2, W // 2, 16)
    exact = gotb[:L * 2] == exp["sum"][:L * 2]
    nb = sum(1 for p, q in zip(gotb[:L * 2], exp["sum"][:L * 2]) if p != q)
    print("device sum vs host interpret: exact=%s ndiff=%d/%d" % (exact, nb, L * 2))
    q_dev = sim_quant(got, bias, out_scale)
    d = q_dev.astype(np.int32) - npz["pass00"].astype(np.int32)
    print("device sum + host quant vs npz pass00: mismatch=%d/%d maxerr=%d" % (
        int(np.count_nonzero(d)), d.size, int(np.abs(d).max())))


if __name__ == "__main__":
    main()
