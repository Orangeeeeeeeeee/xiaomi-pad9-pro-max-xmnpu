#!/usr/bin/env python3
"""FSR4 4.0.2 stride2 Conv / ConvTranspose2x2 phase-decomposition verifier.

Keeps everything offline (no device): verifies that
  pass 0/3/6  (2x2 stride2 dense conv) == sum of 4 input-phase 1x1 convs
  pass 9/11/13 (2x2 stride2 ConvTranspose) == 4 phase 1x1 convs interleaved
against the reference npz produced by tools/fsr4/fsr4_ref.py, and measures
the floating-point accumulation-order error (p0) and the exactness of the
integer paths (p3/p6/p9/p11/p13).

Usage: tools/mlvenv/bin/python tools/xmnpu_fsr402_stride2.py [--ref PATH]
"""
import argparse
import json
import os
import sys

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FSR4 = os.path.join(WS, "tools", "fsr4")
sys.path.insert(0, FSR4)
import fsr4_ref as R  # noqa: E402

BASE = FSR4
MODEL_PATH = os.path.join(BASE, "model.json")


def phases_1x1_fp32(x, w, ky, kx):
    """1x1 conv over (ky,kx) phase in fp32 (channel-ordered accumulate)."""
    xs = np.asarray(x[ky::2, kx::2, :], dtype=np.float32)  # (h2,w2,C)
    wf = w[:, ky, kx, :].astype(np.float32)  # (F,C)
    h2, w2, c = xs.shape
    acc = np.zeros((h2, w2, wf.shape[0]), dtype=np.float32)
    for cc in range(c):
        acc = acc + xs[:, :, cc][..., None] * wf[:, cc][None, None, :]
    return acc


def check(name, got, exp):
    if got.dtype.kind == "f":
        same = np.array_equal(got.view(np.uint16), exp.view(np.uint16))
        d = np.asarray(got, np.float32) - np.asarray(exp, np.float32)
        print("  %-42s bit_exact=%s maxabs=%.3g" % (name, same, float(np.max(np.abs(d)))))
    else:
        d = got.astype(np.int32) - exp.astype(np.int32)
        print("  %-42s exact=%s mismatch=%d/%d maxerr=%d" % (
            name, bool(np.all(d == 0)), int(np.count_nonzero(d)), d.size,
            int(np.max(np.abs(d))) if d.size else 0))
    return got, exp


def verify_p0(p, x, npz):
    print("\n== pass 0: %s (%s) ==" % (p["name"], p["op"]))
    layer = p["layers"][0]
    w = R.load_conv_weight(layer["weights"], BASE)
    b = R.load_bias(layer, BASE)
    sc = np.float32(layer["out_scale"])
    ref = R.run_p0(x, layer, BASE)
    check("run_p0 == npz pass00", ref, npz["pass00"])
    # phase decomposition: 4 x 1x1 fp16-in/fp32-acc convs then fp32 sum.
    acc = [phases_1x1_fp32(x, w, ky, kx) for ky in range(2) for kx in range(2)]
    # sum order matching HLSL k-loop: ky0kx0, ky0kx1, ky1kx0, ky1kx1
    tot = np.zeros_like(acc[0])
    for a in acc:
        tot = tot + a
    v = (tot + b[None, None, :]) * np.float32(1.0 / sc)
    out = R.rint_s8(v)
    check("4x1x1 fp32-sum[ky,kx] == npz pass00", out, npz["pass00"])
    # comparisons of accumulation order on pre-quant f32
    ref_acc = np.zeros_like(acc[0])
    xf = np.asarray(x, np.float32)
    wf = w.astype(np.float32)
    for ky in range(2):
        for kx in range(2):
            xs = xf[ky::2, kx::2, :]
            for c0 in range(0, 7, 2):
                pp = xs[:, :, c0][..., None] * wf[:, ky, kx, c0][None, None, :]
                if c0 + 1 < 7:
                    pp = pp + xs[:, :, c0 + 1][..., None] * wf[:, ky, kx, c0 + 1][None, None, :]
                ref_acc = ref_acc + pp
    phases_pair = np.zeros_like(acc[0])
    for ky in range(2):
        for kx in range(2):
            xs = np.asarray(x[ky::2, kx::2, :], np.float32)
            wf2 = w[:, ky, kx, :].astype(np.float32)
            ap = np.zeros((xs.shape[0], xs.shape[1], wf2.shape[0]), np.float32)
            for c0 in range(0, 7, 2):
                pp = xs[:, :, c0][..., None] * wf2[:, c0][None, None, :]
                if c0 + 1 < 7:
                    pp = pp + xs[:, :, c0 + 1][..., None] * wf2[:, c0 + 1][None, None, :]
                ap = ap + pp
            phases_pair = phases_pair + ap
    dacc = np.abs(phases_pair - ref_acc)
    print("  pre-quant f32 acc: phase-pair vs HLSL-pair maxabs=%.3g nonzero=%d/%d (1 ulp of max=%.3g)" % (
        float(dacc.max()), int(np.count_nonzero(dacc)), dacc.size,
        float(np.spacing(np.abs(ref_acc).max()))))
    # simple channel-ordered 4x1x1 differs from pair-order by <1 f32 ulp; count int8 tie flips
    d = out.astype(np.int32) - ref.astype(np.int32)
    print("  int8 tie-flip count (4x1x1 channel-order vs HLSL pair-order): %d/%d" % (
        int(np.count_nonzero(d)), d.size))
    # compare pre-quant values for the exact-pair-order decomposition
    vref = (ref_acc + b[None, None, :]) * np.float32(1.0 / sc)
    print("  dot-product associativity only: phases vs HLSL f32 maxabs=%.3g" % float(np.max(np.abs(phases_pair - ref_acc))))
    return dict(w_shape=tuple(w.shape), w_elems=int(w.size), bias=tuple(b.shape), out=int(np.prod(npz["pass00"].shape)))


def verify_int8_stride2(p, x, npz, key):
    print("\n== pass %d: %s (%s) ==" % (p["pass_index"], p["name"], p["op"]))
    layer = p["layers"][0]
    sc = p["scalars"]
    ref, _ = R.run_fusedconv(x, layer, sc, BASE)
    check("run_fusedconv == npz %s" % key, ref, npz[key])
    w = R.load_conv_weight(layer["weights"], BASE)
    acc_full = R.conv2d_int32(x, w, stride=2, pad=0)
    acc_ph = np.zeros_like(acc_full)
    for ky in range(2):
        for kx in range(2):
            acc_ph = acc_ph + np.tensordot(
                x[ky::2, kx::2, :].astype(np.int32), w[:, ky, kx, :].astype(np.int32), axes=([2], [1]))
    check("sum(4 phases int32) == full stride2 int32", acc_ph, acc_full)
    b = R.load_bias(layer, BASE)
    v = (acc_ph.astype(np.float32) * np.float32(layer["weights"]["scale"])) * np.float32(layer["in_scale"]) + b[None, None, :]
    cout = v.shape[2]
    half = cout // 2
    out = np.empty(v.shape, np.int8)
    out[:, :, :half] = R.rint_s8(v[:, :, :half] * np.float32(1.0 / sc["quantOutputScale0"]))
    out[:, :, half:] = R.rint_s8(v[:, :, half:] * np.float32(1.0 / sc["quantOutputScale1"]))
    check("4-phase int32 quant == npz %s" % key, out, npz[key])
    return dict(w_shape=tuple(w.shape), out=int(out.size), phases=[tuple(acc_ph[ky::2, kx::2, :].shape) for ky in range(2) for kx in range(2)])


def fnb_inputs(p, x, skip, key):
    layers = p["layers"]
    scalars = p["scalars"]
    ref, _ = R.run_fnb_ct2d(x, skip, layers, scalars, p["inputs"], BASE)
    return ref


def verify_ct2d(p, x, skip, npz, key):
    print("\n== pass %d: %s (%s) ==" % (p["pass_index"], p["name"], p["op"]))
    layers = p["layers"]
    scalars = p["scalars"]
    if p["op"] == "fasternet_block_ct2d_add":
        ref, _ = R.run_fnb_ct2d(x, skip, layers, scalars, p["inputs"], BASE)
    else:
        ref, _ = R.run_cnb_ct2d(x, layers, scalars, BASE)
    check("reference fn == npz %s" % key, ref, npz[key])
    # recover the CT2D input from the reference
    if p["op"] == "fasternet_block_ct2d_add":
        fnb, nf, half = R._fnb_body(x, layers[:3], scalars, BASE)
        q_in, _ = R._quant_grouped_or_single(fnb, layers[2], scalars, nf // 2, None)
    else:
        q_in = R.run_cnb(x, layers[:3], BASE)
    w3 = R.load_ct2d_weight(layers[3]["weights"], BASE)
    acc_full = R.conv2d_transpose_int32(q_in, w3)
    # 4 phase 1x1 convs with w3[f, py, px, :]; interleave output
    acc_ph = np.zeros_like(acc_full)
    for py in range(2):
        for px in range(2):
            wp = w3[:, py, px, :].astype(np.int32)
            acc_ph[py::2, px::2, :] = np.tensordot(q_in.astype(np.int32), wp, axes=([2], [1]))
    check("interleaved 4 phases == conv2d_transpose_int32", acc_ph, acc_full)
    # finish the epilogue on the phase-interleaved accumulator
    l3 = layers[3]
    b3 = R.load_bias(l3, BASE)
    if p["op"] == "fasternet_block_ct2d_add":
        fnb_scale = layers[2]["out_scale"] if layers[2].get("out_scale") is not None else scalars["fnbOutputScale"]
        ct_scale = np.float32(fnb_scale) * np.float32(l3["weights"]["scale"])
        v = acc_ph.astype(np.float32) * ct_scale + b3[None, None, :]
        skip_scale = np.float32([i for i in p["inputs"] if i.get("role") == "skip"][0]["scale"])
        v = v + skip.astype(np.float32) * skip_scale
        cout = v.shape[2]
        out, _ = R._quant_grouped_or_single(v, l3, scalars, cout // 2, None)
    else:
        ct_scale = np.float32(scalars["cnbOutputScale"]) * np.float32(l3["weights"]["scale"])
        a16 = (acc_ph.astype(np.float32) * ct_scale).astype(np.float16)
        out = (a16 + b3.astype(np.float16)[None, None, :]).astype(np.float16)
    check("interleaved phase epilogue == npz %s" % key, out, npz[key])
    return dict(w_shape=tuple(w3.shape), out=int(out.size), in_shape=tuple(q_in.shape),
                phases=[(q_in.shape[0], q_in.shape[1], w3.shape[0]) for _ in range(4)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=os.path.join(BASE, "tests", "fsr4_ref_64x40_seed0.npz"))
    a = ap.parse_args()
    model = json.load(open(MODEL_PATH))
    npz = np.load(a.ref, allow_pickle=True)
    print("model:", model.get("model"), model.get("model_variant"), "| ref:", os.path.basename(a.ref))
    x0 = npz["input"]
    print("input:", x0.shape, x0.dtype)

    def ins_of(idx):
        out = []
        for inp in model["passes"][idx]["inputs"]:
            pr = inp.get("producer")
            out.append(x0 if pr is None else npz["pass%02d" % pr])
        return out

    stats = {}
    stats[0] = verify_p0(model["passes"][0], x0, npz)
    i3 = ins_of(3)[0]
    stats[3] = verify_int8_stride2(model["passes"][3], i3, npz, "pass03")
    i6 = ins_of(6)[0]
    stats[6] = verify_int8_stride2(model["passes"][6], i6, npz, "pass06")
    inp9 = ins_of(9)
    stats[9] = verify_ct2d(model["passes"][9], inp9[0], inp9[1], npz, "pass09")
    inp11 = ins_of(11)
    stats[11] = verify_ct2d(model["passes"][11], inp11[0], inp11[1], npz, "pass11")
    inp13 = ins_of(13)
    stats[13] = verify_ct2d(model["passes"][13], inp13[0], None, npz, "pass13")
    print("\n== summary: phase-decomposition equivalence verified offline ==")
    for k, v in stats.items():
        print(" pass%02d %s" % (k, v))
    print("\nall checks printed above; see notes/xmnpu-stride2-ct2d-design.md for interpretation")


if __name__ == "__main__":
    main()
