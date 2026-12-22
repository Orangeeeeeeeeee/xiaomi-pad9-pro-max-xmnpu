#!/usr/bin/env python3
"""int8 QConv 离线原语计划 + 垂直切片 plan 构造（task-89, kc-conv2）.

模块职责（不改共享 GC/lowering 文件）:
  1. 生成 `exactconv_int8.elf`：两模型全部 qconv 的 EO.ExactConvSpec 并集
     (u8 x s8 -> f32, phases=1, phase_base=0, bias=False, post_scale=None,
      w_scale=1.0 占位通过 validate；p1 内核不使用 w_scale)。
  2. 生成 `int8_kernels.elf`：xmnpu_int8_kernels 的 merge(s32)+dd_requant(u8)。
  3. 构造 v_480 (MobileNetV2 int8 第一层 1x1 C32->16) 垂直切片 plan:
       n0 exactconv  (stock int8 exactconv kernel, x_in x w_b -> p_f32)
       n1 merge      (Int8MergeS32Kernel, p_f32 x bias_p -> tot_s32)
       n2 dd         (Int8DdRequantU8Kernel, tot_s32 x r32_p + yzp -> y_u8)
     纯 numpy 本地端到端对拍 (EO.reference_exact + 内核指令级 sim vs golden)。
  4. 设备运行前须 lead 批准 + kc-guard2 provenance/registry + 持锁 timeout。
"""
import argparse
import hashlib
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import xmnpu_exactconv_ops as EO
import xmnpu_int8_device as D
import xmnpu_int8_kernels as K

KERNEL_DIR = os.path.join(ROOT, "artifacts", "xmnpu", "kernels")
EXACTCONV_ELF = "exactconv_int8.elf"
EXACTCONV_MODULE = "exactconv_int8_kernel.mida"
INT8_KERNELS_ELF = "int8_kernels.elf"
INT8_KERNELS_MODULE = "int8_kernels.mida"


def union_specs(w_mode="replicated"):
    """两模型全部 qconv 的唯一 ExactConvSpec，按 EO.kernel_name 升序."""
    specs = {}
    for tag in ("mobile", "shuffle"):
        ir, _, _ = D.load_model_ir(tag)
        plans = D.build_model_plans(ir, w_mode=w_mode)
        for pl in plans.values():
            for c in pl.exact_chunks:
                specs[EO.kernel_name(c.spec)] = c.spec
    return [specs[k] for k in sorted(specs)]


def exactconv_int8_elf_bytes(w_mode="replicated"):
    specs = union_specs(w_mode)
    return EO.build_elf_bytes(specs, module_name=EXACTCONV_MODULE), specs


def int8_kernels_elf_bytes():
    return K.build_elf_bytes()


def write_elfs(kernel_dir=None):
    """写 artifacts/xmnpu/kernels/{exactconv_int8.elf,int8_kernels.elf}."""
    kernel_dir = kernel_dir or KERNEL_DIR
    os.makedirs(kernel_dir, exist_ok=True)
    out = []
    ec, specs = exactconv_int8_elf_bytes()
    p1 = os.path.join(kernel_dir, EXACTCONV_ELF)
    open(p1, "wb").write(ec)
    out.append((p1, len(ec), hashlib.sha256(ec).hexdigest(), len(specs)))
    ik = int8_kernels_elf_bytes()
    p2 = os.path.join(kernel_dir, INT8_KERNELS_ELF)
    open(p2, "wb").write(ik)
    out.append((p2, len(ik), hashlib.sha256(ik).hexdigest(), 2))
    return out


def _tma_1d(name, fmt, n_blocks, gid):
    """1D tile kernel TMA descriptor 字符串（与 DemoAdd/dense 多行约定一致）."""
    return "arg=tma:%s:%d:%d:512,1,1:512,%d,1,1:512,1,1,1" % (name, fmt, gid, n_blocks)


def build_v480_slice(w_mode="replicated"):
    """构造 v_480 垂直切片计划 + 全量本地对拍数据.

    返回 dict: plan(str), files{name:bytes}, out_name, in_names, golden_sha,
               local summary, node ids, elf refs.
    """
    if w_mode != "replicated":
        raise ValueError("slice 目前只用 replicated 权重（broadcast TMA 待设备验证）")
    ir, feed, _ = D.load_model_ir("mobile")
    consts = D.const_env_from_ir(ir)
    metas = ir["buffers"]
    nd = next(n for n in ir["nodes"] if n.get("out") == "v_480_quantized")
    plan = D.build_plan(nd, consts, metas, w_mode=w_mode)
    g = plan.geom
    if any(sp.oc != g.OC for sp in plan.spans) or len(plan.spans) != 1:
        raise ValueError("v_480 应为单 span/单 chunk (got %d spans)" % len(plan.spans))
    c = plan.exact_chunks[0]
    spec = c.spec
    n_pix = c.n_pix
    oc = c.oc
    R = c.R
    nb = c.n_blocks
    assert R == EO.TILE // oc and nb * R == n_pix
    x, xs, xzp, wname, ws, wzp, ys, yzp, b = nd["in"]

    env = D.golden_forward(ir, feed)
    xarr = np.asarray(env[x], dtype=np.uint8)
    if xarr.size != n_pix * g.C:
        raise ValueError("x size %d != n_pix*C %d" % (xarr.size, n_pix * g.C))
    xflat = xarr.reshape(n_pix, g.C)
    if int(plan.xzp) != 0:
        raise ValueError("v_480 xzp=%d != 0" % plan.xzp)
    x_planes = xflat.reshape(1, n_pix, g.C).copy()
    ww = np.asarray(consts[wname], dtype=np.int8).reshape(oc, g.Cg, g.KH, g.KW)
    Wmat, _sumW = D.build_weight_matrices(g, ww, consts[wzp])   # [OC, K]
    assert Wmat.shape == (oc, g.C)
    w_phases = [Wmat.T.astype(np.int8)]                         # [C, OC]
    A_bytes = EO.pack_a(spec, x_planes)
    B_bytes = EO.pack_b(spec, w_phases, None, nb)

    # local chain: EO.reference_exact -> merge sim -> dd sim
    p_ref = EO.reference_exact(spec, x_planes, w_phases, None).astype(np.float32)
    partial_exact = xflat.astype(np.int64) @ Wmat.astype(np.int64).T
    if not np.array_equal(p_ref.astype(np.float64), partial_exact.astype(np.float64)):
        raise AssertionError("EO.reference_exact != int64 partial")

    bias_row = np.tile(plan.B_i32[:oc].astype(np.int32), R)
    r32_row = np.tile(plan.r32[:oc].astype(np.float32), R)
    p_bits = p_ref.reshape(nb, 512).view(np.uint32)
    b_bits = np.broadcast_to(bias_row.view(np.uint32), (nb, 512))
    merge_regs = K.simulate(K.merge_prog(), p_bits, b_bits)
    tot32 = merge_regs[1].view(np.int32).reshape(n_pix, oc)
    tot_ref = D.i32_wrap(partial_exact + plan.B_i32[:oc].astype(np.int64).reshape(1, -1)).astype(np.int32)
    merge_mismatch = int((tot32 != tot_ref.reshape(n_pix, oc)).sum())
    if merge_mismatch:
        raise AssertionError("merge sim mismatch %d" % merge_mismatch)

    r_bits = np.broadcast_to(r32_row.view(np.uint32), (nb, 512))
    dd_regs = K.simulate(K.dd_requant_prog(), tot32.reshape(nb, 512).view(np.uint32),
                         r_bits, yzp_f32=float(int(plan.yzp)))
    out8 = (dd_regs[10] & 0xFF).astype(np.uint8).reshape(n_pix, oc)
    gold8 = np.asarray(env[nd["out"]], dtype=np.uint8).reshape(n_pix, oc)
    dd_gold_mismatch = int((out8 != gold8).sum())
    ref64, _ = D.exact64_requant(tot32, plan.r32[:oc], int(plan.yzp), "u8")
    dd_exact64_mismatch = int((out8 != ref64.reshape(n_pix, oc)).sum())
    if dd_gold_mismatch or dd_exact64_mismatch:
        raise AssertionError("dd sim mismatch gold=%d exact64=%d" % (dd_gold_mismatch, dd_exact64_mismatch))

    # ---- buffers / plan ----
    x_size = n_pix * g.C
    p_size = nb * 512 * 4                       # f32 partial [n_blocks,512]
    s32_size = nb * 512 * 4
    y_size = nb * 512                           # u8 compact
    assert p_size == c.c_bytes
    bufs = [
        ("x_in", x_size, "in"),
        ("w_b", len(B_bytes), "in"),
        ("p_f32", p_size, "zero"),
        ("bias_p", s32_size, "in"),
        ("tot_s32", s32_size, "zero"),
        ("r32_p", s32_size, "in"),
        ("y_u8", y_size, "out"),
    ]
    lines = ["# xmnpu int8 slice plan (task-89 kc-conv2; v_480 EC->merge->dd, local verified)"]
    for name, size, init in bufs:
        lines.append("buf %s %d %s" % (name, size, init))
    ec_tma = EO.tma_arg_strings(spec, n_pix)
    ec_tma = [t.replace("tma:A:", "tma:x_in:", 1).replace(
        "tma:B:", "tma:w_b:", 1).replace("tma:C:", "tma:p_f32:", 1) for t in ec_tma]
    ec_args = ["arg=" + t for t in ec_tma] + ["arg=u32:0", "arg=u32:0", "arg=u32:0"]
    lines.append("node n0_exactconv %s %s %s block=512 dispatch=%d traversal=0 shared=0x20000"
                 % (EXACTCONV_ELF, EO.kernel_name(spec), " ".join(ec_args), nb))
    mg_args = [_tma_1d("p_f32", 3, nb, 0), _tma_1d("bias_p", 3, nb, 1), _tma_1d("tot_s32", 3, nb, 2),
               "arg=u32:0", "arg=u32:0", "arg=u32:0"]
    lines.append("node n1_merge %s %s %s block=512 dispatch=%d traversal=0 shared=0x20000"
                 % (INT8_KERNELS_ELF, K.MERGE_NAME, " ".join(mg_args), nb))
    yzp_bits = K.f32_bits(float(int(plan.yzp)))
    dd_args = [_tma_1d("tot_s32", 3, nb, 0), _tma_1d("r32_p", 3, nb, 1), _tma_1d("y_u8", 1, nb, 2),
               "arg=u32:%d" % yzp_bits, "arg=u32:0", "arg=u32:0"]
    lines.append("node n2_dd %s %s %s block=512 dispatch=%d traversal=0 shared=0x20000"
                 % (INT8_KERNELS_ELF, K.DD_NAME, " ".join(dd_args), nb))
    lines.append("edge n0_exactconv n1_merge")
    lines.append("edge n1_merge n2_dd")
    plan_text = "\n".join(lines) + "\n"

    files = {
        "x_in": xflat.tobytes(),
        "w_b": B_bytes,
        "bias_p": np.broadcast_to(bias_row, (nb, 512)).astype("<i4").tobytes(),
        "r32_p": np.broadcast_to(r32_row, (nb, 512)).astype("<f4").tobytes(),
    }
    out_bytes = out8.tobytes()
    golden_sha = hashlib.sha256(gold8.tobytes()).hexdigest()
    summary = {
        "layer": nd["out"], "x_shape": list(g_shape(g)), "OC": int(oc), "C": int(g.C),
        "n_pix": int(n_pix), "R": int(R), "n_blocks": int(nb),
        "yzp": int(plan.yzp), "xzp": int(plan.xzp),
        "spec": EO.kernel_name(spec),
        "kernels": {"exactconv": EO.kernel_name(spec), "merge": K.MERGE_NAME, "dd": K.DD_NAME},
        "sim": {"merge_mismatch": merge_mismatch, "dd_gold_mismatch": dd_gold_mismatch,
                "dd_exact64_mismatch": dd_exact64_mismatch},
        "out_sha256": hashlib.sha256(out_bytes).hexdigest(),
        "golden_sha256": golden_sha,
        "buf_sizes": {n: s for n, s, _ in bufs},
    }
    return {"plan": plan_text, "files": files, "out_name": "y_u8",
            "in_names": ["x_in", "w_b", "bias_p", "r32_p"],
            "out_bytes": out_bytes, "summary": summary,
            "elfs": {EXACTCONV_ELF: exactconv_int8_elf_bytes()[0],
                     INT8_KERNELS_ELF: int8_kernels_elf_bytes()}}


def g_shape(g):
    return [g.N, g.OH, g.OW, g.C]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-elfs", action="store_true")
    ap.add_argument("--slice", action="store_true", help="build + local verify v_480 slice")
    ap.add_argument("--out-dir", default="/tmp/kc_conv2_int8/v480_slice")
    a = ap.parse_args(argv)
    if a.write_elfs:
        for p, n, sha, ns in write_elfs():
            print("wrote %s (%d B, %d specs, sha256 %s)" % (p, n, ns, sha))
    if a.slice:
        os.makedirs(a.out_dir, exist_ok=True)
        sl = build_v480_slice()
        open(os.path.join(a.out_dir, "plan.xkg"), "w").write(sl["plan"])
        for name, data in sl["files"].items():
            open(os.path.join(a.out_dir, name + ".bin"), "wb").write(data)
        open(os.path.join(a.out_dir, "golden_y_u8.bin"), "wb").write(sl["out_bytes"])
        for name, data in sl["elfs"].items():
            open(os.path.join(a.out_dir, name), "wb").write(data)
        import json
        open(os.path.join(a.out_dir, "slice.json"), "w").write(json.dumps(sl["summary"], indent=2, ensure_ascii=False))
        print("slice written:", a.out_dir)
        print(json.dumps(sl["summary"], indent=2, ensure_ascii=False))
        print("plan sha256:", hashlib.sha256(sl["plan"].encode()).hexdigest(),
              "bytes:", len(sl["plan"]))
    if not (a.write_elfs or a.slice):
        ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
