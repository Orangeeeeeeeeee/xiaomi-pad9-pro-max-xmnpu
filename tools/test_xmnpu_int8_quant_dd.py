#!/usr/bin/env python3
"""xmnpu_int8_quant_dd.py 回归测试（离线，无设备）.

覆盖：
  1. ELF 确定性 / SHA256 / kernel 元数据（独立 int8_quant_dd.elf）；
  2. numpy 配方 vs 指令级仿真逐位一致 + golden（含 tie / 特殊值）；
  3. 真实 19 个 quant 节点（mobile 1 + shuffle 18）全量 1,120,576 元素 0 mismatch；
  4. kc-ir 两个近 half 反例（shuffle x=0.035825423896312714→2；mobile
     x=-0.5131072998046875→87）；
  5. 模型 scale 的 near-half ±256 ulp 定向扫描 + 随机压力 0 mismatch。
"""
import hashlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xmnpu_int8_quant_dd as DD
import xmnpu_int8_device as D
import xmnpu_int8_qdq as Q


def test_elf():
    w1 = DD.quant_dd_words()
    w2 = DD.quant_dd_words()
    assert w1 == w2
    e1 = DD.build_elf_bytes()
    e2 = DD.build_elf_bytes()
    assert e1 == e2
    assert len(w1) > 0
    print("  words", len(w1), "ELF", len(e1), "sha256",
          hashlib.sha256(e1).hexdigest())


def test_recipe_vs_sim_vs_gold():
    rng = np.random.default_rng(3)
    scales = [0.0235294122248888, 0.004386071115732193, 1.0 / 88.0, 0.5, 1.5, 2.0]
    for sc in scales:
        for zp in (0, 10, 119, 255):
            x = rng.normal(0, 30, 512 * 2).astype(np.float32)
            x[0] = 0.0; x[1] = -0.0; x[2] = 1e-30; x[3] = 1e30
            got = DD.simulate_quant(x, sc, zp)
            rec = DD.quant_dd_recipe(x, sc, zp)
            gld = DD.gold_quant(x, sc, zp)
            assert (got == rec).all()
            assert (got == gld).all()
    # exact ties (RNE) + signed zero
    for sc, xs in [(1.5, [2.25, 4.5, -2.25]), (2.0, [1.0, 3.0, 5.0]),
                   (0.5, [0.75, 1.25]), (1.0, [0.5, 1.5, 2.5, 3.5]),
                   (0.25, [0.375, 0.625, 1.125])]:
        arr = np.array(xs, dtype=np.float32)
        got = DD.simulate_quant(arr, sc, 0)
        gld = DD.gold_quant(arr, sc, 0)
        assert (got == gld).all(), (sc, got, gld)


def test_counterexamples():
    # kc-ir 反例（naive 单倒数 f32 乘法/除法近似会错）
    for sc, x, exp in [(np.float32(0.035825423896312714), np.float32(0.035825423896312714), None)]:
        pass
    # shuffle v_409: scale 由模型节点读取并验证
    mods = Q.load_qdq_models()
    nodes = Q.collect_nodes(mods)
    by = {(r["tag"], r["out"]): r for r in nodes if r["op"] == "quant_u8_f32"}
    r1 = by[("shuffle", "v_409_quantized")]
    g1 = DD.simulate_quant(np.array([0.035825423896312714], dtype=np.float32),
                           r1["scale"], r1["zp"])
    assert int(g1[0]) == 2, int(g1[0])
    r2 = by[("mobile", "v_input_quantized")]
    g2 = DD.simulate_quant(np.array([-0.5131072998046875], dtype=np.float32),
                           r2["scale"], r2["zp"])
    assert int(g2[0]) == 87, int(g2[0])


def test_real_nodes():
    mods = Q.load_qdq_models()
    nodes = Q.collect_nodes(mods)
    envs = {}
    for tag in ("mobile", "shuffle"):
        ir, feed, _ = D.load_model_ir(tag)
        envs[tag] = D.golden_forward(ir, feed)
    tot = 0
    nq = 0
    for r in nodes:
        if r["op"] != "quant_u8_f32":
            continue
        x = np.asarray(envs[r["tag"]][r["in_name"]], dtype=np.float32).ravel()
        got = DD.simulate_quant(x, r["scale"], r["zp"])
        gld = np.asarray(envs[r["tag"]][r["out"]], dtype=np.uint8).ravel()
        bad = int((got != gld).sum())
        assert bad == 0, (r["tag"], r["out"], bad)
        tot += x.size
        nq += 1
    assert nq == 19 and tot == 1120576, (nq, tot)
    print("  real quant nodes", nq, "elements", tot, "bad 0")


def test_stress():
    mods = Q.load_qdq_models()
    nodes = Q.collect_nodes(mods)
    scales = sorted(set(float(np.float32(r["scale"])) for r in nodes
                        if r["op"] == "quant_u8_f32"))
    rng = np.random.default_rng(11)
    total = 0
    for sc in scales:
        x = rng.normal(0, 50, 50000).astype(np.float32)
        got = DD.simulate_quant(x, sc, 7)
        gld = DD.gold_quant(x, sc, 7)
        assert (got == gld).all(), ("random", sc, int((got != gld).sum()))
        total += x.size
        ks = np.repeat(np.arange(-300, 600, dtype=np.int64), 512)
        offs = np.tile(np.arange(-256, 256, dtype=np.int64), len(ks) // 512)
        xb = ((ks + 0.5).astype(np.float64) * sc).astype(np.float32)
        ulp = np.spacing(np.abs(xb).astype(np.float32))
        xv = (xb.astype(np.float64) +
              offs.astype(np.float64) * ulp.astype(np.float64)).astype(np.float32)
        got = DD.simulate_quant(xv, sc, 13)
        gld = DD.gold_quant(xv, sc, 13)
        assert (got == gld).all(), ("nearhalf", sc, int((got != gld).sum()))
        total += xv.size
    print("  stress elements", total, "bad 0")


def test_make_gc_node_half_provided():
    import xmnpu_int8_quant_dd as DD
    ih0, il0 = DD.inv2(0.25)
    node_all, N = DD.make_gc_node("x", "zp", "y", 0.25, 7, 10)
    assert N == 512
    assert node_all["ih_bits"] == DD.f32_bits(ih0)
    assert node_all["il_bits"] == DD.f32_bits(il0)
    # half-provided: only ih_bits given, il_bits computed without overwriting
    given_ih = 12345
    node_half, _ = DD.make_gc_node("x", "zp", "y", 0.25, 7, 10,
                                   ih_bits=given_ih)
    assert node_half["ih_bits"] == given_ih
    assert node_half["il_bits"] == DD.f32_bits(il0)
    # only il_bits given
    given_il = 54321
    node_half2, _ = DD.make_gc_node("x", "zp", "y", 0.25, 7, 10,
                                    il_bits=given_il)
    assert node_half2["ih_bits"] == DD.f32_bits(ih0)
    assert node_half2["il_bits"] == given_il
    # both provided
    node_both, _ = DD.make_gc_node("x", "zp", "y", 0.25, 7, 10,
                                   ih_bits=111, il_bits=222)
    assert node_both["ih_bits"] == 111
    assert node_both["il_bits"] == 222
    print("  make_gc_node half-provided OK")


def main():
    for fn in (test_elf, test_recipe_vs_sim_vs_gold, test_counterexamples,
               test_real_nodes, test_stress, test_make_gc_node_half_provided):
        print(fn.__name__)
        fn()
    print("all quant_dd tests PASS")


if __name__ == "__main__":
    main()
