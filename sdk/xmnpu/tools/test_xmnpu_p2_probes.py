#!/usr/bin/env python3
"""P2 探针本地回归（kc-elem task-75 阶段 1/2/3 本地材料；仅主机，不触设备）.

用法：
  tools/mlvenv/bin/python tools/test_xmnpu_p2_probes.py              # 默认本地（不触设备）
  tools/mlvenv/bin/python tools/test_xmnpu_p2_probes.py --emit DIR   # 额外写探针产物到 DIR

覆盖：
  * P-M1-loop `aluLoopProbe`：48 words、逐字节重建原型 sha256=6502085d..、
    slot4 (u64) 计数、VMEM 默认 launch args；
  * P-L1-pack `ProbePackRowF32`：3 描述符、box=512、2-pass body（+1024B）、
    几何负例（width!=256 / rows 奇 / rows<2 / n_pass!=2 / stride!=512 / Rblk>65535）；
  * 参考公式（numpy）与确定性 IO；selftest/refcheck；emit 产物/manifest/清理；
  * 阶段 2 元数据：P-M1-loop 真机单次 PASS 常量/证据 sha（2026-12-22 06:20；
    plan 字节保持不变 sha256=4aa73f93..，证据见 artifacts/xmnpu/p2probes/）；
  * 阶段 3 本地材料：`PACK_TEMPLATE` 精确结构契约（160/156 words、body 64..112、
    pass0 22w / pass1 26w、meta/arg、负例清单）与 `stage_status()`；
  * 阶段 3b P-L1-pack-v2 `ProbePackRowF32V2`（sha256=1cf3a633..）：同几何/参数/
    期望；body 46w（pass0 20w 到 a20 止无 sync7/sync3；pass1 26w 尾 a20;sync7;
    sync3），word 110 紧接 suffix d4c/06；PACK_V2_TEMPLATE/负例/窗口模型对拍；
    **真机 08:32 单次 FAIL**（out sha 与 v1 相同 e5c991de..；证据 device_pl1_v2*）；
  * `--device` 默认拒绝（不访问 adb/NPU；真机只能 lead 窗口 + kc-guard 放行）。
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(WS, "tools"))

import xmnpu_elf as E  # noqa: E402
import xmnpu_kernels_p2probe as KP  # noqa: E402
import xmnpu_p2_probes as P  # noqa: E402
import xmnpu_p2_rowfallback as RF  # noqa: E402

PM1_SHA = "6502085dd8f78a51cc0e60b8126d295fb33d1b1cd29bd849a52f6763d8a22ba2"
PACK_SHA = "f339c7137e58a00b0b27004245f0a764f33bb5a5dbc9571fab15bd4acb5a3481"
PM1_PLAN_SHA = "4aa73f932723c3972d53cc83894228775835c58701612154efc4e0918067a877"
PACK_PLAN_SHA = "88de6223724eb32a35d833c95a1554e1ce878d9fc8fdbdabdafe7fab9173eb8c"
PM1_OUT_SHA = "ed2e27076a663527be8c387e42f1971eaf07295bbf00d210a1cbb8069998384e"
PACK_OUT_SHA = "e5c991dedeb012f395a674abce1fd015ffb183e5ce547fc69317ed832547847e"
PACK_EXPECTED_SHA = "5dd41c78bd0b3d8750047faad8930964ab0a6ba6480002a67006c10c57f14dd8"
PACK_LOG_SHA = "44ae08cea8010f8ffa92ef262d37cb2c6a18d25ff16257aed5f442d44506fab2"
PACK_V2_SHA = "1cf3a6338f01ae4824c781b3632e00ff2ca549844beacb40e93fb777674f992e"
PACK_V2_PLAN_SHA = "cdb80be06e3b1d8c69bfd9718e2cb77e5ced929ea5614ee075d8bc4effef9f2e"
PACK_V2_INPUT_SHA = "e4a2e576b991b39dcfc242532f3ce487920daf9e0bf4d7559d8b111ca9932615"
PACK_V2_EXPECTED_SHA = "5dd41c78bd0b3d8750047faad8930964ab0a6ba6480002a67006c10c57f14dd8"
PACK_V2_LOG_SHA = "db2733e0cc0e46dcf7c11335dbb03630ebac219795452d7000489f8fc089a343"
ROW_SCALAR_ELF_SHA = "d356818794d4d176921dab6b953a794fae00ea3f86348543040986c5e927114c"
ROW_PARAM_ELF_SHA = "c25b43fba28c74cd3257524aba5a2b985c1caa09b1a4bd54197408245e78cac9"
ROW_SCALAR_PLAN_SHA = "7aaf2bc9bf69d70cc9743ac32821b6d56a29e2ed04844cadd36aa856b812379d"
ROW_PARAM_PLAN_SHA = "f853111947ca9d935269d43f34661306d947420d4463187e322aa488092c6f95"
ROW_P_SHA = "f2341617b871af07b5e9529a60b449a7adfc1a3c11271145359c6aed16cafd5e"


class Checker:
    def __init__(self):
        self.n = 0
        self.bad = 0

    def expect(self, name, cond, detail=""):
        self.n += 1
        ok = bool(cond)
        if not ok:
            self.bad += 1
        print("  [check] %-44s %s%s" % (name, "PASS" if ok else "FAIL",
                                        ("" if ok or not detail else " (" + str(detail) + ")")))
        return ok

    def raises(self, name, fn, exc=Exception, contains=None):
        try:
            fn()
        except exc as e:
            ok = contains is None or contains in str(e)
            return self.expect(name, ok, str(e))
        except Exception as e:  # wrong type
            return self.expect(name, False, "%s: %s" % (type(e).__name__, e))
        return self.expect(name, False, "no exception raised")


def _elf_words(path):
    elf = E.MidaElf.load(path)
    k = elf.kernels[0]
    return len(k.text) // 8, [int.from_bytes(k.text[i:i + 8], "little")
                              for i in range(0, len(k.text), 8)]


def local_checks():
    c = Checker()
    print("== geometry / prototype ==")

    meta1 = KP.build_pm1_alu_loop(write=False)
    c.expect("pm1_sha_prototype", meta1["sha256"] == PM1_SHA, meta1["sha256"])
    c.expect("pm1_words_48", meta1["words"] == 48 and meta1["total_words"] == 48)
    c.expect("pm1_module", meta1["module"] == "kc.alu.loop.mida", meta1["module"])
    c.expect("pm1_prototype_match", meta1["prototype_match"] is True)
    c.expect("pm1_k_arg", meta1["k_arg"] == "000302030403", meta1["k_arg"])
    c.expect("pm1_args", meta1["args"] == ["arg=ptr:out", "arg=ptr:in", "arg=u64:8"],
             meta1["args"])
    c.expect("pm1_default_launch",
             meta1["launch"] == {"block": [128, 1, 1], "dispatch": [1, 1, 1],
                                 "traversal": 1, "shared": 0x20000})
    c.expect("pm1_args_len16",
             KP.pm1_loop_args(16)[-1] == "arg=u64:16")
    c.raises("pm1_len_0_reject", lambda: KP.pm1_loop_args(0), KP.P2ProbeError)
    c.raises("pm1_len_1025_reject", lambda: KP.pm1_loop_args(1025), KP.P2ProbeError)

    meta = KP.build_pl1_desc_pack_f32(4, 256, write=False)
    c.expect("pack_sha", meta["sha256"] == PACK_SHA, meta["sha256"])
    c.expect("pack_words", meta["words"] == 156 and meta["total_words"] == 156
             and meta["elf_text_words"] == 160,
             (meta["words"], meta["total_words"], meta["elf_text_words"]))
    c.expect("pack_geom", (meta["W"], meta["R"], meta["stride"], meta["tile_w"],
                          meta["rows_per_block"], meta["dispatch"], meta["n_pass"])
             == (256, 4, 512, 512, 2, 2, 2))
    c.expect("pack_inplace", meta["in_place"] is True and meta["buffers"] == ["t", "t", "t"])
    c.expect("pack_buf_bytes", meta["buf_bytes"] == 4096)
    c.expect("pack_params_bits", meta["p6_bits"] == 0x3FC00000 and meta["p7_bits"] == 0xBE800000)
    c.expect("pack_tma_geom", meta["tma"] == {"p1": "512,2,1", "p2": "512,2,1,1",
                                              "p3": "512,1,1,1"}, meta["tma"])
    c.expect("pack_box_le_512", int(meta["tma"]["p3"].split(",")[0]) <= 512)
    args = meta["args"]
    c.expect("pack_args_6", len(args) == 6 and
             args[3:] == ["arg=u32:1069547520", "arg=u32:3196059648", "arg=u32:0"], args)
    c.expect("pack_args_3tma",
             all(a.startswith("arg=tma:t:3:%d:" % g) for g, a in enumerate(args[:3])))
    c.expect("pack_pass_base", meta["pass_base_bytes"] == [0, 1024])
    c.expect("pack_body_words", meta["body_words"] == 48)

    # 几何/参数负例
    c.raises("pack_bad_width", lambda: KP.build_pl1_desc_pack_f32(4, 128, write=False),
             KP.P2ProbeError, "width")
    c.raises("pack_odd_rows", lambda: KP.build_pl1_desc_pack_f32(3, 256, write=False),
             KP.P2ProbeError, "rows")
    c.raises("pack_rows_lt2", lambda: KP.build_pl1_desc_pack_f32(0, 256, write=False),
             KP.P2ProbeError, "rows")
    c.raises("pack_npass", lambda: KP.build_pl1_desc_pack_f32(4, 256, n_pass=1, write=False),
             KP.P2ProbeError, "n_pass")
    c.raises("pack_stride", lambda: KP.build_pl1_desc_pack_f32(4, 256, stride=256, write=False),
             KP.P2ProbeError, "stride")
    c.raises("pack_rblk", lambda: KP.build_pl1_desc_pack_f32(2 * 65536, 256, write=False),
             KP.P2ProbeError, "u16 rows")
    c.raises("pack_write_no_dir", lambda: KP.build_pl1_desc_pack_f32(4, 256),
             KP.P2ProbeError, "out_dir")

    print("== P-L1-pack-v2 ==")
    m2 = KP.build_pl1_desc_pack_v2_f32(4, 256, write=False)
    c.expect("v2_sha", m2["sha256"] == PACK_V2_SHA, m2["sha256"])
    c.expect("v2_words", m2["words"] == 154 and m2["total_words"] == 154
             and m2["elf_text_words"] == 160 and m2["body_words"] == 46,
             (m2["words"], m2["elf_text_words"], m2["body_words"]))
    c.expect("v2_kernel_meta", m2["kernel"] == "ProbePackRowF32V2"
             and m2["probe"] == "P-L1-pack-v2"
             and m2["template"] == "multi_tma_pass_v2")
    c.expect("v2_geom_same_as_v1",
             (m2["W"], m2["R"], m2["stride"], m2["tile_w"], m2["rows_per_block"],
              m2["dispatch"], m2["n_pass"], m2["in_place"], m2["buffers"],
              m2["buf_bytes"], m2["p6_bits"], m2["p7_bits"], m2["tma"])
             == (256, 4, 512, 512, 2, 2, 2, True, ["t", "t", "t"], 4096,
                 0x3FC00000, 0xBE800000,
                 {"p1": "512,2,1", "p2": "512,2,1,1", "p3": "512,1,1,1"}))
    c.expect("v2_args_same_as_v1", m2["args"] == meta["args"], m2["args"])
    c.expect("v2_pass_base_same", m2["pass_base_bytes"] == [0, 1024])
    c.expect("v2_pass_sync_tail", m2["pass_sync_tail"] == {"pass0": False, "pass1": True},
             m2["pass_sync_tail"])
    c.expect("v2_pass_words", m2["pass_words"] == {"pass0": 20, "pass1": 26},
             m2["pass_words"])
    c.expect("v2_word_layout", m2["word_layout"] == {
        "presave": [0, 9], "prefix": [9, 64], "pass0": [64, 84],
        "pass1": [84, 110], "suffix": [110, 154], "nop_pad": [154, 160]},
        m2["word_layout"])
    c.expect("v2_key_word_idx", m2["key_word_idx"] == {
        "pass0_a00": 72, "pass0_a20": 83, "pass1_a00": 96, "pass1_a20": 107,
        "sync7": 108, "sync3": 109, "suffix_d4c06": 110, "suffix_c00": [116, 117]},
        m2["key_word_idx"])
    c.expect("v2_c_layout", m2["c_layout"]["box_bytes"] == 2048
             and m2["c_layout"]["store_bytes"] == 4096
             and m2["c_layout"]["pass0_c_bytes"] == [0, 2048]
             and m2["c_layout"]["pass1_c_bytes"] == [1024, 3072]
             and m2["c_layout"]["pass1_visible_c_bytes"] == [1024, 2048],
             m2["c_layout"])
    c.raises("v2_bad_width", lambda: KP.build_pl1_desc_pack_v2_f32(4, 128, write=False),
             KP.P2ProbeError, "width")
    c.raises("v2_odd_rows", lambda: KP.build_pl1_desc_pack_v2_f32(3, 256, write=False),
             KP.P2ProbeError, "rows")
    c.raises("v2_rows_0", lambda: KP.build_pl1_desc_pack_v2_f32(0, 256, write=False),
             KP.P2ProbeError, "rows")
    c.raises("v2_stride", lambda: KP.build_pl1_desc_pack_v2_f32(4, 256, stride=256, write=False),
             KP.P2ProbeError, "stride")
    c.raises("v2_rblk", lambda: KP.build_pl1_desc_pack_v2_f32(2 * 65536, 256, write=False),
             KP.P2ProbeError, "u16 rows")
    c.raises("v2_write_no_dir", lambda: KP.build_pl1_desc_pack_v2_f32(4, 256),
             KP.P2ProbeError, "out_dir")
    # 窗口模型（CPU）：C 布局自洽，输出 == ref（4 行 1024 f32）
    v2p6 = KP.bits_to_f32(KP.PL1_P6_BITS)
    v2p7 = KP.bits_to_f32(KP.PL1_P7_BITS)
    xw = np.random.default_rng(99).normal(size=(4, 256)).astype(np.float32)
    yw = KP.ref_pl1_pack_f32(xw, v2p6, v2p7)
    ysim, simdet = KP.simulate_pl1_pack_windows(xw, v2p6, v2p7)
    c.expect("v2_window_sim_matches_ref", np.array_equal(ysim, yw))
    c.expect("v2_window_sim_details",
             simdet["box_bytes"] == 2048 and simdet["blocks"] == 2
             and simdet["pass0_c_range"] == [0, 2048]
             and simdet["pass1_c_range"] == [1024, 3072]
             and simdet["pass1_store_visible"] == [1024, 2048]
             and simdet["store_bytes"] == 4096, simdet)
    # 窗口模型可分辨 f0/f1（若 pass1 未生效则第 1/3 行应为 f0 != ref）
    f0_all = np.add(np.multiply(xw, v2p6, dtype=np.float32), v2p7, dtype=np.float32)
    c.expect("v2_window_sim_not_f0", not np.array_equal(ysim, f0_all))

    print("== refs / numpy formulas ==")
    ref = KP.ref_pm1_alu_loop_out(8, 4096)
    c.expect("loop_ref_1to8", ref[:8].tolist() == [float(i + 1) for i in range(8)])
    c.expect("loop_ref_tail_zero", not ref[8:].any() and ref.size == 1024)
    ref16 = KP.ref_pm1_alu_loop_out(16, 4096)
    c.expect("loop_ref_len16", ref16[:16].tolist() == [float(i + 1) for i in range(16)]
             and not ref16[16:].any())

    p6 = KP.bits_to_f32(KP.PL1_P6_BITS)
    p7 = KP.bits_to_f32(KP.PL1_P7_BITS)
    c.expect("bits_f32", float(p6) == 1.5 and float(p7) == -0.25, (p6, p7))
    z = np.zeros((4, 256), dtype=np.float32)
    yz = KP.ref_pl1_pack_f32(z, p6, p7)
    c.expect("pack_ref_zero_rows", np.all(yz[0] == p7) and np.all(yz[1] == p6)
             and np.all(yz[2] == p7) and np.all(yz[3] == p6))
    one = np.ones((2, 256), dtype=np.float32)
    yo = KP.ref_pl1_pack_f32(one, p6, p7)
    c.expect("pack_ref_one_rows", np.all(yo[0] == np.float32(1.25))
             and np.all(yo[1] == np.float32(1.25)), (yo[0, 0], yo[1, 0]))
    rng = np.random.default_rng(7)
    x = rng.normal(size=(4, 256)).astype(np.float32)
    y = KP.ref_pl1_pack_f32(x, p6, p7)
    c.expect("pack_ref_formula", np.array_equal(
        y[0], (x[0] * p6) + p7) and np.array_equal(y[1], (x[1] * p7) + p6))
    c.expect("pack_ref_rows_differ", not np.array_equal(y[0], y[2]))

    xb, yb = P.pack_io()
    c.expect("pack_io_size", len(xb) == 4096 and len(yb) == 4096)
    c.expect("pack_io_deterministic", P.pack_io() == (xb, yb))
    xr = np.frombuffer(xb, dtype="<f4").reshape(4, 256)
    yr = np.frombuffer(yb, dtype="<f4").reshape(4, 256)
    c.expect("pack_io_matches_ref", np.array_equal(yr, KP.ref_pl1_pack_f32(xr, p6, p7)))
    c.expect("pack_io_nontrivial", bool(np.any(np.abs(yr) > 0.5)) and bool(np.any(xr != 0)))

    rc = P.refcheck()
    c.expect("refcheck_all_pass", all(v == "PASS" for v in rc.values()), rc)
    c.expect("refcheck_has_v2", rc.get("pack_v2_ref") == "PASS", rc)

    print("== selftest / plan ==")
    st = KP.self_test(write=False)
    names = [m["probe"] for m in st]
    c.expect("selftest_probes", names == ["P-M1-loop", "P-L1-pack", "P-L1-pack-v2",
                                          "P-M1-ref"], names)
    c.expect("selftest_shas", st[0]["sha256"] == PM1_SHA and st[1]["sha256"] == PACK_SHA
             and st[2]["sha256"] == PACK_V2_SHA)
    c.expect("selftest_ref_words", st[3]["total_words"] == 131, st[3]["total_words"])

    print("== stage 2/3 metadata (local-only) ==")
    dr = P.PM1_DEVICE_RESULT
    c.expect("pm1_device_pass", dr["status"] == "PASS" and dr["runs"] == 1
             and dr["probe"] == "P-M1-loop")
    c.expect("pm1_device_sha", dr["out_sha256"] == PM1_OUT_SHA
             and dr["expected_sha256"] == PM1_OUT_SHA
             and dr["elf_sha256"] == PM1_SHA and dr["plan_sha256"] == PM1_PLAN_SHA)
    c.expect("pm1_device_sync", dr["sync"] == {"StreamSync": 0, "DeviceSync": 0}
             and dr["launch"] == {"block": [128, 1, 1], "dispatch": [1, 1, 1],
                                  "traversal": 1, "shared": 0x20000}, dr["launch"])
    c.expect("pm1_device_health", dr["health"].startswith("before/after:")
             and "no reboot" in dr["health"] and len(dr["boot_id"]) == 36)
    pr = P.PACK_DEVICE_RESULT
    c.expect("pl1_device_fail_record",
             pr["status"] == "FAIL" and pr["runs"] == 1
             and pr["probe"] == "P-L1-pack" and pr["out_sha256"] == PACK_OUT_SHA
             and pr["expected_sha256"] == PACK_EXPECTED_SHA
             and pr["elf_sha256"] == PACK_SHA and pr["plan_sha256"] == PACK_PLAN_SHA
             and pr["log_sha256"] == PACK_LOG_SHA
             and pr["sync"] == {"StreamSync": 0, "DeviceSync": 0}
             and "out == f0(x)" in pr["result"]
             and "2521/2521" in pr["root_cause_evidence"], pr["result"])
    # 证据文件：out 必须逐元素等于 pass0 公式 f0(x)（4 行 1024 f32 全中），
    # expected 的 row1/row3 为 f1(x)（证明 pass1 未生效）。
    base = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "artifacts", "xmnpu", "p2probes")
    out_p = os.path.join(base, "device_pl1_out.bin")
    log_p = os.path.join(base, "device_pl1.log")
    if os.path.exists(out_p) and os.path.exists(log_p):
        out_b = open(out_p, "rb").read()
        c.expect("pl1_evidence_out_sha",
                 hashlib.sha256(out_b).hexdigest() == PACK_OUT_SHA)
        c.expect("pl1_evidence_log_sha",
                 hashlib.sha256(open(log_p, "rb").read()).hexdigest() == PACK_LOG_SHA)
        c.expect("pl1_evidence_log_sync",
                 b"StreamSync=0 DeviceSync=0" in open(log_p, "rb").read())
        xb2, yb2 = P.pack_io()
        out_f = np.frombuffer(out_b, dtype="<f4").reshape(4, 256)
        xf = np.frombuffer(xb2, dtype="<f4").reshape(4, 256)
        p6f = np.uint32(0x3FC00000).view(np.float32)
        p7f = np.uint32(0xBE800000).view(np.float32)
        f0 = (xf * p6f + p7f).astype("<f4")
        c.expect("pl1_evidence_out_is_pass0_f0", np.array_equal(out_f, f0))
        c.expect("pl1_evidence_expected_differs",
                 not np.array_equal(out_b, yb2))
    pt = P.PACK_TEMPLATE
    c.expect("pack_template_name", pt["namespace"] == "multi_tma_pass_v1"
             and pt["kernel"] == "ProbePackRowF32"
             and "device FAIL 07:05" in pt["status"]
             and "multi_tma_pass_v2" in pt["status"])
    c.expect("pack_template_layout",
             pt["words_total"] == 160 and pt["logical_words"] == 156
             and pt["layout"]["body"] == [64, 112]
             and pt["layout"]["pass0"] == [64, 86]
             and pt["layout"]["pass1"] == [86, 112]
             and pt["layout"]["stock_prefix"] == [9, 64]
             and pt["layout"]["stock_suffix"] == [112, 156]
             and pt["layout"]["nop_pad"] == [156, 160], pt["layout"])
    c.expect("pack_template_meta",
             pt["meta"]["abi"] == "201000013026000018000000"
             and pt["meta"]["info"] == "000000000000000007000000"
             and pt["meta"]["arg"] == "000302030403060207020802"
             and pt["meta"]["tma_slots"] == [0, 2, 4]
             and pt["meta"]["u32_slots"] == [6, 7, 8], pt["meta"])
    c.expect("pack_template_negatives", len(pt["negative_cases"]) >= 10
             and "base=1536 or v9 modified" in pt["negative_cases"])
    p2t = P.PACK_V2_TEMPLATE
    c.expect("v2_template_name", p2t["namespace"] == "multi_tma_pass_v2"
             and p2t["kernel"] == "ProbePackRowF32V2"
             and p2t["probe"] == "P-L1-pack-v2"
             and "GUARD-APPROVED" in p2t["status"]
             and "DEVICE FAIL 08:32" in p2t["status"]
             and "route retired" in p2t["status"], p2t.get("status"))
    c.expect("v2_template_layout",
             p2t["words_total"] == 160 and p2t["logical_words"] == 154
             and p2t["layout"]["body"] == [64, 110]
             and p2t["layout"]["pass0"] == [64, 84]
             and p2t["layout"]["pass1"] == [84, 110]
             and p2t["layout"]["stock_suffix"] == [110, 154]
             and p2t["layout"]["nop_pad"] == [154, 160]
             and p2t["layout"]["stock_prefix"] == [9, 64], p2t["layout"])
    c.expect("v2_template_key_idx",
             p2t["key_word_idx"] == {"pass0_a00": 72, "pass0_a20": 83,
                                     "pass1_a00": 96, "pass1_a20": 107,
                                     "sync7": 108, "sync3": 109,
                                     "suffix_d4c06": 110,
                                     "suffix_c00": [116, 117]},
             p2t["key_word_idx"])
    c.expect("v2_template_meta", p2t["meta"] == pt["meta"], p2t["meta"])
    c.expect("v2_template_invariants", len(p2t["invariants"]) >= 5
             and any("exactly one sync7" in s for s in p2t["invariants"])
             and any("word 110" in s for s in p2t["invariants"]), p2t["invariants"])
    c.expect("v2_template_negatives", len(p2t["negative_cases"]) >= 5
             and any("mid-body" in s for s in p2t["negative_cases"]),
             p2t["negative_cases"])
    stt = P.stage_status()
    c.expect("stage_status_keys",
             stt["task"] == "task-75" and stt["stage2"]["P-M1-loop"]["status"] == "PASS"
             and stt["stage2"]["P-L1-pack"]["status"] == "FAIL"
             and stt["stage2"]["P-L1-pack"]["out_sha256"] == PACK_OUT_SHA
             and "P-L1-pack-v2" in stt["stage4"]
             and PACK_V2_SHA[:16] in stt["stage4"]["P-L1-pack-v2"]
             and "DEVICE FAIL 08:32" in stt["stage4"]["P-L1-pack-v2"]
             and "DEVICE PASS 09:51" in stt["stage4"]["row_fallback"]
             and "rowparam" in stt["stage4"]["row_fallback"]
             and "refused" in stt["default_device_flag"], stt.get("stage1"))

    print("== emit / manifest / stale cleanup / dump ==")
    tmp = tempfile.mkdtemp(prefix="p2probes_test_")
    try:
        # 放一些阶段 0 遗留物，emit 必须清掉
        stale = ["probe_ProbeAluRepeatN3_deadbeef00.elf",
                 "probe_ProbeTwoRowF32_deadbeef00.elf",
                 "pm1_alu_repeat.xkg", "pl1_two_row.xkg"]
        for fn in stale:
            open(os.path.join(tmp, fn), "wb").write(b"stale")
        man = P.emit_artifacts(tmp)
        files = sorted(os.listdir(tmp))
        want = sorted(["manifest.json",
                       "probe_aluLoopProbe_6502085dd8.elf",
                       "probe_ProbePackRowF32_f339c7137e.elf",
                       "probe_ProbePackRowF32V2_1cf3a6338f.elf",
                       "row_affine_f32_w256.elf",
                       "row_param_affine_f32_w256.elf",
                       "pm1_alu_loop.xkg", "pm1_alu_loop.expected.bin",
                       "pl1_desc_pack.xkg", "pl1_desc_pack.input.bin",
                       "pl1_desc_pack.expected.bin",
                       "pl1_desc_pack_v2.xkg", "pl1_desc_pack_v2.input.bin",
                       "pl1_desc_pack_v2.expected.bin",
                       "pl1_row_scalar.xkg", "pl1_row_param.xkg",
                       "pl1_row_param.p.bin"])
        c.expect("emit_file_set", files == want, files)
        for fn in stale:
            c.expect("stale_removed_" + fn.split("_")[1],
                     not os.path.exists(os.path.join(tmp, fn)))
        c.expect("manifest_stage",
                 man["stage"] == "stage-4e-row-fallback-device-pass"
                 and man["device_verified"] == {"P-M1-loop": True, "P-L1-pack": False,
                                                "P-L1-pack-v2": False,
                                                "P-L1-rows-scalar": True,
                                                "P-L1-rows-rowparam": True}
                 and len(man["probes"]) == 3, man.get("stage"))
        c.expect("manifest_device_results",
                 man["device_results"]["P-M1-loop"]["status"] == "PASS"
                 and man["device_results"]["P-M1-loop"]["out_sha256"] == PM1_OUT_SHA
                 and man["device_results"]["P-L1-pack"]["status"] == "FAIL"
                 and man["device_results"]["P-L1-pack"]["out_sha256"] == PACK_OUT_SHA
                 and man["template_requests"]["P-L1-pack"].startswith("multi_tma_pass_v1")
                 and "multi_tma_pass_v2" in man["template_requests"]["P-L1-pack"],
                 man.get("template_requests"))
        v2res = man["device_results"]["P-L1-pack-v2"]
        c.expect("manifest_v2_device_fail",
                 v2res["status"] == "FAIL" and v2res["runs"] == 1
                 and v2res["out_sha256"] == PACK_OUT_SHA
                 and v2res["log_sha256"] == PACK_V2_LOG_SHA
                 and v2res["elf_sha256"] == PACK_V2_SHA
                 and v2res["plan"] == "pl1_desc_pack_v2.xkg"
                 and v2res["plan_sha256"] == PACK_V2_PLAN_SHA
                 and v2res["expected_sha256"] == PACK_V2_EXPECTED_SHA
                 and v2res["input_sha256"] == PACK_V2_INPUT_SHA, v2res)
        c.expect("manifest_v2_template_request",
                 man["template_requests"]["P-L1-pack-v2"].startswith("multi_tma_pass_v2")
                 and "device FAIL 08:32" in man["template_requests"]["P-L1-pack-v2"],
                 man.get("template_requests"))
        m1, mp, mp2 = man["probes"]
        c.expect("manifest_pm1", m1["probe"] == "P-M1-loop" and m1["elf"] ==
                 "probe_aluLoopProbe_6502085dd8.elf" and m1["plan"] == "pm1_alu_loop.xkg"
                 and m1["buffers"] == {"out": 4096, "in": 256})
        c.expect("manifest_pack", mp["probe"] == "P-L1-pack" and mp["elf"] ==
                 "probe_ProbePackRowF32_f339c7137e.elf" and mp["plan"] == "pl1_desc_pack.xkg"
                 and mp["buffers"] == {"t": 4096} and mp["dispatch"] == 2)
        c.expect("manifest_pack_v2", mp2["probe"] == "P-L1-pack-v2"
                 and mp2["elf"] == "probe_ProbePackRowF32V2_1cf3a6338f.elf"
                 and mp2["plan"] == "pl1_desc_pack_v2.xkg"
                 and mp2["buffers"] == {"t": 4096} and mp2["dispatch"] == 2
                 and mp2["input_file"] == "pl1_desc_pack_v2.input.bin"
                 and mp2["expected_file"] == "pl1_desc_pack_v2.expected.bin")
        rf = man["row_fallback"]
        c.expect("manifest_row_fallback_summary",
                 rf["status"].startswith("DEVICE-PASS")
                 and rf["device_status"].startswith("PASS")
                 and rf["preflight"].startswith("PASS targets=4")
                 and "unwaived_errors=0" in rf["preflight"]
                 and "waived=48" in rf["preflight"]
                 and rf["input_file"] == "pl1_desc_pack.input.bin"
                 and rf["expected_file"] == "pl1_desc_pack.expected.bin"
                 and rf["p_file"] == "pl1_row_param.p.bin"
                 and len(rf["p_sha256"]) == 64
                 and set(rf["modes"]) == {"scalar", "rowparam"},
                 rf.get("status"))
        rr = rf["device_results"]
        c.expect("row_fallback_device_results",
                 rr["scalar"]["status"] == "PASS"
                 and rr["rowparam"]["status"] == "PASS"
                 and rr["scalar"]["runs"] == rr["rowparam"]["runs"] == 1
                 and rr["scalar"]["elf_sha256"] == ROW_SCALAR_ELF_SHA
                 and rr["rowparam"]["elf_sha256"] == ROW_PARAM_ELF_SHA
                 and rr["scalar"]["plan_sha256"] == ROW_SCALAR_PLAN_SHA
                 and rr["rowparam"]["plan_sha256"] == ROW_PARAM_PLAN_SHA
                 and rr["scalar"]["out_sha256"] == PACK_V2_EXPECTED_SHA
                 and rr["rowparam"]["out_sha256"] == PACK_V2_EXPECTED_SHA
                 and rr["scalar"]["sync"] == {"StreamSync": 0, "DeviceSync": 0}
                 and rr["rowparam"]["sync"] == {"StreamSync": 0, "DeviceSync": 0}
                 and man["device_verified"]["P-L1-rows-scalar"]
                 and man["device_verified"]["P-L1-rows-rowparam"]
                 and man["device_results"]["P-L1-rows-scalar"]["result"].startswith("BYTE-EXACT PASS")
                 and man["device_results"]["P-L1-rows-rowparam"]["result"].startswith("BYTE-EXACT PASS"),
                 rr)
        sc, rp = rf["modes"]["scalar"], rf["modes"]["rowparam"]
        c.expect("row_fallback_modes",
                 sc["elf"] == "row_affine_f32_w256.elf"
                 and rp["elf"] == "row_param_affine_f32_w256.elf"
                 and sc["plan"] == "pl1_row_scalar.xkg"
                 and rp["plan"] == "pl1_row_param.xkg"
                 and sc["kernel"] == "tile_7c787be4d3"
                 and rp["kernel"] == "tile_7148b066d6"
                 and sc["elf_sha256"] == ROW_SCALAR_ELF_SHA
                 and rp["elf_sha256"] == ROW_PARAM_ELF_SHA
                 and sc["plan_sha256"] == ROW_SCALAR_PLAN_SHA
                 and rp["plan_sha256"] == ROW_PARAM_PLAN_SHA
                 and sc["rows"] == rp["rows"] == 4
                 and sc["width"] == rp["width"] == 256
                 and sc["dispatch"] == rp["dispatch"] == 1
                 and sc["block"] == rp["block"] == 512
                 and sc["shared"] == rp["shared"] == 0x20000
                 and sc["traversal"] == rp["traversal"] == 0
                 and sc["single_pass"] and rp["single_pass"]
                 and sc["interpret_expected_match"] and rp["interpret_expected_match"]
                 and len(sc["row_nodes"]) == len(rp["row_nodes"]) == 4
                 and all(v["device_status"].startswith("PASS ")
                         for v in (sc, rp)))
        c.expect("row_fallback_p_sha", rf["p_sha256"] == ROW_P_SHA
                 and open(os.path.join(tmp, "pl1_row_param.p.bin"), "rb").read()
                 == RF.default_p_bytes())
        for mode in ("scalar", "rowparam"):
            md = rf["modes"][mode]
            eb = open(os.path.join(tmp, md["elf"]), "rb").read()
            c.expect("row_fallback_elf_sha_" + mode,
                     hashlib.sha256(eb).hexdigest() == md["elf_sha256"]
                     and len(eb) == md["elf_bytes"])
            pb = open(os.path.join(tmp, md["plan"]), "rb").read()
            c.expect("row_fallback_plan_sha_" + mode,
                     hashlib.sha256(pb).hexdigest() == md["plan_sha256"])

        # ELF 字节与 sha 一致
        for m in man["probes"]:
            raw = open(os.path.join(tmp, m["elf"]), "rb").read()
            c.expect("elf_sha_" + m["probe"], hashlib.sha256(raw).hexdigest() == m["sha256"])
        # 期望/输入文件
        exp1 = open(os.path.join(tmp, "pm1_alu_loop.expected.bin"), "rb").read()
        ref1 = KP.ref_pm1_alu_loop_out(8, 4096).astype("<f4").tobytes()
        c.expect("expected_pm1_bytes", exp1 == ref1)
        c.expect("expected_pack_bytes",
                 open(os.path.join(tmp, "pl1_desc_pack.expected.bin"), "rb").read() == yb)
        c.expect("input_pack_bytes",
                 open(os.path.join(tmp, "pl1_desc_pack.input.bin"), "rb").read() == xb)
        c.expect("expected_pack_v2_bytes",
                 open(os.path.join(tmp, "pl1_desc_pack_v2.expected.bin"), "rb").read() == yb)
        c.expect("input_pack_v2_bytes",
                 open(os.path.join(tmp, "pl1_desc_pack_v2.input.bin"), "rb").read() == xb)
        c.expect("no_recipe_json", not any(f.endswith(".recipe.json") for f in files))

        # ELF 结构 dump
        words1, ws1 = _elf_words(os.path.join(tmp, m1["elf"]))
        words_p, ws_p = _elf_words(os.path.join(tmp, mp["elf"]))
        words_p2, ws_p2 = _elf_words(os.path.join(tmp, mp2["elf"]))
        c.expect("elf_pm1_words", words1 == 48)
        c.expect("elf_pack_words", words_p == 160)
        c.expect("elf_pack_v2_words", words_p2 == 160)
        c.expect("elf_pack_c00_count",
                 sum(1 for w in ws_p if (w >> 56) == 0xC0) == 6)
        c.expect("elf_pack_tma_loads",
                 sum(1 for w in ws_p if (w >> 56) == 0xA0) == 2 and
                 sum(1 for w in ws_p if (w >> 56) == 0xA2) == 2)
        sync7 = 0xd600070100000000
        sync3 = 0xd600030200000000
        c.expect("v2_sync_counts",
                 ws_p2[64:110].count(sync7) == 1
                 and ws_p2[64:110].count(sync3) == 1
                 and ws_p2.count(sync7) == 2 and ws_p2.count(sync3) == 2,
                 (ws_p2.count(sync7), ws_p2.count(sync3),
                  ws_p2[64:110].count(sync7), ws_p2[64:110].count(sync3)))
        c.expect("v2_sync_positions",
                 ws_p2[108] == sync7 and ws_p2[109] == sync3
                 and ws_p2[110] == 0xd4c00f0600000000,
                 (hex(ws_p2[108]), hex(ws_p2[109]), hex(ws_p2[110])))
        # body 84..110 内无 sync7/sync3（唯一收尾在 108/109）
        c.expect("v2_no_mid_body_sync",
                 all(ws_p2[i] not in (sync7, sync3) for i in range(64, 108)))
        # a00 / a20 位置与 v1 相同（pass1 后移 2 words）
        c.expect("v2_load_store_words",
                 sum(1 for w in ws_p2 if (w >> 56) == 0xA0) == 2 and
                 sum(1 for w in ws_p2 if (w >> 56) == 0xA2) == 2)
        c.expect("v2_word83_a20_word107_a20",
                 (ws_p2[83] >> 52) == 0xA20 and (ws_p2[107] >> 52) == 0xA20,
                 (hex(ws_p2[83]), hex(ws_p2[107])))
        d = P.dump_kernels(tmp)
        c.expect("dump_three", len(d) == 3 and d[0]["kernel"] == "aluLoopProbe"
                 and d[1]["kernel"] == "ProbePackRowF32"
                 and d[2]["kernel"] == "ProbePackRowF32V2")
        c.expect("dump_pack_a00_a20", d[1]["a00"] == [72, 98] and d[1]["a20"] == [83, 109],
                 (d[1].get("a00"), d[1].get("a20")))
        c.expect("dump_pack_c00", d[1]["c00"] == [23, 24, 45, 46, 118, 119], d[1].get("c00"))
        c.expect("dump_pack_v2_a00_a20",
                 d[2]["a00"] == [72, 96] and d[2]["a20"] == [83, 107],
                 (d[2].get("a00"), d[2].get("a20")))
        c.expect("dump_pack_v2_c00", d[2]["c00"] == [23, 24, 45, 46, 116, 117],
                 d[2].get("c00"))
        c.expect("dump_pm1_d60", len(d[0]["d60"]) >= 1)

        # plan 文本
        p1 = open(os.path.join(tmp, "pm1_alu_loop.xkg")).read()
        pp = open(os.path.join(tmp, "pl1_desc_pack.xkg")).read()
        pp2 = open(os.path.join(tmp, "pl1_desc_pack_v2.xkg")).read()
        c.expect("plan_pm1_text",
                 "buf out 4096 zero" in p1 and "buf in 256 zero" in p1
                 and "node n0 probe_aluLoopProbe_6502085dd8.elf aluLoopProbe "
                     "arg=ptr:out arg=ptr:in arg=u64:8" in p1
                 and "block=" not in p1 and "dispatch=" not in p1, p1)
        c.expect("plan_pack_text",
                 "buf t 4096 zero" in pp
                 and "node n0 probe_ProbePackRowF32_f339c7137e.elf ProbePackRowF32 " in pp
                 and pp.count("arg=tma:t:3:") == 3
                 and "arg=u32:3196059648" in pp
                 and "block=512 dispatch=2 traversal=0 shared=0x20000" in pp, pp)
        c.expect("plan_note_stage1", "stage 1 local-verified/device-pending" in p1
                 and "stage 1 local-verified/device-pending" in pp)
        c.expect("plan_pm1_sha_device_verified",
                 hashlib.sha256(p1.encode()).hexdigest() == PM1_PLAN_SHA)
        c.expect("plan_pack_sha_pending_template",
                 hashlib.sha256(pp.encode()).hexdigest() == PACK_PLAN_SHA)
        c.expect("plan_pack_v2_text",
                 "buf t 4096 zero" in pp2
                 and "node n0 probe_ProbePackRowF32V2_1cf3a6338f.elf "
                     "ProbePackRowF32V2 " in pp2
                 and pp2.count("arg=tma:t:3:") == 3
                 and "arg=u32:1069547520 arg=u32:3196059648 arg=u32:0" in pp2
                 and "block=512 dispatch=2 traversal=0 shared=0x20000" in pp2, pp2)
        c.expect("plan_pack_v2_sha",
                 hashlib.sha256(pp2.encode()).hexdigest() == PACK_V2_PLAN_SHA)
        psc = open(os.path.join(tmp, "pl1_row_scalar.xkg")).read()
        prp = open(os.path.join(tmp, "pl1_row_param.xkg")).read()
        c.expect("row_fallback_plan_scalar_text",
                 "buf x 4096 zero" in psc and "buf y 4096 zero" in psc
                 and "subbuf x__r1 x 1024 1024" in psc
                 and "subbuf y__r3 y 3072 1024" in psc
                 and psc.count("node row") == 4
                 and psc.count("edge row") == 3
                 and "row_affine_f32_w256.elf tile_7c787be4d3" in psc
                 and "arg=u32:1069547520 arg=u32:3196059648 arg=u32:0" in psc
                 and "arg=u32:3196059648 arg=u32:1069547520 arg=u32:0" in psc
                 and "block=512 dispatch=1 traversal=0 shared=0x20000" in psc)
        c.expect("row_fallback_plan_rowparam_text",
                 "buf p 32 zero" in prp
                 and "subbuf p__r1 p 8 8" in prp and "subbuf p__r3 p 24 8" in prp
                 and prp.count("node row") == 4
                 and "row_param_affine_f32_w256.elf tile_7148b066d6" in prp
                 and prp.count("arg=tma:p__r") == 3
                 and "arg=tma:p:3:1:2,1,1:2,1,1,1:2,1,1,1" in prp
                 and "block=512 dispatch=1 traversal=0 shared=0x20000" in prp)
        c.expect("row_fallback_interpret_matches_expected",
                 RF.interpret("scalar", P.pack_io()[0]) == P.pack_io()[1]
                 and RF.interpret("rowparam", P.pack_io()[0],
                                  RF.default_p_bytes()) == P.pack_io()[1]
                 and open(os.path.join(tmp, "pl1_row_param.p.bin"), "rb").read()
                 == RF.default_p_bytes())

        # 重跑 emit 幂等（相同 ELF/manifest/plan）
        snap = {f: open(os.path.join(tmp, f), "rb").read() for f in files}
        man2 = P.emit_artifacts(tmp)
        c.expect("emit_idempotent", all(
            open(os.path.join(tmp, f), "rb").read() == snap[f] for f in files if f != "manifest.json")
            and man2 == man)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("== device gate ==")
    c.raises("device_blocked", lambda: P.device_stub([]), SystemExit, "BLOCKED")
    c.raises("device_blocked_no_access",
             lambda: P.device_stub([]), SystemExit, "no device access from this script")
    c.raises("device_blocked_v2_template",
             lambda: P.device_stub([]), SystemExit, "multi_tma_pass_v2")
    c.raises("cli_device_blocked", lambda: P.main(["--device"]), SystemExit, "BLOCKED")

    print("local checks: %d PASS / %d FAIL" % (c.n - c.bad, c.bad))
    return c.bad == 0, c.n


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--device" in argv:
        print("xmnpu_p2_probes stage 2 device tests not implemented (BLOCKED); "
              "see notes/xmnpu-p2-probes.md. No device access.", file=sys.stderr)
        return 2
    emit_dir = None
    if "--emit" in argv:
        i = argv.index("--emit")
        if i + 1 >= len(argv):
            print("--emit requires DIR", file=sys.stderr)
            return 2
        emit_dir = argv[i + 1]
    ok, n = local_checks()
    if ok and emit_dir:
        man = P.emit_artifacts(emit_dir)
        print("emitted %d probes -> %s" % (len(man["probes"]), emit_dir))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
