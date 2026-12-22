#!/usr/bin/env python3
"""P2 探针（task-75）主机侧脚本：离线自检 / ELF+plan+参考数据生成 / 状态查询.

用法：
  tools/mlvenv/bin/python tools/xmnpu_p2_probes.py --selftest
  tools/mlvenv/bin/python tools/xmnpu_p2_probes.py --refcheck
  tools/mlvenv/bin/python tools/xmnpu_p2_probes.py --emit artifacts/xmnpu/p2probes
  tools/mlvenv/bin/python tools/xmnpu_p2_probes.py --dump artifacts/xmnpu/p2probes
  tools/mlvenv/bin/python tools/xmnpu_p2_probes.py --status
  tools/mlvenv/bin/python tools/xmnpu_p2_probes.py --device ...   # 默认拒绝（真机入口不在生产脚本）
  tools/mlvenv/bin/python tools/xmnpu_preflight.py \
      artifacts/xmnpu/p2probes/*.xkg --summary --allow-waiver --template-policy

阶段 1/2/3 状态（当前）：三个具名探针（阶段 0 的 3 个草稿 ELF 已移除）：
  1) P-M1-loop  : `aluLoopProbe`（kc-asm task-74 计数循环骨架 + ALU；重建与原型
                  逐字节一致 sha256=6502085d..）。VMEM 节点（默认 launch
                  block=128/dispatch=1/traversal=1；GC copyKernel 节点同款无 extra）；
                  args=`ptr:out ptr:in u64:8`；语义 out[i]=float32(i+1), i<8。
                  **阶段 2 真机单次 PASS（2026-12-22 06:20，lead 窗口 + kc-guard
                  APPROVED）**：StreamSync=0/DeviceSync=0、1.206 ms、out 4096B 与
                  expected 逐字节一致；证据 artifacts/xmnpu/p2probes/device_pm1.log。
  2) P-L1-pack  : `ProbePackRowF32` v1（3 描述符、TMA box=512、2-pass body、in-place
                  单缓冲 t；rows=4、W=256、dispatch=2）。args 3 TMA + u32 p6/p7/0；
                  pass0: 行 2k   = x*p6+p7；pass1: 行 2k+1 = x*p7+p6。
                  **真机 07:05 单次 FAIL**（out=f0：pass1 未生效；两 pass 均发
                  sync7+sync3；证据 device_pl1*）。保留 v1 ELF/plan 作为失败证据。
  3) P-L1-pack-v2: `ProbePackRowF32V2`（与 v1 同几何/参数/期望；body 46w：pass0
                   20w 到 a20 即止无 sync7/sync3，pass1 26w 末尾 a20;sync7;sync3，
                   stock suffix d4c/06 紧接在 word 110）。ELF sha256=1cf3a633..；
                   plan `pl1_desc_pack_v2.xkg`；kc-guard `multi_tma_pass_v2`
                   契约 + SHA 入册 + preflight PASS；**真机 08:32 单次 FAIL**
                   （out sha 与 v1 完全相同 e5c991de..；pass1 仍未生效；证据
                   device_pl1_v2*）。**multi-pass 单核路线已停（v1/v2 均 FAIL，
                   不再上机）**；回退到每 pass/每行独立单 pass 节点（单 pass v1
                   路径已验证）。
本脚本只做本机计算；不访问设备。真机入口/证据在 notes/xmnpu-p2-probes.md §4.2；
阶段 3 本地材料（P-L1 精确结构契约、负例清单）见 notes §4.3 与下常量。
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys

import numpy as np

import xmnpu_elf as E
import xmnpu_kernels_p2probe as KP
import xmnpu_p2_rowfallback as RF

# P-M1-loop 缓冲（VMEM 块）：out 4096B（零初始化；前 8 个 f32 = 1..8），in 256B 未用。
PM1_LOOP_OUT_BYTES = 4096
PM1_LOOP_IN_BYTES = 256

# P-L1-pack 几何：4 行 × 256 元素 f32 = 2 个 512 元素 TMA 行；单缓冲 t。
PACK_ROWS = 4
PACK_WIDTH = KP.PACK_WIDTH
PACK_BUF_BYTES = PACK_ROWS * PACK_WIDTH * 4

# 阶段 0 草稿产物（emit 时清理，避免混入新清单）。
_STALE_PLANS = ("pm1_alu_repeat.xkg", "pl1_two_row.xkg")
_STALE_ELF_GLOBS = ("probe_ProbeAluRepeatN3_*.elf", "probe_ProbeTwoRowF32_*.elf")

# 阶段 2（P-M1-loop）真机结果（2026-12-22 06:20，lead 06:19 窗口；单次运行）。
PM1_DEVICE_RESULT = {
    "probe": "P-M1-loop",
    "status": "PASS",
    "date": "2026-12-22 06:20",
    "runs": 1,
    "approved_by": "lead window 06:19 + kc-guard APPROVED (probe-only, SHA in REVIEWED_P1_ELF_SHA256)",
    "elf_sha256": "6502085dd8f78a51cc0e60b8126d295fb33d1b1cd29bd849a52f6763d8a22ba2",
    "plan": "pm1_alu_loop.xkg",
    "plan_sha256": "4aa73f932723c3972d53cc83894228775835c58701612154efc4e0918067a877",
    "expected_sha256": "ed2e27076a663527be8c387e42f1971eaf07295bbf00d210a1cbb8069998384e",
    "out_sha256": "ed2e27076a663527be8c387e42f1971eaf07295bbf00d210a1cbb8069998384e",
    "log_sha256": "3658a3d9c1e2dc6d585fbe3007e8bf452355584a80e15b290adb9875d7a09f8b",
    "out_bytes": 4096,
    "scope": "len=8 block=128,1,1 dispatch=1,1,1 traversal=1 shared=131072",
    "launch": {"block": [128, 1, 1], "dispatch": [1, 1, 1], "traversal": 1, "shared": 0x20000},
    "sync": {"StreamSync": 0, "DeviceSync": 0},
    "instantiate_ms": 0.207,
    "launch_ms": 1.206,
    "boot_id": "26dedf3e-08ea-45fa-84f7-a615a0c1101a",
    "uptime_before_after": [354592.29, 354592.64],
    "health": "before/after: state=device root_uid=0 boot_id same; no reboot",
    "result": "BYTE-EXACT PASS (whole 4096B expected match; f32[0:8]=1..8, tail 0)",
    "evidence_files": ["artifacts/xmnpu/p2probes/device_pm1_out.bin",
                       "artifacts/xmnpu/p2probes/device_pm1.log"],
}

# 阶段 3（P-L1-pack）真机结果（2026-12-22 07:05，lead 放行窗口 + kc-guard
# multi_tma_pass_v1 模板/白名单；单次运行）：FAIL。输出等于 pass0 公式 f0(x) 作用在
# 整窗 4 行全部 1024 元素上（含本应被 pass1 覆盖的 row1/row3）；pass1 未生效。
# 离线根因证据：stock 686 核中 sync7 100% 紧跟/经 sync3 后紧跟 `d4c/06`（1794 直接
# +727 经 sync3，合 2521/2521），而本 ELF pass0 的 sync7/sync3（word 84/85）后跟
# pass1 代码，违反该不变量；stock 多段内核只在最终段尾出现一次 sync7，随后立即
# d4c/06。修复方向（待 lead/kc-guard）：multi_tma_pass_v2 = 非末段 pass 到 a20 即止
# （不发射 sync7/sync3），仅末段 pass 以 a20+sync7+sync3 接 stock suffix 的 d4c/06。
PACK_DEVICE_RESULT = {
    "probe": "P-L1-pack",
    "status": "FAIL",
    "date": "2026-12-22 07:05",
    "runs": 1,
    "approved_by": "lead window + kc-guard multi_tma_pass_v1 APPROVED (SHA in whitelist)",
    "elf_sha256": "f339c7137e58a00b0b27004245f0a764f33bb5a5dbc9571fab15bd4acb5a3481",
    "plan": "pl1_desc_pack.xkg",
    "plan_sha256": "88de6223724eb32a35d833c95a1554e1ce878d9fc8fdbdabdafe7fab9173eb8c",
    "expected_sha256": "5dd41c78bd0b3d8750047faad8930964ab0a6ba6480002a67006c10c57f14dd8",
    "out_sha256": "e5c991dedeb012f395a674abce1fd015ffb183e5ce547fc69317ed832547847e",
    "log_sha256": "44ae08cea8010f8ffa92ef262d37cb2c6a18d25ff16257aed5f442d44506fab2",
    "out_bytes": 4096,
    "scope": "block=512,1,1 dispatch=2,1,1 traversal=0 shared=131072 in-file t/out-file t",
    "sync": {"StreamSync": 0, "DeviceSync": 0},
    "instantiate_ms": 0.326,
    "launch_ms": 1.042,
    "boot_id": "26dedf3e-08ea-45fa-84f7-a615a0c1101a",
    "uptime_before_after": [357327.01, 357327.38],
    "health": "before/after: state=device root_uid=0 boot_id same; no reboot",
    "result": "FAIL: out == f0(x) on all 4 rows/1024 f32 (pass0 formula); "
              "row1/row3 expected f1(x) absent (pass1 not effective)",
    "root_cause_evidence": "pass0 sync7/sync3 at words 84/85 followed by pass1 code; "
                           "stock 686 kernels: sync7 always before d4c/06 "
                           "(1794 direct + 727 via sync3 = 2521/2521)",
    "evidence_files": ["artifacts/xmnpu/p2probes/device_pl1_out.bin",
                       "artifacts/xmnpu/p2probes/device_pl1.log"],
    "next_step": "await lead/kc-guard: proposed multi_tma_pass_v2 "
                 "(intermediate pass ends at a20; only last pass sync7+sync3); "
                 "then new SHA whitelist + device window",
}

# 阶段 3（P-L1-pack）模板契约：精确结构已发 kc-guard（notes/xmnpu-p2-probes.md §4.3）。
PACK_TEMPLATE = {
    "probe": "P-L1-pack",
    "kernel": "ProbePackRowF32",
    "namespace": "multi_tma_pass_v1",
    "body_grammar": "pass{1,2}; each pass: movi_v(1,0)+RAMP(602/33 0x1100)+build_offsets"
                    "+optional base add (B in {0,1024} on v8/v10)+a00 T=8 reg=1"
                    "+f32 ALU(mul/add/min/max via 602)+sync(0x01,0,0,4)"
                    "+movi_v(11,0)+add v0=v10+v11+a20 T=0 reg=1"
                    "+sync(0x01,0,0,7)+sync(0x02,0,0,3)",
    "words_total": 160,
    "logical_words": 156,
    "layout": {
        "presave": [0, 9],
        "stock_prefix": [9, 64],
        "body": [64, 112],
        "pass0": [64, 86],
        "pass1": [86, 112],
        "stock_suffix": [112, 156],
        "nop_pad": [156, 160],
    },
    "meta": {
        "abi": "201000013026000018000000",
        "info": "000000000000000007000000",
        "arg": "000302030403060207020802",
        "tma_slots": [0, 2, 4],
        "u32_slots": [6, 7, 8],
    },
    "known_unwaived_findings": [
        "TEMPLATE_BODY (body idx19: a20 store before expression flush)",
        "TEMPLATE_OP (body idx23: RAMP 602/33 low=0x1100)",
        "TEMPLATE_SYNC x3 (idx16 sync without v1 CVT flush; idx20/21 sync7/sync3 not epilogue tail)",
    ],
    "negative_cases": [
        "3 passes", "missing sync7 or sync3", "a20 before a00 or two a20 in one pass",
        "base=1536 or v9 modified", "arg/meta != 3 TMA + 3 u32",
        "prefix/suffix word altered", "unknown op in body (c00/d00/13)",
        "pass1 without base add / missing operand swap", "non-NOP tail pad",
        "a00 T!=8 or a20 T!=0",
    ],
    "status": "TEMPLATE LANDED (multi_tma_pass_v1); device FAIL 07:05 (out=f0); "
              "multi_tma_pass_v2 proposed (drop mid-body sync7/sync3) awaiting lead/kc-guard",
}

# 阶段 3b（P-L1-pack-v2）：lead 2026-12-22 07:45 批准实现离线版本；
# 非末段 pass 到 a20 即止（无 sync7/sync3），仅末段 a20;sync7;sync3 紧接
# stock suffix d4c/06。几何/参数/期望与 v1 完全一致；新 ELF/plan 文件名。
PACK_V2_ELF_SHA = "1cf3a6338f01ae4824c781b3632e00ff2ca549844beacb40e93fb777674f992e"
PACK_V2_TEMPLATE = {
    "probe": "P-L1-pack-v2",
    "kernel": "ProbePackRowF32V2",
    "namespace": "multi_tma_pass_v2",
    "body_grammar": "pass{1,2}; non-final pass ends at a20 (no sync7/sync3); "
                    "final pass: ... a20; sync7(0x01,0,0,7); sync3(0x02,0,0,3) "
                    "immediately before stock suffix d4c/06",
    "words_total": 160,
    "logical_words": 154,
    "layout": {
        "presave": [0, 9],
        "stock_prefix": [9, 64],
        "body": [64, 110],
        "pass0": [64, 84],
        "pass1": [84, 110],
        "stock_suffix": [110, 154],
        "nop_pad": [154, 160],
    },
    "key_word_idx": {
        "pass0_a00": 72, "pass0_a20": 83,
        "pass1_a00": 96, "pass1_a20": 107,
        "sync7": 108, "sync3": 109, "suffix_d4c06": 110,
        "suffix_c00": [116, 117],
    },
    "meta": {
        "abi": "201000013026000018000000",
        "info": "000000000000000007000000",
        "arg": "000302030403060207020802",
        "tma_slots": [0, 2, 4],
        "u32_slots": [6, 7, 8],
    },
    "invariants": [
        "body has exactly one sync7 and one sync3, at body end before suffix",
        "pass0 (64..84) ends at a20 word 83 with no sync7/sync3 after it",
        "pass1 starts word 84; a00 at 96; 4 base-add words 92..95 (base=+1024B on v8/v10)",
        "suffix begins word 110 with d4c/06; logical 154 words; 6 NOP pad; text 160 words",
        "args/meta identical to v1 (3 TMA desc t,t,t + 3 u32 slots 6/7/8)",
        "geometry identical to v1: box=512 elems=2048B, 2 rows/block, dispatch=2, stride=512",
    ],
    "negative_cases": [
        "v2 with sync7 or sync3 in pass0 / mid-body",
        "v2 missing sync7 or sync3 at body end",
        "v2 suffix not starting at word 110 (sync3 not immediately before d4c/06)",
        "v2 pass1 base != 1024 or v8/v10 base add missing",
        "v2 a20 missing/extra, a00 T!=8, a20 T!=0",
        "v2 arg/meta != v1; extra/missing pass; non-NOP tail pad",
    ],
    "status": "GUARD-APPROVED OFFLINE (multi_tma_pass_v2 contract + SHA whitelist "
              "landed 08:18; preflight PASS); DEVICE FAIL 08:32 (single run; out "
              "identical to v1 e5c991de..; pass1 still ineffective) - route retired, "
              "fail-closed requested; v1 device FAIL 07:05 kept as evidence",
}

# 阶段 3b（P-L1-pack-v2）真机结果：单次 FAIL（08:32，lead 窗口 + multi_tma_pass_v2）。
# out sha 与 v1 完全相同（e5c991de..）：移除中段 sync7/sync3 后 pass1 仍未生效，
# 说明「中段 sync7+sync3 提前收敛」假设被证伪；两段 pass 的 pass1 a00/a20 偏移
# 含越出 TMA box(2048B) 的 lane（256..511），或多 pass 单核在 v1/v2 共同因素下
# 不生效。lead 决定：停止 multi-pass 单核 TMA 路线，不再上机；回退每 pass/每行
# 独立单 pass 节点（已验证 v1 单 pass 路径）。
PACK_V2_DEVICE_RESULT = {
    "probe": "P-L1-pack-v2",
    "status": "FAIL",
    "date": "2026-12-22 08:32",
    "runs": 1,
    "approved_by": "lead window + kc-guard2 multi_tma_pass_v2 APPROVED (SHA in whitelist)",
    "elf_sha256": PACK_V2_ELF_SHA,
    "plan": "pl1_desc_pack_v2.xkg",
    "plan_sha256": "cdb80be06e3b1d8c69bfd9718e2cb77e5ced929ea5614ee075d8bc4effef9f2e",
    "input_sha256": "e4a2e576b991b39dcfc242532f3ce487920daf9e0bf4d7559d8b111ca9932615",
    "expected_sha256": "5dd41c78bd0b3d8750047faad8930964ab0a6ba6480002a67006c10c57f14dd8",
    "out_sha256": "e5c991dedeb012f395a674abce1fd015ffb183e5ce547fc69317ed832547847e",
    "log_sha256": "db2733e0cc0e46dcf7c11335dbb03630ebac219795452d7000489f8fc089a343",
    "out_bytes": 4096,
    "identical_to_v1_out": True,
    "scope": "block=512,1,1 dispatch=2,1,1 traversal=0 shared=131072 in-file t/out-file t",
    "sync": {"StreamSync": 0, "DeviceSync": 0},
    "instantiate_ms": 0.305,
    "launch_ms": 1.038,
    "adb_elapsed_s": 0.12,
    "boot_id": "26dedf3e-08ea-45fa-84f7-a615a0c1101a",
    "uptime_before_after": [362513.71, 362514.05],
    "health": "before/after: state=device root_uid=0 boot_id same; no reboot",
    "result": "FAIL: out == v1 out (e5c991de..) byte-for-byte; rows 0/2 == expected "
              "(f0), rows 1/3 == f0 (expected f1); ndiff 1915/4096 bytes (512 f32 "
              "words in rows 1/3); pass1 still ineffective",
    "hypothesis": "mid-body sync7/sync3 premature-convergence hypothesis REFUTED "
                  "(removing them did not make pass1 effective)",
    "open_hypotheses": [
        "pass1 lanes 256..511 a00/a20 offsets exceed TMA box (2048B) causing the "
        "whole pass1 a20 store or a00 load to be dropped",
        "single-core multi-pass TMA (a00 after a20 in same body) unsupported/needs "
        "additional state/descriptor handling",
    ],
    "decision": "lead 08:40: stop multi-pass single-core TMA route (v1/v2 both "
                "device FAIL; no further device attempts); fall back to per-pass/"
                "per-row independent single-pass nodes (validated v1 single-pass)",
    "evidence_files": ["artifacts/xmnpu/p2probes/device_pl1_v2_out.bin",
                       "artifacts/xmnpu/p2probes/device_pl1_v2.log"],
    "next_step": "fail-closed v2 ELF/plan requested from kc-guard2 (device-failed); "
                 "P2 fallback: per-row independent nodes + counted-loop research",
}

# 阶段 3c（每行独立单 pass 回退）真机结果：2026-12-22 09:51/09:53，lead 09:52 窗口
# 批准（scalar → rowparam 串行、各严格单次、.devlock+flock+timeout 15s、前后健康检查、
# 失败即停不重试）。两组合均 1024/1024 f32 逐字节匹配 expected；kc-guard2 入册：
# scalar 命中既有 tileir_pointwise_v1 精确 SHA，rowparam 命中新契约
# tileir_pointwise_v1_rowparam（仅精确 SHA c25b43fb..cac9）。
ROW_FALLBACK_EXPECTED_SHA = "5dd41c78bd0b3d8750047faad8930964ab0a6ba6480002a67006c10c57f14dd8"
ROW_FALLBACK_INPUT_SHA = "e4a2e576b991b39dcfc242532f3ce487920daf9e0bf4d7559d8b111ca9932615"
ROW_FALLBACK_P_SHA = "f2341617b871af07b5e9529a60b449a7adfc1a3c11271145359c6aed16cafd5e"
ROW_SCALAR_ELF_SHA = "d356818794d4d176921dab6b953a794fae00ea3f86348543040986c5e927114c"
ROW_PARAM_ELF_SHA = "c25b43fba28c74cd3257524aba5a2b985c1caa09b1a4bd54197408245e78cac9"
ROW_SCALAR_PLAN_SHA = "7aaf2bc9bf69d70cc9743ac32821b6d56a29e2ed04844cadd36aa856b812379d"
ROW_PARAM_PLAN_SHA = "f853111947ca9d935269d43f34661306d947420d4463187e322aa488092c6f95"
ROW_SCALAR_DEVICE_RESULT = {
    "probe": "P-L1-rows-scalar",
    "status": "PASS",
    "date": "2026-12-22 09:51",
    "runs": 1,
    "approved_by": "lead window 09:52 + kc-guard2 review (scalar ELF in "
                   "tileir_pointwise_v1 exact-SHA whitelist; preflight "
                   "--allow-waiver --template-policy PASS)",
    "elf": "row_affine_f32_w256.elf",
    "elf_sha256": ROW_SCALAR_ELF_SHA,
    "plan": "pl1_row_scalar.xkg",
    "plan_sha256": ROW_SCALAR_PLAN_SHA,
    "input_sha256": ROW_FALLBACK_INPUT_SHA,
    "expected_sha256": ROW_FALLBACK_EXPECTED_SHA,
    "out_sha256": ROW_FALLBACK_EXPECTED_SHA,
    "log_sha256": "e6864572335a1c159834367078922a04d28bbcb330b0e5ea4578a140c802b540",
    "out_bytes": 4096,
    "scope": "row-fallback 4 rows x 256 f32 (scalar u32 params); nodes=4 edges=3 "
             "bufs=8 args=6 block=512,1,1 dispatch=1,1,1 traversal=0 shared=131072; "
             ".devlock flock timeout 15s",
    "sync": {"StreamSync": 0, "DeviceSync": 0},
    "instantiate_ms": 0.788,
    "launch_ms": 1.089,
    "adb_elapsed_s": 0.12,
    "boot_id": "26dedf3e-08ea-45fa-84f7-a615a0c1101a",
    "uptime_before_after": [367283.43, 367283.79],
    "health": "before/after: state=device root_uid=0 boot_id same; no reboot",
    "result": "BYTE-EXACT PASS 1024/1024 f32 (f32 mismatches=0/1024); out sha == expected sha",
    "evidence_files": ["artifacts/xmnpu/p2probes/device_rf_scalar_out.bin",
                       "artifacts/xmnpu/p2probes/device_rf_scalar.log"],
}
ROW_PARAM_DEVICE_RESULT = {
    "probe": "P-L1-rows-rowparam",
    "status": "PASS",
    "date": "2026-12-22 09:53",
    "runs": 1,
    "approved_by": "lead window 09:52 + kc-guard2 review (rowparam ELF in "
                   "tileir_pointwise_v1_rowparam exact-SHA contract; preflight "
                   "--allow-waiver --template-policy PASS)",
    "elf": "row_param_affine_f32_w256.elf",
    "elf_sha256": ROW_PARAM_ELF_SHA,
    "plan": "pl1_row_param.xkg",
    "plan_sha256": ROW_PARAM_PLAN_SHA,
    "input_sha256": ROW_FALLBACK_INPUT_SHA,
    "p_sha256": ROW_FALLBACK_P_SHA,
    "expected_sha256": ROW_FALLBACK_EXPECTED_SHA,
    "out_sha256": ROW_FALLBACK_EXPECTED_SHA,
    "log_sha256": "13c1f8f559a8ce594a52046527c4a85b6fe4a5f1f9b15509edf8099a665fd303",
    "out_bytes": 4096,
    "scope": "row-fallback 4 rows x 256 f32 (T=9 rowparam p.bin); nodes=4 edges=3 "
             "bufs=12 args=6 block=512,1,1 dispatch=1,1,1 traversal=0 shared=131072; "
             ".devlock flock timeout 15s",
    "sync": {"StreamSync": 0, "DeviceSync": 0},
    "instantiate_ms": 0.681,
    "launch_ms": 1.248,
    "adb_elapsed_s": 0.13,
    "boot_id": "26dedf3e-08ea-45fa-84f7-a615a0c1101a",
    "uptime_before_after": [367402.42, 367402.82],
    "health": "before/after: state=device root_uid=0 boot_id same; no reboot",
    "result": "BYTE-EXACT PASS 1024/1024 f32 (f32 mismatches=0/1024); out sha == expected sha",
    "evidence_files": ["artifacts/xmnpu/p2probes/device_rf_rowparam_out.bin",
                       "artifacts/xmnpu/p2probes/device_rf_rowparam.log"],
}
ROW_FALLBACK_PREFLIGHT_SUMMARY = (
    "PASS targets=4 (plans=2 elfs=2) unwaived_errors=0 unwaived_warnings=0 "
    "waived=48 missing=0 (scalar plan 11 / rowparam plan 13 / ELF 11+13)")


def _plan_text(probe_meta, bufs):
    """生成独立 pull 探针 plan 文本（格式同 graph_compiler：buf/node/edge）."""
    lines = ["# xmnpu p2 probe plan (task-75, stage 1 local-verified/device-pending)",
             "# probe=%s kernel=%s" % (probe_meta["probe"], probe_meta["kernel"])]
    for name in bufs:
        lines.append("buf %s %d zero" % (name, int(bufs[name])))
    parts = ["node", "n0", probe_meta["elf"], probe_meta["kernel"]]
    parts.extend(probe_meta["args"])
    extra = probe_meta.get("launch_extra", "")
    if extra:
        parts.extend(extra.split())
    lines.append(" ".join(parts))
    return "\n".join(lines) + "\n"


def pack_io(rows=PACK_ROWS, width=PACK_WIDTH):
    """P-L1-pack 确定性输入/期望字节（little-endian f32；供本机自检与阶段 2 真机）."""
    rng = np.random.default_rng(20261222)
    x = rng.standard_normal((int(rows), int(width))).astype(np.float32)
    p6 = KP.bits_to_f32(KP.PL1_P6_BITS)
    p7 = KP.bits_to_f32(KP.PL1_P7_BITS)
    y = KP.ref_pl1_pack_f32(x, p6, p7, width=width)
    return (x.astype("<f4").tobytes(), y.astype("<f4").tobytes())


def emit_artifacts(out_dir):
    """生成阶段 1 两个探针的 ELF + plan + 参考数据 + manifest（离线）."""
    os.makedirs(out_dir, exist_ok=True)

    # 清理阶段 0 遗留产物（仅本目录内已知草稿模式）。
    for pat in _STALE_ELF_GLOBS:
        for p in glob.glob(os.path.join(out_dir, pat)):
            os.remove(p)
    for p in _STALE_PLANS:
        fp = os.path.join(out_dir, p)
        if os.path.exists(fp):
            os.remove(fp)
    metas = []

    # 1) P-M1-loop：kc-asm 计数循环原型（VMEM 节点，默认 launch）。
    m1 = KP.build_pm1_alu_loop(out_dir=out_dir, write=True)
    m1["plan"] = "pm1_alu_loop.xkg"
    m1["buffers"] = {"out": PM1_LOOP_OUT_BYTES, "in": PM1_LOOP_IN_BYTES}
    m1["launch_extra"] = ""
    m1["expected_file"] = "pm1_alu_loop.expected.bin"
    exp_loop = KP.ref_pm1_alu_loop_out(KP.PM1_LOOP_DEFAULT_LEN, PM1_LOOP_OUT_BYTES)
    with open(os.path.join(out_dir, m1["expected_file"]), "wb") as fh:
        fh.write(exp_loop.astype("<f4").tobytes())
    metas.append(m1)

    # 2) P-L1-pack：3 描述符 box=512 两段 pass（in-place 单缓冲 t）。
    mp = KP.build_pl1_desc_pack_f32(rows=PACK_ROWS, width=PACK_WIDTH,
                                    in_place=True, out_dir=out_dir, write=True)
    mp["plan"] = "pl1_desc_pack.xkg"
    mp["buffers"] = {"t": PACK_BUF_BYTES}
    mp["launch_extra"] = "block=512 dispatch=%d traversal=0 shared=0x20000" % mp["dispatch"]
    mp["input_file"] = "pl1_desc_pack.input.bin"
    mp["expected_file"] = "pl1_desc_pack.expected.bin"
    xb, yb = pack_io(PACK_ROWS, PACK_WIDTH)
    if len(xb) != PACK_BUF_BYTES or len(yb) != PACK_BUF_BYTES:
        raise RuntimeError("pack io size mismatch: %d/%d vs %d"
                           % (len(xb), len(yb), PACK_BUF_BYTES))
    with open(os.path.join(out_dir, mp["input_file"]), "wb") as fh:
        fh.write(xb)
    with open(os.path.join(out_dir, mp["expected_file"]), "wb") as fh:
        fh.write(yb)
    metas.append(mp)

    # 3) P-L1-pack-v2：非末段无 sync7/sync3；仅末段 a20;sync7;sync3 接 suffix。
    #    不删除/不覆盖 v1 证据（v1 ELF/plan/input/expected 原样保留）。
    mp2 = KP.build_pl1_desc_pack_v2_f32(rows=PACK_ROWS, width=PACK_WIDTH,
                                        in_place=True, out_dir=out_dir, write=True)
    if mp2["sha256"] != PACK_V2_ELF_SHA:
        raise RuntimeError("pack v2 ELF sha drift: %s != %s"
                           % (mp2["sha256"], PACK_V2_ELF_SHA))
    mp2["plan"] = "pl1_desc_pack_v2.xkg"
    mp2["buffers"] = {"t": PACK_BUF_BYTES}
    mp2["launch_extra"] = "block=512 dispatch=%d traversal=0 shared=0x20000" % mp2["dispatch"]
    mp2["input_file"] = "pl1_desc_pack_v2.input.bin"
    mp2["expected_file"] = "pl1_desc_pack_v2.expected.bin"
    with open(os.path.join(out_dir, mp2["input_file"]), "wb") as fh:
        fh.write(xb)
    with open(os.path.join(out_dir, mp2["expected_file"]), "wb") as fh:
        fh.write(yb)
    metas.append(mp2)

    for m in metas:
        with open(os.path.join(out_dir, m["plan"]), "w") as fh:
            fh.write(_plan_text(m, m["buffers"]))

    # 4) P-L1 回退（离线；device NOT RUN）：每行独立单 pass 节点（scalar / rowparam）。
    xb_rf, yb_rf = RF.default_io()
    if xb_rf != xb or yb_rf != yb:
        raise RuntimeError("row fallback io mismatch vs pack_io")
    rf_metas = {}
    for mode in RF.MODES:
        rm = RF.build_plan(mode, out_dir=out_dir, write=True)
        rf_metas[mode] = rm
    rf_interpret = {mode: RF.interpret(mode, xb_rf, rf_metas[mode]["p_bytes"])
                    == yb_rf for mode in RF.MODES}
    rf_manifest = {
        "status": "DEVICE-PASS (2026-12-22 09:51/09:53; scalar + rowparam single-shot; "
                  "1024/1024 f32 bit-exact each)",
        "note": "P-L1 v1/v2 multi-pass single-core FAIL -> per-row independent "
                "single-pass nodes (each node = one row, rows=1/width=256/block=512/"
                "dispatch=1; serial edges; x/y row subbuf aliases). Both ELFs "
                "kc-guard2-reviewed/SHA-enrolled (scalar -> tileir_pointwise_v1; "
                "rowparam -> tileir_pointwise_v1_rowparam exact-SHA c25b43fb..cac9); "
                "preflight PASS (unwaived=0); device PASS single-shot each "
                "(lead window 09:52).",
        "input_file": "pl1_desc_pack.input.bin",
        "expected_file": "pl1_desc_pack.expected.bin",
        "p_file": RF.P_FILE if rf_metas[RF.MODE_ROWP]["p_bytes"] else "",
        "p_sha256": rf_metas[RF.MODE_ROWP]["p_sha256"],
        "modes": {},
        "preflight": ROW_FALLBACK_PREFLIGHT_SUMMARY,
        "device_status": "PASS (scalar 09:51 + rowparam 09:53; single run each)",
        "device_results": {
            "scalar": dict(ROW_SCALAR_DEVICE_RESULT),
            "rowparam": dict(ROW_PARAM_DEVICE_RESULT),
        },
    }
    for mode in RF.MODES:
        rm = rf_metas[mode]
        rf_manifest["modes"][mode] = {
            "probe": rm["probe"],
            "mode": mode,
            "elf": rm["elf"],
            "elf_sha256": rm["elf_sha256"],
            "elf_bytes": rm["elf_bytes_len"],
            "plan": rm["plan"],
            "plan_sha256": rm["plan_sha256"],
            "kernel": rm["kernel"],
            "rows": rm["rows"],
            "width": rm["width"],
            "dispatch": rm["dispatch"],
            "block": rm["block"],
            "shared": rm["shared"],
            "traversal": rm["traversal"],
            "single_pass": True,
            "interpret_expected_match": rf_interpret[mode],
            "device_status": (
                "PASS %s (single run; 1024/1024 f32 bit-exact; StreamSync=0 "
                "DeviceSync=0)" % (
                    ROW_SCALAR_DEVICE_RESULT["date"] if mode == RF.MODE_SCALAR
                    else ROW_PARAM_DEVICE_RESULT["date"])),
            "row_nodes": rm["row_nodes"],
        }
    with open(os.path.join(out_dir, "pl1_desc_pack_v2.xkg"), "rb") as fh:
        v2_plan_sha = hashlib.sha256(fh.read()).hexdigest()
    with open(os.path.join(out_dir, "pl1_desc_pack_v2.input.bin"), "rb") as fh:
        v2_in_sha = hashlib.sha256(fh.read()).hexdigest()
    with open(os.path.join(out_dir, "pl1_desc_pack_v2.expected.bin"), "rb") as fh:
        v2_exp_sha = hashlib.sha256(fh.read()).hexdigest()
    manifest = {
        "task": "task-75",
        "stage": "stage-4e-row-fallback-device-pass",
        "device_verified": {"P-M1-loop": True, "P-L1-pack": False,
                            "P-L1-pack-v2": False,
                            "P-L1-rows-scalar": True, "P-L1-rows-rowparam": True},
        "device_results": {
            "P-M1-loop": dict(PM1_DEVICE_RESULT),
            "P-L1-pack": {
                **dict(PACK_DEVICE_RESULT),
                "blocker": "multi_tma_pass_v1 FAIL (out=f0); awaiting lead/kc-guard "
                           "decision on multi_tma_pass_v2 (drop mid-body sync7/sync3); "
                           "v2 also FAIL 08:32 -> route retired, per-row fallback",
                "spec": {"namespace": PACK_TEMPLATE["namespace"],
                         "layout": PACK_TEMPLATE["layout"],
                         "meta": PACK_TEMPLATE["meta"]},
            },
            "P-L1-pack-v2": {
                **dict(PACK_V2_DEVICE_RESULT),
                "plan_sha256": v2_plan_sha,
                "input_sha256": v2_in_sha,
                "expected_sha256": v2_exp_sha,
                "spec": {"namespace": PACK_V2_TEMPLATE["namespace"],
                         "layout": PACK_V2_TEMPLATE["layout"],
                         "key_word_idx": PACK_V2_TEMPLATE["key_word_idx"],
                         "meta": PACK_V2_TEMPLATE["meta"]},
            },
            "P-L1-rows-scalar": dict(ROW_SCALAR_DEVICE_RESULT),
            "P-L1-rows-rowparam": dict(ROW_PARAM_DEVICE_RESULT),
        },
        "template_requests": {
            "P-L1-pack": PACK_TEMPLATE["namespace"]
            + " (device FAIL; proposed multi_tma_pass_v2: drop mid-body sync7/sync3)",
            "P-L1-pack-v2": PACK_V2_TEMPLATE["namespace"]
            + " (captured in multi_tma_pass_v2 + SHA whitelist; device FAIL 08:32 "
              "identical to v1 -> route retired; fail-closed requested)",
            "P-L1-rows-scalar": "tileir_pointwise_v1 (exact-SHA enrolled; device "
                                "PASS 09:51)",
            "P-L1-rows-rowparam": "tileir_pointwise_v1_rowparam (exact-SHA enrolled; "
                                  "device PASS 09:53)",
        },
        "prototype_sha256": KP.PM1_LOOP_PROTOTYPE_SHA,
        "probes": metas,
        "row_fallback": rf_manifest,
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
    return manifest


def stage_status():
    """任务 75 的阶段状态摘要（本机可查；不发设备命令）."""
    return {
        "task": "task-75",
        "stage1": "DONE (local: ELF/plan/refcheck/selftest; preflight P-M1 PASS)",
        "stage2": {
            "P-M1-loop": PM1_DEVICE_RESULT,
            "P-L1-pack": PACK_DEVICE_RESULT,
        },
        "stage3": {
            "local_materials": "PACK_TEMPLATE spec + negative cases + default local-only test",
            "guard_status": "multi_tma_pass_v1 template landed + SHA whitelisted; "
                            "device FAIL (out=f0); v2 landed/approved -> also FAIL",
            "device_status": "run once 07:05 FAIL (single run; out=f0 on all 1024 f32); "
                             "evidence artifacts/xmnpu/p2probes/device_pl1*",
        },
        "stage4": {
            "P-L1-pack-v2": "DEVICE FAIL 08:32 (single run): ProbePackRowF32V2 ELF "
                            "sha=" + PACK_V2_ELF_SHA[:16] + "..; out == v1 out "
                            "(e5c991de..) byte-for-byte, rows 1/3 still f0; evidence "
                            "device_pl1_v2_out.bin/device_pl1_v2.log; mid-body "
                            "sync hypothesis refuted; multi-pass single-core route "
                            "retired (fail-closed requested); fallback = per-row "
                            "independent single-pass nodes",
            "row_fallback": "LOCAL-READY: pl1_row_scalar.xkg + pl1_row_param.xkg "
                            "(per-row independent single-pass tile_pointwise nodes; "
                            "scalar ELF d3568187.., rowparam ELF c25b43fb..; "
                            "preflight PASS unwaived=0) -> DEVICE PASS 09:51 "
                            "(scalar, Instantiate 0.788ms/launch 1.089ms) and "
                            "09:53 (rowparam, 0.681ms/1.248ms): both 1024/1024 "
                            "f32 bit-exact, out sha 5dd41c78..; evidence "
                            "device_rf_scalar*/device_rf_rowparam*; notes "
                            "xmnpu-p2-rowfallback.md",
        },
        "default_device_flag": "refused (no device access from this script)",
    }


def refcheck():
    """numpy 语义参考自检（仅验证公式/位型/形状；非位精确指令模型）."""
    checks = {}

    # P-M1-loop 参考输出
    out = KP.ref_pm1_alu_loop_out(KP.PM1_LOOP_DEFAULT_LEN, PM1_LOOP_OUT_BYTES)
    assert out.dtype == np.float32 and out.size == PM1_LOOP_OUT_BYTES // 4
    assert out[:8].tolist() == [float(i + 1) for i in range(8)]
    assert not out[8:].any()
    checks["pm1_loop_ref"] = "PASS"

    # P-M1 展开参考（阶段 0，保留）
    rng = np.random.default_rng(1234)
    a = rng.normal(size=(2, 512)).astype(np.float32)
    p6 = np.float32(0.625)
    y = KP.ref_pm1_alu_repeat(a, p6, 3)
    exp = (a * p6) * p6 * p6
    assert np.array_equal(y, exp.astype(np.float32))
    checks["pm1_ref"] = "PASS"

    # P-L1-pack：显式逐行公式 vs vector 化参考；f0 != f1 以区分两段
    x = rng.normal(size=(PACK_ROWS, PACK_WIDTH)).astype(np.float32)
    b6 = KP.bits_to_f32(KP.PL1_P6_BITS)
    b7 = KP.bits_to_f32(KP.PL1_P7_BITS)
    yp = KP.ref_pl1_pack_f32(x, b6, b7)
    assert yp.shape == x.shape and yp.dtype == np.float32
    for r in range(PACK_ROWS):
        k0, k1 = (b6, b7) if r % 2 == 0 else (b7, b6)
        row = np.add(np.multiply(x[r], k0, dtype=np.float32), k1, dtype=np.float32)
        assert np.array_equal(yp[r], row), "row %d mismatch" % r
    assert not np.array_equal(yp[0], np.add(
        np.multiply(x[0], b7, dtype=np.float32), b6, dtype=np.float32))
    checks["pack_ref"] = "PASS"

    # 确定性 IO 与 plan/expected 大小一致
    xb, yb = pack_io(PACK_ROWS, PACK_WIDTH)
    assert len(xb) == PACK_BUF_BYTES and len(yb) == PACK_BUF_BYTES
    xr = np.frombuffer(xb, dtype="<f4").reshape(PACK_ROWS, PACK_WIDTH)
    assert np.array_equal(KP.ref_pl1_pack_f32(xr, b6, b7),
                          np.frombuffer(yb, dtype="<f4").reshape(PACK_ROWS, PACK_WIDTH))
    checks["pack_io"] = "PASS"

    # P-L1-pack-v2：同几何/公式；body 46w（仅末段 sync7+sync3）；窗口模型对拍
    mp2 = KP.build_pl1_desc_pack_v2_f32(rows=PACK_ROWS, width=PACK_WIDTH,
                                        write=False)
    assert mp2["sha256"] == PACK_V2_ELF_SHA, "pack v2 sha drift"
    assert mp2["body_words"] == 46 and mp2["words"] == 154
    ysim, det = KP.simulate_pl1_pack_windows(x, b6, b7)
    assert np.array_equal(ysim, yp), "v2 window sim != ref"
    assert det["box_bytes"] == 2048 and det["store_bytes"] == PACK_BUF_BYTES
    checks["pack_v2_ref"] = "PASS"
    return checks


def dump_kernels(out_dir):
    """打印探针 ELF 的 words 关键摘要（a00/a20/c00/d60 位置）."""
    man = json.load(open(os.path.join(out_dir, "manifest.json")))
    out = []
    for m in man["probes"]:
        path = os.path.join(out_dir, m["elf"])
        try:
            elf = E.MidaElf.load(path)
            k = elf.kernels[0]
            text = k.text
        except Exception:
            # 回退：从 ELF 文件手工找不出 text 时至少报告文件大小
            with open(path, "rb") as fh:
                elfb = fh.read()
            out.append({"kernel": m["kernel"], "file_bytes": len(elfb),
                        "words": m.get("words", m.get("total_words"))})
            continue
        ws = [int.from_bytes(text[i:i + 8], "little") for i in range(0, len(text), 8)]
        ops = {}
        for i, w in enumerate(ws):
            op = w >> 56
            if op in (0xA0, 0xA2, 0xC0, 0xD6):
                ops.setdefault(op, []).append(i)
        out.append({"kernel": m["kernel"], "words": len(ws),
                    "a00": ops.get(0xA0, []), "a20": ops.get(0xA2, []),
                    "c00": ops.get(0xC0, []), "d60": ops.get(0xD6, [])})
    return out


def device_stub(argv):
    """真机入口：默认拒绝（真机只能经 lead 窗口 + kc-guard 放行，在本脚本外执行）."""
    raise SystemExit(
        "xmnpu_p2_probes --device: BLOCKED: no device access from this script. "
        "P-M1-loop ran once on device in the lead 06:19 window (PASS; evidence "
        "artifacts/xmnpu/p2probes/device_pm1_out.bin, device_pm1.log; notes §4.2). "
        "P-L1-pack ran once in the lead-approved window (FAIL 07:05; out=f0 on "
        "all rows; evidence device_pl1_out.bin/device_pl1.log; notes §4.2). "
        "P-L1-pack-v2 (ProbePackRowF32V2, sha 1cf3a633.., multi_tma_pass_v2) ran "
        "once in the lead-approved 08:32 window (FAIL; out identical to v1 "
        "e5c991de..; "
        "evidence device_pl1_v2_out.bin/device_pl1_v2.log). "
        "Multi-pass single-core route retired; no further device run until a new "
        "fallback is reviewed and approved. "
        "No device action performed.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--refcheck", action="store_true")
    ap.add_argument("--emit", metavar="DIR")
    ap.add_argument("--dump", metavar="DIR")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--device", action="store_true")
    ap.add_argument("--out-dir", default="artifacts/xmnpu/p2probes")
    a = ap.parse_args(argv)
    if a.device:
        device_stub(argv)
    if a.selftest:
        for m in KP.self_test(write=False):
            print("PASS", m["probe"], m["kernel"], m["total_words"], "words",
                  "sha256=" + m["sha256"][:16])
    if a.refcheck:
        print(json.dumps(refcheck(), ensure_ascii=False))
    if a.emit:
        man = emit_artifacts(a.emit)
        print(json.dumps({"out_dir": a.emit, "stage": man["stage"], "probes": [
            {"probe": m["probe"], "kernel": m["kernel"], "elf": m["elf"],
             "sha256": m["sha256"], "words": m["total_words"]} for m in man["probes"]]},
            ensure_ascii=False, indent=2))
    if a.dump:
        print(json.dumps(dump_kernels(a.dump), ensure_ascii=False))
    if a.status:
        print(json.dumps(stage_status(), ensure_ascii=False, indent=2))
    if not any([a.selftest, a.refcheck, a.emit, a.dump, a.status]):
        ap.print_help()


if __name__ == "__main__":
    main()
