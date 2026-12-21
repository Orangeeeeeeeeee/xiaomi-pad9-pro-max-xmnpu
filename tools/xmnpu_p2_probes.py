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

阶段 1/2 状态（当前）：两个具名探针（阶段 0 的 3 个草稿 ELF 已移除）：
  1) P-M1-loop  : `aluLoopProbe`（kc-asm task-74 计数循环骨架 + ALU；重建与原型
                  逐字节一致 sha256=6502085d..）。VMEM 节点（默认 launch
                  block=128/dispatch=1/traversal=1；GC copyKernel 节点同款无 extra）；
                  args=`ptr:out ptr:in u64:8`；语义 out[i]=float32(i+1), i<8。
                  **阶段 2 真机单次 PASS（2026-12-22 06:20，lead 窗口 + kc-guard
                  APPROVED）**：StreamSync=0/DeviceSync=0、1.206 ms、out 4096B 与
                  expected 逐字节一致；证据 artifacts/xmnpu/p2probes/device_pm1.log。
  2) P-L1-pack  : `ProbePackRowF32`（3 描述符、TMA box=512、2-pass body、in-place
                  单缓冲 t；rows=4、W=256、dispatch=2）。args 3 TMA + u32 p6/p7/0；
                  pass0: 行 2k   = x*p6+p7；pass1: 行 2k+1 = x*p7+p6。
                  **待 kc-guard `multi_tma_pass_v1` 模板 + SHA 入册 + lead 新窗口**。
本脚本只做本机计算；不访问设备。真机入口/证据在 notes/xmnpu-p2-probes.md §4.2；
阶段 3 本地材料（P-L1 精确结构契约、负例清单）见 notes §4.3 与下常量。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

import xmnpu_elf as E
import xmnpu_kernels_p2probe as KP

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
    "status": "PENDING kc-guard template (SHA f339c713...); not whitelisted; device NOT RUN",
}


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
    for p in glob.glob(os.path.join(out_dir, "probe_ProbePackRowF32_*.elf")):
        os.remove(p)
    for p in ("pl1_desc_pack.xkg", "pl1_desc_pack.expected.bin",
              "pl1_desc_pack.input.bin"):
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

    for m in metas:
        with open(os.path.join(out_dir, m["plan"]), "w") as fh:
            fh.write(_plan_text(m, m["buffers"]))
    manifest = {
        "task": "task-75",
        "stage": "stage-2-pm1-device-pass-pl1-template-pending",
        "device_verified": {"P-M1-loop": True, "P-L1-pack": False},
        "device_results": {
            "P-M1-loop": dict(PM1_DEVICE_RESULT),
            "P-L1-pack": {
                "status": "PENDING_TEMPLATE",
                "blocker": "awaiting kc-guard multi_tma_pass_v1 template + SHA whitelist",
                "spec": {"namespace": PACK_TEMPLATE["namespace"],
                         "layout": PACK_TEMPLATE["layout"],
                         "meta": PACK_TEMPLATE["meta"]},
            },
        },
        "template_requests": {"P-L1-pack": PACK_TEMPLATE["namespace"]},
        "prototype_sha256": KP.PM1_LOOP_PROTOTYPE_SHA,
        "probes": metas,
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
    return manifest


def stage_status():
    """任务 75 的阶段状态摘要（本机可查；不发设备命令）."""
    return {
        "task": "task-75",
        "stage1": "DONE (local: ELF/plan/refcheck/selftest; 74/74 checks; preflight P-M1 PASS)",
        "stage2": {
            "P-M1-loop": PM1_DEVICE_RESULT,
            "P-L1-pack": {"status": "PENDING_TEMPLATE",
                          "template": PACK_TEMPLATE["namespace"],
                          "spec_ref": "notes/xmnpu-p2-probes.md §4.3"},
        },
        "stage3": {
            "local_materials": "PACK_TEMPLATE spec + negative cases + default local-only test",
            "guard_status": "spec sent to kc-guard (m09356); template pending",
            "device_status": "not run (required: template + SHA whitelist + lead window)",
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
        "P-L1-pack still needs (1) kc-guard multi_tma_pass_v1 template + SHA "
        "whitelist (ProbePackRowF32=f339c713..; spec notes §4.3), (2) a new "
        "lead-approved window, (3) .devlock + timeout + out-file compare. "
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
