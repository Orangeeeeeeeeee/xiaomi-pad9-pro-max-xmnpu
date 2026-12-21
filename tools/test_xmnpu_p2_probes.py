#!/usr/bin/env python3
"""P2 探针本地测试（kc-elem task-75 阶段 1；仅主机，不触设备）.

用法：
  tools/mlvenv/bin/python tools/test_xmnpu_p2_probes.py              # 默认本地（不触设备）
  tools/mlvenv/bin/python tools/test_xmnpu_p2_probes.py --emit DIR   # 额外写探针产物到 DIR

覆盖：
  * P-M1-loop `aluLoopProbe`：48 words、逐字节重建原型 sha256=6502085d..、
    slot4 (u64) 计数、VMEM 默认 launch args；
  * P-L1-pack `ProbePackRowF32`：3 描述符、box=512、2-pass body（+1024B）、
    几何负例（width!=256 / rows 奇 / rows<2 / n_pass!=2 / stride!=512 / Rblk>65535）；
  * 参考公式（numpy）与确定性 IO；selftest/refcheck；emit 产物/manifest/清理；
  * `--device` 阶段 2 未实现，明确拒绝（不访问 adb/NPU）。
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

PM1_SHA = "6502085dd8f78a51cc0e60b8126d295fb33d1b1cd29bd849a52f6763d8a22ba2"
PACK_SHA = "f339c7137e58a00b0b27004245f0a764f33bb5a5dbc9571fab15bd4acb5a3481"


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

    print("== selftest / plan ==")
    st = KP.self_test(write=False)
    names = [m["probe"] for m in st]
    c.expect("selftest_probes", names == ["P-M1-loop", "P-L1-pack", "P-M1-ref"], names)
    c.expect("selftest_shas", st[0]["sha256"] == PM1_SHA and st[1]["sha256"] == PACK_SHA)
    c.expect("selftest_ref_words", st[2]["total_words"] == 131, st[2]["total_words"])

    print("== emit / manifest / stale cleanup / dump ==")
    tmp = tempfile.mkdtemp(prefix="p2probes_test_")
    try:
        # 放一些阶段 0 遗留物，emit 必须清掉
        stale = ["probe_ProbeAluRepeatN3_deadbeef00.elf",
                 "probe_ProbeTwoRowF32_deadbeef00.elf",
                 "probe_ProbePackRowF32_0000000000.elf",
                 "pm1_alu_repeat.xkg", "pl1_two_row.xkg"]
        for fn in stale:
            open(os.path.join(tmp, fn), "wb").write(b"stale")
        man = P.emit_artifacts(tmp)
        files = sorted(os.listdir(tmp))
        want = sorted(["manifest.json",
                       "probe_aluLoopProbe_6502085dd8.elf",
                       "probe_ProbePackRowF32_f339c7137e.elf",
                       "pm1_alu_loop.xkg", "pm1_alu_loop.expected.bin",
                       "pl1_desc_pack.xkg", "pl1_desc_pack.input.bin",
                       "pl1_desc_pack.expected.bin"])
        c.expect("emit_file_set", files == want, files)
        for fn in stale:
            c.expect("stale_removed_" + fn.split("_")[1],
                     not os.path.exists(os.path.join(tmp, fn)))
        c.expect("manifest_stage", man["stage"] == "stage-1-local-verified-device-pending"
                 and man["device_verified"] is False and len(man["probes"]) == 2)
        m1, mp = man["probes"]
        c.expect("manifest_pm1", m1["probe"] == "P-M1-loop" and m1["elf"] ==
                 "probe_aluLoopProbe_6502085dd8.elf" and m1["plan"] == "pm1_alu_loop.xkg"
                 and m1["buffers"] == {"out": 4096, "in": 256})
        c.expect("manifest_pack", mp["probe"] == "P-L1-pack" and mp["elf"] ==
                 "probe_ProbePackRowF32_f339c7137e.elf" and mp["plan"] == "pl1_desc_pack.xkg"
                 and mp["buffers"] == {"t": 4096} and mp["dispatch"] == 2)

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
        c.expect("no_recipe_json", not any(f.endswith(".recipe.json") for f in files))

        # ELF 结构 dump
        words1, ws1 = _elf_words(os.path.join(tmp, m1["elf"]))
        words_p, ws_p = _elf_words(os.path.join(tmp, mp["elf"]))
        c.expect("elf_pm1_words", words1 == 48)
        c.expect("elf_pack_words", words_p == 160)
        c.expect("elf_pack_c00_count",
                 sum(1 for w in ws_p if (w >> 56) == 0xC0) == 6)
        c.expect("elf_pack_tma_loads",
                 sum(1 for w in ws_p if (w >> 56) == 0xA0) == 2 and
                 sum(1 for w in ws_p if (w >> 56) == 0xA2) == 2)
        d = P.dump_kernels(tmp)
        c.expect("dump_two", len(d) == 2 and d[0]["kernel"] == "aluLoopProbe"
                 and d[1]["kernel"] == "ProbePackRowF32")
        c.expect("dump_pack_a00_a20", d[1]["a00"] == [72, 98] and d[1]["a20"] == [83, 109],
                 (d[1].get("a00"), d[1].get("a20")))
        c.expect("dump_pack_c00", d[1]["c00"] == [23, 24, 45, 46, 118, 119], d[1].get("c00"))
        c.expect("dump_pm1_d60", len(d[0]["d60"]) >= 1)

        # plan 文本
        p1 = open(os.path.join(tmp, "pm1_alu_loop.xkg")).read()
        pp = open(os.path.join(tmp, "pl1_desc_pack.xkg")).read()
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

        # 重跑 emit 幂等（相同 ELF/manifest/plan）
        snap = {f: open(os.path.join(tmp, f), "rb").read() for f in files}
        man2 = P.emit_artifacts(tmp)
        c.expect("emit_idempotent", all(
            open(os.path.join(tmp, f), "rb").read() == snap[f] for f in files if f != "manifest.json")
            and man2 == man)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("== device gate ==")
    c.raises("device_blocked", lambda: P.device_stub([]), SystemExit, "BLOCKED at stage 1")
    c.raises("cli_device_blocked", lambda: P.main(["--device"]), SystemExit, "BLOCKED at stage 1")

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
