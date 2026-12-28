#!/usr/bin/env python3
"""P2 row_fallback GC wrapper 离线证据映射一致性检查（task-75 GC 集成闭环包）。

仅本地/合成数据：不触设备、不跑 adb/su/NPU、不改生产代码/ELF/plan 生成逻辑。
校验内容：
- GC row_fallback（scalar/rowparam/f16u8）编译产物的 ELF/plan SHA 与冻结 GOLDEN/guard 记录一致；
- GC wrapper ELF 的 kernel .k_text 与已真机 PASS 的 probe ELF kernel .k_text 字节完全一致（证据映射基础）；
- GC wrapper 与 probe ELF 仅在 module-name 相关元数据（.strtab/.symtab/e_shoff/文件大小）上不同；
- plan 结构满足“每行独立单 pass、dispatch=1、串行边、行 subbuf 别名、TMA R=1”不变式；
- guard 精确 SHA 条目存在且标注为 GC wrapper / NOT RUN（或 evidence mapping only）。
"""
from __future__ import annotations

import hashlib
import os
import struct
import sys

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(WS, "tools"))

import xmnpu_elf as E
import xmnpu_graph_compiler as GC
import xmnpu_guard as G
import xmnpu_tileir as T

A, M, L, P, RP = T.add, T.mul, T.ld, T.param, T.rowparam

# 来自 tools/test_xmnpu_tileir_rowfallback.py GOLDEN（GC 集成冻结）+ guard.py 精确条目。
CASES = {
    "scalar": {
        "probe_elf": "artifacts/xmnpu/p2probes/row_affine_f32_w256.elf",
        "probe_plan": "artifacts/xmnpu/p2probes/pl1_row_scalar.xkg",
        "gc_elf_sha": "9028b0fa9509f2a37da2389824df9b2e499f8407c3bf16ba9fca87ac198583e7",
        "gc_plan_sha": "7d992626ae5b853e62ddfed60a1bfda94034312ba981c5b978cc882e97f9726b",
        "probe_elf_sha": "d356818794d4d176921dab6b953a794fae00ea3f86348543040986c5e927114c",
        "probe_plan_sha": "7aaf2bc9bf69d70cc9743ac32821b6d56a29e2ed04844cadd36aa856b812379d",
        "kernel": "tile_7c787be4d3",
        "rows": 4, "width": 256, "row_bytes": 1024, "kind": "scalar",
        "guard_must_contain": ["GC tile_7c787be4d3bf.elf", "device evidence mapping only (GC wrapper NOT RUN)"],
        "probe_guard_must_contain": ["row_affine_f32_w256.elf", "device PASS"],
    },
    "rowparam": {
        "probe_elf": "artifacts/xmnpu/p2probes/row_param_affine_f32_w256.elf",
        "probe_plan": "artifacts/xmnpu/p2probes/pl1_row_param.xkg",
        "gc_elf_sha": "c87ec5695e57978c930896f5e5c222276d983aad0ccb76e31184badef60051e9",
        "gc_plan_sha": "84d8f0491d95714534308c2b2ac2b3049a991045d4f3a759b56aed3ae4c1db30",
        "probe_elf_sha": "c25b43fba28c74cd3257524aba5a2b985c1caa09b1a4bd54197408245e78cac9",
        "probe_plan_sha": "f853111947ca9d935269d43f34661306d947420d4463187e322aa488092c6f95",
        "kernel": "tile_7148b066d6",
        "rows": 4, "width": 256, "row_bytes": 1024, "kind": "rowparam",
        "guard_must_contain": ["GC tile_7148b066d648.elf", "device evidence mapping only (GC wrapper NOT RUN)"],
        "probe_guard_must_contain": ["row_param_affine_f32_w256.elf", "device PASS"],
    },
    "f16u8_rowparam": {
        "probe_elf": None,
        "probe_plan": None,
        "gc_elf_sha": "170d58efa0102dded1311b322d3cd123ae572ca0f683ea38be0234debe3a11b8",
        "gc_plan_sha": "c4757c358984e6fc7843f29cea6385816f9cedbdd9234d17703e626dc6fb82de",
        "probe_elf_sha": None,
        "probe_plan_sha": None,
        "kernel": "tile_fc6903def6",
        "rows": 3, "width": 128, "row_bytes": 256, "out_row_bytes": 128, "kind": "f16u8_rowparam",
        "guard_must_contain": ["GC tile_fc6903def60a.elf", "device NOT RUN"],
        "probe_guard_must_contain": None,
    },
}


def sha256b(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load_sections(data: bytes):
    assert data[:4] == b"\x7fELF"
    e_shoff, = struct.unpack("<Q", data[0x28:0x30])
    e_shentsize, e_shnum, e_shstrndx = struct.unpack("<HHH", data[0x3A:0x40])
    def sh(i):
        off = e_shoff + i * e_shentsize
        f = struct.unpack("<IIQQQQIIQQ", data[off:off + 64])
        return dict(zip(["name", "type", "flags", "addr", "offset", "size", "link", "info", "addralign", "entsize"], f))
    shs = [sh(i) for i in range(e_shnum)]
    strtab = data[shs[e_shstrndx]["offset"]:shs[e_shstrndx]["offset"] + shs[e_shstrndx]["size"]]
    out = {"__e_shoff": e_shoff, "__size": len(data)}
    for s in shs:
        n = s["name"]
        end = strtab.find(b"\x00", n)
        nm = strtab[n:end].decode()
        out[nm] = data[s["offset"]:s["offset"] + s["size"]]
    return out


def build_case(name):
    if name == "scalar":
        ir = {
            "inputs": [{"name": "x", "bytes": 4096, "init": "hex:" + ("00" * 4096)}],
            "nodes": [{"op": "tile_pointwise", "in": ["x"], "out": "y", "in_dtype": "f32", "out_dtype": "f32",
                       "width": 256, "rows": 4, "expr": A(M(L("a"), P(6)), P(7)), "p6": 1.5, "p7": -0.25,
                       "row_fallback": True}],
            "outputs": ["y"],
        }
    elif name == "rowparam":
        ir = {
            "inputs": [{"name": "x", "bytes": 4096, "init": "hex:" + ("00" * 4096)},
                       {"name": "p", "bytes": 32, "init": "hex:" + ("00" * 32)}],
            "nodes": [{"op": "tile_pointwise", "in": ["x", "p"], "out": "y", "in_dtype": "f32", "out_dtype": "f32",
                       "width": 256, "rows": 4, "expr": A(M(L("a"), RP(0)), RP(1)), "row_fallback": True}],
            "outputs": ["y"],
        }
    elif name == "f16u8_rowparam":
        ir = {
            "inputs": [{"name": "x", "bytes": 768, "init": "hex:" + ("00" * 768)},
                       {"name": "p", "bytes": 24, "init": "hex:" + ("00" * 24)}],
            "nodes": [{"op": "tile_pointwise", "in": ["x", "p"], "out": "y", "in_dtype": "f16", "out_dtype": "u8",
                       "width": 128, "rows": 3, "expr": A(M(L("a"), RP(0)), RP(1)), "row_fallback": True}],
            "outputs": ["y"],
        }
    else:
        raise KeyError(name)
    comp = GC.compile_graph(ir)
    elf = T.elf_bytes_for_funcs(list(comp["tile_funcs"].values()))
    return comp, elf


def check(cond, msg, fails):
    if not cond:
        fails.append(msg)
        print("FAIL", msg)
    else:
        print("ok  ", msg)


def main():
    fails = []
    for name, case in CASES.items():
        comp, elf = build_case(name)
        check(sha256b(elf) == case["gc_elf_sha"], f"{name}: GC wrapper ELF SHA matches frozen/guard", fails)
        check(sha256b(comp["plan"].encode()) == case["gc_plan_sha"], f"{name}: GC plan SHA matches frozen/guard", fails)

        # guard exact-SHA entries
        elf_table = getattr(G, "REVIEWED_P1_ELF_SHA256", None) or getattr(G, "REVIEWED_ELF_SHA256")
        g = elf_table.get(case["gc_elf_sha"])
        check(g is not None, f"{name}: guard contains GC wrapper SHA", fails)
        if g:
            for needle in case["guard_must_contain"]:
                check(needle in g, f"{name}: guard entry contains {needle!r}", fails)

        # plan structure invariants
        lines = [ln for ln in comp["plan"].splitlines() if ln.strip()]
        nodes = [ln for ln in lines if ln.startswith("node ")]
        edges = [ln for ln in lines if ln.startswith("edge ")]
        subbufs = [ln for ln in lines if ln.startswith("subbuf ")]
        check(len(nodes) == case["rows"], f"{name}: row nodes == rows", fails)
        check(len(edges) == case["rows"] - 1, f"{name}: serial edges == rows-1", fails)
        for i, ln in enumerate(nodes):
            check(f" dispatch=1 " in ln + " " or ln.endswith(" dispatch=1") or "dispatch=1" in ln,
                  f"{name}: node {i} dispatch=1", fails)
            check("block=512" in ln, f"{name}: node {i} block=512", fails)
            check("traversal=0" in ln, f"{name}: node {i} traversal=0", fails)
            check("shared=0x20000" in ln, f"{name}: node {i} shared=0x20000", fails)
            # TMA R dimension is 1
            check(",1,1:256,1,1,1:" in ln.replace(str(case["width"]), "256") or f"{case['width']},1,1:" in ln,
                  f"{name}: node {i} TMA R=1 shape present", fails)
        # subbuf aliasing for rows > 0
        expect_subbufs = (case["rows"] - 1) * (3 if case["kind"] != "scalar" else 2)
        check(len(subbufs) == expect_subbufs, f"{name}: subbuf count == (rows-1)*buffers", fails)
        for r in range(1, case["rows"]):
            off = r * case["row_bytes"]
            check(any(f" x {off} {case['row_bytes']}" in ln for ln in subbufs), f"{name}: row {r} x subbuf offset/size", fails)
            out_rb = case.get("out_row_bytes", case["row_bytes"])
            check(any(f" y {r*out_rb} {out_rb}" in ln for ln in subbufs), f"{name}: row {r} y subbuf offset/size", fails)
            if case["kind"] != "scalar":
                check(any(f" p {r*2*4} 8" in ln for ln in subbufs), f"{name}: row {r} p subbuf offset/size", fails)

        # probe mapping (scalar/rowparam have device PASS probes)
        if case["probe_elf"]:
            probe = open(os.path.join(WS, case["probe_elf"]), "rb").read()
            check(sha256b(probe) == case["probe_elf_sha"], f"{name}: probe ELF SHA matches manifest/guard", fails)
            # kernel text equality
            import tempfile
            with tempfile.NamedTemporaryFile(delete=False) as tf:
                tf.write(probe); pth = tf.name
            pe = E.MidaElf.load(pth); os.unlink(pth)
            with tempfile.NamedTemporaryFile(delete=False) as tf:
                tf.write(elf); gth = tf.name
            ge = E.MidaElf.load(gth); os.unlink(gth)
            check(pe.kernels[0].text == ge.kernels[0].text, f"{name}: GC wrapper kernel .k_text == probe kernel .k_text", fails)
            check(pe.kernels[0].name == ge.kernels[0].name == case["kernel"], f"{name}: kernel name matches", fails)
            # sections differ only by module-name metadata (.strtab/.symtab, e_shoff/size)
            ps = load_sections(probe); gs = load_sections(elf)
            check(ps[".strtab"] != gs[".strtab"], f"{name}: .strtab differs (module name)", fails)
            check(ps[".symtab"] != gs[".symtab"], f"{name}: .symtab differs (name offsets)", fails)
            check(ps[".shstrtab"] == gs[".shstrtab"], f"{name}: .shstrtab identical", fails)
            check(ps["__size"] - gs["__size"] == 8, f"{name}: probe file is 8 bytes larger (longer module name)", fails)
            # probe guard entry
            pg = elf_table.get(case["probe_elf_sha"])
            check(pg is not None, f"{name}: guard contains probe SHA", fails)
            if pg and case["probe_guard_must_contain"]:
                for needle in case["probe_guard_must_contain"]:
                    check(needle in pg, f"{name}: probe guard entry contains {needle!r}", fails)
            # probe plan exists and matches manifest
            plan = open(os.path.join(WS, case["probe_plan"]), "rb").read()
            check(sha256b(plan) == case["probe_plan_sha"], f"{name}: probe plan SHA matches manifest", fails)

    print(f"\n{'PASS' if not fails else 'FAIL'} {len(CASES)} cases, {len(fails)} failures")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
