#!/usr/bin/env python3
"""xmnpu_tileir_loop.py 本地测试（task-90，kc-ir；离线，无设备/无 ELF/无 GC 改动）.

覆盖：
- 合法 program 解析/canonical JSON round-trip/确定性 hash；
- 别名输入归一（guard_template/box/in_elem/out_elem/count int/arg_u64_slot/p6/p7/sync7+sync3）；
- kernel canonical key 不变量（count 值、name/notes、符号名、rows_per_block、params 值）；
- 语义变更改变 kernel key；plan args / guard contract 形状与 fail-closed 门闩；
- 诊断错误矩阵：E_LOOP_SCHEMA/TEMPLATE/NAME/TILING_*/DTYPE/ABI*/COUNT_*/ADVANCE_*/
  BODY_*/EXPR_*/PARAM_*/PRED_*/SYNC*/SINK/PENDING/NOT_READY；
- f32/f16/u8/i8 + params 6/7 + compile_time/runtime count 正例；
- CLI 冒烟。

用法：
  tools/mlvenv/bin/python tools/test_xmnpu_tileir_loop.py
"""
import copy
import json
import os
import subprocess
import sys
import tempfile
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(WS, "tools"))
import xmnpu_tileir as T  # noqa: E402
import xmnpu_tileir_loop as L  # noqa: E402

STEPS = []
FAILS = []


def check(name, fn):
    try:
        fn()
        STEPS.append((name, True))
        print("  ok   %s" % name)
    except Exception as exc:  # noqa: BLE001
        FAILS.append((name, exc))
        STEPS.append((name, False))
        print("  FAIL %s: %s: %s" % (name, type(exc).__name__, exc))


def base():
    return copy.deepcopy(L.example_loop())


def expect_err(code, data, **kw):
    try:
        L.parse_loop(data, **kw)
    except L.LoopIRError as exc:
        assert exc.code == code, "expected %s, got %s (%s)" % (code, exc.code, exc)
        assert exc.diagnostic.code == code
        d = exc.to_dict()
        assert d["code"] == code and d["severity"] == "error"
        assert isinstance(d["path"], str) and isinstance(d["message"], str)
        return exc
    raise AssertionError("expected %s but parse succeeded" % code)


def valid(**kw):
    p = base()
    for k, v in kw.items():
        p[k] = v
    return p


def expr_param(slot=6):
    return {"op": "add", "a": {"op": "load", "tensor": "a"},
            "b": {"op": "param", "slot": slot}}


# ---------------------------------------------------------------------------
# 正例
# ---------------------------------------------------------------------------
def test_positive():
    p = L.parse_loop(base())
    assert isinstance(p, L.LoopProgram)
    assert p.template == "tma_loop_v1"
    assert p.name == "ProbeTmaLoopF32"
    assert p.compute == "f32" if hasattr(p, "compute") else p.data["compute"] == "f32"
    assert p.data["schema"] == "xmnpu-tileir-loop-v1"
    assert p.data["desc_slots"] == {"a": 0, "c": 2}
    assert p.data["loop"]["count"] == {"kind": "argv_u64", "slot": 4}
    assert p.data["sync"]["epilogue"] == ["sync7_sync3"]
    assert p.data["predication"] == {"mode": "none"}
    assert p.data["sink"] == "epilogue"
    assert p.pending == ()
    # canonical round-trip（字符串与 dict 两种输入必须完全一致）
    s = p.to_json()
    assert s == L.serialize_loop(base())
    assert L.parse_loop(s).to_dict() == p.to_dict()
    assert L.parse_loop(json.loads(s)).to_json() == s
    # keygen 风格：dict 顺序不影响
    ordered = L.example_loop()
    shuffled = {k: ordered[k] for k in reversed(list(ordered.keys()))}
    assert L.parse_loop(shuffled).to_json() == s
    assert p.canonical_hash() == L.loop_canonical_hash(base())
    # validate_loop 返回空列表
    assert L.validate_loop(base()) == []
    # 属性
    assert p.kernel_key() == L.loop_kernel_key(base())
    assert p.kernel_key().startswith("loop:tma_loop_v1:")
    assert len(p.kernel_hash()) == 64
    assert p.kernel_name() == "loop_tma_loop_v1_" + p.kernel_hash()[:10]
    assert p.elf_name() == p.kernel_name() + ".elf"
    # 与 TileIR v1 canonical key 命名空间分离（分域前缀）
    f1 = T.pointwise("f", "f32", 256, T.add(T.ld("a"), T.c(1.0)),
                     width=256, in_dtype="f32", out_dtype="f32", compute="f32")
    k1 = T.canonical_func_key(f1)
    assert not p.kernel_key().startswith(k1)
    assert not k1.startswith("loop:")
    return p


def test_roundtrip_after_parse():
    for variant in ("base", "compile_time", "params", "pending_tail", "f16", "int"):
        if variant == "base":
            p = base()
        elif variant == "compile_time":
            p = base()
            p["loop"]["count"] = 4
        elif variant == "params":
            p = base()
            p["params"] = {"6": 0.5}
            p["body"][1]["expr"] = expr_param(6)
        elif variant == "pending_tail":
            p = base()
            p["loop"]["count"] = {"kind": "compile_time", "value": 4}
            p["predication"] = {"mode": "tail_box", "tail_box_width": 128,
                                "iteration": "last"}
        elif variant == "f16":
            p = base()
            p["tiling"]["in_dtype"] = "f16"
            p["tiling"]["out_dtype"] = "f16"
            p["compute"] = "auto"
        else:
            p = base()
            p["tiling"]["in_dtype"] = "u8"
            p["tiling"]["out_dtype"] = "u8"
            p["compute"] = "int"
            p["body"][1]["expr"] = {"op": "load", "tensor": "a"}
        prog = L.parse_loop(p, allow_pending=(variant == "pending_tail"))
        s = prog.to_json()
        again = L.parse_loop(s, allow_pending=(variant == "pending_tail"))
        assert again.to_dict() == prog.to_dict()
        assert again.to_json() == s
        assert again.canonical_hash() == prog.canonical_hash()
        assert again.kernel_key() == prog.kernel_key()
        assert again.pending == prog.pending


def test_aliases_and_normalization():
    p = base()
    del p["template"]
    p["guard_template"] = "tma_loop_v1"
    p["tiling"] = {"rows_per_block": 2, "width": 256, "box": 128,
                   "row_stride_bytes": 1024, "in_elem": 4, "out_elem": 4}
    p["loop"]["count"] = 3
    p["loop"]["var"] = "j"
    p["advance"] = [{"var": "off", "delta_bytes": 1024}]
    p["body"] = [
        {"op": "tma_load", "desc": "a", "advance": "off"},
        {"op": "alu", "expr": {"op": "add", "a": {"op": "load", "tensor": "a"},
                                "b": {"op": "const", "value": 1.0}}},
        {"op": "tma_store", "desc": "c", "advance": "off"},
        {"op": "advance", "ref": "off"},
    ]
    p["sync"] = {"prologue": [], "per_iter": ["LOAD_WAIT", "SYNC"],
                 "epilogue": ["sync7", "sync3"]}
    p["predication"] = "external_nodes"
    p["compute"] = "auto"
    prog = L.parse_loop(p)
    t = prog.data["tiling"]
    assert t == {"rows_per_block": 2, "width": 256, "box_width": 128,
                 "row_stride_bytes": 1024, "in_dtype": "f32", "out_dtype": "f32"}
    assert prog.data["loop"]["count"] == {"kind": "compile_time", "value": 3}
    assert prog.data["loop"]["var"] == "j"
    assert prog.data["advance"] == [{"var": "off", "delta_bytes": 1024, "per_iter": True}]
    assert prog.data["sync"] == {"prologue": [],
                                 "per_iter": ["load_wait", "sync"],
                                 "epilogue": ["sync7_sync3"]}
    assert prog.data["predication"] == {"mode": "external_nodes"}
    assert prog.data["compute"] == "f32"
    assert "guard_template" not in prog.data and "compute" in prog.data
    # compile_time 是 int 的规范输出
    assert prog.to_dict()["loop"]["count"]["value"] == 3
    # p6/p7 顶层别名 + arg_u64_slot/count slot4
    p2 = base()
    p2["params"] = {"6": 0.5}
    p2["body"][1]["expr"] = expr_param(6)
    p2["loop"]["count"] = {"kind": "arg_u64_slot", "slot": 4}
    p2["p6"] = 0.5
    prog2 = L.parse_loop(p2)
    assert prog2.data["params"] == {"6": 0.5}
    assert prog2.data["loop"]["count"] == {"kind": "argv_u64", "slot": 4}
    # loop.slot=4 别名（kc-asm 字段写法）与 count.kind 别名 u64_argv4
    p4 = base()
    p4["loop"]["slot"] = 4
    p4["loop"]["count"] = {"kind": "u64_argv4"}
    prog4 = L.parse_loop(p4)
    assert prog4.data["loop"]["count"] == {"kind": "argv_u64", "slot": 4}
    assert "slot" not in prog4.data["loop"]
    for bad_slot in (8, 0, 2):
        pb = base()
        pb["loop"]["slot"] = bad_slot
        expect_err("E_LOOP_COUNT_SLOT", pb)
    # 顶层 p6/p7 单独也可（与 params 一致）
    p3 = base()
    p3["body"][1]["expr"] = {"op": "add", "a": {"op": "load", "tensor": "a"},
                              "b": {"op": "param", "slot": 7}}
    p3["p7"] = -2.5
    assert L.parse_loop(p3).data["params"] == {"7": -2.5}
    # epilogue 顺序 ["sync7","sync3"] canonical 化
    assert prog.data["predication"] == {"mode": "external_nodes"}
    # f16 compute auto 解析
    f16 = base()
    f16["tiling"]["in_dtype"] = "f16"
    f16["tiling"]["out_dtype"] = "f16"
    f16["compute"] = "auto"
    f16["body"][1]["expr"] = {"op": "add", "a": {"op": "load", "tensor": "a"},
                               "b": {"op": "const", "value": 0.5}}
    assert L.parse_loop(f16).data["compute"] == "f16"
    # u8 / i8 + int compute
    for dt in ("u8", "i8"):
        q = base()
        q["tiling"]["in_dtype"] = dt
        q["tiling"]["out_dtype"] = dt
        q["compute"] = "int"
        q["body"][1]["expr"] = {"op": "load", "tensor": "a"}
        assert L.parse_loop(q).data["compute"] == "int"
    # 字符串 predication "none"
    n = base()
    n["predication"] = "none"
    assert L.parse_loop(n).data["predication"] == {"mode": "none"}
    # 缺失 sync 时默认配方
    d = base()
    del d["sync"]
    assert L.parse_loop(d).data["sync"] == {
        "prologue": [], "per_iter": ["load_wait", "sync"],
        "epilogue": ["sync7_sync3"]}


def test_kernel_key_invariants():
    p = base()
    kk = L.loop_kernel_key(p)
    # count 值/种类不影响 kernel key；name/notes/符号名/rows_per_block/params 值不影响
    q = base()
    q["name"] = "OtherName"
    q["notes"] = "different"
    q["loop"]["var"] = "j"
    q["advance"][0]["var"] = "off"
    q["body"][0]["advance"] = "off"
    q["body"][2]["advance"] = "off"
    q["body"][3]["ref"] = "off"
    q["tiling"]["rows_per_block"] = 2
    assert L.loop_kernel_key(q) == kk
    assert L.loop_canonical_hash(q) != L.loop_canonical_hash(p)
    c1 = base()
    c1["loop"]["count"] = {"kind": "compile_time", "value": 7}
    c2 = base()
    c2["loop"]["count"] = {"kind": "compile_time", "value": 8}
    assert L.loop_kernel_key(c1) == L.loop_kernel_key(c2) == kk
    assert L.loop_canonical_hash(c1) != L.loop_canonical_hash(c2)
    assert L.loop_canonical_hash(c1) != L.loop_canonical_hash(p)
    # params 值不影响 kernel key（槽位集合进入 key，值不进）
    v1 = base()
    v1["params"] = {"6": 0.5}
    v1["body"][1]["expr"] = expr_param(6)
    v2 = copy.deepcopy(v1)
    v2["params"] = {"6": 1.5}
    assert L.loop_kernel_key(v1) == L.loop_kernel_key(v2)
    assert L.loop_canonical_hash(v1) != L.loop_canonical_hash(v2)
    # 槽位集合改动（新增一个使用中的 7）→ kernel key 改变
    v3 = copy.deepcopy(v1)
    v3["params"] = {"6": 0.5, "7": 1.0}
    v3["body"][1]["expr"] = {"op": "add", "a": expr_param(6),
                              "b": {"op": "param", "slot": 7}}
    assert L.loop_kernel_key(v3) != L.loop_kernel_key(v1)
    # 语义变更必须改变 kernel key
    for mut in (
        lambda x: x["tiling"].__setitem__("box_width", 128),
        lambda x: x["tiling"].__setitem__("row_stride_bytes", 4096),
        lambda x: x["tiling"].__setitem__("in_dtype", "f16"),
        lambda x: x["advance"][0].__setitem__("delta_bytes", 4096),
        lambda x: x["body"][1].__setitem__(
            "expr", {"op": "mul", "a": {"op": "load", "tensor": "a"},
                     "b": {"op": "const", "value": 2.0}}),
        lambda x: x.__setitem__("predication", {"mode": "external_nodes"}),
    ):
        m = base()
        mut(m)
        if m["tiling"]["in_dtype"] == "f16":
            m["tiling"]["out_dtype"] = "f16"
            m["sync"] = m["sync"]  # unchanged
            m["body"][1]["expr"] = {"op": "add", "a": {"op": "load", "tensor": "a"},
                                     "b": {"op": "const", "value": 0.5}}
        assert L.loop_kernel_key(m) != kk, "mutated kernel key unchanged"
    # 三个不同计划（同 kernel）plan canonical hash 不同
    a = base()
    b = base()
    b["loop"]["count"] = {"kind": "compile_time", "value": 8}
    pa = L.loop_plan_args(a)
    pb = L.loop_plan_args(b)
    assert pa["kernel_key"] == pb["kernel_key"] == kk
    assert pa["canonical_hash"] != pb["canonical_hash"]
    assert pa["count"]["value"] is None and pb["count"]["value"] == 8


def test_plan_args_and_guard_contract():
    p = L.parse_loop(base())
    args = L.loop_plan_args(p)
    assert args["schema"] == "xmnpu-tileir-loop-v1"
    assert args["template"] == "tma_loop_v1"
    assert args["abi"] == {"name": "tma_loop_v1_2desc", "desc_slots": {"a": 0, "c": 2}}
    assert args["abi_descriptors"]["a"] == {"slot": 0, "k_arg_raw": "0x0300"}
    assert args["abi_descriptors"]["c"] == {"slot": 2, "k_arg_raw": "0x0302"}
    assert args["k_arg_raw"] == ["0x0300", "0x0302", "0x0304"]
    assert args["count"] == {
        "kind": "argv_u64", "slot": 4, "k_arg_raw": "0x0304", "value": None,
        "kernel_key_includes_value": False, "immediate_or_arg": "u64@slot4"}
    assert args["tiling"] == {
        "rows_per_block": 1, "width": 512, "box_width": 512,
        "row_stride_bytes": 2048, "in_dtype": "f32", "out_dtype": "f32",
        "in_elem": 4, "out_elem": 4, "in_stride_elems": 512,
        "out_stride_elems": 512}
    assert args["advance"] == [{"var": "row_off", "delta_bytes": 2048, "per_iter": True}]
    assert args["device_verified"] is False
    assert args["guard_registered"] is False
    assert args["generation_ready"] is False
    assert args["pending_features"] == []
    assert len(args["blockers"]) == 2
    assert any("TMA_LOOP_V1_DEVICE_VERIFIED=False" in x for x in args["blockers"])
    assert any("TMA_LOOP_V1_GUARD_REGISTERED=False" in x for x in args["blockers"])
    assert args["kernel_key"] == p.kernel_key()
    assert args["elf_name"] == p.elf_name()
    # 传入 dict 也可
    assert L.loop_plan_args(base())["generation_ready"] is False
    # guard contract 静态字段
    c = L.loop_guard_contract()
    assert c["schema"] == "xmnpu-tileir-loop-v1"
    assert c["template"] == "tma_loop_v1"
    assert c["abi"] == "tma_loop_v1_2desc"
    assert c["device_verified"] is False and c["guard_registered"] is False
    assert c["status"] == "proposed_pending_p_l2a"
    ac = c["abi_contract"]
    assert ac["desc_slots"] == {"a": 0, "c": 2}
    assert ac["count"] == {"kind": "u64", "slot": 4, "k_arg_raw": "0x0304",
                           "words": [4, 5]}
    assert ac["k_arg_raw"] == ["0x0300", "0x0302", "0x0304"]
    assert ac["kernel_abi"]["control_raw"] == "0x2630"
    assert ac["kernel_abi"]["sreg"] == 32
    assert ac["descriptor_windows"]["c"].startswith("0x2000")
    assert any("slot8" in x for x in ac["forbidden"])
    assert any("3-descriptor" in x for x in ac["forbidden"])
    assert c["tiling_contract"]["box_width_max"] == 512
    assert c["sync_contract"] if "sync_contract" in c else True
    assert c["template_recipe"]["sync_recipe"]["per_iter"] == ["load_wait", "sync"]
    assert c["template_recipe"]["sync_recipe"]["epilogue"] == ["sync7_sync3"]
    assert c["template_recipe"]["sync_recipe"]["prologue"] == [[]]
    assert c["probe_bounds_p_l2a"]["width"] == 512
    assert c["probe_bounds_p_l2a"]["row_stride_bytes_max"] == 8192
    assert c["predication_contract"]["supported"] == ["none", "external_nodes"]
    assert "mask (reserved)" in c["predication_contract"]["rejected"]
    assert c["sink_contract"] == {"supported": ["epilogue"], "pending": ["per_iter"]}
    ck = c["canonical_key_contract"]
    assert ck["kernel_key_includes"] and ck["kernel_key_excludes"]
    assert "count kind/value" in ck["kernel_key_excludes"]
    assert "params values" in ck["kernel_key_excludes"]
    assert c["static_checks"] and c["negative_tests"] and c["pending_evidence"]
    # 带 program 的 expected
    cp = L.loop_guard_contract(base())
    assert cp["expected"]["kernel_key"] == p.kernel_key()
    assert cp["expected"]["kernel_name"] == p.kernel_name()
    assert cp["expected"]["elf_name"] == p.elf_name()
    assert cp["expected"]["epoch_elf_bytes"] is None
    assert len(cp["expected"]["blockers"]) == 2
    # 待验证 tail_box 的 contract expected blockers 含 pending feature
    tail = base()
    tail["loop"]["count"] = {"kind": "compile_time", "value": 4}
    tail["predication"] = {"mode": "tail_box", "tail_box_width": 128}
    cp2 = L.loop_guard_contract(tail, allow_pending=True)
    assert any("predication:tail_box" in x for x in cp2["expected"]["blockers"])


def test_fail_closed_gate_offline():
    p = L.parse_loop(base())
    assert L.TMA_LOOP_V1_DEVICE_VERIFIED is False
    assert L.TMA_LOOP_V1_GUARD_REGISTERED is False
    assert L.assert_generation_ready  # callable
    try:
        L.assert_generation_ready(p)
        raise AssertionError("expected E_LOOP_NOT_READY")
    except L.LoopIRError as exc:
        assert exc.code == "E_LOOP_NOT_READY"
        assert "TMA_LOOP_V1_DEVICE_VERIFIED=False" in str(exc)
        assert exc.path == ""
    # 只开一个门闩仍拒绝
    try:
        L.TMA_LOOP_V1_DEVICE_VERIFIED = True
        args = L.loop_plan_args(p)
        assert args["generation_ready"] is False
        assert len(args["blockers"]) == 1
        assert "GUARD_REGISTERED=False" in args["blockers"][0]
        try:
            L.assert_generation_ready(p)
            raise AssertionError("expected E_LOOP_NOT_READY (guard only)")
        except L.LoopIRError as exc:
            assert exc.code == "E_LOOP_NOT_READY"
        L.TMA_LOOP_V1_DEVICE_VERIFIED = False
        L.TMA_LOOP_V1_GUARD_REGISTERED = True
        args = L.loop_plan_args(p)
        assert args["generation_ready"] is False
        assert len(args["blockers"]) == 1
        assert "DEVICE_VERIFIED=False" in args["blockers"][0]
        # 两个都开（仅进程内 monkeypatch 做离线正例）→ ready
        L.TMA_LOOP_V1_DEVICE_VERIFIED = True
        L.TMA_LOOP_V1_GUARD_REGISTERED = True
        assert L.assert_generation_ready(p) is p or True
        args = L.loop_plan_args(p)
        assert args["generation_ready"] is True
        assert args["blockers"] == []
        assert args["device_verified"] is True and args["guard_registered"] is True
        assert L.loop_guard_contract(p)["expected"]["blockers"] == []
        # pending tail_box 即使双门闩打开仍被拒
        tail = base()
        tail["loop"]["count"] = {"kind": "compile_time", "value": 4}
        tail["predication"] = {"mode": "tail_box", "tail_box_width": 128}
        tp = L.parse_loop(tail, allow_pending=True)
        args = L.loop_plan_args(tp)
        assert args["generation_ready"] is False
        assert any("predication:tail_box" in x for x in args["blockers"])
        try:
            L.assert_generation_ready(tp)
            raise AssertionError("expected E_LOOP_NOT_READY (pending)")
        except L.LoopIRError as exc:
            assert exc.code == "E_LOOP_NOT_READY"
            assert "predication:tail_box" in str(exc)
        # sink=per_iter pending 同样拒绝
        sp = copy.deepcopy(tail)
        sp["predication"] = {"mode": "none"}
        sp["sink"] = "per_iter"
        assert L.loop_plan_args(L.parse_loop(sp, allow_pending=True))["generation_ready"] is False
        # 双门闩下非法程序仍报原错误（门闩不绕过 schema）
        bad = base()
        bad["loop"]["count"] = {"kind": "argv_u64", "slot": 8}
        expect_err("E_LOOP_COUNT_SLOT", bad)
    finally:
        L.TMA_LOOP_V1_DEVICE_VERIFIED = False
        L.TMA_LOOP_V1_GUARD_REGISTERED = False


# ---------------------------------------------------------------------------
# 负例矩阵
# ---------------------------------------------------------------------------
def test_neg_schema_template_name():
    expect_err("E_LOOP_SCHEMA", "not json {")
    expect_err("E_LOOP_SCHEMA", [])
    p = base()
    p["extra"] = 1
    expect_err("E_LOOP_SCHEMA", p)
    p = base()
    p["schema"] = "xmnpu-tileir-loop-v2"
    expect_err("E_LOOP_SCHEMA", p)
    expect_err("E_LOOP_TEMPLATE", valid(template="alu_loop_v1"))
    expect_err("E_LOOP_TEMPLATE", valid(template="multi_tma_pass_v1"))
    expect_err("E_LOOP_TEMPLATE", valid(template="counted_loop_v1"))
    p = base()
    p["template"] = "tma_loop_v1"
    p["guard_template"] = "tma_loop_v1"
    assert L.parse_loop(p).template == "tma_loop_v1"
    p["guard_template"] = "other"
    expect_err("E_LOOP_TEMPLATE", p)
    p = base()
    del p["template"]
    expect_err("E_LOOP_TEMPLATE", p)
    expect_err("E_LOOP_NAME", valid(name="bad name"))
    expect_err("E_LOOP_NAME", valid(name="9bad"))
    expect_err("E_LOOP_NAME", valid(name="a" * 65))
    expect_err("E_LOOP_NAME", valid(name=123))
    expect_err("E_LOOP_NOTES", valid(notes=123))
    # 缺少顶层必需字段
    p = base()
    del p["tiling"]
    expect_err("E_LOOP_TILING_FIELD", p)
    p = base()
    del p["loop"]
    expect_err("E_LOOP_LOOP_FIELD", p)
    p = base()
    del p["body"]
    expect_err("E_LOOP_BODY_ORDER", p)


def test_neg_tiling_compute():
    p = base()
    p["tiling"]["extra"] = 1
    expect_err("E_LOOP_TILING_FIELD", p)
    p = base()
    del p["tiling"]["width"]
    expect_err("E_LOOP_TILING_FIELD", p)
    p = base()
    p["tiling"]["box_width"] = 256
    p["tiling"]["box"] = 128
    expect_err("E_LOOP_TILING_FIELD", p)
    p = base()
    del p["tiling"]["box_width"]
    expect_err("E_LOOP_TILING_FIELD", p)
    p = base()
    p["tiling"]["in_dtype"] = "f64"
    expect_err("E_LOOP_DTYPE", p)
    p = base()
    p["tiling"]["rows_per_block"] = 0
    expect_err("E_LOOP_TILING_FIELD", p)
    p = base()
    p["tiling"]["rows_per_block"] = "1"
    expect_err("E_LOOP_TILING_FIELD", p)
    p = base()
    p["tiling"]["box_width"] = 513
    expect_err("E_LOOP_TILING_BOX", p)
    p = base()
    p["tiling"]["width"] = 128
    p["tiling"]["box_width"] = 256
    expect_err("E_LOOP_TILING_BOX", p)
    p = base()
    p["tiling"]["row_stride_bytes"] = 1023
    expect_err("E_LOOP_TILING_STRIDE", p)
    p = base()
    p["tiling"]["row_stride_bytes"] = 512  # < width*4
    expect_err("E_LOOP_TILING_STRIDE", p)
    p = base()
    p["tiling"]["in_dtype"] = "u8"
    p["tiling"]["out_dtype"] = "u8"
    p["tiling"]["row_stride_bytes"] = 262200  # 262200 elems > 65535
    expect_err("E_LOOP_TILING_STRIDE", p)
    p = base()
    del p["tiling"]["in_dtype"]
    p["tiling"]["in_elem"] = 4
    assert L.parse_loop(p).data["tiling"]["in_dtype"] == "f32"
    p = base()
    del p["tiling"]["in_dtype"]
    p["tiling"]["in_elem"] = 1
    expect_err("E_LOOP_TILING_ELEM", p)
    p = base()
    p["tiling"]["in_elem"] = 2  # conflicts with in_dtype f32
    expect_err("E_LOOP_TILING_ELEM", p)
    expect_err("E_LOOP_COMPUTE", valid(compute="fp32"))
    expect_err("E_LOOP_COMPUTE", valid(compute=3))
    # f16 compute with f32 IO 被 TileIR v1 拒绝 → E_LOOP_EXPR
    p = base()
    p["compute"] = "f16"
    expect_err("E_LOOP_EXPR", p)
    # int compute with f32 IO（T 会拒绝）
    p = base()
    p["compute"] = "int"
    expect_err("E_LOOP_EXPR", p)


def test_neg_abi_count():
    expect_err("E_LOOP_ABI", valid(abi="some_other_abi"))
    expect_err("E_LOOP_ABI", valid(abi={"name": "tma_loop_v1_3desc"}))
    expect_err("E_LOOP_ABI", valid(abi=123))
    expect_err("E_LOOP_ABI", valid(abi={"name": "tma_loop_v1_2desc", "extra": 1}))
    # 3 描述符 A/B/C 或 C@6：显式拒绝
    expect_err("E_LOOP_ABI_DESC", valid(desc_slots={"a": 0, "b": 2, "c": 4}))
    expect_err("E_LOOP_ABI_DESC", valid(desc_slots={"a": 0, "c": 2, "b": 4}))
    expect_err("E_LOOP_ABI_SLOT", valid(desc_slots={"a": 0, "c": 6}))
    expect_err("E_LOOP_ABI_SLOT", valid(desc_slots={"a": 0, "c": 4}))
    expect_err("E_LOOP_ABI_SLOT", valid(desc_slots={"a": 2, "c": 0}))
    expect_err("E_LOOP_ABI_DESC", valid(desc_slots={"a": 0}))
    expect_err("E_LOOP_ABI_DESC", valid(desc_slots={"a": 0, "c": 2, "d": 6}))
    expect_err("E_LOOP_ABI_DESC", valid(desc_slots="a,c"))
    p = base()
    p["abi"] = {"name": "tma_loop_v1_2desc", "desc_slots": {"a": 0, "c": 2}}
    p["desc_slots"] = {"a": 0, "c": 4}
    expect_err("E_LOOP_ABI_SLOT", p)
    p = base()
    p["abi"] = {"name": "tma_loop_v1_2desc", "desc_slots": {"a": 0, "c": 2}}
    del p["desc_slots"]
    assert L.parse_loop(p).data["desc_slots"] == {"a": 0, "c": 2}
    # count
    p = base()
    p["loop"]["count"] = {"kind": "argv_u64", "slot": 8}
    expect_err("E_LOOP_COUNT_SLOT", p)
    p = base()
    p["loop"]["count"] = {"kind": "argv_u64", "slot": 0}
    expect_err("E_LOOP_COUNT_SLOT", p)
    p = base()
    p["loop"]["count"] = {"kind": "runtime_whatever"}
    expect_err("E_LOOP_COUNT_KIND", p)
    p = base()
    p["loop"]["count"] = {"kind": "argv_u64", "slot": 4, "value": 4}
    expect_err("E_LOOP_COUNT_KIND", p)
    p = base()
    p["loop"]["count"] = {"kind": "compile_time", "value": 4, "slot": 4}
    expect_err("E_LOOP_COUNT_KIND", p)
    p = base()
    p["loop"]["count"] = {"kind": "compile_time"}
    expect_err("E_LOOP_COUNT_VALUE", p)
    p = base()
    p["loop"]["count"] = {"kind": "compile_time", "value": 0}
    expect_err("E_LOOP_COUNT_VALUE", p)
    p = base()
    p["loop"]["count"] = {"kind": "compile_time", "value": -1}
    expect_err("E_LOOP_COUNT_VALUE", p)
    p = base()
    p["loop"]["count"] = {"kind": "compile_time", "value": 1.5}
    expect_err("E_LOOP_COUNT_VALUE", p)
    p = base()
    p["loop"]["count"] = {"kind": "compile_time", "value": True}
    expect_err("E_LOOP_COUNT_VALUE", p)
    expect_err("E_LOOP_COUNT_KIND", valid(loop={"var": "i", "count": "4"}))
    # loop 字段
    p = base()
    p["loop"]["kind"] = "while"
    expect_err("E_LOOP_LOOP_FIELD", p)
    p = base()
    p["loop"]["start"] = 1
    expect_err("E_LOOP_LOOP_FIELD", p)
    p = base()
    p["loop"]["step"] = 2
    expect_err("E_LOOP_LOOP_FIELD", p)
    p = base()
    p["loop"]["unroll"] = 2
    expect_err("E_LOOP_LOOP_FIELD", p)
    p = base()
    p["loop"]["depth"] = 1
    expect_err("E_LOOP_LOOP_FIELD", p)
    p = base()
    p["loop"]["var"] = "bad-var"
    expect_err("E_LOOP_LOOP_FIELD", p)
    p = base()
    del p["loop"]["var"]
    expect_err("E_LOOP_LOOP_FIELD", p)
    p = base()
    del p["loop"]["count"]
    expect_err("E_LOOP_LOOP_FIELD", p)
    p = base()
    p["loop"]["extra"] = 1
    expect_err("E_LOOP_LOOP_FIELD", p)


def test_neg_advance():
    p = base()
    del p["advance"]
    expect_err("E_LOOP_ADVANCE_MISSING", p)
    for bad in ([], {}, "row_off", [{"var": "row_off"}]):
        p = base()
        p["advance"] = bad
        expect_err("E_LOOP_ADVANCE_MISSING" if bad in ([], {}, "row_off")
                   else "E_LOOP_ADVANCE_FIELD", p)
    p = base()
    p["advance"][0]["extra"] = 1
    expect_err("E_LOOP_ADVANCE_FIELD", p)
    p = base()
    p["advance"][0]["delta_bytes"] = 0
    expect_err("E_LOOP_ADVANCE_FIELD", p)
    p = base()
    p["advance"][0]["delta_bytes"] = -1024
    expect_err("E_LOOP_ADVANCE_FIELD", p)
    p = base()
    p["advance"][0]["delta_bytes"] = True
    expect_err("E_LOOP_ADVANCE_FIELD", p)
    p = base()
    p["advance"][0]["per_iter"] = False
    expect_err("E_LOOP_ADVANCE_PER_ITER", p)
    p = base()
    p["advance"][0]["var"] = "bad var"
    expect_err("E_LOOP_ADVANCE_VAR", p)
    p = base()
    p["advance"].append({"var": "row_off", "delta_bytes": 1024, "per_iter": True})
    expect_err("E_LOOP_ADVANCE_DUP", p)
    # 引用未声明
    for op_idx, field in ((0, "advance"), (2, "advance"), (3, "ref")):
        p = base()
        p["body"][op_idx][field] = "nope"
        expect_err("E_LOOP_ADVANCE_REF", p)


def test_neg_body_order():
    p = base()
    p["body"] = []
    expect_err("E_LOOP_BODY_ORDER", p)
    p = base()
    p["body"] = "x"
    expect_err("E_LOOP_BODY_ORDER", p)
    p = base()
    p["body"] = "missing"  # placeholder replaced
    p = base()
    del p["body"]
    expect_err("E_LOOP_BODY_ORDER", p)
    p = base()
    p["body"][1]["op"] = "exp"
    expect_err("E_LOOP_BODY_OP", p)
    p = base()
    del p["body"][1]["op"]
    expect_err("E_LOOP_BODY_FIELD", p)
    p = base()
    p["body"][0]["extra"] = 1
    expect_err("E_LOOP_BODY_FIELD", p)
    p = base()
    del p["body"][0]["desc"]
    expect_err("E_LOOP_BODY_FIELD", p)
    p = base()
    del p["body"][2]["desc"]
    expect_err("E_LOOP_BODY_FIELD", p)
    p = base()
    p["body"][0]["desc"] = "c"
    expect_err("E_LOOP_ABI_DESC", p)
    p = base()
    p["body"][2]["desc"] = "a"
    expect_err("E_LOOP_ABI_DESC", p)
    p = base()
    p["body"][0]["desc"] = "b"
    expect_err("E_LOOP_ABI_DESC", p)
    p = base()
    del p["body"][1]["expr"]
    expect_err("E_LOOP_BODY_FIELD", p)
    p = base()
    b = p["body"]
    p["body"] = [b[1], b[0], b[2], b[3]]
    expect_err("E_LOOP_BODY_ORDER", p)
    p = base()
    b = p["body"]
    p["body"] = [b[0], b[2], b[1], b[3]]
    expect_err("E_LOOP_BODY_ORDER", p)
    p = base()
    b = p["body"]
    p["body"] = [b[0], b[1], b[2]]
    expect_err("E_LOOP_BODY_ORDER", p)
    p = base()
    b = p["body"]
    p["body"] = [b[0], b[1], b[1], b[2], b[3]]
    expect_err("E_LOOP_BODY_ORDER", p)
    p = base()
    b = p["body"]
    p["body"] = [b[0], b[1], b[2], b[3], dict(b[3])]
    expect_err("E_LOOP_BODY_ORDER", p)
    # advance op 顺序与声明顺序不一致
    p = base()
    p["advance"] = [{"var": "r0", "delta_bytes": 1024, "per_iter": True},
                    {"var": "r1", "delta_bytes": 1024, "per_iter": True}]
    p["body"] = [
        {"op": "tma_load", "desc": "a", "advance": "r0"},
        {"op": "alu", "expr": {"op": "add", "a": {"op": "load", "tensor": "a"},
                                "b": {"op": "const", "value": 1.0}}},
        {"op": "tma_store", "desc": "c", "advance": "r0"},
        {"op": "advance", "ref": "r1"}, {"op": "advance", "ref": "r0"},
    ]
    expect_err("E_LOOP_ADVANCE_ORDER", p)
    # 声明的 advance var 未被任何 tma_load/store 引用
    p = base()
    p["advance"] = [{"var": "r0", "delta_bytes": 1024, "per_iter": True},
                    {"var": "r1", "delta_bytes": 1024, "per_iter": True}]
    p["body"] = [
        {"op": "tma_load", "desc": "a", "advance": "r0"},
        {"op": "alu", "expr": {"op": "add", "a": {"op": "load", "tensor": "a"},
                                "b": {"op": "const", "value": 1.0}}},
        {"op": "tma_store", "desc": "c", "advance": "r0"},
        {"op": "advance", "ref": "r0"}, {"op": "advance", "ref": "r1"},
    ]
    expect_err("E_LOOP_ADVANCE_UNUSED", p)


def test_neg_expr_params():
    def set_expr(e):
        p = base()
        p["body"][1]["expr"] = e
        return p

    expect_err("E_LOOP_EXPR", set_expr("load"))
    expect_err("E_LOOP_EXPR", set_expr({"op": "load", "tensor": "a", "extra": 1}))
    expect_err("E_LOOP_EXPR", set_expr({"op": "exp", "a": {"op": "load", "tensor": "a"}}))
    expect_err("E_LOOP_EXPR", set_expr({"op": "div", "a": {"op": "load", "tensor": "a"},
                                         "b": {"op": "const", "value": 2.0}}))
    expect_err("E_LOOP_EXPR", set_expr({"op": "add", "a": {"op": "load", "tensor": "a"},
                                         "b": {"op": "const", "value": 1e39}}))
    expect_err("E_LOOP_EXPR_NO_INPUT", set_expr({"op": "const", "value": 1.0}))
    expect_err("E_LOOP_EXPR_NO_INPUT", set_expr({"op": "add",
                                                  "a": {"op": "const", "value": 1.0},
                                                  "b": {"op": "const", "value": 2.0}}))
    expect_err("E_LOOP_EXPR_TENSOR", set_expr({"op": "add",
                                                "a": {"op": "load", "tensor": "b"},
                                                "b": {"op": "const", "value": 1.0}}))
    expect_err("E_LOOP_EXPR_ROWPARAM", set_expr({"op": "mul",
                                                  "a": {"op": "load", "tensor": "a"},
                                                  "b": {"op": "rowparam", "index": 0}}))
    expect_err("E_LOOP_EXPR_PARAM", set_expr({"op": "mul",
                                               "a": {"op": "load", "tensor": "a"},
                                               "b": {"op": "param", "slot": 5}}))
    # param 槽 6/7 合法但 params 缺失 → E_LOOP_PARAM_MISSING
    expect_err("E_LOOP_PARAM_MISSING", set_expr(expr_param(6)))
    p = set_expr(expr_param(6))
    p["params"] = {"6": 0.5}
    assert L.parse_loop(p).data["params"] == {"6": 0.5}
    # 参数未使用
    p = base()
    p["params"] = {"6": 0.5}
    expect_err("E_LOOP_PARAM_UNUSED", p)
    # 非法 params 定义
    p = set_expr(expr_param(6))
    for badp in ({"6": True}, {"6": "0.5"}, {"6": float("inf")}, {"6": float("nan")}):
        p2 = copy.deepcopy(p)
        p2["params"] = badp
        expect_err("E_LOOP_PARAM_FIELD", p2)
    p2 = copy.deepcopy(p)
    p2["params"] = {"6": 0.5, "8": 1.0}
    expect_err("E_LOOP_PARAM_FIELD", p2)
    p2 = copy.deepcopy(p)
    p2["params"] = [1.0]
    expect_err("E_LOOP_PARAM_FIELD", p2)
    p2 = copy.deepcopy(p)
    p2["params"] = {"6": 0.5}
    p2["p6"] = 1.5
    expect_err("E_LOOP_PARAM_FIELD", p2)
    p2 = base()
    p2["p7"] = 1.0
    expect_err("E_LOOP_PARAM_UNUSED", p2)
    # int compute 禁 params / abs（TileIR v1 规则）
    p3 = base()
    p3["tiling"]["in_dtype"] = "u8"
    p3["tiling"]["out_dtype"] = "u8"
    p3["compute"] = "int"
    p3["params"] = {"6": 0.5}
    p3["body"][1]["expr"] = {"op": "mul", "a": {"op": "load", "tensor": "a"},
                              "b": {"op": "param", "slot": 6}}
    expect_err("E_LOOP_EXPR", p3)
    # f16 compute 禁 params（in/out f16）
    p4 = base()
    p4["tiling"]["in_dtype"] = "f16"
    p4["tiling"]["out_dtype"] = "f16"
    p4["compute"] = "f16"
    p4["params"] = {"6": 0.5}
    p4["body"][1]["expr"] = {"op": "mul", "a": {"op": "load", "tensor": "a"},
                              "b": {"op": "param", "slot": 6}}
    expect_err("E_LOOP_EXPR", p4)


def test_neg_predication():
    p = base()
    p["predication"] = {"mode": "mask"}
    expect_err("E_LOOP_PRED_UNSUPPORTED", p)
    p = base()
    p["predication"] = "mask"
    expect_err("E_LOOP_PRED_UNSUPPORTED", p)
    p = base()
    p["predication"] = {"mode": "weird"}
    expect_err("E_LOOP_PRED", p)
    p = base()
    p["predication"] = {"mode": "none", "extra": 1}
    expect_err("E_LOOP_PRED", p)
    p = base()
    p["predication"] = {"mode": "external_nodes", "extra": 1}
    expect_err("E_LOOP_PRED", p)
    p = base()
    p["predication"] = {}
    expect_err("E_LOOP_PRED", p)
    p = base()
    p["predication"] = 3
    expect_err("E_LOOP_PRED", p)
    # tail_box 未 allow_pending → E_LOOP_PENDING
    p = base()
    p["loop"]["count"] = {"kind": "compile_time", "value": 4}
    p["predication"] = {"mode": "tail_box", "tail_box_width": 128, "iteration": "last"}
    expect_err("E_LOOP_PENDING", p)
    # allow_pending 后 runtime count 仍拒绝
    p2 = copy.deepcopy(p)
    p2["loop"]["count"] = {"kind": "argv_u64", "slot": 4}
    expect_err("E_LOOP_PRED_COUNT", p2, allow_pending=True)
    # tail width 缺/越界/等于 box
    p3 = copy.deepcopy(p)
    del p3["predication"]["tail_box_width"]
    expect_err("E_LOOP_PRED_TAIL", p3, allow_pending=True)
    p4 = copy.deepcopy(p)
    p4["predication"]["tail_box_width"] = 0
    expect_err("E_LOOP_PRED_TAIL", p4, allow_pending=True)
    p5 = copy.deepcopy(p)
    p5["predication"]["tail_box_width"] = 512
    expect_err("E_LOOP_PRED_TAIL", p5, allow_pending=True)
    p6 = copy.deepcopy(p)
    p6["predication"]["tail_box_width"] = 600
    expect_err("E_LOOP_PRED_TAIL", p6, allow_pending=True)
    p7 = copy.deepcopy(p)
    p7["predication"]["iteration"] = "first"
    expect_err("E_LOOP_PRED_TAIL", p7, allow_pending=True)
    p8 = copy.deepcopy(p)
    p8["predication"]["extra"] = 1
    expect_err("E_LOOP_PRED", p8, allow_pending=True)
    # 合法 pending 解析
    p9 = copy.deepcopy(p)
    del p9["predication"]["iteration"]
    prog = L.parse_loop(p9, allow_pending=True)
    assert prog.pending == ("predication:tail_box",)
    assert prog.data["predication"] == {"mode": "tail_box", "tail_box_width": 128,
                                         "iteration": "last"}
    assert L.loop_plan_args(prog)["generation_ready"] is False
    assert prog.generation_blockers()
    # 解析输出（含 tail_box）在 allow_pending=True 下 round-trip
    assert L.parse_loop(prog.to_json(), allow_pending=True).to_dict() == prog.to_dict()


def test_neg_sync_sink():
    def set_sync(s):
        p = base()
        p["sync"] = s
        return p

    expect_err("E_LOOP_SYNC", set_sync("x"))
    expect_err("E_LOOP_SYNC", set_sync({"extra": []}))
    expect_err("E_LOOP_SYNC", set_sync({"prologue": ["sync7"]}))
    expect_err("E_LOOP_SYNC", set_sync({"prologue": ["sync"]}))
    expect_err("E_LOOP_SYNC", set_sync({"prologue": ["load_wait"]}))
    expect_err("E_LOOP_SYNC", set_sync({"per_iter": ["load_wait"]}))
    expect_err("E_LOOP_SYNC", set_sync({"per_iter": ["sync", "load_wait"]}))
    expect_err("E_LOOP_SYNC_UNVERIFIED",
               set_sync({"per_iter": ["load_wait", "sync7", "sync3"]}))
    expect_err("E_LOOP_SYNC_UNVERIFIED",
               set_sync({"per_iter": ["load_wait", "sync", "sync7_sync3"]}))
    expect_err("E_LOOP_SYNC", set_sync({"epilogue": []}))
    expect_err("E_LOOP_SYNC", set_sync({"epilogue": ["sync7"]}))
    expect_err("E_LOOP_SYNC", set_sync({"epilogue": ["sync3", "sync7"]}))
    expect_err("E_LOOP_SYNC", set_sync({"epilogue": ["sync"]}))
    expect_err("E_LOOP_SYNC_TOKEN", set_sync({"epilogue": ["bogus"]}))
    expect_err("E_LOOP_SYNC", set_sync({"per_iter": "load_wait,sync"}))
    expect_err("E_LOOP_SYNC_TOKEN", set_sync({"epilogue": [123]}))
    p = set_sync({"prologue": [], "per_iter": ["load_wait", "sync"],
                  "epilogue": ["sync7", "sync3"]})
    assert L.parse_loop(p).data["sync"]["epilogue"] == ["sync7_sync3"]
    # sink
    p = base()
    p["sink"] = "bad"
    expect_err("E_LOOP_SINK", p)
    p = base()
    p["sink"] = "per_iter"
    expect_err("E_LOOP_PENDING", p)
    prog = L.parse_loop(p, allow_pending=True)
    assert prog.pending == ("sink:per_iter",)
    assert prog.data["sink"] == "per_iter"
    assert L.loop_plan_args(prog)["generation_ready"] is False
    assert any("sink:per_iter" in x for x in prog.generation_blockers())
    # 同时 pending tail_box + sink per_iter
    p2 = base()
    p2["loop"]["count"] = {"kind": "compile_time", "value": 4}
    p2["predication"] = {"mode": "tail_box", "tail_box_width": 128}
    p2["sink"] = "per_iter"
    prog2 = L.parse_loop(p2, allow_pending=True)
    assert prog2.pending == ("predication:tail_box", "sink:per_iter")


def test_cli():
    script = os.path.join(WS, "tools", "xmnpu_tileir_loop.py")
    r = subprocess.run([sys.executable, script, "--example"],
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out["kernel_key"].startswith("loop:tma_loop_v1:")
    assert out["plan_args"]["generation_ready"] is False
    assert out["program"]["template"] == "tma_loop_v1"
    r = subprocess.run([sys.executable, script, "--guard-contract"],
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    c = json.loads(r.stdout)
    assert c["template"] == "tma_loop_v1" and c["device_verified"] is False
    # 非法 JSON 文件 → rc=2 且输出诊断 JSON
    bad = base()
    bad["loop"]["count"] = {"kind": "argv_u64", "slot": 8}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False,
                                     encoding="utf-8") as fh:
        json.dump(bad, fh)
        tmp = fh.name
    try:
        r = subprocess.run([sys.executable, script, "--validate", tmp],
                           capture_output=True, text=True, timeout=30)
        assert r.returncode == 2, (r.returncode, r.stdout, r.stderr)
        rep = json.loads(r.stdout)
        assert rep["ok"] is False
        assert rep["diagnostics"][0]["code"] == "E_LOOP_COUNT_SLOT"
    finally:
        os.unlink(tmp)


def main():
    print("xmnpu_tileir_loop tests (offline, no device/ELF/GC regen)")
    check("positive parse/canonical/key", test_positive)
    check("round-trip variants", test_roundtrip_after_parse)
    check("aliases & normalization", test_aliases_and_normalization)
    check("kernel key invariants", test_kernel_key_invariants)
    check("plan args & guard contract", test_plan_args_and_guard_contract)
    check("fail-closed gate (offline monkeypatch)", test_fail_closed_gate_offline)
    check("neg schema/template/name", test_neg_schema_template_name)
    check("neg tiling/compute", test_neg_tiling_compute)
    check("neg abi/count/loop", test_neg_abi_count)
    check("neg advance", test_neg_advance)
    check("neg body/order", test_neg_body_order)
    check("neg expr/params", test_neg_expr_params)
    check("neg predication", test_neg_predication)
    check("neg sync/sink", test_neg_sync_sink)
    check("cli smoke", test_cli)
    passed = sum(1 for _, ok in STEPS if ok)
    print("\n%d/%d PASS" % (passed, len(STEPS)))
    if FAILS:
        print("FAILURES:")
        for name, exc in FAILS:
            print("  - %s: %s: %s" % (name, type(exc).__name__, exc))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
