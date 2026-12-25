#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local tests for xmnpu_memplan.py (P3 liveness-driven memory planning).

Run with:
    tools/mlvenv/bin/python tools/test_xmnpu_memplan.py
    tools/mlvenv/bin/python tools/test_xmnpu_memplan.py --only arena -v

纯主机测试：不触设备、不联网。编译/e2e 用例只在 host 端 compile + local
interpret + guard/preflight/staging 校验（mode="local"，绝不调用 adb/device）。
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import xmnpu_memplan as MP  # noqa: E402

MODELS = ROOT / "models" / "prepared"


# ---------------------------------------------------------------------------
# synthetic comp builders
# ---------------------------------------------------------------------------

def _node_line(nid: str, *refs: str, elf: Optional[str] = None, kernel: Optional[str] = None,
               bufs: Optional[Dict[str, Dict[str, Any]]] = None,
               out: Optional[str] = None) -> str:
    """Build a synthetic node line.

    Without ``bufs``/``out`` this is the legacy toy kernel (``k_<nid>`` with
    ``ptr`` args: unknown geometry, so the write-coverage proof reads full
    views and writes nothing).  With ``bufs`` and ``out`` it emits a
    ``DemoAddKernel`` node with exact full-tensor TMA descriptors: the first
    two non-output refs are read (gid 0/1) and ``out`` is written (gid 2).
    """
    if bufs is None or out is None:
        e = elf or ("%s.elf" % nid)
        k = kernel or ("k_%s" % nid)
        toks = ["node", nid, e, k] + ["arg=ptr:%s:0" % r for r in refs]
        return " ".join(toks)
    ins = [r for r in refs if r != out]

    def desc(name: str, gid: int) -> str:
        n = int(bufs[name]["size"])
        return "arg=tma:%s:1:%d:%d,1,1:%d,1,1,1:%d,1,1,1" % (name, gid, n, n, n)

    a = ins[0] if ins else out
    b = ins[1] if len(ins) > 1 else a
    e = elf or ("%s.elf" % nid)
    k = kernel or "DemoAddKernel"
    args = [desc(a, 0), desc(b, 1), desc(out, 2),
            "arg=u32:0", "arg=u32:0", "arg=u32:0"]
    return " ".join(["node", nid, e, k] + args)


def _make_comp(lines: Sequence[str], bufs: Dict[str, Dict[str, Any]],
               nodes: Sequence[Dict[str, Any]], *,
               outputs: Optional[Sequence[str]] = None,
               aliases: Optional[Sequence[tuple]] = None,
               io_layout: Optional[dict] = None) -> Dict[str, Any]:
    comp: Dict[str, Any] = {
        "plan": "\n".join(lines) + "\n",
        "bufs": {k: dict(v) for k, v in bufs.items()},
        "nodes": [dict(n) for n in nodes],
        "outputs": list(outputs or []),
    }
    if aliases is not None:
        comp["aliases"] = list(aliases)
    if io_layout is not None:
        comp["io_layout"] = io_layout
    return comp


def _hex_init(data: bytes) -> str:
    return "hex:" + data.hex()


def _expect_error(code: str, fn: Callable[[], Any]) -> Exception:
    try:
        fn()
    except Exception as exc:  # noqa: BLE001
        got = getattr(exc, "code", None)
        assert got == code, "expected %s, got %s: %s" % (code, got, exc)
        return exc
    raise AssertionError("expected %s, but no exception was raised" % code)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# tests: plan parser / liveness / classification
# ---------------------------------------------------------------------------

def test_parse_plan_text() -> None:
    plan = (
        "# header comment\n"
        "buf a 16 in\n"
        "buf b 32 zero\n"
        "subbuf s b 0 16\n"
        "node n0 e0.elf k0 arg=ptr:a:0 arg=va5:x:b:8 arg=tma:s:0:0\n"
        "node n1 e1.elf k1 arg=ptr:s:0\n"
        "edge n0 n1\n"
    )
    p = MP.parse_plan_text(plan)
    assert p.header_lines == ["# header comment"], p.header_lines
    assert p.buf_order == ["a", "b"]
    assert p.bufs["a"]["size"] == 16 and p.bufs["a"]["init"] == "in"
    assert p.bufs["b"]["size"] == 32 and p.bufs["b"]["init"] == "zero"
    assert list(p.subs) == ["s"]
    assert p.subs["s"]["parent"] == "b" and p.subs["s"]["off"] == 0 and p.subs["s"]["size"] == 16
    assert [n["id"] for n in p.nodes] == ["n0", "n1"]
    assert p.nodes[0]["elf"] == "e0.elf" and p.nodes[0]["kernel"] == "k0"
    assert p.nodes[0]["refs"] == ["a", "b", "s"], p.nodes[0]["refs"]
    assert p.nodes[1]["refs"] == ["s"]
    assert p.edges == [("n0", "n1")]
    assert p.line_count == 7
    # parse is pure / deterministic
    assert [ln for ln in MP.parse_plan_text(plan).original_lines] == plan.splitlines()


def test_parse_plan_errors() -> None:
    _expect_error("E_MEM_PLAN", lambda: MP.parse_plan_text(123))  # type: ignore[arg-type]
    bad = [
        "buf a 16\n",                      # missing init
        "buf a xx in\n",                   # bad size
        "buf a -1 in\n",                   # negative size
        "buf a 16 in\nbuf a 32 zero\n",    # duplicate
        "subbuf s p\n",                    # missing offset
        "subbuf s p x\n",                  # bad offset
        "subbuf s p 0 8\nbuf s 8 zero\n",  # duplicate name
        "node n0 e0\n",                    # missing kernel
        "edge n0\n",                       # missing target
    ]
    for text in bad:
        _expect_error("E_MEM_PARSE", lambda t=text: MP.parse_plan_text(t))


def _liveness_comp() -> Dict[str, Any]:
    c0 = (b"\x11" * 64)
    bufs = {
        "in0": {"size": 64, "init": "in"},
        "c0": {"size": 64, "init": _hex_init(c0)},
        "z0": {"size": 32, "init": "zero"},
        "z1": {"size": 64, "init": "zero"},
        "zw": {"size": 32, "init": "zero"},
        "t0": {"size": 128, "init": "out"},
        "out0": {"size": 64, "init": "out"},
    }
    lines = [
        "buf in0 64 in",
        "buf c0 64 in",
        "buf z0 32 zero",
        "buf z1 64 zero",
        "buf zw 32 zero",
        "buf t0 128 out",
        "buf out0 64 out",
        _node_line("n0", "in0", "c0", "z0", "t0", bufs=bufs, out="t0"),
        _node_line("n1", "t0", "z1", "out0", bufs=bufs, out="out0"),
        _node_line("n2", "out0", "zw", bufs=bufs, out="zw"),
    ]
    nodes = [
        {"id": "n0", "out": "t0"},
        {"id": "n1", "out": "out0"},
        {"id": "n2", "out": "zw"},
    ]
    return _make_comp(lines, bufs, nodes, outputs=["out0"])


def test_liveness_classification() -> None:
    comp = _liveness_comp()
    before = copy.deepcopy(comp)
    live = MP.analyze_liveness(comp)
    assert comp == before, "analyze_liveness must be pure"
    assert set(live) == {"in0", "c0", "z0", "z1", "zw", "t0", "out0"}
    # JSON-safe
    json.dumps(live)
    li = live["in0"]
    assert li["kind"] == MP.KIND_INPUT and li["pinned"] and "model_input" in li["pin_reasons"]
    lc = live["c0"]
    assert lc["kind"] == MP.KIND_CONST and not lc["pinned"]
    assert lc["all_zero"] is False and lc["comp_init"] == "hex"
    assert lc["content_sha256"] == hashlib.sha256(b"\x11" * 64).hexdigest()
    lz0 = live["z0"]
    assert lz0["kind"] == MP.KIND_ZERO and not lz0["pinned"] and lz0["written"] is False
    lz1 = live["z1"]
    assert lz1["kind"] == MP.KIND_ZERO and not lz1["pinned"]
    lzw = live["zw"]
    assert lzw["kind"] == MP.KIND_ZERO and lzw["pinned"] and "zero_written" in lzw["pin_reasons"]
    assert lzw["producer"] == {"node": 2, "id": "n2"}
    lt = live["t0"]
    assert lt["kind"] == MP.KIND_TEMP and not lt["pinned"]
    assert lt["producer"] == {"node": 0, "id": "n0"}
    assert lt["reads"] == [1] and lt["first"] == 0 and lt["last"] == 1
    lo = live["out0"]
    assert lo["kind"] == MP.KIND_TEMP and lo["pinned"] and "graph_output" in lo["pin_reasons"]
    assert lo["producer"] == {"node": 1, "id": "n1"}
    assert lo["reads"] == [2] and lo["first"] == 1 and lo["last"] == 2


# ---------------------------------------------------------------------------
# tests: read-only / zero sharing
# ---------------------------------------------------------------------------

def _sharing_comp(align: int = 64) -> Dict[str, Any]:
    bufs = {
        "in0": {"size": 64, "init": "in"},
        "cA": {"size": 128, "init": _hex_init(b"\xaa" * 128)},
        "cB": {"size": 128, "init": _hex_init(b"\xaa" * 128)},
        "cC": {"size": 128, "init": _hex_init(b"\xbb" * 128)},
        "cZ": {"size": 128, "init": _hex_init(b"\x00" * 128)},
        "z0": {"size": 64, "init": "zero"},
        "z1": {"size": 64, "init": "zero"},
        "t0": {"size": 256, "init": "out"},
        "out0": {"size": 64, "init": "out"},
    }
    lines = [
        "buf in0 64 in",
        "buf cA 128 in",
        "buf cB 128 in",
        "buf cC 128 in",
        "buf cZ 128 in",
        "buf z0 64 zero",
        "buf z1 64 zero",
        "buf t0 256 out",
        "buf out0 64 out",
        _node_line("n0", "in0", "cA", "cB", "cZ", "z0", "t0", bufs=bufs, out="t0"),
        _node_line("n1", "t0", "cC", "z1", "out0", bufs=bufs, out="out0"),
    ]
    nodes = [{"id": "n0", "out": "t0"}, {"id": "n1", "out": "out0"}]
    return _make_comp(lines, bufs, nodes, outputs=["out0"])


def test_readonly_and_zero_sharing() -> None:
    comp = _sharing_comp()
    before = copy.deepcopy(comp)
    res = MP.plan_memory(comp, align=64, apply=False)
    assert comp == before, "apply=False must not mutate comp"
    assert "memplan" not in comp
    assert not res.applied and res.plan_text != comp["plan"]
    st = res.stats
    assert st["readonly"]["groups"] == 1
    assert st["readonly"]["aliases"] == 1
    assert st["readonly"]["saved_bytes"] == 128
    assert st["readonly"]["canonical"] == ["cA"]
    assert st["zero"]["shared"] == 3  # cZ + z0 + z1
    assert st["zero"]["size"] == 128
    assert st["zero"]["orig_bytes"] == 128 + 64 + 64
    assert st["zero"]["saved_bytes"] == 128
    assert st["arena"]["bufs"] == 1 and st["arena"]["size"] == 256
    assert st["buf_lines_before"] == 9
    assert st["buf_lines_after"] == 6
    assert st["saved_bytes"] == st["buf_bytes_before"] - st["buf_bytes_after"] == 256
    assert st["buf_bytes_after"] == st["kept_bytes"] + st["zero"]["size"] + st["arena"]["size"]
    assert res.plan_changed

    new = MP.parse_plan_text(res.plan_text)
    assert set(new.bufs) == {"in0", "cA", "cC", "out0", "__zero0", "__arena0"}
    assert "cA" in new.bufs and "cB" not in new.bufs
    assert new.subs["cB"]["parent"] == "cA" and new.subs["cB"]["off"] == 0
    assert new.subs["cB"]["size"] == 128
    assert new.subs["cZ"]["parent"] == "__zero0" and new.subs["cZ"]["off"] == 0
    assert new.subs["z0"]["parent"] == "__zero0" and new.subs["z0"]["size"] == 64
    assert new.subs["z1"]["parent"] == "__zero0"
    assert new.subs["t0"]["parent"] == "__arena0" and new.subs["t0"]["off"] == 0
    assert new.subs["t0"]["size"] == 256
    old = MP.parse_plan_text(comp["plan"])
    assert [n["line"] for n in new.nodes] == [n["line"] for n in old.nodes]
    # Proven t0 gets its access-order edge (n0 writes, n1 reads).
    assert new.edges == [("n0", "n1")] and old.edges == []
    assert "__zero0" not in new.subs and "__arena0" not in new.subs

    # apply=True sets memplan metadata and only rewrites plan; logical dicts intact.
    comp2 = _sharing_comp()
    bufs_before = copy.deepcopy(comp2["bufs"])
    nodes_before = copy.deepcopy(comp2["nodes"])
    res2 = MP.plan_memory(comp2, align=64, apply=True)
    assert res2.applied and comp2["plan"] == res2.plan_text
    assert comp2["bufs"] == bufs_before and comp2["nodes"] == nodes_before
    assert comp2["memplan"]["stats"] == res2.stats
    assert comp2["memplan"]["applied"] is True
    json.dumps(comp2["memplan"])
    assert res2.stats["plan_sha256_after"] == _sha(res2.plan_text)
    assert res2.stats["plan_sha256_before"] == _sha(before["plan"])


def test_written_all_zero_const_pinned_not_shared() -> None:
    bufs = {
        "in0": {"size": 64, "init": "in"},
        "cZ": {"size": 128, "init": _hex_init(b"\x00" * 128)},
        "z0": {"size": 64, "init": "zero"},
        "z1": {"size": 64, "init": "zero"},
        "out0": {"size": 64, "init": "out"},
    }
    lines = [
        "buf in0 64 in",
        "buf cZ 128 in",
        "buf z0 64 zero",
        "buf z1 64 zero",
        "buf out0 64 out",
        _node_line("n0", "in0", "z0"),
        _node_line("n1", "cZ", "z1"),
    ]
    nodes = [{"id": "n0", "out": "cZ"}, {"id": "n1", "out": "out0"}]
    comp = _make_comp(lines, bufs, nodes, outputs=["out0"])
    live = MP.analyze_liveness(comp)
    assert live["cZ"]["kind"] == MP.KIND_CONST
    assert live["cZ"]["written"] is True
    assert live["cZ"]["pinned"] and "written_const" in live["cZ"]["pin_reasons"]
    res = MP.plan_memory(comp, align=64, apply=False)
    new = MP.parse_plan_text(res.plan_text)
    assert "cZ" in new.bufs, "written all-zero const must stay top-level"
    assert new.bufs["cZ"]["init"] == "in"
    assert not any(s.get("parent") == "__zero0" and s.get("name") == "cZ"
                   for s in new.subs.values())
    # Read-only zeros still share the zero pool.
    assert res.stats["zero"]["shared"] == 2
    assert res.stats["zero"]["size"] == 64


def test_zero_single_buffer_not_shared() -> None:
    bufs = {
        "in0": {"size": 64, "init": "in"},
        "z0": {"size": 64, "init": "zero"},
        "t0": {"size": 64, "init": "out"},
        "out0": {"size": 64, "init": "out"},
    }
    lines = [
        "buf in0 64 in",
        "buf z0 64 zero",
        "buf t0 64 out",
        "buf out0 64 out",
        _node_line("n0", "in0", "z0", "t0", bufs=bufs, out="t0"),
        _node_line("n1", "t0", "out0", bufs=bufs, out="out0"),
    ]
    comp = _make_comp(lines, bufs, [{"id": "n0", "out": "t0"}, {"id": "n1", "out": "out0"}],
                      outputs=["out0"])
    res = MP.plan_memory(comp, align=64, apply=False)
    assert res.stats["zero"]["shared"] == 0
    assert res.stats["zero"]["parent"] is None
    new = MP.parse_plan_text(res.plan_text)
    assert "z0" in new.bufs and "z0" not in new.subs
    assert "__zero0" not in new.bufs
    assert "t0" in new.subs and new.subs["t0"]["parent"] == "__arena0"


def test_readonly_disabled_and_zero_disabled() -> None:
    comp = _sharing_comp()
    res = MP.plan_memory(comp, align=64, apply=False,
                         share_readonly=False, zero_dedup=False)
    st = res.stats
    assert st["readonly"]["groups"] == 0 and st["readonly"]["aliases"] == 0
    assert st["zero"]["shared"] == 0 and st["zero"]["parent"] is None
    assert st["pinned_by_reason"].get("readonly_disabled", {}).get("count", 0) >= 4
    assert st["pinned_by_reason"].get("zero_disabled", {}).get("count", 0) >= 2
    new = MP.parse_plan_text(res.plan_text)
    for n in ("cA", "cB", "cC", "cZ", "z0", "z1"):
        assert n in new.bufs and n not in new.subs
    # arena still works
    assert "t0" in new.subs and new.subs["t0"]["parent"] == "__arena0"


# ---------------------------------------------------------------------------
# tests: arena packing / reuse / edges
# ---------------------------------------------------------------------------

def _arena_comp(extra_edges: Sequence[str] = ()) -> Dict[str, Any]:
    bufs = {
        "in0": {"size": 64, "init": "in"},
        "c0": {"size": 64, "init": _hex_init(b"\x01" * 64)},
        "t0": {"size": 128, "init": "out"},
        "t1": {"size": 64, "init": "out"},
        "t2": {"size": 128, "init": "out"},
        "out0": {"size": 64, "init": "out"},
    }
    lines = [
        "buf in0 64 in",
        "buf c0 64 in",
        "buf t0 128 out",
        "buf t1 64 out",
        "buf t2 128 out",
        "buf out0 64 out",
        _node_line("n0", "in0", "c0", "t0", bufs=bufs, out="t0"),
        _node_line("n1", "t0", "t1", bufs=bufs, out="t1"),
        _node_line("n2", "t1", "t2", bufs=bufs, out="t2"),
        _node_line("n3", "t2", "out0", bufs=bufs, out="out0"),
    ] + list(extra_edges)
    nodes = [
        {"id": "n0", "out": "t0"},
        {"id": "n1", "out": "t1"},
        {"id": "n2", "out": "t2"},
        {"id": "n3", "out": "out0"},
    ]
    return _make_comp(lines, bufs, nodes, outputs=["out0"])


def test_arena_reuse_and_strong_edges() -> None:
    comp = _arena_comp(extra_edges=["edge n1 n2"])
    res = MP.plan_memory(comp, align=64, apply=False, include_liveness=True)
    st = res.stats
    a = st["arena"]
    assert a["bufs"] == 3 and a["size"] == 192 and a["strong_edges"] is True
    assert a["saved_bytes"] == 128
    assert st["node_lines"] == 4
    assert st["edge_lines_before"] == 1 and st["edge_lines_after"] == 4
    assert st["reuse_edges_added"] == 1
    assert st["order_edges_added"] == 2
    assign = a["assignments"]
    assert assign["t0"]["off"] == 0 and assign["t1"]["off"] == 128
    assert assign["t2"]["off"] == 0 and assign["t2"]["reused"] is True
    assert assign["t0"]["reused"] is False
    assert assign["t2"]["prev"] == ["t0"]
    # t0 live [0,1], t1 live [1,2], t2 live [2,3]: t0/t2 disjoint, t1 conflicts.
    assert assign["t0"]["last"] < assign["t2"]["first"]
    assert not (assign["t0"]["last"] < assign["t2"]["first"] and assign["t2"]["off"] == assign["t0"]["off"]) is False
    assert assign["t2"]["off"] != assign["t1"]["off"]
    assert assign["t1"]["off"] != assign["t0"]["off"]
    assert res.liveness is not None
    assert res.liveness["t2"]["arena"]["off"] == 0
    assert res.liveness["out0"]["pinned"] is True
    new = MP.parse_plan_text(res.plan_text)
    assert new.edges == [("n1", "n2"), ("n0", "n2"),
                         ("n0", "n1"), ("n2", "n3")], new.edges
    assert "edge n0 n2" in res.plan_text.splitlines()
    assert new.subs["t2"]["parent"] == "__arena0" and new.subs["t2"]["off"] == 0
    assert new.subs["t2"]["size"] == 128
    assert "out0" in new.bufs and "out0" not in new.subs
    assert "in0" in new.bufs and "c0" in new.bufs
    # exact top-level lines: in0, c0, out0, __arena0 = 4.  (kept 3 + arena parent)
    assert st["buf_lines_after"] == 4, st["buf_lines_after"]


def test_arena_alignment_4096() -> None:
    comp = _arena_comp()
    res = MP.plan_memory(comp, align=4096, apply=False, include_liveness=True)
    a = res.stats["arena"]
    assert a["size"] == 8192, a["size"]
    assign = a["assignments"]
    for nm in ("t0", "t1", "t2"):
        assert assign[nm]["off"] % 4096 == 0, (nm, assign[nm])
    assert assign["t0"]["off"] == 0 and assign["t2"]["off"] == 0
    assert assign["t1"]["off"] == 4096
    assert res.stats["align"] == 4096
    new = MP.parse_plan_text(res.plan_text)
    assert new.subs["t1"]["off"] == 4096


def test_arena_no_strong_edges() -> None:
    comp = _arena_comp(extra_edges=["edge n1 n2"])
    res = MP.plan_memory(comp, align=64, strong_edges=False, apply=False)
    assert res.stats["arena"]["reuse_edges"] == 0
    assert res.stats["reuse_edges_added"] == 0
    assert res.stats["edge_lines_after"] == 3
    assert res.stats["arena"]["strong_edges"] is False
    new = MP.parse_plan_text(res.plan_text)
    assert new.edges == [("n1", "n2"), ("n0", "n1"), ("n2", "n3")]
    # packing still reuses
    assert new.subs["t2"]["off"] == 0


def test_arena_no_share_and_explicit_pin() -> None:
    comp = _arena_comp()
    res = MP.plan_memory(comp, align=64, apply=False, share_arena=False)
    assert res.stats["arena"]["bufs"] == 0 and res.stats["arena"]["parent"] is None
    # t0/t1/t2 (and graph output out0) are pinned; arena_disabled is attached
    # before graph_output so the count can exceed the number of temp buffers.
    assert res.stats["pinned_by_reason"].get("arena_disabled", {}).get("count", 0) >= 3
    # analyze_liveness is option-free; arena_disabled lives only in plan_memory.
    # (t0/t1/t2 still end up top-level because share_arena=False pins them there.)
    new = MP.parse_plan_text(res.plan_text)
    assert "t0" in new.bufs and "t1" in new.bufs and "t2" in new.bufs
    assert "__arena0" not in new.bufs

    comp2 = _arena_comp()
    res2 = MP.plan_memory(comp2, align=64, apply=False, pin_names=["t0"])
    assert res2.stats["arena"]["bufs"] == 2
    assert res2.stats["pinned_by_reason"].get("explicit_pin", {}).get("count", 0) == 1
    new2 = MP.parse_plan_text(res2.plan_text)
    assert "t0" in new2.bufs and "t0" not in new2.subs
    assert new2.subs["t1"]["parent"] == "__arena0" and new2.subs["t2"]["parent"] == "__arena0"


def test_pin_existing_subbuf_parent() -> None:
    bufs = {
        "in0": {"size": 64, "init": "in"},
        "p0": {"size": 256, "init": "out"},
        "s0": {"size": 64, "init": "out"},
        "out0": {"size": 64, "init": "out"},
    }
    lines = [
        "buf in0 64 in",
        "buf p0 256 out",
        "subbuf s0 p0 0 64",
        "buf out0 64 out",
        _node_line("n0", "in0", "s0"),
        _node_line("n1", "s0", "out0"),
    ]
    comp = _make_comp(lines, bufs, [{"id": "n0", "out": "s0"}, {"id": "n1", "out": "out0"}],
                      outputs=["out0"])
    res = MP.plan_memory(comp, align=64, apply=False)
    st = res.stats
    assert st["existing_alias_parents"] == ["p0"]
    assert st["arena"]["bufs"] == 0 and st["arena"]["parent"] is None
    assert "existing_subbuf_parent" in st["pinned_by_reason"]
    assert st["buf_lines_after"] == st["buf_lines_before"]
    new = MP.parse_plan_text(res.plan_text)
    assert new.sub_lines[0] == "subbuf s0 p0 0 64"
    assert "p0" in new.bufs and "s0" not in new.bufs and "s0" in new.subs
    assert new.nodes[0]["refs"] == ["in0", "s0"]


def test_read_before_write_and_no_producer_pinned() -> None:
    bufs = {
        "in0": {"size": 64, "init": "in"},
        "t0": {"size": 64, "init": "out"},
        "t1": {"size": 64, "init": "out"},
        "out0": {"size": 64, "init": "out"},
    }
    lines = [
        "buf in0 64 in",
        "buf t0 64 out",
        "buf t1 64 out",
        "buf out0 64 out",
        _node_line("n0", "t0", "in0"),
        _node_line("n1", "t1", "t0", "out0"),
    ]
    comp = _make_comp(lines, bufs, [{"id": "n0"}, {"id": "n1", "out": "t0"}], outputs=["out0"])
    res = MP.plan_memory(comp, align=64, apply=False)
    st = res.stats
    assert any(w.startswith("W_MEM_READ_BEFORE_WRITE") for w in res.warnings), res.warnings
    assert any(w.startswith("W_MEM_NO_PRODUCER") for w in res.warnings), res.warnings
    assert st["arena"]["bufs"] == 0 and "__arena0" not in res.plan_text
    pins = st["pinned_by_reason"]
    assert "read_before_write" in pins and "no_producer" in pins
    new = MP.parse_plan_text(res.plan_text)
    assert "t0" in new.bufs and "t1" in new.bufs and "out0" in new.bufs
    assert new.subs == {}


def test_multi_producer_pinned() -> None:
    bufs = {
        "in0": {"size": 64, "init": "in"},
        "t0": {"size": 64, "init": "out"},
        "out0": {"size": 64, "init": "out"},
    }
    lines = [
        "buf in0 64 in",
        "buf t0 64 out",
        "buf out0 64 out",
        _node_line("n0", "in0", "t0"),
        _node_line("n1", "in0", "t0"),
        _node_line("n2", "t0", "out0"),
    ]
    comp = _make_comp(lines, bufs,
                      [{"id": "n0", "out": "t0"}, {"id": "n1", "out": "t0"},
                       {"id": "n2", "out": "out0"}], outputs=["out0"])
    res = MP.plan_memory(comp, align=64, apply=False)
    assert any(w.startswith("W_MEM_MULTI_PRODUCER") for w in res.warnings), res.warnings
    assert "multi_producer" in res.stats["pinned_by_reason"]
    assert res.stats["arena"]["bufs"] == 0
    new = MP.parse_plan_text(res.plan_text)
    assert "t0" in new.bufs
    # producer map is deterministic: last producer wins
    live = MP.analyze_liveness(comp)
    assert live["t0"]["pinned"] and "multi_producer" in live["t0"]["pin_reasons"]


# ---------------------------------------------------------------------------
# tests: errors / apply semantics / verification
# ---------------------------------------------------------------------------

def test_error_codes_and_apply_semantics() -> None:
    _expect_error("E_MEM_INPUT", lambda: MP.plan_memory({}))  # type: ignore[arg-type]
    _expect_error("E_MEM_INPUT", lambda: MP.plan_memory({"plan": 5}))  # type: ignore[arg-type]
    _expect_error("E_MEM_INPUT", lambda: MP.plan_memory({"comp": 1}))  # type: ignore[arg-type]
    for bad_align in (0, -1, 3, 100, 4097):
        _expect_error("E_MEM_ALIGN",
                      lambda a=bad_align: MP.plan_memory(_sharing_comp(), align=a, apply=False))
    # duplicate node id
    dup = _sharing_comp()
    dup["plan"] = dup["plan"].replace("node n1", "node n0", 1)
    _expect_error("E_MEM_PARSE", lambda: MP.plan_memory(dup, apply=False))
    # missing subbuf parent
    bad = _sharing_comp()
    bad["plan"] = bad["plan"].replace("buf z0 64 zero", "subbuf z0 missing 0 64")
    _expect_error("E_MEM_PARSE", lambda: MP.plan_memory(bad, apply=False))
    # missing plan text
    _expect_error("E_MEM_INPUT", lambda: MP.plan_memory({"bufs": {}}))

    # apply=False: no mutation, no memplan key
    comp = _sharing_comp()
    snap = copy.deepcopy(comp)
    r0 = MP.plan_memory(comp, align=64, apply=False)
    assert comp == snap and "memplan" not in comp
    assert r0.applied is False
    d = r0.to_dict()
    json.dumps(d)
    assert d["tool"] == "xmnpu_memplan" and d["applied"] is False

    # determinism: two fresh comps -> identical plan text
    r1 = MP.plan_memory(_sharing_comp(), align=64, apply=False)
    assert r1.plan_text == r0.plan_text
    assert r1.stats["plan_sha256_after"] == r0.stats["plan_sha256_after"]
    assert r1.stats == r0.stats

    # apply=True -> comp plan/memplan; second call rejected
    comp2 = _sharing_comp()
    r2 = MP.plan_memory(comp2, align=64, apply=True)
    assert r2.applied is True and comp2["plan"] == r2.plan_text
    assert "memplan" in comp2
    _expect_error("E_MEM_ALREADY_PLANNED", lambda: MP.plan_memory(comp2, apply=True))

    # include_liveness adds liveness doc
    r3 = MP.plan_memory(_sharing_comp(), align=64, apply=False, include_liveness=True)
    d3 = r3.to_dict()
    assert "liveness" in d3 and "t0" in d3["liveness"]
    json.dumps(d3)


def test_verify_rewritten_plan_tamper() -> None:
    comp = _sharing_comp()
    old = MP.parse_plan_text(comp["plan"])
    ctx = MP._build_context(comp, align=64)
    good = MP.plan_memory(comp, align=64, apply=False).plan_text
    # good passes
    MP._verify_rewritten_plan(good, old, comp, ctx, graph_outputs=ctx["graph_outputs"])
    # tampered node line
    bad_node = good.replace("node n0 n0.elf DemoAddKernel",
                            "node n0 n0.elf k_BAD", 1)
    assert bad_node != good
    _expect_error("E_MEM_VERIFY", lambda: MP._verify_rewritten_plan(
        bad_node, old, comp, ctx, graph_outputs=ctx["graph_outputs"]))
    # tampered subbuf bounds
    bad_bounds = good.replace("subbuf t0 __arena0 0 256", "subbuf t0 __arena0 999 256", 1)
    assert bad_bounds != good
    _expect_error("E_MEM_VERIFY", lambda: MP._verify_rewritten_plan(
        bad_bounds, old, comp, ctx, graph_outputs=ctx["graph_outputs"]))
    # output turned into subbuf
    bad_out = good.replace("buf out0 64 out", "subbuf out0 in0 0 64", 1)
    assert bad_out != good
    _expect_error("E_MEM_VERIFY", lambda: MP._verify_rewritten_plan(
        bad_out, old, comp, ctx, graph_outputs=ctx["graph_outputs"]))
    # subbuf before parent
    bad_order = good.replace("buf in0 64 in", "subbuf t0 __arena0 0 256\nbuf in0 64 in", 1)
    bad_order = "\n".join(ln for ln in bad_order.splitlines()
                          if ln != "subbuf t0 __arena0 0 256")  # remove original
    # duplicate line removal above may remove both; construct explicitly instead
    bad_order = ("buf in0 64 in\nsubbuf t0 __arena0 0 256\nbuf __arena0 256 zero\n"
                 + "\n".join(ln for ln in good.splitlines()
                             if ln not in ("buf in0 64 in", "subbuf t0 __arena0 0 256")) + "\n")
    _expect_error("E_MEM_VERIFY", lambda: MP._verify_rewritten_plan(
        bad_order, old, comp, ctx, graph_outputs=ctx["graph_outputs"]))


def test_liveness_monotonic_for_single_temp() -> None:
    # `reads` interval must include all readers, including multiple reads.
    bufs = {
        "in0": {"size": 64, "init": "in"},
        "t0": {"size": 128, "init": "out"},
        "out0": {"size": 64, "init": "out"},
    }
    lines = [
        "buf in0 64 in",
        "buf t0 128 out",
        "buf out0 64 out",
        _node_line("n0", "in0", "t0", bufs=bufs, out="t0"),
        _node_line("n1", "t0"),
        _node_line("n2", "t0", "out0", bufs=bufs, out="out0"),
    ]
    comp = _make_comp(lines, bufs,
                      [{"id": "n0", "out": "t0"}, {"id": "n1"}, {"id": "n2", "out": "out0"}],
                      outputs=["out0"])
    live = MP.analyze_liveness(comp)
    assert live["t0"]["reads"] == [1, 2]
    assert live["t0"]["first"] == 0 and live["t0"]["last"] == 2
    res = MP.plan_memory(comp, align=64, apply=False, include_liveness=True)
    assert res.stats["arena"]["bufs"] == 1
    assert res.liveness["t0"]["arena"]["first"] == 0
    assert res.liveness["t0"]["arena"]["last"] == 2


# ---------------------------------------------------------------------------
# tests: CLI / compile integration / local e2e
# ---------------------------------------------------------------------------

def test_cli_json_mnist() -> None:
    proc = subprocess.run(
        [sys.executable, str(TOOLS / "xmnpu_memplan.py"), "--models", "mnist", "--json"],
        cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr[-2000:]
    doc = json.loads(proc.stdout)
    assert doc["ok"] is True and doc["tool"] == "xmnpu_memplan"
    assert len(doc["results"]) == 1
    r = doc["results"][0]
    assert r["id"] == "mnist"
    st = r["stats"]
    assert st["saved_bytes"] > 0 and st["buf_lines_after"] < st["buf_lines_before"]
    assert r["warnings"] == []
    json.dumps(r)
    # bad model id -> exit 2
    proc2 = subprocess.run(
        [sys.executable, str(TOOLS / "xmnpu_memplan.py"), "--models", "__no_such_model__", "--json"],
        cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    assert proc2.returncode == 2


def test_compile_optin_and_default_unchanged() -> None:
    import xmnpu_compile as XC
    mpath = str(MODELS / "mnist.onnx")
    d0 = tempfile.mkdtemp(prefix="kc_p3_memplan_c0_")
    d1 = tempfile.mkdtemp(prefix="kc_p3_memplan_c1_")
    r0 = XC.compile_model(mpath, precision="f16", out_dir=d0, emit_ir=True,
                          emit_plan=True, analyze_only=False)
    r1 = XC.compile_model(mpath, precision="f16", out_dir=d1, emit_ir=True,
                          emit_plan=True, analyze_only=False, memplan=True)
    assert r0.status == "ok" and r1.status == "ok"
    assert "memplan" not in r0.report
    assert "memplan" in r1.report
    c0, c1 = r0.compiled, r1.compiled
    assert "memplan" not in c0 and "memplan" in c1
    assert c0["plan"] == XC.compile_model(
        mpath, precision="f16", out_dir=tempfile.mkdtemp(prefix="kc_p3_memplan_c2_"),
        emit_ir=False, emit_plan=False, analyze_only=False).compiled["plan"]
    assert c0["plan"] != c1["plan"]
    assert c0["bufs"] == c1["bufs"], "logical bufs must be unchanged"
    assert c0["nodes"] == c1["nodes"], "logical nodes must be unchanged"
    assert c0["plan"] == _default_plan_of(r0)
    assert r1.report["memplan"]["applied"] is True
    st = r1.report["memplan"]["stats"]
    assert st["plan_bytes_after"] == r1.plan_bytes
    assert st["plan_sha256_after"] == _sha(c1["plan"])
    assert r1.plan_path and os.path.isfile(r1.plan_path)
    with open(r1.plan_path, "r", encoding="utf-8") as f:
        ondisk = f.read()
    assert ondisk == c1["plan"]
    assert "__arena0" in ondisk
    # applying memplan manually on the default compile is deterministic
    man = MP.plan_memory(copy.deepcopy(c0), apply=True)
    assert man.plan_text == c1["plan"]
    assert man.stats == st


def _default_plan_of(res: Any) -> Optional[str]:
    return res.compiled["plan"] if getattr(res, "compiled", None) else None


def _run_e2e_local(model_id: str, *, memplan: bool,
                   memplan_regions: bool = False) -> Dict[str, Any]:
    import xmnpu_compile as XC
    import xmnpu_e2e_model as E2E
    orig = XC.compile_model
    if memplan or memplan_regions:
        def patched(*args: Any, **kwargs: Any) -> Any:
            kwargs["memplan"] = True
            kwargs["memplan_regions"] = bool(memplan_regions)
            return orig(*args, **kwargs)
        XC.compile_model = patched  # type: ignore[assignment]
    try:
        case = E2E.default_case(model_id)
        work = tempfile.mkdtemp(prefix="kc_p3_memplan_e2e_w_")
        rep = tempfile.mkdtemp(prefix="kc_p3_memplan_e2e_r_")
        return E2E.run_case(case, mode="local", work_dir=work, report_dir=rep,
                            write_report=False)
    finally:
        XC.compile_model = orig  # type: ignore[assignment]


def test_local_e2e_mnist_memplan_bitwise_same() -> None:
    """Local-only e2e (host golden/interpret/guard/staging) for 4 models.

    For each model the default compile and the --memplan compile must both pass
    every local check and produce bit-identical numeric results.
    """
    for mid in ("mnist", "super_resolution", "googlenet", "mobilenetv2"):
        if not (MODELS / (mid + ".onnx")).exists():
            continue
        base = _run_e2e_local(mid, memplan=False)
        opt = _run_e2e_local(mid, memplan=True)
        assert base["status"] == "pass" and base["ok"] is True, (mid, base["status"], base.get("blockers"))
        assert opt["status"] == "pass" and opt["ok"] is True, (mid, opt["status"], opt.get("blockers"))
        for chk in ("compile", "local", "guard", "staging", "elfs", "io_contract", "golden"):
            assert opt["checks"][chk]["ok"], (mid, chk, opt["checks"][chk])
        dev = opt["checks"].get("device") or {}
        assert dev.get("ran") is False, (mid, "must not touch device", dev)
        sb, so = base["summary"], opt["summary"]
        assert sb["plan_sha256"] != so["plan_sha256"], mid
        cb, co = sb["compare"], so["compare"]
        assert cb["pass"] and co["pass"], mid
        assert cb["max_abs"] == co["max_abs"], (mid, cb["max_abs"], co["max_abs"])
        assert cb["max_ulp"] == co["max_ulp"], (mid, cb["max_ulp"], co["max_ulp"])
        assert cb["fail_count"] == co["fail_count"] == 0
        ob, oo = cb["outputs"], co["outputs"]
        assert len(ob) == len(oo)
        for a, b in zip(ob, oo):
            assert a["name"] == b["name"]
            assert a["max_abs"] == b["max_abs"] and a["mean_abs"] == b["mean_abs"]
            assert a["bitwise_exact"] == b["bitwise_exact"]
            assert a["test_dtype"] == b["test_dtype"]
            assert a["ref_shape"] == b["ref_shape"]
            assert a["close_frac"] == b["close_frac"]


def test_compile_memplan_other_models_guard_staging() -> None:
    """Compile+plan+guard/staging (no interpret) for representative models."""
    import xmnpu_compile as XC
    import xmnpu_e2e_model as E2E
    for mid in ("super_resolution", "googlenet"):
        mpath = str(MODELS / ("%s.onnx" % mid))
        if not os.path.isfile(mpath):
            continue
        work = tempfile.mkdtemp(prefix="kc_p3_memplan_%s_" % mid)
        res = XC.compile_model(mpath, precision="f16", out_dir=work, emit_ir=True,
                               emit_plan=True, analyze_only=False, memplan=True)
        assert res.status == "ok" and res.compiled is not None
        assert "memplan" in res.report
        st = res.report["memplan"]["stats"]
        assert st["saved_bytes"] > 0 and st["saved_pct"] > 5.0, (mid, st["saved_pct"])
        assert res.plan_path and os.path.isfile(res.plan_path)
        plan_text = res.compiled["plan"]
        parsed = E2E.parse_plan(plan_text)
        assert not parsed["errors"], (mid, parsed["errors"][:5])
        # every graph output buffer must be a top-level buf line
        for out in res.compiled.get("outputs", []):
            assert out in parsed["buffers"], (mid, out)
        elf_dir = os.path.join(work, "elfs")
        elf_info = E2E.materialize_elfs(res.plan_path, plan_text, res.compiled,
                                        elf_dir)
        assert not elf_info["missing"] and not elf_info["errors"], (mid, elf_info)
        gsumm, _gfull = E2E.run_guard_preflight(
            res.plan_path, elf_dir,
            full_json_path=os.path.join(work, "preflight.json"))
        assert gsumm.get("ok"), (mid, gsumm)


# ---------------------------------------------------------------------------
# tests: pack_in_buffers (plan-level in-buffer pooling, opt-in)
# ---------------------------------------------------------------------------

def _sample_pack_comp() -> Dict[str, Any]:
    lines = [
        "# sample plan for pack_in_buffers",
        "buf a 100 in",
        "buf b 200 in",
        "buf z 256 zero",
        "buf out 64 zero",
        "subbuf s1 z 0 16",
        "subbuf s2 z 16 16",
        "node n0 e0.elf k0 arg=ptr:a:0 arg=ptr:b:0 arg=ptr:out:0",
        "node n1 e1.elf k1 arg=ptr:s1:0 arg=ptr:s2:0",
        "edge n0 n1",
    ]
    bufs = {
        "a": {"name": "a", "size": 100, "init": _hex_init(bytes(range(100)))},
        "b": {"name": "b", "size": 200,
              "init": _hex_init(bytes((i * 7) % 251 for i in range(200)))},
        "z": {"name": "z", "size": 256, "init": "zero"},
        "out": {"name": "out", "size": 64, "init": "zero"},
    }
    nodes = [{"id": "n0"}, {"id": "n1"}]
    return _make_comp(lines, bufs, nodes, outputs=["out"])


def test_pack_in_buffers_synthetic_basic() -> None:
    comp = _sample_pack_comp()
    orig_plan = comp["plan"]
    orig_bufs = copy.deepcopy(comp["bufs"])
    res = MP.pack_in_buffers(comp, pool_bytes=512, align=64, apply=False,
                             include_members=True)
    assert res.ok and not res.applied
    assert comp["plan"] == orig_plan and "pack_in_buffers" not in comp
    assert comp["bufs"] == orig_bufs
    assert res.in_bufs == 2 and res.packed_bufs == 2
    assert res.in_bytes == 300 and res.packed_bytes == 300
    assert res.excluded_bufs == 0 and not res.excluded
    assert res.pool_count == 1 and res.pool_bytes_total == 384
    # b (200) first at 0, a (100) at align_up(200,64)=256 -> 56 internal pad,
    # used=356 -> pool size align_up(356,64)=384 -> 28 tail pad.
    assert res.internal_align_pad_bytes == 56
    assert res.tail_pad_bytes == 28
    assert res.slack_bytes == 84 == res.internal_align_pad_bytes + res.tail_pad_bytes
    assert res.alignment_slack_bytes == 84
    assert res.top_level_bufs_before == 4 and res.top_level_bufs_after == 3
    assert res.subbufs_before == 2 and res.subbufs_after == 4 and res.aliases == 2
    pm = res.pools[0]
    assert pm["name"] == "__inpool0" and pm["count"] == 2
    assert pm["internal_align_pad_bytes"] == 56 and pm["tail_pad_bytes"] == 28
    members = {m["name"]: m for m in pm["members"]}
    assert members["b"] == {"name": "b", "size": 200, "off": 0}
    assert members["a"] == {"name": "a", "size": 100, "off": 256}
    # Plan text: comments kept, pool inserted before first buf, selected buf
    # lines replaced in place (same positions), everything else byte-identical.
    new_lines = res.plan_text.splitlines()
    old_lines = orig_plan.splitlines()
    assert new_lines[0] == "# sample plan for pack_in_buffers"
    assert new_lines[1] == "buf __inpool0 384 zero"
    assert new_lines[2] == "subbuf a __inpool0 256 100"
    assert new_lines[3] == "subbuf b __inpool0 0 200"
    assert new_lines[4:] == old_lines[3:]
    assert res.plan_text.endswith("\n")
    # Verification checks.
    ver = res.verification
    assert ver["ok"] is True and not ver["errors"]
    chk = ver["checks"]
    assert chk["names_preserved"] and chk["lines_preserved"] and chk["pool_layout_ok"]
    assert chk["sim_written_buffers"] == 2 and chk["sim_readback_ok"]
    assert chk["runner_mock"]["top_level_bufs_after"] == 3
    assert chk["runner_mock"]["aliases"] == 4
    # Result/to_dict/sha accounting.
    d = res.to_dict()
    assert "plan_text" not in d and d["ok"] is True
    assert d["plan_sha256_before"] == _sha(orig_plan)
    assert d["plan_sha256_after"] == _sha(res.plan_text)
    assert res.plan_bytes_before == len(orig_plan.encode("utf-8"))
    assert res.plan_bytes_after == len(res.plan_text.encode("utf-8"))
    # Deterministic.
    res2 = MP.pack_in_buffers(_sample_pack_comp(), pool_bytes=512, align=64,
                              include_members=True)
    assert res2.plan_text == res.plan_text
    # apply=True mutates only comp["plan"] and comp["pack_in_buffers"].
    comp2 = _sample_pack_comp()
    res3 = MP.pack_in_buffers(comp2, pool_bytes=512, align=64, apply=True)
    assert res3.applied and comp2["plan"] == res3.plan_text
    assert comp2["pack_in_buffers"]["ok"] is True
    assert "plan_text" not in comp2["pack_in_buffers"]
    assert comp2["bufs"] == orig_bufs
    assert comp2["pack_in_buffers"]["plan_sha256_after"] == _sha(res3.plan_text)


def test_pack_in_buffers_exclude_errors_tamper() -> None:
    # --- exclude: excluded buffers stay top-level `buf ... in`.
    comp = _sample_pack_comp()
    res = MP.pack_in_buffers(comp, pool_bytes=512, align=64, exclude=["a"])
    assert res.ok and res.packed_bufs == 1 and res.excluded_bufs == 1
    assert res.excluded == ["a"]
    assert res.top_level_bufs_before == 4 and res.top_level_bufs_after == 4
    assert res.subbufs_after == 3 and res.pool_bytes_total == 256
    assert res.internal_align_pad_bytes == 0 and res.tail_pad_bytes == 56
    lines = res.plan_text.splitlines()
    assert "buf a 100 in" in lines
    assert "subbuf b __inpool0 0 200" in lines
    assert res.verification["ok"] is True

    # --- zero-size in buffer is excluded with a warning.
    comp0 = _make_comp([
        "buf empty 0 in",
        "buf a 16 in",
        "node n0 e.elf k arg=ptr:empty:0 arg=ptr:a:0",
    ], {"empty": {"size": 0, "init": "zero"},
        "a": {"size": 16, "init": _hex_init(b"\x01" * 16)}}, [{"id": "n0"}])
    r0 = MP.pack_in_buffers(comp0, pool_bytes=64, align=16)
    assert r0.ok and r0.packed_bufs == 1 and r0.excluded == ["empty"]
    assert any("zero-size" in w for w in r0.warnings)
    # `empty` stays top-level, `a` becomes a subbuf, one pool is inserted.
    assert r0.top_level_bufs_before == 2 and r0.top_level_bufs_after == 2
    assert "buf empty 0 in" in r0.plan_text.splitlines()

    # --- bytes plan accepted, output is str.
    compb = _sample_pack_comp()
    compb["plan"] = compb["plan"].encode("utf-8")
    rb = MP.pack_in_buffers(compb, pool_bytes=512, align=64)
    assert rb.ok and isinstance(rb.plan_text, str)
    assert rb.plan_sha256_after == _sha(rb.plan_text)

    # --- no in buffers -> ok no-op, nothing applied.
    compn = _make_comp(["buf z 32 zero", "node n0 e.elf k arg=ptr:z:0"],
                       {"z": {"size": 32, "init": "zero"}}, [{"id": "n0"}])
    rn = MP.pack_in_buffers(compn, apply=True)
    assert rn.ok and rn.packed_bufs == 0 and rn.pool_count == 0
    assert rn.applied and compn["plan"] == rn.plan_text
    assert rn.top_level_bufs_after == rn.top_level_bufs_before == 1

    # --- argument errors.
    _expect_error("E_PACK_ARG", lambda: MP.pack_in_buffers("nope"))  # type: ignore[arg-type]
    _expect_error("E_PACK_ARG", lambda: MP.pack_in_buffers({}))
    _expect_error("E_PACK_ARG", lambda: MP.pack_in_buffers(
        _sample_pack_comp(), pool_bytes=0))
    _expect_error("E_PACK_ARG", lambda: MP.pack_in_buffers(
        _sample_pack_comp(), align=0))
    _expect_error("E_PACK_ARG", lambda: MP.pack_in_buffers({"plan": 123}))
    bad = _sample_pack_comp()
    bad["plan"] = "buf a -1 in\n"
    _expect_error("E_MEM_PARSE", lambda: MP.pack_in_buffers(bad))

    # --- existing subbuf whose parent is an `in` buffer still resolves via
    #     the alias (x becomes subbuf x __inpool0 0 128; xs stays child of x).
    compx = _make_comp([
        "# child-of-in plan",
        "buf x 128 in",
        "subbuf xs x 0 32",
        "buf out 64 zero",
        "node n0 e.elf k arg=ptr:x:0 arg=ptr:xs:0 arg=ptr:out:0",
        "edge n0 n0",
    ], {"x": {"size": 128, "init": _hex_init(bytes(range(128)))},
        "out": {"size": 64, "init": "zero"}}, [{"id": "n0"}], outputs=["out"])
    rx = MP.pack_in_buffers(compx, pool_bytes=4096, align=4096)
    assert rx.ok and rx.packed_bufs == 1 and rx.pool_bytes_total == 4096
    # top-level bufs: x, out -> __inpool0, out (xs is a subbuf, not top-level)
    assert rx.top_level_bufs_before == 2 and rx.top_level_bufs_after == 2
    assert rx.subbufs_before == 1 and rx.subbufs_after == 2
    p = MP.parse_plan_text(rx.plan_text)
    assert p.subs["x"]["parent"] == "__inpool0"
    assert p.subs["xs"]["parent"] == "x"
    assert rx.verification["ok"] is True

    # --- verification detects tampering (node line / alias size / content).
    res = MP.pack_in_buffers(_sample_pack_comp(), pool_bytes=512, align=64,
                             include_members=True)
    selected = {m["name"] for pool in res.pools for m in pool["members"]}
    comp = _sample_pack_comp()
    tampered = res.plan_text.replace("arg=ptr:a:0", "arg=ptr:b:0")
    v1 = MP._verify_packed_plan(comp, comp["plan"], tampered, selected=selected,
                                pools=res.pools, align=64, warnings=[])
    assert v1["ok"] is False and v1["checks"]["lines_preserved"] is False
    assert any("line mismatch" in e for e in v1["errors"])
    tampered2 = res.plan_text.replace("subbuf a __inpool0 256 100",
                                      "subbuf a __inpool0 192 100")
    v2 = MP._verify_packed_plan(comp, comp["plan"], tampered2, selected=selected,
                                pools=res.pools, align=64, warnings=[])
    assert v2["ok"] is False and v2["checks"]["pool_layout_ok"] is False
    badcomp = _sample_pack_comp()
    # hex init longer than the logical buffer size must fail verification.
    badcomp["bufs"]["a"]["init"] = _hex_init(b"\xff" * 120)
    v3 = MP._verify_packed_plan(badcomp, badcomp["plan"], res.plan_text,
                                selected=selected, pools=res.pools, align=64,
                                warnings=[])
    assert v3["ok"] is False
    assert any("longer than buffer size" in e for e in v3["errors"])


def test_pack_in_buffers_real_model_guard_preflight() -> None:
    """Real compiled model: packed plan keeps guard/preflight green."""
    import xmnpu_compile as XC
    import xmnpu_e2e_model as E2E
    mid = "super_resolution"
    mpath = str(MODELS / ("%s.onnx" % mid))
    if not os.path.isfile(mpath):
        return
    work = tempfile.mkdtemp(prefix="kc_p3_packin_%s_" % mid)
    res = XC.compile_model(mpath, precision="f16", out_dir=work, emit_ir=True,
                           emit_plan=True, analyze_only=False)
    assert res.status == "ok" and res.compiled is not None
    comp = res.compiled
    orig_plan = comp["plan"]
    orig_bufs = copy.deepcopy(comp["bufs"])
    pack = MP.pack_in_buffers(comp, pool_bytes=256 * 1024, align=4096,
                              apply=True)
    assert pack.ok and pack.applied and pack.packed_bufs >= 1, pack.to_dict()
    assert comp["plan"] != orig_plan
    assert comp["bufs"] == orig_bufs, "comp['bufs'] (hex init) must be untouched"
    packed_path = os.path.join(work, "plan_packed.xkg")
    with open(packed_path, "w", encoding="utf-8") as f:
        f.write(comp["plan"])
    parsed = E2E.parse_plan(comp["plan"])
    assert not parsed["errors"], parsed["errors"][:5]
    for out in comp.get("outputs", []):
        assert out in parsed["buffers"], (mid, out)
    elf_dir = os.path.join(work, "elfs")
    elf_info = E2E.materialize_elfs(packed_path, comp["plan"], comp, elf_dir)
    assert not elf_info["missing"] and not elf_info["errors"], elf_info
    gsumm, _gfull = E2E.run_guard_preflight(
        packed_path, elf_dir, full_json_path=os.path.join(work, "preflight.json"))
    assert gsumm.get("ok"), (mid, gsumm)


# ---------------------------------------------------------------------------
# tests: region-level write-coverage planning (--memplan-regions, opt-in)
# ---------------------------------------------------------------------------

def _rnode(nid: str, *refs: str, bufs: Dict[str, Any], elf: Optional[str] = None,
           kernel: str = "DemoAddKernel", fmt: int = 1) -> str:
    """DemoAddKernel-ABI node line with exact full-tensor TMA geometry.

    ``refs``: input refs then the output ref (same convention as
    :func:`_node_line`).  Each ref gets a full-tensor TMA descriptor
    (P1=P2=(n,1,1[,1]), P3=(n,1,1,1)) for a single-row contiguous view;
    gid 0/1 read, gid 2 writes the last ref.
    """
    es = {1: 1, 2: 2, 3: 4}[fmt]

    def desc(name: str, gid: int) -> str:
        n = int(bufs[name]["size"]) // es
        tma = "%d,1,1:%d,1,1,1:%d,1,1,1" % (n, n, n)
        return "arg=tma:%s:%d:%d:%s" % (name, fmt, gid, tma)

    out = refs[-1]
    ins = list(refs[:-1]) or [out]
    a = ins[0]
    b = ins[1] if len(ins) > 1 else a
    args = [desc(a, 0), desc(b, 1), desc(out, 2),
            "arg=u32:0", "arg=u32:0", "arg=u32:0"]
    return "node %s %s %s %s" % (nid, elf or ("%s.elf" % nid), kernel,
                                 " ".join(args))


def _region_base_comp(extra_lines: Sequence[str] = ()) -> Dict[str, Any]:
    bufs = {
        "in0": {"size": 64, "init": "in"},
        "t0": {"size": 128, "init": "out"},
        "t1": {"size": 64, "init": "out"},
        "out0": {"size": 64, "init": "out"},
    }
    lines = [
        "buf in0 64 in",
        "buf t0 128 out",
        "buf t1 64 out",
        "buf out0 64 out",
        _rnode("n0", "in0", "t0", bufs=bufs),
        _rnode("n1", "t0", "t1", bufs=bufs),
        _rnode("n2", "t1", "out0", bufs=bufs),
    ] + list(extra_lines)
    nodes = [
        {"id": "n0", "out": "t0"},
        {"id": "n1", "out": "t1"},
        {"id": "n2", "out": "out0"},
    ]
    return _make_comp(lines, bufs, nodes, outputs=["out0"])


def _region_proof(comp: Dict[str, Any], align: int = 64) -> Dict[str, Any]:
    ctx = MP._build_context(comp, align=align)
    return MP._region_plan_proof(ctx, align=align)


def test_regions_basic_proof_and_default_unchanged() -> None:
    comp = _region_base_comp()
    before = copy.deepcopy(comp)
    d = MP.plan_memory(comp, align=64, apply=False)
    assert comp == before, "plan_memory must be pure with apply=False"
    assert "regions" in d.stats
    assert d.plan_text == MP.plan_memory(comp, align=64, apply=False,
                                         regions=False).plan_text
    r = MP.plan_memory(comp, align=64, apply=False, regions=True)
    assert comp == before
    # The write-coverage proof is always on: default and regions are identical.
    assert r.plan_text == d.plan_text
    assert d.stats["regions"]["proven"] == r.stats["regions"]["proven"]
    dg = d.stats["regions"]
    assert dg["enabled"] is True and dg["disabled_reason"] is None
    assert set(dg["proven"]) == {"t0", "t1"}
    assert dg["order_edges_added"] == 2
    rg = r.stats["regions"]
    assert rg["enabled"] is True and rg["disabled_reason"] is None
    assert set(rg["proven"]) == {"t0", "t1"}
    assert rg["order_edges_added"] == 2
    parsed = MP.parse_plan_text(r.plan_text)
    assert "t0" in parsed.subs and parsed.subs["t0"]["parent"] == "__arena0"
    assert "t1" in parsed.subs and parsed.subs["t1"]["parent"] == "__arena0"
    assert "edge n0 n1" in r.plan_text and "edge n1 n2" in r.plan_text
    json.dumps(r.to_dict())


def test_regions_partial_write_unproven() -> None:
    bufs = {
        "in0": {"size": 64, "init": "in"},
        "p": {"size": 128, "init": "out"},
        "p_lo": {"size": 64, "init": "out"},
        "out0": {"size": 64, "init": "out"},
    }
    lines = [
        "buf in0 64 in",
        "buf p 128 out",
        "subbuf p_lo p 0 64",
        "buf out0 64 out",
        _rnode("n0", "in0", "p_lo", bufs=bufs),
        _rnode("n1", "p", "out0", bufs=bufs),
    ]
    comp = _make_comp(lines, bufs, [{"id": "n0", "out": "p"},
                                    {"id": "n1", "out": "out0"}],
                      outputs=["out0"])
    d = MP.plan_memory(comp, align=64, apply=False)
    r = MP.plan_memory(comp, align=64, apply=False, regions=True)
    rg = r.stats["regions"]
    assert rg["proven"] == []
    assert ["p", "region_uncovered"] in rg["unproven_examples"]
    assert "subbuf p __arena0" not in r.plan_text
    assert "p" in MP.parse_plan_text(r.plan_text).bufs
    assert r.plan_text == d.plan_text


def test_regions_union_of_writes_covered() -> None:
    bufs = {
        "in0": {"size": 64, "init": "in"},
        "p": {"size": 128, "init": "out"},
        "p_lo": {"size": 64, "init": "out"},
        "p_hi": {"size": 64, "init": "out"},
        "out0": {"size": 64, "init": "out"},
    }
    lines = [
        "buf in0 64 in",
        "buf p 128 out",
        "subbuf p_lo p 0 64",
        "subbuf p_hi p 64 64",
        "buf out0 64 out",
        _rnode("n0", "in0", "p_lo", bufs=bufs),
        _rnode("n1", "in0", "p_hi", bufs=bufs),
        _rnode("n2", "p", "out0", bufs=bufs),
    ]
    comp = _make_comp(lines, bufs, [
        {"id": "n0", "out": "p"},
        {"id": "n1", "out": "p"},
        {"id": "n2", "out": "out0"},
    ], outputs=["out0"])
    proof = _region_proof(comp)
    r = MP.plan_memory(comp, align=64, apply=False, regions=True)
    rg = r.stats["regions"]
    assert proof["proven"]["p"]["writes"] == 2
    assert set(proof["proven"]["p"]["unlocked_reasons"]) >= {
        "multi_producer", "existing_subbuf_parent"}
    assert "p" in rg["proven"]
    assert rg["order_edges_added"] == 2
    assert any(w.startswith("W_MEM_MULTI_PRODUCER") for w in r.warnings)
    parsed = MP.parse_plan_text(r.plan_text)
    assert parsed.subs["p"]["parent"] == "__arena0"
    assert parsed.subs["p_lo"]["parent"] == "p"
    # regions layout: the new parent alias must be declared before its children
    assert r.plan_text.index("subbuf p __arena0") < r.plan_text.index("subbuf p_lo p 0 64")


def test_regions_read_before_write_unproven() -> None:
    bufs = {
        "in0": {"size": 64, "init": "in"},
        "p": {"size": 64, "init": "out"},
        "t0": {"size": 64, "init": "out"},
        "out0": {"size": 64, "init": "out"},
    }
    lines = [
        "buf in0 64 in",
        "buf p 64 out",
        "buf t0 64 out",
        "buf out0 64 out",
        _rnode("n0", "p", "t0", bufs=bufs),
        _rnode("n1", "in0", "p", bufs=bufs),
        _rnode("n2", "p", "out0", bufs=bufs),
    ]
    comp = _make_comp(lines, bufs, [
        {"id": "n0", "out": "t0"},
        {"id": "n1", "out": "p"},
        {"id": "n2", "out": "out0"},
    ], outputs=["out0"])
    proof = _region_proof(comp)
    r = MP.plan_memory(comp, align=64, apply=False, regions=True)
    rg = r.stats["regions"]
    assert proof["unproven"]["p"] == "region_uncovered"
    assert "p" not in rg["proven"]
    assert "p" in MP.parse_plan_text(r.plan_text).bufs


def test_regions_no_writer_unproven() -> None:
    bufs = {
        "in0": {"size": 64, "init": "in"},
        "z": {"size": 64, "init": "zero"},
        "out0": {"size": 64, "init": "out"},
    }
    lines = [
        "buf in0 64 in",
        "buf z 64 zero",
        "buf out0 64 out",
        _rnode("n0", "in0", "z", "out0", bufs=bufs),
    ]
    comp = _make_comp(lines, bufs, [{"id": "n0", "out": "out0"}], outputs=["out0"])
    proof = _region_proof(comp)
    r = MP.plan_memory(comp, align=64, apply=False, regions=True)
    rg = r.stats["regions"]
    assert proof["unproven"]["z"] == "no_writer"
    assert "z" not in rg["proven"]
    assert "z" in MP.parse_plan_text(r.plan_text).bufs


def test_regions_zero_written_covered_and_read_before_write() -> None:
    # written zero buffer fully covered -> unlocked
    bufs = {
        "in0": {"size": 64, "init": "in"},
        "z": {"size": 64, "init": "zero"},
        "out0": {"size": 64, "init": "out"},
    }
    lines = [
        "buf in0 64 in",
        "buf z 64 zero",
        "buf out0 64 out",
        _rnode("n0", "in0", "z", bufs=bufs),
        _rnode("n1", "z", "out0", bufs=bufs),
    ]
    comp = _make_comp(lines, bufs, [{"id": "n0", "out": "z"},
                                    {"id": "n1", "out": "out0"}],
                      outputs=["out0"])
    proof = _region_proof(comp)
    r = MP.plan_memory(comp, align=64, apply=False, regions=True)
    rg = r.stats["regions"]
    assert proof["proven"]["z"]["unlocked_reasons"] == ["zero_written"]
    assert "z" in rg["proven"]
    assert MP.parse_plan_text(r.plan_text).subs["z"]["parent"] == "__arena0"
    # read before the writer -> unproven
    bufs2 = {
        "in0": {"size": 64, "init": "in"},
        "z": {"size": 64, "init": "zero"},
        "out0": {"size": 64, "init": "out"},
    }
    lines2 = [
        "buf in0 64 in",
        "buf z 64 zero",
        "buf out0 64 out",
        _rnode("n0", "z", "out0", bufs=bufs2),
        _rnode("n1", "in0", "z", bufs=bufs2),
    ]
    comp2 = _make_comp(lines2, bufs2, [{"id": "n0", "out": "out0"},
                                       {"id": "n1", "out": "z"}],
                       outputs=["out0"])
    proof2 = _region_proof(comp2)
    r2 = MP.plan_memory(comp2, align=64, apply=False, regions=True)
    assert proof2["unproven"]["z"] == "region_uncovered"
    assert "z" not in r2.stats["regions"]["proven"]
    assert "z" in MP.parse_plan_text(r2.plan_text).bufs


def test_regions_existing_subbuf_parent_nested() -> None:
    bufs = {
        "in0": {"size": 64, "init": "in"},
        "p": {"size": 256, "init": "out"},
        "c0": {"size": 128, "init": "out"},
        "out0": {"size": 64, "init": "out"},
    }
    lines = [
        "buf in0 64 in",
        "buf p 256 out",
        "subbuf c0 p 0 128",
        "buf out0 64 out",
        _rnode("n0", "in0", "p", bufs=bufs),
        _rnode("n1", "c0", "out0", bufs=bufs),
    ]
    comp = _make_comp(lines, bufs, [{"id": "n0", "out": "p"},
                                    {"id": "n1", "out": "out0"}],
                      outputs=["out0"])
    proof = _region_proof(comp)
    r = MP.plan_memory(comp, align=64, apply=False, regions=True)
    rg = r.stats["regions"]
    assert proof["proven"]["p"]["unlocked_reasons"] == ["existing_subbuf_parent"]
    assert "p" in rg["proven"]
    parsed = MP.parse_plan_text(r.plan_text)
    assert parsed.subs["p"]["parent"] == "__arena0"
    assert parsed.subs["c0"]["parent"] == "p"
    assert r.plan_text.index("subbuf p __arena0") < r.plan_text.index("subbuf c0 p 0 128")
    # partial write via child does not cover a later wider read of the parent
    bufs2 = dict(bufs)
    bufs2["p_lo"] = {"size": 64, "init": "out"}
    lines2 = [
        "buf in0 64 in",
        "buf p 256 out",
        "subbuf p_lo p 0 64",
        "subbuf c0 p 0 128",
        "buf out0 64 out",
        _rnode("n0", "in0", "p_lo", bufs=bufs2),
        _rnode("n1", "c0", "out0", bufs=bufs2),
    ]
    comp2 = _make_comp(lines2, bufs2, [{"id": "n0", "out": "p"},
                                       {"id": "n1", "out": "out0"}],
                       outputs=["out0"])
    proof2 = _region_proof(comp2)
    r2 = MP.plan_memory(comp2, align=64, apply=False, regions=True)
    assert proof2["unproven"]["p"] == "region_uncovered"
    assert "p" not in r2.stats["regions"]["proven"]
    assert "p" in MP.parse_plan_text(r2.plan_text).bufs


def test_regions_fail_closed_disabled_reasons() -> None:
    # backward edge
    comp = _region_base_comp(extra_lines=["edge n1 n0"])
    r = MP.plan_memory(comp, align=64, apply=False, regions=True)
    assert r.stats["regions"]["disabled_reason"] == "non_forward_edges"
    assert r.stats["regions"]["proven"] == []
    assert any(w.startswith("W_MEM_REGIONS_DISABLED") for w in r.warnings)
    assert r.plan_text == MP.plan_memory(comp, align=64, apply=False).plan_text
    # multi-output comp node field
    comp = _region_base_comp()
    comp["nodes"][0]["outs"] = ["t0", "t1"]
    r = MP.plan_memory(comp, align=64, apply=False, regions=True)
    assert r.stats["regions"]["disabled_reason"] == "multi_output_unsupported:outs"
    assert r.plan_text == MP.plan_memory(comp, align=64, apply=False).plan_text
    # non-string out
    comp = _region_base_comp()
    comp["nodes"][0]["out"] = 123
    r = MP.plan_memory(comp, align=64, apply=False, regions=True)
    assert r.stats["regions"]["disabled_reason"] == "non_string_out"
    assert r.plan_text == MP.plan_memory(comp, align=64, apply=False).plan_text
    # unknown ref
    comp = _region_base_comp()
    comp["plan"] = comp["plan"].replace("arg=tma:in0:", "arg=tma:ghost:", 1)
    r = MP.plan_memory(comp, align=64, apply=False, regions=True)
    assert r.stats["regions"]["disabled_reason"] == "unknown_refs"
    assert r.plan_text == MP.plan_memory(comp, align=64, apply=False).plan_text
    # unknown out
    comp = _region_base_comp()
    comp["nodes"][0]["out"] = "ghost"
    r = MP.plan_memory(comp, align=64, apply=False, regions=True)
    assert r.stats["regions"]["disabled_reason"] == "unknown_out"
    assert r.plan_text == MP.plan_memory(comp, align=64, apply=False).plan_text
    # arena disabled
    comp = _region_base_comp()
    r = MP.plan_memory(comp, align=64, apply=False, regions=True, share_arena=False)
    assert r.stats["regions"]["disabled_reason"] == "arena_disabled"
    assert r.plan_text == MP.plan_memory(comp, align=64, apply=False,
                                         share_arena=False).plan_text


def test_regions_self_rw_unproven() -> None:
    bufs = {
        "in0": {"size": 64, "init": "in"},
        "t0": {"size": 128, "init": "out"},
        "c0": {"size": 64, "init": "out"},
        "out0": {"size": 64, "init": "out"},
    }
    lines = [
        "buf in0 64 in",
        "buf t0 128 out",
        "subbuf c0 t0 0 64",
        "buf out0 64 out",
        # same buffer passed twice (in-place read+write) must not be proven
        _rnode("n0", "in0", "t0", "t0", bufs=bufs),
        _rnode("n1", "t0", "out0", bufs=bufs),
    ]
    comp = _make_comp(lines, bufs, [{"id": "n0", "out": "t0"},
                                    {"id": "n1", "out": "out0"}],
                      outputs=["out0"])
    proof = _region_proof(comp)
    r = MP.plan_memory(comp, align=64, apply=False, regions=True)
    rg = r.stats["regions"]
    assert proof["unproven"]["t0"] == "self_rw"
    assert "t0" not in rg["proven"]
    assert "t0" in MP.parse_plan_text(r.plan_text).bufs


def test_regions_order_edge_dedup_and_strong_edges() -> None:
    comp = _region_base_comp(extra_lines=["edge n0 n1"])
    r = MP.plan_memory(comp, align=64, apply=False, regions=True)
    rg = r.stats["regions"]
    # n0->n1 already exists; only n1->n2 is new
    assert rg["order_edges_added"] == 1
    assert r.plan_text.count("edge n0 n1") == 1
    comp2 = _region_base_comp()
    r2 = MP.plan_memory(comp2, align=64, apply=False, regions=True,
                        strong_edges=False)
    rg2 = r2.stats["regions"]
    assert rg2["order_edges_added"] == 2
    assert rg2["reuse_edges_added"] == 0
    assert r2.stats["arena"]["strong_edges"] is False


def test_regions_determinism_apply_and_graph_output_pinned() -> None:
    comp = _region_base_comp()
    a = MP.plan_memory(comp, align=64, apply=True, regions=True)
    assert comp["plan"] == a.plan_text
    assert comp["memplan"]["applied"] is True
    assert comp["memplan"]["stats"]["regions"]["enabled"] is True
    b = MP.plan_memory(_region_base_comp(), align=64, apply=False, regions=True)
    assert a.plan_text == b.plan_text
    parsed = MP.parse_plan_text(comp["plan"])
    assert "out0" in parsed.bufs and "out0" not in parsed.subs
    assert "out0" not in b.stats["regions"]["proven"]
    json.dumps(a.to_dict())


def test_compile_memplan_regions_optin() -> None:
    import xmnpu_compile as XC
    mpath = str(MODELS / "mnist.onnx")
    d0 = tempfile.mkdtemp(prefix="kc_p3_regions_c0_")
    d1 = tempfile.mkdtemp(prefix="kc_p3_regions_c1_")
    d2 = tempfile.mkdtemp(prefix="kc_p3_regions_c2_")
    r0 = XC.compile_model(mpath, precision="f16", out_dir=d0, emit_ir=False,
                          emit_plan=False, analyze_only=False)
    r1 = XC.compile_model(mpath, precision="f16", out_dir=d1, emit_ir=False,
                          emit_plan=False, analyze_only=False, memplan=True)
    r2 = XC.compile_model(mpath, precision="f16", out_dir=d2, emit_ir=True,
                          emit_plan=True, analyze_only=False, memplan=True,
                          memplan_regions=True)
    assert r0.status == "ok" and r1.status == "ok" and r2.status == "ok"
    c0, c1, c2 = r0.compiled, r1.compiled, r2.compiled
    assert c0["plan"] == _default_plan_of(r0)
    assert "memplan" not in r0.report
    assert r1.report["memplan"]["stats"]["regions"]["enabled"] is True
    assert r2.report["memplan"]["stats"]["regions"]["enabled"] is True
    assert c1["plan"] == c2["plan"]
    assert r1.report["memplan"]["stats"]["regions"]["proven_bufs"] > 0
    assert c0["bufs"] == c1["bufs"] == c2["bufs"]
    assert c0["nodes"] == c1["nodes"] == c2["nodes"]
    man1 = MP.plan_memory(copy.deepcopy(c0), apply=True)
    assert man1.plan_text == c1["plan"]
    man2 = MP.plan_memory(copy.deepcopy(c0), apply=True, regions=True)
    assert man2.plan_text == c2["plan"]
    with open(r2.plan_path, "r", encoding="utf-8") as f:
        assert f.read() == c2["plan"]
    assert r2.report["memplan"]["stats"]["plan_bytes_after"] == r2.plan_bytes
    # CLI --memplan-regions
    d3 = tempfile.mkdtemp(prefix="kc_p3_regions_cli_")
    proc = subprocess.run(
        [sys.executable, str(TOOLS / "xmnpu_compile.py"), mpath, "--precision", "f16",
         "--default-batch", "1", "--memplan-regions", "--json", "--out", d3],
        cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr[-2000:]
    doc = json.loads(proc.stdout)
    assert doc["memplan"]["stats"]["regions"]["enabled"] is True
    assert doc["memplan"]["stats"]["regions"]["proven_bufs"] > 0


def test_local_e2e_mnist_superres_regions_bitwise_same() -> None:
    for mid in ("mnist", "super_resolution"):
        if not (MODELS / (mid + ".onnx")).exists():
            continue
        base = _run_e2e_local(mid, memplan=False)
        opt = _run_e2e_local(mid, memplan=True, memplan_regions=True)
        assert base["status"] == "pass" and base["ok"] is True, (mid, base["status"])
        assert opt["status"] == "pass" and opt["ok"] is True, (mid, opt["status"], opt.get("blockers"))
        for chk in ("compile", "local", "guard", "staging", "elfs", "io_contract", "golden"):
            assert opt["checks"][chk]["ok"], (mid, chk, opt["checks"][chk])
        dev = opt["checks"].get("device") or {}
        assert dev.get("ran") is False, (mid, "must not touch device", dev)
        sb, so = base["summary"], opt["summary"]
        assert sb["plan_sha256"] != so["plan_sha256"], mid
        cb, co = sb["compare"], so["compare"]
        assert cb["pass"] and co["pass"], mid
        assert cb["max_abs"] == co["max_abs"] and cb["max_ulp"] == co["max_ulp"]
        assert cb["fail_count"] == co["fail_count"] == 0
        ob, oo = cb["outputs"], co["outputs"]
        assert len(ob) == len(oo)
        for a, b in zip(ob, oo):
            assert a["name"] == b["name"]
            assert a["max_abs"] == b["max_abs"] and a["mean_abs"] == b["mean_abs"]
            assert a["bitwise_exact"] == b["bitwise_exact"]
            assert a["test_dtype"] == b["test_dtype"]
            assert a["ref_shape"] == b["ref_shape"]
            assert a["close_frac"] == b["close_frac"]


def test_compile_memplan_slack_reads_optin() -> None:
    import xmnpu_compile as XC
    mpath = str(MODELS / "mnist.onnx")
    d0 = tempfile.mkdtemp(prefix="kc_p3_slack_c0_")
    d1 = tempfile.mkdtemp(prefix="kc_p3_slack_c1_")
    r0 = XC.compile_model(mpath, precision="f16", out_dir=d0, emit_ir=False,
                          emit_plan=False, analyze_only=False, memplan=True)
    r1 = XC.compile_model(mpath, precision="f16", out_dir=d1, emit_ir=False,
                          emit_plan=False, analyze_only=False, memplan=True,
                          memplan_slack_reads=True)
    assert r0.status == "ok" and r1.status == "ok"
    assert r0.report["memplan"]["stats"].get("slack_reads") is False
    assert r1.report["memplan"]["stats"].get("slack_reads") is True
    assert r0.report["memplan"]["stats"]["regions"].get("slack_reads") is False
    assert r1.report["memplan"]["stats"]["regions"].get("slack_reads") is True
    # default and opt-in both preserve non-target buffers; only proven count differs
    assert r1.report["memplan"]["stats"]["regions"]["proven_bufs"] >= r0.report["memplan"]["stats"]["regions"]["proven_bufs"]
    # CLI --memplan-slack-reads
    d2 = tempfile.mkdtemp(prefix="kc_p3_slack_cli_")
    proc = subprocess.run(
        [sys.executable, str(TOOLS / "xmnpu_compile.py"), mpath, "--precision", "f16",
         "--default-batch", "1", "--memplan", "--memplan-slack-reads", "--json", "--out", d2],
        cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr[-2000:]
    doc = json.loads(proc.stdout)
    assert doc["memplan"]["stats"].get("slack_reads") is True
    assert doc["memplan"]["stats"]["regions"].get("slack_reads") is True


def test_partial_payload_writes_pinned_root_cause() -> None:
    """Root cause (mobilenetv2 regions device FAIL): partial-payload writers.

    * copy2d row-gap writes (``seg_len < row``) leave padding bytes untouched;
    * gather writes ``outer*K*inner*es`` while the declared buffer is padded.

    A later reader whose TMA box covers the untouched bytes is init-dependent:
    the proof must fail closed (``needs_fresh:region_uncovered``) and keep the
    buffer top-level instead of reusing arena memory that may hold stale data.
    A reader restricted to the written payload is covered and may be packed.
    """
    def _tma(name: str, gid: int, p1: str, p2: str, p3: str, fmt: int = 1) -> str:
        return "arg=tma:%s:%d:%d:%s:%s:%s" % (name, fmt, gid, p1, p2, p3)

    # (a) copy2d row gaps: 4 rows x 64 bytes, only 48 bytes/row written.
    bufs = {
        "in0": {"size": 256, "init": "in"},
        "cw": {"size": 256, "init": "out"},
        "out0": {"size": 256, "init": "out"},
    }
    writer = "node n0 n0.elf DemoAddKernel " + " ".join([
        _tma("in0", 0, "256,1,1", "256,1,1,1", "256,1,1,1"),
        _tma("in0", 1, "256,1,1", "256,1,1,1", "256,1,1,1"),
        _tma("cw", 2, "64,4,1", "64,4,1,1", "48,1,1,1"),
        "arg=u32:0", "arg=u32:0", "arg=u32:0",
    ])
    reader_full = "node n1 n1.elf DemoAddKernel " + " ".join([
        _tma("cw", 0, "64,4,1", "64,4,1,1", "64,1,1,1"),
        _tma("cw", 1, "64,4,1", "64,4,1,1", "64,1,1,1"),
        _tma("out0", 2, "256,1,1", "256,1,1,1", "256,1,1,1"),
        "arg=u32:0", "arg=u32:0", "arg=u32:0",
    ])
    lines = ["buf in0 256 in", "buf cw 256 out", "buf out0 256 out",
             writer, reader_full]
    comp = _make_comp(lines, bufs,
                      [{"id": "n0", "out": "cw"}, {"id": "n1", "out": "out0"}],
                      outputs=["out0"])
    res = MP.plan_memory(comp, align=64, apply=False)
    st = res.stats
    assert _region_proof(comp, align=64)["unproven"].get("cw") == "region_uncovered"
    assert st["pinned_by_reason"].get("needs_fresh:region_uncovered", {}).get("count", 0) >= 1
    new = MP.parse_plan_text(res.plan_text)
    assert "cw" in new.bufs and "cw" not in new.subs
    assert "__arena0" not in new.bufs or "out0" not in new.subs

    # Covered variant: reader box == written payload (48 bytes/row).
    reader_ok = "node n1 n1.elf DemoAddKernel " + " ".join([
        _tma("cw", 0, "64,4,1", "64,4,1,1", "48,1,1,1"),
        _tma("cw", 1, "64,4,1", "64,4,1,1", "48,1,1,1"),
        _tma("out0", 2, "256,1,1", "256,1,1,1", "256,1,1,1"),
        "arg=u32:0", "arg=u32:0", "arg=u32:0",
    ])
    comp2 = _make_comp(["buf in0 256 in", "buf cw 256 out", "buf out0 256 out",
                        writer, reader_ok], bufs,
                       [{"id": "n0", "out": "cw"}, {"id": "n1", "out": "out0"}],
                       outputs=["out0"])
    res2 = MP.plan_memory(comp2, align=64, apply=False)
    assert "cw" in res2.stats["regions"]["proven"]
    assert "cw" in MP.parse_plan_text(res2.plan_text).subs

    # (b) gather padding: gather writes 1*14*224*2 = 6272 into a 7168-byte view.
    gbufs = {
        "h0": {"size": 12544, "init": "in"},
        "idx0": {"size": 56, "init": "in"},
        "v0": {"size": 7168, "init": "out"},
        "out0": {"size": 7168, "init": "out"},
    }
    gather = ("node n0 n0.elf gatherHalfTmaSt "
              "arg=tma:v0:2:0:224,14,1:224,14,1,1:224,14,1,1 "
              "arg=va:h0 arg=va:idx0 "
              "arg=u32:1 arg=u32:224 arg=u32:14 arg=u32:28 "
              "arg=u32:224 arg=u32:14 arg=u32:1 arg=u32:1")
    reader_g = "node n1 n1.elf DemoAddKernel " + " ".join([
        _tma("v0", 0, "3584,1,1", "3584,1,1,1", "3584,1,1,1", fmt=2),
        _tma("v0", 1, "3584,1,1", "3584,1,1,1", "3584,1,1,1", fmt=2),
        _tma("out0", 2, "3584,1,1", "3584,1,1,1", "3584,1,1,1", fmt=2),
        "arg=u32:0", "arg=u32:0", "arg=u32:0",
    ])
    gcomp = _make_comp(
        ["buf h0 12544 in", "buf idx0 56 in", "buf v0 7168 out",
         "buf out0 7168 out", gather, reader_g], gbufs,
        [{"id": "n0", "out": "v0"}, {"id": "n1", "out": "out0"}],
        outputs=["out0"])
    gres = MP.plan_memory(gcomp, align=64, apply=False)
    assert _region_proof(gcomp, align=64)["unproven"].get("v0") == "region_uncovered"
    gnew = MP.parse_plan_text(gres.plan_text)
    assert "v0" in gnew.bufs and "v0" not in gnew.subs


def test_slack_reads_optin_gather_proven() -> None:
    """Opt-in slack-read proof: only qualifying gather outputs become proven."""
    gather = ("node n0 n0.elf gatherHalfTmaSt "
              "arg=tma:v0:2:0:224,14,1:224,14,1,1:224,14,1,1 "
              "arg=va:h0 arg=va:idx0 "
              "arg=u32:1 arg=u32:224 arg=u32:14 arg=u32:28 "
              "arg=u32:224 arg=u32:14 arg=u32:1 arg=u32:1")
    reader_g = "node n1 n1.elf DemoAddKernel " + " ".join([
        "arg=tma:v0:2:0:3584,1,1:3584,1,1,1:3584,1,1,1",
        "arg=tma:v0:2:1:3584,1,1:3584,1,1,1:3584,1,1,1",
        "arg=tma:out0:2:2:3584,1,1:3584,1,1,1:3584,1,1,1",
        "arg=u32:0", "arg=u32:0", "arg=u32:0",
    ])
    pos_bufs = {
        "h0": {"size": 12544, "init": "in"},
        "idx0": {"size": 56, "init": "in"},
        "v0": {"size": 10368, "init": "out"},
        "out0": {"size": 10368, "init": "out"},
    }
    pos_lines = ["buf h0 12544 in", "buf idx0 56 in", "buf v0 10368 out",
                 "buf out0 10368 out", gather, reader_g]
    pos_nodes = [{"id": "n0", "out": "v0"}, {"id": "n1", "out": "out0"}]
    comp0 = _make_comp(pos_lines, pos_bufs, pos_nodes, outputs=["out0"])
    comp1 = _make_comp(pos_lines, pos_bufs, pos_nodes, outputs=["out0"])

    # default: still unproven
    r0 = MP.plan_memory(copy.deepcopy(comp0), align=64, apply=False, slack_reads=False)
    assert _region_proof(comp0, align=64)["unproven"].get("v0") == "region_uncovered"
    assert "v0" not in r0.stats["regions"]["proven"]

    # opt-in: proven
    r1 = MP.plan_memory(comp1, align=64, apply=False, slack_reads=True)
    assert "v0" in r1.stats["regions"]["proven"]
    assert "v0" in MP.parse_plan_text(r1.plan_text).subs

    # default vs opt-in: only the qualifying buffer moves into the sub-arena.
    assert "out0" in MP.parse_plan_text(r0.plan_text).bufs
    assert "out0" in MP.parse_plan_text(r1.plan_text).bufs
    assert r0.plan_text != r1.plan_text
    assert MP.plan_memory(copy.deepcopy(comp0), align=64, apply=False,
                         slack_reads=False).plan_text == r0.plan_text

    # anti-example: insufficient tail (512, not 4096)
    small_bufs = {
        "h0": {"size": 12544, "init": "in"},
        "idx0": {"size": 56, "init": "in"},
        "v0": {"size": 6784, "init": "out"},
        "out0": {"size": 6784, "init": "out"},
    }
    small_reader = reader_g.replace("3584,1,1", "6784,1,1")
    small_lines = ["buf h0 12544 in", "buf idx0 56 in", "buf v0 6784 out",
                   "buf out0 6784 out", gather, small_reader]
    comp_small = _make_comp(small_lines, small_bufs, pos_nodes, outputs=["out0"])
    assert "v0" not in MP.plan_memory(copy.deepcopy(comp_small), align=64,
                                     apply=False, slack_reads=True).stats["regions"]["proven"]

    # anti-example: non-gather producer stays unproven
    ng_bufs = {
        "h0": {"size": 12544, "init": "in"},
        "idx0": {"size": 56, "init": "in"},
        "v0": {"size": 7168, "init": "out"},
        "out0": {"size": 7168, "init": "out"},
    }
    ng_lines = ["buf h0 12544 in", "buf idx0 56 in", "buf v0 7168 out",
                "buf out0 7168 out",
                gather.replace("gatherHalfTmaSt", "DemoAddKernel"),
                reader_g]
    comp_ng = _make_comp(ng_lines, ng_bufs, pos_nodes, outputs=["out0"])
    assert "v0" not in MP.plan_memory(copy.deepcopy(comp_ng), align=64,
                                     apply=False, slack_reads=True).stats["regions"]["proven"]

    # anti-example: multiple writers to the same buffer
    multi_lines = ["buf h0 12544 in", "buf idx0 56 in", "buf v0 10368 out",
                   "buf out0 10368 out", gather,
                   gather.replace("node n0", "node n0b"), reader_g]
    multi_nodes = [{"id": "n0", "out": "v0"}, {"id": "n0b", "out": "v0"},
                   {"id": "n1", "out": "out0"}]
    comp_multi = _make_comp(multi_lines, pos_bufs, multi_nodes, outputs=["out0"])
    assert "v0" not in MP.plan_memory(copy.deepcopy(comp_multi), align=64,
                                     apply=False, slack_reads=True).stats["regions"]["proven"]


def test_slack_reads_soundness_negatives() -> None:
    """M1 soundness: unknown/full-view/self-rw/multi-writer stay unproven."""
    gather = ("node n0 n0.elf gatherHalfTmaSt "
              "arg=tma:v0:2:0:224,14,1:224,14,1,1:224,14,1,1 "
              "arg=va:h0 arg=va:idx0 "
              "arg=u32:1 arg=u32:224 arg=u32:14 arg=u32:28 "
              "arg=u32:224 arg=u32:14 arg=u32:1 arg=u32:1")
    reader_known = "node n1 n1.elf DemoAddKernel " + " ".join([
        "arg=tma:v0:2:0:3584,1,1:3584,1,1,1:3584,1,1,1",
        "arg=tma:v0:2:1:3584,1,1:3584,1,1,1:3584,1,1,1",
        "arg=tma:out0:2:2:3584,1,1:3584,1,1,1:3584,1,1,1",
        "arg=u32:0", "arg=u32:0", "arg=u32:0",
    ])
    bufs = {
        "h0": {"size": 12544, "init": "in"},
        "idx0": {"size": 56, "init": "in"},
        "v0": {"size": 10368, "init": "out"},
        "out0": {"size": 10368, "init": "out"},
    }

    # unknown kernel reader (full-view) must not be clamped into slack
    unknown_reader = "node n1 n1.elf UnknownKernel " + " ".join([
        "arg=tma:v0:2:0:3584,1,1:3584,1,1,1:3584,1,1,1",
        "arg=tma:out0:2:2:3584,1,1:3584,1,1,1:3584,1,1,1",
        "arg=u32:0", "arg=u32:0", "arg=u32:0",
    ])
    lines = ["buf h0 12544 in", "buf idx0 56 in", "buf v0 10368 out",
             "buf out0 10368 out", gather, unknown_reader]
    comp = _make_comp(lines, bufs, [{"id": "n0", "out": "v0"},
                                    {"id": "n1", "out": "out0"}], outputs=["out0"])
    assert "v0" not in MP.plan_memory(copy.deepcopy(comp), align=64,
                                     apply=False, slack_reads=True).stats["regions"]["proven"]

    # self read-write: buffer is both read and written by the same node
    self_lines = ["buf h0 12544 in", "buf idx0 56 in", "buf v0 10368 out",
                  "buf out0 10368 out",
                  gather.replace("gatherHalfTmaSt", "gatherHalfTmaSt"),
                  "node n1 n1.elf DemoAddKernel " + " ".join([
                      "arg=tma:v0:2:0:3584,1,1:3584,1,1,1:3584,1,1,1",
                      "arg=tma:v0:2:1:3584,1,1:3584,1,1,1:3584,1,1,1",
                      "arg=tma:v0:2:2:3584,1,1:3584,1,1,1:3584,1,1,1",
                      "arg=u32:0", "arg=u32:0", "arg=u32:0",
                  ])]
    self_nodes = [{"id": "n0", "out": "v0"}, {"id": "n1", "out": "v0"}]
    comp_self = _make_comp(self_lines, bufs, self_nodes, outputs=["out0"])
    # force v0 to be read by its own producer path via same buffer; region proof marks self_rw
    assert "v0" not in MP.plan_memory(copy.deepcopy(comp_self), align=64,
                                     apply=False, slack_reads=True).stats["regions"]["proven"]

    # M2: multiple writers must fail
    multi_lines = ["buf h0 12544 in", "buf idx0 56 in", "buf v0 10368 out",
                   "buf out0 10368 out", gather, gather.replace("node n0", "node n0b"),
                   reader_known]
    multi_nodes = [{"id": "n0", "out": "v0"}, {"id": "n0b", "out": "v0"},
                   {"id": "n1", "out": "out0"}]
    comp_multi = _make_comp(multi_lines, bufs, multi_nodes, outputs=["out0"])
    assert "v0" not in MP.plan_memory(copy.deepcopy(comp_multi), align=64,
                                     apply=False, slack_reads=True).stats["regions"]["proven"]

    # default behavior unchanged: slack_reads=False keeps v0 unproven
    comp_default = _make_comp(["buf h0 12544 in", "buf idx0 56 in", "buf v0 10368 out",
                               "buf out0 10368 out", gather, reader_known],
                              bufs, [{"id": "n0", "out": "v0"}, {"id": "n1", "out": "out0"}],
                              outputs=["out0"])
    r_default = MP.plan_memory(copy.deepcopy(comp_default), align=64, apply=False,
                              slack_reads=False)
    assert "v0" not in r_default.stats["regions"]["proven"]


# ---------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------

TESTS: List[Callable[[], Any]] = [
    test_parse_plan_text,
    test_parse_plan_errors,
    test_liveness_classification,
    test_readonly_and_zero_sharing,
    test_written_all_zero_const_pinned_not_shared,
    test_zero_single_buffer_not_shared,
    test_readonly_disabled_and_zero_disabled,
    test_arena_reuse_and_strong_edges,
    test_arena_alignment_4096,
    test_arena_no_strong_edges,
    test_arena_no_share_and_explicit_pin,
    test_pin_existing_subbuf_parent,
    test_read_before_write_and_no_producer_pinned,
    test_multi_producer_pinned,
    test_error_codes_and_apply_semantics,
    test_verify_rewritten_plan_tamper,
    test_liveness_monotonic_for_single_temp,
    test_cli_json_mnist,
    test_compile_optin_and_default_unchanged,
    test_local_e2e_mnist_memplan_bitwise_same,
    test_compile_memplan_other_models_guard_staging,
    test_pack_in_buffers_synthetic_basic,
    test_pack_in_buffers_exclude_errors_tamper,
    test_pack_in_buffers_real_model_guard_preflight,
    test_regions_basic_proof_and_default_unchanged,
    test_regions_partial_write_unproven,
    test_regions_union_of_writes_covered,
    test_regions_read_before_write_unproven,
    test_regions_no_writer_unproven,
    test_regions_zero_written_covered_and_read_before_write,
    test_regions_existing_subbuf_parent_nested,
    test_regions_fail_closed_disabled_reasons,
    test_regions_self_rw_unproven,
    test_regions_order_edge_dedup_and_strong_edges,
    test_regions_determinism_apply_and_graph_output_pinned,
    test_compile_memplan_regions_optin,
    test_local_e2e_mnist_superres_regions_bitwise_same,
    test_partial_payload_writes_pinned_root_cause,
    test_slack_reads_optin_gather_proven,
    test_slack_reads_soundness_negatives,
]


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="local tests for xmnpu_memplan")
    ap.add_argument("-k", "--only", default=None, help="comma-separated substrings of test names")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    tests = [(fn.__name__, fn) for fn in TESTS]
    if args.list:
        for n, _ in tests:
            print(n)
        return 0
    if args.only:
        keys = [s.strip() for s in args.only.split(",") if s.strip()]
        tests = [(n, fn) for n, fn in tests if any(k in n for k in keys)]
        if not tests:
            print("no tests match %r" % args.only, file=sys.stderr)
            return 2
    failed: List[Tuple[str, str]] = []
    t0 = time.time()
    for i, (name, fn) in enumerate(tests, 1):
        s = time.time()
        try:
            fn()
            print("PASS %2d/%d %s (%.2fs)" % (i, len(tests), name, time.time() - s))
        except Exception as exc:
            print("FAIL %2d/%d %s (%.2fs): %s: %s"
                  % (i, len(tests), name, time.time() - s, type(exc).__name__, exc))
            tb = traceback.format_exc()
            if args.verbose:
                print(tb)
            failed.append((name, tb))
    print("\n%d/%d passed in %.2fs, %d failed"
          % (len(tests) - len(failed), len(tests), time.time() - t0, len(failed)))
    if failed:
        print("\nFailures:")
        for n, tb in failed:
            print("- %s: %s" % (n, tb.strip().splitlines()[-1]))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
