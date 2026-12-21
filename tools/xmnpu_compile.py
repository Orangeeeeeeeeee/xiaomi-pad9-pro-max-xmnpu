#!/usr/bin/env python3
"""xmnpu_compile — xmnpu 通用 NPU 编译器 CLI / Python API（P0）。

流程：ONNX -> IR v2（xmnpu_onnx_importer）-> 诊断 -> 现有 P0 lowering（xmnpu_onnx_min）-> xmnpu 图编译器
（xmnpu_graph_compiler.compile_graph）-> plan（.xkg）。P0 阶段只有现有 11 个可 lowering 算子；其它 IR v2
合法算子会得到结构化 E_LOWERING 诊断（退出码 3），不会崩溃。

用法：
  tools/mlvenv/bin/python tools/xmnpu_compile.py model.onnx --out build/foo
  tools/mlvenv/bin/python tools/xmnpu_compile.py model.onnx --analyze-only --emit-ir
  tools/mlvenv/bin/python tools/xmnpu_compile.py model.onnx --shape input=1x3x224x224 --precision f16
退出码：0 成功；2 导入/IR/校验/诊断错误；3 IR 合法但 lowering 尚不支持（P1 待补算子）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

_TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from xmnpu_ir import Diagnostic, Graph, XmnpuError, canonical_dtype  # noqa: E402
from xmnpu_onnx_importer import (  # noqa: E402
    implemented_ops,
    import_onnx,
    lowerable_diagnostics,
    parse_default_dims,
    parse_shape_spec,
    to_legacy_ir,
)

VALID_PRECISIONS = ("auto", "f32", "f16", "i8", "u8")
TOOL_VERSION = "0.1-p0"
EXIT_OK = 0
EXIT_ERROR = 2
EXIT_LOWERING_UNSUPPORTED = 3


@dataclass
class CompileResult:
    model: str
    status: str  # ok | lowering_unsupported | analyze_only
    graph: Graph
    precision: str
    diagnostics: List[Diagnostic] = field(default_factory=list)
    ir_path: Optional[str] = None
    plan_path: Optional[str] = None
    out_dir: Optional[str] = None
    plan_bytes: int = 0
    outputs_fnv64: Dict[str, str] = field(default_factory=dict)
    report: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return self.report


def _shape_arg(shape: Any) -> Any:
    if shape is None:
        return None
    if isinstance(shape, dict):
        return {k: tuple(v) for k, v in shape.items()}
    if isinstance(shape, str):
        return parse_shape_spec(shape)
    raise XmnpuError("E_SHAPE_INFER", f"unsupported shape argument type: {type(shape).__name__}")


def _dims_arg(default_dims: Any) -> Any:
    if default_dims is None:
        return None
    if isinstance(default_dims, dict):
        return {str(k): int(v) for k, v in default_dims.items()}
    if isinstance(default_dims, str):
        return parse_default_dims(default_dims)
    raise XmnpuError("E_SHAPE_INFER", f"unsupported default_dims type: {type(default_dims).__name__}")


def _graph_report(g: Graph) -> Dict[str, Any]:
    meta = g.metadata or {}
    inputs = []
    for name in g.inputs:
        v = g.value(name)
        inputs.append({"name": name, "dtype": v.dtype, "shape": list(v.shape)})
    outputs = []
    for name in g.outputs:
        v = g.value(name)
        outputs.append({"name": name, "dtype": v.dtype, "shape": list(v.shape)})
    ops: Dict[str, int] = {}
    for nd in g.nodes:
        ops[nd.op] = ops.get(nd.op, 0) + 1
    return {
        "name": g.name,
        "ir_version": meta.get("ir_version"),
        "opset": g.opset,
        "nodes": len(g.nodes),
        "values": len(g.values),
        "constants": sum(1 for v in g.values.values() if v.const is not None),
        "ops": dict(sorted(ops.items())),
        "inputs": inputs,
        "outputs": outputs,
        "fold": meta.get("fold"),
    }


def compile_model(
    model_path: str,
    *,
    shape: Any = None,
    default_batch: Optional[int] = None,
    default_dims: Any = None,
    precision: str = "auto",
    out_dir: Optional[str] = None,
    emit_ir: bool = True,
    emit_plan: bool = True,
    analyze_only: bool = False,
    strict_lowering: bool = False,
    run_reference: bool = False,
    fold_constants: bool = True,
    input_hex: Optional[Dict[str, str]] = None,
) -> CompileResult:
    """编译 ONNX 模型到 xmnpu IR/plan（P0 骨架）。

    导入/校验失败抛 XmnpuError；IR 合法但存在尚无 lowering 的算子时返回
    status='lowering_unsupported' + diagnostics（strict_lowering=True 则抛 E_LOWERING）。
    """
    if precision not in VALID_PRECISIONS:
        raise XmnpuError("E_DTYPE", f"unsupported --precision {precision!r}",
                         hint="valid: " + ", ".join(VALID_PRECISIONS))
    model_path = os.fspath(model_path)
    if not os.path.isfile(model_path):
        raise XmnpuError("E_MODEL_PARSE", f"model file not found: {model_path!r}")

    t0 = time.time()
    graph = import_onnx(
        model_path,
        shape=_shape_arg(shape),
        default_batch=default_batch,
        default_dims=_dims_arg(default_dims),
        fold_constants=fold_constants,
        verify=True,
    )
    diags = lowerable_diagnostics(graph)
    result = CompileResult(
        model=model_path,
        status="analyze_only" if analyze_only else "ok",
        graph=graph,
        precision=precision,
        diagnostics=list(diags),
    )

    if out_dir:
        out_dir = os.fspath(out_dir)
        os.makedirs(out_dir, exist_ok=True)
        result.out_dir = out_dir
    if emit_ir and out_dir:
        result.ir_path = os.path.join(out_dir, "ir_v2.json")
        graph.save(result.ir_path)

    report: Dict[str, Any] = {
        "tool": "xmnpu_compile",
        "version": TOOL_VERSION,
        "model": model_path,
        "precision": precision,
        "precision_note": "P0 阶段不做 dtype 转换；计算精度由 lowering/内核决定（现有 P0 lowering: f16/i8）",
        "graph": _graph_report(graph),
        "diagnostics": [d.to_dict() for d in diags],
        "ir_path": result.ir_path,
        "analyze_only": analyze_only,
    }

    if analyze_only:
        result.report = report
        result.report["status"] = result.status
        result.report["elapsed_s"] = round(time.time() - t0, 4)
        return result

    if diags:
        if strict_lowering:
            raise XmnpuError.from_diagnostics(
                diags, f"graph has {len(diags)} op(s) without P0 lowering")
        result.status = "lowering_unsupported"
        report["status"] = result.status
        report["lowering"] = {
            "supported": False,
            "unsupported_ops": sorted({d.op for d in diags if d.op}),
            "unsupported_nodes": len(diags),
            "hint": "这些算子已进入 IR v2；P1 需实现通用 lowering/内核后即可编译。",
        }
        result.report = report
        result.report["elapsed_s"] = round(time.time() - t0, 4)
        return result

    # P0 legacy lowering
    try:
        ir = to_legacy_ir(graph, onnx_source=model_path, input_hex=input_hex)
    except XmnpuError:
        raise
    except Exception as exc:
        raise XmnpuError("E_LOWERING", f"legacy lowering failed: {type(exc).__name__}: {exc}") from exc

    from xmnpu_graph_compiler import compile_graph, interpret  # late import

    try:
        comp = compile_graph(ir)
    except Exception as exc:
        raise XmnpuError("E_LOWERING", f"graph compile failed: {type(exc).__name__}: {exc}") from exc

    result.plan_bytes = len(comp["plan"])
    report["lowering"] = {
        "supported": True,
        "legacy_ops": ["Add", "Sub", "Mul", "Min", "Max", "Neg", "Abs", "Relu", "Conv",
                       "QLinearConv", "QuantizeLinear", "DequantizeLinear", "Gather", "Slice", "Identity"],
        "plan_bytes": result.plan_bytes,
        "num_bufs": len(comp.get("bufs", {})),
    }
    if out_dir:
        if emit_plan:
            result.plan_path = os.path.join(out_dir, "plan.xkg")
            with open(result.plan_path, "w", encoding="utf-8") as f:
                f.write(comp["plan"])
            # expected 摘要（interpret 参考）
            if run_reference:
                env = interpret(ir, comp)
                for name in ir.get("outputs", []):
                    data = env[name].tobytes()
                    result.outputs_fnv64[name] = _fnv64(data)
    report["plan_path"] = result.plan_path
    if result.outputs_fnv64:
        report["outputs_fnv64"] = result.outputs_fnv64
    report["status"] = result.status
    report["elapsed_s"] = round(time.time() - t0, 4)
    result.report = report
    return result


def _fnv64(data: bytes) -> str:
    h = 0xcbf29ce484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return "%016x" % h


def _print_human(res: CompileResult, as_json: bool) -> None:
    if as_json:
        print(json.dumps(res.report, indent=2, ensure_ascii=False))
        return
    rep = res.report
    g = rep["graph"]
    print(f"[xmnpu_compile] model={rep['model']} status={rep['status']} precision={rep['precision']}")
    print(f"  graph: opset={g['opset']} nodes={g['nodes']} values={g['values']} constants={g['constants']}")
    print("  inputs : " + ", ".join(f"{i['name']}:{i['dtype']}{i['shape']}" for i in g["inputs"]))
    print("  outputs: " + ", ".join(f"{o['name']}:{o['dtype']}{o['shape']}" for o in g["outputs"]))
    if rep.get("ir_path"):
        print(f"  IR v2  : {rep['ir_path']}")
    if res.diagnostics:
        print(f"  diagnostics ({len(res.diagnostics)}):")
        for d in res.diagnostics[:20]:
            print("   ", d)
        if len(res.diagnostics) > 20:
            print(f"    ... and {len(res.diagnostics) - 20} more")
    if rep.get("lowering", {}).get("supported"):
        print(f"  lowering: ok, plan={rep['lowering']['plan_bytes']} B -> {rep.get('plan_path')}")
    elif "lowering" in rep:
        print(f"  lowering: unsupported ({', '.join(rep['lowering'].get('unsupported_ops', []))})")
    print(f"  elapsed: {rep.get('elapsed_s')} s")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="xmnpu_compile",
        description="xmnpu 通用 NPU 编译器（P0）：ONNX -> IR v2 -> 诊断 -> plan")
    ap.add_argument("model", help="input .onnx model path")
    ap.add_argument("--shape", action="append", default=[], metavar="NAME=DX...",
                    help="静态 shape 绑定（可重复），如 --shape input=1x3x224x224")
    ap.add_argument("--default-batch", type=int, default=None,
                    help="绑定动态维符号 'batch'")
    ap.add_argument("--default-dims", action="append", default=[], metavar="SYM=INT",
                    help="绑定未定符号维（可重复），如 --default-dims seq=128")
    ap.add_argument("--precision", default="auto", choices=VALID_PRECISIONS,
                    help="目标精度（P0 仅记录，不做 dtype 转换）")
    ap.add_argument("--out", metavar="DIR", help="输出目录（ir_v2.json / plan.xkg / report.json）")
    ap.add_argument("--analyze-only", action="store_true", help="仅导入/校验/诊断，不 lowering")
    ap.add_argument("--emit-ir", action="store_true", help="写 IR v2 JSON（默认在 --out 下自动写）")
    ap.add_argument("--no-plan", action="store_true", help="不写 plan.xkg")
    ap.add_argument("--strict-lowering", action="store_true",
                    help="存在未 lowering 算子时以错误退出（退出码 2）")
    ap.add_argument("--reference", action="store_true", help="用 interpret 生成 outputs fnv64 参考")
    ap.add_argument("--no-fold", action="store_true", help="关闭常量折叠")
    ap.add_argument("--json", action="store_true", help="机器可读 JSON 输出（stdout）")
    ap.add_argument("--report", metavar="FILE", help="另存 report JSON 文件")
    args = ap.parse_args(argv)

    shape_arg: Any = None
    if args.shape:
        merged = {}
        try:
            for item in args.shape:
                part = parse_shape_spec(item)
                for k, v in part.items():
                    if k in merged:
                        raise XmnpuError("E_SHAPE_INFER", f"duplicate --shape binding for {k!r}")
                    merged[k] = v
        except XmnpuError as exc:
            print(exc.format(), file=sys.stderr)
            return EXIT_ERROR
        shape_arg = merged
    dims_arg: Any = None
    if args.default_dims:
        merged_d = {}
        try:
            for item in args.default_dims:
                merged_d.update(parse_default_dims(item))
        except XmnpuError as exc:
            print(exc.format(), file=sys.stderr)
            return EXIT_ERROR
        dims_arg = merged_d

    try:
        res = compile_model(
            args.model,
            shape=shape_arg,
            default_batch=args.default_batch,
            default_dims=dims_arg,
            precision=args.precision,
            out_dir=args.out,
            emit_ir=True,
            emit_plan=not args.no_plan,
            analyze_only=args.analyze_only,
            strict_lowering=args.strict_lowering,
            run_reference=args.reference,
            fold_constants=not args.no_fold,
        )
    except XmnpuError as exc:
        if args.json:
            print(json.dumps(exc.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(exc.format(), file=sys.stderr)
            for d in exc.diagnostics[1:]:
                print("  " + str(d), file=sys.stderr)
        if args.report:
            try:
                with open(args.report, "w", encoding="utf-8") as f:
                    json.dump(exc.to_dict(), f, indent=2, ensure_ascii=False)
            except OSError:
                pass
        return EXIT_ERROR
    except Exception as exc:  # unexpected -> E_INTERNAL diagnostic, never a traceback dump only
        err = XmnpuError("E_INTERNAL", f"{type(exc).__name__}: {exc}")
        if args.json:
            print(json.dumps(err.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(err.format(), file=sys.stderr)
        return EXIT_ERROR

    if args.report:
        try:
            with open(args.report, "w", encoding="utf-8") as f:
                json.dump(res.report, f, indent=2, ensure_ascii=False)
        except OSError as exc:
            print(XmnpuError("E_INTERNAL", f"cannot write report {args.report!r}: {exc}").format(),
                  file=sys.stderr)
            return EXIT_ERROR
    if res.out_dir:
        try:
            with open(os.path.join(res.out_dir, "compile_report.json"), "w", encoding="utf-8") as f:
                json.dump(res.report, f, indent=2, ensure_ascii=False)
        except OSError:
            pass
    _print_human(res, args.json)
    if res.status == "lowering_unsupported":
        return EXIT_LOWERING_UNSUPPORTED
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
