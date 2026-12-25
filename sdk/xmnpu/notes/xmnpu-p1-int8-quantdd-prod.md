# xmnpu P1 int8 per-tensor QDQ quant：近似路径切换为严格 DD 内核（主机侧）

## 实现摘要

- `tools/xmnpu_onnx_int8.py:lower_native_qdq` 的 quant 分支默认改走严格 DD 内核
  `int8_quant_dd.elf`（u8）：新增 `quant_dd_u8` 原生节点 + 复制的 zp 行缓冲 +
  密集→紧凑 `copy2d` 裁剪；dequant 路径保持原有语义。保留近似路径，可通过
  `use_dd=False` / `approx=True` / `strict_dd=False` / `quant_mode="approx"` 显式开启
  （A/B 用）。
- `tools/xmnpu_graph_compiler.py`：新增 `quant_dd_u8` 的主机编译分支（x/zp/y TMA、
  `n_blocks` dispatch、`ih/il` 内联、`traversal=0`、`shared=0x20000`）与解释器分支
  （调用 `xmnpu_int8_quant_dd.simulate_quant`，严格 DD）。
- `tools/xmnpu_int8_quant_dd.py`：新增 `make_gc_node` 辅助；`inv2` 对
  `scale=0/inf/nan` 做 IEEE 边界处理，不抛异常。
- `tools/xmnpu_guard.py`、`tools/xmnpu_kgraph_bundle.py`、`tools/xmnpu_e2e_model.py`：
  显式注册 `int8_quant_dd.elf` alias 与已 pin 的 SHA
  `35ad9ba5e9e0eb0cdef65abdf7e92e1b1ae4db64b2d3f6bac4d5bb0622fc9073`。

## 测试结果

- `tools/test_xmnpu_int8_quant_dd.py`：PASS（ELF SHA、recipe/sim/gold 逐位、19 真实节点
  1,120,576 元素 0 mismatch、反例、压力测试）。
- `tools/test_xmnpu_int8_qdq.py`：PASS（6 tests）。
- `tools/test_xmnpu_int8_graph_compile.py`：PASS（14 tests）；full-graph mobile/shuffle
  plan 已重编，SHA/字节数更新为有意语义变更。
- `tools/test_xmnpu_guard.py`：PASS（209 tests）。
- `tools/test_xmnpu_preflight.py`：PASS（65 tests）。
- `tools/test_xmnpu_compile.py` / `test_xmnpu_ir.py` / `test_xmnpu_lowering.py` /
  `test_xmnpu_passes.py`：PASS。
- `artifacts/xmnpu/qa/run_local_tests.py`：26/26 PASS。

## 复现命令

```bash
cd /tmp/free_eval/beam_int8_quantdd
tools/mlvenv/bin/python tools/test_xmnpu_int8_quant_dd.py
tools/mlvenv/bin/python tools/test_xmnpu_int8_qdq.py
tools/mlvenv/bin/python tools/test_xmnpu_int8_graph_compile.py
tools/mlvenv/bin/python tools/test_xmnpu_guard.py
tools/mlvenv/bin/python tools/test_xmnpu_preflight.py
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py
```

## 限制与残留风险

- 仅主机侧离线验证，未触设备/ADB/NPU；真机验收仍待后续。
- 历史 int8_quant_dd 设备 probe 证据来自更早离线/设备探针记录，不属于本次集成运行；本次未重验设备，不能声称 device proven。
- 两套 int8 计划中的 `build_slice`（`tools/xmnpu_int8_qdq.py`）仍使用近似的
  `quant.elf` 路径，未切换到严格 DD；如需全量一致，需单独重编该切片并更新
  `test_xmnpu_int8_qdq.py` 期望。
- `scale=0/-0` 等退化输入按 IEEE/内核 clamp 路径给出确定结果，不保证与
  `gold_quant` 的数学语义一致（量化 scale 为 0 本即非法）。
- 未新增 ELF，未修改现有内核字节；仅注册已有 `int8_quant_dd.elf`。
