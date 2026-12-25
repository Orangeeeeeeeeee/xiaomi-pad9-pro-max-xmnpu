# P1 ScatterElements constant-index MVP（host/offline）

- 日期：2026-12-25
- 分支/worktree：`ice/scatterelements-mvp` @ `/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/ice_scatterelements_mvp`（基线 `a61a8d0`）
- 任务：`Timeline: tree=tree-0660ddd2eb4d0074`（lead 派发：ScatterElements 常量索引 host MVP）
- 约束：仅主机/离线；不触设备/adb/su/NPU；不 push；不改主仓/其他 worktree/Round63 前文档同步文件；不恢复/修改已暂停的 ScatterND lowering 任务。

## 范围（MVP）

- 仅 ONNX `ScatterElements`（`ScatterND` 保持既有 host MVP 不变）。
- `reduction` 缺省或 `"none"`；其他 reduction（add/mul/max/min）拒绝 `E_SCATTER_REDUCTION_UNSUPPORTED`。
- `indices` 必须是 initializer / folded const，dtype=`int64`（非 int64 拒绝 `E_DTYPE`；动态/运行时 indices 拒绝 `E_SCATTER_DYNAMIC_INDEX`）。
- `data/indices/updates` 全静态 shape；`indices.shape == updates.shape`；`rank(indices) == rank(updates) == rank(data) >= 1`；输出 shape=`data.shape`。
- `axis` attr 默认 0，按 rank 归一化（支持负 axis）；axis 越界拒绝 `E_ATTR_VALUE`。
- dtype：与 ScatterND 一致的 IR/host interpret 数值集合（`f32,f16,i32,i64,i16,i8,u8,u16,u32,u64,bool`）；data/updates dtype 必须一致（不匹配 `E_DTYPE`）。
- ONNX 约束：除 `axis` 外所有维度 `i` 要求 `indices.shape[i] <= data.shape[i]`（超出报 `E_SHAPE_INFER`，importer 与 IR interpret 均 fail-closed，不抛原生 IndexError）。
- 负 indices 按对应轴 dim 归一化；归一化后越界拒绝 `E_INDEX_OOB`（含 coord/axis/index/dim）。
- `reduction=none` 下规范化后的重复目标坐标元组拒绝 `E_SCATTER_DUPLICATE_INDEX`（保守，避免静默非确定性）。
- 非法 shape/rank/不支持项给出清晰结构化 `XmnpuError`，禁止静默截断/忽略属性。

## 语义（host IR interpret）

`Graph.interpret` 对 `ScatterElements` 执行：拷贝 `data`，按 `axis` 对每个元素坐标读取 `indices`（先负索引归一化并检查越界/重复目标），将 `updates` 写入目标坐标；输出 dtype/shape 与 data 一致。测试中与 `onnx.reference.ReferenceEvaluator` 对拍（可用时）；同时有独立 numpy 参考实现对拍。

## 实现

- `tools/xmnpu_onnx_importer.py`：新增 `_op_ScatterElements`（属性/输入/dtype/shape/axis/const-indices/负索引归一化/OOB/重复目标校验；输出 shape=data.shape；attrs 固化 `axis`/`reduction="none"`）；移除 `_UNSUPPORTED_HINTS` 中 ScatterElements 的“未支持”陈旧提示。
- `tools/xmnpu_ir.py`：`EXTRA_OPS`/`OP_CATEGORY` 注册 `ScatterElements`（index）；`Graph.interpret` 新增 `ScatterElements` host 执行路径（int64/shape/axis/OOB/duplicate 检查 + 写入）。
- `tools/xmnpu_lowering.py`：`ScatterElements` 显式 fail-closed `E_LOWERING`（说明 host IR/importer MVP 存在但无 device/kernel/runtime scatter ABI）；不崩溃/不静默。
- `tools/test_xmnpu_onnx_scatter_elements.py`：新增正例（rank2/3、axis 0/1、负 axis、负 indices、f32/f16/i32/u8、非轴维小于 data）与负例（动态 indices、reduction!=none、非 int64 indices、shape/rank 不匹配、非轴维超 data、axis 非法、OOB、重复目标）及 lowering fail-closed；含 IR interpret 非轴维超界 fail-closed（非 IndexError）回归。
- `tools/test_xmnpu_ir.py`：注册表计数更新为 78（含 ScatterElements），断言 ScatterElements 已注册且不可 lowering。
- `tools/test_xmnpu_onnx_scatter.py`：将旧“ScatterElements 仍 unsupported”用例更新为“ScatterElements const-index MVP 已支持但动态 indices 仍拒绝”，保持 ScatterND 12/12 语义覆盖不退化。

## 诊断（结构化 XmnpuError）

- `E_SCATTER_DYNAMIC_INDEX`：indices 不是 compile-time const initializer/folded const。
- `E_DTYPE`：indices 非 int64；data/updates dtype 不匹配；data dtype 不在 MVP 集合。
- `E_SCATTER_REDUCTION_UNSUPPORTED`：reduction 非 `none`。
- `E_ATTR_VALUE`：axis 越界（或属性非法）。
- `E_SHAPE_INFER`：rank/shape 非静态或不满足 `indices.shape == updates.shape`、rank 相等、或 `indices.shape[i] <= data.shape[i] (i!=axis)` 等约束。
- `E_INDEX_OOB`：负索引归一化后越界（带 coord/axis/index/dim）。
- `E_SCATTER_DUPLICATE_INDEX`：reduction=none 下重复目标坐标元组。
- `E_LOWERING`：ScatterElements 到达 plan lowering 时显式 fail-closed（host MVP only，无 device scatter ABI/kernel）。

## 限制 / 未实现

- 仅主机 importer + IR interpret MVP；**不支持 plan lowering / NPU device 执行 / scatter runtime ABI / kernel / ELF**。
- 不支持 `reduction=add/mul/max/min`、动态 indices、非 int64 indices、非静态 shape、indices/updates 与 data rank/shape 规则不符的情况。
- 不支持 `Scatter`（旧名）/`ScatterND` 之外的其他 scatter 变体扩展；`GatherND/GatherElements` 仍按现状。
- duplicate 在 `reduction=none` 下被拒绝（ONNX 对 none+duplicate 未定义，MVP 保守拒绝）。
- 未改 guard/preflight/阈值/默认行为；未新增 ELF/alias/kernel/runtime；未跑全量重型套件（留给集成轮）。

## 复现（host-only）

```bash
cd "/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/ice_scatterelements_mvp"
export TMPDIR="/vol1/1000/DeepSeek 工作区/xmnpu_worktrees/.tmp_scatterelements"
mkdir -p "$TMPDIR"
export PYTHONPYCACHEPREFIX="$TMPDIR/pyc"

tools/mlvenv/bin/python -m py_compile tools/xmnpu_ir.py tools/xmnpu_onnx_importer.py tools/xmnpu_lowering.py \
  tools/test_xmnpu_onnx_scatter_elements.py tools/test_xmnpu_onnx_scatter.py tools/test_xmnpu_ir.py

tools/mlvenv/bin/python -u tools/test_xmnpu_onnx_scatter_elements.py   # 13/13
tools/mlvenv/bin/python -u tools/test_xmnpu_onnx_scatter.py            # 12/12
tools/mlvenv/bin/python -u tools/test_xmnpu_ir.py                      # 36/36
tools/mlvenv/bin/python -u tools/test_xmnpu_lowering.py                # 311/311（需 models/prepared+golden mnist 夹具，本 worktree 已链接）
```
