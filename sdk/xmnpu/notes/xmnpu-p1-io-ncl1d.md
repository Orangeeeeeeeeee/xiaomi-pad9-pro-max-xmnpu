# P1 边界 IO：rank-3 NCL（Conv1d）pack_input/unpack_output 修复（Stage C 缺口）

日期：2026-12-26。分支 `qwen/io-ncl1d`（基线 main `54e2adc`）。仅主机/离线，未触设备/NPU/adb。

## 问题

`tools/xmnpu_lowering.py` 的 `_io_entry` 对 rank-3 `ncl1d` 缓冲发出
`logical_layout="NCL"`、`logical_shape=[N,C,L]`、`physical_shape=[N,1,L,Cp]`、
`physical_layout="NHWC"`、`channel_pad=Cp` 的 io_entry（Conv1d 图输入/输出）。
但主机侧边界辅助函数 `pack_input`/`unpack_output` 对 `len(lshape)==3` 一律按
`N,L,C` 的 NLC（`logical_layout="linear"`）处理，未识别 `"NCL"`：

- `pack_input` 把 `[N,C,L]` 当 `[N,L,C]` 直接写入 `[N,L,Cp]`，维度解释错误；
- `unpack_output` 同样按 `[N,L,Cp]` reshape，无法还原 NCL 输出。

后果：NCL 图（Conv1d/ConvTranspose1d，及未来 Pool1d）的输入 staging 与输出解包
只能靠测试内手动 transpose 绕过（`tools/test_xmnpu_onnx_conv1d.py` 的
`phys[:,0,:,:C] = x.transpose(0,2,1)` 即此缺口的手动等价物）。Conv1d 笔记与
Pool1d 规划中提到的 "Stage C 缺口" 即指此处。

## 修复语义

`pack_input`（rank-3，`logical_layout=="NCL"`）：

- 逻辑输入 `[N,C,L]`（f32 或 f16；内部统一 `np.asarray(arr, np.float32)`）
  → 物理 `[N,1,L,Cp]` f16 字节（NHWC，通道维最后）；
- 实现：`np.transpose(a, (0,2,1))` 得 `[N,L,C]`，写入 `phys[:,0,:,:C]`，
  `.astype(np.float16)` 保持原 dtype 转换语义；返回 uint8 1D 字节数组
  （`phys.astype("<f2").tobytes()`），长度 `N*1*L*Cp*2`；
- `Cp-C` 补零列保持 0 bytes，unpack 时忽略。

`unpack_output`（rank-3，`logical_layout=="NCL"`）：

- 物理字节按 `[N,1,L,Cp]` reshape（`<f2`），取 `phys[:,0,:,:C]`，
  `transpose (0,2,1)` 回 `[N,C,L]`，`np.ascontiguousarray` 后为 f32。

判定与兼容：

- 仅当 `io_entry.get("logical_layout") == "NCL"` 走新分支；
  rank-3 NLC（`"linear"` 或旧 io_entry 无该字段）行为逐字节不变；
- rank-4 NCHW/NHWC、rank-2 NC、int32/int64/u8/i8 路径完全不变；
- 新增 `_ncl_rank3(io_entry, lshape)` 校验：`channel_pad < channel_logical`
  或 `physical_shape != [N,1,L,Cp]`（entry 被误标，如 NLC 标成 NCL）→
  清晰 `ValueError`，不崩溃；
- `logical_shape`/`channel_pad` 缺失由 KeyError 改为清晰 `ValueError`
  （仅影响错误消息类型，正常 entry 行为不变）。

边界：N=1 与 N>1、任意 L、C 不对齐（Cp>C）均正确；L=0/C=0 退化形状不崩溃
（空数组往返）；f16 输入与 f32 输入打包逐位一致（f16→f32→f16 无损）。

## NCL vs NLC 区分（勿混淆）

| | rank-3 NCL（Conv1d） | rank-3 NLC（linear） |
|---|---|---|
| logical_layout | `"NCL"` | `"linear"` 或缺失 |
| logical_shape | `[N,C,L]` | `[N,L,C]` |
| physical_shape | `[N,1,L,Cp]`（rank-4 NHWC） | `[N,L,Cp]`（rank-3） |
| physical_layout | `"NHWC"` | `"linear"` |
| pack | transpose(0,2,1) 写 `phys[:,0,:,:C]` | 直接写 `phys[:,:,:C]` |

两者通道维位置不同（NCL 通道在中间、NLC 通道在最后），误判会导致数据错排。
判定只认 `logical_layout=="NCL"` 精确字符串，不会误判 NLC。

## 测试

新增 `tools/test_xmnpu_io_ncl1d.py`（自包含，52 项全过）：

- 真实 Conv1d ONNX lowerer 产生 NCL io_entry（断言字段），pack 字节数
  `N*1*L*Cp*2`、与独立 numpy 转置+补零参考逐位相等（f16）、padding 区 0 bytes、
  unpack 回 `[N,C,L]` 与 f16 量化输入逐位一致；
- 实际 staged 路径：`pack_input` 结果写入 legacy IR init hex →
  `xmnpu_graph_compiler.compile_graph/interpret` → `unpack_output`，与手动
  staging（conv1d 测试方式）逐位一致，且对 numpy fp32 Conv1d 参考 max_abs≈1.8e-3；
- N=1/N=2、对齐 C=16（Cp==C）与不对齐 C=5（Cp=16>C）、L∈{1,4,13}、
  种子随机/非对称/极端值（±100、1e-4）、NaN/inf 位模式保持；
- 手工构造 Pool1d 等价 NCL entry（Pool1d Stage A lowering 不在本基线，
  字段镜像 ncl1d `_io_entry` 契约并经真实 Conv1d 图验证）；
- 回归：rank-3 NLC（含缺 `logical_layout` 字段）、rank-4 NCHW/NHWC、rank-2 NC
  逐位不变；
- 负例：shape 不匹配、rank 5/1、NCL 误标 physical_shape、Cp<C、缺字段、
  unpack 同类错误 → 全部清晰 `ValueError`。

回归证据（本分支基线 `54e2adc`，`tools/mlvenv/bin/python`）：

- `test_xmnpu_ir.py` 36/36；
- `test_xmnpu_lowering.py` 311/311（夹具 `models/prepared`、
  `models/golden/mnist.npz` 临时只读链接自主仓，跑后已删除）；
- `test_xmnpu_onnx_conv1d.py` 13/13；`test_xmnpu_onnx_conv1d_batch.py` 19/19；
- `test_xmnpu_onnx_conv_batch.py` 15/15；`test_xmnpu_p1_conv_diagnostics.py` 6/6；
- `test_xmnpu_p1_lowering_extra.py` 65/65（embedding_lookup 夹具临时链接，跑后删除）；
- `test_xmnpu_convtranspose.py` 33/33；`test_xmnpu_onnx_convtranspose_batch.py` 24/24；
- `test_xmnpu_onnx_pool1d.py`：**基线不存在**（Pool1d Stage A 正在 Round82 集成），
  按任务说明跳过；本测试不依赖 Round82 新函数，Pool1d 字段以手工构造覆盖。

## 限制 / 跟进项

- 仅主机侧边界辅助函数；未改 lowering 算法、张量布局策略、设备路径；
- 未做真机验证（本任务无设备权限）；staged 路径经 legacy interpret 仿真验证；
- Pool1d 真图 io_entry 待 Round82 Stage A 合入后可用真实 lowerer 复验
  （当前以手工构造 entry 覆盖，字段契约与 Conv1d ncl1d 一致）；
- 文档/SDK 同步留待集成轮。