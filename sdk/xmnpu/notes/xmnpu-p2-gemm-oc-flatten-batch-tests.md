# Q64：Route A stock GEMM OC>64 flatten/batch 主机数值测试

## 背景
Q61（main b57bb37）新增 `_emit_gemm_stock_conv`（`tools/xmnpu_lowering.py:6667`）：OC≤64 或 OW%16==0 原样 stock；OC>64 输入宽度右零填充到 align16、stock conv 物理宽 W 加宽、copy2d 切回逻辑列；三调用点 flatten `:7593`、rank-2 `:7663`、batch `:7889`。Q61 测试（`tools/test_xmnpu_gemm_oc_bundle.py`，23 项）主要覆盖 rank-2 数值与几何守卫；Q62/Q63 复核指出 P2：flatten/batch 的 OC>64 无数值 interpret 测试（仅几何/守卫断言）。本任务补齐，主机离线、不触设备、不改生产代码。

## 新增测试
`tools/test_xmnpu_gemm_oc_flatten_batch.py`（新文件，34 断言全 PASS）。容差 Path C atol/rtol=2e-2，fp64 独立参考，f16 interpret。

### flatten（rank-4 NCHW [1,C,H,W]→Reshape[1,C*H*W]→MatMul→[1,N]，`:7593`）
- OC>64：C=64,H=4,W=4,N=128（K=1024）max_abs=0.000361；C=32,H=4,W=4,N=128（K=512）max_abs=0.000274。全窗 conv KH=pH,KW=pW（方窗），OW=1→宽填充物理 W=pW+15=19、KW=4、pad=0、conv_width_pad=1、conv_stock=1、gemm_fused_conv=1，note 含 width-padded；bundle PASS。
- OC≤64 对照：C=64,H=4,W=4,N=64 max_abs=0.000245，W=4 无填充（conv_width_pad=0），bundle PASS。
- 非方窗（限制）：C=64,H=2,W=8,N=80 回退 convgen（KH≠KW 抛 _NeedConvGen，`:6692`），数值仍 PASS max_abs=0.000242，bundle PASS。

### batch（3D MatMul A[B,M,K]×B→[B,M,N]，`_lower_matmul_batch:7715`，调用 `:7889`）
- OC>64 共享 B：B=2,M=4,K=64,N=128 max_abs=0.000130；K=256 max_abs=0.000246。逐 batch 1x1 conv H=M,W=1,KW=1，OW=1→宽填充 W=16、conv_width_pad=B=2；bundle PASS。
- OC>64 rank-3 B [B,K,N] 逐 batch 权重：max_abs=0.000130，W=16，bundle PASS。
- OC>64 rank-2 A 广播：a[4,64]×w[2,64,128]→[2,4,128] max_abs=0.000114，W=16，bundle PASS。
- OC≤64 对照：B=2,M=4,K=64,N=64 max_abs=0.000109，W=1 无填充，bundle PASS。

### 守卫未削弱
`check_convsplit_geometry` 仍拒绝 OC>64/OW%16!=0（flatten W=4、batch W=1 unsafe），接受宽填充 align16(OW)（flatten W=19、batch W=16 safe）；OC≤64 OW=1 仍 safe（task-54）。

## 限制与后续
1. flatten 全窗 stock 需方窗（KH==KW）；非方窗回退 convgen（数值仍正确）。
2. flatten OC>64 宽填充计算 align16(OW)=16 列（15 列浪费），性能开销，正确性不受影响。
3. flatten 全窗 conv 融合当前要求 N=1（`:7579-7581`），batch M>1 的 flatten 不支持。
4. 均为主机 interpret/bundle 验证；flatten/batch OC>64 真机（玄戒 O3）执行未验证，需后续真机窗（最小规模、持锁、超时）。
5. bundle 导出依赖 stock kernel ELF 夹具（`artifacts/xmnpu/conv_raw/conv_16x16_c16_oc16_3x3_f16.elf`、`artifacts/xmnpu/tile/elfs/demo_add_f16_copy.elf`）；worktree 缺失时需临时只读 symlink（gitignored），本任务结束已清理。

## 回归
`tools/test_xmnpu_gemm_oc_bundle.py` 23/23、`tools/test_xmnpu_gemm_chunking.py` 67/67、`git diff --check` 干净。
