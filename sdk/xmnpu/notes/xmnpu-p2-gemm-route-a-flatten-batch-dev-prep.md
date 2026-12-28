# Q66：Route A stock GEMM OC>64 flatten/batch 真机验证主机预审与最小方案

2026-12-29 | 分支 `qwen/p2-gemm-flatten-batch-dev-prep`（基线 main `a3abcc0`/R125）| 状态：**主机只读离线预审；未触设备、未改代码、未 push；待 lead 批准**。

## 1. 推荐方案：双单窗（batch 先、flatten 后），各自独立锁会话
- 可共用：同一 runner（sha `6cccfb7a…3986`/179896B）、同一图结构类（copy2d/conv/copy2d）、同一 2 个 ELF 夹具（convSplitHW.elf `1c11d990…` + demo_add_f16_copy.elf `0721c025…`）。
- 不可共用：plan（形状/权重/scratch 不同，需 2 个 plan 文件）、输入/golden。
- 推荐**两个单窗**（沿用 Q47/Q62/Q63 纪律：每窗单次执行、无重试）：batch 先（几何最接近已验证 rank-2：W=16 对齐、KW=1，smem 8%），flatten 后（新风险：W=19 非对齐输入读、KW=4 全窗，smem 27–54%）。batch PASS 而 flatten 失败 → FROZEN 离线分析 W=19/KW=4。
- 备选**单窗双执行**（一次锁会话内 run.sh 跑两 plan）：技术可行（同 runner/ELF 目录），但偏离单次执行纪律、timeout 翻倍、首挂则次不跑、y.bin 需改名分隔、证据粒度粗——**需 lead 特批，不推荐默认**。

## 2. 最小形状与预期（seed=20261229；a=normal_f32 先抽、w=normal/sqrt(K)_f32；Path C atol/rtol=2e-2；oracle=k 升序 fp64 显式累加→f32→f16）
| 形状 | conv 几何 | smem(p5+p6+p7) | 输出 payload | 预期 golden sha256（前12） |
|---|---|---|---|---|
| flatten C=32,H=4,W=4,N=128 (K=512)【推荐主形】 | H=4,W=19,C=32,OC=128,KH=KW=4,pad=0,OW2=16 | 143360B(27%) | [1,128] 256B | `dd0dfa9ddb70…` |
| flatten C=64,H=4,W=4,N=128 (K=1024)【可选，匹配 Q64 主形】 | H=4,W=19,C=64,OC=128,KH=KW=4 | 282624B(54%) | [1,128] 256B | `8ceb0b40475c…` |
| batch B=2,M=4,K=64,N=128（共享 B）【推荐】 | 每批 H=4,W=16,C=64,OC=128,KH=KW=1,OW2=16 | 40960B/批(8%) | [2,4,128] 2048B | `3c4774d09378…` |
- 输入 payload（物理 f16）：flatten C=32 NHWC[1,4,4,32] 1024B `81043485ad73…`；C=64 [1,4,4,64] 2048B `724a2bfe3eb4…`；batch [2,4,64] 2048B `bc4df340895b…`。flatten 输入为 NHWC 物理布局，ds 需确认 push 字节序。
- 预期 f16 舍入 max_abs：flatten C=32=5.8e-4、C=64=9.4e-4、batch=9.7e-4；Path C limit 0.070–0.083，裕度 >70×。设备输出与 golden **字节不必相同**（Q63：f16 累加序致字节差、max_abs 相同），验收按 Path C max_abs，ULP 仅诊断。
- 哈希为本主机按工具口径预计算（已用工具 build_golden 对 rank-2 验证一致 `a5834508…`）；ds 最终生成口径若变需重算。smem 限额 0x80000=524288B（`_stock_conv_fits` tools/xmnpu_lowering.py:6606）。

## 3. ds 离线实现最小清单（不改生产代码/守卫）
- 新工具 `tools/xmnpu_dev_verify_gemm_flatten_batch.py`：`--shape flatten|batch`，复用 `xmnpu_dev_verify_gemm_conv.py` 辅助与 OC 工具纪律常量（RUNNER_SHA256/EXPECTED_BOOT_ID/LOCK_WAIT_S=30/TIMEOUT_S=30/ADB_RUN_TIMEOUT_S=90）；模型生成、lowering 路径检查（conv W/KW/conv_width_pad/conv_stock/gemm_fused_conv）、interpret、bundle 导出、guard 预检、设备单窗（同 run.sh 协议）。
- 新测试 `tools/test_xmnpu_dev_verify_gemm_flatten_batch.py`：镜像 `test_xmnpu_dev_verify_gemm_oc.py`（HelperTests/HostBuildTests/DeviceWindowTests + fake adb，无真机）；覆盖 golden 计算、路径检查、run.sh `sh -n`、evaluate_output、FROZEN/BLOCKED/清理、默认 host 路径不触 adb。
- evaluate_output 需按形状参数化 payload/reshape（现 OC 工具硬编码 M,N/OUTPUT_PAYLOAD_BYTES）：flatten payload 256B [1,128]、batch 2048B [2,4,128]。
- 守卫合同**不变**：`check_convsplit_geometry` 仍拒 OC>64/OW%16!=0、接受宽填充 align16(OW)；flatten W=19/OW2=16、batch W=16 应 safe；负例（flatten W=4、batch W=1 unsafe）仍拒。证据字段：conv 几何、conv_width_pad（flatten=1、batch=B=2）、conv_stock、gemm_fused_conv、plan/elf 尺寸+sha、scratch 名/尺寸、节点数（flatten≈3、batch≈5/批）。

## 4. 风险与前置条件
- **W=19 非 16 对齐输入读 + KW=4 全窗**（flatten 主风险）：设备探针仅覆盖 W13–16@K=1（task-54/65/67/69）与 3×3 W13→16（squeezenet）；W=19/KW=4 未真机验证。缓解：主机 interpret PASS（Q64）、guard 接受（OW2=16 对齐）、smem fits、最小单窗+timeout+FROZEN。
- **KW=4 全窗累加**：已验证设备 conv 为 KW=1（rank-2）与 3×3（FSR4）；KW=4 未验证，flatten 每输出累加 4×4×C 项。
- **smem**：flatten C=64 权重 256KB（p7），总 282624B<524288B fits；C=32 更轻（推荐主形）。`_stock_conv_fits` 主机已确认；ds 需确认 C=32 走 stock 路径（conv_width_pad=1）非 convgen。
- **batch 子缓冲/别名**：每批 xinb/pad_x/bout scratch + 装配 copy2d（dst_off=b*M*OCp）；主机 interpret 覆盖数值别名，设备布局静态；风险低-中。K>1 累加：batch KW=1/C=64 与已验证 rank-2 K=256 同型，风险低。
- **copy2d 输出切片**：rank-2 Q62/Q63 已验证同型（conv 物理宽→copy2d 切回逻辑列）；flatten/batch 复用，风险低。
- **OOB/挂死**：pad_x scratch 零填充防 OOB 读；timeout 30+flock+单次执行；异常即停 FROZEN 不重试。
- **限制**：flatten 需方窗（KH==KW，H=W=4 ✓）、N=1（batch 维=1 ✓，:7579-7581）；非方窗回退 convgen；K≥8177 拒绝（非本例）。

## 5. 安全纪律与审批点（沿用 Q53/Q45/Q62/Q63）
flock `.devlock`、timeout 30、锁内 runner sha 重测（缺失 94/不符 95）、boot_id pin `26dedf3e-08ea-45fa-84f7-a615a0c1101a`、health before/after（su -c id/boot_id/uptime）、cleanup `rm -rf` 远端唯一目录、FROZEN/BLOCKED 即停不重试、仅写 `/data/local/tmp/fsr4_npu/xmnpu/<tag>`。**需 lead 批准**：① 单窗执行（双窗或单窗双执行）；② 时间戳；③ runner pin/boot_id 仍当前；④ 证据 out-dir；⑤ 若选单窗双执行需特批偏离单次纪律。证据归档 `artifacts/xmnpu/qa/<tag>/`（result/compare/health/runner/stage/run.sh/sha256sums）。

## 6. 验收标准
- 主机：新工具 host 模式 EXIT 0、新测试全 PASS、旧回归（gemm_oc_bundle 23/chunking 67/guard 214/QA 26）不退化、git status 干净。
- 真机（待批准）：每窗 `DEVICE WINDOW RESULT: PASS`、lock_acquired/sha_verified=true、runner_rc=0、Path C max_abs≤limit（预期 ~1e-3）、finite/size_ok、health 无迁移、cleanup rc=0、无 FROZEN/BLOCKED；flatten 逻辑输出 [1,128]、batch [2,4,128] 比较范围正确。

## 7. 不能凭推断宣称
- W=19/KW=4 真机正确性、batch 逐批子缓冲真机正确性、flatten/batch 设备数值——均需实际单窗执行；主机 interpret/bundle PASS 不可外推设备。本预审不宣称 Gate M2/通用 GEMM 完成。
