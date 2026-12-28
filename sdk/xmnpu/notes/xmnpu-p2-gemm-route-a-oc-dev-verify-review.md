# Q63：Route A stock GEMM OC>64（N=128）真机单窗结果独立复核

2026-12-29 | 分支 `qwen/p2-gemm-oc-dev-verify-review`（基线 `ae516fe`）| 主机只读离线；不触设备、不改代码、不 push。
复核对象：工具 `3d7294c`、结果笔记 `ae516fe`、主仓归档 `artifacts/xmnpu/qa/gemm_oc_dev_verify_20261229_070000/`。

## 结论：PASS（独立复核通过，证据与笔记一致）

## 证据完整性
- `sha256sums.txt` 26 项全 OK；ds 工作树证据副本文件列表一致、抽查 sha（result/compare/y/y_payload/expected/a.bin/plan）一致。
- result.json 与结果笔记一致：runner_rc=0、adb_rc=0、lock/sha_verified=true、sha_mismatch/missing=false、ok=true、blocked/frozen=false、failed_at=null、errors=[]、cleanup rc=0；boot_id before/after `26dedf3e-…` 不变、uptime 955800.37→955800.83（无重启）、runner 0.131s/总 0.676s；y.bin 4096B `cb417440…`、payload `f36e645d…`。
- 无 FROZEN/BLOCKED 文件；preflight ok/strict、0 错 0 警；guard plan/elf_conv/elf_demo/host 全 PASS（waived 42/31/11，host 3 targets 0 violation）；mkdir CREATED、6 push rc=0、pull/cleanup exit 0。
- result.json 无显式 attempts 字段；"单次执行"由 steps 单次 runner 调用、输出 `iters=1`、代码无重试路径（失败→FROZEN→停止）佐证，笔记表述准确。

## 独立数值复算（自有 NumPy，不导入工具代码）
- 按 seed `20261229` 重新生成 a/w，自有 k 升序 fp64 显式累加复算：a_payload `ec958d1b…`、expected f16 `a5834508…`（与归档 expected_y.f16.bin 逐字节一致）、w f16 `09e26539…`、exp_round_err `0.0009515…`、f32/f16op 参考差 `0.0009523…`、fp64 matmul 交叉差 0——与 golden.json 全合。
- 设备输出复算：vs f32 参考 `max_abs=0.0013637542724609375` ≤ limit `0.0866961669921875` PASS；vs f16op 参考 `max_abs=0.0008161067962646484` ≤ limit `0.08668801307678223` PASS；finite/size_ok true；与 compare.json 14 项字段对照全 OK。
- 严格 ULP（相对 expected f16，诊断）：total=512、max=64、>1=97、>2=57、>4=27、within_2=455——与 compare.json 一致；确认工具 ULP 仅诊断、验收按 Path C 2e-2，未混淆。
- a.bin 前 2048B==a_payload、余全零；const 尾 4096B 全零、payload 65536B 为 w f16 物理重排（位模式多重集一致，sha `27e8b33d…`）。
- 设备 payload `f36e645d…` ≠ 主机 interpret 输出 `73afcfbf…`，但对 ref_logical 的 max_abs 相同——笔记"max_abs 完全一致"准确；字节差异与 f16 累加顺序相符。

## 可复现性
- 工具 host 模式重跑（无 `--run-device`、`--out-dir /tmp/qwen_q63_rerun`）：`HOST / OFFLINE PRECHECK: PASS`、EXIT=0、未触 adb。
- 与归档 stage 逐字节一致：plan `cf3a1b83…` 1891B、conv ELF `1c11d990…` 5168B、demo ELF `0721c025…` 2600B、a.bin `817ca59d…` 6144B、const `5ac061e1…` 69632B、expected `a5834508…`；ONNX `930be8d7…` 与 golden ref npy 亦一致。
- run.sh 按源码逐行独立重建，与归档 stage/run.sh 逐字节一致（`e749a499…`）——设备脚本协议（持锁/sha 门/timeout/单次执行）确认。
- golden/manifest/preflight/host_summary JSON 仅内嵌绝对路径与时间戳不同；全部 sha 字段一致。
- 限制：设备侧执行无法独立重跑（不触设备）；设备输出可复现性由主机 interpret 一致 + 确定性 bundle 佐证。

## 协议与安全边界
- 单窗单次无重试；runner sha 锁内校验（缺失 94/不符 95）、`RUNNER_SHA_VERIFIED=1`、sha `6cccfb7a…`/179896B 与期望一致；boot_id 固定且不变；cleanup rc=0 远端目录已删；仅写 `/data/local/tmp/fsr4_npu/xmnpu/<tag>`，无系统分区写入、无重启、无代码变更。

## 问题分级
- P0：无。P1：无。
- P2（观察项，不阻断）：① 严格 ULP max=64（>2 ULP 57/512），路线图 §0"浮点 ≤1–2 ULP"在严格 ULP 口径未达；制备笔记预期 `ulp_vs_expected=0` 未实现。结果笔记已正确按诊断处理并标注口径差异待裁决，本复核确认该处理准确。② result.json 无显式 attempts 字段（见上），建议后续工具补字段或维持笔记表述。

## 范围与残余风险
- 支持：Q61 `OC>64` 宽填充 stock GEMM 路径（conv W=1→16、`conv_width_pad=1`、copy2d 切回）在 M=4,K=256,N=128 f16 单形状真机单窗可用，且与主机仿真一致。
- 不支持：Gate M2、通用 GEMM 完成、全部 shape、flatten/batch 调用点真机（Q62 P2 缺口：新测试数值仅覆盖 rank-2，flatten/batch OC>64 仅主机验证过）、f32 累加契约（设备为 f16 累加）、验收判定变更。
- 残余：仅 1 形状/1 单窗；K≥8177（split-K）、f32 API 静默 f16、CLI 默认 f32 需显式 `--precision f16` 为已知未改项（与结果笔记一致）。
- 建议：扩覆盖优先补 flatten/batch OC>64 真机小窗与严格 ULP 口径裁决。
