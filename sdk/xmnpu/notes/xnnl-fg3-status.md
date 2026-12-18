> **更正（2026-12-17 00:38）：** `NPU_OUT_BASE=16684928` 为错误偏移（K1 读取基址应为 **16687104**，差 2176B=136px）；本文中的旧 golden `e3a34a50…` 与 `1a10067d…` 分别是错位输出，新 golden 为 `ed6a2ac6…` 与 `81cca8ab…`。详见 `notes/o3-npu-k1-offset-fix.md`。

# xnnl 全图编译器 V3 状态（2026-12-16 21:30）

## 结论
- 设备实测：**V3 全图在 8x12/16x16/64x40/270x480/540x960 五个尺寸全部与 `lite_ref` 逐字节一致**。
  - 540x960 valid 区域 md5 = `98eb12b1c07c7a5e3be17553a3882127`（32 bufs / 305.0MB data + 1.13MB blob, 35 ops: 20 CONV + 3 QUANT + 8 CONCAT + 4 GATHER）
  - 270x480 = `72fa9d99`（Hp0=272, 32 ops）；64x40 = `32b258bd`；16x16 = `a4f89a92`；8x12 = `e81e7c8f`。
- 性能（540x960，launch+sync，含读取/裁剪拷贝）：
  - 默认/440MHz（npu_freq_qos）：CU2 P2 61.9ms，CU4 P2 36.3ms，CU2 P0 103.9ms，CU4 P0 60.6ms
  - performance/1530MHz：CU4 P2 21.8–22.8ms，CU2 P2 40.2–41.2ms（md5 均 98eb12b1）
  - 前缀 profile（1530 CU4P2，单次）：op1 1.5 / op2 2.3 / op3 3.1 / op4 5.3 / op5 6.2 / op6 7.5 / op7 8.5 / op8 8.3（噪声）/ op9 9.2 / op10 9.4 / op11 9.9 / op12 10.3 / op13 10.7 / op14 12.0 / op15 11.9 / op16 12.1 / op17 13.1 / op18 13.5 / op19 13.4 / op20 15.0 / op21 15.4 / op22 15.5 / op23 15.2 / op24 16.7 / op25 16.5 / op26 18.6 / op27 18.0 / op28 19.0 / op29 19.1 / op30 18.3 / op34 22.1 / op35 22.1。量化(2.2+1.3+1.5)≈5ms、concat(1.3+0.5+1.0+0.4+2.1+…)≈6ms、gather ≈4ms、conv 合计 ≈7ms → **非卷积节点主导**（调度固定开销 + TMA/数据搬运）。

## 已修复的两个关键 bug
1. **libxnnl n=3 concat 悬垂 bug**：`xnnlConcatCreateGraph` 传 3 个输入时，之后只要再创建任何节点（conv/desc），该 concat 输出就会被破坏（设备实测：prefix16 正确 `8776a13a`，prefix17 起变 `8ceff7e8`；追加无关重复 conv0 也会触发；交换创建顺序则 concat 正确）。根因未深挖，修复 = runtime 中把 n=3 concat 拆成两次 n=2 concat（scratch buffer，`cat_scratch*`，axis=3 视图 {N,C}，axis=1 视图 {H,W*C}）。已合入 `tools/npu/src/xnnl_fg3_rt.cpp`（`OP_CONCAT` 分支）。
2. **旧计划文件**：64x40/540x960 的 `.xfg2/.json` 是 20:55:13（最终编译器编辑 20:56:25 之前）的旧产物，导致 l2_e 权重 48ch 重映射错误。用当前 `tools/npu/xnnlc_fg3.py` 重新编译全部 5 个尺寸后 sim 与设备全部正确；270x480/540x960 的 H 非 4 倍数时会输出 Hp0=272/544 的 padded 缓冲，runtime 只写/读有效 H*W 区域，比较时取前 H 行。
- 另有编译器事实：`xnnlc_fg3.py:259` `c2=concat(h2, d0(32ch))` 48ch、`l2_e` 权重 remap 到 [h2|0|d0_hi]；`:290` c3 同理；`:302` z3_in=concat(e0(32ch), f3(32ch))——设计上通过加宽通道避免额外 concat，模拟器/设备均按 48ch 语义一致。

## 设备环境注意
- adb `-s 192.168.233.158:5555`；设备目录 `/data/local/tmp/fsr4_npu/xfg3/v4/`（二进制+plans），输入在 `/data/local/tmp/fsr4_npu/xfg3/`；`LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64`。
- 频率：默认 `npu_freq_qos` 时 440MHz；`echo performance > /sys/class/devfreq/npu_freq/governor` 可到 1530MHz（root）。测试后恢复 `echo npu_freq_qos > .../governor`（恢复后 cur_freq 可能短暂仍 1530，随后回落；下一次进入前先查 cur_freq）。
- 未合入仓库的中间实验文件：`/tmp/rt_split.cpp`（已合入 runtime 源码）、`/tmp/sim_plan.py`（主机模拟器）、`/tmp/test_pad_simpl.py` 等。

## 端到端 frameloop（V3 全图 + Vulkan pre/post）
- 构建：`tools/npu/src/xnnl_fg3_rt.cpp -DXNNLFG2_NO_MAIN` + `fsr412_lite_frameloop.cpp` → `tools/npu/out/fsr412_lite_frameloop_fg3`（1,017,128B md5 035136b1e1ddc364aa8d9b33de117256）。
- 真机 10 帧（O3NPU_CU=4 O3NPU_PERF=2，1530MHz）：total ~48.8–57.5ms（avg 56.4 for 6帧），pre 11–18、npu 22–25 [run 19.8–22.0, glue=0]、post 9–16 [sub]；x0sum=-4448552、outsum=-36855141 恒定。
- 输出与 golden 逐字节一致：`out.rgba16f` md5 e3a34a50c141788642d17e05d605811f、`x0.bin` be881acc1c39e28916ba52a2f0c49263、`x0_npu.bin` 397f512ff054dc2e69820ac9bd39042e。
- 设备命令：`cd /data/local/tmp/fsr4_npu; mkdir -p fo_fg3; LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 O3NPU_CU=4 O3NPU_PERF=2 ./fsr412_lite_frameloop_fg3 --data lite_data --in lite_in_960x540.rgba16f --out fo_fg3 --frames 10 --fg-plan xfg3/v4/fg3_540x960.xfg2`。
