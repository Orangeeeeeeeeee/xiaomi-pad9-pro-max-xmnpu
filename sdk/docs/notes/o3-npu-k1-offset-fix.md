# K1 偏移根因与修复：NPU_OUT_BASE 16684928 → 16687104（2026-12-17 00:38）

## 结论

`fsr412_lite_pipeline` / `fsr412_lite_frameloop` / `lite_harness` 中写的 `NPU_OUT_BASE = 16684928`（= 2×8,342,464）是**错的**。官方 `0009.spv`（K1）从 scratch 的 **16687104** 读取 padded NPU 输出（`16687104 = align_up(2×8342464, 4096)`，与 DroidDeck `fsr4_qnn.h` 的 `WL_FSR4_LITE_OUT_OFFSET = 16687104` / `build_fsr412_lite_tiers.py` 的一致）；我们少写了 **2176 字节（136 像素）**，导致 K1 及后续 K2 在特征空间里整体错位读取 NPU 细节层。最终 1080p 输出仍未缺块、几何上也大致对齐（因此早期仅看“图像正常”没暴露），但 NPU 细节被空间错位叠加，边缘与条纹/文字出现重影与发虚。

## 发现过程

1. gpu-lite 子代理迁移分析中对比 `0009.spv` 的反汇编立即数与我们的 `NPU_OUT_BASE`，发现差 2176B；`spirv-dis` 确认 K1 读地址 = `16687104 + 16*(tc.x+1) + 15392*(tc.y+1)`。
2. 核对 DroidDeck 层：`artifacts/mac/fsr412_layer/fsr412_lite.c:1740-1870` 注释与代码显示 HTP 在 scratch+0 写 padded S8，K1 直接读 `scratch + 16687104`；`fsr4_qnn.h` 常量 16687104。我们的 16684928 无依据（把 2×X0_REGION 当作紧邻）。
3. 修复后用同一输入对比旧/新输出：新图文字与图标边缘明显更锐利干净；旧输出与 `demo/input_960x540.png` 的几何位移虽仍为 shift 0（错位被 K2 的宽窗口/模糊掩盖），但特征层已偏。

## 修改文件（`16684928` → `16687104`）

- `tools/npu/src/fsr412_lite_pipeline.cpp`（`#define NPU_OUT_BASE 16687104u`）
- `tools/npu/src/fsr412_lite_frameloop.cpp`
- `tools/npu/src/fsr412_lite_frameloop_async.cpp`
- `tools/fsr412/src/lite_harness.cpp`
- `tools/npu/src/zc_fl_prof.cpp`、`tools/npu/src/zc_gpu_prof_gen.py`
- `sdk/npu/fsr412_lite/` 下同名副本（pipeline/frameloop/lite_harness、`fullgraph/fsr412_lite_frameloop*.cpp`）

## 重建二进制（NDK r27c aarch64-linux-android35-clang++，-O2 -fopenmp -static-openmp）

| 二进制 | 字节 | md5 |
|---|---|---|
| `tools/npu/out/fsr412_lite_pipeline`（= `sdk/npu/fsr412_lite/fsr412_lite_pipeline`） | 1,010,848 | `d7982b4ece415473b633201ac996812c` |
| `tools/npu/out/lite_harness`（= `sdk/npu/fsr412_lite/lite_harness`） | 81,080 | `3e3bcf48deb7865d64f2458faa14852a` |
| `tools/npu/out/fsr412_lite_frameloop_fg4`（frameloop.cpp + xnnl_fg4_rt.cpp） | 1,017,544 | `e9c0ec859ffb135c2e7c603051122a85` |
| `tools/npu/out/fsr412_lite_frameloop_async`（frameloop_async.cpp + xnnl_fg4_rt_async.cpp） | 1,033,192 | `4bb1af9f1708bc19b6dbbbf561cf4499` |

均已 push 到设备 `/data/local/tmp/fsr4_npu/`。

## 真机验证（440 MHz / GPU top 238.74 MHz，未改频点）

输入 `lite_in_960x540.rgba16f`（md5 `ec585a3c…`）、计划 `xfg5/fg5_540x960.xfg4`：

| 运行 | 结果 | 耗时 |
|---|---|---|
| `fsr412_lite_frameloop_fg4 --frames 10`（同步） | out md5 **`ed6a2ac66fb35b3319f172ad29075ec3`**，x0 `be881acc…`，x0_npu `397f512f…`，x0sum=-4448552 outsum=-36855141 | avg 52.6 ms（min43.3/max66.2；pre15.3 npu20.7 post15.9） |
| `fsr412_lite_frameloop_async --frames 12 --async` | out md5 **`ed6a2ac66fb35b3319f172ad29075ec3`**（与同步一致） | avg 32.4 ms（wall 388.9 ms，30.9 fps；npu_run 23.8） |
| `fsr412_lite_pipeline --frames 1` | out md5 **`ed6a2ac66fb35b3319f172ad29075ec3`**（旧 runner 15conv 与全图一致） | total 49.5 ms |

旧（错位）golden：`out.rgba16f` md5 `e3a34a50c141788642d17e05d605811f` → 新 **`ed6a2ac66fb35b3319f172ad29075ec3`**。`x0.bin`（`be881acc…`）、`x0_npu.bin`（`397f512f…`）不受影响。

截图演示（`lite_screenshot_960x540.rgba16f` 1 帧）：
- 旧：rgba16f `f473db6f…`，PNG `1a10067d7bb28d6bf02be0570dbf72d2`
- 新：rgba16f **`77f1c30a06eaad95b8f58ce96618a7f6`**，PNG **`81cca8abee226c46e32648a94319f6e1`**（magenta 并列对比肉眼可见新图边缘更锐利）

合成输入 `lite_in_960x540` 的 1080p PNG 同步重生成：`sdk/npu/fsr412_lite/demo/lite_o3_1080p.png`，旧 md5 `3abf36d977a48a05e53d29649ffc980b` → 新 **`276d3d602796e7ec6065030b976fce0b`**；`demo/tablet_screenshot_lite_out_1920x1080.png` 同步换成新 PNG `81cca8ab…`。
demo `stats.json` 由 `lite_demo.py` 重新计算：`corr_r_2x` 0.99534→0.99852，`meanabs_vs_nearest` 0.002748→0.002041，`rmse_vs_nearest` 0.021834→0.015307，`rmse_vs_bilinear` 0.019804→0.020193；旧错位版 `lapvar_out=7.136e-4` 含重影伪高频，修正后 `3.315e-4`（最近邻 1.98e-4、双线性 1.91e-5）。量化指标印证新对齐输出更接近输入、错误更少。

## 影响与后续

- 旧 notes/报告/README 中的 `e3a34a50…`、`1a10067d…`、`16684928` 均需视为**旧错位值**；操作型文档已更新，历史日志加更正注。
- 性能无变化（此修复仅改偏移常量）；优化现状仍为：异步 V5 稳态 ~24–27 ms（V6 slim fast ~21 ms）；K1 修正不会改变 NPU 全图 golden（x0/x0_npu 不变）。
- 设备端旧目录 `fo_*`、`zc_*` 等历史输出仍是旧偏移结果，不应再作 golden。
