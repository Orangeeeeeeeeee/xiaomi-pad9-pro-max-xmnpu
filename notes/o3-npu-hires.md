# O3 NPU 高分辨率全图与 1530 MHz 测试（2026-12-17）

测试条件：`xnnl_fg4_rt_v6`，CU4/P5/DEFPERF5，单图单次（含 launch+sync），fast=18 conv/24 ops（`--fast m1,m2 --slim-c`），exact=20 conv/28 ops（`--slim-c --fast none`）。设备 192.168.233.158:5555，只读运行，未改系统分区/属性。

## 1. NPU 频率

- `/sys/class/devfreq/npu_freq/available_frequencies`: 440 / 620 / 850 / 1094 / 1280 / 1530 MHz；最大 1530 MHz，**没有 1400 MHz 档位**（最接近 1280 / 1530）。governor `npu_freq_qos`，min/max=440/1530。
- 固定 1530：打开 `/dev/npu_freq_qos_min` fd，写入 4 字节 LE `1530000000`（`printf '\x80\xf2\x31\x5b'`），保持 fd 打开；关闭后约 1s 回到 440。封装脚本 `tools/npu/run_npu_1530.sh <cmd...>`。
- 设备 GPU top 默认 238.74 MHz（userspace），可写 `1593600000`（之前测试对 1080p 异步无影响；高分辨率若做 GPU pre/post 可能有意义）。

## 2. 单图 NPU 时间（ms，3 次，md5 每次稳定）

| 输入→输出(Lite 2x) | 计划/arena | fast @440 | fast @1530 | exact @440 | exact @1530 |
|---|---|---|---|---|---|
| 960×540→1920×1080 | 45.8 / 62.4 MB | 14.3–14.7 | 14.2–14.8 | 18.9–20.0 | 19.5–20.1 |
| 1280×720→2560×1440 | 73.8 / 103.3 MB | 24.8–25.9 | 23.8–25.3 | 34.1–35.4 | 33.0–34.6 |
| 1920×1080→3840×2160 | 166.0 / 232.3 MB | 52.3–54.2 | 51.8–52.6 | 73.5–74.7 | 72.9–74.7 |
| 1704×1136→3408×2272（平板 3.2K 原生比例） | 154.9 / 216.9 MB | 49.1–50.4 | 48.7–50.4 | 69.3–70.0 | 66.9–69.5 |
| 1600×900→3200×1800（16:9 3.2K） | 127.0 / 173.0 MB | 36.5–37.5 | — | 51.9–52.0 | — |

结论：1530 MHz 相比 440 MHz 没有可测收益（≈0–5%，多数落在噪声内）；全图瓶颈是 DDR/L2 访存与节点调度，不是 NPU 频率。540p 双 arena 零拷贝异步端到端 440 vs 1530 也一致（19.4–21.3 vs 20.0–25.4 ms 稳态，噪声级）。

## 3. 端到端帧率估计

实测基准（540→1080，async zc 双 arena，GPU 238.74 MHz）：fast 19.4–21.3 ms 稳态（47–52 fps），exact 23.3–23.6 ms（42–43 fps）。GPU 着色器（pre≈6.7 ms、K1≈2.7 ms、K2≈2.55 ms）与 NPU 重叠，GPU top 可升到 1593 MHz。

现有 frameloop 的 pre/post SPIR-V 是针对 960×540→1920×1080 定制的（K1/K2 依赖固定 padded stride/偏移），高分辨率目前只测了 NPU 阶段；下表 e2e 为按 GPU 像素数线性外推的估计（假设有对应分辨率 shader 且可重叠）：

| 场景 | NPU fast | NPU exact | 估计 e2e fast | 估计 e2e exact |
|---|---|---|---|---|
| 540p→1080p | 14.3–14.7 | 18.9–20.0 | **19.4–21.3 ms（实测，47–52 fps）** | **23.3–23.6 ms（实测，42–43 fps）** |
| 720p→1440p | 24–26 | 33–35 | ~27–33 ms（30–37 fps） | ~36–40 ms（25–28 fps） |
| 1080p→2160p | 52–54 | 73–75 | ~55–62 ms（16–18 fps） | ~76–82 ms（12–13 fps） |
| 1704×1136→3408×2272 | 49–50 | 67–70 | ~52–60 ms（17–19 fps） | ~70–78 ms（13–14 fps） |
| 1600×900→3200×1800 | 36.5–37.5 | 52 | ~40–45 ms（22–25 fps） | ~55–60 ms（17–18 fps） |

内存：可用约 3.8 GB；双 arena 3.2K fast 310 MB / exact 434 MB，可以放下。Lite 是固定 2× 模型（D2S），不支持 720p→1080p 这种 1.5×。

## 4. 插帧可行性

- 设备内核含 `frameInterpolationFloat`（elf29，31 参数，`frameinterpolationKernel.mida`，两帧+光流+mask 输出插帧）；libxnnl 导出 `xnnlFrameInterpolationCreateGraph`；Mac DroidDeck fork 的 `xnpu_api.c` 已有 gridSample 2x + frameInterpolation 的参考实现（无 GPU 光流/无 FSR4 集成）。
- 架构上可并行：SR 用 NPU，插帧/光流用 GPU（GPU 默认 238.74 MHz 可升 1593 MHz；1080p 时 GPU 仍有余量）。但 3.2K 时 GPU pre/post 估计已接近 NPU 时间且共享 DDR 带宽（升频无收益说明访存受限），同时跑 SR+插帧会争抢带宽；且需要自己实现光流/运动向量估计（无游戏 MV、无现成 FG 模型）。可后续做原型。
