# FSR4 端到端图像 demo（Mali GPU pre/post + 玄戒 O3 NPU full chain）

任务 task-29（timeline tree-ac58dd6671a9e29b）。目标：把三段真实链路串成一次可运行的图像管线并做端到端对比：

```
真实照片（/sdcard 只读 pull）
  → PIL crop + LANCZOS 下采样 → LR (wl×hl, RGB f16)
  → [Mali GPU, Vulkan compute] pre.glsl  (tools/fsr4/prepost_glsl/pre.glsl)
        → features 8ch f32（ch0..6 = x：[Y, Y_hist, color_dist, rec0..3]，f16 语义；ch7=0）
        → reprojected_color 3ch f16
  → [玄戒 O3 NPU] 14-pass / 4133-IR-node full graph（tools/xmnpu_fsr402_full.py，xmnpu_fsr402_exact_ct2d 等价链）
        x (H×W×7 f16) → model_output 8ch f16（输出缓冲区 p13_out / p13_n7）
  → [Mali GPU, Vulkan compute] post.glsl (tools/fsr4/prepost_glsl/post.glsl)
        → final RGB 3ch f16、history_color、recurrent → 保存为 PNG
主机参考链（同一输入）：fx_prepost_ref.pre_process → fsr4_ref.run_model → fx_prepost_ref.post_process
（fp16_storage=True, fp16_math=True），与 GPU/NPU 链逐阶段比较。
```

所有阶段均已在真机（M367FC，Android 17 / CP2A.260605.016，GPU `Mali-G2-Ultra-NX MC16`）
上跑通：64x40 reset、320x240 reset、320x240 3 帧 temporal。

## 1. 交付物

| 路径 | 内容 |
|---|---|
| `tools/fsr4/e2e_demo.py` | 端到端 demo 驱动（新增，不改他人文件）：输入准备、GPU pre/post 调度（复用 `prepost_gl.py`）、NPU full-chain 准备/运行（复用 `xmnpu_fsr402_full.py` 的 IR/编译/ELF/runner，但使用独立设备目录 `/data/local/tmp/fsr4_npu/e2e_demo/`）、主机参考链、逐阶段统计、PNG/JSON 落盘 |
| `artifacts/xmnpu/fsr402_e2e/` | 产物根目录（`64x40/`、`320x240/`、`320x240_temporal3/`、`e2e_results.json`、`tmp/` 工作目录） |
| `notes/xmnpu-fsr402-e2e-demo.md` | 本文件 |

每个 profile 目录内产物：
- `lr_input.png`（LR 原图）、`hr_truth.png`（PIL LANCZOS 从原图缩到 HR 的参考，帧 0 对齐）
- `bilinear.png`、`e2e_final*.png`（GPU pre→NPU→GPU post）、`ref_final*.png`（主机参考链）
- `e2e_absdiff*.png`（|e2e−ref|×16 便于目测）、`post_oracle_final*.png`（GPU post 吃参考 reproj+参考模型输出，隔离 GPU post 误差）
- `e2e_result.json`（全部逐帧指标/耗时/输入来源/设备信息/NPU 图信息）
- 拼图：`64x40/montage_bilinear_e2e_hrtruth.png`、`320x240/montage_bilinear_e2e_hrtruth.png`
  （上排 LR最近邻 | 双线性 | e2e；下排 hr_truth | ref | absdiff×16）、
  `320x240/zoom_center_bilinear_e2e_hrtruth.png`（中心 120×120 放大 4×）、
  `320x240_temporal3/montage_bilinear_e2e_ref_absdiff.png`（f1/f2：双线性 | e2e | ref | absdiff×16）

顶层 `e2e_results.json` 汇总三个 profile 的 shape/date/nodes/totals/frame_summary。

复现命令（设备在线、root 可用）：
```bash
tools/mlvenv/bin/python tools/fsr4/e2e_demo.py --profile both
tools/mlvenv/bin/python tools/fsr4/e2e_demo.py --profile 320x240 --frames 3 --tag 320x240_temporal3
```
可选：`--source auto|synthetic|/path|adb:/sdcard/...`、`--gpu device|local`（local=本机 lavapipe）、
`--repeat N`（GPU dispatch 重复数）、`--no-oracle-post`、`--tag`、`--out-dir`。
GPU 侧走 `prepost_gl.DeviceRunner` / `HostRunner`（adb + `/data/local/tmp/fsr4_npu/.devlock` 串行，复用现有锁）；
NPU 侧 runner 命令在 `flock -x` 下运行（`0< DEV_LOCK`），所有设备写都在 `/data/local/tmp/fsr4_npu/e2e_demo/`。

## 2. 接口与数据约定（与 fx_prepost_ref / prepost_gl 对齐）

- **cbuffer/参数**：`MLSRParams(width, height, width_lr, height_lr, low_res_mv=True, colorspace=linear,
  jitter=(0,0), motion_vector_scale=(1,1), auto_exposure=False, reset=...)`；host 派生 inv_size/scale/inv_scale/
  mv_scale/origin_offset 完全按 `fx_prepost_ref.py::MLSRParams`。
- **GPU 纹理精度**：pre/post 全部按 `fp16_storage=True, fp16_math=True`（参考侧同语义）。GPU pre 输出
  features 是 f32 buffer（值已经过 f16 舍入，ch7=0）；reprojected、history、recurrent、model_output 是 f16 纹理。
  NPU 的 x = `features[..., :7].astype(np.float16)`，即 `(H,W,7)` f16，与模型训练/参考一致（ch0=2·Y_f16−1、
  ch1=2·Y_hist_f16−1、ch2=color_distance、ch3..6=2·recurrent_f16−1）。
- **颜色空间**：demo 把 PNG 的 sRGB 数值按线性值直接喂给管线（与 `fx_prepost_ref` / `prepost_gl` demo 相同），
  没有做 sRGB↔linear 往返，也不施加曝光（exposure=1、auto_exposure=False）；因此本 demo 用于**链路正确性/
  对比验证**，不是显示参考实现。pre 的 Mu-Law 等非线性照常执行。
- **单帧 reset 语义**：frame0 `reset=True` → 引擎内部 `history=current upscaled`，reprojected_color=upscaled，
  recurrent=0；host 参考与 GPU 都传入 `reset=True`，history/recurrent 输入零纹理（被 reset 忽略）。
  单帧 demo 中可获得的深度/速度都不影响 reset 输出：dilate_mv 在深度全 0、速度全 0 下选择零位移，
  reset 分支直接令 history=upscaled；recurrent_raw=0（非 reset 才采样 recurrent）。
- **连续帧 temporal（3 帧）**：f0 reset；f1 LR 内容每帧平移 (+2,+1) LR 像素（边缘复制），速度场为常数
  (−2,−1) LR 像素（约定 `hx = grid_x + vel.x*width`，`mv_scale = 1/LR_size` → 速度以 LR 像素为单位），
  f2 内容同 f1、速度 0。深度全 0：对常速度场 dilate_mv 选到的所有候选速度相同，深度不改变结果（px 无关）；
  真实设备上不可得 depth/MV 时这就是明确默认值。状态交接：每帧 GPU post 输出的 `history_color`（3ch f16,
  tex 尺寸）和 `recurrent`（4ch f16）作为下一帧 pre 的 `rw_history_color`/`rw_recurrent_0` 输入；
  参考侧用 `ref_post.history_color`/`ref_post.recurrent`；两条链状态互不混用。
- **输入来源**：真机照片只读 pull：`/sdcard/DCIM/Screenshots/Starve_Photo_24d74713ea3c96ac.png`
  （1920×1280，缓存到 `/tmp/fsr4_e2e_inputs/`，脚本每次核对 md5；`source_remote` 写入 JSON）。
  裁剪：320x240 → `[106,0,1813,1280]`（1707×1280，4:3 居中裁剪）→ PIL LANCZOS 到 LR 160×120 / HR 320×240；
  64x40 → `[0,40,1920,1240]`（1920×1200，16:10）→ LR 32×20 / HR 64×40。
  `hr_truth.png` 是原图 LANCZOS 下采样的近似真值（非原始 HR），仅作视觉/PSNR 参考。
- **LR 是模拟的**：真实 FSR4 的 LR 是游戏原生渲染；这里由高清图下采样得到，无法评估真实游戏锐度/时域抗闪烁质量。

## 3. 结果（最新一次重跑，2026-12-18；数值与耗时随 adb/设备占用有小幅波动）

判定标准（task-29）：64x40 与 320x240 reset 的端到端 vs 主机参考（fp16）PSNR ≥ 45 dB 或 max_abs ≤ 0.01
（f16 语义下 2 ulp）；NPU 输出 = 参考模型输出（同一 x 下逐 bit）；特征/模型不逐 bit 相等要记录原因；
允许 GPU pre/post 的 1-ulp f16 数值差。

### 3.1 数值对比

| profile | 帧 | feats 7ch vs ref（f16 mism / total，max） | NPU vs fsr4_ref 同 x（mism） | NPU vs 参考模型（参考 x）mism / max | post-oracle vs ref（mism / max） | e2e vs ref（mism / max / mean / PSNR） | 历史 hist / rec mism |
|---|---|---|---|---|---|---|---|
| 64x40 | f0 reset | 0/17920，0 | 0 | 0 / 0 | 1 / 2.44e-4 | 1 / 2.44e-4 / 3.18e-8 / **84.89 dB** | 1 / 0 |
| 320x240 | f0 reset | 10/537600，4.88e-4 | 0 | 0 / 0 | 108 / 4.88e-4 | 109 / 4.88e-4 / 9.21e-8 / **83.91 dB** | 33 / 0 |
| 320x240_temporal3 | f0 reset | 10/537600，4.88e-4 | 0 | 0 / 0 | 108 / 4.88e-4 | 109 / 4.88e-4 / 9.21e-8 / 83.91 dB | 33 / 0 |
| 320x240_temporal3 | f1 | 715，9.77e-4 | 0 | 184932 / 1.786 | 78 / 4.88e-4 | 45658 / 0.0471 / 1.32e-4 / **63.94 dB** | 29243 / 91319 |
| 320x240_temporal3 | f2 | 112836，7.96e-2 | 0 | 506100 / 6.35 | 41 / 4.88e-4 | 79429 / 0.0415 / 1.99e-4 / **61.76 dB** | 51794 / 250571 |

PSNR / 双线性对比（dB）：

| profile | e2e vs ref | ref vs bilinear | e2e vs bilinear | e2e vs hr_truth | ref vs hr_truth | bilinear vs hr_truth |
|---|---|---|---|---|---|---|
| 64x40 f0 | 84.89 | 29.15 | 29.15 | 21.86 | 21.86 | 21.45 |
| 320x240 f0 | 83.91 | 32.88 | 32.88 | 25.38 | 25.38 | 25.19 |
| 320x240 f1 | 63.94 | 32.45 | 32.45 | (skip：内容平移) | — | — |
| 320x240 f2 | 61.76 | 32.21 | 32.21 | (skip：内容平移) | — | — |

（hr_truth PSNR 只对内容与 f0 相同的帧计算；f1/f2 内容平移 (+2,+1) LR px，`psnr.hr_truth_note` 已注明。
e2e_vs_ref 的 max_abs 以 f32 比较，其余 f16 比较。320x240 f0 的 10 个 feature 差为 1 ulp f16、
来自 Mali 与 x86 的 log/exp 1e-7 级差异（见 notes/fsr402-prepost.md §10.3）；`npu_vs_model_same_x=0`
说明 NPU 链在真实特征输入上逐 bit 等价于 `fsr4_ref.run_model`。）

结论：
1. **reset 帧**：GPU pre 特征 0~10 个 1-ulp 差；NPU 模型输出与参考**逐 bit 一致**；GPU post 在相同输入下
   与参考 ≤1 ulp f16；整链 e2e max_abs ≤ 4.88e-4（1–2 ulp f16），PSNR 83.9–84.9 dB，满足标准。
2. **temporal**：e2e 与参考的差异是**级联放大**：1-ulp 特征差在模型 int8 量化 LSB 处翻转 → 模型输出
   在部分像素/channel 变化（f1 184932/1843200 个 f16 值，max 1.79）→ GPU post history/recurrent 与参考
   出现差异 → 下一帧历史特征差加入（f2 feats mism 112836，max 0.0796）。`post_oracle`（同一输入下 GPU post
   vs 参考 post）始终 ≤1 ulp f16（41–108 个），证明 shader 本身精度没问题；`npu_vs_model_same_x=0`
   证明 NPU 链在任意 x 上逐 bit 等价于参考模型。f1/f2 e2e PSNR 63.9/61.8 dB、frac(|Δ|>1e-2) 0.04%/0.08%、
   目测无差别（montage absdiff 仅边缘稀疏点）。这是 GPU 特征 vs CPU 参考的固有 1-ulp 舍入差在反复
   temporal 反馈下的放大，不是 bug；若要更严格可让参考 pre 也用 GPU 特征（oracle 链）。
3. **与双线性对比**：e2e 与 bilinear 的 PSNR 与 ref 对 bilinear 几乎相同（差距 <0.01 dB，因为差异只在
   极少数像素）；放大目测（`zoom_center_bilinear_e2e_hrtruth.png`）e2e 明显比双线性锐利，接近 hr_truth。
   与 hr_truth 的 PSNR：e2e/ref 25.38 vs bilinear 25.19（320x240），有提升但幅度有限（LR 仅 160x120）。

### 3.2 耗时（Mali GPU kernel 来自 runner `TIMING` 的 `per_ms`，默认 repeat=3；NPU 来自 runner 日志）

| profile / 帧 | GPU pre kernel | GPU post kernel | NPU instantiate | NPU launch | NPU push x / shell / pull | NPU device_total | GPU pre/post wall（含 adb+runner 启动） | host 参考链 | e2e 单帧 pipeline_wall |
|---|---|---|---|---|---|---|---|---|---|
| 64x40 f0 reset | 0.081 ms | 0.168 ms | 274.0 ms | 41.8 ms | 23 / 1769 / 24 ms | 1815 ms | 726 / 504 ms | 24.3 ms | 3045 ms |
| 320x240 f0 reset | 0.50 ms | 0.38 ms | 538.8 ms | 342.0 ms | 47 / 12029 / 49 ms* | 12125 ms* | 720 / 510 ms | 456.8 ms | 13355 ms* |
| 320x240_temporal3 f0 | 0.23 ms | 0.19 ms | 976.4 ms | 343.3 ms | 48 / 7504 / 59 ms | 7610 ms | 871 / 492 ms | 451.0 ms | — |
| 320x240_temporal3 f1 | 0.87 ms | 0.34 ms | 961.6 ms | 342.8 ms | 34 / 7758 / 50 ms | 7842 ms | 816 / 562 ms | 574.6 ms | — |
| 320x240_temporal3 f2 | 0.53 ms | 0.32 ms | 979.4 ms | 342.8 ms | 45 / 7784 / 50 ms | 7880 ms | 794 / 567 ms | 576.4 ms | — |

`*` 该次 320x240 reset 的 runner shell 为 12.0 s（同 320x240 的另一轮为 6.54 s，见 §3.3 说明），受设备/并发占用影响。

整体（`totals`）：
- 64x40：总 wall 5.4 s；其中 NPU prepare 0.96 s（host 编译 0.11 s + push 0.85 s），单帧 pipeline_wall 3.05 s，
  kernel 合计 316 ms。
- 320x240 reset：总 wall 23.1 s（慢的一次；另一次 12.9 s）；NPU prepare 2.0 s（编译 0.33 s + push 1.68 s：
  ELF 0.48 s、static tar 0.91 s），kernel 合计 882 ms（pre 0.5 + inst 539 + launch 342 + post 0.38）。
- 320x240_temporal3：总 wall 36.5 s；NPU prepare 2.2 s；3 帧 kernel 合计 3949 ms（pre 1.64 + inst 2917 +
  launch 1029 + post 0.84），NPU device_total 合计 23.3 s（每帧 ~7.6–7.9 s runner shell），GPU pre/post wall 合计
  2.5/1.6 s，host 参考链合计 1.6 s。

NPU 图规模：64x40 → 1897 IR 节点（plan 1897）、855 输入、3509 buffer、plan 文本 1.09 MB、static inputs 8.2 MB
（不含 x；x buffer 39936 B=35840+4096 尾零）；320x240 → 4133 IR 节点（plan 4441）、1880 输入、7573 buffer
（1.28 GB 逻辑量）、plan 2.54 MB、static inputs 64.1 MB、x buffer 1079296 B。ELF 集合：320x240 为 13 个
（含 `exact_phase_f16s8.elf`、`phase_6d239b11.elf`、`elem_072e8e87.elf`、`exact_ct2d.elf`、`quant.elf` 等），
64x40 为 11 个（phase_453626fd.elf，无 demo_add_f16_copy / demo_add_u8_copy）。
runner：`tools/npu/out/xmnpu_kgraph_run`（md5 2397e51c6ce0a74816c788c504407415，推送到设备 `/data/local/tmp/fsr4_npu/e2e_demo/elfs/`）。

**耗时解读**：
- GPU compute 极快（320x240 pre 0.5 ms / post 0.38 ms），但 demo 走文件型 adb 往返（每次 runner 进程 + push 输入 +
  pull 输出），所以 GPU 阶段 wall 0.5–0.9 s/次；真实集成应做零拷贝/常驻进程。
- NPU 的 runner shell wall（64x40 1.8 s、320x240 6.5–12 s）明显大于 `instantiate+launch`（0.32 s / 0.88 s）：
  差额主要在设备 CPU 解析 2.5 MB 文本 plan、创建 7573 个 buffer / 4441 节点（xmnpu runner 的现有实现），
  以及 adb/flock 开销；`flock` 等待（并发占用）会进一步拉高 shell 时间。内核本身 320x240 约 0.88 s/帧
  （instantiate 0.54 s + launch 0.34 s），64x40 约 0.32 s。
- prepare 里的 push 占比大（320x240 static 64 MB 约 1.7 s 总 push），帧间只需推 x（1.08 MB + 4096，34–48 ms），
  static 输入（模型权重等）一次准备、多帧复用；输出仅 pull `out_p13.bin`（1.23 MB，47–59 ms）。

### 3.3 已知波动与限制

- **耗时波动**：320x240 reset 两轮 shell 6.5 s vs 12.0 s（以及 f0 inst 539 ms vs 976 ms），可能来自设备并发
  使用（其他子代理 kc-* 也在用 adb/设备，`.devlock` 只串行 GPU runner 与 NPU runner，不挡其他 adb/push）
  或设备热管理。数值对比结果完全可复现（mism 数逐位一致）。
- **480x360**：`xmnpu_fsr402_full.py` 已有记录 runner 在该形状 SIGSEGV（设备侧 bug，未在本次范围修复），
  故 e2e demo 只做 64x40/320x240 与 320x240 temporal3。
- **文件型链路**：NPU 使用 push plan/ELF/权重、tar 解包、文件 buf 输入输出（非零拷贝）；x.bin 固定
  补 4096 B 尾零到 buffer size。GPU 与 NPU 是独立进程/文件交换，无共享内存。
- **输入不可得项**：depth/velocity 用明确默认值（零），reset 帧无影响；temporal 用合成常速度场
  （平移 +2,+1 LR px ↔ 速度 (−2,−1)）；无 jitter（jitter=(0,0)）、exposure=1、linear colorspace、
  low_res_mv=True、motion_vector_scale=(1,1)、auto_exposure=False。未测真实游戏 MV/depth/抖动/曝光。
- **色彩处理**：见 §2；sRGB 数值当线性值处理（与现有 ref/GLSL demo 一致），非显示参考实现。
- **e2e 判定**：`e2e_vs_ref` 包含 GPU pre 特征 1-ulp 舍入差 → reset 帧仍 1–2 ulp；temporal 帧差异做级联
  解释并报告；不 gate 的对照量：`post_oracle_vs_ref`（GPU post 同输入）、`npu_vs_model_same_x`（NPU 同输入）。
- **其他**：调用了 `xmnpu_fsr402_full.py` 的 `build_full_ir*`/`compile_graph`/`emit_in_files`/runner 等公开函数，
  未修改该文件；未改 `fx_prepost_ref.py`、`prepost_gl.py`、`fsr4_ref.py`、`build_inputs.py` 等人的文件。
  设备仅写 `/data/local/tmp/fsr4_npu/e2e_demo/`（及现有 `.devlock`）；未触碰系统分区。
- 旁观发现（不属本任务）：kc-conv 的 `xmnpu_fsr402_full.py` runner 子进程启动错误未被 launcher 校验
  （曾出现 runner 崩溃日志而未被及时判定为失败）；已在等待其释放设备后绕开，不影响本次结果。

## 4. 相关文件

- `tools/fsr4/e2e_demo.py`：本 demo 全流程
- `tools/fsr4/prepost_gl.py`：GPU Vulkan compute runner（`DeviceRunner`/`HostRunner`）与数据布局
- `tools/fsr4/prepost_glsl/{pre,post}.glsl`：GLSL 源（由 prepost_gl.compile_shaders 编译到 .spv）
- `tools/xmnpu_fsr402_full.py`、`tools/xmnpu_fsr402_exact_ct2d.py`、`tools/xmnpu_graph_compiler.py`、
  `tools/xmnpu_phase.py`、`tools/xmnpu_elem.py`（NPU full-chain 生成/编译/ELF 输出）
- `tools/fsr4/fx_prepost_ref.py`：NumPy pre/post 参考（host 参考链）
- `tools/fsr4/fsr4_ref.py`：4.0.2 i8 balanced 模型 NumPy 参考（`run_model`）
- `notes/fsr402-prepost.md` §10：GLSL/Vulkan pre/post 与 Mali/lavapipe 对拍（阶段 B）
- 产物：`artifacts/xmnpu/fsr402_e2e/**`
