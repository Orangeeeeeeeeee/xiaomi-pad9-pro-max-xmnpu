# xmnpu FSR4 fast-chain (14-pass) high-res real-photo end-to-end demo (task-31)

**Status: 完成（2026-12-18）。** 真机（小米 Pad 9 Pro Max, 玄戒O3 NPU）上把
**Mali GPU pre shader → 玄戒O3 NPU fast 14-pass 链 → Mali GPU post shader** 的完整
FSR4 4.0.2 图像管线跑通，输入真实截图，输出 PNG + JSON 指标/耗时。与 task-29
（exact full chain，NPU 与 `fsr4_ref.run_model` 逐位一致的路线）共用同一套 GPU
pre/post shader 和 host 参考，因此 320x240 上可以直接对比两条 NPU 路线的误差来源。

相关文档：
- 阶段 A 的 pre/post 语义与 shader 细节：`notes/fsr402-prepost.md`
- 精确路线（task-29）：`notes/xmnpu-fsr402-e2e-demo.md`、`artifacts/xmnpu/fsr402_e2e/`
- fast 14-pass 链的 host 精度/验证（task-27/28）：`notes/xmnpu-fsr402-fast.md`、
  `artifacts/xmnpu/fsr402_fast/verify_*.json`

---

## 0. 结论速览

| profile | 输入 | NPU 路线 | 图最终 PSNR：e2e vs ref（exact 模型参考） | GPU post oracle（≤1 ulp f16） | 端到端 wall（含 prepare） |
|---|---|---|---|---|---|
| 320x240 | Starve_Photo 游戏照片 | single（4457 compiled nodes，2 段） | **52.12 dB**（exact 路线对照：**83.91 dB**） | 108 元素，max 4.88e-4 | 9.1 s |
| 480x360 | dsh_app 文本 UI 截图 | **split@9** A(6678)+B(4318)（5 段） | **54.84 dB** | 181 元素，max 4.88e-4 | 17.5 s |
| 640x480 | Don't Starve 二维码+文字截图 | single（18252 compiled nodes，7 段） | **51.37 dB** | 374 元素，max 4.88e-4 | 30.0 s |
| 480x360 ×3 temporal | dsh_app（reset + 2 帧 pan） | split@9 | f0 54.84 / f1 **52.80** / f2 **52.83 dB** | 181 / 187 / 60 元素 | 41.8 s |

- **GPU pre/post shader 与参考一致**：post oracle（把 GPU post 喂参考 reproj+模型输出）
  与 host 参考仅差 60–374 个 f16 元素（≤1 ulp，max 4.88e-4），与 task-29 结论一致
  → **e2e 与参考的差异全部来自 NPU fast 链的近似误差**（16 个照面里算一次 post 的
  1-ulp 舍入），不是 GPU 侧 bug。
- **fast 链 vs exact 模型（同一 GPU 特征 x）**：NPU 模型输出与 `fsr4_ref.run_model`
  在 f16 上 99.5% 元素不同（320x240：611391/614400；480x360：1375239/1382400；
  640x480：2445808/2457600），feature 空间 PSNR（peak=1）18.4/19.1/17.8 dB；
  但最终图像 PSNR 仍 51–55 dB（post 对模型输出小误差不敏感），与
  `notes/xmnpu-fsr402-fast.md` 的 host 仿真结论（480x360 host-vs-exact final PSNR
  ≈51.64 dB，本 demo 同形同图 54.84 dB，内容相关）一致。
- **精确路线 83.91 dB vs fast 52.12 dB（320x240 同图）**：两条路线 GPU pre/post 完全
  相同，唯一区别是 NPU 链（exact full chain vs fast 14-pass approx）。fast 链是为了
  绕开单图 ~7.1k 节点/1.62MB arg 限制而设计的近似实现，误差是设计内的；若要精确
  结果用 task-29 的 exact 路线（`tools/fsr4/e2e_demo.py`）。
- **耗时**：GPU kernel 极快（pre 0.30–0.44 ms / post 0.17–0.68 ms），但端到端耗时
  几乎全在 NPU 侧：每次 `xmnpu_kgraph_run` 调用要重新解析 plan 文本、建图、
  逐 3000-node 段 instantiate + launch，且每次 adb 推 x / 拉 out；640x480 单帧
  NPU 侧 device_total 14.8 s（inst 3.32 s + launch 1.31 s + shell 其余 ≈9.9 s），
  单帧 320x240 为 3.03 s。这不是 NPU 计算瓶颈，而是 runner 启动/plan 解析/传输开销
  （见 §5）。

---

## 1. 管线与接口

```
LR RGB f16 (wl=W/2,hl=H/2)
   │  [1] Mali GPU pre   (Vulkan compute, tools/fsr4/prepost_glsl/pre.glsl, G.DeviceRunner)
   ▼
features [H,W,7] f16 ──(write x.bin, adb push, per frame)──▶ /data/local/tmp/fsr4_npu/e2e_fast_demo/<shape>/
   │  [2] 玄戒O3 NPU fast 14-pass chain (tools/xmnpu_fsr402_fast.py 只 import，不改)
   │      single plan 或 split@9 的 A/B 两份 kgraph；xmnpu_kgraph_run 执行
   │      --split-nodes 3000 --no-inspect（compiled_nodes > 4096 时自动加，同 fast.py）
   ▼  pass13 输出 [H,W,8] f16 (out_p13.bin ← p13_out buffer)
   │  [3] Mali GPU post  (Vulkan compute, prepost_glsl/post.glsl)
   ▼
final RGB + history + recurrent state   → PNG + JSON

参考（host，独立状态）：
   fx_prepost_ref.FSR4PrePost(wl,hl,W,H).step(color16, depth, velocity, reset,
       model_fn=lambda feats_: prepost_gl.run_model(model, feats_.astype(f16)))
   = pre（fp16_storage/fp16_math）+ fsr4_ref.run_model（exact）+ post
```

代码与入口：
- `tools/fsr4/e2e_fast_demo.py`（新增，本任务）——`FastChain` 类 + `run_profile()` + montage。
- 复用 `tools/fsr4/e2e_demo.py`（`_adb`、`_device_info`、`load_frames_source`、
  `build_frames`、`_gpu_pre`、`_gpu_post`、`_psnr`、`_save_png`）与
  `tools/fsr4/prepost_gl.py`（`make_runner`、`load_model`、`run_model`、`cmp_tensor`、
  `_bilinear_up`）。两者都只读 import，未修改。
- `tools/xmnpu_fsr402_fast.py` 的 `build_chain_ir / build_chain_split_ir /
  _compile_device / _stats / _emit_in_files / _elf_map / _plan_elf_names` 只读 import。

### 1.1 FastChain 流程（`tools/fsr4/e2e_fast_demo.py`）

1. `prepare()`：
   - host 侧 `build_chain_ir(x0(H,W,7) f16 zeros)` 或 `build_chain_split_ir(x0, split_after=9)`；
   - `_compile_device()`（`GC.compile_graph` + `GC.pack_arena`）；
   - 写本地 `plan.xkg`（+ `elem_elf` 用 `GC.write_elem_elf`）、静态权重 `static_inputs.tar`
     （`_emit_in_files` 的 `hex:` 初始化输入，除 `x` 外）、`in_list.txt`、`out_list.txt`；
   - 推 `xmnpu_kgraph_run` + 所需 ELF 到 `/data/local/tmp/fsr4_npu/e2e_fast_demo/`，
     每个 shape 一个子目录（480x360 下再分 `A/`、`B/`），解包静态权重 tar；
   - `x` 是每帧变化的输入，不进 tar，运行时单独 `push x.bin`。
2. `run_frame(x_f16)`：
   - 每帧把 `x`（H*W*7 f16）零填充到 `x` buffer 大小（`x_buf_size`）写 `x.bin` 推设备；
   - 设备端（`su -c`，`flock /data/local/tmp/fsr4_npu/.devlock` 串行）：
     `LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 timeout <T>
     [../../]xmnpu_kgraph_run --plan plan.xkg --elf-dir [../..] --in-list in_list.txt
     --out-list out_list.txt [--split-nodes 3000 --no-inspect]`；
   - split：A 的 cross 输出 `cross_p02.bin`、`cross_p09.bin` 拉回 host 再推进 B 目录，
     B 输出 `out_p13.bin`；single 直接输出 `out_p13.bin`；
   - 输出按 `[H,W,8] f16` reshape 回 host，并与参考比较。
3. NPU 日志解析（`parse_fast_log`）：runner 会把图按 `--split-nodes 3000` 切成
   `seg` 段，每段各自 `midaGraphInstantiate` + `LaunchGraphAsync`，所以：
   - `instantiate_ms` = 所有 `midaGraphInstantiate ... (X ms)` 之和（**每次进程调用**
     的 instantiate 成本），`instantiate_last_ms` = 最后一段（热启动）用时；
   - `launch_ms` = 日志 `graph-launch nodes=... iters=1 avg=X ms`（= 所有段 launch 之和）；
   - `device_sync_ok` = 所有 `LaunchGraphAsync` 行 `DeviceSync=0`；
   - `exit_code` = 我们在 shell 里追加的 `echo RUNNER_EXIT=$?`（仅用于校验）。

### 1.2 为何 480x360 要 split@9（来自 fast.py 限制）

- single 480x360：compiled **10846** 节点 / plan 7.36 MB，超过 libxnumd 的
  midaGraphInstantiate 上限（~7.1k 节点 / ~1.62 MB kernel-arg 字节），会失败；
- split@9：A = p00..p09（compiled **6678**，plan 4.48 MB），B = p10..p13
  （compiled **4318**，plan 2.89 MB），B 额外输入 `b_p02`（p02 输出）与 `b_p09`
  （p09 输出），即 A 的 `p02_out`、`p09_out` → B 的 `b_p02`/`b_p09`；
- 320x240（compiled 4457，2 段）与 640x480（compiled 18252，7 段）走 single。
  （640x480 节点数 > 7.1k 也能成功，因为 3000-node 分段让每段 instantiate 独立；
  超过上限的是单次 instantiate 的节点数，runner 的 `--split-nodes 3000` 正好规避。）

---

## 2. 输入与场景

真机 `/sdcard/DCIM/Screenshots/` 的真实截图（3420×2272 PNG/JPG，见 `input.source_remote`），
由 `e2e_demo.load_frames_source` 中心裁剪到输出宽高比后 LANCZOS 降采样 2× 得 LR
（same as task-29；PNG sRGB 数值按线性处理，不解码）。

| profile | LR/输出 | 截图 | 原图 → 裁剪 | 备注 |
|---|---|---|---|---|
| 320x240 | 160x120 → 320x240 | `Starve_Photo_24d74713ea3c96ac.png` (1920x1280) | crop [106,0,1813,1280] 1707x1280 | 等 exact 路线对照；auto 选择 |
| 480x360 | 240x180 → 480x360 | `Screenshot_2026-12-15-10-00-27-913_io.github.ccch1mneyyy.dsh_app.jpg` | 3408x2272 → crop [189,0,3218,2272] 3029x2272 | 文本 UI（小字/细线，检验锐度） |
| 640x480 | 320x240 → 640x480 | `Screenshot_2026-12-06-23-36-23-238_com.tencent.dontstarve.jpg` | 同上 crop | 二维码 + 文字（高频边缘） |

速度/深度：三者均为 `velocity=0`、`depth=0`（reset 单帧，rescale=0 时 pre 不采样
depth/velocity），与 task-29 相同；reset 首帧 history/current 相同、recurrent 从 0 开始。
temporal3 用 `e2e_demo.build_frames` 的相机 pan（f1/f2 内容整体平移 (2,1) LR 像素，
velocity=(-2,-1)、reset=False，历史/递归状态由 GPU post 帧间传递）。

## 3. 结果：精度

指标都在 f16 输出上逐位比较（`prepost_gl.cmp_tensor`），PSNR 以 peak=1 计算
（模型输出通道不在 [0,1]，feature 空间 PSNR 仅作相对参考；最终图像在 [0,1]）。

### 3.1 单帧 reset（f0）

| 指标 | 320x240 | 480x360 | 640x480 |
|---|---|---|---|
| GPU pre features vs ref：f16 mismatch / total | 10 / 268800 | 10 / 604800 | 6 / 2150400 |
| NPU 输出 vs exact model（同 x）：mismatch / total | 611391 / 614400 | 1375239 / 1382400 | 2445808 / 2457600 |
| NPU 输出 vs exact model（同 x）：PSNR (peak=1) | 18.41 dB | 19.10 dB | 17.81 dB |
| NPU 输出 vs exact 模型的 ref 运行（`mo_ref`）：mismatch | 同 611391* | 1375239* | 2445808* |
| GPU post oracle vs ref：mismatch / max_abs | 108 / 4.88e-4 | 181 / 4.88e-4 | 374 / 4.88e-4 |
| **e2e final vs ref：PSNR** | **52.12 dB** | **54.84 dB** | **51.37 dB** |
| e2e final vs ref：max_abs / mean_abs | 0.0630 / 5.7e-4 | 0.0542 / 3.3e-4 | 0.0967 / 8.0e-4 |
| history GPU vs ref：mismatch / total | 141161 / 230400 | 79488 / 518400 | 194864 / 921600 |
| recurrent GPU vs ref：mismatch / total | 302199 / 307200 | 678714 / 691200 | 1207390 / 1228800 |
| e2e vs bilinear PSNR | 32.88 dB | 39.69 dB | 33.08 dB |
| ref vs bilinear PSNR | 32.88 dB | 39.66 dB | 33.09 dB |
| e2e vs hr_truth PSNR（LANCZOS 2x 参考图） | 25.38 dB | 28.79 dB | 24.26 dB |
| ref vs hr_truth PSNR | 25.38 dB | 28.79 dB | 24.26 dB |
| bilinear vs hr_truth PSNR | 25.19 dB | 28.84 dB | 24.41 dB |
| NPU 输出 stats min/max | -10.90 / 1.48 | -10.90 / 1.48 | -15.86 / 2.15 |

\* f0 时 GPU 特征与参考特征只差 10/10/6 个 f16 元素（1-ulp tie，见 task-29 笔记），
`mo_ref` 由参考特征生成，所以与“同 x”几乎相同。

说明：
- 320x240 的 exact 路线（task-29）：e2e-vs-ref **83.91 dB**、max_abs 4.88e-4，
  NPU-vs-model 0 mismatch（逐位一致）。fast 路线同图只有 52.12 dB，差异完全由
  fast 14-pass 链的近似造成（NPU 输出与 exact 模型 99.5% f16 元素不同）。
- 最终图像 PSNR 虽然 51–55 dB，但**视觉与参考几乎不可区分**（见 montage / zoom PNG），
  而 vs 双线性 33–40 dB 说明确实在做重建而不是简单插值。
- vs `hr_truth`（LANCZOS 2x 降采样再放大回来的伪参考）PSNR 24–29 dB，且与双线性
  相当甚至略低（如 640x480：e2e 24.26 vs bilinear 24.41）。这是**预期**的：截图里
  大量文字/UI/二维码是高频硬边，LANCZOS 下采样-上采样的“理想恢复”本身有振铃，
  且 FSR4 会锐化边缘/去噪，而线性光处理（PNG sRGB 值当线性）也让 PSNR 偏低；
  该指标只用于 sanity check，不代表画质对比。
- history/recurrent 的 mismatch 大是因为 fast 链模型输出与 exact 不同，post 的
  时序分支自然不同（GPU post 本身是逐位正确的：oracle ≤1 ulp）。

### 3.2 320x240：fast vs exact（task-29）对照

| | exact full chain（task-29） | fast 14-pass（本任务） |
|---|---|---|
| IR / compiled nodes | 4133 / 4133 | 4101 / 4457（2 段） |
| 模型 vs exact | 0 mismatch（逐位一致） | 611391/614400（PSNR 18.41 dB） |
| post oracle | 同 task-29（≤1 ulp） | 108 / 4.88e-4 |
| **e2e vs ref** | **83.91 dB**（max 4.88e-4） | **52.12 dB**（max 0.0630） |
| NPU 耗时（单帧） | inst 0.52s + launch 0.34s；shell ~6.5s；device_total ~? s | inst 0.59s + launch 0.32s；shell 2.94s；device_total 3.03s |
| 全部产物 | `artifacts/xmnpu/fsr402_e2e/320x240/` | `artifacts/xmnpu/fsr402_e2e_fast/320x240/` |

结论：GPU pre/post 相同 → 差异只来自 NPU 链；fast 链误差在最终图像上是 52 dB 级。

### 3.3 480x360 temporal（reset + 2 帧平移）

| 帧 | reset | 平移 (LR px) | features mism / total | NPU-vs-model mism / PSNR | **e2e-vs-ref PSNR** / max | post oracle | history / rec mism |
|---|---|---|---|---|---|---|---|
| f0 | True | (0,0) | 10 / 1209600 | 1375239 / 19.10 dB | **54.84 dB** / 0.0542 | 181 (4.88e-4) | 79488 / 678714 |
| f1 | False | (2,1) | 728151 / 1209600 | 1375984 / 14.25 dB | **52.80 dB** / 0.0654 | 187 (4.88e-4) | 93894 / 686371 |
| f2 | False | (2,1) | 754697 / 1209600 | 1377501 / 12.54 dB | **52.83 dB** / 0.0635 | 60 (4.88e-4) | 93544 / 687072 |

- f1/f2 的 features mismatch 很大（~60%）是**预期级联**：f0 的 NPU 输出与 exact
  模型输出差 ~99.5% f16 元素 → GPU post 产出的 history/recurrent 与参考不同
  → f1 的 pre 历史/重投影特征在 1-ulp tie 上大量翻转（f16 舍入边界，值本身差 <1e-3）。
  和 task-29 exact 路线的 temporal 现象同类（那边是 pre 自身的 10 个 1-ulp tie 引发），
  只是 fast 链路输入差更大。
- 即使这样，e2e-vs-ref 图像 PSNR 仍稳定在 52.8 dB（与 f0 的 54.8 dB 接近，误差没有
  逐帧发散）；GPU post oracle 始终 ≤1 ulp（187/60 元素）→ GPU 时序 shader 正确。
- 注：f1/f2 与 `hr_truth`（对齐 f0）内容错位，跳过 hr_truth PSNR（JSON 里有
  `hr_truth_note`）。

---

## 4. 结果：耗时

设备：`Mali-G2-Ultra-NX MC16`（GPU 计算，Vulkan 1.2 compute，fp16 storage）；
NPU：玄戒O3，runner `tools/npu/out/xmnpu_kgraph_run`（md5 见 JSON `npu.runner_md5`）。
GPU pre/post 的 `kernel_ms` 是设备端 dispatch 计时（repeat=3 取均值），`wall_ms` 含
写输入 tensor / adb push/pull / 读输出。NPU 部分每帧 1 次（single）或 2 次（split）
shell 调用；`device_total_ms` = push x 开始到 pull out 结束的墙钟。

### 4.1 prepare（host build+compile+push 静态权重，每 profile 一次）

| profile | build | compile(+arena) | local_prep | push elfs | push plan+tar | unpack | **prepare total** | static tar |
|---|---|---|---|---|---|---|---|---|
| 320x240 | 193 ms | 207 ms | 441 ms | 441 ms | 1026 ms | 177 ms | **2.49 s** | 57.2 MB |
| 480x360 | 421 ms | 504 ms | 1045 ms | 386 ms | 2102 ms | 432 ms | **4.89 s** | 129.1 MB |
| 640x480 | 698 ms | 954 ms | 1674 ms | 436 ms | 3492 ms | 494 ms | **7.75 s** | 223.5 MB |

（static tar 是 f16 权重以 hex 文本转二进制后的全部输入；480x360 的 A+B 两份。
push 走 adb，约 25–60 MB/s。）

### 4.2 单帧端到端（reset；oracle post 不计入 totals）

| 阶段 | 320x240 | 480x360 | 640x480 |
|---|---|---|---|
| GPU pre kernel / wall | 0.44 ms / 817 ms | 0.30 ms / 863 ms | 0.44 ms / 963 ms |
| NPU push x | 48.7 ms | 51.1 ms | 123.9 ms |
| NPU shell（instantiate + launch + plan 解析/建图 + 日志） | 2936.7 ms（single） | 4427.5 + 2729.4 ms（A+B） | 14551.1 ms（single） |
| — 其中 instantiate（2/5/7 段之和） | 592.4 ms | 1516.0 ms | 3323.2 ms |
| — 其中 launch（`graph-launch avg`） | 323.2 ms | 741.4 ms | 1312.6 ms |
| — 其中 plan 解析/建图/日志等（shell − inst − launch） | ~2021 ms | ~4900 ms | ~9915 ms |
| NPU cross 传输（split 才有） | – | 125.5 ms | – |
| NPU pull out | 47.5 ms | 70.4 ms | 123.8 ms |
| **NPU device_total** | **3032.9 ms** | **7414.1 ms** | **14798.8 ms** |
| GPU post kernel / wall | 0.17 ms / 479 ms | 0.48 ms / 635 ms | 0.68 ms / 651 ms |
| **pipeline_kernel_ms**（pre+inst+launch+post） | 916.2 ms | 2258.1 ms | 4636.9 ms |
| **pipeline_wall_ms**（pre wall + NPU device_total + post wall） | 4329.8 ms | 8911.3 ms | 16412.8 ms |
| host 参考链（pre+exact model+post） | 461.1 ms | 1044.9 ms | 1978.2 ms |
| 脚本总耗时 wall_s（含 prepare+参考+PNG） | 9.1 s | 17.5 s | 30.0 s |

### 4.3 480x360 temporal3（3 帧）

| 帧 | NPU push x | shell A + B | instantiate（5 段） | launch | transfer（push+cross+pull） | device_total | GPU pre wall / kernel | GPU post wall / kernel |
|---|---|---|---|---|---|---|---|---|
| f0 | 58.2 ms | 4385.6 + 2774.4 ms | 1494.6 ms | 742.0 ms | 250.0 ms（115.5 cross + 76.3 pull） | 7421.1 ms | 883.8 / 0.50 ms | 634.0 / 0.46 ms |
| f1 | 63.9 ms | 4408.7 + 2804.7 ms | 1529.5 ms | 742.6 ms | 252.8 ms（127.3 cross + 61.6 pull） | 7472.5 ms | 828.3 / 0.89 ms | 497.6 / 0.27 ms |
| f2 | 46.1 ms | 3887.0 + 2763.3 ms | 1316.6 ms | 741.7 ms | 238.2 ms（125.5 cross + 66.6 pull） | 6895.0 ms | 833.3 / 1.69 ms | 610.7 / 0.46 ms |

totals：pipeline_kernel 6571.1 ms，pipeline_wall 26076.3 ms，npu device_total 21788.6 ms，
npu transfer 741.0 ms，prepare 4.86 s，host 参考链 3681.4 ms，脚本 wall 41.8 s。

### 4.4 瓶颈结论

1. **NPU 侧真正计算很快**：launch 单帧（全部段）仅 0.32 s（320x240）→ 0.74 s（480x360，
   A+B）→ 1.31 s（640x480，分成 7 段顺序 launch）。GPU pre/post kernel 更是 <1 ms。
2. **耗时主要在 runner 的每次进程启动**：
   - 每次调用都要重读 plan 文本（3.0 / 7.4 / 12.2 MB）、建图（4101/9370/14934 node，
     每段 3000 node 再 instantiate 一次：2/5/7 次 instantiate = 0.59/1.52/3.32 s，
     首段 instantiate 最贵、后续段较便宜）；
   - shell 里还有 plan 文本解析 + 节点创建 + 日志输出（640x480 stdout 约 10 万行，
     经 adb 传回）等，约 2.0 s（320x240）/ 4.9 s（480x360）/ 9.9 s（640x480）；
   - split 多一次 A→host→B 的 cross 传输（125 ms）与第二份 shell 启动。
3. 单帧 320x240 的 pipeline_wall 4.33 s 中：GPU pre wall 0.82 s + post wall 0.48 s
   （其中 adb runner 进程启动/读写 tensor 的固定开销），NPU 3.03 s。GPU 侧 wall 的
   固定开销来自 `prepost_gl.DeviceRunner` 每帧起一次 host→device runner 进程 +
   写/读数据文件（kernel 本身 ≤0.5 ms）。

**可行的后续优化（未做，属 runner/管线工程而非本任务是也）**：
- runner 常驻进程（跨帧复用 plan/图/instantiate，只换 x buffer）→ 可省掉每帧
  ~2–10 s 的启动开销，直接跑 launch 0.3–1.3 s/帧；
- 减少 stdout 日志（`--no-inspect` 已关节点类型检查，但每节点一行 `midaGraphAddKernelNode`
  仍打印）；
- GPU pre/post 侧也常驻 runner（省 adb 进程与文件 IO，kernel 可到 <1 ms 量级）；
- 用二进制 plan 或更快解析；640x480 可考虑 split 成 2 份并行？—单 NPU 顺序执行无收益。

---

## 5. 产物与复现

### 5.1 产物（均在 `artifacts/xmnpu/fsr402_e2e_fast/`）

- 顶层汇总：`e2e_fast_results.json`（4 个 tag：320x240、480x360、640x480、480x360_temporal3）
- 每个 profile 子目录：
  - `lr_input.png`、`hr_truth.png`
  - `bilinear.png`、`e2e_final.png`、`ref_final.png`、`e2e_absdiff.png`（×16 增益，
    e2e vs ref）、`post_oracle_final.png`（temporal 帧带 `_f0/_f1/_f2` 后缀）
  - `montage_bilinear_e2e_hrtruth.png`：2 行 × 3 列 = 上排 LR最近邻放大 | bilinear |
    e2e；下排 hr_truth | ref | absdiff×16
  - `zoom_center_bilinear_e2e_ref_hrtruth.png`：中心 1/4 区域 ×3 最近邻放大 4 联
    （bilinear | e2e | ref | hr_truth）
  - `e2e_result.json`：完整逐帧指标/耗时/输入源/设备信息/NPU plan 信息
  - temporal3 额外有 `montage_temporal_f1_f2.png`（2 行 × 5 列：LR最近邻 | bilinear |
    e2e | ref | absdiff×16，f1/f2）
- `tmp/`：每帧的 GPU 输入输出、NPU 设备日志（`tmp/fast_<tag>/npu_logs/f0_S.log` 等）、
  plan/静态 tar 等中间文件（不在交付视觉产物里）。

### 5.2 复现命令（在仓库根目录）

```bash
# 三个 profile（320x240 + 480x360 + 640x480；各一次 reset 单帧）
tools/mlvenv/bin/python tools/fsr4/e2e_fast_demo.py --profile all

# 单独 480x360（split@9）或 640x480（single）
tools/mlvenv/bin/python tools/fsr4/e2e_fast_demo.py --profile 480x360

# 480x360 3 帧 temporal（reset + 2 帧 pan）
tools/mlvenv/bin/python tools/fsr4/e2e_fast_demo.py --profile 480x360 --frames 3 \
    --tag 480x360_temporal3

# 指定其它图片（auto | synthetic | /path | adb:/sdcard/...）
tools/mlvenv/bin/python tools/fsr4/e2e_fast_demo.py --profile 640x480 \
    --source adb:/sdcard/DCIM/Screenshots/<file>.jpg
```

依赖：设备 `adb -s 192.168.233.158:5555`（root，`su -c` 可用；只写
`/data/local/tmp/fsr4_npu/e2e_fast_demo` 与 `/tmp`，不 remount、不碰系统分区）；
host 端 `tools/mlvenv/bin/python`、glslangValidator/spirv-val（prepost_gl 首次编译
shader 用）。设备端串行锁 `/data/local/tmp/fsr4_npu/.devlock`（GPU runner 与 NPU
runner 都 `flock -x`）。

---

## 6. 局限与待办

- **fast 链是近似**：NPU 输出不是 exact 模型；若产品需要与 `fsr4_ref` 一致的模型
  输出，请用 task-29 的 exact 路线（`tools/fsr4/e2e_demo.py`）或修复 fast 链节点
  （见 `notes/xmnpu-fsr402-fast.md` §9 等）。本 demo 的价值是：在 480x360/640x480
  这样 exact 路线跑不动的分辨率（exact 480x360 = 9370+ nodes? 实际 exact full chain
  在 480x360 已需 split@?、640x480 SIGSEGV，见 task-29 笔记），fast 链能把真实截图
  的 GPU pre → NPU → GPU post 全链路跑通，并量化误差/耗时。
- **depth=0 / velocity=0**：单帧 reset 下 pre 不采样 depth/velocity；temporal3 用
  LR 像素平移作为 velocity，depth=0（clamp 到近平面），对 constant-velocity 场景
  无影响，对真实运动/depth 未验证。
- **色彩/曝光**：PNG sRGB 值直接当线性喂入（与 task-29/阶段 A 备注一致）；
  曝光=1、无 exposure texture；未做 sRGB 编码回写。
- **单帧耗时主要不是 NPU 计算**：见 §4.4；常驻 runner 是最直接的优化方向（未做，
  超出本任务范围）。
- **GPU wall 开销**：pre/post 每帧各起一次 DeviceRunner（adb + 文件读写），
  kernel 0.2–0.7 ms 但 wall 0.5–1.0 s；这是 `prepost_gl` 现有实现的固定开销。
- **480x360 split@9 的 A/B 中间输出**走 host 中转（pull→push），125 ms/帧；可改为
  设备端直接落到 B 目录（runner 支持 out 路径到 ../B 吗？目前 out_list 固定相对
  cwd，需 runner 改动，未做）。
- 6 个 f16 特征差异（GPU vs host pre，1-ulp tie，因 Mali FMA 与 host 浮点舍入差异）
  是已知现象；本 fast demo 下它们会叠加到 fast 链误差里（f0 e2e 52–55 dB 已包含）。

---

## 7. 验收对照（task-31 要求）

| task-31 要求 | 完成情况 |
|---|---|
| 写 `tools/fsr4/e2e_fast_demo.py` 复用 fast.py | ✅ 只读 import fast.py/e2e_demo/prepost_gl；含 `FastChain`（single/split@9）、`parse_fast_log`、montage |
| GPU pre → NPU fast 链 → GPU post，真实图片 | ✅ 3 张真机截图 + temporal3，全部走 Mali pre/post shader + NPU runner |
| 480x360（split@9，A 输出 p02/p09 喂 B）、640x480 single、320x240 对照 | ✅ 全部通过（数值见 §3） |
| NPU vs exact 模型同 x 的 mismatch/PSNR | ✅ 18.4/19.1/17.8 dB（peak=1），99.5% f16 元素不同（近似链设计内） |
| GPU post 正确性（oracle） | ✅ ≤1 ulp f16（60–374 元素，max 4.88e-4） |
| e2e vs ref 图像 PSNR/max | ✅ 52.12/54.84/51.37 dB；temporal 52.80/52.83 dB |
| vs bilinear / hr_truth PSNR | ✅ §3.1 表 |
| 耗时（GPU pre/post、NPU inst/launch/传输/shell、端到端、prepare） | ✅ §4 表 + JSON `totals`/`npu` |
| PNG 产物（lr/bilinear/ref/e2e/absdiff/hr_truth）+ montage/zoom | ✅ §5.1 |
| 与 task-29 320x240 83.91 dB 对比 | ✅ §3.2（fast 52.12 dB；差异归因于链近似） |
| JSON 汇总 artifact | ✅ `artifacts/xmnpu/fsr402_e2e_fast/e2e_fast_results.json` + 每 profile `e2e_result.json` |
| 写入范围 | ✅ 仅 `tools/fsr4/e2e_fast_demo.py`、`notes/xmnpu-fsr402-e2e-fast.md`、`artifacts/xmnpu/fsr402_e2e_fast/**`；未改其它文件 |
