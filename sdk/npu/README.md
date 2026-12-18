# sdk/npu — 玄戒 O3（VIP9000 MP6）NPU 离线 NBG 编译工具链

> 状态（2026-12-16 03:16）：**FSR4 4.0.2 INT8 balanced 全 14 pass 已编译为 VPMN NBG**（目标 `VIP9000NANOQI_MP6_PID0X1000002B`）。编译在 host（x86_64 + qemu-aarch64 user-mode + 设备厂商编译器库）完成；设备端执行器 `fsr4_timvx_run` 已写好并在 qemu 下通过了 OVX/TIM-VX **NBG 加载**（`Compile()=1`），但 qemu 无 NPU，`Run()` 为 no-op（输出全零），**数值执行与性能对拍仍需真机**（平板当前不可连）。

## 结论

- 用设备 vendor 的 VeriSilicon 编译器闭包（`libovxlib.so` 1.2.19、`libOpenVX.so`、`libOpenVXU.so`、`libVSC.so`、`libCLC.so`、`libArchModelSw.so`、`libNBGlinker.so`、`libNNArchPerf.so`、`libGAL.so`）+ 开源 **TIM-VX 1.2.22**（本包 `lib/libtim-vx.so`）即可在 host 离线编译 NBG，无需平板。
- FSR4 图：单输入 fp16 `WHCN {W,H,8,1}`（7 有效通道）、单输出 fp16 `{W,H,8,1}`；103 个 op、104 个权重张量；NBG 解析层数 56（v1-fixed、VPMN 1.33、product `0x1000002b`）。
- 产物：`out/fsr4_64x40.nbg`（417,360 B，3.85 s）、`out/fsr4_1080p.nbg`（6,307,384 B，2 m 33 s）；清单 `out/manifest_npu.json`；详见 `notes/npu-fsr4-nbg.md`。
- 限制：qemu 无 NPU 硬件，**NBG 只做了编译与结构校验，未执行**；数值语义与已通过 host 验证的 TOSA/WGSL 降级一致（见主报告 §7–§8），设备侧仍需对拍。
- 执行器：`bin/fsr4_timvx_run --nbg out/fsr4_64x40.nbg --w 64 --h 40 --input out/fsr4_64x40_input_nchw.f16 --output out.f16`（TIM-VX `ops::NBG` 载入 + `Graph::Compile/Run`）；在 qemu 下 `Compile()=1`（NBG 被设备 NBG 加载器接受）、`Run()=1` 但 no-op（真输入/零输入输出均全零）；已备 64×40 输入/参考输出向量与 `scripts/npu_compare.py` 对拍脚本。
- IO 布局：TIM-VX 张量为 WHCN `{W,H,8,1}`，OVXLIB 内存布局为 **NCHW**（`(8,H,W)` float16，W 最快；见 TIM-VX `docs/Programming_Guide.md`："WHCN in OpenVX is NCHW in Caffe"），不是 NHWC；权重 OIHW。上机时输入文件须按 `(8,H,W)` 准备。

## 目录

| 路径 | 内容 |
|---|---|
| `out/` | FSR4 NBG（64×40、1080p）、`fsr4_64x40_input_nchw.f16` / `fsr4_64x40_ref_out_nchw.f16`（设备测试向量）、`manifest_npu.json` |
| `bin/` | aarch64 预编：`fsr4_timvx_gen`（按 `--w/--h/--out` 生成 NBG）、`fsr4_timvx_run`（载入 NBG 执行）、`timvx_probe`、`optest`（op 支持矩阵）、`id_probe` |
| `src/` | `fsr4_builder.h`、生成的 `fsr4_timvx_gen.cc`、`fsr4_timvx_run.cc`、`prop_shim.cc`（qemu 下 `vendor.VIV_GPU_FILE` 属性 shim）、`timvx_probe.cc`、`optest.cc`、`id_probe.cc` |
| `scripts/` | `gen_fsr4_timvx.py`（从 `tools/fsr4/model.json`+weights 生成 C++）、`make_rootfs.py`（从 `rom/` 搭 qemu rootfs 符号链接农场）、`build_runner.sh`（NDK 编 `fsr4_timvx_run`）、`npu_compare.py`（真机输出 vs 参考 NPZ 对拍） |
| `lib/` | `libtim-vx.so` + 8 个厂商编译期库（小体积；设备端还需要设备自己的 `/vendor/lib64` 闭包，可用 `rom/vendor_root/lib64` 或上机时 push） |
| `include/` | TIM-VX 公共头 |
| `notes/` | `npu-fsr4-nbg.md` 完整记录（工具链、坑、算子矩阵、图结构、上机计划） |

## 复现（工作区布局，需要 `tools/fsr4/`、`tools/mlvenv/`、`tools/android-ndk-r27c/`、`tools/qemu-root/`、`rom/`）

```bash
# 1) 生成 C++（venv 有 numpy；系统 python3 没有）
tools/mlvenv/bin/python3 tools/npu/gen_fsr4_timvx.py   # → tools/npu/build/fsr4_timvx_gen.cc
# 2) 用 NDK 编 aarch64 生成器（49MB 内已含运行时库，NDK 仅编译需要）
$NDK/aarch64-linux-android35-clang++ -std=c++17 -O2 -rdynamic \
  -I tools/npu/build/timvx-install/include -I tools/npu/src \
  tools/npu/build/fsr4_timvx_gen.cc tools/npu/src/prop_shim.cc \
  -L tools/npu/build/timvx-install/lib -ltim-vx -L tools/npu/vivsdk/lib -lGAL \
  -Wl,-rpath,/vendor/lib64:/system/lib64 -Wl,--dynamic-linker=/system/bin/linker64 \
  -Wl,--allow-shlib-undefined -o tools/npu/build/fsr4_timvx_gen
# 3) 搭 rootfs（符号链接，无需复制大文件；或用本包脚本改编路径）
tools/mlvenv/bin/python3 tools/npu/make_rootfs.py
# 4) qemu 运行（注意 guest 写 /tmp 会落到宿主 /tmp）
env -i PATH=/system/bin:/vendor/bin HOME=/data/local/tmp TMPDIR=/tmp \
  tools/qemu-root/usr/bin/qemu-aarch64-static -L tools/npu/rootfs \
  tools/npu/build/fsr4_timvx_gen --w 1920 --h 1080 --out /tmp/fsr4_1080p.nbg
```

- 关键坑：libGAL 在 qemu 下需 `vendor.VIV_GPU_FILE` 属性（`prop_shim.cc` 返回 config 路径，否则 `gcoOS_GetEnv` 空指针崩溃）；身份查询需 TIM-VX Context 初始化后才成功（chip_model `0x9000`、revision `0x9205`、product `0x0509000b`、eco `0x60000000`、customer `0x1000002b`）。
- op 支持（编译级）：int8 conv/deconv（int32 bias）、fp16 conv、DataConvert 全向、Add/Relu/Slice/Concat 均 OK；`int8→fp16 conv` 与 `fp16 bias deconv` 被编译器拒绝（FSR4 生成器已绕开：p0 fp16 conv + DataConvert；p13 DeConv int8 in + int32 bias + fp16 out）。

## 执行器与 qemu 载入检查（无 NPU 硬件）

```bash
# 编译（工作区）
tools/npu/build_runner.sh    # 或 sdk/npu/scripts/build_runner.sh（路径按工作区布局）
# qemu 下运行：加载 NBG + Compile + Run + 取输出
env -i PATH=/system/bin:/vendor/bin HOME=/data/local/tmp TMPDIR=/tmp \
  tools/qemu-root/usr/bin/qemu-aarch64-static -L tools/npu/rootfs \
  sdk/npu/bin/fsr4_timvx_run --nbg sdk/npu/out/fsr4_64x40.nbg --w 64 --h 40 \
    --input sdk/npu/out/fsr4_64x40_input_nchw.f16 --output /tmp/out.f16
# 结果（2026-12-16）：Compile status=1；Run status=1；out.f16 全零（no-op）
```

- `Compile()=1` 说明 OVX/TIM-VX 的 NBG 加载器（`vsi_nn_op_nbg` → `vxoBinaryGraph_LoadNBG`）接受了该 NBG；`Run()` 在无 NPU 硬件的 qemu 下返回 1 但不执行（零输入与真实输入输出均为全零），日志无错误。
- 反证：同一 NBG 截断到 100 B 后 `Compile status=0`，OVXLIB 报 `Create node[0] NBG fail`（`vendor/xring/ai/compiler1225/.../vsi_nn_graph.c:compute_node:447`）；随机字节 NBG 触发 SIGSEGV；改 magic 被 runner 拒绝。即 `Compile()` 确实走了设备版 OVXLIB 1.2.19 的 NBG 解析/建图路径。
- 真机对拍：`python3 sdk/npu/scripts/npu_compare.py --ref sdk/tools/fsr4/tests/fsr4_ref_64x40_seed0.npz --device-out out.f16`（默认把设备输出按 `(8,H,W)` 读后转 `(H,W,8)` 与参考比；也打印按 NHWC 直接读的指标）。

## 上机（待平板可连）

1. `adb push sdk/npu/{bin,out,lib}` 到 `/data/local/tmp/fsr4_npu`；root 后设 `LD_LIBRARY_PATH=/vendor/lib64:/data/local/tmp/fsr4_npu/lib` 与 `VIV_GPU_FILE=/vendor/etc/npu/compiler/VIP9000NANOQI_MP6_PID0X1000002B.config`（或使用带 prop_shim 的二进制）。
2. 复测编译：`fsr4_timvx_gen --w 64 --h 40 --out /tmp/t.nbg`；执行：`fsr4_timvx_run --nbg out/fsr4_64x40.nbg --w 64 --h 40 --input out/fsr4_64x40_input_nchw.f16 --output /tmp/out.f16`；若厂商库版本冲突用 `scripts/build_runner.sh` 重编或改用 `lib/` 闭包。
3. 对拍（`npu_compare.py` 或 `fsr4_64x40_ref_out_nchw.f16`），期望 SNR ≈29 dB、约 96.5% 元素 0 差；再按 1080p 种子输入测端到端时延。
4. 若执行失败回退：先查 `VIV_GPU_FILE`/设备节点/权限；再回退「TIM-VX 运行时构图 + `Graph::Run`」或 NX/TOSA VGF 路线（已就绪）。
