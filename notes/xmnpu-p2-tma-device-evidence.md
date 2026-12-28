# P2 TMA/AB2b 设备证据调研：三描述符 B box>1（2026-12-28）

- 执行：beam-tma-evidence（子代理，分支 `beam/p2-tma-device-evidence`，baseline `532a825`）。
- 目标：在真机/厂商库/ROM/设备已有模型与编译产物/AINR 样本/缓存/NPU 运行时数据中，寻找/排除 3 描述符 TMA 组合中 **B 描述符 box rows > 1** 的可审计证据。
- 结论：**未找到可审计证据；AB2b blocker 维持。** 本轮未生成新 ELF/plan/描述符组合，未运行未验证内核；设备上只做只读查询与文件 hash/静态分析。

## 0. 结论摘要

1. 设备健康与 root 正常（KernelSU root 可用，boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a`），因此本轮可做受限只读设备调查。
2. 只读设备调查覆盖 `/data/local/tmp/npu`、`/data/local/tmp/onnx_demo`、`/odm/etc/camera/aidrc*.bell`、`/vendor/etc/npu/models/ainr`、vendor 库与 65 个 NPU ELF。未发现 3 描述符 B box>1 样本、plan、符号或字段编码依据。
3. 设备 vendor 库 `libxnumd.so`/`libxnnl.so` 的 relevant symbols（`MIBoxTmaLsArgsInit/Update`、`xnnlSetTensorDescriptorBoxInfo`）只显示 TMA 描述符初始化/box-info API，不提供 B box8 的 `f00/f10/cfg/窗口` 语义；`libxnumd.so` strings 无 box rows/P3[1] 字段解码信息。
4. AINR 厂商模型 hash 与 host `device_samples_20261228` 一致（`model_id_9` sha256 `1914eedcffd8...`），无额外 3-desc B box>1 证据；`aidrc*.bell` 为 OMDL，无 ELF magic/可审计 TMA 几何。
5. `/data/local/tmp/npu/elfs` 65 个 ELF 为 stock NPU kernel family（f00/f10 值如 `0x1700c/0x100c` 或 `0x...0c`），不是 xmnpu DemoAdd 3-desc family；不能作为 3-desc B box8 证据。
6. 因此不能合法构造 probe D；不得猜 `f00/f10` 低字段、窗口基址或 P3[1] 关系。AB2b 仍阻塞，后续仍需字段解码或已验证参考 ELF。

## 1. 设备健康与授权记录

执行时间：2026-12-28（Asia/Shanghai）。

只读健康检查（均用 host `timeout` 包裹，串行持锁）：

```bash
adb -s 192.168.233.158:5555 get-state
adb -s 192.168.233.158:5555 shell getprop ro.product.device
adb -s 192.168.233.158:5555 shell su -c id
adb -s 192.168.233.158:5555 shell cat /proc/sys/kernel/random/boot_id
```

结果：
- `get-state`: `device`
- `ro.product.device`: `yingtian`
- `su -c id`: `uid=0(root) gid=0(root) groups=0(root) context=u:r:ksu:s0`
- `boot_id`: `26dedf3e-08ea-45fa-84f7-a615a0c1101a`

持锁方式（所有 `su -c` 查询均使用）：

```sh
( flock -n 9 || { echo NOLOCK; exit 1; }; <command>; ) 9>/data/local/tmp/fsr4_npu/.devlock
```

未执行重启、remount、系统分区写入、用户数据访问、BL/刷机操作。设备未重启；root 仍可用。

## 2. 实际设备操作清单与结果

| 操作 | 目标 | 结果 |
|---|---|---|
| `adb pull` vendor 库 | `/data/local/tmp/npu/libxnumd.so`, `libxnnl.so` | 成功，主机 `/tmp/beam_inv/libs` |
| `adb pull` onnx_demo | `/data/local/tmp/onnx_demo` | 成功，15 文件 |
| `adb pull` aidrc bells | `/odm/etc/camera/aidrc_vela_{tele,ultra,wide}.bell` | 成功，3 个 OMDL，wide=tele hash |
| `adb pull` vendor AINR | `/vendor/etc/npu/models/ainr/model_id_9/AINR_WIDE_BINNING_MODEL_1.bell` | 成功，hash 与 host 样本一致 |
| `adb pull` npu elfs | `/data/local/tmp/npu/elfs` | 成功，65 个 ELF |
| `adb pull` copy.mida | `/data/local/tmp/npu/copy.mida` | 成功，569 bytes，非 MIDA ELF |
| 只读 `find` | `/data` 下 `.bell/.nb/.mida/.omdl`、`/data/data/com.xiaomi.cameramind` | 仅 vendor/odm 模型；cameramind 无模型 |
| 只读 `readelf`/`nm`/`strings`/`llvm-objdump` | device libs、AB2a ELF | 成功，见下 |
| 设备上未运行 | 未验证 TMA 内核、未跑 probe D、未生成 ELF | 符合安全红线 |

设备写入范围：仅 `/data/local/tmp/fsr4_npu` 中的临时脚本（`beam_hashlibs.sh`、`beam_cam.sh`、`beam_bell.sh`）；这些脚本只做只读查询，未在最终提交中保留。未写 `/tmp` 以外的设备路径。主机临时文件放在 `/tmp/beam_inv`，未提交。

## 3. 主要静态分析结果

### 3.1 vendor 库符号与字符串

`libxnumd.so`（device sha256 `135a5fe63468caf73ae2e68f8c185b8db5640635465033dc9815369d116d4c86`，与 `/vendor/lib64/libxnumd.so` 相同；host shim sha256 `49361473...` 不同）：

导出 TMA 相关符号：
- `MIBoxTmaCpArgsInit` @ `0x85e70`
- `MIBoxTmaLsArgsInit` @ `0x85fbc`（size `0x1f8`）
- `MIBoxTmaLsArgsUpdate` @ `0x861b4`

反汇编 `MIBoxTmaLsArgsInit` 显示它是一个 64-byte TMA descriptor 初始化器：从寄存器/栈参数打包 `f00`/`f10`-style 字段、窗口/stride/box 相关立即数与 bind 字，但不暴露字段语义；无法从中推出 3-desc B box8 的合法值。`MIBoxTmaLsArgsUpdate` size `0x28`。

`libxnnl.so`（device sha256 `c3f96635d3d073f5ebae36e6fc5f6343ccf7406ade24a51caad824d0aec80d8d`）：
- `xnnlSetTensorDescriptorBoxInfo` @ `0x571314`（size 208）。
反汇编显示仅当 tensor descriptor `+0x14 != 0` 时写 `x8+0x70 = (x1,x2)`、`x8+0x6c = 1`；这是 tensor descriptor box-info setter，不是 3-desc B TMA `f00/f10` 字段解码。

`strings libxnumd.so | grep -iE 'tma|box|descriptor'` 只返回内存/缓存/ profiling 字符串（`MIBoxTma...`、`RESULT_*TMA*`、`KernelCacheInfo tma_ld_en...`），没有 `box rows`、`P3[1]`、3-desc B 字段公式。

### 3.2 设备模型与 ELF

- `/vendor/etc/npu/models/ainr/model_id_9/AINR_WIDE_BINNING_MODEL_1.bell` sha256 `1914eedcffd8aa92ac690a390ad906981d35ccf4d58703ea1e8fffe58f7b729d`，与 host `device_samples_20261228` 样本一致。已有 field evidence note §10 已审计：无 3-desc B box>1 证据。
- `/odm/etc/camera/aidrc_vela_{tele,ultra,wide}.bell`：
  - tele sha256 `b591b3f0f2a65b43155e3285a939f7305f68ab359981059de34ec4773f8ef007`
  - ultra sha256 `fefbc234cfbce945d635b9c83264f7a28c871cbbadfbb05cec6677aa5f988e46`
  - wide sha256 `b591b3f0f2a65b43155e3285a939f7305f68ab359981059de34ec4773f8ef007`
  - 文件头为 `OMDL` 容器；扫描 `\x7fELF` 无命中。未发现可审计 NPU ELF/TMA 几何。不能作为 B box8 证据。
- `/data/local/tmp/npu/elfs`：65 个 ELF，均为 stock NPU kernel family。f00/f10 值域与 2-desc/unary 家族一致（例如 `0x1700c/0x100c`），不是 xmnpu DemoAdd 3-desc family（A `0x1b010`、B `0x10`、C `0x1006`）。不能作为 3-desc B box8 证据。
- `/data/local/tmp/onnx_demo/demo.plan`：所有 3-desc TMA 几何为 `512,1,1:512,1,1,1:512,1,1,1`（box1）。
- `/data/local/tmp/npu/copy.mida`：569 bytes，非 MIDA ELF，无关。

### 3.3 已有 AB2a ELF 静态对照（只读）

`artifacts/xmnpu/p2gemm_static/ab2/probe_ProbeGemmAb2aM8K1N512F32_7cca64e1d8.elf`（sha256 `7cca64e1d8b31eedfc6fdec9320315866d7d905ffd7709cbc85ccb433ef4f395`）：
- f00 @ word34 = `0xf00000000001b010`
- f00 @ word49 = `0xf000000000000010`
- f10 @ word98 = `0xf100000000001006`
- plan geometry: A/B/C box `512,1,1`, tensor `512,8,1,1`, dispatch=8。

这确认了 3-desc family 的已知 box1 值，但没有 B box8 对应值。

## 4. 候选证据表与判定

| 候选 | 路径/符号 | hash/地址 | 判断 |
|---|---|---|---|
| vendor libxnumd TMA init | `/data/local/tmp/npu/libxnumd.so` / `MIBoxTmaLsArgsInit` | sha256 `135a5fe6...`; `0x85fbc` | 仅初始化 API，无 B box8 字段语义；不算证据 |
| vendor libxnnl box info | `/data/local/tmp/npu/libxnnl.so` / `xnnlSetTensorDescriptorBoxInfo` | sha256 `c3f96635...`; `0x571314` | tensor descriptor API，不提供 kernel `f00/f10` |
| AINR vendor model | `/vendor/etc/npu/models/ainr/model_id_9/...` | sha256 `1914eedc...` | 与 host 样本一致；无 3-desc B box>1 证据 |
| aidrc OMDL | `/odm/etc/camera/aidrc_vela_*.bell` | sha256 `b591b3f0...` / `fefbc234...` | 无 ELF magic，无可审计 TMA 几何 |
| stock NPU ELF | `/data/local/tmp/npu/elfs/*` | 65 files | stock family，非 3-desc DemoAdd family |
| onnx_demo plan | `/data/local/tmp/onnx_demo/demo.plan` | n/a | 所有 3-desc TMA box1 |
| AB2a ELF | `artifacts/.../probe_ProbeGemmAb2a...elf` | sha256 `7cca64e1...` | 仅 box1 证据 |

## 5. 对 AB2b 的影响

- 设备调查**没有解除** AB2b blocker。仍缺少：
  1. 3-desc B box>1 的可审计参考样本（含 B slot 的 `f00`、B/C 窗口字、plan P3[1]）；
  2. `f00/f10` 低字段语义或 B box8 合法 setup；
  3. B box8 与 C 窗口/时序约束证据。
- 不得因 AINR 样本值域更宽而外推 B box8 字段；arg slot 数与 f00/f10 数量的相关性不是字段语义证据。
- gather 反例仍然有效：`f10` 可在 plan P3[1] 变化时保持固定，因此不能把 P3[1] 与 f00/f10 低字段建立线性关系。
- 因此本轮不生成 AB2b 候选 ELF/plan/input/expected/meta/SHA256SUMS，不修改 guard，不登记 SHA，不开设备窗。

## 6. 下一步建议

优先级最高：
1. 解码 `f00/f10` 的 17–18 bit 字段语义，或获得厂商/ROM 中可审计的 3-desc B box>1 参考 ELF/plan。
2. 若获得参考样本，先离线构造最小搬运/无 ALU 控制，证明 B box8 setup/窗口/同步；再恢复 M=1,K=8 顺序累加。
3. 在用户明确批准单窗、单次、超时、持锁、失败即停的前提下，才可考虑设备只读/单窗验证；任何新 ELF/plan 必须先通过本地静态校验与 guard 合同。
4. 若仍无字段语义，继续将 AB2b 作为 blocker，并探索图级 K=1 输出归约作为独立方向（不等同于 B box8）。

## 7. 限制

- 本轮未做设备端 NPU 执行，未生成 probe D，未修改系统分区或用户数据。
- 本轮未对 `/odm` aidrc OMDL 做反编译推断；仅记录无 ELF magic/无可审计 TMA 几何。
- 本轮结论依赖现有离线语料与只读设备查询；若后续出现新的 3-desc B box>1 参考，需要重新扫描并更新本笔记。
