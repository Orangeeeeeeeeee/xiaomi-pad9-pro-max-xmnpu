# 能否逆向 xnnl kernel 编译器？——可行性评估（2026-12-16）

## 结论
- 技术上不是绝对不可能，但属于**大型探索性工程**：需要从 686 个已编译 `.mida` kernel 机器码反推私有 ISA（如 `xmnpu` 目标），再重写「前端图 → 调度/tiling → 机器码」编译器；估计最小可用数周-数月，通用可用多人年，不建议作为当前主路线。
- 目标「整网在 NPU 上编译/执行」可以**不逆向 kernel 编译器**达成：xnnl 运行时 + 预编译 kernel 组合（已真机验证 conv/activation/concat/pad/quant 等），缺的少量算子用 CPU NEON 胶水或 GPU 着色器兜底；FSR 4.1.2 Lite 已全部 15 层卷积在 O3 NPU 上逐位一致，FSR 4.0.2 全 14 pass 可照此迁移（目前 4.0.2 真机走 Mali GPU VGF，NPU 上尚未跑过）。

## 证据
1. `rom/vendor_root/lib64/libxnnl.so` 内嵌 65 个 `.mida` 模块 / 686 个 kernel：
   - ELF `e_machine = 0x120 (288)`，ET_EXEC，LLD 16.0.6 链接；无公开 objdump/capstone 支持该 machine。
   - 自定义节类型 `0x70000030/31/32` = `.k_abi`(12B)、`.k_info`(12B)、`.k_arg`(2B×N)（ABI 已解码，见 `notes/xnnl-reverse.md`、`tools/kernel_abi.py`）。
   - 字符串含 `Linker: LLD 16.0.6`、大量 `llvm.xmnpu.kernel.<Name>.dsmem`（自研 LLVM 目标 `xmnpu` 生成的 dsmem 变量名），以及 `atten compiler`、planner 字段（`inSmemBytes_`、`weightL1bBytes_`、`sdpBlkSize`、`ewSmemBytes_`、`gwqSmemBytes_`、`outSmemBytes_`、`sharedMemBytes_`）。
2. 全 ROM 搜索：仅 `libxnnl.so` 含 `xmnpu` / `LLD 16.0.6`；无 clang/LLVM 可执行或库。`/vendor/etc/npu/compiler/` 只有 VIP9000 配置；`libVSC/libCLC/libNBGlinker/libNNVXCBinary/libOvx12VXCBinary/libArchModelSw` 是 VeriSilicon NBG 编译器（另一条路线），不是 xmnpu 后端。
3. 公开网络：无 xmnpu LLVM 后端 / 玄戒 NPU 编译器资料（同名 OpenIPC `xmnpu-models` 是海思 GK7205 摄像头 NPU，与本项目无关）。
4. 运行时可注入性：`libxnnl.so` 导出 `xnnlGetDiscreteElf*`（可读内嵌 ELF）；`libxnumd.so` 导出 `midaModuleLoadData` 等，理论上可加载自建 ELF 并自建 mida 图节点执行（绕过 xnnl 的「按名选内置 kernel」逻辑），但需完整掌握 mida kernel 节点参数打包与 `.k_arg` 语义。

## 若要立项：建议的最小试点（几天）
1. 提取 2–3 个最小 kernel（`demo_add_kernel`、`dequant_add`、unary）的 `.k_text` + 元数据。
2. 自写 ELF/元数据解析与指令长度/编码表，评估 ISA 可读性；尝试「原地小改机器码/换 unary 类型」并通过 mida 加载执行。
3. 能跑通再评估写汇编器/代码生成；否则放弃。

## 替代路线（推荐）
- A. **现有 kernel 组合整网**：Lite 剩余小算子改用 xnnl activation/concat/pad/quant（探针已验证这些 kernel 存在）；add 可用 concat+1×1 conv 恒等权重或 CPU 胶水；pre/post 保留 GPU（约 3–4 ms）。
- B. **FSR 4.0.2 迁 xnnl**：用已解 conv ABI + 权重/reference 映射 14 pass；deconv 用 1×1 conv + 重排或 GPU/CPU 兜底。
- C. **NBG 运行时兼容**：NBG 编译器已能整网编出 FSR4 4.0.2 NBG，只是 O3 上 `libNPURuntime` 的 O1 sft ABI 与 `hpc-rpc` 不匹配；写 shim 让 NBG 跑在 O3 上可复用现成编译器，但需吃透 NBG 执行/内存/firmware 协议，难度中-高。
