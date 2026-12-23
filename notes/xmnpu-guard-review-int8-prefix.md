# int8 shuffle 前缀诊断 ELF 审查（p341 DQ）

日期：2026-12-23 20:12（lead）

## 背景

int8 shuffle 整图真机输出与 host 语义参考不一致（见
`notes/xmnpu-int8-p1d-status.md`）。为定位首个分歧算子，用
`onnx.utils.extract_model` 截取前缀并在输出量化张量后追加
`DequantizeLinear`，编译为 f32 输出前缀。p341 只含 `QuantizeLinear` +
`QLinearConv`（3→24, 3×3, stride 2, 224→112）+ `DequantizeLinear`。

p341 的 elem ELF 为 `elem_647b1ed0.elf`（5 kernels），其中 4 个与已 pin 的
`artifacts/xmnpu/int8_full/elfs/elem_87a4f668.elf` 逐字节相同；第 5 个
`ElemAffineF32Kernel_0d8ff027` 不在已 pin ELF 中。

## 审查

- ELF sha256：`c6043b4c76fdcea577684dd09332831869f288b7a07479dc9a5c8fcc9a5edde9`
  （`artifacts/xmnpu/int8_prefix/p341/elem_647b1ed0.elf`）。
- 5 kernels 的 `arg`/`info` 均为 `000302030403060207020802` /
  `000000000000000007000000`，text 均 1152 B（144 words）。
- 缺失 kernel `ElemAffineF32Kernel_0d8ff027` 与已 pin 的
  `ElemAffineF32Kernel_53d999f2` 逐 word 比较：仅 word 62 不同。
  - 新 kernel word 62 = `0x70203f023d4e00fe`，low32 `0x3d4e00fe` =
    f32 `0.05029391497373581` = ONNX initializer `341_scale`。
  - 已 pin kernel word 62 = `0x70203f023d03f030`，low32 `0x3d03f030` =
    f32 `0.032211482524871826` = `347_scale`。
- 因此该 kernel 是同一 elem affine 模板的常量变体（仅 baked scale 不同），
  指令序列与已 pin 变体一致；无新 ISA 模式、无控制流/描述符变化。
- 该 ELF 仅用于 p341 诊断前缀，不进入整图 plan；设备窗口单次、持锁、
  timeout，失败即冻结。

## 登记

- `tools/xmnpu_guard.py` 的 `REVIEWED_P1_ELF_SHA256` 增加上述 ELF sha。
- 审查后 `--check` 应 PASS（strict errors=0，waived=4604）。
- 设备 NOT RUN；仅批准一次 p341 诊断窗口。

## pinput（输入 QuantizeLinear + DequantizeLinear）

- ELF sha256：`26cbc0c11319e492bc2db6393de28ad78fb12ee83fc0c44ed71ef25aff29b3cd`
  （`artifacts/xmnpu/int8_prefix/pinput/elem_91b30d7b.elf`），3 kernels。
- 1 个 kernel 与已 pin `elem_87a4f668.elf` 相同；2 个为常量变体：
  - `ElemAffineF32Kernel_b87a67e9` 与已 pin `ElemAffineF32Kernel_f469dfce`
    仅 word 62 不同：low32 `0x3c98d99a` = f32 `0.01865844801068306` =
    `input_scale`。
  - `ElemAffineF32Kernel_fb962c3f` 与已 pin `ElemAffineF32Kernel_7650085a`
    仅 word 64 不同：low32 `0xc2e40000` = f32 `-114.0` = `-input_zero_point`。
- 其余 words、arg/info 完全一致；无新 ISA 模式或控制流变化。
- 登记：`REVIEWED_P1_ELF_SHA256` 与 gate `ELF_PINS` 增加该 ELF sha；
  设备 NOT RUN；仅批准一次 pinput 诊断窗口，失败即冻结。
