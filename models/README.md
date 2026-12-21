# models/ — xmnpu 通用编译器 v1.0 模型库与 golden 工具

本目录是 P0-MODEL 交付：**18 个 ONNX Model Zoo 真实模型**的下载清单、静态化准备产物、ORT CPU
参考 golden、逐模型报告与算子缺口统计。**全部只做主机侧（ONNX Runtime CPU）参考**，未接触设备，
不代表 xmnpu 编译器已能编译/运行这些模型；编译状态与 P1 算子缺口见 `notes/xmnpu-model-library.md`。

- 规格：`notes/xmnpu-v1-spec.md` §2 精度口径 / §3 模型表
- 工具：`tools/xmnpu_model_lib.py`（prepare / oracle / compare / report / models.json）
- 测试：`tools/test_xmnpu_model_lib.py`（本地真实运行，构造小模型 + 已下载真实模型）
- 详细结果与缺口优先级：`notes/xmnpu-model-library.md`

## 1. 来源与许可

- 来源：ONNX Model Zoo <https://github.com/onnx/models>（`validated/vision/...` 公开模型；
  研究/互操作使用，具体许可见上游仓库各模型目录）。逐模型来源 URL 记录在 `sources.json`，
  下载后的 sha256/大小/来源记录在 `manifest.json`。
- 清单：`sources.json`（18 个模型，id/category/path/url/desc/priority；P0 烟雾：`mnist`、
  `mobilenetv2`、`super_resolution`）。
- 下载：`models/download_models.py`（断点续传/大小与 sha256 校验/`--only`/`--verify`）。
  18/18 已下载完成，`tools/xmnpu_model_lib.py --verify-download` 对照 manifest 全部校验通过。

## 2. 目录与入库策略（大文件不入库）

| 路径 | 内容 | 是否入库 | 体积（当前） |
|---|---|---|---|
| `sources.json` | 18 模型来源/优先级清单 | 是 | 小 |
| `manifest.json` | 下载结果：url/path/sha256/size/下载时间 | 是（保留 sha256 可复现校验） | 小 |
| `models.json` | 18 模型汇总：prepare 结果、op 清单/缺口、输入规格、oracle、golden、报告路径 | 是 | ~百 KB |
| `reports/<id>.json` + `reports/index.json` | 逐模型 prepare/op/oracle/golden 报告 | 是 | ~132 KB |
| `onnx/` | 下载的原始 ONNX（未修改） | **否**（`.gitignore`） | ~354 MB |
| `prepared/` | 静态化 + opset 13 的模型 | **否**（`.gitignore`） | ~354 MB |
| `golden/` | golden 输入/输出压缩 npz（`.gitkeep` 除外） | **否**（`.gitignore`） | ~15 MB |

`.gitignore` 仅排除 `onnx/`、`prepared/`、`golden/*`（保留 `golden/.gitkeep`）；manifest 与报告入库。

## 3. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
PY=tools/mlvenv/bin/python
$PY models/download_models.py --only mnist,super_resolution   # 单独补下载（断点续传）
$PY models/download_models.py --verify                        # 下载脚本自检 sha256
$PY tools/xmnpu_model_lib.py --verify-download               # 对照 manifest 校验 18/18
$PY tools/xmnpu_model_lib.py --list                          # 列出 18 模型
$PY tools/xmnpu_model_lib.py --info models/prepared/mnist.onnx
$PY tools/xmnpu_model_lib.py --build --force                  # prepare 全部 + 生成 models/models.json
$PY tools/xmnpu_model_lib.py --oracle --only mnist --repeat 2 # ORT CPU 参考 + 保存 golden + 报告
$PY tools/xmnpu_model_lib.py --all --force                    # prepare+oracle+golden+models.json（全流程）
$PY tools/xmnpu_model_lib.py --verify-golden                  # 用固定 seed 重跑 ORT 对比 golden
$PY tools/xmnpu_model_lib.py --compare REF.npz CAND.npz --precision f16
$PY tools/xmnpu_model_lib.py --summary                        # op 缺口汇总
$PY tools/test_xmnpu_model_lib.py                             # 本地测试（真实运行）
```

## 4. prepare 口径

`tools/xmnpu_model_lib.py prepare`（默认 `target_opset=13`、`batch=1`）：

1. **opset 升级到 13**：执行 `onnx.version_converter.convert_version`（如 7/8/9/10/11/12→13）；
   转换器为满足 13 的语义会插入 `Constant` 节点（如 `Unsqueeze` 的 axes 输入），原/新算子统计都保留
   （`prepare.op_counts_original` / `op_counts`）。
2. **动态 batch 静态化**：第 0 维为符号/None 的输入改成 1（`staticized_inputs`，记录 `from→to`）。
   非 batch 动态维（H/W 等）需 `--shape name=1,3,224,224`；未提供则状态 `needs_shape` 并列出
   `dynamic_inputs`（不产出 prepared 文件）。`tinyyolov3`/`tinyyolov2` 等带固定 shape 的模型已在
   `DEFAULT_STATIC_SHAPES` 中登记默认覆盖。
3. **initializer 输入剥离**：`ir_version >= 4` 的模型把同时出现在 `graph.input` 的 initializer 名
   从输入列表移除并记录 `dropped_initializer_inputs`；`ir_version < 4` 的旧模型（squeezenet11、
   emotion_ferplus、resnet18_v2）为通过 `onnx.checker` 必须保留（`initializer_inputs` + warning），
   输入规格/输入列表仍过滤掉 initializer 名，只保留真实输入。
4. **校验**：`onnx.checker` + shape inference + 保存后重新加载检查（`self_check`）。
5. **失败记录**：文件缺失、ORT 无法加载（如未实现的自定义域 op）、checker 失败均写 `errors`
   并置状态 `failed`（不产出 prepared 文件），不中断整个模型库流程。
6. 幂等性：同一输入/参数重复 prepare 产出相同 sha256（onnx 序列化确定性检查见测试）。
   `opset_original` 记录原 opset，`op_gap` 记录自定义/缺失算子。

尚未 `prepare` 的模型状态取值：`not_downloaded`、`needs_shape`、`prepare_failed`、`prepared`
（已 prepare 但未 oracle）、`oracle_ok`（golden 已就绪）、`oracle_failed`。

## 5. 输入生成与 golden 格式

- 固定种子 `seed=0`（可 `--seed` 覆盖），规则按 dtype 默认：
  `float32/float16/float64 → uniform[-1,1]`，`uint8 → randint[0,255]`，
  `int8 → randint[-128,127]`，`int32/int64 → randint[0,9]`，`bool → randint[0,1]`。
  `make_inputs(spec, seed=...)` 的 `seed` 参数覆盖 spec 中记录的 seed（golden 的 `input_spec` 保留原 seed）。
  每个模型生成 `input_spec`（name/shape/dtype/rule/seed）写入 `models.json`。
- 随机数生成：`np.random.default_rng(seed)`，按输入顺序依次生成；可复现。
- golden 文件 `models/golden/<id>.npz`：键 `in::<name>`（输入）、`out::<name>`（输出）、
  `__meta__`（JSON：id/seed/created_at/ort_version/model_sha256/inputs_spec）。
  加载函数自动兼容无前缀 npz（`--compare`）。
- `--oracle` 默认 `repeat=2`，自校验两次运行**逐位一致**（`self_check.bitwise_exact`），
  不一致记 `oracle_failed`。

## 6. 误差比较口径（对应 spec §2）

| precision | 适用 | 容差 / 判据 |
|---|---|---|
| `f32` | float32 输出 | `|a-b| <= 1e-4 + 1e-4*|ref|` 逐元素；另报 max_abs/max_rel/max_ulp |
| `f16` | float16 输出（ref f32 先 cast 到 f16 计算 ULP） | 同 f16：`atol=rtol=2e-2` 且 `max_ulp <= 2` |
| `exact` | int8/uint8/int32/bool（量化、lookup、argmax） | 逐位一致（dtype + 全部字节） |
| `auto` | 按输出 dtype 自动：整数/布尔→exact；float16→f16；其余→f32 | `--precision` 可显式覆盖 |

浮点比较函数 `compare_arrays(ref, test, precision, atol, rtol, max_ulp)` 返回
`pass/pass_atol_rtol/pass_ulp/max_abs/max_rel/max_ulp/bitwise_exact/mismatch_count/...`；
ULP 采用 IEEE 有序整数映射（`±0` 差 0，NaN 双向记 mismatch）。`--compare` 退出码 0=通过，1=不一致，2=用法/运行错误。

## 7. 当前结果（2026-12-21）

- 下载：18/18，`tools/xmnpu_model_lib.py --verify-download` 18/18 ok。
- prepare：18/18 成功（全部升级到 opset 13、输入静态 batch=1）；`needs_shape`/`prepare_failed` 0 个。
- oracle：18/18 `oracle_ok`，golden 已保存、报告与 `models.json` 已生成；`--verify-golden` 全部
  逐位一致（f32 误差 0）。ORT 1.32.0 CPUExecutionProvider，单线程。
- 逐模型表、op 缺口与 P1 建议见 `notes/xmnpu-model-library.md`。
