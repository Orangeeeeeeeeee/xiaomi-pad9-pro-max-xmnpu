# P1 ReduceProd 唯一真机单窗 PASS（2026-12-24 17:09）

- 基线 HEAD：`c79d768`（Round 23 F1 收尾）；Round 24 增量（工作区未提交）只新增
  `tools/xmnpu_p1_reduce_prod_device.py`、`tools/test_xmnpu_p1_reduce_prod_device.py`
  与 `notes/xmnpu-guard-review-reduceprod-device.md`；无 lowering/ir/ops/guard/preflight
  改动，无新 ELF/plan/waiver 增加。
- 目标：把 Round 21 主机 lowering 的 ReduceProd（rank-4 NCHW f16，axes `{2,3}`，
  keepdims=1）用一个冻结 case 走既有单窗流程真机验证；不推广到其他 axes/dtype/模式。
- 设备安全：单 window 前确认 `.devlock` 可用、远端 runner 为已知
  `sha256 ae37d85a…50c`（171,072 B）、root/`boot_id`/uptime 正常；窗口使用
  `flock` + `timeout 30`，单次 attempt、无 retry、无变体切换，evidence 新 timestamp。
  失败即 FROZEN、不重试；本次一次通过，窗口后 boot_id 未变、root 保留、cleanup ok。

## 1. 冻结输入/产物

- `artifacts/xmnpu/p1_reduce_static/case_prod_ax23_kd1_f16/`：
  - `model.onnx` 146 B sha256 `95e8a8b4…`；输入 `[1,2,3,5]` f32
    （seed 20261224 `uniform(0.7,1.3)` cast f16→f32，再翻转 `[0,0,1,2]`、`[0,1,2,4]` 符号），
    `ReduceProd` axes `[2,3]` keepdims=1 → `[1,2,1,1]`；ORT CPU f32 reference。
  - `plan.xkg` 6,310 B sha256
    `53d908ede2ba5f8b8f9e11e493e3226e2c47af5f6c3ee5aec4b641e733b71664`；
    17 nodes / 22 edges / 20 buffers；`in_x` 4,576 B（payload 480 B），
    `v_y` 4,096 B（payload 32 B）；3 个既有 stock ELF（`dense_cvt.elf`/`demo_add_f32_copy.elf`/
    `demo_add_f32_mul.elf`），无新 ELF。
  - 9 个 PINNED 文件 + 语义 `meta.json`；host `compile+interpret` 与 ORT reference
    `max_abs=9.956955909729004e-05`（atol/rtol 0.02）。
  - guard strict：`errors=0 warnings=0 infos=0 waived=88`；preflight
    `targets=1 (plans=1 elfs=3) unwaived=0 waived=88`；无新增 guard/preflight 规则或 waiver。

## 2. Runner/独立复核

- `tools/xmnpu_p1_reduce_prod_device.py` 933 行 sha256
  `c63014fd688e4c6fb7d454adc39906e0b4873d8d7813637d224946ab7984d740`；
  `tools/test_xmnpu_p1_reduce_prod_device.py` 617 行、host **35/35**、mock-only，
  sha256 `1914e138f6af87fb738d583b56bb365f63054e1acc841846c5d871e07cd589eb`。
- 独立只读复核 kc-guard3（Team task-27）**PASS、无阻断**：
  `notes/xmnpu-guard-review-reduceprod-device.md`（123 行；sha256
  `1e339c56036422dcd8fbaccc98bd84172096401ce01b09e976ce26b4ee5c08ff`）。
  7 项 LOW 均非阻断（cleanup.error、flock 等待边界、非默认 art_dir io、uptime 非有限值、
  远端目录预清理、meta 自述 SHA、open 未关闭）；其中 compare/cleanup/pin 语义已有独立证据。

## 3. 唯一真机窗口结果

- 证据目录 `artifacts/xmnpu/p1_reduce_static/evidence_reduce_prod_20261224_170940/`：
  `result.json` sha256 `7af04b1b509f9f4a13da9479b325aa9d94c5c3834af66615f7d4cac1467ac387`；
  `out_v_y.bin` 4,096 B sha256
  `21a6373dc91f867bd882a56100e49cc3b2d828822a6ab14a3e34811f2760de8c`。
- `attempts=1`、`retry=false`、`variant_switch=false`、`match=true`、`failed_at=null`；
  runner rc=0（adb_rc=0，0.114 s）；compare `ok=true`，
  `max_abs=9.956955909729004e-05`，atol/rtol 0.02，finite；
  `health_before/after` ok、boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 不变、
  uptime 单调、`uid=0(root)`；cleanup ok；无 `FROZEN.json`。

## 4. 回归与边界

- 回归（主机）：runner host 35/35、lowering 117/117、IR 34/34、compile 30/30、
  guard 209/209、preflight 65/65、robustness 40/40、QA 26/26（35.4 s）。
- 仅验证此冻结 ReduceProd 单 case（axes `{2,3}`、keepdims=1、rank-4 NCHW、f16）。
  其他 axes/单轴/keepdims=0、其他 dtype/rank、性能与运行时动态 shape 均未真机；
  AB2b B box8 blocker、loop8/TMA 计数循环冻结、S1f 冻结、S1e NOT RUN、E1 纯 VMEM
  count 0/1/2 边界均不因本窗口改变。

## 5. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python tools/test_xmnpu_p1_reduce_prod_device.py
PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python tools/xmnpu_p1_reduce_prod_device.py --check
# 仅在确认设备在线/root/独占 .devlock/远端 runner sha=ae37d85a… 后执行一次：
PYTHONDONTWRITEBYTECODE=1 tools/mlvenv/bin/python tools/xmnpu_p1_reduce_prod_device.py --run --confirm-window
```

关联：`notes/xmnpu-p1-reduce.md` §6、`notes/xmnpu-guard-review-reduceprod-device.md`、
`notes/xmnpu-toolchain-status.md` §78、`notes/xmnpu-v1-acceptance.md` 顶部。
