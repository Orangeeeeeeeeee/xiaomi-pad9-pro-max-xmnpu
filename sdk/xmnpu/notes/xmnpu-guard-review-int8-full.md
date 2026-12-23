# int8 全图 memplan plan 重 pin 与门禁复审

- 日期：2026-12-23 18:30–18:42（Asia/Shanghai）
- 审查者：kc-guard3
- 范围：`artifacts/xmnpu/int8_full/plans/{shuffle,mobile}/plan.xkg`（int8-memplan 新 plan）、`tools/xmnpu_int8_full_device.py`、`tools/test_xmnpu_int8_full_device.py`
- 结论：**GO（仅离线 gate repin；无 blocked）**。未触设备/adb、未改 `tools/xmnpu_guard.py`、未登记、未 commit。

## 1. 新 plan 与旧备份

| variant | 新 plan | 字节 | SHA-256 | 旧备份 `plan.nomemplan.xkg` SHA-256 | 旧字节 |
|---|---|---:|---|---|---:|
| shuffle_int8 | `artifacts/xmnpu/int8_full/plans/shuffle/plan.xkg` | 47,307,663 | `f8888f3903e4d9f2b474a5b8879d737f98487eca37ed94a39b642d3af06daac9` | `384c8fdbb662a2bda80ad7b132740a701cce56fe0fd00528f0e13bd91144722d` | 42,095,110 |
| mobile_int8 | `artifacts/xmnpu/int8_full/plans/mobile/plan.xkg` | 113,167,840 | `57a0437ff5046bb1145899b71aa8d980e7173fdf69fd3199736b10990e8865e0` | `64cec277d481f07241e83edf8843da26f4374ed8729d4ceb5a5aab35d72e3fa0` | 102,266,855 |

- 旧备份保留未动；`_resolve_plan_path` 只查找 `plan.xkg`，不会选中 `plan.nomemplan.xkg`。新增测试 `test_plan_memplan_structure_and_backup` 断言所选路径不含 `nomemplan`，且旧备份 SHA 不等于新 pin。
- 新 plan 的 `_is_plan_frozen` 均为 `None`；旧 B6 plan 的冻结记录见 §6。
- split 段数：shuffle 28 段（末段 907 节点），mobile 64 段（末段 2,531 节点）；与 `segmentation.json` 的节点数/段数/末段一致。

## 2. 独立结构复核（top-level buf / subbuf / arena）

| variant | top buf | subbuf | node | edge | top buf 字节 | init 计数 | `__arena0` | `__zero0` |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| shuffle_int8 | 2,023 | 130,837 | 81,907 | 257,061 | 99,506,473 | in 1,920 / zero 60 / out 43 | 12,595,200 | 806,912 |
| mobile_int8 | 4,371 | 311,505 | 191,531 | 561,085 | 258,871,417 | in 4,227 / zero 70 / out 74 | 43,503,616 | 3,215,360 |

独立解析结果：

- 所有 top-level `buf` 行都在 `subbuf` 之前；`subbuf` 的 parent 均存在，`offset`/`offset+size` 均在 parent 范围内；无重名、无缺失 node 引用。
- node ID 唯一；edge 端点均存在；无 self edge、无重复 edge；所有 edge 均为前向（按 node 声明顺序），无回边。
- `__arena0`/`__zero0` 是 top-level `zero` buffer；没有 node 直接引用它们，只有 subbuf 以它们为 parent。
- 顶层 buf 中除 `__arena0`/`__zero0` 外的 2,021 / 4,369 个是独立顶层 buffer（含 in/out/zero；pinned/unproven 若存在也必须在顶层）；没有结构证据显示 pinned/unproven 被塞进 arena。注意：plan 文本不标注 pinned/unproven 属性，最终属性仍需结合 memplan 生成器/compile report；本审查只确认顶层布局与 subbuf 别名结构。
- runner 接受性：`tools/npu/src/xmnpu_kgraph_run.cpp:1727` 的 `parse_plan_reuse` 接受 `buf`/`subbuf`/`node`/`edge`；`parse_init`（`:384-389`）接受 `in`/`out`/`zero`；`subbuf` 检查 parent 存在、重名、offset/size 越界（`:1762-1777`）。新 plan 的 top-level `buf` 先于 `subbuf`，subbuf parent 可为 top-level 或更早的 subbuf，结构上可被 runner 解析。
- host `interpret` 不模拟 subbuf 别名；真机窗口仍是别名/内存布局的最终确认。

## 3. 句柄预算

- runner 公式：`reuse_fd_budget`（`tools/npu/src/xmnpu_kgraph_run.cpp:2018-2029`）= `min(RLIMIT_NOFILE, 32768) - 64`，默认 32,704；`reuse_handle_preflight`（`:2032-2065`）graph 模式 `need = seg_len*4 + 16`，seg=3000 时 `need=12,016`，检查 `cur + need > budget`。
- 按 lead 公式加 top-level buf：shuffle `12,016 + 2,023 = 14,039`；mobile `12,016 + 4,371 = 16,387`；均 < 32,704。
- **gate `--check` 当前不计算/不校验该预算**；它记录 `R2P` markers（`_parse_r2p`），但不解析 `budget ok/refused`。runner 运行时 preflight 会拒绝超预算；当前算术有充足余量，不构成阻塞。建议后续在 gate `check_variant` 增加 host 预算检查，或在窗口前按上述公式核对。
- `PLAN_LARGE_INSTANTIATE`（>4096 nodes）为预期 warning；由 segment runner 处理。

## 4. guard strict 复跑

命令（使用 kc-ir elfroot）：

```bash
tools/mlvenv/bin/python tools/xmnpu_guard.py plan \
  artifacts/xmnpu/int8_full/plans/shuffle/plan.xkg \
  --elf-root /tmp/kc_int8_b6/elfroot --summary
tools/mlvenv/bin/python tools/xmnpu_guard.py plan \
  artifacts/xmnpu/int8_full/plans/mobile/plan.xkg \
  --elf-root /tmp/kc_int8_b6/elfroot --summary
```

结果：

```text
shuffle: PASS (strict=True errors=0 warnings=1 infos=0 waived=4604)
mobile : PASS (strict=True errors=0 warnings=1 infos=0 waived=5651)
```

`--no-waiver` 对照：

```text
shuffle: FAIL (strict=True errors=4588 warnings=1 infos=0 waived=0)
mobile : FAIL (strict=True errors=5635 warnings=1 infos=0 waived=0)
```

- 唯一 warning 为 `PLAN_LARGE_INSTANTIATE`；无 hard error。
- 未改 `tools/xmnpu_guard.py`、未登记；`quant_stock.elf` alias 与 elem builder provenance 已由 guard 现有规则覆盖。

## 5. gate 脚本与测试改动

- `tools/xmnpu_int8_full_device.py`：`VARIANTS` 的 shuffle/mobile `plan_sha`、`plan_bytes` 更新为新 plan；SHA `b0e376f7b417f7848f39e83eb32d3e69492d8117db27ae6ed8072d4309712475`。
- `tools/test_xmnpu_int8_full_device.py`：新增 `test_plan_memplan_structure_and_backup`（top buf/subbuf/node/edge 计数、`__arena0`/`__zero0`、subbuf 范围、句柄预算、旧备份不选中）；测试数 19→20；SHA `b8ab70ac2dd2afe74ce472fb82244103856b218a2bd0e5ed29c4619a999ec369`。
- `--check` 实跑（host-only，无 adb）：

```text
GUARD shuffle_int8 strict=PASS errors=0 warnings=1 waived=4604 | no-waiver errors=4588
CHECK shuffle_int8 PASS
GUARD mobile_int8  strict=PASS errors=0 warnings=1 waived=5651 | no-waiver errors=5635
CHECK mobile_int8 PASS
```

- `tools/test_xmnpu_int8_full_device.py`：**20/20 PASS**（70.695 s）。
- 未执行 `--run`；未触设备/adb；未 commit。

## 6. 残余风险与注意事项

- **内存别名必须真机验证**：host interpret 不模拟 subbuf 别名；runner 解析通过只证明结构可接受，不证明运行时别名/生命周期正确。
- **旧 B6 shuffle 窗口已失败并冻结**：`artifacts/xmnpu/int8_full/evidence_shuffle_int8_20261223_180923/`，旧 plan SHA `384c8fdb…`，`FROZEN.json` 原因 `runner failed: adb_rc=6 runner_rc=6`，`runner_pushed=false`，无 `R2P` markers；旧 plan 已冻结。新 plan 不匹配该 FROZEN，但窗口前应确认 adb/runner 推送链路与健康检查，避免复用旧 plan。
- gate `--check` 不校验句柄预算（见 §3）；runner preflight 是运行时兜底。
- `/tmp/kc_int8_b6/{shuffle,mobile}_out/segmentation.json` 的 `plan_edges`/`plan_bufs`/`plan_subbufs` 仍是旧 plan 统计（151,092/43,454/89,404；355,180/94,773/221,101），与 memplan 新 plan 不一致；节点数/段数/末段一致。若该文件用于窗口证据，应重新生成。
- R2 仅 1 帧；mobile 3.04 GB buffer 与 R2 2.17 GB 的差异需窗口监控。
- guard 不 pin plan 内容；gate 已 pin plan SHA/字节数；后续 plan 变更必须同步重 pin。
- 本次未改 guard、未登记、未 commit；`notes/xmnpu-guard-review-int8-device.md` 的 B6 结论仍为历史记录，本文件为 memplan 复审。

## 7. 结论与窗口命令

**GO（仅离线 gate repin；无 blocked）**。建议先 shuffle 单帧，PASS 后再 mobile；单次、持锁、timeout 300/600、健康前后、失败冻结、不重试。

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/xmnpu_int8_full_device.py --check
tools/mlvenv/bin/python tools/xmnpu_int8_full_device.py --run --confirm-window \
  --variant shuffle_int8
```

判读：输出前 4,000 B 与 golden 逐位一致；R2P 段数/健康正常；无 runner 残留；失败即冻结且不重试。窗口由 lead 批准。

## 8. 证据命令

```bash
# 新 plan pin
sha256sum artifacts/xmnpu/int8_full/plans/shuffle/plan.xkg \
          artifacts/xmnpu/int8_full/plans/mobile/plan.xkg
# 结构复核（一次性脚本，未入库）
# 见 /tmp/kcrev_int8/verify_memplan.py（top buf/subbuf/arena/edge/预算）
# guard strict
tools/mlvenv/bin/python tools/xmnpu_guard.py plan \
  artifacts/xmnpu/int8_full/plans/shuffle/plan.xkg \
  --elf-root /tmp/kc_int8_b6/elfroot --summary
# gate check / tests
tools/mlvenv/bin/python tools/xmnpu_int8_full_device.py --check
tools/mlvenv/bin/python tools/test_xmnpu_int8_full_device.py
```
