# P2 静态 N 行 TMA 变体（static N-row）离线生成/验证

分支：`free-beam/loop8-staticn`（基线 6188178）。仅离线，未触设备/adb/su/NPU/系统分区/重启，未修改生产 guard/运行时，未提交主仓。

## 1. 目标与边界

- 为 N=1..8 各生成一个 **无运行时计数、无回边、无 d44 改动、无 B box8/AB2b、无新描述符 ABI** 的静态 N 行 TMA kernel。
- 骨架来源：已 device-PASS 的 `static8`（`tools/xmnpu_p2_tmaloop_v5.py::build_static8_words`）；按 N 行裁剪 load/store 组，A/C TMA box 高度固定为编译期 N。
- N=8 与 static8/S1h **ELF/plan/words 字节一致**（N=8 直接复用 V5 static8 产物）。
- 仅离线验证；不注册 guard，不申请设备窗口，不运行设备。

## 2. 生成方法

文件：`tools/xmnpu_p2_staticn_variants.py`

- `build_staticn_words(n)`：N=8 返回 `V5.build_static8_words()`；N<8 保留 static8 的前 N 个 a00/a20 行组，删除 rows N..7 的 load/store 组，尾部 padding 到 16 词。
- `build_staticn_elf(n)`：N=8 复用 V5 static8 ELF（含符号名）；N<8 用相同 ABI/arg/dsmem 重新编码，kernel/module 名含 N，ELF SHA 新。
- `gen_plan(n, elf_name)`：N=8 复用 V5 static8 plan 文本；N<8 生成 `buf a/c = N*512*4` + 单 node，geom `512,N,1:512,N,1,1:512,N,1,1`，args 仅 `tma:a/c + u32:0/u32:0`，无 deps/backedge/u64 count。
- CPU 参考：`x + 1.0f`（float32，N 行）；输入取 static8 输入的前 N 行（确定性）。

## 3. N=8 一致性

- `tools/test_xmnpu_p2_staticn_variants.py` 断言 N=8 ELF bytes、plan text、144 words 与 `V5.build_elf("static8")` 完全一致；SHA `61bfad37a38e5e5a8c14f56db9a8209d43247045590ced9482f29f7fffcf7cde`。
- 生产 guard strict 对 N=8 ELF：PASS (errors=0, warnings=18 waived，与 static8 一致)。
- N=8 与 static8 的 ELF/plan/144 words 字节一致（SHA `61bfad…`），等同 static8；默认继续使用 static8（N=8）。
- N<8 保留 static8 的 `f00=0x1700c` / `f10=0x100c`；TMA box 行数与 plan 几何 N 的语义尚未证明，可能仍按 8 行访问。N<8 不得注册/上机。

## 4. 每 N 的 SHA/词数/缓冲区

| N | ELF SHA256 | plan SHA256 | words | buf bytes |
|---|---|---|---:|---:|
| 1 | e42ca32fad4679b898ea246e2b1ec8174635905c607762cd1e501407f24d7f72 | ee37a89f56d97a3fbf23c3f1cc0b1f7d3fd034b41b888dadb4eacf04d0a42dda | 96 | 2048 |
| 2 | 99fa0ec4cd5fb232e25f5dd5889d82aed50ef4895b1b0faf4e7b4a69eca8403b | 36f3ccdc4d2d47a5a2c80b05e41d1151f50c96bfb2bc1a467a7513b10e3f428f | 96 | 4096 |
| 3 | 395439f336d7af9e102d4553ac81f02cd9dc85eb9cae5852010bf250ed5d7d1f | c8980d2a6a23fb10f75db126270e88e53bd56c15b9e75d3bab8e03d304f8458c | 112 | 6144 |
| 4 | f4b3398ebad87d412c869aaf31d7996d72c507abd92427e35ecf3695c51d8f04 | 6c994511d319756aea5fae1ee31f89198178547b4fd8426a15da98e55ce077e5 | 112 | 8192 |
| 5 | 0d6bf97baf7ac5439817b221b91785b0cad650eef1ba36fda70ec9949bd50232 | d94540e43f2ef6ac90df9f69cefa83e907a303246f00e103c0f9239506503c16 | 128 | 10240 |
| 6 | 371c58f5210c2c86cb88cb30b59ae3b751e768f1239630e4c6399ebc279fc995 | 148a6ba18245552e783c2b8cc4f492b3a45479ce311772a82eacf3a898996234 | 128 | 12288 |
| 7 | 025779355fc4788ebd2e2556420f2f3f8f264a1adff5ced9777a46d9fb84e1a2 | 8f5d6359ae3457665f91e3361f22e82f11a8adea64b0d571a4257480dd7fff17 | 144 | 14336 |
| 8 | 61bfad37a38e5e5a8c14f56db9a8209d43247045590ced9482f29f7fffcf7cde | 854c393cacd5b93901aed496df096c21539c5eae9544545c04bad4bf990f39a5 | 144 | 16384 |

## 5. 验证结果

- `tools/mlvenv/bin/python -m py_compile tools/xmnpu_p2_staticn_variants.py`：通过。
- `tools/mlvenv/bin/python tools/xmnpu_p2_staticn_variants.py --stock-check`：通过。
- `tools/mlvenv/bin/python tools/xmnpu_p2_staticn_variants.py --emit && --check`：通过（8 变体 ELF/plan/input/expected/meta/index 可复现）。
- `tools/mlvenv/bin/python tools/test_xmnpu_p2_staticn_variants.py`：105 passed, 0 failed。
- 包含：N=8 与 static8 字节一致；每 N 的 ELF/plan/CPU 参考；负例（非法 N、plan 变异、ELF 变异、count 混入、static8 词用于 N≠8）；生产 guard strict 对 N=8 PASS。

## 6. N<8 输出契约（静态证据）

- C TMA box 高度 = N，缓冲区大小 = N*512*4 字节；kernel 只 load/store rows 0..N-1。
- 不存在“未写行”的残留语义：因为 C box 本身就是 N 行，输出仅 N 行，CPU 参考仅比较 N 行。
- 不可把 N<8 ELF 当作 8 行 ELF 使用；rows N..7 未定义且不比较。
- 若未来需要“同一 ELF 动态 count”，必须另行定义未写行（canary/0 或忽略）并新增设备证据；本变体不覆盖。

## 7. 限制与未决

- N<8 变体 **实验/离线专用**：`offline_only=true`、`device_allowed=false`、`device_verified=false`；生产 guard strict 对 N=1 实测 **FAIL 11 errors**（2×`ISA_CTRL_UNVERIFIED`：d4c/06 控制形式；9×`ISA_SYNC_UNVERIFIED`：d60 sync 形式），不是单纯的“未登记 SHA”。N=8 与 static8 字节一致，guard strict **PASS** 但依赖 SHA waiver（waived=18；`--no-waiver` 时 FAIL 18）。本包不修改 `tools/xmnpu_guard.py`，不注册 N<8 SHA。
- 未触设备；不建议运行 N<8 变体，除非 lead 批准单窗并先登记 guard。
- 本路线是运行时计数循环的临时替代，不解决 E3 的 d44/d4c/d02/d00 语义与 TMA 计数循环；不混同 v5safe chain 语义。
- 未修改主仓；所有产物在 worktree 分支与 `/tmp/free_eval/beam_loop8_staticn`。

## 8. 建议下一步（仅建议，不执行）

1. E0 补充语义解码（d44 副作用、d4c/02 谓词、d02/13 0/满/异常）。
2. `tma_loop_bounded_v1` guard 模板草案审查（不改 guard）。
3. 若确需 N<8 输出，lead 批准后单窗运行对应 N 变体，并在 guard 登记 SHA；默认继续使用已 PASS 的 static8（N=8）。
PY
## Round 52 集成（主仓）

- 集成分支：`free-beam/integrate-staticn`（基线 main `64b5d5e`），cherry-pick `dd93fdf` + `bf27354` 原样带入，无内容改动。
- 测试：`tools/test_xmnpu_p2_staticn_variants.py` **105/0**；全量主机回归 `/tmp/free_eval/lead_integrate_staticn/regress.log`（OVERALL_RC=0）：IR 35/35、lowering 291/291、passes 29/29、compile 32/32、guard 209/209、preflight 65/65、robustness 40/40、convtranspose 22/0、staticn 105/0、tilegen 190/0、QA 26/26（exit 0）。
- 限制：仅离线生成器；N<8 `offline_only=true`、`device_allowed=false`、不注册 guard、不上机；N=8 与 static8 字节一致但依赖 SHA waiver；f00/f10 语义未证；未触设备/ADB/NPU；未改 guard/生产内核；未提交临时产物/大二进制。
- 文档/SDK：同步受影响文件；终版计数见 Round 52 记录。
