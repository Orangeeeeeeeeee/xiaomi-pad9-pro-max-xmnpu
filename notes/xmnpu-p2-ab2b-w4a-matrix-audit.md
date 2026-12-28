# Q51：AB2b-W4a 期望输出矩阵与分类器独立核算（主机侧只读离线审计）

日期：2026-12-29。范围：不触设备、不改代码、不 push；唯一交付＝本笔记。核算脚本为临时
`/tmp/q51/q51_audit.py`（未提交），`tools/mlvenv/bin/python`（numpy 2.4.6）运行全部通过。

## 1. 输入布局独立核对（任务 1）

- `artifacts/xmnpu/p2gemm_static/ab2b_w3/input.bin`＝32768B，sha256 `379fd6984b1cd456082b03f483d5bb79c3cc880b9c11b74d3187ccb4de8db27c` ✓（与 W3/Q50 一致）。
- 布局：A＝8 行×512 f32 LE（偏移 0..16383），B＝8 行×512 f32 LE（偏移 16384..32767）。
- 逐行值：A[d,0]＝2^(d+1)＝2,4,8,16,32,64,128,256（d=0..7）✓；B[r,0]＝1.0、B[r,1]＝r+2（r=0..7）✓；其余全部 lane 位模式为 +0.0（0x00000000），无 NaN/Inf/负零。
- W3 交叉核对：expected.bin（4096B）sha `8d77a91b9d90a46700b2a465ce277d100a96a93b91f710abdf6bdbb0d7ef3a8b` ✓；W3 单窗 out.bin full sha `a4d6b2c1e237e7554a511c99818bb8f3efc8834557f769f345efd4b41f696d56` ✓，out[0:4096]==expected ✓，rows2..7 全零 ✓。row0=(2,4)、row1=(4,12) 与 H1 一致。

## 2. H1 定义核对与 W4a 期望矩阵（任务 2）

- **H1 澄清**：W3 result_matrix 原文 "A/B/C each offset +1 row per block (block b uses A row b and B row b)"——H1 是 **A 行 d、B 行 d、写 C 行 d**（f(d)=d），**不是** lead 消息猜测的"B 行 d+1"。lane1 公式中的 (d+2) 来自 B[d,1]＝r+2 哨兵值，非行偏移。W3 row1=(4,12)：lane0=4=2^2→A 行 1；lane1/lane0=3=B[1,1]→B 行 1。
- **oracle 公式**（与 W3 生成器 `simulate_probe_w3` 同构）：`C[d,i]=rn_f32(+0.0f+rn_f32(A[d,0]*B[d,i]))`，两步舍入、无 FMA、acc=0、K=1。
- W4a 期望 16384B（8 行×512 f32，每行仅 lane0/lane1 非零，余 510 lane=+0.0）：

| d | lane0 | lane1 | (L,R) | 备注 |
|---|-------|-------|-------|------|
| 0 | 2 | 4 | (2,4) | 锚点；任何无偏移假设同值 |
| 1 | 4 | 12 | (4,12) | 与 W3 row1 一致（f(1)=1） |
| 2 | 8 | 32 | (8,32) | 判别行 |
| 3 | 16 | 80 | (16,80) | 判别行 |
| 4 | 32 | 192 | (32,192) | 判别行 |
| 5 | 64 | 384 | (64,384) | 判别行 |
| 6 | 128 | 768 | (128,768) | 判别行 |
| 7 | 256 | 2304 | (256,2304) | 安全关键行（最大偏移/最大越界） |

- **Q50 公式核对**：lane0=2^(d+1)、lane1=2^(d+1)*(d+2) 逐 d 验证 **全部准确**（2,4,8,16,32,64,128,256 / 4,12,32,80,192,384,768,2304），无需纠正。
- 独立算出的 W4a expected sha256＝`66878cb4fcf7f42de1a594bf66d2b97fc77cc1bd937b3c1c59b07b232c3c44f2`（供 beam/lead 交叉核对）。

## 3. f32 精确性（任务 3）

- 所有期望值均为整数且 <2^24（max 2304），f32 往返精确；无 NaN/Inf；K=1、acc=0，无 FMA/舍入歧义（积为精确整数积）。
- 混淆检查：lane0 与 lane1 各自互异；跨行 lane0∩lane1＝{4,32}（不同 lane 位置，无行混淆）；零 lane＝+0.0（无符号歧义）；无期望值与 OOB/未定义行值混淆的可能。

## 4. 分类器审计（任务 4）

- W4a 判 PASS＝full 16384B 逐字节等于 expected（compare_bytes 4096→16384、compare_range out[0:16384]）；**undefined_rows 必须清空**——rows2..7 在 W4a 应全部判定，不得沿用 W3 的 [2..7]。
- row_diagnostic 扩展为逐行 d=0..7 判读：L=lane0→A 行＝log2(L)−1；R=lane1/lane0→B 行＝R−2；任一行不符即 FAIL。
- fail-closed 全集：NaN/Inf、任行≠expected、行全零（未写）、缺证据（pull 失败/输出<16384B）、超时/挂死（timeout 30s）、health/boot_id 变化（`26dedf3e-…`）、transition 异常、runner 不可执行（adb_rc≠0/runner_rc≠0）、guard strict 未 PASS、cleanup 失败→ok=False，不重试、不切换。
- Q45 G1 缺口：窗前沿持锁重测设备 runner SHA（仓库副本 `6cccfb7a…`≠2026-12-23 设备实测 `ae37d85a…`）。

## 5. P1/P2 越界独立核算（任务 5）

- P1（TMA 源起始行＝d）：block d 读 B 行 d..d+7（源 ab+16384+d*2048，长 16384B）。逐 d OOB：d=1→1 行 2048B（W3 已演示无故障）、d=2→4096B、…、d=7→行 7..14、末行索引 14＞tensor 末行 7、越界 7 行＝**14336B**（读取末 ab+47104）——**Q50 的 14336B 准确**。
- 越界区不在 ab 缓冲（32768B）内。VMEM 推断：ab va=0x1000..0x9000、c va=0x9000..0xD000 → d=7 越界读区 va 0x9000..0xC800 落在 c 缓冲 VA 范围（只读不写、无破坏；可能 fault/hang）[推断]。
- kernel 消费推断：K=1 每 block 仅读窗行 0（＝tensor 行 d）[推断，据 W2 kernel 128 词单轮 body + TMA 描述符]；P1 下 OOB 行载入窗但不被消费→输出值不受 OOB 影响，风险仅可用性（fault/hang）。P2（源行=0、kernel 读窗行 d）无 OOB。P1+读窗行 d 被 W3 否证（d=1 会读 tensor 行 2→R=4≠3）。
- 判别行：d=7 安全关键（最大偏移+最大越界；rows0..6 正常而 row7 零/垃圾→d=7 特定 OOB，不得部分 PASS）；d=2..6 逐 d 三假设（f(d)=d / d+1 / 2d）值互异可判别；d=0 仅 sanity、d=1 校验 dispatch=8 未改变语义（若≠(4,12)→fail）。

## 6. 与 Q50 对照及结论（任务 6）

- **Q50 无数值/公式/几何错误**；可补充 5 点：①W4a expected sha `66878cb4…`（交叉核对锚）；②P1 下 OOB 行载入但不消费→输出正确性不受影响，风险仅 fault/hang；③零 lane=+0.0 无符号歧义、跨行 {4,32} 重叠无害；④H1 下消费行在界内但 P1 TMA 载入仍越界（风险 1 已覆盖，行易误读）；⑤分类器须清 undefined_rows+逐行判读。
- 审计结论：①输入/布局/公式独立核算全通过，Q50 期望表准确；②W4a 有条件可排单窗（与 Q50 一致）；③需在设计/安全审计固定：dispatch=8 单窗、timeout 30s、boot_id 校验、runner SHA 重测（Q45 G1）、guard 新码 `PLAN_AB2B_W4A_*`(8 不可豁免)+新 marker `P2-AB2b-W4a`+新 plan SHA 门（ELF 逐字节复用、input.bin 复用 W3、仅 expected.bin 新 16384B、waived 仍 11）；④d=7 为安全关键判别行，row7 异常即整窗 FAIL；⑤W3 的 undefined_rows 不得沿用。

_最后更新：2026-12-29（Q51 审计，主机侧只读离线）。_