# P2-AB2b-C8：C_SETUP 8 行 / C row0..7 合同（阻塞与设计记录）

日期：2026-12-29。分支 `ds/p2-ab2b-c8`（基线 `b107fd2`）。**结论：阻塞，未生成任何
待上机 ELF/plan，未触设备，未新增 guard 合同/waiver。**

## 1. 结论

AB2b-C8 要求 3-descriptor（B box8）单窗里 C 写满 8 行（row0..7 全部定义、8 行互异 oracle）。
现有 3-descriptor 族的 C_SETUP 只有 23 词、`f10=0x1006`、C 窗口 `0x4000`，且 **C box 恒为 1**；
唯一的 8 行 C_SETUP 样本在 2-descriptor unary（24 词、`f10=0x100c`、窗口 `0x10000`），
其 21 个对齐前置词 **全部不同**，不能搬到 3-descriptor。3-descriptor C box8 的 C_SETUP/f10
无可推导先例，依赖未解码字段；按 Q37 G4 与 lead 指示，**禁止猜字段**，本任务停在离线证据/设计。

## 2. 目标与范围（原任务）

- 目标：AB2b-B8（3-desc、B box8、K=8、dispatch=1、C box1、只比较 C row0 2048 B）扩展为
  C_SETUP 8 行 / C row0..7 全 8 行输出合同（G4 的 C 行数缺口）。
- 约束：K=8、B box8、C 8 行全部定义且 oracle 8 行互异；输入/计划/expected/ELF SHA 固化；
  窗口不重叠；boot_id 钉扎；runner 默认 `--check`/`--dry-run`；不新开设备窗口。
- 要求先厘清 C 描述符/窗口/C_SETUP 语义，禁止凭猜测修改 f00/f10 或引入未验证字段。

## 3. 已确认证据（静态，可复现）

复现：`tools/mlvenv/bin/python tools/check_xmnpu_p2_ab2b_c8_blocker.py`（只读，内存中构建、不落盘）。

1. **3-descriptor C_SETUP = 23 词**（DemoAdd stock `[73:96]`，AB2a 与 AB2b-B8 与其逐词一致）：
   - 窗口 `0xD2001F0100004000`（`0x4000`），`f10=0xF100000000001006`（`0x1006`），
     后接 `0xD00F7F21000000F7`。
   - AB2a（dispatch=8、C box1）与 AB2b-B8（dispatch=1、C box1）用的是**同一份** C_SETUP；
     C 逐行写出来自 dispatch（AB2a）而不是 C_SETUP 行数。
2. **2-descriptor unary C_SETUP = 24 词**（`xmnpu_p2_gemm_ab1.AB1_STOCK_WORDS[106:130]`；AB1b 8 行
   写入即此族）：尾部 `[0xD2001F0100010000(窗口 0x10000), 0xF10000000000100C(f10=0x100c),
   0xD600030000000000, 0xD00F7F21000000F7]`。
   - 与 3-desc 对齐比较：**21/21 个前置词全部不同**（c00/50、c00/20 槽位，d20/d00 常量，
     寄存器分配 0x0c/0x12、0x0d/0x13、0x11/0x17×3，且 2-desc 多一个 `d60003` 同步词）。
     差距不只是 f10/窗口，无法仅改 f10/窗口搬迁；3-desc 对应 8 行版本还缺未知字段。
3. **3-desc C box>1 零样本**：beam 证据（`notes/xmnpu-p2-ab2b-c8-evidence.md`，commit `80d526c`）
   统计 992 个可定位 3-desc ELF，`P3[1]` 全为 1、C 恒 box1（`f10=0x1006`）；唯一 box8 在
   2-desc stock/AB1b（`f10=0x100c`），不可迁移；gather 反例否定“f10 低字段=box 行数”；
   f10/f00 位域语义仍未解码（`notes/xmnpu-p2-tma-cfg-decode.md`、`notes/xmnpu-isa-draft.md` §5.3）。
4. **AB1b 只证明 2-desc 机制**：8 个 `a20 T=8`（offset `0x10000+0x800*m`）写 8 行，前提是
   C_SETUP 8 行板块（2-desc、f10=0x100c）与 SMEM 中 8 行数据都已写好；3-desc 不具备该板块。
5. **候选窗口只是几何**：C box8 窗口 `[0x4000, 0x8000)` 与 A `[0x0000,0x0800)`、B `[0x8000,0xC000)`
   （AB2b-B8 现状）半开不重叠，且都 ≤ shared `0x20000`；**未硬件验证**。
6. 现有合同未动：AB2b-B8 ELF SHA `2c789098…`、plan SHA `97540bcb…`、guard `AB2B_B8_*` 常量
   与 192 词结构均未变；guard 中不存在 `ab2b_c8`/`AB2B_C8_` 合同。

## 4. 若解禁，AB2b-C8 需要的设计（草案，未实现）

- 需要一份**新的 3-desc C_SETUP 8 行板块**：C 窗口 `0x4000`（8 行占 `0x4000..0x8000`）、
  23/24 词、f10 与 c00/d20/d00 字段须有可验证依据；不能从 2-desc 搬、不能猜。
- 8 行互异 oracle 等价 M=8 的全 AB2 输出：A 为 8 行（`A[m,k]`），CTA 内需对 m=0..7
  读取 A 第 m 行（如 A 窗口 `0x800*m+4*k` 的 T=9 偏移），K=8 静态展开，每行 8 次
  `a00 T=9`/`T=2`+sync4+MUL+ADD，再用 8 个 `a20 T=8`（offset `0x4000+0x800*m`）+sync 写 8 行；
  按 8 行×64 词以上估算 body 会显著超过 AB2b-B8 的 72 词，192 词预算与 21 NOP pad 不再够，
  需重新定词数/ELF SHA/plan SHA/guard 合同/waiver 计数；不能复用 AB2b-B8 的 1:1 合同。
- 独立工具（若实现）：`tools/xmnpu_p2_tma_probe_ab2b_c8.py`、`..._run.py`、
  `tools/test_xmnpu_p2_tma_probe_ab2b_c8.py`；runner 默认 `--check`/`--dry-run`、
  `--run --confirm-window` 才执行；不新开设备窗口、boot_id 钉扎、六段输入/计划/expected/ELF SHA。
- 当前一律不做：不修改 AB2b-B8 合同/waiver/测试，不改 guard 放宽策略。

## 5. 最小验证（本次已执行）

| 项目 | 命令 | 结果 |
|---|---|---|
| 阻塞证据审计 | `tools/mlvenv/bin/python tools/check_xmnpu_p2_ab2b_c8_blocker.py` | `ok=true`；3-desc 23 词/f10=0x1006/窗口 0x4000；2-desc 24 词/f10=0x100c/窗口 0x10000；21/21 对齐词不同；AB2b-B8 ELF/plan SHA 不变；guard 无 C8 合同；候选窗口仅几何 |
| AB2b-B8 不回归 | `tools/mlvenv/bin/python tools/test_xmnpu_p2_tma_probe_ab2b.py` | `Ran 17 tests … OK`（17/17） |
| guard 不回归 | 以主仓 `artifacts` 只读 symlink 提供 gitignored 夹具后 `tools/mlvenv/bin/python tools/test_xmnpu_guard.py`（跑后已删 symlink） | `ran=214 failures=0 errors=0 skipped=0 -> PASS`（214/214） |

未生成 `artifacts/xmnpu/p2gemm_static/ab2b_c8/`，未 push，未触设备，未改 Timeline/其他 worktree。

## 6. 下一步评估（按 lead 要求只给结论）

**AB2a 已验证的 dispatch=8 + C box1 8 行机制叠加 AB2b-B8 的 B box8/K=8（dispatch=8×box8、
C box1）**：

- C box1 的逐行选择只在 box1 的 A/C/B 组合（AB2a）里验证过；把 B 换成 box8 后出现
  **dispatch>1 × box>1** 的新交互：B 的行起始是 `dispatch*box_rows`(=8m，需 64 行 B 或 OOB)、
  `dispatch*1`(=m，需 16 行周期 B 并把 A 行按 m 置换)、还是 dispatch 对 box>1 无效，三者均无证据；
  该表达式与 OOB 行为未验证，不能直接作为已验证路径上机。
- 可作后续受控探针，但建议顺序：先走 beam 的 8 节点×dispatch=1 路线（`3e98a02`，用已验证字段
  先拿全 8 行 C），另用 W2（B box8+dispatch=2，K=1）单变量隔离 box×dispatch 交互；在 W2 澄清前
  不把 dispatch=8×B box8 作为单节点合同。若仍坚持单节点，需要新合同、新 plan/ELF SHA 与
  单独的窗口审批。

## 7. 待批准的单窗命令

**无**（阻塞，不提供上机命令）。解除阻塞的最小路径（按优先级）：

1. 由集成/设备代理取得**权威 3-desc C box>1 样本**（DemoAdd/stock 家族或厂商生成器出 3-desc
   C box8），或基于现有 cfg-decode 工具静态解码 f10 位域与 3-desc C_SETUP 的 c00/d20/d00 语义；
   产出新证据笔记后再离线定 C_SETUP 8 行板块。
2. 并行推进 beam `3e98a02` 的 8 节点×dispatch=1 路线（避免依赖 3-desc C box8/f10），以及
   W2 单变量探针设计。
3. 拿到依据后重开 AB2b-C8：按 §4 生成新工具/guard 精确 SHA 合同/测试，再申请单窗批准。

## 8. 明确的假设与未验证项

- 未验证/未解码：`f10`（0x1006/0x100c）位域语义；3-desc C box8 的 C_SETUP 全部字段；`f00` 语义；
  C box8 窗口 `[0x4000,0x8000)` 的硬件行为；dispatch>1×box>1 的 B 行起始与 OOB 行为；
  3-desc 下 C box8+dispatch=1 的写入行集合（rows0..7 是否由 C_SETUP 决定）。
- 假设（仅记录，未作为实现依据）：C_SETUP 8 行替换是 row0..7 全定义的必要条件；
  AB1b 的 8×`a20 T=8` 写法在 3-desc 下可能需要不同的 T 偏移/等待序列。

## 9. 本次提交内容

- `notes/xmnpu-p2-ab2b-c8.md`（本文件）
- `tools/check_xmnpu_p2_ab2b_c8_blocker.py`（只读证据审计）
- 未修改 `tools/xmnpu_guard.py`、`tools/test_xmnpu_guard.py`、AB2b-B8 工具/测试/waiver。
