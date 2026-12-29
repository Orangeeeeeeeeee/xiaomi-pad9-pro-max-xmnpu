# P2-AB2b f00/f10 深解码（beam，主机离线）

依据：Q88/Q89/Q90/Q93/Q95、V1 证据 `ab2b_p0a_v1_evidence_20261229_120500`、DemoAdd/stock 样本。

## 结论
- **未完全解码**：f00/f10 低 32-bit 字段仍无可审计 bitfield 语义；V1 只证明 B f00 高位非冗余。
- V1 的 B f00 `0x10→0x1b010` 改变了高位 `0x1b000`（bits≈12-16），几何/窗口/输入不变，输出 row0 垃圾（20 NaN/5 Inf），rows1..7 为零。更像**有效但语义不同**的描述符：未 fault/hang，硬件接受了它，但 B 触发/角色/坐标解释改变。置信度：功能相关高，具体字段中。
- f10 bits3:1 `3→6` 仍强推断为 C_SETUP 模式（3-desc vs 2-desc），但未证明；V2 仍 deferred。
- Q95 已否定“窗口字低 32=box size”和“updateWindowCfg 解析”；窗口字 = [hi32 角色 tag][lo32 基址]，size 由 box 推导。

## 字段表（已知/未知）

| 对象 | 已知 | 未知/置信度 |
|---|---|---|
| f00 opcode | `0xF00` CFG，低立即数模式（ISA 草案） | 位切分未解；L2 |
| f00 A | `0x1b010`（DemoAdd A） | 高位 `0x1b` 与 B 不同；V1 证明功能相关；角色/类型/触发推断，未解码 |
| f00 B | `0x10`（DemoAdd B） | 低 `0x10` 未解；B box8 无样本；V1 高位改 `0x1b` 产生垃圾 |
| f10 C | `0x1006`（3-desc） vs `0x100c`（stock 2-desc） | bits3:1=3 vs 6 强推断 C_SETUP 模式；其余位未解；gather 反例否定“低字段=box rows” |
| 窗口字 B/C | `0xd2000f01_0000xxxx` / `0xd2001f01_0000xxxx`，lo32=基址，hi32=角色 tag | hi32 位语义、硬件窗 size 上限、冲突规则未解 |
| plan TMA desc | fmt/gid/p1/p2/p3/VA 可审计 | 不含 f00/f10/cfg；p3[1] 是 box rows，但不证明硬件解释 |
| cfg (`c00/c00 0f50/2f20`, d44) | 模板内控制/绑定序列 | 与 box/窗口/触发的映射未解 |

## V1 解释
V1 仅改 B f00 高位，未改 plan/窗口/输入/几何；执行成功但 row0 NaN/Inf，rows1..7 未写。因此 B 描述符未被拒绝，而是按 altered role/trigger/坐标解释执行，造成 TMA 读/写语义错误。它不是 invalid descriptor 的强证据，也不是 OOB 证据。

## V2/V3 建议
- **V2 继续 DEFERRED**：f10 模式切换可能改变 C_SETUP 长度/语义；V1 不提供 C 侧证据。保持禁止排窗。
- **V3 暂不批准**：A 高位大概率也功能相关，可能同样产生垃圾；在位域未解前收益低、风险不必要。V1 已证明高字段有效，V3 不是最短路径。
- **P0-B 继续暂缓**：C box2 几何安全，但 C_SETUP/f10 与硬件窗口 size 未解。
- **P0-C 继续暂缓**：B 窗口基址移动/重叠风险高，且窗口 size 上限未知。

## 只读设备 dump 可行性
现有 runner 只执行 kernel 并输出 C，**没有**可审计的 TMA 描述符/MIBoxTmaLsArgs dump 接口；未发现 sys/debugfs/厂商日志证据。若未来授权，只能设计只读 dump：持锁、timeout、单次、最小规模、无内核执行或仅批准单窗、异常即停、保存 ELF/plan/运行时内存只读证据、不写系统分区、不重启。当前不建议把设备 dump 作为默认下一步，风险和证据不足。

## 剩余缺口
1. f00/f10 完整 bitfield 与 A/B/C 角色映射。
2. B box8 参考样本（3-desc，B box>1）。
3. B/C 窗口 hi32 角色 tag 与硬件窗口 size 上限。
4. A 窗口字 `0x1b` 语义。
5. dispatch×B 交互与 K>8/split-K。

## 范围
仅主机离线解码；未触设备、未改代码、未 push；仅新增本笔记并提交。
