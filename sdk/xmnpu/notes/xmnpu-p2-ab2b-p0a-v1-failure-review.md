# P2-AB2b-P0A-V1 失败分析（beam，主机离线）

证据：ab2b_p0a_v1_evidence_20261229_120500；V1 ELF `71789d7c…`，B f00 word[49] `0x10→0x1b010`，新 plan `tma_ab2b_p0a_v1_m8k8n512.xkg`。

## 结论
- V1 **FAIL（fail-closed FROZEN）**：row0 20/512 NaN、5 Inf、max_abs≈2.27e38，rows1..7 全零；runner rc=0、lock/SHA 门通过、health/boot_id 不变、cleanup REMOTE_GONE。未污染设备状态。
- **B f00 高位字段是功能字段，不是被忽略**：B f00 `0x10` 与 A f00 `0x1b010` 的高位差异导致 B 描述符执行语义变化，输出垃圾；不是 plan/几何/输入变化。
- **不是已知的内存越界/挂死**：几何与窗口不变，B 窗 `[0x8000,0xC000)`、H1 读尾 `0x9800`；无 fault/hang/health 异常。NaN/Inf 更像描述符类型/角色/触发或读坐标被改变，而非 OOB。
- **rows1..7 为零是预期**：dispatch=1、K=8 静态展开仅计算 row0；失败仅影响 row0，未写后续行。
- [L1 runtime observation + L2 Q88/Q95] 未解码 f00 位语义；V1 只证明高位非冗余。

## 对剩余计划的影响
- **V3（A f00 `0x1b010→0x10`）：暂不批准**。A 高位大概率也功能相关，可能同样产生垃圾/NaN；在未解码位字段前收益低、风险不必要。V1 已证明高字段有效，V3 不是当前最短路径。
- **V2（C f10 `0x1006→0x100c`）：维持 DEFERRED**。V1 不改变 C_SETUP 23→24 词与窗口语义未定风险；禁止排窗正确。
- **P0-B（C box2）**：几何安全但硬件窗口 size 上限未知；V1 证明描述符字段敏感，继续暂缓。
- **P0-C（B 窗口基址）**：继续暂缓；base 移动/重叠风险高于当前收益。
- **P0-D-safe**：不受影响，已 PASS；B box8 窗与 H1 读尾在界。

## 下一步最小序列与停线
1. 先离线解码 f00/f10 与窗口字：用 Q88/Q95 静态证据建立 A/B/C 位域表，重点 hi32 角色 tag、lo32 基址、f00/f10 低字段；必要时离线 objdump `MIBoxTmaLsArgsInit/Update`，不执行内核。
2. 若仍不解码，仅在 lead 授权下做**只读设备 dump**（持锁、无内核执行）：运行时 MIBoxTmaLsArgs 与 ELF 模板字相关；或获取厂商 3-desc B box>1 样本。
3. 解码后再评估 V3/P0-B；在此之前不批准 V3，不盲扫字段。
- 停线：NaN/Inf/garbage、OOB/hang/fault、health/boot_id 变化、runner SHA/lock 门失败、cleanup 异常、需修改 guard SHA/waiver/合同。

## 范围
仅主机离线失败分析；未触设备、未改代码、未 push；仅新增本笔记并提交。
