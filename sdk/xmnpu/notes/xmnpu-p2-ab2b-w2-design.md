# AB2b-W2 设计：B box8 + dispatch=2, K=1（单变量隔离）

## 0. 结论摘要
- [推断] W2 可以在**不猜 f00/f10/窗口**的前提下离线实现，推荐作为 G3 的最小单窗探针；所有几何与字段复用已验证值。
- [已验证] B 仍保留 **8 行 tensor / box8 / 窗口 [0x8000,0xC000)**；dispatch=2 只改变启动维度；K=1 使 body 退化为 AB2a 单轮，但 B 基址改为 0x8000。
- [推断] B **不需要 16 行**。把 B 扩到 16 行/窗口 0x10000 没有 3-desc/窗口/字段/缓冲依据，属于 W2'，不是 W2。
- [推断] 若 dispatch 也对 B 做 `d×box_rows` 源行偏移，block1 会读 B rows 8..15（相对 8 行 tensor 越界）；应表现为 mismatch、零/NaN/垃圾、或异常/超时。
- [已验证] Guard 必须使用**新 exact ELF/plan SHA**，waived 预期 **11**（2 ctrl + 9 sync）；`--no-waiver` 应 FAIL 11。AB2b-B8 的 18 不适用。
- [已验证] C 输出缓冲 16384 B，但 W2 只比较前 **4096 B（row0+row1）**；rows 2..7 未定义。
- [未证实] 单窗 PASS 只说明该 dispatch×B 组合的受控语义，**不构成**生产可用或 Gate M2。

## 1. 已验证基础
| 项目 | 已验证值 |
|---|---|
| AB2b-B8 | ELF sha `2c789098…0018` (192 words), plan sha `97540bcb…84fd`, B window `[0x8000,0xC000)`, B box 8 rows / 0x4000 B, A/C box1, f00 A `0x1b010` / B `0x10`, f10 C `0x1006`, K=8, dispatch=1, waived=18, C row0 2048 B |
| Probe-A / AB2a | K=1 单轮 body, B window `[0x2000,0x3000)`, waived=11, dispatch=8 时 A/C box1 可检 |
| A/C 行选择 | dispatch=8 已证明 A/C row d 可检；dispatch=2 是其子集 |
| runner | `nd.xn.dispatchDim[j]=nd.dispatch[j]` 仅赋值；未见 TMA 窗口重定位逻辑，硬件语义仍 [未证实] |

## 2. W2 字段 / 几何 / 窗口表
| 对象 | box/tensor | f00/f10 | 窗口 | TMA arg | 字节/偏移 |
|---|---|---|---|---|---|
| A | box1 / tensor8 | f00 `0x1b010` | `[0x0000,0x0800)` | `512,1,1:512,8,1,1:512,1,1,1` | 0x800 |
| B | box8 / tensor8 | f00 `0x10` | `[0x8000,0xC000)` | `512,8,1:512,8,1,1:512,8,1,1` | 0x4000, subbuf `ab+0x4000` |
| C | box1 / tensor8 | f10 `0x1006` | `[0x4000,0x4800)` | `512,1,1:512,8,1,1:512,1,1,1` | 0x800 |

- [已验证] shared `0x20000`、traversal `0`、block `512`、dispatch `2`、K `1`。
- [已验证] plan 仍用 `buf ab 32768 zero`、`subbuf a ab 0 16384`、`subbuf b ab 16384 16384`、`buf c 16384 zero`、单 node `dispatch=2`。
- [已验证] 不引入新 f00/f10/窗口；未解码字段仅复用 pinned words，不解释其语义。

## 3. Kernel 与 ABI
- [推断] 新 kernel 名：`ProbeAb2bW2D2K1N512F32`，128 words，复用 3-desc ABI/arg：TMA slots `0/2/4`，u32 slots `6/7/8`，arg halfwords 同 AB2a/AB2b-B8。
- [推断] body 16 words：ramp 3 + 单轮 8 + store 5：
  - ramp：`movi_v(2,2)`、cfg、acc zero；
  - 单轮：`movi_v(9,0)`；`a00 T=9`（A[d,0]）；`movi_v(2,0x8000)`；B cfg；`a00 T=2`（B[0,:]）；`sync4 low=0`；MUL；ADD；
  - store：`movi_v(2,0x4000)`；C cfg；`a20 T=0`；`sync7`；`sync3`。
- [推断] prefix 55 words 复用 AB2a，word48 B 窗口改为 `0x8000`；suffix 44 words + 13 NOP = 128 words。
- [推断] K=1 简化：无 `4*k` A 偏移、无 `0x800*k` B 偏移、无 8 轮；仅 A[d,0] × B[0,i]。
- [未证实] exact ELF SHA / plan SHA 必须由 ds 生成后冻结；不得复用 AB2b-B8 的 192-word SHA。
- [推断] contract 名：`tma_probe_ab2b_w2_f32` / `tma_probe_ab2b_w2_f32_plan`；marker `P2-AB2b-W2`。

## 4. Oracle 与可区分语义
- [推断] 输入构造（具体非零值可调整，但必须可区分）：
  - A row0 lane0 = `2.0`，A row1 lane0 = `3.0`，其余 A entry = `0`（box1 scalar）。
  - B row0 = 非零 sentinel 向量（例 `-0.0, 2, -2, 0.5, -0.5, 1, 3, -1` 循环铺满 512）；rows1..7 为 canary 行 `(r+1)*B0`。
  - C 初值 0。
- [已验证] 无偏移预期：`C[0,i]=rn(0+rn(A0*B0[i]))`，`C[1,i]=rn(0+rn(A1*B0[i]))`。
- [推断] 若 dispatch 对 B 偏移 8 行，block0 仍用 B row0；block1 尝试 B rows8..15（相对 8 行 tensor 越界）。可能结果：
  1. 异常 / 超时 / hang → dispatch 确实偏移且 OOB 非法；
  2. row1 等于 canary/B7 → dispatch 偏移并 clamp/读错行；
  3. row1 为 0 / NaN / 垃圾 → OOB 或非法读；
  4. row1 等于无偏移预期 → 无偏移，或硬件 wrap 到 row0（残余歧义，需在笔记中记录）。
- [已验证] 只比较前 4096 B；rows2..7 未定义，不纳入 oracle。

## 5. Guard 合同
- [已验证] 新 exact ELF/plan SHA；不得修改 AB2a/AB2b-B8 旧合同、阈值或 waived 语义。
- [推断] waived 预期 **11**：2 个 d4c/06 + 9 个 d60（1 sync4 + sync7 + sync3 + 6 suffix syncs）。
- [已验证] `--no-waiver` 必须报告 11 个 policy findings 并 nonzero 退出。
- [已验证] C 输出 4096 B（row0+row1），缓冲 16384 B；oracle 文件 4096 B。

## 6. 风险 / 阻塞 / 最小新证据
- [推断] W2 **可行**：几何、f00/f10、窗口全部复用；仅新组合，无未解码字段猜测。
- [未证实] 单窗风险：dispatch×B 语义未知；若偏移则 OOB；B 窗口 0x8000 的硬件含义仍未解码；rows2..7 未定义；需 lead 批准后才上真机。
- [未证实] 若 ds 无法实现，最小缺证据为 3-desc dispatch 语义样本或 runner 对描述符的重定位逻辑；但当前 runner 仅赋值 dispatchDim，因此 W2 是正确下一步。
- [推断] 备选：先做 M8K8 设计中的 8 个 dispatch=1 节点覆盖 B rows0..7；或 W2' 才考虑 B 扩到 16 行并重新定义缓冲/几何。
- [推断] 建议：ds 离线生成 128-word ELF、plan、oracle 与 guard contract，先 strict guard；W2 PASS 则继续 dispatch=8×B box8 或 8-node dispatch=1；W2 异常则说明 dispatch 偏移 B，后续必须处理 B stride 或按行节点执行。
## 7. dispatch=2 plan 节点写法
- [推断] 节点写法复用 AB2b-B8，仅 `kernel` 与 `dispatch` 变化：
  `node n0 ProbeAb2bW2D2K1N512F32 arg=tma:a:... arg=tma:b:... arg=tma:c:... arg=u32:0 arg=u32:0 arg=u32:0 dispatch=2 block=512 traversal=0 shared=0x20000`
- [已验证] TMA arg 几何同 AB2b-B8：A/C box1/tensor8，B box8/tensor8；u32 slots 为 0/0/0。
- [已验证] 三描述符 slot 为 0/2/4，u32 slot 为 6/7/8；shared 0x20000 不变。
- [推断] ds 生成 ELF 后必须同步更新 guard 的 exact SHA、token、word count 与 body positions；旧 AB2b-B8 contract 不能被覆盖。

## 8. 结果判读矩阵
| W2 结果 | 判读 | 下一步 |
|---|---|---|
| row1 = `3.0*B0[i]` 且无异常 | dispatch 不偏移 B（至少对 8 行 tensor 不偏移） | 可进入 dispatch=8×B box8 或 M8K8 |
| row1 = `3.0*B7[i]` | dispatch 对 B 偏移并 clamp 到最后一行 | B 需 stride/行选择或按行节点 |
| row1 = `3.0*B0[i]` 但 row1 也可能是 wrap | 无偏移或 wrap 到 row0，残余歧义 | 需 16-row W2' 或内存 canary 进一步区分 |
| row1 为 0/NaN/垃圾 | dispatch 偏移且 OOB 读到非 B0 数据 | 不可直接使用 dispatch 对 B 偏移 |
| 异常/超时/hang | dispatch 偏移导致非法读 | 停止真机，转离线/按行节点 |

## 9. 明确不做的项
- [已验证] 不使用 16 行 B tensor、窗口 0x10000、或新增 f00/f10 解码字段。
- [已验证] 不修改 AB2a/AB2b-B8 合同、SHA、waived 阈值或 guard 旧断言。
- [未证实] 不把 W2 单窗 PASS 写成生产可用、不构成 Gate M2、也不证明 dispatch 对所有 B geometry 一致。
