# P2-AB2b C box1/box2 TMA 描述符离线对比（Q120 Phase 0，本地 Qwen，主机离线）

> 2026-12-29；树 `.worktrees/qwen_descriptor_diff` 分支 `qwen/p2-ab2b-descriptor-diff` 基线 `e4431ca`。仅新增本笔记；不触设备/adb/NPU、不改代码/工具/guard/plan/阈值/现有文档/SDK、不 push。证据级 verified(L2 静态直证)/suggested(推断)/unproven(未证)。

## 方法
复刻 `build_tma_desc`（`tools/npu/src/xmnpu_kgraph_run.cpp:851-879`）为 Python 纯函数，解析各 xkg 的 `arg=tma:NAME:FMT:GID:P1:P2:P3` 实参重建 64B blob 并逐字节 diff。VA 为 runner 运行时按 buffer 布局分配；两对 plan 的 buf/subbuf 布局完全相同 → VA 恒定，且 diff 与 VA 取值无关（用 VA=0 与 VA=0x123456789a 验证，diff 字节集相同）。verified。

## 两对配对与 diff（verified）
| 对 | box1 → box2 | ELF sha256 | input/expected sha256 | 配对干净性 |
|---|---|---|---|---|
| 1 | `ab2b_b8` → `ab2b_p0b_cbox2` | `2c789098ea1b94cd…`（同文件） | `b1e6cee6…`/`0f858de6…`（同） | 干净：仅 C TMA 变 |
| 2 | `ab2b_p0d_b8` → `ab2b_p0b2` | `9bda4e7d3d0dddd2…`（同文件） | `ed132985…`/`a3521e7e…`（同） | 干净：仅 C TMA 变，dispatch=2 同 |

逐字节 diff（两对相同）：**A、B 描述符完全一致**；C 仅 3 字节变：`0x0a`(p1[1] 低字节) 0x01→0x02、`0x1c`(p3[1]@28 低字节) 0x01→0x02、`0x24`(p3[1]@36 低字节) 0x01→0x02；高字节 `0x0b/0x1d/0x25` 保持 0x00（值 1→2 无进位）。word0(bytes0-3) A=`0x400001B`/B=`0x400003B`/C=`0x400005B`(fmt=3,gid=0/1/2) box1=box2；VA(bytes21-25) 不变；p2/p3[3]/其余字段不变。
注：`ab2b_w4b_lite` 同 ELF 但 **B p3[1]=2**（B box2，窗 [0x8000,0x9000)）vs `ab2b_p0b2` B p3[1]=8（B box8，[0x8000,0xC000)）→ 非干净配对；对 2 的干净 box1  counterpart 是 `ab2b_p0d_b8`。

## 与 Q120 预测对照
- 「仅 p1[1]/p3[1] 变」✓；「VA 恒定」✓；「word0(fmt/gid)、K/L/M 零不变」✓；「f10C/winC 同 ELF 不变」✓（二者是 ELF 静态字、非 64B 描述符字段，天然不变；W4b ELF word105@1224=`0xd2001f0100004000`(winC lo32=0x4000)、word106@1232=`0xf100000000001006`(f10C lo16=0x1006)，与 Q119 吻合；B8 ELF 为 `0x60201f0100002101`/`0x70209f0200000018`，系不同模板但同对内同文件不变）。
- 精确化：Q120 写「字节 10-11/28-29/36-37」为**字段对**；实际仅低字节 10/28/36 变（3 字节，非 6）。
- 几何/窗一致：A[0x0000,0x0800)、B[0x8000,0xC000)、C 声明窗[0x4000,0x4800)；`ab2b_p0b2` C_alloc_end=0x8000（分配 [0x4000,0x8000)）。box1/box2 相同。verified。

## 能证 / 不能证
- **能证**：host 侧 C box2 描述符变化**仅** p1[1]/p3[1]（box 行数）；dispatch 是节点级启动参数、不在 64B blob 内 → dispatch2 不改描述符；f10C/winC 非描述符字段。与 Q119「无 C box>1 模板、C_SETUP 静态」一致 → C box2=plan 级 P3[1](+p1[1]) 变，描述符问题**闭合**。
- **不能证**：f10 bits3:1 语义、C box2 正确性（无权威 box>1 模板/oracle）、窗口 size 上限、row2 oracle、G3 dispatch×box 写行映射、C tile/shared 内容（无 CPU 访问）。

## artifacts 检查与下一步
- 两对目录/ELF/input/expected/meta 均存在，SHA256SUMS 与实测一致；`ab2b_p0b2/meta.json` `device_verified=False` 系陈旧标记（证据目录 `evidence_tma_probe_ab2b_p0b2_20261229_163747` 已执行、out.bin 落盘），已知不修；`ab2b_p0b_cbox2` device_verified=False 系 plan-only 未跑设备（一致）。evidence 目录仅 out.bin/result.json 回读产物，**无描述符/寄存器 dump**（印证 runner 无此接口）。
- **下一步**：Phase 0 已闭合，无需设备/新 ELF/新 runner。Phase 1（设备只读测 row2 确定性）可选，需 lead 批准+ds 子代理；若需证 C box2 正确性须新 ELF 模板或设备 oracle（超本任务范围）。建议：描述符层面结论可直接用于后续 C box2 设计；无异常/阻塞。
