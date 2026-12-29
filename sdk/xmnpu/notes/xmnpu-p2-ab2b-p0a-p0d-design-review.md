# Q93：AB2b P0-A V1/V3/V2 与 P0-D-safe（B box8）实现级设计独立复核（主机只读离线）

基线 43c3cb8；设计包 @本工作树；Q90 2be7ad2/Q89 ea5fb7c/Q88 505f8d7/Q55 4be3a1f；B8/W4b-lite artifacts 主仓只读。分级 [L2 直证]/[推断]/[待证]。未触设备/未改代码/未 push。

## 结论：发现 1 个 P0 关键设计错误（须先修正）；其余设计基本可行，可有条件进入实现/评审

## 1. P0-A 词位/字段 — 核实成立 [L2]
- B8 ELF（192 词×8B=1536B，.k_text@0x180）实测：w34=0xF00000000001B010（A f00=0x1b010）、w49=0xF000000000000010（B f00=0x10）、w154=0xF100000000001006（C f10=0x1006，bits3:1=3）；w48=0xD2000F0100008000（B 窗基址 0x8000）、w153=0xD2001F0100004000（C 窗 0x4000）。设计包词位/值全吻合。
- 词索引为 64-bit 计数；Q88 模板 112 词 C f10@w95 → ELF +59 = w154（body 72 词 vs stock 13 词），换算正确。
- V1/V3/V2 各仅改 1 word 的低 32 位 f00/f10（高 32 位 opcode/角色不变），不触其他 word/relocation/指令 [L2]。但"无需 SHA/marker 变化"不成立（见 §2）。

## 2. P0-A plan 复用 — P0 关键错误 [L2]
- 设计包补丁称"B8 plan SHA 直接复用"（97540bcb…）。**错误**：B8 plan node 行=`node n0 probe_ProbeAb2bB8M8K8N512F32_2c789098ea.elf ProbeAb2bB8M8K8N512F32 …`，含 ELF 文件名（嵌 SHA 前缀 2c789098ea）、kernel 名、marker `P2-AB2b-B8`（首行注释）。生成器 `elf_name_for_sha()="probe_%s_%s.elf"%(KERNEL,sha[:10])`、`gen_probe_ab2b_plan(elf_name)` 证实 plan 绑定 ELF 文件名。
- 故 V1/V3/V2 新 ELF→新 SHA→新文件名→plan 文本变→**plan SHA 必新**，不能复用 97540bcb…。且设计包自定新 marker `P2-AB2b-P0A-V*`/新合同名，与"复用 plan SHA"自相矛盾。修正：声明"plan 几何串（arg=tma）不变，但 plan 文本因 ELF 文件名/marker 变而必新 SHA"。须在 ds 提交/设备窗前修正。
- 几何/input/expected 复用 B8 成立：几何串不变；input b1e6cee6…（32768B,seed20261230）、expected 0f858de6…（row0 2048B）数据不变可复用；比较 row0 2048B。判读表（row0 不变→高位无关；NaN/0/故障→角色关键）合理；V1/V3 在址内、窗不变，无窗 OOB。

## 3. P0-D-safe 几何/ELF/plan — 核实成立 [L2]，但设计包内部矛盾（P1）
- W4b-lite 基线 SHA 全吻合：ELF 9bda4e7d…/plan 258df66f…/input ed132985…/expected a3521e7e…；compare 4096B（rows0,1）；undefined_rows=[2..7]；oracle H1（acc=1.0f,T=9,两步舍入）；B tensor [0x8000,0xC000)（8 行）。
- **ELF 可复用核实成立**：B8（box8）与 W4b-lite（box2）word[48] 同为 0xD2000F0100008000（基址 0x8000），prefix(0..54)/suffix 完全相同；全 ELF 扫描无窗尾立即数（w22=0xC000、w81=0x9000 等为 stock 值，两 ELF 相同）。故窗尾/size 由 plan box 推导、非 ELF 立即数 → box2→box8 仅改 plan，ELF 词不变，ELF SHA 可复用 9bda4e7d…（或 bump marker 取新 SHA，实现定）[L2]。
- **矛盾（P1）**：§Q90 后重排 line85 称"需新 ELF（窗立即数 0x9000→0xC000），现有 K=2 ELF 不可复用"，与补丁 line115-116"ELF 可复用"直接矛盾。经核实补丁正确、line85 过时（窗尾非 ELF 立即数），建议修正 line85 以免 ds 误循。
- plan SHA 必新 ✓（B box `512,2,1`→`512,8,1` + marker `P2-AB2b-P0D-B8` 变）。
- 读地址：body movi_v(2,0x8000/0x8800) 不变；H1 下 d=0 读 B 行0,1、d=1 读行1,2；最大读行2 基址 0x9000+0x800=0x9800 < 0xC000，所有 movi 在 [0x8000,0x9800) ⊂ 声明窗 [0x8000,0xC000) ⊂ B tensor [0x8000,0xC000)（已分配）→ 无分配 OOB、无声明窗溢出，与 Q90 (A)/(B) 窗语义无关 [L2]。
- 假设计数：meta 列 19 个假设（含 h1 基线，pairwise distinct），设计包写"18 假设"；若指非基线则 18 成立，建议明确（P2）。

## 4. V2 风险 — 建议延后（P1）
- V2 改 C f10 0x1006→0x100c（bits3:1 3→6）。设计包自承"对应 C_SETUP 23→24 词"，但 B8 ELF 的 C_SETUP 实为 23 词（w132..154，f10 在末词 w154；w155=0xD00F7F21000000F7 为 C_tail/stock w96）。若硬件按 f10 bits3:1 解析 C_SETUP，mode6（24 词 unary）会读越 23 词段至 w155 → 潜在无效描述符/hang（重启丢 root）。
- f10 bits3:1 语义仅 [推断]（Q90 §4 降级"不宜标强"，6↔2 非直接对应）。风险中-高且后果严重。
- 建议：V2 不与 V1/V3 同批；先 V1→V3→评估，V2 延后到单独安全评审窗口或等 Q89 解出 f10 语义；若坚持 V2 须先确认 C_SETUP 解析不受 f10 bits3:1 影响（否则非单变量、需同步调整 C_SETUP 段）。

## 5. 安全判读与禁止项
- 单窗、timeout 30、boot_id 钉死、任一异常 FROZEN、持锁串行 ✓；V1/V3 在址内无窗 OOB；P0-D-safe 读在分配+声明窗内 ✓。
- 禁止：变体组合、全 32-bit 扫描、多 bit 同变、用原 W4b-lite/P0-B 设备窗 ✓（设计包已列）。
- Q90 窗口语义未证前置：P0-A 不改窗（B 窗 0x8000 为已证安全锚）；P0-D-safe 窗 [0x8000,0xC000) 在分配+声明窗内，不依赖 (A)/(B) 语义 ✓。P0-B（C box2 超窗）仍暂缓正确。
- guard：新增 8 非豁免码 PLAN_AB2B_P0A_*/PLAN_AB2B_P0D_B8_*，旧合同/waiver/SHA 集不变；waiver 数 --emit 后定不预猜 ✓。

## 6. 建议
- 进入实现/设备评审：**有条件**。先修正 §2 的 P0 错误（plan SHA 必新）与 §3 的 line85 矛盾；V1/V3 可进入离线实现+评审；V2 延后单独评审；P0-D-safe 可进入离线实现（ELF 复用、plan 新 SHA）。设备窗仍需 lead 批准 + 安全评审，本复核不代表设备批准。

---
_主机只读离线复核；未触设备/未改代码/未 push；仅新增本笔记。Q93。_