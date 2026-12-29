# P2 TMA f00/f10/窗口字 字段-证据-置信度矩阵（Q103，主机只读）

> **2026-12-29 更正注（Q105/Q110/Q111，R139 集成）**：本笔记含历史阶段判断；其中“M8N 生产默认/安全默认/推荐 M8N 生产化”等表述以 Q105/Q110 为准更正为：M8N 为已设备验证的**探针专用/opt-in 生产替代候选**（未接 IR/lowering/CLI，非当前生产默认）；通用 GEMM 默认仍 **Route A**。AB2b 全解/P0-B2' 未验证；Gate M2 未达成不变。
> 基线 main `c370a42`；仅主机只读，不触设备/不改代码/不 push；仅新增本笔记。证据级 verified(L1 设备/L2 静态直证)/suggested(推断)/unproven(未证)；来源 commit:path 或 file:line。
## f00（A/B 描述符）
| 观测/结论 | 来源 | 等级 | 备注 |
|---|---|---|---|
| DemoAdd 3-desc：A=`0x1b010`(w34@0xa86c3)、B=`0x10`(w49@0xa873b)，与 DEMO_ADD_STOCK_WORDS 逐词一致；`f00B=0x10` 全库仅 1 次 | 505f8d7:notes/xmnpu-p2-tma-vendor-decode.md §4 | verified(L2) | libxnnl@0xa85b3，112 词；B box8 窗 0x8000 全库 0 命中→运行时生成 |
| stockA=`0x1700c`×60、gather=`0x1a00e`、quantIn=`0x2501a`×18、quantOut=`0x1d012`×26（482 种变体） | 同上 §4 | verified(L2) | 模板字枚举 |
| B box1/box8 同 `f00=0x10`→低字段≠box 行数；行数由 plan P3[1] 承载 | field-hypotheses §0/§3（H0 否证） | verified(L1) | B8/M8N 设备 PASS |
| B f00 高位 `0x10→0x1b010`(0x1b000,bits≈12-16)→row0 垃圾(20NaN/5Inf)、rows1..7 零、无 fault | notes/xmnpu-p2-ab2b-p0a-v1-device-result.md | verified(L1 负证据) | 证高位为功能字段，语义未解 |
| bits17:16/15:12/bit4=角色/类型/触发（分解 (1,11,1,0) 等） | vendor-decode §5[猜测]；H1 中低置信 | suggested/unproven | 需探针/ISA 文档 |
## f10（C 描述符）
| 观测/结论 | 来源 | 等级 | 备注 |
|---|---|---|---|
| demoC=`0x1006`(w95@0xa88ab)，C_SETUP=23 词(w73-95)；全库 ×3 | vendor-decode §4；Q98 | verified(L2) | 3-desc |
| stockC=`0x100c`，C_SETUP=24 词，窗 0x10000；×59（Q98 计 ×67）；2-desc C_SETUP 不可搬 3-desc（21/21 前置词全不同） | vendor-decode §4；ledger §1.4/c8-evidence §2 | verified(L2) | 2-desc unary |
| gather C=`0x1a00e` 而 P3[1]=1..128→低字段≠box 行数（反例） | cfg-decode:150-176 | verified(L2) | 1-desc |
| bits3:1：demoC=3 vs stockC=6，其余位同(0,1,0) | vendor-decode §5 | verified(L2) | 算术直证 |
| "bits3:1=C_SETUP 模式 3=3-desc/6=2-desc" | Q90 §4 降级 | suggested | 纯数值关联，6↔2 非直接对应 |
| AINR f10 值域更宽(0xb016/0x4/0x13004…)无配对真值 | field-evidence §10 | verified(观测)/unproven(语义) | 不可外推 |
## 窗口字（window word）
| 项 | 来源 | 等级 | 备注 |
|---|---|---|---|
| hi16 tag B=`0xd2000f01`/C=`0xd2001f01`/A=`0xd201ef00`；B/C 差 bit12；.rodata B×1385/C×4289 | Q90 §3/Q95 §3 | verified(L2) | 位级语义 unproven |
| lo32=基址（B 0x2000/0x8000、C 0x4000/0x10000）与 P0 几何吻合；size 不在窗口字内、由 box 推导 base+width×rows×elem | Q89 §5/Q95 §3/§4 | suggested | Q90 §3 降级[待证]：lo32 主分布 0x1000000×9136 不符基址；硬件 size 上限 unproven |
| A 窗 lo32=`0x1b` 不符基址模式（winA=`0xd201ef000000001b`×46） | Q89 §5/Q95 §3 | unproven | A 侧格式不同或 TBD |
| `updateWindowCfg` 不存在；0x640d7c=dtor(0x640d14,116B) 内 ret | Q95 §2 | verified(L2) | Q90 前提为假 |
| 窗口字=模板静态数据非 XNNL 解析；plan/runner 无窗口字段 | Q95 §1/§5；kgraph_run.cpp:851-879 | verified(L2) | .text 0 命中 0xd200/0xd201/0x8000 |
| P0-B C 窗 [0x4000,0x4800)；box2 推断 [0x4000,0x5000) 几何安全（不与 A/B 重叠、在 shared 0x20000 内） | p0b-cbox2/ledger §9.4 | suggested | 溢出风险 unproven（size 上限未知） |
| P0-B 设备：row0 exact+row1 全非零(2NaN)→FROZEN（静态背景） | 48265a7:notes/xmnpu-p2-ab2b-p0b-device-result.md | verified(L1 负证据) | 非 box2 成功；不预判 beam oracle 分析 |
## 反证/盲区与关闭候选
| 盲区 | 等级 | 关闭候选（静态优先） |
|---|---|---|
| Q98/Q99/Q100 零命中：3-desc C box>1 非探针权威样例 0 例；"搜不到≠不存在"（blob 或在 .mida/压缩/运行时生成） | verified(负)/unproven | 厂商 AINR .bell 深提取/APK blob（设备只读，lead 派 ds）；独立内核二进制扫描；>20MB 未穷尽 |
| C box>1 无权威样本；f10/C_SETUP 未解码（G1/G4）；MIBoxTmaLsArgs E/F/I/J/K/L 映射、[obj+0x128] 末跳未解 | unproven | objdump 消费点相关；只读 MIBoxTmaLsArgs(0x40B) dump 需求（本任务不执行）；厂商文档 |
| 窗口 lo32 基址 vs 大小；hi32 位语义；硬件 size 上限 | suggested/unproven | 运行时窗口字 dump+规划器基址相关；定位赋 0x8000 规划器（Q90 §3） |
| runner SHA 代码级缺口（Q45 G1） | verified(缺口) | 旧 runner（M8N/W2/W3）不校验远端 SHA（ledger §5.1）；W4a 起锁内门 fail-closed（§1.8） |
## 对 AB2 下一步的直接含义（不构成批准、不执行设备）
- f00/f10 语义未解→M8N 仅为探针专用/opt-in 生产替代候选（非生产默认，通用 GEMM 默认 Route A；Q105/Q110/Q111）；P0-B 维持暂缓（V1 负证据+row1 垃圾不构成 box2 成功）。
- 最小离线下一步：objdump 消费点/规划器定位+MIBoxTmaLsArgs 字段映射静态相关；若仍不解，只读设备 dump/厂商样本需求交 lead 派 ds（持锁/只读/单窗）。
- 本矩阵不新增无证据解码声明；不宣称"已实现完整"。
## 可复现读取命令（主机只读）
```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
git show 69f9041:notes/xmnpu-p2-ab2b-completion-gap-plan.md  # Q102 计划
git show 48265a7:notes/xmnpu-p2-ab2b-p0b-device-result.md    # ds P0-B 结果（背景）
sed -n '1,81p' notes/xmnpu-p2-tma-vendor-decode.md           # Q88；sed -n '1,53p' notes/xmnpu-p2-window-parser-decode.md  # Q95
tools/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-objdump -d rom/vendor_root/lib64/libxnnl.so
```