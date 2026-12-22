# P-L2a `tma_loop_v1` 最小候选探针（task-87）

状态：**FROZEN / DEVICE FAILED（2026-12-22 12:15 单次真机 C 全零）/ guard 全模式拒绝**。
已落盘新文件；未改 kc-elem 的 `xmnpu_p2_probes.py`/既有 v1/v2 产物。2026-12-22 12:01
冻结的 3bc935fe 版本已完成唯一一次真机窗口（12:15，`RUNNER_RC=0`, StreamSync=0,
DeviceSync=0, 1.241 ms，但 c 4096B 全零）；按 lead 12:18 裁决，sha 3bc935fe… 与
plan `1630b95a…` 已登记 `DEVICE_FAILED_*`，`tma_loop_v1` fail-closed，不再进行
multi-TMA 单核路线实验。设备前后健康（无重启/丢 root）。

文件与哈希：
- `tools/xmnpu_p2_tmaloop.py`：候选内核构造、结构检查、numpy 语义仿真、plan 生成、guard 契约草案。
- `tools/test_xmnpu_p2_tmaloop.py`：237 checks，本地 PASS（guard 断言已改为冻结后
  fail-closed 行为：lax 1 error=ELF_DEVICE_FAIL_RECORDED + 3 WARN、strict 4 errors、
  n_waived=0）。
- `tools/xmnpu_p2_tmaloop_device.py`：默认 `--check` 仅本地预检；`--run` 才触设备。
- `artifacts/xmnpu/p2tmaloop/probe_ProbeTmaLoopF32_3bc935fea2.elf`（sha256
  `3bc935fea2056d05cdfce92e67db812aa572fcf470f0c3276a093ed4b80500f6`，
  49 words 预填充 / 64 words 对齐文本 512 B，2040 B）
- `artifacts/xmnpu/p2tmaloop/pl2a_tmaloop.xkg`（sha256
  `1630b95a39172dd33333b6029f25c405c43a994679fe6068dd3e500e61ddf5da`，plan 引用新 ELF）
- `pl2a_tmaloop.input.bin`、`pl2a_tmaloop.expected.bin`（2×512 f32，确定性种子 20261222）。
- 旧 47-word 候选 `probe_ProbeTmaLoopF32_9f5e68adb1.elf`（sha `9f5e68ad…`）**不登记/不使用**。

## 1. 设计（与 kc-ir/kc-elem 对齐，冻结版本）

最小形态按 lead 11:04 建议：
- **2 描述符**：A@slot0（窗口 `0x0000`）+ C@slot2（窗口 `0x2000`），不启用 B/第 4 描述符。
- **u64 count@slot4**：沿用 copyKernel 已验证计数链（`d02/13 0x6004/0xc004` + `d4c/02`），
  不移动 count 到 slot8（slot8 旧实验 StreamSync=14）。
- **KERNEL_ARG** = `[0x0300, 0x0302, 0x0304]`（A 8B@slot0, C 8B@slot2, count 8B@slot4）。
- **ABI** 沿用 TileIR v1：`make_abi(32,16,dsmem=128,control_raw=0x2630,mode_raw=0x18)`，
  `make_info(7)`，block=512。
- **循环体**（f32，width=512，stride=2048B/iter，语义 `out[r,i] = f32(in[r,i] + 1.0)`，r=0..count-1）：
  1. 起始 body 标记 `d4c/06`（idx28；stock prefix word54 同形）
  2. `a00` load：`b4=0x00 low=0x04104000 reg=v1`（T=4 偏移 vreg，f32，A 窗口；idx29）
  3. `d60/01 b5l=4`（TMA load wait；stock/TileIR 形态；idx30）
  4. `602/01` f32 ADD：`v1 = v1 + v13 (1.0f)`（idx31）
  5. `d60/01 b5l=1`（ALU→store 同步；idx32）
  6. `702/02` v11=0；`602/14` v0=v5+v11（C 偏移）；`a20` store：`b4=0x00 low=0x04100000 reg=v1`（idx33..35）
  7. `602/14` v4+=v12、v5+=v12（每轮 A/C 偏移 +2048；idx36/37）
  8. `movi_s_short s12=7, s13=7`；`d02/13 0xc004`；`d4c/02` 回 idx29（disp=-12 = 0xFFFF4；idx38..41）
- **入口绑定**：stock 形态
  - A：`c00/50 low=0x800 reg=s16`；`c00/20 low=0x20800 reg=v0`
  - C：`c00/50 low=0x802 reg=s16`；`c00/20 low=0x20802 reg=v2`
  - 绑定放在 prologue 早退分支之后（len==0 直接到 epilogue）。
- **prologue**：原样 copyKernel words 0..14，word15 是标签回填的 `d44/02`（PC 基址，disp=+30）
  到 epilogue（idx45）；idx20..27 为循环外 setup（ramp/f32 偏移/步长/1.0 常数）。
- **循环后**：idx42 `SYNC7(1,0,0,7)` + idx43 `SYNC3(2,0,0,3)`；idx44 结束 body 标记 `d4c/06`；
  idx45 `d00/21 0x80f7`；idx46 EXIT；idx47..48 源 NOP，ELF 文本对齐到 64 words（其余 NOP）。

### 1.1 `d4c/06` 固定体标记（lead 12:00 裁决方案 B）

- **位置**：恰好两枚固定 stock 形 `d4c/06`（字面值 `0xD4C00F0600000000`）：
  - **idx28**：TMA body 起点，紧接 `a00` 之前；
  - **idx44**：TMA body 终点，紧接循环后 `SYNC7+SYNC3` 之后、epilogue `d00/21` 之前。
- **依据**：stock DemoAdd（elf22，112 words）与 TileIR v1（`tile_0ba0348558a9.elf`，128 words）
  的每段 TMA 体均被固定 `d4c/06` 夹住（stock word54/68；TileIR v1 word54/76），
  体后经 `SYNC7+SYNC3` 排空。它**不是分支、无目标/位移语义、不是通用屏障**；是 stock
  固定编码的体/段边界标记。未带标记的 47-word 候选 9f5e… 因此作废。
- **负例规则**：除 idx28/idx44 两枚外，任何额外 `d4c/06` 必须被拒绝；`d44/04` 仍不在本模板
  允许范围；`tests` 的 tamper 用例会在其他位置注入 `d4c/06` 并断言被 `check_words`/guard 拒绝。
- **guard 状态**：kc-guard2 已按该冻结 sha（`3bc935fe…`）与 plan sha（`1630b95a…`）完成
  baseline waiver 登记（notes/xmnpu-guard.md §9.35/§9.36）：
  - `xmnpu_guard.py elf --lax --json …` → `ok=True, n_errors=0`，仅 3 类 WARN
    （`ISA_CTRL_FORM_UNEXPECTED` @0xe0、`ISA_CTRL_UNVERIFIED` @0xe0 ×2、`ISA_SYNC_UNVERIFIED` @0xf0 ×3，
    即 `d60/01 b5l=4` load-wait）；
  - strict `xmnpu_guard.py elf --json …` → `ok=True, n_errors=0, n_waived=6`（policy findings
    downgraded to waived WARN；无 waiver 时 strict FAIL=3×ISA_SYNC_UNVERIFIED）；
  - `xmnpu_guard.py plan pl2a_tmaloop.xkg` → strict PASS；`device_verified=false`（device NOT RUN）。
  注意：新增/篡改任何字节会改变 sha，waiver 不再匹配，必须重新走 guard review；**禁止**为
  “修复” guard warning 修改字节/字段（冻结）。
- **风险**：start marker 前没有 stock 的 SYNC7/SYNC3 邻域（guard 无 waiver 时
  `ISA_CTRL_FORM_UNEXPECTED`）。lead/kc-guard2 已接受为方案 B 的显式 waiver；若真机失败，
  **不得**在冻结文件上改字节，先离线分析/按 lead 决定是否出新版本。

## 2. 本地验证结果（冻结版）

命令：
```
tools/mlvenv/bin/python tools/test_xmnpu_p2_tmaloop.py
# => passed=235 failed=0
tools/mlvenv/bin/python tools/xmnpu_p2_tmaloop_device.py --check
# => LOCAL PREFLIGHT PASS (structure/sim/guard strict)
#    dry-run only; pass --run only after lead device window
```

覆盖：
- ELF/ABI/arg/info/文本 words 逐字定位（d4c/06 idx28/44；a00 idx29、a20 idx35、d60/01 b5l=4 idx30、
  b5l=1 idx32、d02/13 idx8/40、d4c idx41 回 idx29、d44 idx15 到 idx45、SYNC7/3 idx42/43、
  EXIT idx46、padding NOP idx47..63）；
- 结构检查拒绝 tampered ELF（错 dtype / 删 EXIT / 错 d44 位移 / 注入第三枚 d4c/06 / 错回跳位移）；
- numpy 语义仿真 count=2/3 逐位 `== f32(x+1.0)`；count=5 被窗口边界拒绝（A/C 8KiB 窗口）；
- plan 两个 TMA（gid 0/1）+ `arg=u64:2`，box=512，`dispatch=1`；确定性产物重建一致；
- guard CLI：lax `ok=True` 仅上述 3 类 WARN；strict 经 waiver `ok=True, n_errors=0, n_waived=6`。

## 3. 给 kc-guard2 的 guard 契约草案（`TMA_LOOP_CONTRACT`，已按方案 B 更新）

```json
{
  "template": "tma_loop_v1",
  "device_verified": false,
  "abi": {"sreg":32,"vreg":16,"dsmem":128,"control_raw":0x2630,"mode_raw":0x18,
          "info_word2":7,"arg_raw":[0x0300,0x0302,0x0304]},
  "loop": {"count_slot":4, "counter":"d02/13 0x6004/0xc004", "branch":"d4c/02",
           "early_exit":"d44/02 -> d00/21 -> EXIT"},
  "tma": {"descriptors":["A@slot0/window0x0000","C@slot2/window0x2000"],
          "window_bytes":8192,"box_max":512,
          "sync":["d60/01 b5l=4","d60/01 b5l=1","SYNC7(1,0,0,7)+SYNC3(2,0,0,3)"],
          "markers":["d4c/06@idx28 (body-start, before a00)",
                     "d4c/06@idx44 (body-end, after SYNC7+SYNC3)"]},
  "forbidden":["extra d4c/06 beyond idx28/idx44","f00","d02/06","d54","d44/04","multi-pass TMA",
               ">2 descriptors","box>512","new d00 control semantics"]
}
```
- plan 校验允许 2 TMA args（gid0/1）+ `arg=u64` 在 slot4、`buf a` + `buf c`、box=512、`dispatch=1`。
- guard 对冻结 sha 的 waiver 已登记；任何新 sha 需重新 review。

## 4. 未验证点 / 风险（真机单次窗口前需 lead 放行 + guard 通过）

1. slot2→C 窗口 `0x2000` 的映射来自 stock DemoAdd slot2=B 的行为；2 描述符 A/C
   是否仍按 slot 位置映射窗口未真机验证。
2. **最大未知**：循环内重复 `a00/a20` 是否自动推进 TMA 全局坐标；本候选仅推进 SMEM
   窗口偏移 vreg（类似 stock concatFloat 循环），每轮是否写出 count 个独立输出行、
   还是重复写同一 tile，必须真机单次验证。
3. `d60/01 b5l=4` + `b5l=1`、循环后 `SYNC7+SYNC3` 是否足够排空所有 store/TMA 顺序，
   未经真机验证；若失败先离线分析（读回 c 区 4096B、对 expected.bin 差异），
   不在冻结文件上改字节；按 lead 决定是否出方案 C（不新增 d00/f00/额外 d4c06）。
4. start marker 的 SYNC 邻域 waiver 是本次方案 B 的最大静态风险（见 §1.1）。
5. 设备测试前先本地 smoke/reference；单次只跑 count=2，`timeout 15` + `.devlock` 持锁；
   前后 boot_id/uptime/root 检查；超时/异常立即停止并保留日志/输出，禁止重试试错。

## 5. 与 kc-ir/kc-elem 接口

- kc-ir loop IR 草案字段对齐：`template="tma_loop_v1"`, `loop={var,count:{kind:
  "compile_time"|"arg_u64_slot",slot=4},unroll,kind}`, `tiling={rows_per_block,width,
  box,row_stride_bytes,in_elem,out_elem}`, `body` 有序 op、`advance=[{var,delta_bytes,
  per_iter}]`, `sync={prologue,per_iter,epilogue}`, `predication={mode:"none"|
  "tail_box"}`（compile_time only）；`mask` 保守拒绝。`device_verified:false` 前
  fail-closed、不生成 ELF。box≤512，count 不能移 slot8。
- kc-ir `xmnpu_tileir_loop.py`（15/15 PASS，LOCAL-ONLY）使用 `tma_loop_v1_2desc`：
  A@0/C@2、`[0x0300,0x0302,0x0304]`、sync per_iter=`load_wait,sync`、epilogue=`sync7_sync3`、
  advance=2048，forbidden 已列“d4c/06 当分支/屏障/标记”（语义是禁当控制/自行生成，后端按
  stock 模板自动发固定两枚标记；建议 kc-ir 契约措辞改为“extra d4c/06 / 把 d4c/06 当
  分支或屏障禁止，模板固定两枚 body markers 由后端生成”以与方案 B 对齐）。
- kc-elem `tma_loop_v1`：初版只做 exec `sink=epilogue`；`per_iter`/tail_box 待本探针
  真机通过后再放开；`alu_loop_v1` 保持 copyKernel 同构（只可变 ALU 表达式），不得合成新 d00。

## 6. P-L2a 真机 FAIL 离线根因（2026-12-22 12:20–12:35，最终版）

贴设备证据：`RUNNER_RC=0`，`LaunchGraphAsync=0 StreamSync=0 DeviceSync=0`，graph/node
加载成功；`a` 输入 4096B 正确装入（fnv64 `59588c06f166e6c4`）；`c` 4096B 全零
（sha256 `ad7facb2586fc6e966c004d7d1d16b024f5805ff7cb47c7a85dabd8b48892ca7`，
expected `26df46c0075df645cd5d6c566b8901072e2b95dbe632f57b9c54e4d8c277eff0`）。
未重试，冻结文件未改字节；健康前后 uptime 375874.42→375874.77，无重启。

根因（静态对照 stock/TileIR 工作内核）：
- 冻结探针只做了 `c00/50 + c00/20` 描述符绑定，**缺 TMA 描述符配置/触发序列**：
  stock DemoAddKernel/TileIR `t_add_f32_512` 每个描述符绑定后还有 `c00/30` 参数读取、
  `OP50` 配置及 `f00/00`（load 侧）/`f10/00`（store 侧）功能指令；例：DemoAdd
  A@14/15+`f00`@34、B@36/37+`OP50`@45+`f00`@49、C@74/75+`OP50`@87+`f10`@95。
- `a00/a20` 只是 SMEM 窗口↔向量寄存器 tile 搬运/缓存操作；没有 `f00/f10` 时 A 窗口
  读到 0（未触发 load）、C 的 `a20` 只写 SMEM 且没有 `f10` 触发回写 GMEM，因此
  a20 不变地保持 plan 显式初始化的全零，与观测完全一致（ALU +1 只作用于 SMEM）。
- 结论：本路线若要继续，必须补齐 stock 3 段描述符配置（`c00/30` 参数装载、`OP50`、
  `f00` load / `f10` store）与相应同步；本轮 guard 契约把 `f00` 列为 forbidden 是
  基于当时未知语义的保守约束，现在应视为过严/需重新定契约。按 lead 12:18 裁决，
  当前不重开 multi-TMA 单核路线，不做任何新 ELF/真机尝试；仅记录待后续单独批准。
