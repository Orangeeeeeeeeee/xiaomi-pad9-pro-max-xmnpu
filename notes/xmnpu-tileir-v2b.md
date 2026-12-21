# TileIR v2b（task-59）：f16→i8/u8/f32 输出 + i8 逐点 min/max/relu/clamp（离线 PASS + 真机 8/8 PASS）

> 范围：`tools/xmnpu_tileir.py`（v2b 路径 + 校验 + 仿真参考）、`tools/test_xmnpu_tileir_ops.py`
> （v2b_c21..c28）、`artifacts/xmnpu/tileir/v2b/`（8 ELF + manifest）、`notes/xmnpu-tileir-v2.md`。
> **未改** `tools/xmnpu_graph_compiler.py`（无新挂钩）；v2b 只通过既有 `tile_pointwise` 节点
> （同一 `tile_pointwise` 配置，新增 `compute='f16'` 输出到 u8/i8/f32、`int` i8 min/max 等表达式）。
> **真机已 PASS**（2026-12-21 22:04–22:06，经 kc-guard 复核入册 + lead 放行；`--include-v2b`
> 8/8 逐字节 PASS，见 §4；`notes/xmnpu-guard.md §9.19/§9.23` 已同步）。默认 device 仍跳过 v2b_*。

## 1. 已实现（离线 PASS）

### 1.1 f16→i8/u8/f32 输出（v2b ③）
- `v1_config`：`compute='f16'` 允许 `out_dtype ∈ {f16, u8, i8, f32}`（`in_dtype` 仍必须 f16，
  无 runtime params/rowparam）。
- body：`compute=f16` 用 f16 ALU（`600/01,02,03` 与 `|0x400000` 减法），出结果后：
  - `out=f32`：`758/02`（f16→f32，无损扩宽）+ `sync()` 再尾 store f32；
  - `out=u8/i8`：`758/02` → `sync()` → f32 域 clamp（`602/03 max lo`, `602/02 min hi`，
    const 为 f32 位型）→ `756/0c`（f32→s32 RNE）→ `sync(); nop(); sync()` → 1B store
    （u8/i8 同一 `low` 字节，输出参数 `dropped`）；
  - `out=f16`：与 v1 相同（f16 ALU 结果直接 2B store）。
- 参考（`_v1_eval`）：`f16` 算术在 numpy float16 精确模拟后先 `float32`，输出 clamp 后
  `np.rint`（RNE）再 clip 到 u8/i8；`f16→f32` 精确扩宽返回 f32。

### 1.2 i8 逐点 min/max/relu/clamp（v2b ②）
- 硬件探针结论（`notes/xmnpu-isa-quant.md` + 本轮）：`602/1d`、`602/1f`（imm 形式）在设备上
  行为异常，**不用**；`602/02|03` 是 f32 min/max（已验证），u8 原生 int min/max 路径已验证。
- i8 安全链：`758/09`（s8→f32 符号扩展）→ `sync()` → `602/03`(max) / `602/02`(min)（f32 域，
  i8 值域全部精确可表示）→ `756/0c`（f32→s32 RNE）→ `sync(); nop(); sync()` → 1B store。
  两个操作数都转 f32（若另一操作数不是 `dst` 则对另一寄存也做 `758/09`）；比较结果落回 `dst`
  （s32 位型，低字节即 i8 值）。`expr` 中 i8 min/max/relu/clamp 都走此链；其他 i8 算术
  （add/sub/mul）继续用原生 `602/14,1a,0e`（`INT_ALU`）。i8 的 clamp 界必须整数且 −128..127。
- 参考语义：i8 运算按**低 8 位回绕**（`(a+b)&0xff` 再取 signed s8）；min/max/relu/clamp 用 s8
  有符号值比较（例如 `a*20+7` 先回绕再与 50 比较）。

### 1.3 测试
- `tools/test_xmnpu_tileir_ops.py` 新增 8 个用例（`v2b_c21..c28`）：
  | case | 内容 |
  |---|---|
  | v2b_c21_f16_to_u8 | f16 clamp(-25,300)→u8；RNE 边界 0.5/1.5/2.5/254.5/255.5/300.5 |
  | v2b_c22_f16_to_i8 | f16 neg→i8；边界 -128.5/-127.5/126.5/127.5 |
  | v2b_c23_f16_to_f32 | f16 load→f32 扩宽 |
  | v2b_c24_i8_int_max | max(a,b) |
  | v2b_c25_i8_min_wrap | min(a*20+7, 50)，含回绕 |
  | v2b_c26_i8_int_relu | relu(a) |
  | v2b_c27_i8_clamp_neg | clamp(a+5, -5, 5) |
  | v2b_c28_i8_tree | min(a+1, max(b, -3)) 嵌套 |
- 拒绝用例更新：`i8_clamp_bound`（clamp 界 -200 越 i8 → 报 clamp）、`f16_param`（f16 compute
  不支持 runtime params → 报 f16）。
- `tools/mlvenv/bin/python tools/test_xmnpu_tileir_ops.py --local-only` → **41 checks PASS**
  （原 31 + 8 新 + 2 拒绝）。device 需显式 `--include-v2b`（默认跳过 v2b_*）。

## 2. 新增 ELF（8 个，`artifacts/xmnpu/tileir/v2b/manifest.json`）

全部为既有 `tma_pointwise_v1` 形状：stock 55-word prefix（含 presave 0 参数）、stock 44-word
suffix、`movi_v(1,0)+RAMP` head、单行 TMA box `{W,1,1,1}`、尾 `sync→movi_v(11,0)→add→a20→
SYNC7→SYNC3`；**无控制流/无循环**。`xmnpu_guard.validate_elf(path, strict=True, waiver=True)`
结果：0 个新代码 ERROR，仅 stock 前后缀的既有 `ISA_SYNC_UNVERIFIED`/`ISA_CTRL_UNVERIFIED`
（与 v2 相同；kc-guard task-62 已复核并把 8 个精确 SHA 加入 `REVIEWED_P1_ELF_SHA256`，只豁免
policy findings；真机 8/8 PASS（§4），`notes/xmnpu-guard.md §9.19/§9.23` reason 已同步；
`artifacts/xmnpu/tileir/v2b/manifest.json` 的 device 字段保留历史 `NOT RUN`）。

| ELF | bytes | sha256 | case |
|---|---|---|---|
| tile_6eead0bf960c.elf | 2344 | a2656f04fa9f8c00cb132b197bd48e401e11afa7d570476f621c01b20aa42741 | v2b_c21_f16_to_u8 |
| tile_e45fe64b0c76.elf | 2344 | 5a10f61304a7517ef93710ad017c8ea3a5c6917335a049ab85ef91f2d58967cf | v2b_c22_f16_to_i8 |
| tile_3821ef177868.elf | 2344 | 975d9a9353a8697f8552c61de6f0a965afe5c231a6780df9b330134f55eb55f4 | v2b_c23_f16_to_f32 |
| tile_0f8e967ecae7.elf | 2472 | 218c102c38fd685daf563203b2cea2a7b011d6a6aff14ff4a959beb34a3af334 | v2b_c24_i8_int_max |
| tile_e5b82269f5ab.elf | 2472 | 0eb1c3c94c0b9c1d6edee353cedbd89e3e9dde26537d0ccc9ff3a7325a91e1d5 | v2b_c25_i8_min_wrap |
| tile_cf19b38dbbf9.elf | 2344 | a8d59d61ea53d7a9beb1f08e6166d554b8b7c681ceb9025360050c4813ef9879 | v2b_c26_i8_int_relu |
| tile_91b958a5e350.elf | 2472 | 9c5c8a60fc3bd186ef8cba504b4546bf5b996652887c30126870dbded00a8357 | v2b_c27_i8_clamp_neg |
| tile_26662edf7169.elf | 2472 | 297ef535d402eac02bb1e6d4182e865ac7216dbbe17db1a58f71f187c0138fa9 | v2b_c28_i8_tree |

复现：

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python tools/test_xmnpu_tileir_ops.py --local-only
tools/mlvenv/bin/python tools/test_xmnpu_tileir_ops.py --emit-v2b artifacts/xmnpu/tileir/v2b
# 真机（须 lead 放行；guard 白名单后；持锁/timeout）：
tools/mlvenv/bin/python tools/test_xmnpu_tileir_ops.py --device-only --include-v2b
```

## 3. 真机状态与下一步

- **真机：已运行并 PASS（8/8）**（2026-12-21 22:04–22:06，lead 放行；kc-guard task-62 入册
  `REVIEWED_P1_ELF_SHA256`，`notes/xmnpu-guard.md §9.19/§9.23`；`--include-v2b` 8/8 逐字节对比
  `GC.interpret` 含 RNE/clamp 边界；证据见 §4）。
- ① 多 tile 循环/边界 predication：**离线完成（列向多 tile + subbuf 别名 + TMA 尾块截断）**，
  本地 51/51 PASS（notes/xmnpu-tileir-v2.md §9/§11），wide c30/c31 两 ELF 已由 kc-guard
  task-68 复核入册（guard §9.23），真机待 lead 队列放行；**内核内循环/TMA 迭代不支持**
  （与 kc-asm 对齐，plan 级展开机制；§8/§11）。
- 已知限制：f16 compute 不支持 params/rowparam；i8 无原生 min/max（用 f32 链）；
  v1 pointwise 单行 width≤65535（宽行经列向多 tile，v0/reduce 仍 512）、rows≤65535；
  无内核内循环/条件 predication（边界靠 TMA box 截断）；`602/1d/1f` 禁用（用 f32 链）。

## 4. 真机验证结果（task-59 v2b，2026-12-21 22:04–22:06，lead 放行后单次）

- 健康检查（前/后）：`adb -s 192.168.233.158:5555 get-state`=device；`su -c id -u`=0（root）；
  boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 前后一致；uptime 324780s→324961s；
  设备锁前 `flock -xn 0` = LOCKFREE。每 case 由脚本 `flock -x 0`（`0< .devlock`）+
  `timeout 20` 包裹，外层 `timeout 30`；无并发占用。
- 首轮单最小 case：`--device-only --include-v2b --only v2b_c21_f16_to_u8` → 4096 B 逐字节 PASS（0.53s）。
- 其余 7 个 v2b（逐一 `--only`）：c22..c28 全部 PASS（每 case 0.44–0.58s，共 ~3.7s）。
- 既有回归：`--device-only`（21 case）→ 21/21 PASS（5.9s）。
- 对拍：输出与 `GC.interpret` 参考逐字节相同（含 RNE/clamp 边界值）；计划/ELF 为上面 §2 同一 SHA。
- plan sha256 前 16 位（`GC.compile_graph(ir)["plan"]`）：
  c21 6406d0708e1f19e6；c22 0dccadd402f5aaba；c23 9f7b62fa3d62c71c；c24 2e4373332728b3fe；
  c25 6a5702574571d287；c26 e6088f7aa2717ae9；c27 ffd679e4d0616c8e；c28 5066de98a3487ad3。
  ELF sha 与 §2 表 / `artifacts/xmnpu/tileir/v2b/manifest.json` 一致。

## 5. 状态

- ②（i8 min/max/relu/clamp 的 f32 安全链）：离线 + 真机 PASS（done）。
- ③（f16→u8/i8/f32 输出）：离线 + 真机 PASS（done）。
- ①（多 tile / 边界 predication）：进行中——仅作为显式 opt-in 新 op/字段，真机验证与
  guard 复核前**不进生产 lowering**；设计/规格见 `notes/xmnpu-tileir-v2.md`。
