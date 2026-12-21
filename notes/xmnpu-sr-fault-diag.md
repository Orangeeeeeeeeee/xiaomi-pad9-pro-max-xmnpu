# super_resolution 真机输出错误诊断与 convSplitHW smem `p5+p6+p7` 修复（task-47）

日期：2026-12-21。范围：离线诊断 + 最小真机探针（lead 15:44 批准，15:45 由 kc-model 执行）+ 编译器修复；
未改 stock ELF / 系统分区 / runner。关联：`notes/xmnpu-m1-report.md` §3、§8.1–8.2；
`notes/xmnpu-conv-raw.md` 顶部修正；`notes/xmnpu-fsr402-p0-e2e.md` §3 修正；
`notes/xmnpu-conv-general.md` §9。

## 1. 现场与症状

- 14:37 `super_resolution` 真机首测（模型 `models/prepared/super_resolution.onnx`，模型 4 层卷积 + ReLU +
  pixel-shuffle r=3；输入 f32 `[1,1,224,224]`，输出 f16 NHWC 物理 `[1,672,672,1]`，451,584 元素）。
  runner rc=0、timeout=false、3.255 s、129 steps、无 fault；但设备输出 vs ORT golden：
  max_abs=0.84408、mean_abs=0.03933、fail=181,076/451,584、max_ulp=26,690、corr=0.9888，shape 正确。
- 本地同一 plan interpret PASS（max_abs=0.0019355），staging/consts/输入解码均已核对无缺失
  （m1 report §3.1）。设备输出行误差按 `h % 9 == 5` 周期精确（mean ~2e-4），尾部行 212..223 精确；
  对应 conv1 行分块每 band 的 valid 行 offset 2..10 中 0,1 错。
- 14:37 旧 plan：2,788,580 B、sha256 `dd77970975ea6959…`、5612 nodes / 352 bufs、110 个 convSplitHW
  band（conv1 25、conv2 45、conv3 28、conv4 12）。按权重反推真实几何（修正早期把 conv2/3/4 都当 5x5 的误判）：

| 层 | 卷积 | pads | p5 | p6 | p7 | p5+p6 | p5+p6+p7 |
|---|---|---|---|---|---|---|---|
| conv1 | 5x5 C16→OC64 (H=13 标准 band) | 2 | 130,560 | 372,736 | 51,200 | 503,296 | **554,496 > 524,288** |
| conv1 尾 | 5x5 C16→OC64 (H=12 band) | 2 | 122,880 | 344,064 | 51,200 | 466,944 | 518,144 < 524,288 |
| conv2 | 3x3 C64→OC64 (H=7 band) | 1 | 276,480 | 200,704 | 73,728 | 477,184 | **550,912 > 524,288** |
| conv3 | 3x3 C64→OC32 (H=10 band) | 1 | 368,640 | 143,360 | 36,864 | 512,000 | **548,864 > 524,288** |
| conv4 | 3x3 C32→OC16 (H=21 band) | 1 | 360,448 | 143,360 | 9,216 | 503,808 | 513,024 < 524,288 |

  旧 `_stock_conv_fits` 只检查 `p5+p6<0x80000`，所以 conv1/2/3 的超限 band 全部被放行；
  conv1 超限 band 的 kernel 输出行 0..3 损坏（valid 行 2,3 损坏 → 每 band offset 0,1 错，随后传播到全图）。

## 2. 决定性最小真机探针（15:45，lead 批准；单次、持 .devlock、timeout 60）

模型 `/tmp/xmnpu_m1_h13_probe/probe_h13.onnx` 等由 kc-model 按 lead 要求生成，输入 seed=0 uniform[-1,1]，
权重/偏置取 superres conv1；ORT CPU golden repeat=2 逐位确定；设备跑前/跑后 `su -c id`=uid=0(root)、uptime 无重启、
三次均 rc=0 无 fault。

| 探针 | 几何 | p5+p6+p7 (sum3) | 设备结果 | max_abs | max_ulp / nonzero | fail |
|---|---|---|---|---|---|---|
| H=13 OC=64 | H=13 W=224 C=16 K=5 pad=2 | **554,496 > 524,288** | **FAIL**（rc=0） | 1.7618456 | 30038 / 30038 | 53,492 / 186,368 |
| H=13 OC=32 | 同上，OC=32 | 342,528 < 524,288 | PASS（=local） | 0.00127149 | 3432 / 717 | 0 |
| H=12 OC=64 | H=12 W=224 C=16 K=5 pad=2 | 518,144 < 524,288 | PASS（=local） | 0.00160623 | 4733 / 717 | 0 |

- H=13 OC=64 逐输出行 mean error：行 0..3 = 0.28737 / 0.28182 / 0.27461 / 0.18576，
  行 4..12 = 0.00012–0.00016；输出 64 通道均受影响。
- 结论：**H=13（奇数高度）与 5x5 pad2 本身无 bug**（H=13 OC=32、H=12 OC=64 均与本地逐值一致）；
  触发条件是 **`p5+p6+p7 >= 0x80000`**（kernel smem 预算；严格小于才安全）。超限行为是输出前
  若干行静默损坏，非错误码。H=13 OC=64 损坏行 0..3，扣去 2 行 top halo 后与 superres conv1 每 band
  valid offset 0,1 错完全吻合；尾部 H=12 band（sum3=518,144）正确也解释尾部行 212..223 精确。
- 机制侧观察：`convSplitHW` ELF `.k_abi` dsmem=131072，反汇编/节布局见 `artifacts/xmnpu/sr_diag/`
  （`parse_plan.py`、`analyze_conv.py`、`conv_disasm.txt`）；溢出前后指针算术与无 H=13 分支的静态证据
  由 kc-asm task-49 补充（见 §2.1），三个探针 + 修复后真机回归作为工程判据。

### 2.1 静态反汇编旁证（kc-asm task-49，2026-12-21 16:35 提供）

- `convSplitHW`（416 words）为纯固定功能引擎路径，无 TMA / 向量 ALU；指令分布 OP50×7、OP51×15、CFG×3，
  与 f16 C16/OC64 的 4 相位 × 16 通道结构吻合。详见 `notes/xmnpu-conv-split-smem.md` 与
  `artifacts/xmnpu/sr_diag/{asm_conv_split.py,asm_conv_split_report.json,c00.txt}`（kc-asm 独立文件）。
- 标量参数低 12 位编码 `low=(offset<<12)|0x800`：`c00` 中 p5→s15@0xb0（low `0x28800`）、
  p6→s13@0xa8（`0x2c800`）、p7→s12@0xa0（`0x30800`）；`0xd8` 指令 `d0013f06…` 计算
  `s19=s15+s13`（p5+p6），`0xe0` 指令 `d0016f06…` 计算 `s22=s19+s12`（p5+p6+p7）。
  p5..p19 标量从 param 0x28 起，p10/p11 无直接读取。**无 OH=13 专用分支**，直接排除假说 B（形状 bug），
  静态确认假说 A（smem 预算）。
- 溢出机理：H=13/W=224/C16/OC64/K5/pad2 时 sum3=554,496 超 30,208 B = 3.93 × 输入行（7,680 B）。
  按 `[in@0][out@p5][w@p5+p6]` 布局，权重区越界回绕污染输入 padded 行 0..3；5x5 卷积输出行 0..3 对应窗口
  被污染、行 4..12 不受影响。探针行误差 0.287/0.282/0.275/0.186 → 0.0001 与“3 整行 + 行 3 前 7,168/7,680 B
  精确”的量化预测吻合（H=13 探针与静态结论完全一致；当前修复后 plan 的 128 个 conv 节点 sum3 全部 <0x80000，
  max=518,144、min margin=6,144；16:04 真机 PASS 对应此修复后 plan）。

## 3. 修复落盘（15:49–15:52）

1. `tools/xmnpu_lowering.py::_stock_conv_fits`：加入 p7，要求 `p5+p6+p7 < 0x80000`；
   `_row_split_conv` 自然选出新 band 高度。
2. `tools/xmnpu_graph_compiler.py::_conv_mem_check`（113–141）：f16 检查加入 p7 = `OC * kprime * 2`
   （错误消息/注释同步；i8 路径维持原有限形状检查，未在本次探针覆盖）。
3. `tools/xmnpu_convgen.py::_conv_mem_ok`：原本已经按 `p5+p6+p7<0x80000`（canonical pad0 公式），
   本次补齐注释/文档与 p7 相关测试。
4. 测试更新：`tools/test_xmnpu_conv_guard.py` 的边界用例同步（新增/注明 p7；pass/fail 期望不变），
   `tools/test_xmnpu_convgen.py` 43/43 PASS（含 OC 分块扩展）。

修复后各层 band（B=r+KH-1；p5=(B+2pad)*Cpad*align16(W+2pad)*2，p6=(r+2pad)*align512(OCpad*W*2)，p7=OCpad*K*K*Cpad*2）：

| 层 | 最大 r | 新 band 数 | 单 band 最大 p5+p6+p7 |
|---|---|---|---|
| conv1 (5x5 pad2 16→64) | 8（r=9 为 554,496 fail） | 28 | 518,144 |
| conv2 (3x3 pad1 64→64) | 4（r=5 为 550,912 fail） | 56 | 491,520 |
| conv3 (3x3 pad1 64→32) | 7（r=8 为 548,864 fail） | 32 | 503,808 |
| conv4 (3x3 pad1 32→16) | 19（r=20 为 535,552 fail） | 12 | 513,024 |

共 128 个 conv band（旧 110）。

## 4. 修复后验证

- 本地 precheck（16:03）：新 plan 3,240,726 B、sha256
  `baa804278ab745daf6bb05ad5639dc6e78329d2bfe17a2c6637f6e9b428d673d`、6519 nodes / 406 bufs、
  `conv_stock=128 / conv_row_split=4 / conv_convgen=0`；staging 1 input + 135 consts + 1 output；
  guard strict errors=0 / waived=432 / missing=0；local interpret vs golden PASS
  max_abs=0.001935482、fail=0。
- 真机单次复测（16:04，lead 放行）：rc=0、3.918 s、device vs golden max_abs=0.001935482、fail=0、
  max_ulp=6455；device vs host max_abs=0.00146484、mismatch(0.02/0.02)=0；设备健康无重启。
  详见 `notes/xmnpu-m1-report.md` §3.2；报告 `models/reports/m1_super_resolution.json`（PASS）。
- 回归：`tools/test_xmnpu_lowering.py` 47/47 PASS；`tools/test_xmnpu_convgen.py` 43/43 PASS；
  QA `artifacts/xmnpu/qa/run_local_tests.py` **26/26 PASS**（16:18 重跑）。
- 附带的通用 OC 分块（大权重模型）：见 `notes/xmnpu-conv-general.md` §9 与
  `notes/xmnpu-m1-report.md` §4/§8.2；mobilenetv2 / squeezenet11 / resnet18_v2 在修复 p7 后
  通过 convgen OC 分块重新 local PASS（accuracy 与旧 lowering 一致），尚未真机验证。

## 5. 历史结论修正与教训

- 之前 `notes/xmnpu-conv-raw.md` 的 f16 3x3 真机 benchmark（H=64/128/256，`--iters 30`）只测耗时、
  **没有校验输出**；H=128/256 的 p5+p6+p7 早已超 512 KiB，不能作为大形状通过证据（仅在
  p5+p6<0x80000 的旧 guard 下被当成合法）。H=64（sum3=304,640）在限内。
- `notes/xmnpu-fsr402-p0-e2e.md` 的 1x1 pad0 C16→OC16 探针 p7 恒为 512 B，当时归纳成
  `p5+p6<0x80000` 是实验几何下的现象；通用 f16 约束是 `p5+p6+p7<0x80000`（含 packed dense 权重）。
- 诊断方法：设备错误与本地 interpret 不一致时，先做逐行误差/周期性对照，再用**单节点、多对照探针**
  分离形状 bug 与资源预算（H=13 OC=64 vs H=13 OC=32 vs H=12 OC=64 是本例决定性证据）；
  对大权重模型，p7 超限只能通过 OC 分块/降低 packed 权重解决，不能靠行分块。

## 6. 复现命令与产物

```bash
# 离线计划解析/几何核对（历史 plan 解析脚本；当前 plan 可用同一 parse_plan.py）
tools/mlvenv/bin/python artifacts/xmnpu/sr_diag/parse_plan.py <plan.xkg>
tools/mlvenv/bin/python artifacts/xmnpu/sr_diag/analyze_conv.py <plan.xkg> <out.bin> <golden.npz>
# 探针离线复核（不触设备；真机需 lead 单独批准）
PYTHONHASHSEED=0 tools/mlvenv/bin/python /tmp/xmnpu_m1_h13_probe/run_probe.py local
PYTHONHASHSEED=0 tools/mlvenv/bin/python /tmp/xmnpu_m1_h13_probe/run_three.py --i-have-lead-approval  # 仅 lead 放行后
```

- 证据产物：`artifacts/xmnpu/sr_diag/{parse_plan.py,analyze_conv.py,conv_disasm.txt}`；
  `/tmp/xmnpu_m1_h13_probe/work_{h13,h13_oc32,h12_oc64}/report.json` 与各 `device/` 现场；
   `models/reports/m1_super_resolution.json`（16:04 PASS）；
  `/tmp/xmnpu_m1_e2e_super_resolution/`（14:37 旧失败现场已被 16:04 复用目录覆盖；历史数值保留于
  m1 report §3 与本节）。

可选后续边界探针（kc-asm 建议；未执行，需 lead 另批）：H=12,W=225..228,OC64,K5,pad2 使
sum3=524,288 恰等 0x80000，W=229 时 530,432，可精确区分 `<=` 与 `<` 并核对行污染比例；
本地/静态已足够支持当前 `< 0x80000` 守卫，不阻塞任务闭环。
