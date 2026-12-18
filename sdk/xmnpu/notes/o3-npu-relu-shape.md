# O3 NPU 专项：1 节点 RELU 可行性与 conv 形状/通道硬限制

日期：2026-12-16
探针：`tools/npu/src/xnnl_conv_probe2.cpp`（`--mode act|shape|half|asym|pc|quant`，编译产物 `tools/npu/out/xnnl_conv_probe2`）
设备：M367FC，`npu_freq_qos`，测试时用 `perf/o3_perf_freq_probe hold 1530000000 25000` 拉频至 1530 MHz（`cur_freq` 实测 1530 MHz）。

## 1. 1 节点 RELU（xnnlActivationCreateGraph）

API：`int xnnlActivationCreateGraph(xnnlHandle h, midaSubgraph_t sub, uint32_t l2b, TensorDesc* outDesc, uint32_t outDataVA, TensorDesc* inDesc, uint32_t inDataVA, uint32_t unaryType /*RELU=4*/, uint8_t last)`，9 参、in-first（与 ActivationCreateGraph 反汇编 `0x5f93b4` 及 `run_conv_case` 接线一致）。

实测结论（HALF，unary=4，in/out 同 shape 4D NHWC, N=16 与 N=512 各测）：
- **新 descriptor + 新 graph + 新 exec 的第一次 launch：完全正确**，mism 0/16 与 0/512；负值→0、+0 保持。
- **同一 exec 的第二次及以后 launch 输出 == 输入**（N=16: ident 16/16, mism 6/16；N=512: ident 512/512, mism 192/512），与 `l2b=0x100000`/`last=0|1` 无关；`l2b=0` 则 create=1。即 Activation 节点在现有 xnnl 封装下**不可在同一 exec 上重复执行**。
- 变通：销毁 exec（`midaSubExecDestroy`）后对同一 sub 再 `midaSubgraphInstantiate`，launch 恢复正确（N=16/512 均 mism=0）→ 只能"每帧重新 instantiate"，开销/其他副作用未在整图验证；且同 descriptor 第二次 `xnnlActivationCreateGraph` 返回 1（create=1），需要每次新建 tensor descriptor/graph。
- 数据类型：**INT8 / UINT8 输入 create=1**（只支持 FLOAT/HALF，同 dtype 校验见 `0x5f7b6c`）。
- 对 fg3 的结论：fg3 是 int8 主图，无法用 1 节点 Activation 做 RELU；现有"int8 3x1 conv + QUANT(HALF→UINT8 截断)"或 UINT8 输出 clamp 路径已消掉独立 RELU 节点，保持现状。若未来确需 HALF RELU，只能每帧重建 exec，不建议。

## 2. conv 形状硬限制（xnnlConvCreateGraph，3x3/1x1 int8）

### 2.1 硬规则
- `xnnlConvGetDataReorderSize` / `xnnlConvCreateGraph` 的 tiling 求解器（`sub_586910`，在 `sub_588950` 后置 `ctx+0xdc=0x20000`）会对输出 H/W 做分块（blockH/blockW）：若 `OH % blockH != 0` 或 `OW % blockW != 0`，planner 返回 `conv.cpp:242` 的 `currently dont support handle residue! oupBlkResidueH_:%d oupBlkResidueW_:%d`，`xnnlConvCreateGraph` 返回 `rc=2`（`xnnlConvGetDataReorderSize` 同样返回 2）。**不是 dtype 问题**（同配置同 dtype 在其它 H 下逐位正确 mism=0）。
- blockH/blockW 由通道数/核大小/形状经资源估算器（`0x559xxx`）决定，所以同形状不同通道配置可一个失败一个成功。
- `patch/stride/pad` 字段：反汇编已确认 `ConvDesc`: `+0 nbDims, +8 kernelSize*, +0x10 pad*, +0x18 stride*, +0x20 dilation*, +0x28 group, +0x2c flag2c(byte), +0x30 padVal, +0x34 flag34(byte)`（注：`notes/xnnl-conv-abi.md` §3 把 +0x10/+0x18 写成 stride/pad，实际应为 **+0x10=pad、+0x18=stride**；以 `cr_conv_plan.txt` 0x587f24/0x587fd8/0x5881c4 及 0x5881d4 公式为准，探针传参序 `(ksize, pad, stride, dilation)` 是对的）。
- **stride 整除硬校验**：planner（0x588114–0x58814c）要求 `(H + pad[0]+pad[2] - (KH-1)*dilation - 1) % stride == 0`，W 同理（0x5881c4–0x588210），否则 `xnnlConvCreateGraph rc=1`（error "!divisable" @conv.cpp:0x1c6）。因此 3x3 stride2 + 对称 pad=1 对偶数 H/W 一定失败（分子 H-1 为奇）；V3 未使用 k3s2（只有 2x2 s2 pad0 16→32 @540x960→270x480，实测 create=0/mism=0）。

### 2.2 实测形状表（int8，in=w=out=int8，无 SDP；weights 仅中心 64，in scale=1/64, w scale=1/64, out scale=1；mism 均 0）
| 配置 | 形状 | 结果 |
|---|---|---|
| 3x3 p1 16→16 | 540x960 | **PASS** create=0, mism 0/8,294,400, 1530MHz avg 1.210 ms / min 0.865 ms |
| 3x3 p1 16→16 | 270x480 | **FAIL rc=2** (reorder_size=2) |
| 3x3 p1 16→16 | 272x480 | PASS, avg 0.722 ms / min 0.688 ms |
| 3x3 p1 32→16 | 272x480 | **PASS** create=0, mism 0/2,088,960, avg 0.880 ms / min 0.642 ms |
| 3x3 p1 32→16 | 270x480 | **FAIL rc=2**（V3 的 l2_c3 / l3_c3 正是这个配置） |
| 3x3 p1 32→16 | H=264,268,272,276,280,284 (W=480) | **全 PASS**（H%4==0） |
| 3x3 p1 32→16 | H=266,269,270,271,273,274 | 全 FAIL（H%4!=0） |
| 3x3 p1 16→16 | 270x480 | FAIL rc=2 |
| 3x3 p1 32→32 | 270x480 | **PASS** mism 0 1.638 ms(440 idle 测) |
| 3x3 p1 64→32 | 270x480 | PASS mism 0 1.828 ms |
| 3x3 p1 64→16 | 270x480 | **PASS** mism 0/2,073,600, 1530MHz avg 1.093 ms / min 0.893 ms |
| 3x3 p0 32→16 | 270x480→268x478 | PASS mism 0 1.219 ms（440 idle）；272x480→270x478 FAIL rc=2 |
| 2x2 s2 p0 16→32 | 540x960→270x480 | PASS mism 0/4,147,200, 1530MHz avg 0.854 ms / min 0.716 ms |
| 2x2 s2 p0 16→64 | 540x960→270x480 | PASS mism 0/8,294,400, avg 1.054 ms / min 0.804 ms |
| 1x1 p0 16→16 | 270x480 / 135x480 | FAIL rc=2 |
| 1x1 p0 16→16 | 136x480 / 272x480 / 540x960 / 544x960 | PASS |
| 1x1 p0 16→16 | H=128,136,264 (W=480) | PASS；H=130,132,134,135,137,138,139,140,260 全 FAIL（此配置 W=480 下 H%8==0 才过） |
| 1x1 p0 48→64 | 270x480 | **PASS** mism 0/8,294,400, 1530MHz avg 0.949 ms / min 0.677 ms |
| 1x1 p0 64→64 | 270x480 | **PASS** mism 0, avg 0.921 ms / min 0.637 ms |
| 1x1 p0 64→16 | 270x480 | **PASS** mism 0/2,073,600, avg 0.784 ms / min 0.667 ms |
| 1x1 p0 64→32 | 270x480 | **PASS** mism 0/4,147,200, avg 0.865 ms / min 0.619 ms |
| 1x1 p0 32→128 | 270x480 | **PASS** mism 0/16,588,800, avg 0.872 ms / min 0.627 ms |
| 1x1 p0 80→64 | 270x480 | **PASS** mism 0/8,294,400, avg 0.960 ms / min 0.718 ms |
| 1x1 p0 16→32 / 32→16 | 270x480 | FAIL rc=2（低通道组合） |

（mism 0 的 OC>C 用例是修过 probe comparator 后的结果：期望通道 = `oc % C`；之前表里 48→64 / 32→128 / 16→32(mism) / 2x2 s2 的 mismatch 是 probe 比较器 bug，不是 NPU 误差。）

### 2.3 对"去掉 pad concat"的评估
- 540x960 全图：H1=270（270%4!=0），V3 在 d0→l2_c3 与 e0→l3_c3 前各 1 个 CONCAT 零行 pad（`d0p`, `e0p`，270→272 行）。l2_c3 / l3_c3 是 **3x3 p1 32→16**，270x480 实测硬失败 rc=2 → 这两个 pad 节点**不能直接去掉**。
- 唯一绕行是通道膨胀让 3x3 走可过通道组合：64→16 3x3 @270x480 可过（1.093 ms）。做法要把 l1_d_merge 输出从 32ch 改 64ch（2x2 s2 16→64 @540x960→270x480 实测可过 1.054 ms）、c2 变 80ch→l2_e 80→64（可过 0.960 ms）、l2_c3 权重变 64 输入（零通道）；e0_merge 变 64→64、c3 变 80ch、z3_in 变 96ch、z3_merge 96→32 … 级联后 d0/e0/c2/c3/e0_in/z3_in 等张量字节数翻倍，额外读写约 30–40 MB + 额外 MAC ~1.5–2 GMAC，预估 >1–2 ms，抵消 2 个 pad 节点节省（每个 ~0.6–0.8 ms 节点开销 + copy）。**不建议**为省 2 个节点做通道膨胀；保留 pad concat。
- 1x1 层并非"不受限"（16→32/32→16 在 270x480 失败），但 V3 实际 270/272x480 的 1x1 配置（48→64、64→64、64→16、64→32、128→64、80→64）实测全部可过 → pad 只由 2 个 3x3 32→16 决定，与 1x1 无关。
- 节点固定开销参考：小 conv 实测 min 0.62–0.69 ms（1530MHz），与 ~0.7–0.9 ms/节点吻合；3x3 16→16 @540x960 avg 1.21 ms / min 0.865 ms。

## 3. 复现命令
```bash
# 编译
tools/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang++ \
  -std=c++17 -O2 -fPIE -pie -Wl,--dynamic-linker=/system/bin/linker64 \
  -Wl,--allow-shlib-undefined -Wl,-rpath,/vendor/lib64:/system/lib64 -ldl \
  tools/npu/src/xnnl_conv_probe2.cpp -o tools/npu/out/xnnl_conv_probe2
adb -s 192.168.233.158:5555 push tools/npu/out/xnnl_conv_probe2 /data/local/tmp/fsr4_npu/

# 设备运行（带文件锁，1530MHz hold 25000ms 内执行）
adb -s 192.168.233.158:5555 shell '( flock -x 9; cd /data/local/tmp/fsr4_npu; \
  export LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64; \
  ./perf/o3_perf_freq_probe hold 1530000000 25000 >/dev/null 2>&1 & sleep 0.4; \
  timeout 30 ./xnnl_conv_probe2 --mode shape --kh 3 --kw 3 --pad 1 --c 32 --oc 16 --shapes 272x480,270x480 --iters 10; \
  flock -u 9 ) 9>/data/local/tmp/fsr4_npu/.devlock'

# 1 节点 relu 行为（首次正确 / 重复 launch 退化 / 重建 exec 恢复 / int8 拒绝）
timeout 30 ./xnnl_conv_probe2 --mode act
```
