# xmnpu 多内核节点图执行（mida Graph）逆向与原型

日期：2026-12-17 · 负责：kc-kernel-graph · tree `tree-ac58dd6671a9e29b`
状态：**已打通并真机验证**（多 ELF / 同 ELF 多 kernel / 多节点图执行、依赖、参数生命周期、拓扑顺序、环检测、计时）。

## 1. 交付物

| 文件 | 说明 |
|---|---|
| `tools/npu/src/xmnpu_kgraph_run.cpp` | 独立可执行原型（1250 行）：加载多个 ELF、按文本计划构建多节点 Graph、Instantiate、Launch 任意次，支持 `--selftest`、`--out-file`。 |
| `tools/npu/out/xmnpu_kgraph_run` | aarch64 Android PIE 二进制（约 159 KB），已 push 到设备 `/data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run`。 |
| `tools/xmnpu_kgraph_test.py` | 真机测试脚本：push 二进制/内核/计划，持锁运行 selftest + 12 个计划 + 计时对拍，日志落 `artifacts/xmnpu/kgraph/logs/`。 |
| `artifacts/xmnpu/kgraph/plans/`、`logs/` | 计划文件与真机日志（含 `selftest.log`，13/13 PASS）。 |

构建命令（与 `xmnpu_elf_run` 同参数）：

```bash
NDK=tools/android-ndk-r27c
"$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang++" \
  -std=c++17 -O2 -Wall -Wextra -fPIE -pie \
  -Wl,--dynamic-linker=/system/bin/linker64 -Wl,--allow-shlib-undefined \
  -Wl,-rpath,/vendor/lib64:/system/lib64 \
  tools/npu/src/xmnpu_kgraph_run.cpp -ldl -o tools/npu/out/xmnpu_kgraph_run
```

测试：`python3 tools/xmnpu_kgraph_test.py [--build] [--only NAME]`（默认跑 selftest + 全部计划 + 计时；结果 13/13 PASS）。

## 2. libxnumd Graph API 发现

导出名（`libxnumd.so`，`nm/readelf` 地址）：

| 符号 | 地址 | 作用 |
|---|---|---|
| `midaGraphCreate` | 0x89038 | `int midaGraphCreate(void** graph, void* device)` |
| `midaGraphDestroy` | 0x8918c | 销毁图 |
| `midaGraphAddKernelNode` | 0x892b8 | `int midaGraphAddKernelNode(void** node, void* graph, void** deps, uint32_t ndeps, xnode* xn)` |
| `midaGraphAddSubgraphNode` | 0x89408 | 加子图节点 |
| `midaGraphAddHostNode` | 0x8955c | 加 host 回调节点 |
| `midaGraphAddEventWaitNode` / `AddEventRecordNode` | 0x896ac / 0x897fc | 事件等待/记录节点 |
| `midaGraphAddEmptyNode` | 0x8994c | 空节点（同步点） |
| `midaGraphAddChildGraphNode` | 0x89a88 | 子图节点（child graph） |
| `midaGraphDestroyNode` | 0x89bd8 | 销毁单节点 |
| **`midaGraphAddDependencies`** | **0x89bf0** | **显式依赖：`(graph, void** from, void** to, uint32_t n)`** |
| `midaGraphGetRootNodes` | 0x89d30 | `(graph, void** roots, uint32_t* n)` |
| `midaGraphGetEdges` | 0x89e60 | `(graph, void** from, void** to, uint32_t* n)` |
| `midaGraphNodeGetType` | 0x89fa4 | 节点类型枚举 |
| `midaGraphPrintInfo` / `midaGraphExecPrintInfo` | 0x89ff0 / 0x8ae50 | 调试打印 |
| **`midaGraphInstantiate`** | **0x8a104** | **`int midaGraphInstantiate(void** exec, void* graph)`**，返回 0 成功 |
| `midaGraphKernelNodeSetParams` | 0x8a280 | 修改图中节点参数 |
| `midaGraphExecDestroy` | 0x8a970 | 销毁可执行图 |
| `midaGraphExecKernelNodeSetParams` | 0x8abf0 | 修改已实例化图中内核节点参数（动态参数候选） |
| `midaGraphExecUpdate` | 0x8ad20 | 用新图更新 exec |
| `midaGraphClone` | 0x8af64 | 克隆图 |
| `midaStaticGraphExecSerialize` / `Deserialize` / `Destroy` | 0x8b0d0 / 0x8b22c / 0x8b408 | 静态图序列化（缓存已编译图候选） |
| `midaSubgraphCreate` / `Destroy` / `Instantiate` / `PrintInfo` | 0x5f31c 等 | 子图（`midaSubgraph*`，与 Graph 并存的一层） |
| `midaStreamLaunchGraphAsync` 等 Stream API | — | 原有调用路径 |

内部实现线索（反汇编）：
- `StreamImpl::LaunchGraph`（0x9cadc）→ 遍历 graph 内 subgraph 组调用 `LaunchSubgraphGroup(..., flags=4, cfg)`；`LaunchGraphAsync`（0x9cc38）同理（处理 wait/record event、host func 节点）。
- 图节点执行序列由 `GraphAnalysis::GetTopoSequence`（0x8b534）计算：**Kahn 拓扑排序，但零入度节点使用栈（LIFO）**——扫描顺序 `n-1..0` 入栈，弹出时先处理最后加入的节点。无依赖时栈逆序恰好等于插入顺序；**有依赖时，独立分支的顺序会偏离插入顺序**（见 §3 探测）。
- 存在环时 `GetTopoSequence` 返回失败，`Instantiate` 返回 1 且 `exec=NULL`。
- `KernelPara::Copy` 在 `AddKernelNode` 时被调用：**节点参数在 add 时深拷贝进图**，调用方的 xparam/blob/xnode 在 Add 之后可释放或改写。

## 3. 计划格式与用法

```
# 注释
buf NAME SIZE [zero|in|out]        # 分配设备 buffer；in=0..4095 模式(i&0xff)，out=0x55 填充
node ID ELF KERNEL [key=val ...] [arg=SPEC ...]
edge FROM TO                        # 显式依赖（等价于 deps=）
```

`node` 关键字：`deps=ID,ID`（添加节点时随 params 传依赖，或单独 edge）、`dispatch=W,H,D`、`block=W,H,D`、`grid=W,H,D`、`shared=N`、`interleave=N`、`traversal=N`、`subgrid=N`、`gridid=N`。
`arg` 格式：`ptr:NAME` / `ptr:NAME:SIZE[:zer|in|out]`（设备 buffer VA）、`u32:V`、`u64:V`、`va:NAME`、`raw:HEX[:TYPE]`。

**关键 ABI 注意点**：
1. `xparam.data` **不是**直接放值，而是**指向 host 端值字节的指针**（type 0 时把 VA 存 8B 字节数组，`data=数组地址`；u32 存 4B，u64 存 8B）。直接 `data=(void*)va` 会在 `midaGraphAddKernelNode` 内 SIGSEGV（rc=139）。
2. 自建 asm 内核参数顺序为 `(out_va, in_va, len)`：`copyKernel` 的 **arg0=out、arg1=in**（写反会变成反向拷贝，早期探针曾因此误判"节点未执行"）。

CLI：
```
xmnpu_kgraph_run --plan FILE [--elf-dir DIR] [--iters N] [--mem-flag N]
                 [--chain] [--clobber-after-add] [--verbose]
                 [--lib PATH] [--out-file NAME:PATH] [--dump NAME[:N]] [--verbose]
xmnpu_kgraph_run --selftest [--elf-dir DIR]
```
输出：`buf NAME va=... fnv64=... changed_vs_0x55=N`、`graph roots..` / `graph edges..`、`midaGraphInstantiate -> rc=.. exec=.. (ms)`、`graph-launch nodes=N iters=N avg=.. ms`；失败返回非 0。

计划样例（3 节点 2 ELF，显式依赖）：
```
buf in 4096 in
buf tmp 4096 out
buf out 4096 out
buf out2 4096 out
node n1 asm_copyKernel.elf copyKernel arg=ptr:tmp arg=ptr:in arg=u64:300
node n2 asm_kernels.elf fillKernelAB arg=ptr:out2 arg=ptr:in arg=u64:300
node n3 asm_copyKernel.elf copyKernel arg=ptr:out arg=ptr:tmp arg=u64:300
edge n1 n2
edge n2 n3
```

## 4. 真机验证结果（13/13 PASS）

基准 fnv64（前 300 字节被写）：copy=`daa42181fdb068bb`(changed 298)、fillAB=`69cba90516ad7dfb`(300)、fillA5=`210a35793c9fc6e3`(300)、zero=`5dc22e7e8f4065cf`(300)；`in`=模式 `f2e6faa0d1b4b8fb`（首 8 字节 `0b30557a9fc4e90e`）。

| 测试 | 结果与结论 |
|---|---|
| `selftest` 7/7 | t1 三节点 2 ELF 无显式依赖链（copy→fillAB→copy）正确：tmp/out=copy、out2=fillAB ⇒ **同图节点按插入/拓扑顺序串行生效，共享 buffer 读写 hazard 自动保序**；t2a/t2b 无依赖两写同 buffer（AB→A5 vs A5→AB）最终值分别为 A5 / AB ⇒ **同 buffer 两次写按加入顺序落盘**；t2c 显式 AddDependencies 结果相同；t3 同 ELF 两 kernel（zero→fillA5，deps=）正确；t4 `--clobber-after-add`（blob 填 0xEE、xps.data=NULL、xn.params=NULL、xn.func=NULL 后再 Instantiate）输出与 t1 完全一致 ⇒ **AddKernelNode 深拷贝参数，之后无需保持 xparam/xnode 生命周期**；t5 环 c1→c2→c1：`Instantiate rc=1 exec=NULL` ⇒ **Instantiate 阶段拒绝环**。 |
| `p_chain3_nodeps` / `p_chain3_edges` / `p_chain3_chainflag` | 三节点 2 ELF 链式 3 种方式均 PASS；`--chain`（对相邻节点自动 AddDependencies）与 `deps=`/`edge` 等价。 |
| `p_hazard_nodeps` / `p_hazard_rev` / `p_hazard_edges` | 同 buffer 写后写 + 后续 copy 读：AB→A5→copy 得 A5；A5→AB→copy 得 AB；显式依赖同 ⇒ **单 buffer 内部 hazard 无需 barrier/event，顺序即写入顺序**。 |
| `p_zero_a5` | 同 ELF 两节点（zeroKernel 后 fillKernelA5）带依赖 PASS。 |
| `p_topo_probe` | **重要**：节点插入 n1=fillAB(o1)、n2=fillA5(o1)、n3=copy(o2←o1)，仅加 `edge n1 n3`。结果 o1=A5、o2=AB ⇒ 实际执行顺序 **n1→n3→n2**（n3 读到 n1 的 AB 后才轮到 n2）。证明：**存在显式依赖时，独立节点之间执行顺序 = Kahn LIFO 拓扑序，不保证等于插入顺序**；只有无依赖图才恰好是插入顺序。 |
| `p_cycle` | 环图 Instantiate rc=1，运行器返回 7，不启动。 |
| 计时（10 次 launch 平均） | 1 节点 copy：0.887 ms；1 节点 fill：0.799 ms；3 节点无依赖：0.992 ms；3 节点带依赖：0.958 ms。Instantiate：1 节点 ≈0.28 ms，3 节点 ≈0.43 ms。⇒ **多节点图一次提交（单 IB）内串行执行，3 节点比 1 节点仅多 ~0.1–0.15 ms，无逐节点 launch 开销、无并行执行**（与 LaunchGraph→LaunchSubgraphGroup 反汇编一致）。 |

结论：
- **执行模型**：图内 kernel 节点串行（单 stream 单次提交），顺序 = 拓扑序（`GetTopoSequence`）。无依赖时 = 添加顺序；有依赖时按依赖约束，独立分支 LIFO 决定。
- **依赖机制**：`midaGraphAddDependencies` 与 `midaGraphAddKernelNode` 的 params 中 `numDependencies`/`dependencies` 均可用；`edge`/`deps`/`--chain` 等价。环在 Instantiate 被拒。
- **hazard**：kernel-only 图内同 buffer RAW/WAR/WAW 自动按序可见，无需 barrier/event 节点；跨图/跨 stream 才需要事件。
- **参数生命周期**：Add 即深拷贝；可随后释放 blob/xnode，或在 exec 上 `midaGraphExecKernelNodeSetParams` 动态改参（未验证，见未决）。
- **多 ELF**：不同 module 的 kernel 可同图（copyKernel 来自 asm_copyKernel.elf，fill/zero 来自 asm_kernels.elf）；同 ELF 多 kernel 也可；模块按路径缓存复用（run 内 cache）。

## 5. 安全的多 kernel 排序方案（图编译器执行层建议）

1. 编译器直接产出 **节点 + 数据流依赖**（每个 buffer 的 last-writer → reader / writer 的 WAW 边），调用 `midaGraphAddDependencies` 或 `deps=`；**不要依赖插入顺序表达依赖**（p_topo_probe 已证独立分支会被重排）。
2. 图一次 `midaGraphInstantiate`，重复 `midaStreamLaunchGraphAsync`；小 kernel 场景 launch 固定开销约 0.8 ms，大 kernel 摊薄。若需要每帧换 buffer/偏移，优先探 `midaGraphExecKernelNodeSetParams`（0x8abf0）避免重 Instantiate。
3. 若必须严格全序，图内给所有节点串成链（`--chain` 等价）即可，代价仅为 LIFO 顺序链本身；或者依赖全部由前驱边覆盖。
4. 单 stream 内无需额外 barrier/event 节点；跨 stream 才用 `midaGraphAddEventWaitNode/RecordNode`（未验证）。
5. 图可先用 `midaGraphGetRootNodes/GetEdges/PrintInfo` 自检，作为编译器 IR 校验。

## 6. 未决 / 下一步

- `dispatch/block/shared/interleave/traversal` 等每节点 launch config 字段已原样传入 `midaGraphAddKernelNode`（xnode），未在真机验证其对多节点图的影响（现有 4 个内核不使用，单节点路径旧验证可复用）。
- `midaGraphExecKernelNodeSetParams`/`midaGraphExecUpdate` 未验证；`midaGraphAddHostNode`/Event 节点/`midaGraphAddSubgraphNode`/`midaGraphAddChildGraphNode`/`midaSubgraph*` 未验证；跨 stream 并行未验证。
- `midaStaticGraphExecSerialize/Deserialize` 可用于持久化已实例化图（缓存/预热），未探。
- 多次 launch 同一 exec 的计数器/状态（iters 已跑 10 次正常）与参数复用安全已实测通过。
- 原型中 `xmnpu_kgraph_run` 仅作为执行层参考；自研图编译器可复用其 API 绑定与深拷贝逻辑（`make_arg_blob`/`NodeDef`）。
