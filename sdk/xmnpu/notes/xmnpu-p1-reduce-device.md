# P1 ReduceMean 主机→设备唯一单窗（f16，空间 axes）

- 日期：2026-12-24 15:14（Asia/Shanghai）
- 基线 HEAD：`f276f89`（P1 ConvTranspose CT16 收尾）；设备窗口前只新增
  `tools/xmnpu_p1_reduce_device.py`、`tools/test_xmnpu_p1_reduce_device.py` 与本篇 note，
  未修改 guard/plan/ELF，也未改 lowering/IR/编译工具。
- Timeline：`tree=tree-07d640e0c828e652`；host runner/测试由 lead 完成，
  kc-guard3 只读独立复核（Team task-23，PASS；无新 review note）。
- 状态：**P1 ReduceMean（空间 axes [2,3]，keepdims=1，f16 单 case）主机→真机唯一单窗 PASS**。
  仅证明这篇冻结 case；未证明任意轴/多轴/全轴/ReduceProd、单轴 keepdims=0、NHWC
  logical view、动态 shape、性能、生成式后端或 Gate M2/M3。

## 1. 冻结 case 与主机契约

- ONNX opset 13：`ReduceMean(x, axes=[2,3], keepdims=1)`；x 逻辑 `[1,3,6,6]` f32，
  y 逻辑 `[1,3,1,1]` f16/f32 对照；编译 `precision="f16"`。
- 物理 io（`io_layout.json`）：x f32→内部 f16 NHWC `[1,6,6,16]`，输入 payload 1152 B，
  `in_x` 计划 buffer 5248 B（前 1152 B 是 f16 NHWC payload，尾部补零）；
  y 物理 NHWC `[1,1,1,16]`，`v_y` buffer 4096 B，只有前 32 B 是有效 NCHW 逻辑
  `(1,3,1,1)`，其余尾部是 dense/copy 对齐填充，不参与比较。
- 主机对照：ORT 1.32.0 CPUExecutionProvider f32 参考 `reference_y.npy`；lowering 的
  f16 host interpret `host_y.npy`；两者 `max_abs=1.0173767805099487e-5`，
  atol=rtol=0.02；ORT/reference 与 host 输出均有限。
- 冻结工件：`artifacts/xmnpu/p1_reduce_static/case_mean_ax23_kd1_f16/`（11 文件）；
  plan `plan.xkg` 7077 B、20 nodes、25 edges、29 bufs（运行日志 `plan.xkg nodes=20
  edges=25 bufs=29`），4 个既有 stock ELF，无新 ELF。

| 文件 | 字节 | SHA256 |
|---|---:|---|
| `model.onnx` | 143 | `29173120202c047bf71bd356d06739827d2d432c87325e378b4620eba18d59ae` |
| `plan.xkg` | 7077 | `be9142d3c88fcc228cb0bbf8cf558f49a8282b1506cb3cdddf3cdc4f48fa2e9e` |
| `io_layout.json` | 1149 | `fcedd5ef2933af7138d4db209db19f7d327383a450fdaf3d298b11923c6831df` |
| `inputs/x.bin` | 5248 | `8ec5fc758c68c44b5d3387ef71f725c99089e3165d33fd9fdb8d2978f6a6b2a9` |
| `reference_y.npy` | 140 | `ec5872a7646f173e7968fdf8263b92bdbfe856952be57f28ee541298faf2c9df` |
| `host_y.npy` | 140 | `47d06a02139ef68b2a2560649e872145de53d491c11e0f9672edb30b56e11a9e` |
| `meta.json` | 5824 | `6476e7e84a76728f54482f9ce113b94ef4ad16eaeb4ea1f84904b203ee6dd485` |
| `dense_cvt.elf` | 9200 | `efb5ffebff15e202bb6a3c0ea0d18c5c17a20430c5f49099a9542a5206674662` |
| `demo_add_f32_copy.elf` | 2600 | `5913d2c37967e9463f4c63204f17760e864c8f460c188e53c67d6a807f2877c8` |
| `demo_add_f32_add.elf` | 2600 | `fdb457e0fc75d85d6914e2bc4c1115c1a6f72e1e3a08a214b638260217c6aa84` |
| `asm_param.elf` | 3456 | `953ad27fe81e2d57bdab898bb5cfbdd3ae6be1f585ec9021559fa333491fb5ac` |

## 2. guard / preflight 与独立复核

- `xmnpu_guard.py plan --summary --elf-root <artifact_dir> <plan>`：
  **strict PASS，errors=0 warnings=0 infos=0 waived=88**。88 项均为既有 4 个 stock
  ELF 的基线 policy：16×ISA_CTRL_UNVERIFIED + 72×ISA_SYNC_UNVERIFIED；
  `ELF_BASELINES` 与守卫无 diff，**无新 ELF、无新 waiver、无 guard 规则变更**。
- `xmnpu_preflight.py --allow-waiver --summary --elf-root <artifact_dir> <plan>`：
  **PASS**，targets=1（plans=1 elfs=4）、unwaived=0、waived=88、missing=0；plan elf_refs=20。
- 独立复核：kc-guard3（Team task-23，rev3 completed）确认 host 35/35、`--check` 与
  guard/preflight 行、PINNED 10/10、独立 ORT 重算、fake-ADB 测试边界；
  审查记录随 task-23 消息，无单独 review note。
- 7 项 Low/Nit（不阻断，未在窗口前改文件）：cleanup 非零且 compare 成功时
  `failed_at=cleanup` 但 `result.error` 为空；`meta.json` 不在 PINNED；仅按同
  timestamp 目录判重；flock 只包 NPU 执行；uptime 未拒 nan/inf；
  `run_once` 的 `art_dir` 未传给 compare/output 用默认 io；若干未显式关闭文件
  （ResourceWarning）。复核明确这些不改变默认冻结路径/单窗安全性。

## 3. 唯一真机单窗

- 命令：`tools/mlvenv/bin/python tools/xmnpu_p1_reduce_device.py --run --confirm-window`
- evidence：`artifacts/xmnpu/p1_reduce_static/evidence_reduce_20261224_151450/`
  （remote `/data/local/tmp/fsr4_npu/xmnpu/p1_reduce_20261224_151450`）
- runner `attempts=1`、`retry=false`、`variant_switch=false`；runner/adb rc0，
  elapsed 0.118 s；runner 日志 instantiate 3.584 ms、launch 1.529 ms；
  graph 20 nodes/segment 0..19。
- 设备输出 `out_v_y.bin` 4096 B，sha256
  `a3d178177c48ded9f5389c8692ea21045a9864531a56a7e008426b7e44a21879`；
  按 io 取前 32 B 逻辑 payload 还原 `(1,3,1,1)`，比较
  **ok=true、finite=true、max_abs=1.0173767805099487e-5**
  （atol=rtol=0.02，payload_bytes=32/want_bytes=4096/got_bytes=4096）。
- health before/after：boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 未变、
  `uid=0(root)`、uptime 559464.47→559464.96；`transition_problems=[]`；
  cleanup ok；`result.ok=true`、`error=null`、无 `FROZEN.json`；boot_id 全程未变。
- 证据目录还包含 guard_preflight.txt、runner.txt、run_reduce.sh、
  health_before/after.json、frozen_{plan.xkg,meta.json,io_layout.json,
  reference_y.npy,host_y.npy}、out_v_y.bin、sha256sums.txt。

## 4. 边界与后续

- 只证明该冻结 ReduceMean case 的端到端正确性（空间 `[2,3]`、keepdims=1、
  N=1、C=3、H=W=6、f16、常量 shape/weights=无）；不证明：
  单轴 `{2}`/`{3}` keepdims=1、keepdims=0、noop 恒等、ReduceSum/Max/Min
  真机、任意 axes/多轴/全轴、ReduceProd、N>1/其他 shape、f32/fp8、
  性能、生成式内核或 TMA/loop8/AB2b；AB2b 与 loop8 冻结/未提升结论不变。
- 同一 case 不得重新上机；若以后需要新 shape/op 必须新 plan/新 guard 审核/
  新窗口，不允许用本 evidence 外推泛化。
- 本 case 无新 ELF/guard 规则，因此未扩大设备 ELF 白名单。

## 5. 复现（仅主机；设备窗口已消费，禁止重跑）

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python -m py_compile tools/xmnpu_p1_reduce_device.py tools/test_xmnpu_p1_reduce_device.py
tools/mlvenv/bin/python -m unittest tools/test_xmnpu_p1_reduce_device.py
tools/mlvenv/bin/python tools/xmnpu_p1_reduce_device.py --check
```

关联：`notes/xmnpu-p1-reduce.md`、`notes/xmnpu-reduce-review.md`、
`notes/xmnpu-toolchain-status.md` §72、§74、`notes/xmnpu-v1-acceptance.md`、
`notes/xmnpu-p1-sdk-sync-20261224-reduce-device.md`。
