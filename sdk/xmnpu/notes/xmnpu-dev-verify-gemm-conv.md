# xmnpu P4 dev-verify：小 GEMM → stock 1×1 conv 真机单窗验证

- 日期：2026-12-28
- 任务：P4 dev-verify；按 `notes/xmnpu-host-only-device-verify-audit.md`（Q21）§10 优先方案 1，验证新 host
  lowering 的 GEMM→1×1 stock conv 链路在真机上可执行且数值正确，补“新 host lowering 别无设备证据”的缺口。
- 结论范围：**仅单窗本地证据**（1 个形状、1 个节点、1 个 stock ELF、1 次真机执行），**不代表全模型通过、
  不代表其它 shape/convgen 分块路径、也不代表性能达标**。
- 分支/worktree：`ds/p4-dev-verify-gemm-conv`（基线 `3305dde`），worktree
  `.worktrees/ds_dev_verify_gemm_conv/`；新增文件仅
  `tools/xmnpu_dev_verify_gemm_conv.py`、`tools/test_xmnpu_dev_verify_gemm_conv.py`、本笔记。
- 产物目录（被 `.gitignore` 的 `artifacts/` 忽略，不提交）：
  `artifacts/xmnpu/dev_verify_gemm_conv/`；真机证据：
  `artifacts/xmnpu/dev_verify_gemm_conv/evidence_dev_verify_gemm_conv_20261228_211406/`。

## 1. 模型、种子与数值口径

- 固定随机种子 `SEED=20261228`，`numpy.random.default_rng(20261228)`：
  - `a = standard_normal((4, 64)).astype(float32)`（再按 f16 运行时输入量化）；
  - `w = (standard_normal((64, 32)) / sqrt(64)).astype(float32)`，作为 ONNX initializer（不是图输入；
    这样 P1 才能把 MatMul 融合为 stock 1×1 conv）。
- ONNX：opset 13、ir_version 8，单节点 `MatMul(name="matmul_0"): a[4,64] @ w[64,32] -> y[4,32]`，
  输入只有 `a`，initializer `w`，输出 `y`。模型文件 `model/gemm_m4k64n32.onnx`（8345 B）。
- 形状：`M=4, K=64, N=32`，`precision="f16"`（`compile_model` 默认 lowering）。该形状落在 stock conv 路径
  （`_stock_conv_fits`，单节点 conv，未触发 convgen 分块或 row-split）。
- 数值口径：
  - 参考实现 `reference_matmul` 为独立显式循环、k 升序、fp64 累加后转 f32（不用 `numpy.matmul`）；
    另用 `numpy.matmul(fp64)` 交叉校验，两者 max_abs 差异为 0。
  - 两份参考：`y_ref_logical.f32.npy` 用 f32 模型输入/权重；`y_ref_f16op.f32.npy` 用 f16 舍入后的操作数。
  - §5 判据（`notes/xmnpu-p2-gemm-shapes.md`）：`max_abs <= atol + rtol * max(abs(ref))`，
    `atol=rtol=2e-2`。该判据是数值 sanity gate，**不是 ULP-bound 验收**。
  - 主 golden `golden/y.expected.f16.bin` 是 `ref_logical.astype(f16)`；
    `golden/golden.json` 同时记录 f16-op 参考、输入 payload、舍入误差和容差。
- 固定尺寸：逻辑输入 f16 payload 512 B，物理输入 buffer 4608 B（pad 0）；逻辑输出 f16 payload 256 B，
  物理输出 buffer 4352 B（+4096 headroom）；权重 const payload 4096 B，物理 buffer 8192 B。

## 2. 复现命令（worktree 根目录）

工作区说明：主仓 `tools/mlvenv/bin/python` 提供 ONNX/numpy；stock ELF 夹具只从主仓**只读绝对路径**解析
（不复制/不提交夹具，不修改既有脚本）。worktree 本身没有 `artifacts/` 夹具，脚本会自动回退到主仓路径。

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/ds_dev_verify_gemm_conv"
PY="/vol1/1000/DeepSeek 工作区/小米Pad项目/tools/mlvenv/bin/python"

# 1) 默认：纯主机/离线（不调用 adb），生成 + 编译 + golden + guard 预检
"$PY" tools/xmnpu_dev_verify_gemm_conv.py
# 2) 主机单元测试（fake adb，不需要设备）
"$PY" tools/test_xmnpu_dev_verify_gemm_conv.py
# 3) 真机单窗（仅显式 --run-device --confirm-window 才触设备；本次只执行了 1 次）
"$PY" tools/xmnpu_dev_verify_gemm_conv.py --run-device --confirm-window
```

- 默认输出目录：`artifacts/xmnpu/dev_verify_gemm_conv`；可用 `--out-dir`、`--timestamp` 覆盖。
- 缺少 `--confirm-window` 时 CLI 以退出码 3 拒绝，且不调用 adb、不创建输出目录；设备不可用/root 未恢复时
  以退出码 4 `blocked`，不继续写设备；单窗结果码：0 PASS / 1 主机失败 / 2 设备失败(FROZEN)。
- 夹具：`artifacts/xmnpu/conv_raw/conv_16x16_c16_oc16_3x3_f16.elf`（主仓，只读）→ bundle 内
  `elfs/convSplitHW.elf`（token 名由 plan 引用）。`artifacts/mac-analysis/kernels/` 作为 stock 内核目录。
- 兼容路径：`artifacts_dir`、`stock_kernels_dir` 可由 `--artifacts-dir`、`--stock-kernels-dir` 显式指定。

### 2.1 主机 guard 预检（脚本自动执行，原始证据在 `guard/`）

`xmnpu_guard.py` 没有 `--allow-waiver`；上述脚本使用默认 strict + waiver 模式并用 `--template-policy`：

```bash
# plan
"$PY" tools/xmnpu_guard.py plan --summary \
  --elf-root artifacts/xmnpu/dev_verify_gemm_conv/bundle/elfs --template-policy \
  artifacts/xmnpu/dev_verify_gemm_conv/bundle/plan.xkg
# elf
"$PY" tools/xmnpu_guard.py elf --summary --template-policy \
  artifacts/xmnpu/dev_verify_gemm_conv/bundle/elfs/convSplitHW.elf
# host（同时覆盖 plan + referenced ELF，连接裁减）
"$PY" tools/xmnpu_guard.py host --summary \
  --elf-root artifacts/xmnpu/dev_verify_gemm_conv/bundle/elfs \
  artifacts/xmnpu/dev_verify_gemm_conv/bundle/plan.xkg \
  artifacts/xmnpu/dev_verify_gemm_conv/bundle/elfs/convSplitHW.elf
```

实测输出（完整输出见 `guard/guard_plan.txt`、`guard_elf.txt`、`guard_host.txt`，已同时复制到证据目录）：

```text
== PLAN .../bundle/plan.xkg : PASS (strict=True errors=0 warnings=0 infos=0 waived=31) ==
== ELF  .../bundle/elfs/convSplitHW.elf : PASS (strict=True errors=0 warnings=31 infos=1 waived=31) ==
HOST .../bundle/plan.xkg [plan]: PASS (0 violation(s), 0 warning(s))
HOST .../bundle/elfs/convSplitHW.elf [elf]: PASS (0 violation(s), 0 warning(s))
HOST TOTAL: 2 targets, 0 violation(s), 0 warning(s) -> PASS
```

waived 明细均为既有 baseline ELF 语料豁免（sha256 匹配 artifacts corpus）：
`ISA_CTRL_UNCONFIRMED x9`、`ISA_CTRL_UNVERIFIED x1`、`ISA_SYNC_UNVERIFIED x21`，
依据 `notes/xmnpu-guard.md` §3。该豁免是既有语料级豁免，不是本次新增 waiver。

## 3. 主机结果（host/offline PASS）

`compile_model(precision="f16")` 状态 `ok`；`lowering_notes`：
`MatMul 'matmul_0' lowered as 1x1 conv on materialized A 'a' (K=64, N=32)`。
关键 lowering_stats：`ir_nodes=1, emitted_nodes=1, skipped_nodes=0, conv_stock=1, conv_convgen=0,
conv_row_split=0, gemm_fused_conv=1, output_rank_2=1`；plan 为 1 个节点、0 条边、3 个 buffer：

```text
buf in_a 4608 in
buf v_y__w 8192 in
buf v_y 4352 out
node n0_v_y convSplitHW.elf convSplitHW ... block=32,1,1 dispatch=1 grid=1 shared=0x20000 ...
```

- 节点 shape 检查：conv `H=4, W=1, C=64, OC=32`，权重存在，plan 单节点绑定 `in_a`/`v_y__w`/`v_y`，
  通过 `convSplitHW.elf` 引用 stock 内核；`stock_conv.checks` 全 true。
- `bundle.ok=true`：manifest issues 为空、guard.ok=true、plan sha 与 compile 输出一致、输入/输出/常量各 1 个、
  ELF resolved=1 且 missing/errors 为空；`preflight` 生成成功。
- 主机耗时：约 1.31 s（`/usr/bin/time` 仅主机默认路径，含 ONNX 生成、编译、golden、bundle、3 次 guard）。
- 测试：`15 tests in 3.855s ... OK`（HelperTests / HostBuildTests / DeviceWindowTests；fake adb 永不触真机；
  缺少夹具时 `SkipTest`）。覆盖：golden/参考/bounds/`evaluate_output` 正反例、健康转换检查、run.sh 安全令牌
  与 `sh -n`、CLI 缺 confirm 拒绝、默认主机路径不调用 adb（PATH 上放 fake adb 验证 log 不存在）、主机
  PASS+stock 路径统计+guard 输出、模型/参考/golden 字节、设备 blocked（无设备/无 root/boot_id 变化）、
  单窗成功（1 次 runner、5 次 push、1 次 rm、pull、证据文件、远端清理）、数值不匹配→FROZEN、
  runner 非零→FROZEN、缺 `RUNNER_RC`→FROZEN（均只尝试 1 次）、重复 evidence 目录拒绝。
- 测试 stderr 中可见既有 `tools/xmnpu_kgraph_bundle.py:298` 的 `ResourceWarning`（未使用 `with` 的 open）；
  本次未修改该既有文件，不影响结果。新增工具与测试中的 open 已全部使用 `with`。

### 3.1 主机产物尺寸与 sha256（相对 `artifacts/xmnpu/dev_verify_gemm_conv/`）

| 文件 | 字节 | sha256 |
|---|---:|---|
| `model/gemm_m4k64n32.onnx` | 8345 | `283ebaced81dd3e154ad3a4947204215661d834fde528c148e2d1f1b550ac01a` |
| `bundle/plan.xkg` | 1076 | `3f20399e1e016ecdc6643c3ea07cc4859b2a373f51ce3e99710b0669eb40c5a4` |
| `bundle/elfs/convSplitHW.elf` | 5168 | `1c11d990910eac79e1b238e7aef3fb4d125feeeb8cb9bcee6782200fafe3a5e8` |
| `bundle/consts/v_y__w.bin` | 8192 | `9a9009e0c2d282a597c631a8007990a93c301f60f2f639574ceafadac37dc750` |
| `bundle/manifest.json` | 4557 | `0a9bcd2916e807ab04a5b787f1be3985c68475842f4be0586da9c8a0d3dcebc2` |
| `bundle/preflight.json` | 6931 | `fc2950a0ddac8e6a5d7a9d731b40a95bf24802c367c0f55e7605359f785d64ad` |
| `inputs/a.bin` | 4608 | `7c2d81ff5de8d2a9af5fbfb2d1b6eab6013b637f1f59036ddf13ddb51c8c3d2a` |
| `inputs/a.payload.f16.bin` | 512 | `cc307eea5de496fea038d2404f08fb35a59d525ffaa2d509ff9a853530842e1f` |
| `golden/y.expected.f16.bin` | 256 | `62419a53a09ae9291ecf8b965354ae81d1d19a3b30194cb62fc244c7d00ae806` |
| `golden/y_ref_logical.f32.npy` | 640 | `0c1b47a48bee01f939f31d81b2be91c0a4012e1830d4c102845d3ae4f98108b9` |
| `golden/y_ref_f16op.f32.npy` | 640 | `f3ea762b4074d2a8f6ca5f9828584d0066bc9f27f425b12b8ebe4f3b35b3cbf2` |
| `golden/golden.json` | 2538 | `0d6d6062e389b6f6957ac3a99fab98c3bf9b5416b6fbd9f7a0d640e3a6b05a1d` |
| `guard/guard_plan.txt` | — | `9340203904d58bb903289fe91a3a12af1b3647c2269dfce9f456374a3b6bc279` |
| `guard/guard_elf.txt` | — | `7d46653d005c6bab17cae6e133d8576c605dfcd64fc1c5fda787551b7158d71a` |
| `guard/guard_host.txt` | — | `08419c128ee25b2c27b794f05b6aa07907cde8eed5abaef5ca17bb1880c09e3a` |
| `host_summary.json` | 16881 | `616d21d50d93b4cedfac97a985d49e2b9aa837069b8fd56f47cc251c0884926d` |

golden 统计：`golden.ok=true`；`cross_check_np_matmul_fp64_max_abs=0.0`；
f32 vs f16-operand 参考 `max_abs=0.0007915496826171875`；`expected.max_abs=3.421875`；
`expected.max_abs_f32_to_f16_round=0.00047910213470458984`。

## 4. 真机单窗（仅一次执行）

### 4.1 上机前只读健康检查（21:13:48）

```text
adb devices
List of devices attached
192.168.233.158:5555	device

adb -s 192.168.233.158:5555 shell \
  'cat /proc/sys/kernel/random/boot_id; cat /proc/uptime; su -c id'
26dedf3e-08ea-45fa-84f7-a615a0c1101a
926604.74 6680294.63
uid=0(root) gid=0(root) ... context=u:r:ksu:s0
```

在线、boot_id 符合预期、`su -c id` 为 root（uid=0）、uptime 单调；预先只读确认 `.devlock` 与
`/data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run` 存在（未修改、未重启设备）。

### 4.2 执行的精确命令与协议

窗口时间戳由脚本生成（21:14:06）：
`tag=dev_verify_gemm_conv_20261228_211406`；
远端目录 `remote=/data/local/tmp/fsr4_npu/xmnpu/dev_verify_gemm_conv_20261228_211406`
（脚本用正则限定必须在 `/data/local/tmp/fsr4_npu/xmnpu/dev_verify_gemm_conv_<YYYYMMDD_HHMMSS>` 下）。

外层命令（本次实际执行 1 次；外层另加 `timeout 180` 保护）：

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目/.worktrees/ds_dev_verify_gemm_conv"
timeout 180 "/vol1/1000/DeepSeek 工作区/小米Pad项目/tools/mlvenv/bin/python" \
  tools/xmnpu_dev_verify_gemm_conv.py --run-device --confirm-window
```

脚本内部对每条 adb 命令显式指定 `-s 192.168.233.158:5555`，并设置 adb 子进程超时（默认 30 s；runner
执行 90 s）。实际 adb 级命令序列（见 `result.json` 与 `push.txt`/`runner.txt`/`pull.txt`/`cleanup.txt`）：

```bash
# 健康（前后各一次）
adb -s 192.168.233.158:5555 devices
adb -s 192.168.233.158:5555 shell 'cat /proc/sys/kernel/random/boot_id'
adb -s 192.168.233.158:5555 shell 'su -c id'

# 专用远端目录（只写此目录；不进入系统分区）
adb -s 192.168.233.158:5555 shell \
  'if [ -e /data/local/tmp/fsr4_npu/xmnpu/dev_verify_gemm_conv_20261228_211406 ]; then echo EXISTS; else mkdir -p /data/local/tmp/fsr4_npu/xmnpu/dev_verify_gemm_conv_20261228_211406 && echo CREATED; fi'
adb -s 192.168.233.158:5555 push <OUT>/bundle/plan.xkg        /data/local/tmp/fsr4_npu/xmnpu/dev_verify_gemm_conv_20261228_211406/plan.xkg
adb -s 192.168.233.158:5555 push <OUT>/bundle/elfs/convSplitHW.elf /data/local/tmp/fsr4_npu/xmnpu/dev_verify_gemm_conv_20261228_211406/convSplitHW.elf
adb -s 192.168.233.158:5555 push <OUT>/inputs/a.bin           /data/local/tmp/fsr4_npu/xmnpu/dev_verify_gemm_conv_20261228_211406/a.bin
adb -s 192.168.233.158:5555 push <OUT>/bundle/consts/v_y__w.bin /data/local/tmp/fsr4_npu/xmnpu/dev_verify_gemm_conv_20261228_211406/v_y__w.bin
adb -s 192.168.233.158:5555 push <EV>/stage/run.sh            /data/local/tmp/fsr4_npu/xmnpu/dev_verify_gemm_conv_20261228_211406/run.sh

# 单次 runner 执行（在 .devlock 上持锁；见 run.sh）
adb -s 192.168.233.158:5555 shell \
  'su -c "sh /data/local/tmp/fsr4_npu/xmnpu/dev_verify_gemm_conv_20261228_211406/run.sh"'

# 拉回输出
adb -s 192.168.233.158:5555 pull /data/local/tmp/fsr4_npu/xmnpu/dev_verify_gemm_conv_20261228_211406/y.bin <EV>/y.bin

# 无条件清理（成功/失败/blocked 后都会执行）
adb -s 192.168.233.158:5555 shell 'rm -rf /data/local/tmp/fsr4_npu/xmnpu/dev_verify_gemm_conv_20261228_211406'
```

设备端 `run.sh` 全文（`stage/run.sh`，608 B）：

```sh
#!/system/bin/sh
# generated by tools/xmnpu_dev_verify_gemm_conv.py -- single window
exec 0< /data/local/tmp/fsr4_npu/.devlock || exit 91
i=0
while ! flock -n -x 0; do
  i=$((i + 1))
  if [ "$i" -ge 30 ]; then
    echo DEVLOCK_BUSY_30S
    exit 92
  fi
  sleep 1
done
echo LOCK_ACQUIRED
cd /data/local/tmp/fsr4_npu/xmnpu/dev_verify_gemm_conv_20261228_211406 || exit 93
export LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64
timeout 30 ../xmnpu_kgraph_run --plan plan.xkg --elf-dir . \
  --in-file in_a:a.bin --in-file v_y__w:v_y__w.bin --out-file v_y:y.bin
rc=$?
echo RUNNER_RC=$rc
exit $rc
```

- 持锁/超时：`.devlock`（`/data/local/tmp/fsr4_npu/.devlock`）上的 `flock -n -x 0`，最多等待 30 次 ×1 s
  （约 30 s，超时输出 `DEVLOCK_BUSY_30S` 并以 92 退出）；runner 自身 `timeout 30`；adb 命令/执行有超时；
  外层再包 `timeout 180`。
- 本窗口**单次执行、不重试**：日志中 runner 仅调用 1 次；`push` 5 个文件；`rm -rf` 1 次。
- 未修改系统分区/属性、未重启；未新增/未运行任意未经验证的新 ISA 模式或未知描述符（沿用既有语料豁免的
  stock ELF，guard 的 31 项 waived 均为基线语料既有 policy findings，见 §2.1）；只写入上述专用目录
  （`.devlock` 仅按既有协议打开并加 flock，不重写其内容）。

### 4.3 执行结果（boot_id 前后一致、runner 成功、清理完成）

| 项 | 值 |
|---|---|
| 窗口 tag | `dev_verify_gemm_conv_20261228_211406` |
| 远端目录 | `/data/local/tmp/fsr4_npu/xmnpu/dev_verify_gemm_conv_20261228_211406` |
| 健康（前） | online=true, boot_id=`26dedf3e-08ea-45fa-84f7-a615a0c1101a`, uptime_s=926622.79, `uid=0(root)`；problems=[] |
| 健康（后） | online=true, boot_id=`26dedf3e-08ea-45fa-84f7-a615a0c1101a`, uptime_s=926623.20, `uid=0(root)`；problems=[]；transition=[] |
| runner | `adb_rc=0`, `RUNNER_RC=0`, `LOCK_ACQUIRED` 出现, elapsed_s=0.104（含 adb/su 启动） |
| 设备内计时（runner 日志） | `midaGraphInstantiate ... (0.292 ms)`；`graph-launch nodes=1 iters=1 avg=1.000 ms`；`LaunchGraphAsync=0 StreamSync=0 DeviceSync=0` |
| 单窗整体 wall | 约 1.88 s（含主机重建、健康检查、push/pull、执行与清理；主机单独 1.31 s） |
| 清理 | `rm -rf` exit 0；随后只读检查 `ls -d /data/local/tmp/fsr4_npu/xmnpu/dev_verify_gemm_conv_*` 无匹配（`REMOTE_GLOB_RC=1`），`.devlock` 仍存在，boot_id 不变（`26dedf3e-...`），uptime=926660.79，root 正常 |
| 结果码 | PASS（exit 0），`frozen=false`, `blocked=false`, `failed_at=null` |

runner 输出节选（全文在 `runner.txt`）：

```text
LOCK_ACQUIRED
alloc in_a req=4608 alloc=8192 va=0x1000 init=1
alloc v_y__w req=8192 alloc=8192 va=0x3000 init=1
alloc v_y req=4352 alloc=8192 va=0x5000 init=2
plan: plan.xkg nodes=1 edges=0 bufs=3
elf file: ./convSplitHW.elf size=5168 magic=7f 45 4c 46
midaModuleLoadData -> 0
midaModuleGetFunction(./convSplitHW.elf:convSplitHW) -> 0
node n0_v_y kernel=convSplitHW args=20 dispatch=1,1,1 block=32,1,1 shared=131072
...
LaunchGraphAsync=0 StreamSync=0 DeviceSync=0 (1.000 ms)
graph-launch nodes=1 iters=1 avg=1.000 ms
buf in_a   va=0x1000 size=4608 fnv64=36e75a49fa0dd114 changed_vs_0x55=4608
buf v_y__w va=0x3000 size=8192 fnv64=16f58585c022bba3 changed_vs_0x55=8184
buf v_y    va=0x5000 size=4352 fnv64=76f70ac3d514921d changed_vs_0x55=256
wrote y.bin <- buf v_y (4352 bytes)
RUNNER_RC=0
```

返回 `y.bin` 4352 B（buffer 全量），前 256 B 为输出 payload：
`output.fnv64`（设备端）`76f70ac3d514921d`；本地 `y_payload.f16.bin` sha256
`3564e01571dadf1d9bee6b97f8bedaf1046347d2b5b3b488cafe4115f5ca25d6`，与 golden
`62419a53a09ae9291ecf8b965354ae81d1d19a3b30194cb62fc244c7d00ae806` 不同（非逐位一致，见 §5）。
本地拉回输出 mida 值未二次运行，完全使用 `pull` 回的同一份 `y.bin`。

## 5. 输出与 golden 对比

`compare.json` 记录（`atol=rtol=2e-2`，判据 `max_abs <= atol + rtol*max|ref|`，对 f32-logical 与
f16-operand 两份参考都检查）：

| 对比对象 | max_abs | mean_abs | limit | 结论 |
|---|---:|---:|---:|---|
| 设备 f16 输出 vs f32-logical 参考 | 0.0008828639984130859 | 0.00026320373899579863 | 0.08844048500061036 | PASS |
| 设备 f16 输出 vs f16-operand 参考（f32 未舍入） | 0.0005035400390625 | 0.0001134123758674832 | 0.08844757080078125 | PASS |

- 有限性：`finite=true`；输出范围与期望一致，`got_max_abs=expected_max_abs=3.421875`；尺寸 4352 B（payload
  256 B）正确。
- 与 `expected_y.f16.bin`（由 f32-logical 参考舍入到 f16）逐元素：64/128 位精确；`<=1 ULP` 103/128；
  `<=2 ULP` 112/128；`>2 ULP` 16/128（`>4 ULP` 12/128），最大 541 ULP 出现在 (3,11)：
  got=`0.00040364265`，expected(f32-logical→f16)=`0.0002746582`，abs diff=`0.00012898445`。
  该处 f16-operand 参考为 `0.00040369318`，舍入 f16 后正是 got；即高 ULP 来自 **f32 模型输入与运行时
  f16 操作数的舍入差异**，集中在绝对值很小的元素，而不是 kernel 数值异常。
- 换用运行时语义对应的 **f16-operand 参考**（先 f16 舍入操作数，再参考相乘，结果舍入 f16）后：
  **127/128 逐位一致，最大 1 ULP**；唯一非逐位元素 (0,31) 为 got=`-0.6924` vs 舍入参考=`-0.693`
  （abs diff `0.00048828125`，1 ULP）。这与硬件/降级使用 f16 操作数的语义一致，满足浮点 ≤1–2 ULP 的口径。
- 说明：`compare.json` 的 `ulp_vs_expected_f16` 以 f32-logical golden 为基准，因此会出现 541 ULP 的表观
  最大值；本笔记同时列出两种口径，避免把输入量化差异误读为 kernel 误差。**§5 数值 gate 本身仍只声明
  atol/rtol 通过，不把它等同于 ULP 验收**；若后续要把 ULP 作为正式门限，建议按运行时 f16 操作数语义生成
  主 golden（超出本次范围，未修改既有测试/编译器）。

## 6. 证据路径与 sha256

证据根：`artifacts/xmnpu/dev_verify_gemm_conv/evidence_dev_verify_gemm_conv_20261228_211406/`（均不提交）。
`sha256sums.txt`（sha256=`6e0c0b5b5b3e7b1fb8647dfb37214d4b40d73e037620349e8313a440cc407acf`）覆盖 24 个文件，
`stage/` 下复制的 plan/ELF/输入/常量与主机 `bundle/`、`inputs/` 字节一致（已 `cmp` 校验）；证据内的
`host_summary.json`、`manifest.json`、`preflight.json`、`golden.json`、`guard_*.txt` 与主机对应文件 sha256 一致。

| 证据文件 | sha256 |
|---|---|
| `result.json` | `cbf7527c61ffe588bed823bc6aeccfcfa67bfe0bd3a0129990867f1248e2546b` |
| `compare.json` | `f620cc2353cdf395339c3fc44f1575578400598ed7d0a52037b482c8b0843d58` |
| `runner.txt` | `77dd994568751f4f7df4821e71fdd50f6523b802267f0730c24fb40730717705` |
| `stage/run.sh` | `96fbc620f8ced85f670ccfd5934e21d5e5b174b93f6c4e3ac91e10897719f1ae` |
| `y.bin` | `3bb2c01457ed00c4709f2afa78ec08c6639d633a6ee15cb70552d6447a08df51` |
| `y_payload.f16.bin` | `3564e01571dadf1d9bee6b97f8bedaf1046347d2b5b3b488cafe4115f5ca25d6` |
| `expected_y.f16.bin` | `62419a53a09ae9291ecf8b965354ae81d1d19a3b30194cb62fc244c7d00ae806` |
| `health_before.json` | `ea0a2c52263b1eecba6d05f5461a1ebb4447897424918c2948df927441446dba` |
| `health_after.json` | `8f841e7c2d792f27ddb5fac5c6474d7433df4d0f8e0da2bd1bb7a863a0eb376a` |
| `stage/plan.xkg` | `3f20399e1e016ecdc6643c3ea07cc4859b2a373f51ce3e99710b0669eb40c5a4` |
| `stage/convSplitHW.elf` | `1c11d990910eac79e1b238e7aef3fb4d125feeeb8cb9bcee6782200fafe3a5e8` |
| `stage/a.bin` | `7c2d81ff5de8d2a9af5fbfb2d1b6eab6013b637f1f59036ddf13ddb51c8c3d2a` |
| `stage/v_y__w.bin` | `9a9009e0c2d282a597c631a8007990a93c301f60f2f639574ceafadac37dc750` |
| `cleanup.txt` | `cc4a08be22e6cc00fbe3f803cab47181b0f13968429c3889b7d092100d616950` |
| `pull.txt` | `cc1efb84ea76c65368db1fa9fb13418b7606cc5533831588bbcb5aac0aae1351` |

（`push.txt`、`mkdir.txt`、`runner.txt`、`result.json` 等其余哈希见 `sha256sums.txt` 本身及 `sha256sums.txt`
中的清单；`host_summary.json` 等主机文件哈希见 §3.1。）

## 7. 限制、风险与后续

1. **仅单窗本地证据**：只覆盖 `M=4,K=64,N=32` 静态 f16 MatMul→1 节点 stock conv（`convSplitHW.elf`，
   固定 ELF sha `1c11d990...`），且只执行一次；不能推断其它 M/K/N、单节点 padding/边界 shape、多节点图、
   量化/other dtype、convgen 分块路径或全模型（如 P4 模型库 15 模型）通过。
2. **非性能验收**：单次 runner 的 `1.000 ms`/instantiate `0.292 ms`/wall `1.88 s` 含启动与 adb 开销，
   未做多次统计、预热或基准，不能作为性能达标证据。
3. **数值口径**：§5 判据为 `atol=rtol=2e-2` 的绝对/相对混合 gate；与运行时 f16 操作数语义一致的参考
   比较达到 127/128 逐位、max 1 ULP，但相对 f32-logical golden 存在 16/128 >2 ULP（最大 541 ULP，
   小绝对值元素，由输入 f16 量化导致）。不宣称“对所有参考均 ≤2 ULP”。
4. **Host 生成与编译状态**：主仓夹具通过只读绝对路径引用；若夹具路径变化或缺失，主机/测试会失败或按夹具
   依赖 Skip（测试不会要求设备）。`xmnpu_kgraph_bundle.py:298` 的 ResourceWarning 未修改（既有文件）。
5. **未触发/未验证路径**：未触发 `convgen` 分块（`conv_convgen=0`）、row-split（`conv_row_split=0`）、
   `gemm_fused_conv=0` 情形；未验证量化/多输出/`V`/其它 ELF；本次未修改任何生产编译器、guard、SDK、
   AGENTS 或既有脚本。
6. **清理与设备状态**：远端专用目录已删除；`.devlock` 保留供后续串行使用；设备未重启、boot_id 前后一致、
   root 仍可用（`su -c id` uid=0）；未写系统分区/属性。若后续继续真机任务，仍须重新做只读健康检查并
   串行持锁，不得复用本次结果替代新的单窗证据。
7. 后续建议（不属本次交付）：在 Q21 §10 其它优先级形状上逐个建独立单窗（各自新时间戳/证据），并把
   f16-operand 参考作为默认 ULP 主参考；将本次 host/device 证据路径纳入 P4 验证报告，但不要把本单窗
   当作全模型门禁。
