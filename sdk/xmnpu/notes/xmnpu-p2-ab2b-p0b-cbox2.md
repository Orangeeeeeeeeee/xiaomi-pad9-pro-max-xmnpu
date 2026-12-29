# P2-AB2b-P0B：C box2（TMA rows=2）plan-only 最小探针

> 状态：离线实现、测试完成；**未上机、未执行单窗**。本任务不批/不执行单窗。
> 工作树 `.worktrees/ds_ab2b_p0b`，分支 `ds/p2-ab2b-p0b-cbox2`，基线 `96e31f1`（R130）。

## 依据

- 设计 `e1859a2:notes/xmnpu-p2-ab2b-p0-design-pack.md` §P0-B：只改 plan 中 C 的 TMA 几何
  `512,1,1`→`512,2,1`（P1[1] 与 P3[1]）；复用 B8 ELF，不新 ELF；f10/window 为 ELF 立即数保持；
  marker `P2-AB2b-P0B`、合同 `tma_probe_ab2b_p0b_cbox2_f32_plan`、8 个 non-waivable 码、waiver=18。
- Q88 `505f8d7:notes/xmnpu-p2-tma-vendor-decode.md`：f10 bits3:1 为 setup 模式，库无 C box>1 静态模板
  （Q89 进行中，本任务不强依赖）。
- 复用 B8 的 ELF/input/expected（`row0` 2048B）；C window 立即数 `[0x4000,0x4800)`、f10 `0x1006` 不改。

## 实现

- `tools/xmnpu_p2_tma_probe_p0b.py`：从 B8 plan 派生，仅改 C TMA 的 `512,1,1`→`512,2,1`；
  `--emit --out-dir` 写产物/meta/SHA256SUMS，`--check --out-dir` 离线自检（不触设备）。
- 产物目录 `artifacts/xmnpu/p2gemm_static/ab2b_p0b_cbox2/`（gitignored，可确定性重现）：
  ELF 3168B sha256 `2c789098ea1b94cd174f97aa15aa2fc6bd6bbe73ae1b1461511c4b09fec50018`；
  plan 1072B sha256 `610d21f88cbad3f79978d5d6be8f1f9188e136488bdcc361e92e47069826993e`；
  input 32768B `b1e6cee6d7284a089a82b41896b34fd351e2f2af513752c9bf73343051d613b0`；
  expected(row0) 2048B `0f858de63d1e6c7cd0c4294899d6afb66ebd4ce7bfd36e3b058c5d39871173f2`。
- `tools/xmnpu_p2_tma_probe_p0b_run.py`：离线 `--check`/`--dry-run` 与单窗 `--run --confirm-window`；
  钉死 plan/ELF/input/expected/meta/SHA256SUMS；boot_id 门、`flock` 设备锁、锁内校验远端 runner SHA、
  `timeout 30`、单次不重试；失败写 `FROZEN.json` 不重试。
- `tools/xmnpu_guard.py`：新增合同 `tma_probe_ab2b_p0b_cbox2_f32_plan`、8 个 `PLAN_AB2B_P0B_*`
  non-waivable 码、marker 分支与精确 plan/字段/ELF SHA 检查；B8/M8N/W4a 旧合同/ELF/waiver/阈值不变。
- `tools/test_xmnpu_p2_tma_probe_p0b.py`：plan 精确 diff、SHA、负例、篡改、旧合同回归、runner 失败路径。

## plan 文本（仅 C TMA 两处 `1`→`2`，其它行与 B8 相同）

```
# xmnpu P2-AB2b-P0B: C box rows=2 minimal probe on the exact B8 192-word ELF (plan-only, device_verified=false)
# reuses the B8 ELF byte-for-byte; only the C TMA geometry in the plan changes 512,1,1 -> 512,2,1 (P1[1] and P3[1])
# A [0x0000,0x0800) and B [0x8000,0xC000) TMA/windows/f00 unchanged; A/C P2 tensor rows=8, launch block=512 dispatch=1
# C box bytes 512*2*4=0x1000 -> inferred [0x4000,0x5000); ELF C window immediate stays [0x4000,0x4800) and C f10 stays 0x1006 (ELF unchanged)
# contract compare C row0 2048 B exact; rows1..7 expected zero/unwritten (outside contract compare range, recorded as probe evidence)
# device NOT RUN; single window only after lead approval; notes/xmnpu-p2-ab2b-p0b-cbox2.md
buf ab 32768 zero
subbuf a ab 0 16384
subbuf b ab 16384 16384
buf c 16384 zero
node n0 probe_ProbeAb2bB8M8K8N512F32_2c789098ea.elf ProbeAb2bB8M8K8N512F32 arg=tma:a:3:0:512,1,1:512,8,1,1:512,1,1,1 arg=tma:b:3:1:512,8,1:512,8,1,1:512,8,1,1 arg=tma:c:3:2:512,2,1:512,8,1,1:512,2,1,1 arg=u32:0 arg=u32:0 arg=u32:0 block=512 dispatch=1 traversal=0 shared=0x20000
```

## guard/测试证据

- `xmnpu_guard.py plan --summary`：strict **PASS**，`waived=18`（`ISA_CTRL_UNVERIFIED`×2 +
  `ISA_SYNC_UNVERIFIED`×16）；`--no-waiver`：**FAIL 18**、无 P0-B 结构码；篡改 ELF/plan、改 A/B/C
  几何、buffer/subbuf、launch、marker 均以 `PLAN_AB2B_P0B_*` 拒绝。
- 新测试 `38 tests OK`；旧合同回归 B8 17 OK、M8N 16 OK、W4a 46 OK、W2 18 OK、W3 30 OK、A 17 OK。
  `test_xmnpu_guard.py`/registry 在 worktree 因 gitignored 基线 ELF 夹具缺失而失败（`ELF file not
  found`/`GUARD_IO_ERROR`），非本改动；主仓夹具齐全时需复核。
- `--check`：`TMA PROBE-AB2b-P0B RUN PRECHECK: PASS`；`--dry-run` rc0，不执行 adb/su、不写 evidence。

## 单窗命令与前置（待 lead 批准，本任务不执行）

1. 派生并自检：`tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_p0b.py --emit --out-dir
   artifacts/xmnpu/p2gemm_static/ab2b_p0b_cbox2`；`--check --out-dir ...`；runner `--check`/`--dry-run`。
2. 前置：设备健康、root、`boot_id=26dedf3e-08ea-45fa-84f7-a615a0c1101a`、无并发设备任务；
   远端 runner `/data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run` sha256
   `6cccfb7a793bb13130bb0d677662bb0c5d35f2ced6a30366e5c13cfad6713986`。
3. 单窗（仅在批准后）：`tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_p0b_run.py --run
   --confirm-window`；脚本内部 `flock .devlock`、锁内 runner SHA 门、`timeout 30`、仅一次、失败冻结不重试。

## 风险/未决

- C_SETUP/f10/C window（0x800 实际可用）均未改；plan 推断 C box 为 0x1000，超出声明 window，
  故 `row0 exact + rows1..7 zero` 只说明“plan-only 未改变 C_SETUP 行为”，**不等同 C box2 成功**；
  rows1..7 非零或越界写则冻结并离线分析（可能是 box2/越界证据）；不得盲改 C_SETUP/f10。
- Q88 的 f10 setup 模式与“库无 C box>1 静态模板”限制仍在；Q89 完成后复核。产物 gitignored，
  上机前用 `--emit` 重现并比对 SHA；本任务不 push、不改 main。
