# int8 最小设备探针计划与离线证据（task-109，2026-12-22 20:18）

> **2026-12-22 20:54 更新：lead 批准窗口已执行完毕，三探针全部 PASS**（每探针单次、
> 无重试；详见 §5 真机记录）。kc-guard2 task-111 审计已通过（`notes/xmnpu-int8-device-probe-audit.md`、
> `notes/xmnpu-guard.md` §9.43）；审计低危建议已加固 `device_run`：运行前校验
> `RUNNER` sha256 == manifest `runner.sha256`（`6cccfb7a…`）、执行前 `rm -f rem/out.bin`、
> 启动前校验 boot_id == lead 指定 `26dedf3e-…`。第一次 shuffle 运行因探针比较 bug
> （padded buffer 对 truncated golden）误报失败，按 lead 指示未重跑，离线复核确认
> kernel 逻辑输出 bitwise == golden 后判 PASS（§5.1）。

## 1. 探针清单（manifest 固定）

- `artifacts/xmnpu/int8/device_probes/manifest.json`：plan/ELF/inputs/golden 的 sha256 与
  字节数；`run_probe.py` 可从代码重建全部内容并校验（不可重建即失败）。
- ELF 全部为既有/已登记：`dense_cvt.elf`（guard baseline 白名单）、动态
  `elem_dd080073.elf`（KE.build_elf_bytes 逐字节 provenance 政策）、
  `int8_quant_dd.elf`（task-105 / guard §9.42 SHA pin）。
- **无新内核、无 GC/lowering 改动**；仅新增探针脚本/清单与 `tools/test_xmnpu_int8_device.py`
  的两个测试。

| 探针 | 内容 | plan sha256 / bytes | nodes / blocks | 本地模拟 |
|---|---|---|---|---|
| `quant_dd_mobile` | `int8_quant_dd.elf` 单层（mobile v_input_quantized，u8 输出 padded） | `59ba17613d49a9628d71826ac2e956526d9efa71bddf6efbae6e7826adaff370` / 421 B | 1 / 294 | 0/150,528 vs golden |
| `quant_dd_shuffle` | `int8_quant_dd.elf` 单层（shuffle v_409_quantized） | `c4c83c7e8c2f02a06b5a32d03ea6b540b63485160712d9a742e54e01e73c6999` / 419 B | 1 / 178 | 0/90,944 vs golden |
| `qadd_v339` | QAdd v_339 单层整流水线：dense_u8_f32 ×2 → elem_affine(2 项倒数) → quant_dd | `ba213683594ad9b8f8245709f0b06a9e76113aa9da72b3ae70d17fd6d8019f76` / 1,447 B | 4 / 147 | 0/75,264 vs golden；65536 全对穷举 0 |

### 各探针资源

- `quant_dd_mobile`：inputs `x_in` 602,112 B + `zp_b` 602,112 B；golden `y_pad` 150,528 B；
  ELF `int8_quant_dd.elf` 3,776 B sha `35ad9ba5…`；`scale=0.018658448`、`zp=114`。
- `quant_dd_shuffle`：inputs 364,544×2；golden 91,136 B；同 ELF；`scale=0.023883617`、`zp=0`。
- `qadd_v339`：inputs `a_u8`/`b_u8`/`zero_u8` 各 75,264 B + `zp_b` 301,056 B；
  golden `y_out` 75,264 B sha `ca24b00c…`；ELFs：
  - `dense_cvt.elf` 9,200 B sha `efb5ffeb…`（waived 66 条）
  - `elem_dd080073.elf` 2,544 B sha `fe9879b7…`（kernel `ElemAffineF32Kernel_0f113ba4`，waived 11）
  - `int8_quant_dd.elf` 3,776 B sha `35ad9ba5…`（waived 11）
  - 层常量：asc=0.03971019、bsc=0.04609474、csc=0.05797069、azp=107、bzp=127、czp=125；
    `ka_bits=1025681191`、`kb_bits=1027395031`、`bias_bits=3240207867`、
    `ih_bits=1099563059`、`il_bits=3007948148`。

## 2. 离线证据（已落盘）

- `artifacts/xmnpu/int8/device_probes/probes/qadd_v339/plan.xkg` 与
  `.../elfs/elem_dd080073.elf`（固定产物）；quant_dd plan 复用
  `artifacts/xmnpu/int8/quant_dd_slice/{mobile,shuffle}/plan.xkg`。
- `artifacts/xmnpu/int8/device_probes/dryrun/*.json`：三探针 dry-run 结果
  （哈希、sim_bad=0、preflight PASS、counts、waived 列表 sha）。
- dry-run = 重建 bundle → sha 校验 → 本地模拟 0 mismatch → preflight：
  `tools/xmnpu_preflight.py <bundle>/plan.xkg --allow-waiver --elf-root <bundle>
  --template-policy --summary --json-out ...`
  - `quant_dd_mobile` / `quant_dd_shuffle`：PASS，plans=1/elfs=1，errors=0，waived=11
    （仅 `int8_quant_dd.elf` 的 stock ISA policy 项）；missing=0。
  - `qadd_v339`：PASS，plans=1/elfs=3，errors=0，waived=88（dense_cvt 66 + elem 11 +
    quant_dd 11），missing=0。
- 本地测试：`tools/test_xmnpu_int8_device.py` **14/14 PASS**（原 12 + 两个 probe 测试，
  含三探针重建哈希/ELF/输入/golden 一致、dry-run/preflight PASS、qadd 65536 穷举 0）。
- 注：`qadd_v339` 在循环的 v_339 层全 65536 pair 为 0 mismatch；f32 2 项倒数在
  v_356/v_426 的 near-half tie 有 1–2/65536 风险（见 lowering §12.3）；本轮探针
  仅验证 v_339 整层流水线，不证明全部 11 层 QAdd。

## 3. 执行命令（lead 放行后，按顺序单次；kc-guard2 建议 shuffle→mobile→qadd）

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
RP=artifacts/xmnpu/int8/device_probes/run_probe.py
tools/mlvenv/bin/python $RP --list
# 离线 dry-run（不触设备；可重复）：
tools/mlvenv/bin/python $RP --dry-run quant_dd_mobile
tools/mlvenv/bin/python $RP --dry-run quant_dd_shuffle
tools/mlvenv/bin/python $RP --dry-run qadd_v339
# 真机（每探针单次；--lead-approved-sha256 必须等于该探针 plan sha256；失败即停不重试）：
tools/mlvenv/bin/python $RP --device quant_dd_shuffle --lead-approved-sha256 c4c83c7e8c2f02a06b5a32d03ea6b540b63485160712d9a742e54e01e73c6999
tools/mlvenv/bin/python $RP --device quant_dd_mobile --lead-approved-sha256 59ba17613d49a9628d71826ac2e956526d9efa71bddf6efbae6e7826adaff370
tools/mlvenv/bin/python $RP --device qadd_v339 --lead-approved-sha256 ba213683594ad9b8f8245709f0b06a9e76113aa9da72b3ae70d17fd6d8019f76
```

设备脚本约束：dry-run/preflight PASS → health before（`uid=0`、boot_id、uptime）→
push runner + ELF + plan + inputs 到 `/data/local/tmp/fsr4_npu/xmnpu/int8probe/` →
`su -c "{ flock -x 0; cd ...; LD_LIBRARY_PATH=... timeout 20 ../xmnpu_kgraph_run --plan plan.xkg
--elf-dir .. --in-file ... --out-file ...; } 0< /data/local/tmp/fsr4_npu/.devlock"` 单次 →
pull 输出逐字节对比 golden → health after（boot_id 不变、uptime 单调、uid=0）。
不重试；任何 rc/输出/健康异常即停并保留证据。

## 4. 本地证据路径与 runner

- runner：`tools/npu/out/xmnpu_kgraph_run`（179,896 B，sha256 `6cccfb7a793bb131…`，
  md5 `037e7efdba5d4370c95c47759939cebf`，15:49 版本）。
- 本地 dry-run bundle：`/tmp/kc_conv2_int8/device_probes/<probe>/bundle/`；
  dry-run 证据：`/tmp/kc_conv2_int8/device_probes/<probe>/dryrun/`。
- 真机证据（尚未产生）：`/tmp/kc_conv2_int8/device_probes/evidence/<probe>_<timestamp>/`
  （含 `out.bin`、`device_run.log`、`summary.json`、`dryrun/`）。
- 已知限制：`qadd_v339` 使用 replicated zp_b（301,056 B），未用 broadcast TMA
  （未真机验证）；quant_dd 输出为 padded u8（shuffle n=90,944 → padded 91,136；mobile 150,528 恰好整除 294×512）；加装 guard `--allow-waiver` 是预期政策结果
  （不是未登记 ELF）。真机证据见 §5。

## 5. 真机执行记录（2026-12-22 20:45 起，lead 批准窗口）

### 5.1 `quant_dd_shuffle`（一次执行；首轮脚本比较 bug，离线复核后判 PASS，未重跑）

- 批准 SHA：`c4c83c7e…`；runner sha `6cccfb7a…` == manifest；执行前 dry-run/preflight PASS（waived=11）。
- 健康：before/after `uid=0`、boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a` 不变、uptime
  406506.07 → 406506.49（+0.42s）。
- device rc=0，无 timeout/fault；instantiate **0.254 ms**；Launch/StreamSync/DeviceSync
  **1.293 ms**；脚本 wall 0.101s。
- 输出：out.bin **91,136 B**（n=90,944 + 192 pad），golden 90,944 B。**前 90,944 B
  bitwise == golden**（ndiff=0；`sha256(out[:n]) = 26a16286…` == golden）；尾部 192 B
  全 0x00（=zp=0）。
- 原因：探针 `device_run` 误用整段 padded 输出对截断 golden 做全长度比较，把 192 个
  pad 字节计为 ndiff → 误报 ok=false。**非内核/数值错误**。
- 证据归档：`artifacts/xmnpu/int8/device_probes/evidence/quant_dd_shuffle_20261222_204530/`
  （out.bin、device_run.log、summary.json、dryrun/、analysis.json）。
- 修复（仅探针脚本，plan/ELF/golden/manifest 哈希不变）：`_compare_output` 按 golden
  长度比较并校验 pad 尾部 == zp（quant_dd）；新增单测，`test_xmnpu_int8_device.py`
  **15/15 PASS**。
- lead 指示 **不重跑**（遵守单次）并同意离线复核：用修复后 `_compare_output` 对归档
  out.bin/golden 重算 → `trim_ndiff=0`、`pad_bytes=192`、`pad_unique=[0]`、
  `pad_ok=true`、`ok=true`；结果写入
  `evidence/quant_dd_shuffle_20261222_204530/postfix_recheck.json`，**kernel 判为 PASS**。

### 5.2 `quant_dd_mobile`（20:53:20，单次，PASS）

- 批准 SHA `59ba1761…`；runner sha `6cccfb7a…` 一致；ren 前 dry-run/preflight PASS（waived=11）。
- health before：uid=0，boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a`，uptime 406975.89；
  after：同一 boot_id，uid=0，uptime 406976.32（+0.43s）。
- device rc=0，无 timeout/fault；`midaGraphInstantiate` **0.282 ms**；
  `Launch/StreamSync/DeviceSync` **1.416 ms**；wall 0.099 s；1 node/294 blocks。
- 输出 150,528 B（无 padding）；`trim_ndiff=0`，`out_sha256 == golden_sha256 =
  51c86f9bfdd2036646ee531bbf5b9b050efddf45a72c2b8db48b16f9e57338d3`；pad=0。
- 证据：`evidence/quant_dd_mobile_20261222_205320/`（out.bin、device_run.log、summary.json、dryrun/）。

### 5.3 `qadd_v339`（20:54:05，单次，PASS；4-node 整层流水线）

- 批准 SHA `ba213683…`；runner sha 一致；dry-run/preflight PASS（waived=88=66+11+11，errors=0）；
  boot_id 校验通过。
- health before：uid=0，boot_id `26dedf3e-…`，uptime 407019.50；after 同 boot_id、uid=0，
  uptime 407020.06（+0.56s）。
- device rc=0，无 timeout/fault；`midaGraphInstantiate` **0.557 ms**；
  `Launch/StreamSync/DeviceSync` **1.337 ms**；wall 0.105 s；4 nodes（dense_cvt×2 +
  elem_affine + quant_dd）/147 blocks。
- 输出 75,264 B；`trim_ndiff=0`，`out_sha256 == golden_sha256 =
  ca24b00cc3e575ed771753eecd10a233ce9c8799ee6e46d0ac164c7aedbb75d2`；pad=0。
- 证据：`evidence/qadd_v339_20261222_205405/`（out.bin、device_run.log、summary.json、dryrun/）。

### 5.4 汇总（同一窗口，runner `6cccfb7a…`，boot_id 始终 `26dedf3e-…`）

| 探针 | plan sha（前8） | rc | instantiate | launch/StreamSync | out vs golden | 判定 |
|---|---|---|---|---|---|---|
| quant_dd_shuffle | `c4c83c7e` | 0 | 0.254 ms | 1.293 ms | 前90,944B sha `26a16286…` 0 diff；192B pad 全0=zp | **PASS**（首轮脚本误报，离线复核） |
| quant_dd_mobile | `59ba1761` | 0 | 0.282 ms | 1.416 ms | sha `51c86f9b…` 0 diff | **PASS** |
| qadd_v339 | `ba213683` | 0 | 0.557 ms | 1.337 ms | sha `ca24b00c…` 0 diff | **PASS** |

所有证据归档于 `artifacts/xmnpu/int8/device_probes/evidence/<probe>_<timestamp>/`；
命令与完整输出见 `/tmp/kc_conv2_int8/device_*.log`。本轮只执行 3 次设备运行
（每探针单次；shuffle 不重跑），无其他设备操作、未改系统分区、仅写
`/data/local/tmp/fsr4_npu/xmnpu/int8probe/` 与 `/tmp`。
