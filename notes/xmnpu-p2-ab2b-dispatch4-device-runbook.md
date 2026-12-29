# P2-AB2b 探针1（C box1 + dispatch=4）设备单窗执行/证据 runbook（Q131）

> 2026-12-29；本地 Qwen 子代理；基线 42b641f。主机只读/离线：未触设备/adb/NPU、未改代码/工具/guard/plan/阈值/现有文档/SDK、未 push；仅新增本笔记。依据：dispatch4.py、guard.py、xmnpu_kgraph_run.cpp、P0-D 设备流程（p0d_b8_run.py）、Q129/Q130。

## 1. 前置检查（主机侧；任一失败即停，不触设备）
- 产物生成：`tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_dispatch4.py --emit --out-dir artifacts/xmnpu/p2gemm_static/ab2b_dispatch4`（:1593）。**默认目录 ab2b_p0b2 已含 P0-B2 产物，文件集校验将失败（:65,1478），须用专用目录**。
- 校验：同脚本 `--check` = 产物复算 + guard strict PASS（waived=12）+ --no-waiver FAIL 12（:1617-1649）；guard 独立：`tools/mlvenv/bin/python tools/xmnpu_guard.py plan --summary [--no-waiver] --elf-root <dir> <dir>/tma_ab2b_dispatch4_d2k2n512.xkg`（guard.py:16598-16622）。
- 独立 SHA 复算：ELF `9bda4e7d…`/input `ed132985…`（32768B）/expected `7dc64e4a…`（8192B）/plan `937eaa3b…`（:78-81）；rows0..1 应等于 `a3521e7e…`。
- 测试：`tools/mlvenv/bin/python tools/test_xmnpu_p2_tma_probe_dispatch4.py` = 12/12（Q130 复核）。
- 设备健康（窗前）：`adb -s 192.168.233.158:5555 devices`；`adb shell cat /proc/sys/kernel/random/boot_id` == `26dedf3e-08ea-45fa-84f7-a615a0c1101a`（SD:78-83）；`adb shell su -c id` → uid=0；`adb shell sha256sum /data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run` == `6cccfb7a…`（p0d_b8_run.py:69）；`.devlock` 可写。不重启/不改系统分区/不 remount。

## 2. push 与单窗（由 ds 子代理执行；42b641f 无 dispatch4 专用 run 脚本，工具仅 --emit/--build/--check/--dry-run/--list、无 --run（dispatch4.py:1588-1606），按 P0-D 模式 p0d_b8_run.py:260-298,506-800 建脚本或手动执行）
- push 至 `/data/local/tmp/fsr4_npu/xmnpu/p2gemm_tma_probe_ab2b_dispatch4_<YYYYMMDD_HHMMSS>/`（命名沿 P0-D 模式，:307）：ELF `probe_ProbeAb2bW4bLiteD2K2N512F32_9bda4e7d3d.elf`、plan `tma_ab2b_dispatch4_d2k2n512.xkg`、input `tma_ab2b_dispatch4_d2k2n512.input.bin`、run 脚本（:610-618）。**expected 不 push**（主机侧比较）；runner 已在设备（锁内 SHA 门）。mkdir 不得 -p（时间戳目录须唯一，:590-593）。
- 远端脚本（持锁内）：`command exec 0< /data/local/tmp/fsr4_npu/.devlock` → `flock -x 0` → `LOCK_ACQUIRED=1` → cd → runner SHA 门（94=缺失/95=不符，fail-closed）→ `export LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64`（SD:81）→ `timeout 30 ../xmnpu_kgraph_run --plan tma_ab2b_dispatch4_d2k2n512.xkg --elf-dir . --in-file ab:tma_ab2b_dispatch4_d2k2n512.input.bin --out-file c:out_tma_probe_ab2b_dispatch4.bin` → `RUNNER_RC=$rc`（runner 参数：xmnpu_kgraph_run.cpp:3321-3352,3369-3399；缓冲名 ab/c：dispatch4.py:155-158；out 名/脚本名/时间戳为交接字段，非代码固定）。
- 执行：`adb shell 'su -c "sh <remote_dir>/run_<...>.sh"'`，adb timeout 50=30+20（:621-625）；**attempts=1、无重试、无变体切换**；RUNNER_RC=91/92/93/94/95=前置失败（kernel 未跑），124=超时→oob_hang（:676-678）。

## 3. 采集与分类判读（out[0:8192] 对 expected，dispatch4.py:1682-1777）
- pull `out.bin`（应 16384B，:130）回证据目录；记录 result.json/runner.txt/guard_summary.txt/health_before.json/health_after.json/sha256sums.txt；失败另写 FROZEN.json（p0d_b8_run.py:786）。
- 判读：`dispatch_rows_ok`（rows0..3 全==H1 外推且 rows4..7 全 0x55）=**唯一 PASS**；`no_extra_rows`（rows2..3 全 0x55）=明确阴性结果（dispatch=4 行数外推被否证，非 PASS）；`rows23_mismatch`（rows2..3 已写但≠H1）=**G3 否证**，FROZEN；`sentinel_mismatch`/`rows01_mismatch`/`garbage_or_nan`/`short_output`/`oob_hang`=异常。**非 PASS 一律停止、不重试、离线分析**（rows23_mismatch 亦 FROZEN 安全默认，note:7）。

## 4. 健康复核/清理/证据
- 窗后：boot_id 不变、uptime 单调、uid=0（SD:963-1000）；清理仅 `rm -rf` 本轮时间戳目录（前缀校验，p0d_b8_run.py:762-767）；主机证据目录 `artifacts/xmnpu/p2gemm_static/evidence_tma_probe_ab2b_dispatch4_<ts>/`（:312）保留全部文件（含失败证据）；不写/上传用户数据或凭据。

## 5. 批准与风险（需 lead 派发时确认；不确定不写成已批准）
- 按 AGENTS 2026-12-29 口径：ds 子代理 AB2/AB2b 探针默认批准、无需逐次申请；探针1=plan-only 静态+单窗、在 §2 红线内→**无需用户再批准**，前提是 lead 派发时明确范围与安全门。
- **需 lead 派发时确认**：(a) C 声明窗 [0x4000,0x4800) 超 0x1800 为 KNOWN RISK（G2 未证；P0-B 仅证 n=1/0x800 超窗，不能外推，Q129 探针4）；(b) dispatch=4 行数系 [推断]（dispatch=2 公式外推）直到设备窗；(c) rows2..3 期望即 G3 假设本身（假设检验）；(d) runner SHA 不符/plan 不受支持→fail-closed 不重试。
- 本 runbook 仅主机文档，本身不需批准；设备窗执行不在本笔记范围。

## 6. 不能声称项
即使 dispatch_rows_ok 也不证：C box2、f10 语义、窗口 size 硬件上限（G2）、M8N 8 行/8 节点、生产就绪（production_ready=false，note:10）；dispatch=8/多轮禁止；单窗/单形状，不构成回归或验收。