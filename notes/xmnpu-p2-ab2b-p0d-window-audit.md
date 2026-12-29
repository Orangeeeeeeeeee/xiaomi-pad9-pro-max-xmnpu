# P2-AB2b-P0D-B8（B box8）单窗前独立主机审计与运行卡（Q94）

基线 cdb404b / 分支 qwen/p2-ab2b-p0d-window-audit；主机只读离线，未触设备、未 adb/su、未改代码、未 push；仅新增本笔记。

## 结论：可有条件批准进入单窗候选（与 beam 5c5d4cc 一致），本审计无阻断

P0-D-safe 在 cdb404b 独立复核全部通过；最终单窗批准以 ds P0-A 修复落地后的复审为准。P0-D 与 P0-A 工具文件/guard 码（PLAN_AB2B_P0D_B8_* vs PLAN_AB2B_P0A_*）完全独立、P0D 不 import P0A，唯一共享文件为 tools/xmnpu_guard.py；若修复仅改 P0A 常量/plan SHA 派生则 P0D 不受影响，但修复后须复跑 P0-D 31/31 + guard 确认无回归（本审计时 ds 分支尚无修复 commit）。

## 复核数值与 SHA（独立重算，全部一致）

- ELF `probe_ProbeAb2bW4bLiteD2K2N512F32_9bda4e7d3d.elf` 2696 B，sha256 `9bda4e7d3d0dddd23f96795f0eb0af49af82275febf8e1c37f2bf7a0c43f3c40`，与 W4b-lite 逐字节相同；word[48] B 窗基址 0x8000 不变，body movi_v(2,0x8000+0x800*k) 不变（ELF 复用成立）。
- plan `tma_ab2b_p0d_b8_d2k2n512.xkg` 1117 B，sha256 `b1ac99dee0e07c891909b0a6a1599f97c54684dc89df971118714caeacec3d20`；相对 W4b-lite 仅 B TMA P3 box `512,2,1`→`512,8,1`（A/C 不变）+ marker/注释/plan 名头，plan 文本与 gen 配方逐字节一致。
- input 32768 B sha256 `ed132985…cb4f`；expected 4096 B sha256 `a3521e7e…5eba`（rows0,1）。
- 独立按 H1（acc=1.0f、T=9、K=2、两步 f32 舍入 MUL→ADD 无 FMA、k=0/1、block d 偏移 d）重算两行：与 expected 逐字节一致、sha256=a3521e7e…；exact-Fraction 交叉检查 0/1024 lane 差异（无 f32/f16 模拟分歧）。row0 首 8 lane hex `e2e95640437bb93fde516640aea4a840…`、row1 `c2d36d4085f602409a50a840aa85bd41…` 均匹配。
- 几何：A [0x0000,0x0800)、C [0x4000,0x4800)、B [0x8000,0xC000)（box8=16384 B）；dispatch=2、K=2、block=512、shared=0x20000；窗口两两不重叠；H1 最大消费 B 行 2、最大读尾 0x9800 < 0xC000（在分配与声明窗内）；rows2..7 未定义/不比较（undefined_rows=[2..7]，compare=out[0:4096]）。
- 测试 31/31 通过；guard strict PASS errors=0 waived=12（继承 W4b ELF 12 项 policy finding），--no-waiver FAIL errors=12 waived=0；旧合同不变：B8 waived=18、W4b-lite waived=12 均 PASS。

## runner 安全门清单（tools/xmnpu_p2_tma_probe_p0d_b8_run.py）

- `--run` 必须 `--confirm-window`（缺失 rc=3 拒绝、不建证据目录）；--check/--dry-run 零 adb/su（仅主机 preflight+guard）。
- 锁内远端 runner SHA pin `6cccfb7a793bb13130bb0d677662bb0c5d35f2ced6a30366e5c13cfad6713986`（179896 B），missing/mismatch fail-closed（RUNNER_RC=94/95）；脚本先 `flock -x .devlock` 再验 SHA（RC=91/92 锁前置失败）。
- boot_id 钉死 `26dedf3e-08ea-45fa-84f7-a615a0c1101a`，health_before/health_after/transition 检查重启、uptime 回退、root 丢失；timeout 30（adb 50）；attempts=1、retry=false、variant_switch=false、无重试/无变体。
- 失败 FROZEN.json（NaN/Inf/全零/row mismatch/short/timeout rc=124→oob_hang/锁/SHA/health）；finally 仅 `rm -rf` 本轮 timestamp 目录（前缀校验，mkdir 非 -p 防撞）；只写 /data/local/tmp/fsr4_npu，不触系统分区。
- 证据：result.json、runner.txt、guard_summary.txt、health_before/after.json、out.bin、sha256sums.txt、run 脚本（失败加 FROZEN.json）。

## 单窗运行卡（本次不执行；需 lead 明确批准）

- 前置（主机）：`tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_p0d_b8.py --emit`（写 gitignored artifacts）→ `…p0d_b8.py --check`（artifacts+guard strict/no-waiver）→ `…p0d_b8_run.py --check` → `…p0d_b8_run.py --dry-run`（零设备，打印计划窗）。
- 设备前置：adb devices 列出 192.168.233.158:5555；`su -c id` uid=0；boot_id=26dedf3e…；`.devlock` 空闲（无并发设备任务）；root 在位（重启即停）。
- 单窗命令：`tools/mlvenv/bin/python tools/xmnpu_p2_tma_probe_p0d_b8_run.py --run --confirm-window --timestamp 20261229_120000`（timestamp 占位，实际以执行时刻为准；默认 art-dir=worktree artifacts）。
- 预期 PASS：out.bin 16384 B、out[0:4096] sha256=a3521e7e…、classification=h1_exact、match=true、ok=true、cleanup ok、无 FROZEN.json。
- 判读：row_mismatch/garbage_or_nan/zero_row/short_output/oob_hang(rc=124)→FROZEN 即停不重试；锁/SHA/health/boot_id 失败→对应 failed_at，kernel 未跑；任何 FROZEN/hang 立即停止保留证据离线分析。
- 证据路径：artifacts/xmnpu/p2gemm_static/evidence_tma_probe_ab2b_p0d_b8_<ts>/。

## 剩留风险 / P1 / P2

- 风险（低-中）：B box8 仅扩展声明窗，H1 读至 0x9800<0xC000 在分配+声明窗内；但超 H1 行（rows2..7）的 TMA 窗/拷贝语义仍由单窗验证，未上机前不可断言。
- P1：ds P0-A 修复落地后须复跑 P0-D 31/31+guard 214/214 并复审（共享 xmnpu_guard.py）；单窗须 lead 明确批准 + 健康/boot_id/锁前置全过。
- P2：meta 假设列 19 个（含 h1 基线），设计包写"18 假设"指非基线，建议明确；V2 仍禁止排窗（C_SETUP 模式切换风险中-高，与本审计无关）。
_主机只读离线审计；未触设备/未改代码/未 push；仅新增本笔记。Q94。_