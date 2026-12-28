# P4 Route A stock GEMM flatten/batch 真机验证工具单窗前安全审计（Q69）

2026-12-29 | 分支 `qwen/p2-gemm-flatten-batch-safety-audit`（基线 `e7e0cb9`）| 状态：**主机侧只读离线审计；未触设备、未改代码、未 push；待 lead 批准**。

## 1. 结论：可批准（有条件）

`tools/xmnpu_dev_verify_gemm_flatten_batch.py`（1795 行）全程 fail-closed，协议与 OC 工具（`xmnpu_dev_verify_gemm_oc.py`）完全一致，两个单窗（batch 先、flatten 后）可批准；须满足 §5/§6 条件。**无 P0/P1 发现**；4 项 P2 观察（§3，均不阻塞）。

## 2. 安全要点核对（全部通过）

- **执行路径**：默认 host 模式绝不调 adb（`build_host` 无 adb；测试 `test_cli_host_only_default_never_touches_adb` 实测 fake-adb 日志为空）；`--run-device` 缺 `--confirm-window` → exit 3，在 `make_spec`/建目录/adb 之前早退（测试实测 out-dir 未建、日志空）。
- **目录唯一性/防覆盖**：timestamp 须 `^\d{8}_\d{6}$`；remote 目录须过 `REMOTE_DIR_RE`（拒 `/system/x`、`../evil`、错误前缀、坏时间戳）；证据目录 `evidence_<tag>` 已存在即拒绝重写；remote mkdir 返回 EXISTS 即失败（不删非本次创建的目录）。
- **.devlock 协议**：与 OC 工具一致——`exec 0< /data/local/tmp/fsr4_npu/.devlock || exit 91`、`flock -n -x 0`（toybox 仅 fd 参数）有界 30s（sleep 1 循环，超时 exit 92）；锁内复核 runner sha256（缺失 exit 94/不符 exit 95/通过 `RUNNER_SHA_VERIFIED=1`，pin `6cccfb7a…3986`）；sha 检查与 runner 执行均在锁内（fd 0 全程持有），无未锁执行/锁内竞态。
- **设备安全**：`timeout 30` 包裹 runner；仅传 `--plan/--elf-dir/--in-file/--out-file`，不传 `--iters/--timing`（runner 默认 iters=1）；只写 `/data/local/tmp/fsr4_npu/xmnpu/dev_verify_gemm_{batch,flatten}_<ts>`（正则校验）与主机证据目录；无系统分区/属性/SELinux/重启/setprop/remount（全文扫描确认）；前置健康（adb 在线/`su -c id` uid=0/boot_id `26dedf3e…`/uptime）不通过 → BLOCKED 且不写设备（测试实测无 push/mkdir/rm/su）；后置 boot_id/uptime/root 迁移检查，迁移即 FROZEN；单次执行无重试（timeout 模式实测 `su -c` 仅 1 次）；失败 FROZEN/不可用 BLOCKED；`finally` 无条件 `rm -rf` 本次 remote 目录（cleanup_needed 仅 mkdir 成功后置位；测试实测 cleanup.txt + 目录已删）。
- **数据正确性**：尺寸/偏移核对——flatten C32 输入 1024B（NHWC [1,4,4,32]）/输出 256B [1,128]；C64 输入 2048B；batch 输入 1024B [2,4,64]（Q66 预审 2048B 系笔误，dev-verify 笔记已更正）/输出 2048B [2,4,128]。`evaluate_output` 按形状取前 payload 字节：batch 末级 copy2d `dst_off=bi*m*n`（0/1024B）证明逻辑输出在 4096B buffer 前 2048B 连续，取前缀安全；flatten slice copy2d `dst_off=0` 取前 256B，不会漏报/误报。f32 参考与 f16 操作数参考须同时通过（保守），ULP 仅诊断；size_ok/finite/NaN/短缓冲负例均实测。
- **bundle/guard 预检 fail-closed**：geometry guard 接受 `(4,19,C,128,4,4,0)`/`(4,16,64,128,1,1,0)`（OW=16），拒绝未填充 `(4,4,…)`/`(4,1,…)`（测试 `test_guard_rejects_unpadded_geometry`）；bundle 校验 manifest ok/issues=[]、plan sha、输入/输出 dtype/shape/payload/buffer、const sha、2 ELF pin sha（`1c11d990…`/`0721c025…`）；host.ok/stock_path.ok 非 PASS 拒绝设备窗（实测）。
- **证据可审计**：result.json/FROZEN/BLOCKED/health_before/health_after/compare/cleanup/runner.txt/push.txt/mkdir.txt + `_write_sha256sums(ev_dir)`；staged 文件记录 bytes+sha256；足够事后审计。

## 3. P2 观察（不阻塞）

1. `device_health` 不校验设备型号/build（`ro.product.model=M367FC`/fingerprint）——继承共享 DV 模块（与 OC 工具及既有探针一致），身份由 adb serial + boot_id pin；建议后续探针修订加入型号校验。
2. dev-verify 笔记第 40 行记 "Helper 8 / Host 10 / Device 18"，实际 8/9/19（总数 36 正确）——文档小瑕疵。
3. `RUNNER_BYTES=179896` 仅记录于 host summary，设备侧只校验 sha256（sha256 为更强 pin，与 OC 工具一致）——仅信息项。
4. timestamp 复用致 mkdir EXISTS → FROZEN 且不清理旧目录（设计如此，不删非本次创建）；秒级 timestamp + lead 管控使碰撞概率极低。

## 4. 测试证据（主机，`tools/mlvenv/bin/python`）

- `tools/test_xmnpu_dev_verify_gemm_flatten_batch.py` **36/36 PASS**（9.7s，fake adb，TMPDIR 设工作区临时目录、跑毕清理）：覆盖默认 host 不触 adb、无 confirm 拒绝、sha 缺失/不符/未验证、runner rc、wrong output、NaN/短缓冲、锁未获取、timeout 单次执行、health blocked（离线/无 root/错 boot_id）、boot_id 迁移 FROZEN、证据目录拒重写、坏 timestamp、host 非 PASS 拒绝、cleanup。
- 审计环境：worktree 缺 gitignored `tools/mlvenv`/`artifacts`，临时只读 symlink 到主仓（夹具经 `resolve_fixtures` 自动回退主仓），审计后删除；`git status` 干净。

## 5. 两次单窗的批准条件与顺序建议

- **顺序**：batch 先（W=16 对齐、KW=1，最接近已验证 rank-2，smem 8%/批），flatten 后（新风险 W=19 非对齐读 + KW=4 全窗，smem 27%）；batch PASS 而 flatten 失败 → FROZEN 离线分析、不重试。**不请求单窗双执行**。
- flatten 以 C=32 为主形（C=64 smem 54% 可选，仅 lead 明确要求时）。
- 每窗独立：`--shape <batch|flatten> --run-device --confirm-window --timestamp <lead 指定>`。

## 6. 必须由 lead 在窗前确认项

1. 设备健康与 root 已恢复（`su -c id` uid=0）、boot_id 仍 `26dedf3e-08ea-45fa-84f7-a615a0c1101a`（上次窗后无重启）；
2. runner pin `6cccfb7a…3986`/179896B 仍当前（设备侧 `/data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run`）；
3. timestamp 由 lead 指定且同 tag 证据目录不存在；
4. 窗口期间无其他设备任务（flock 仅兜底，lead 须保证串行）；
5. 证据 out-dir（默认 `artifacts/xmnpu/dev_verify_gemm_flatten_batch/<tag>/`，gitignored）可写且未占用。

## 7. 残余风险

- W=19/KW=4 真机正确性未证明（主机 interpret 仅证数值/布局）；batch 逐批子缓冲别名主机已覆盖、设备布局静态，风险低-中；timeout 30 + FROZEN + 单次执行为底线。
- Guard waived（plan=42/elf_conv=31/elf_demo=11）与 OC 工具已知 waiver 一致，显式 guard 仍 PASS。
- 本审计不外推 Gate M2/通用 GEMM 完成；设备数值以两次单窗为准。