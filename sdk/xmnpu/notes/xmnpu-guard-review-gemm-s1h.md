# P-G1-S1h 全 8 行写回探针 — guard 审查（lead，2026-12-23 18:40）

结论：**可登记为 device NOT RUN 的单窗候选**；guard strict 仅 policy-only
findings（`d4c/06`×2 + `d60/01 b5l=1 low=0`×17，errors=19，infos=1，无 hard
finding）。登记后 plan strict 应 PASS（waived=19），device 仍未运行。

## 1. 产物 / SHA

| 项 | SHA-256 | 大小 |
|---|---|---|
| ELF | `2197820fd97f47f68450099956bb79bbe4064f7579e8b56f61195235f52a9b42` | 3216 B |
| plan | `4378ad87350f29387e84dfae760317eac8504dcb8dbe0c4e87d672a3bff5047b` | 489 B |
| input | `a25dab543f73171a4241f0f341390e3b30f9546e40bc317f55ae9ad5ce572130` | 16384 B |
| expected | `37d1f4873e169cea82fb05fbad5ecd155b29ad43fc3c8f243508acc530140a46` | 16384 B |
| meta | `26869868ff748b98e7e79fa924ed0cf640b58ebddb9220884be83c3b43acdeda` | 11660 B |

产物目录：`artifacts/xmnpu/p2gemm_static/s1h/`。kernel
`ProbeGemmStaticS1hFull8RowF32`，176 词、1408 B text（11×128 B）、4 参数
`0003020304020502`。

## 2. 逐词审计

- `S1h[0:52] == S1d[0:52]`，`S1h[80:172] == S1d[52:144]`，
  `S1h[172:176] == 4×NOP`。
- `S1h[52:80]` 为 7 组、每组 4 词：
  `movi_v v8=0x10000+0x800*r`、`int_add v8=v8+v0`、
  `a20 T=8 reg=1 low=0x04108000`、`sync4 low=0x7000`，r=1..7。
- 数据体保留 S1d 的 `2×a00 T=4/T=5 + MUL/ADD`，word8 `d44` 保留，
  word47 `low=0`，A/C box 512×8；`a20` 共 8 个，位于词 50/54/…/78。
- 语义：`y[r,i]=rn(x[1,i]*x[0,0])`，`x[0,:]` 全 -1.5；rows1..7 是 row0
  的复制（不是独立 GEMM 行），用于验证 8 行 C 写回与 T=4/5 数据体推广。
- lead 独立用 numpy 重算 expected：逐字节相等，row0 SHA `6d7cef74…` 与
  S1d expected 一致，8 行全部等于 row0。

## 3. guard 结果

- 未登记时 `elf --no-waiver` / `plan`：FAIL errors=19（仅
  `ISA_CTRL_UNVERIFIED d4c/06`×2、`ISA_SYNC_UNVERIFIED d60/01`×17），
  infos=1，warnings=0，无 hard finding；未发现未知 op、越界分支/循环或
  d02/13 0xC004。ABI/info/k_arg/plan 几何由设备脚本另行 pin 与校验。
- 登记（lead，18:40）：`REVIEWED_P1_ELF_SHA256` 增加 ELF SHA；
  `BASELINE_PLAN_SHA256` 增加 plan SHA；`guard §9.58`。
- 登记后 `tools/xmnpu_p2_gemm_static_device.py --check --variant s1h`
  应 PASS（无 adb）。

## 4. 测试证据（lead 复跑，无 adb）

```text
test_xmnpu_p2_gemm_static.py          1034/1034 PASS
test_xmnpu_p2_gemm_static_device.py   73/73 OK
test_xmnpu_guard.py                   184/184 PASS
test_xmnpu_preflight.py               65/65 OK
```

## 5. 单窗判据 / 残余风险

- 只有在 lead 明确批准后才可执行；命令必须使用设备脚本
  `--run --confirm-window --variant s1h`，由脚本重新跑 guard strict、健康预检、
  flock、timeout 30、单次执行与拉取。比较全 16384 B 与 expected SHA；
  健康前后 boot_id 不变、uid=0、cleanup OK、attempts=1。
- 失败则立即把 ELF/plan 移入 `DEVICE_FAILED_*` 并冻结，不重试、不换 variant
  续跑；S1e/S1g 继续暂停。
- device-only 风险：7 组 `a20 T=8` + `sync4 low=0x7000` 的写回顺序/覆盖
  只能在真机确认；S1h 不能证明 rows1..7 独立累加正确，也不能替代完整 GEMM
  的 row addressing 验证。
- plan-SHA waiver 可掩盖未登记 ELF 的 policy findings；窗口脚本必须继续
  独立 pin ELF/plan/input/expected/meta 全 SHA。
