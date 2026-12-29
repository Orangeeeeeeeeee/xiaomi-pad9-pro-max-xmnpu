# Q100：Q98/Q99 主机静态零命中结论有界独立复核

> 任务 Q100（基线 `d939d0d`，分支 `qwen/p2-ab2b-bell-apk-review`）。主机只读抽样复核，不触设备/不改代码/不 push。

## 1. 范围与方法

抽样 + 关键计数（≤10 min），非全量重扫。对象：18 .bell（`rom/vendor_root/etc/npu/models/ainr/`）、
mida（`xmnpu_worktrees/device_samples_20261228/`）、2 APK（`artifacts/device/`）。
方法：python 8B/4B LE 字节搜索、sha256、cmp 前缀比对、unzip 清单。

## 2. 抽样核验

| 对象 | 大小/sha[:16] | 结果 |
|---|---|---|
| 主 bell `model_id_12/…MODEL_2.bell` | 900268B `9fb648927feb6cee` | OMDL✓（off0=0x28,magic=OMDL）；3 ELF64 @0x5c18/0x5c000/0xb0700 |
| 主 bell `model_id_20/…MODEL_1.bell` | 909184B `a1050aa82ff5270e` | OMDL✓；3 ELF64 @0x5da8/0x5c000/0xb3580 |
| o3root1.apk | 14239248B `64bbc65420181bab` | KernelSU manager；无 OMDL/NPU ✓ |
| shizuku-base.apk | 2571773B `6e273ab0e991c4e7` | Shizuku；无 OMDL/NPU ✓ |
| 截断 mida 8 文件/3 哈希 | 54863B×4+59005B×4 | 全部为 bell ELF 精确前缀（cmp✓） |
| 完整 mida 3 文件 | 59472B+63872B×2 | 匹配 bell ELF ✓ |

## 3. 关键计数

- **18 唯一 .bell**：find=18，sha 全唯一（6 主+12 stripe）✓ Q99 一致。
- **8B LE 精确计数**（2 主 bell）：A_f00 `0x1b010`/B_role `0xd2000f01`/C_role `0xd2001f01`/C_f10 `0x1006`/`0x100c`/`0x1a00e`/完整窗口字 —— **全 0** ✓ Q99 一致。
- **4B 对照**：B/C_role/C_f10_3d 命中 10–72 次，均在 AINR 内核 ELF 区（0xb0xxx/0xb3xxx），Q99 已判假阳性；A_f00/0x100c/0x1a00e=0。
- **stripe bell**：12 个无 ELF 魔数 ✓。APK 4B 命中为统计巧合。

## 4. 差异与限制

- Q99 ELF 偏移描述为近似值（实测 0x5c18/0x5da8 vs "~0x5c14"；0xb0700 vs "0xb0800"），不影响结论。
- 未重跑全仓 262K 文件；未覆盖设备端；未全量解析 >20MB plan.xkg。
- 未搜 `d44_12`/`Csetup_start_3d`（Q99 称全 0，8B 主模式已覆盖）。

## 5. 结论

- **支持 Q99 零命中**：抽样 8B LE 全 0，未发现 3-desc C box>1 或 f10 bits3:1≠3 实例。
- **P0-B/P0-C 维持暂缓无反证**；设备端探针仍为唯一解阻路径。不夸大"绝对不存在"。

_Q100，2026-12-29。脚本 `.q100_tmp/`（临时，不入库）。_
