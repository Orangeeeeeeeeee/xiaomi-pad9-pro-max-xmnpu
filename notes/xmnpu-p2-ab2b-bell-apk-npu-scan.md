# Q99：.bell / APK / 截断 mida NPU 静态扫描（AB2b P0-B 盲区补齐）

> 任务 Q99（基线 `ad18c98`，分支 `qwen/p2-ab2b-bell-apk-scan`）。主机只读静态扫描，不触设备/不改代码/不 push。
> 目的：补齐 Q98（`fda382c`）盲区，寻找**非探针 3-desc C box>1 或 3-desc C_SETUP f10 bits3:1≠3 变体**，判定 AB2b P0-B 是否被解阻。

## 1. 覆盖文件与格式

| 目标 | 数量/大小 | 格式判定 |
|---|---|---|
| `.bell` OMDL 容器 | 18 唯一哈希（6 主 bell 900268–918172B + 12 stripe bell 557826–676780B） | OMDL（offset4=`4f 4d 44 4c`，offset0=u32 0x28）；主 bell 含 3 ELF64（宿主 dispatcher@~0x5c000、小 ELF@~0x5c14、AINR 内核 ELF@0xb0800/0xb3380/0xb3580），stripe bell 无 ELF 魔数（裸内核文本） |
| `o3root1.apk` | 14239248B `64bbc654…` | KernelSU manager（assets/ksu-manager.apk 13.6MB + lib/arm64-v8a/libo3p.so 1.5MB + classes.dex）；无 OMDL/无 NPU 内容 |
| `shizuku-base.apk` | 2571773B `6e273ab0…` | Shizuku（libadb/librish/libshizuku 各架构）；无 OMDL/无 NPU 内容 |
| 截断 `.mida` | 8 文件/3 哈希（54863B `7c4539fd`×4、59005B `29c07427`×2、59005B `1976ef3d`×2） | = bell 完整 ELF 的精确前缀（旧提取丢节区表）；完整 ELF（59472/63872B）已扫描 |
| 完整 `.mida` | 3 文件（59472B `7c7aec5d`、63872B `c460c347`/`d27449bf`） | 完整 AINR 内核 ELF（即上表完整 ELF），已扫描 |
| >20MB 大文件 | plan.xkg 22–118MB、device.log 71MB | 编译器自有文本计划/运行时日志（有界流式 grep） |

路径：`rom/vendor_root/etc/npu/models/ainr/model_id_*/`、`xmnpu_worktrees/device_samples_20261228/`（bell/mida 拷贝）、`artifacts/device/`（APK）、`artifacts/xmnpu/fsr402_*/int8_full/`、`models/reports/evidence/`。

## 2. 提取/扫描方法
- bell：python 解析 OMDL 容器→按偏移提取 ELF64→字节序列搜索 3-desc DemoAdd 常量（A f00 `0x1b010`、C_window_3d `0xd2001f01`+f10 `0x1006`、B_window `0xd2000f01`+`0x2000`、C_f10、C_SETUP 起始、d44_12），窗口前缀分类（low=u32 at i-4），注意 LE/对齐。
- APK：unzip 清单 + strings + 字节搜索；mida：前缀比对 bell ELF + 字节搜索。
- 大文件：流式 grep（`tma:[abc]:3:`、box>1、f10 标记），不整读入内存。

## 3. 命中结果（零命中）

| 路径/偏移 | 类型 | 是否探针 | 判定 |
|---|---|---|---|
| 全部 bell/ELF/mida | 3-desc C box>1（A_f00/C_window_3d/C_f10_3d/Csetup_start_3d） | — | **零命中**（精确 8B LE 字计数全 0） |
| 全部 bell/ELF/mida | 3-desc C_SETUP f10 bits3:1≠3（C_f10_2d/C_f10_gather） | — | **零命中** |
| 全部 bell/ELF/mida | 3-desc B/C box>1（B_window） | — | **零命中** |
| stripe bell / AINR 内核 ELF | f10 字（43–48 个/文件） | 否 | AINR 族内核字（bits3:1∈{1,2,6}，无 C_window 前导，非 DemoAdd C_SETUP）——假阳性 |
| elf@0x5c000（宿主 dispatcher） | f10 字（267 个） | 否 | ARM64 指令假阳性（`0xd503201f10ffff00` 等） |
| C_window_2d×8 / C_tail×48 / B_f00×2 | 窗口/尾字 | 否 | AINR 窗口配置字/宿主库巧合，后接 d00/sync 非 f10——非 C_SETUP |
| 大 plan.xkg（fsr402/int8_full） | `tma:[abc]:3:` / box>1 | — | **零命中**；编译器自有 2-desc gather（缓冲名 slot），无 a/b/c 3-desc |
| device.log（71MB） | f10/0x1006 | — | 无描述符字；命中为十六进制地址子串假阳性（`fn=0xb4…bf100b190`） |

`text_tma_boxgt1=0`；精确 8B LE 字：A_f00/B_window/C_window_3d/C_f10_3d/C_f10_2d/C_f10_gather/Csetup_start_3d/d44_12 全 0。

## 4. 盲区/未覆盖
- `.tmp_device_queue/run/work/efficientnet_lite4/plan.xkg`：路径不存在（stat 失败），未覆盖。
- 设备端样本：任务禁触设备，未扫（Q98 同列盲区）。
- 部分大文件（int8_full nomemplan 102MB、其余 evidence plan.xkg、p3_fsr4 device.log）：仅扫代表样本（同编译器格式），未做全描述符解析——有界检查，非穷尽。

## 5. 结论与建议
- **未发现非探针 3-desc C box>1，未发现 3-desc C_SETUP f10 bits3:1≠3 变体，未发现 3-desc B/C box>1 模板/计划。** 截断 mida 无可恢复新证据（为已扫完整 ELF 前缀）。
- 对 P0-B：静态扫描已穷尽可读主机产物（零命中），**AB2b P0-B 维持暂缓/未解阻**——无新证据支持解阻。不能据此称"不存在"（设备端/未提取样本仍是盲区）。
- 对 P0-C：无新证据，维持原状态。
- 建议：若需解阻 P0-B，需设备端探针或含 3-desc C box>1 的厂商 AINR 样本（交 ds 子代理，按 AB2b 探针口径）；主机静态侧已无更多可挖。