# Q95：XNNL window 表解析静态逆向（基线 main `480846c`/R132；只读离线，不触设备）

库：`rom/vendor_root/lib64/libxnnl.so`(8716144B, sha256 c3f96635…)、`libxnumd.so`(1008128B, 135a5fe6…)；均 strip。
工具：NDK `llvm-objdump -d`（binutils 2.40 仅 x86）；`.gnu_debugdata` LZMA 解压→`readelf -s`（libxnnl 1676 符号 / libxnumd 206 符号）。

## 1. 结论摘要
- **Q90 前提为假**：`updateWindowCfg` 在两库不存在（无符号、无字符串）；0x640d7c 非函数入口，是 std::__variant dtor(0x640d14,116B) 内的 `ret`。
- **窗口字是内核模板静态数据**，非 XNNL 代码解析：.text 对 0xd200/0xd201/0x8000 立即数零命中。
- **窗口字 = [hi32 角色 tag][lo32 基址]**：B=0xd2000f01、C=0xd2001f01；lo32 数值与窗口基址一致（推断）。size 不在窗口字内（B box1/box8 hi32 相同）。
- **size 由 box 推导**：box bytes = width×rows×elem_bytes（TMA 描述符 P1/P2/P3）；窗口范围 = base + box bytes（逻辑）。硬件是否施加固定窗 size 上限：未知。
- **plan xkg 无窗口字段**：只有 TMA box 维；窗口字由探针直接写入 ELF 内核模板。

## 2. 前提核验（updateWindowCfg 不存在）
- [直证] `readelf -s` 两库 .gnu_debugdata：无 `updateWindowCfg`/`WindowCfg` 符号。
- [直证] 两库 .rodata/.data 字符串：无 `updateWindowCfg`/`WindowCfg`（仅 setSlidingWindowAttention LLM 串）。
- [直证] 0x640d7c 反汇编=`ret`(d65f03c0)，位于 0x640d14 起 116B 的 `std::__variant_detail::__dtor<midaRWL2BNodeParams>` epilogue 内。
- [直证] libxnumd dynsym Tma 相关仅 MIBoxTmaCpArgsInit@0x85e70 / MIBoxTmaLsArgsInit@0x85fbc / MIBoxTmaLsArgsUpdate@0x861b4。
- 最接近名称 `HostPipelineCreator::updateTmaLsDesc`@0x56d030(512B)：链表迭代+立即数 0x400000/0x1f/0xff20/0x8，非窗口解析。

## 3. 窗口字结构与语义（64-bit，ELF 内核模板）
| 角色 | 窗口字 | hi32 | lo32 | 备注 |
|---|---|---|---|---|
| A | 0xd201ef00_0000001b | 0xd201ef00 | 0x1b | lo32 非基址（语义待定） |
| B box1 | 0xd2000f01_00002000 | 0xd2000f01 | 0x2000 | B 基址 0x2000 |
| B box8 | 0xd2000f01_00008000 | 0xd2000f01 | 0x8000 | B 基址 0x8000 |
| C 3-desc | 0xd2001f01_00004000 | 0xd2001f01 | 0x4000 | C 基址 0x4000 |
| C stock | 0xd2001f01_00010000 | 0xd2001f01 | 0x10000 | C 基址 0x10000 |

- [推断] lo32=窗口基址：数值与 B/C 基址一致；B box1→box8 lo32 变 4×(0x2000→0x8000) 而 box bytes 变 8×(0x800→0x4000) → lo32 非 box bytes。
- [推断] hi32=角色 tag：B/C 差 bit12(0x1000)；B box1/box8 hi32 相同 → size 不在窗口字内。角色 tag 字节 B=`01 0f 00 d2`×1385 / C=`01 1f 00 d2`×4289（.rodata）。
- [未知] hi32 位级语义；A 窗口字 lo32=0x1b 语义。

## 4. 大小推导
- box bytes = width×rows×elem_bytes：B box8=512×8×4=0x4000；C box1=0x800；C box2=0x1000。
- 窗口范围 = base + box bytes（逻辑构造）：B box8 [0x8000,0xC000)；C box2 [0x4000,0x5000)。
- [未知] 硬件窗 size 上限。Q90 假设"C 窗 size 固定 0x800"未证；B box8(0x4000 box 成功加载)弱化该假设但未确证否。

## 5. plan/runner 对照
- plan xkg（`artifacts/xmnpu/p2gemm_static/ab2b_b8/tma_ab2b_b8_m8k8n512.xkg`）：只有 TMA box 维（`tma:b:3:1:512,8,1:…`），**无窗口基址/大小字段**。
- runner `tools/npu/src/xmnpu_kgraph_run.cpp:851-879` build_tma_desc：64B MIBoxTmaLsArgs（fmt/gid/P1/P2/P3/VA），**不含窗口基址/大小**。
- 窗口字由探针 `tools/xmnpu_p2_tma_probe_ab2b.py` 直接写入 ELF：B_window word48=0xD2000F0100008000、C_window word153=0xD2001F0100004000。
- 一致性：plan 无窗口字段 ↔ XNNL 无窗口解析 ↔ 窗口字是模板静态数据。无格式不一致。

## 6. P0-B/C/D 影响与证据等级
- **P0-D-safe（B box8 [0x8000,0xC000)）**：[直证] 设备 PASS（lead 口径）；窗基址 0x8000+box8(0x4000) 工作。⚠️ ab2b_b8 plan 工件标 device NOT RUN/device_verified=false——静态分析无法独立复核设备结果，口径张力如实记录。
- **P0-B（C box2）**：C 窗基址不变(0x4000)、box bytes 0x1000。几何安全 [推断]（[0x4000,0x5000) 不与 A[0,0x800)/B[0x8000,0xC000) 重叠、在 shared 0x20000 内）。溢出风险 [未知]（取决于硬件窗 size 上限）。仍属探索性，需设备验证。
- **P0-C（B 窗口基址）**：基址假设直接支持设计；base=0x8000 已由 B box8 PASS 证安全。[推断+直证混合]；重叠风险已承认。

## 7. 未解问题与最优先下一步
未解：① hi32 角色 tag 位级语义；② 硬件窗 size 上限（P0-B 溢出关键）；③ A 窗口字 lo32=0x1b 语义；④ MIBoxTmaLsArgs E/F/I/J/K/L 映射、f00/f10 低字段语义。
最优先下一步：**设备探针 P0-A** dump 运行时 MIBoxTmaLsArgs(0x40B) 与内核模板字做相关（只读、持锁）；或获取 vendor 3-desc B box>1 参考样本观察窗口字随 box 变化规律。

检查命令：`llvm-objdump -d --start-address=0x640d14 --stop-address=0x640d90 libxnnl.so`；`readelf -s` .gnu_debugdata；`nm -D` dynsym；.rodata/.data 字符串搜索。
