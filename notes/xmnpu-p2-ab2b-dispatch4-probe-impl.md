# P2-AB2b-Dispatch4 探针实现（主机离线）

- 文件：tools/xmnpu_p2_tma_probe_dispatch4.py；测试 tools/test_xmnpu_p2_tma_probe_dispatch4.py (10/10)。
- 复用 ELF 9bda4e7d…/input ed132985…，K=2，C box1，A box1，B box8，dispatch=4（plan-only，无新 ELF）。
- 几何：A 行0..3；B 读末 0xA800 < 0xC000；C 写末 0x6000 < alloc 0x8000；C 声明窗 [0x4000,0x4800) 超 0x1800 (KNOWN RISK)。
- oracle：rows0..3 expected 8192B = H1 公式 rows0..3（acc=1.0，两步 f32 rn）；SHA 7dc64e4a…；rows0..1 与 pinned a3521e7e… 一致；rows4..7 = 0x55。
- 分类：rows0..1 mismatch/NaN/Inf/长度/health/rc/timeout -> FROZEN；rows0..3 全等且 rows4..7 全 0x55 -> dispatch_rows_ok；rows0..1 exact 但 rows2..3 未写/异常 -> no_extra_rows/rows23_mismatch；rows4..7 非 0x55 -> sentinel_mismatch。
- production_ready=false；不能证 C box2/M8N/8 行/f10；dispatch=8/多轮禁止。
- guard strict 通过（waived=12），--no-waiver FAIL 12；与旧 P0-B2'/M8N 合同不污染。
