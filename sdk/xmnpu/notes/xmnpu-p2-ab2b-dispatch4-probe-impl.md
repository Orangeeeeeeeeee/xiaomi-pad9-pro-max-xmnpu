# P2-AB2b-Dispatch4 探针实现（主机离线）

- 文件：tools/xmnpu_p2_tma_probe_dispatch4.py；测试 tools/test_xmnpu_p2_tma_probe_dispatch4.py (12/12)。
- 复用 ELF 9bda4e7d…/input ed132985…，K=2，C box1，A box1，B box8（B box8 来自 P0-D 计划几何，非 W4b-lite 原始 box2），dispatch=4（plan-only，无新 ELF）。
- 几何：A 行0..3；B 读末 0xA800 < 0xC000；C 写末 0x6000 < alloc 0x8000；C 声明窗 [0x4000,0x4800) 超 0x1800（KNOWN RISK）；`buf c 16384 out` sentinel 0x55。
- oracle：rows0..3 expected 8192B = H1 公式外推到 d=2,3（acc=1.0，两步 f32 rn）；SHA 7dc64e4a…；rows0..1 与 pinned a3521e7e… 一致。rows2..3 期望是 G3 假设本身（未证），探针为假设检验；A0..3/B0..4 输入足矣。
- 分类（安全默认 FROZEN/no retry 保留）：rows0..1 mismatch/NaN/Inf/长度/health/rc/timeout -> fail-closed FROZEN；rows0..1 exact + rows2..3 全 0x55 -> no_extra_rows；rows0..1 exact + rows2..3 已写但≠H1 外推 -> rows23_mismatch（G3 否证，记录行/字节/NaN/Inf）；rows0..3 全等且 rows4..7 全 0x55 -> dispatch_rows_ok；rows4..7 非 0x55 -> sentinel_mismatch。rows23_mismatch 是否触发 FROZEN：是（安全默认），但分类可见。
- 窗口：P0-B (dispatch=1,n=1,C box2,row1 写 [0x4800,0x5000) 超 0x800，RUNNER_RC=0 无 fault) 仅证声明窗不拦写（n=1/0x800），不能外推 0x1800/G2；本探针 0x1800 超窗是已知风险，非已证硬件上限。dispatch=4 行数由 dispatch=2 公式外推，属 [推断] 直到设备窗。
- guard：新独立合同 tma_probe_ab2b_dispatch4_f32_plan，不改旧 P0-B2'/M8N/W4b 合同；strict waived=12（继承同 ELF 的 12 个 policy waiver：2x d4c/06 + 10x d60），--no-waiver FAIL 12；硬编码 d=2 检查点（w4b_lite.py:95,431-434,467,1257,1269, guard.py:8565,8575,14268,14321）已在几何/越界/plan 检查覆盖。
- production_ready=false；不能证 C box2/M8N/8 行/f10；dispatch=8/多轮禁止。[推断] 直到设备窗。
