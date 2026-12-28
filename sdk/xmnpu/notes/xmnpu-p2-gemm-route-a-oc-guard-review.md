# Q62：Route A stock GEMM OC>64 bundle 守卫修复独立复核

任务：对 Q61（`591c43c`，父提交 `d09e8f1`）做独立主机只读复核——不触设备、不改代码、不 push。
复核口径：守卫是否被削弱、helper 逻辑、三调用点覆盖、OC≤64 字节不变性、测试覆盖、残余风险。

## 结论：PASS（可进入真机最小窗验证）

## 证据
1. diff 范围：`git show 591c43c --stat` 仅 3 文件（`tools/xmnpu_lowering.py` +56/-4、新测试 +221、笔记 +50）；
   `git diff d09e8f1 591c43c -- tools/xmnpu_conv_geometry.py` 为空=守卫阈值/几何约束/waiver 未改；未动验收/AGENTS/roadmap。
2. 守卫未削弱：修复发 align16(OW) 几何以满足 `check_convsplit_geometry`（f16/i8 且 OC>64 要求全分辨率 OW0%16==0，
   task-65/67/69），非绕过/放宽；新测试 #4 显式断言守卫仍拒 unsafe、接受 padded。
3. helper `_emit_gemm_stock_conv`（`tools/xmnpu_lowering.py:6667`）：OC≤64 或 OW%16==0 → 原样 `_emit_stock_conv`（字节不变）；
   OC>64 → 右侧零填充输入宽到 align16(OW)、stock conv 跑物理宽、copy2d 切回逻辑 OW 列；KW=1/flatten 列 0 只读真实列，
   切回输出数值不变；非方核(KH!=KW)/超 smem → `_NeedConvGen` 回落 `xmnpu_convgen.lower_gemm`。与 `_emit_conv_image`
   宽填充 workaround 同模式（task-54 已设备验证）。
4. 三调用点均改走 helper：flatten `:7593`、rank-2 `:7663`、batch `:7889`，参数核对一致，try/except `_NeedConvGen`→convgen。
5. 零初始化假设成立：OC>64 的 plan.xkg 声明 cwidth scratch 为 `zero` init；`tools/xmnpu_memplan.py:84-88` 钉
   partial-payload producer 为 top-level fresh（"initial zero state cannot be clobbered by reuse"）。
6. 字节不变（OC≤64）：临时 worktree@detached `d09e8f1` 对比 M=4,K=256,N=64——out.bin/conv_node 逐字节一致
   （sha256 out=a3b9c84f…、conv_w_hex=9b5e9cb9… 两提交相同），证 OC≤64 路径未受影响。
7. 独立复现（host-only，interpret/bundle）：
   - rank-2 OC=128(M=4,K=256,N=128)：bundle ok，conv W=16/cwp=1/cs=1，numeric max_abs=1.8e-4≤2e-2，guard safe；
     OC=64(M=4,K=256,N=64)：conv W=1/cwp=0，max_abs=2.0e-4，guard safe。
   - batch OC=128(B=2,M=2,K=64,N=128)：2 conv W=16/cwp=2，max_abs=1.1e-4，bundle ok；
     OC=256(B=2,M=4,K=1024,N=256)：convgen 溢出回落 cwp=0，max_abs=4.5e-4，bundle ok。
   - flatten OC=128(GAP→Flatten→Gemm C=64,N=128)：1 conv W=16/KH=KW=1/cwp=1，bundle ok；
     OC=1008(C=1280,N=1000)：convgen 回落 cwp=0，bundle ok。
8. 测试全过（`tools/mlvenv/bin/python`）：`test_xmnpu_gemm_oc_bundle` 23/23；`test_xmnpu_gemm_chunking` 67/67；
   `test_xmnpu_onnx_matmul_rank2_m` 24/24；`test_xmnpu_guard` 214/214；`run_local_tests` 26/26。

## 问题分级
- P0：无。P1：无。
- P2（测试覆盖缺口，非正确性风险）：新测试数值行使仅 rank-2；flatten/batch 调用点未被新测试数值覆盖
  （flatten 仅守卫几何 `:207/:212`；`gemm_chunking` batch OC>64 走 convgen 溢出）。本复核已独立验证 flatten/batch
  stock 宽填充+溢出回落，helper 共享已证，故不构成正确性风险；建议后续补 flatten/batch OC>64 stock 数值用例。

## 残余风险与建议
- 仅主机仿真（interpret/bundle guard）；W=1→16 stock 路径需真机小窗验证 tile 正确性（task-54/65/67/69 矩阵覆盖
  K=1 宽填充，但 GEMM 具体形状未上真机）。建议真机最小窗（持锁/超时/单次）验证后再纳入回归。
- 大 K 填充后 smem 或溢出→convgen 回落（行为不变，已验证 batch/flatten 溢出用例）。
- plan/ELF：OC>64 增 cwidth+convphys scratch（rank-2 约 36KB+20KB）+2 copy2d 节点+conv 跑 W=16（约 16× conv 计算）；
  修复前 E_BUNDLE(fail) 无回归=新可用路径；OC≤64 不变。内存/性能影响可控。
- 建议：可进入真机最小窗验证；可选补 flatten/batch OC>64 stock 数值测试用例。

## 复现命令（host-only；worktree 需 symlink 主仓 tools/mlvenv、artifacts、tools/npu/out、tools/fsr4/tests 夹具）
```
tools/mlvenv/bin/python tools/test_xmnpu_gemm_oc_bundle.py        # 23/23
tools/mlvenv/bin/python tools/test_xmnpu_gemm_chunking.py         # 67/67
tools/mlvenv/bin/python tools/test_xmnpu_onnx_matmul_rank2_m.py   # 24/24
tools/mlvenv/bin/python tools/test_xmnpu_guard.py                 # 214/214
tools/mlvenv/bin/python artifacts/xmnpu/qa/run_local_tests.py     # 26/26
```
引用：Q61 修复 `notes/xmnpu-p2-gemm-route-a-oc-guard-fix.md`；Q60 审计 `notes/xmnpu-p2-gemm-route-a-shape-matrix.md`（@d787e71）。