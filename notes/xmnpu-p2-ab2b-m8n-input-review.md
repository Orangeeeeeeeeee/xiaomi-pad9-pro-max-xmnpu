# xmnpu P2-AB2b-M8N 输入闭包复核（Q132）

对象：worktree `qwen_m8n_input_review` @a96daae（vs 522ee67）；diff 仅 `tools/xmnpu_compile.py`(+204/-1)、`tools/xmnpu_p2_tma_probe_m8n.py`(+84)、`tools/test_xmnpu_m8n_production.py`(+271)。主机只读复核+本地测试，未触设备/未改代码/未 push。

## 结论
**可合入，无硬阻塞。** Q128 中3（合成 IR 丢弃真实 A/B）在**主机侧**已闭合：真实 A/B→32768B 打包、run_reference 真正用真实输入、冻结 plan/ELF/expected SHA 不变、fail-closed 无静默合成。**但设备生产闭环仍未完成**（plan 仍 `buf ab ... zero`、不写 input.bin），且笔记/SDK 未同步——集成时须补。**不宣称 Q128 中3 完全闭合。**

## 事实（证据行号）
- 布局：`pack_m8n_ab`(probe:1194) A[8,8]→[8,512] zone 每行前 8 列（cols 8..511 须零），B[8,512]@16384，共 32768B，`<f4` 小端；与冻结常量一致(probe:107/110/117/120)。冻结 input 逐字节可复现：`make_probe_ab2b_input` sha=b762a11c… 合证据 sha256sums.txt；pack(unpack(raw))==raw(test:496)。
- API：compile_model 新增 6 个 keyword-only 参(compile:683-688，默认 None/False 向后兼容)；解析优先级 m8n_ab>a/b>m8n_inputs>sample_inputs>input_hex['ab'](compile:593-657)；B 从 graph initializer 提取(compile:519-544，`<f4` 合 ir:208 bytes_to_array，校验 4096 f32/shape)。
- 真实参考：IR init=`"hex:"+packed`(compile:913)，graph_compiler.interpret 支持 hex(gc:1359-1367)→参考真正用 A/B；test:584/604 与 simulate 逐位一致（含 -0.0/1e-20/1e20 边界）。fail-closed：run_reference=True 无真实输入且 allow_synthetic=False→E_M8N_INPUT_REQUIRED(compile:645-655，test:651)；合成显式标 synthetic=True+reason(compile:918-940)，无静默合成/伪造参考。
- 冻结不变：plan 用静态模板 `buf ab 32768 zero`(probe:149-150，gc:1231-1265→gc:1320 覆盖)，与 init 无关；实证真实输入下 plan sha=4293a675 / ELF sha=fa430f55 / expected 6a421aa8 不变(test:692)；默认 conv 不变(test:754，m8n_input=None)。
- 测试：49/49 PASS（28 旧+21 新：PackHelper9/RealReference7/ShasUnchanged1/Negative4），入口在文件尾(test:766)真实执行；probe 16/16 不退化；`-W error::ResourceWarning` 49/49 OK；_TmpCase mkdtemp+rmtree(test:63-68)，TMPDIR=/vol1。

## 缺口
1. CLI 无法传真实 A/B：main() 未传新参(compile:1456-1480)，无 --m8n-*/--input-hex；CLI `ab2b-m8n --reference` 报 E_M8N_INPUT_REQUIRED（fail-closed 非静默），真实参考仅 API。
2. 设备闭环未完成：compile_model 不写 input.bin（实证 out_dir 仅 plan.xkg/ELF/ir_v2.json）；设备侧仍须另供 32768B ab；result.m8n_ab 仅 API bytes 未落盘。
3. `m8n_inputs`/`m8n_allow_synthetic` 未测（grep 无命中）；mapping 路径仅经 sample_inputs 覆盖。
4. pack/validate 不查非有限值：NaN/Inf 静默打包（实证），参考会出 NaN；list 输入静默转 f32。
5. 笔记/SDK 未同步：impl 笔记:11/:40 仍「合成 IR/中3 未闭环/28 项」（陈旧）；sdk/xmnpu/tools 两文件无 pack_m8n_ab（grep 0）；README/toolchain-status 未更新。
6. 低：test_f64_tolerance_note 死代码（cf/cf2 未用、断言恒真）；test_sample_inputs_path `if False else` 冗余；test_pack_error_failclosed_compile assertRaises(Exception) 过宽；_extract_m8n_b 硬编码 `<f4` 未用 Value.const_array() dtype 校验(ir:755)。

## 建议（最小）
- 可合入；集成时补：更新 impl 笔记（中3 主机侧闭合+49 计数+新 API）、同步 SDK 镜像、加 CLI 参数或文档化 API-only、补 m8n_inputs/m8n_allow_synthetic 测试、文档化非有限值行为（或加 isfinite 检查）、清测试死代码。
- 口径：Q128 中3=主机侧参考闭合；设备输入供给与生产运行闭环仍待。