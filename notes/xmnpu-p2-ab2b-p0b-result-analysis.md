# P2-AB2b-P0B C box2 单窗结果离线分析

主机只读，不触设备。证据：artifacts/xmnpu/p2gemm_static/evidence_tma_probe_ab2b_p0b_20261229_135624/（主仓）。

## 1. 结论摘要

- C box2 未被证明成立：row0 与 B8 oracle 逐字节一致（0f858de6…），row1 为垃圾（含 2 个 NaN，lanes 48/49），rows2..7 全零。
- classification=garbage_or_nan 不是仅因旧合同把 rows1..7 当零：row1 实际出现 NaN，属内核/TMA 失败；FROZEN 是正确 fail-closed。
- 推断：plan 的 C TMA box=2 部分生效，TMA 多写了一行 row1，但内核只计算 row0，多出行内容未初始化/垃圾；box=2 未覆盖 rows2..7，因此它们保持零初始化。
- 置信度：row0 精确与 row1 垃圾为高；"box2 部分生效"为中（无直接 C_SETUP/f10 解码；ELF C 立即数仍 [0x4000,0x4800)，f10 0x1006 未改）。
- 无 row1 权威 oracle：B8/P0B 内核语义只定义 C[0,:]=Σ rn(A[0,k]*B[k,:])；row1 不在合同 compare 范围，且没有独立预期值。
## 2. 证据与哈希

- out.bin 16384 B 4be2a3dfa5e77380a7619fedcf2829bf1b833f3e3ebd37bda0f9d2ee61b01bc7
- row0 0f858de63d1e6c7cd0c4294899d6afb66ebd4ce7bfd36e3b058c5d39871173f2（match expected）
- row1 2420ecf5a561da32d21e54e355a12219c4f6fde8842b34d4cfd42bf5706bbd02（NaN lanes 48,49）
- rows2..7 e5a00aa9991ac8a5ee3109844d84a55583bd20572ad3ffcd42792f3c36b183ad（全零）
- input b1e6cee6d7284a089a82b41896b34fd351e2f2af513752c9bf73343051d613b0（32768 B）
- expected row0 0f858de63d1e6c7cd0c4294899d6afb66ebd4ce7bfd36e3b058c5d39871173f2（2048 B）
- ELF 2c789098ea1b94cd174f97aa15aa2fc6bd6bbe73ae1b1461511c4b09fec50018；plan 610d21f88cbad3f79978d5d6be8f1f9188e136488bdcc361e92e47069826993e
- boot_id 26dedf3e-08ea-45fa-84f7-a615a0c1101a 未变；runner SHA 6cccfb7a… 正常；rc=0；耗时 1.099 ms。

## 3. Oracle 推导与方法

- B8/P0B 语义（tools/xmnpu_p2_tma_probe_ab2b.py）：A[0,k]=2^k（k=0..7），B[k,i]=rn_f32((k+1)*B0[i])，B0 为 seed 20261230 的标准正态并覆盖 edge lanes（lane511=1e20）。
- Oracle：acc=+0.0f；for k=0..7: prod=rn_f32(2^k*B[k,i]); acc=rn_f32(acc+prod)（无 FMA、无 f64、无重排）。
- B8.simulate_probe_ab2b(input) 生成 row0，SHA 与 expected 完全一致，max abs diff 0.0；因此 row0 为权威 oracle，out row0 精确。
- 输入检查：A/B 均无 NaN/Inf；A max 128；B max 8e20（lane511 1e20×8，仍有限）；row1 NaN 不由输入溢出直接解释（oracle lane511 为 1.79e23 有限）。

## 4. row1 详细对比

- 512 个 f32 全部非零；NaN 仅 lanes 48、49（字节偏移 row 内 192/196，绝对 2240/2244）；无 Inf。
- 有限值范围约 -3.39e38..2.44e38，分布无结构；与 oracle（expected row0）所有 512 lanes 全部不同。
- 无权威 row1 oracle：合同定义 rows1..7 为 zero/unwritten；内核只计算 row0，因此"正确 box2"不应产生定义值；观测到的 row1 是未初始化/垃圾写入。
- C 缓冲由 runner 零初始化（alloc c init=0），changed 16370/16384，因此 row1 非零证明 TMA/内核确实写了 row1。

## 5. rows2..7 解释

- 6 行全零（SHA e5a00aa9…），与 C box=2 仅覆盖 row0/row1 的推断一致；未出现 rows2..7 写入。
- 结合 row0 精确，说明：ELF/C_SETUP/f10 与 A/B 路径未被破坏；差异仅来自 C TMA box=2 引入的额外 row1 写入。

## 6. 其他假设排除

- 输入 NaN/Inf：无（A/B 均 0 NaN/Inf）。
- B 行缺失/窗口越界：C box2 结束 0x5000 < B 窗口 0x8000，几何上不重叠 B；A/C 窗口不变。
- C_SETUP 仍 box1 + 垃圾写：若硬件完全按 ELF C 窗口 box1，row1 应保持零初始化；观测 row1 非零，故不是纯 box1。
- 未初始化 C 缓冲：runner 明确 zero init，且 row1 全非零，排除"残留零"。
- 合同旧预期导致的误分类：row1 含 NaN，即使放宽 rows1..7 仍属 garbage，故 FROZEN 正确。

## 7. 下一步建议

离线（本代理/集成可做）：
1. 用 ELF words 复核 C 窗口立即数 0xD2001F0100004000 与 f10 0xF100000000001006（Q88/Q89 解码），确认 box=2 是否可能由 C_SETUP 支持。
2. 设计 row1 可验证探针：预填 C 缓冲 sentinel 或让内核显式初始化 row1，以便区分"TMA box2 写入"与"未写"；保持 row0 精确检查与 rows2..7 零检查。
3. B 区污染检查维持几何断言（C box2 end ≤ 0x8000）；必要时在新探针输出 AB 或做 hash 对比。
4. 不重试当前单窗；当前 FROZEN 作为失败证据保留。

需要 lead/ds 新探针设计评审（单窗、持锁、timeout 30、失败 FROZEN）：
- 若 Q89 表明 C_SETUP 支持 box2：新探针修改 C_SETUP/f10 或 ELF C 窗口以真正支持 box2，定义 row1 oracle（或接受 row1 为未定义并只做 canary）。
- 若不支持：放弃 plan-only box2，回退为 C box1 路线，M2 仍需其它生成式内核方案。
## 8. 可复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
tools/mlvenv/bin/python - <<'PY'
import hashlib,math,sys; sys.path.insert(0,'tools')
import numpy as np
import xmnpu_p2_tma_probe_ab2b as B8
ev="artifacts/xmnpu/p2gemm_static/evidence_tma_probe_ab2b_p0b_20261229_135624"
out=open(ev+"/out.bin","rb").read(); inp=open("artifacts/xmnpu/p2gemm_static/ab2b_p0b_cbox2/tma_ab2b_p0b_cbox2_m8k8n512.input.bin","rb").read()
exp=open("artifacts/xmnpu/p2gemm_static/ab2b_p0b_cbox2/tma_ab2b_p0b_cbox2_m8k8n512.expected.bin","rb").read()
oracle=B8.simulate_probe_ab2b(inp).astype("<f4").tobytes()
print("oracle==expected", oracle==exp, "out sha", hashlib.sha256(out).hexdigest())
for d in range(8):
    r=out[d*2048:(d+1)*2048]; v=np.frombuffer(r,dtype="<f4")
    print(d, hashlib.sha256(r).hexdigest(), "nan", sum(math.isnan(float(x)) for x in v),
          "nonzero", int(np.count_nonzero(v)), "allzero", bool(np.all(v==0)))
print("row1 nan lanes", [i for i in range(512) if math.isnan(float(np.frombuffer(out[2048:4096],dtype='<f4')[i])])
PY
```
