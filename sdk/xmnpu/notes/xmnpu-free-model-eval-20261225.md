# 免费模型 `iceman-contributor-free` / `beam-contributor` 实测记录（2026-12-25）

## 1. 目的与范围

- 用户要求：在 TUN/Clash 网络可用、OpenCode Go 组织训练开关打开后，测试两个
  **免费模型**作为 DSH 子代理的连通性与任务正确率，为后续 xmnpu 并行分工
  （`cnamw` 账号与本账号两个免费模型）提供依据。
- 测试模式：只读验证/探测，工作目录分别 `/tmp/free_eval/iceman`、
  `/tmp/free_eval/beam`，禁止修改仓库、不执行设备操作、不访问用户数据。
- 本记录仅评估这两个免费模型本轮表现，不构成其长期能力评测或性能基准；
  所有探针结论均已由 lead 对照既有复核/笔记或复跑关键项核实。

## 2. 子代理、任务与结果

### 2.1 连通性与初测（均为 `dsh-opencode-go`）

| 子代理 | 模型 | 任务 | 结果 | 备注 |
|---|---|---|---|---|
| `free-beam` | `beam-contributor` | Python 枚举去重（[(4, 0), (2, 1), (1, 3)]） | 正确 | 约 7 s |
| `free-iceman` | `iceman-contributor-free` | 同一任务 | 正确 | 约 45 s；首次 API 429 自动重试 |

此前两个免费模型的阻塞已查明：`beam-contributor` 曾因地区限制 HTTP 403，TUN
代理下解除；两者都要求组织开启 “Allow paid endpoints that train on request
data”，用户开启后 API 200，两个真实子代理均能完成并返回。

### 2.2 `free-iceman`：P3 simplify 独立复核（Round 27）

- 任务：只读复核 `tools/xmnpu_passes.py` 新增的逆 Transpose 对消、
  `Max/Min(x,x)`、`Abs(Abs(x))` 规则，自写探针检查边界；禁止改仓库。
- 实测：`tools/mlvenv/bin/python tools/test_xmnpu_passes.py` **27/27**（27.64 s），
  自写 `/tmp/free_eval/iceman/probe_simplify.py` 验证：
  - 逆 Transpose 对消在 rank2/3/4、缺省 perm 下正确；中间结果另有消费者时仅消外层；
    外层为图输出时不消；三连 `p,p⁻¹,p` 消去一对、残留一个转置且语义保持。
  - `Max/Min(x,x)` 对 f16/f32/f64/i32/u8 启用，fp8/bool 跳过。
  - 多输出内层 `Abs`、外层消费其中一个输出时守卫生效，不触发化简；
    `verify`/`verify_shapes` 与数值位一致。
  - 边界：负轴 perm `[0,-1,-2]` 未规范化且 `verify_shapes` 报 `E_ATTR_VALUE`；
    bf16 实测未化简。
- 结论：**未发现新的错改 bug**；准确区分了"既有边界"和"规则失效"，
  与 lead 复跑和 Round 27 记录一致。建议后续可补负轴 perm/bf16 覆盖，但非本轮必改。
- 有效性评估：**高**。理解 guard 的消费端约束，没有为了凑结论修改仓库或过度声称。

### 2.3 `free-beam`：P1 逐点 lowering 独立验证（Round 27）

- 任务：只读验证 `tools/xmnpu_lowering.py` 的 Max/Min/Neg/Abs 主机 lowering、
  legacy/TileIR 双路径、±0/NaN 和 padding 语义；当时根仓为 Round 27 基线。
- 实测：
  - `tools/test_xmnpu_lowering.py` **135/135**，5.27 s。
  - 自写 `/tmp/free_eval/beam/probe_tie2.py` 发现 Max/Min legacy 与 TileIR 对
    ±0 的 tie-break 不一致：legacy 保留第一操作数（如 Max(-0,+0)→-0）；
    TileIR 输出相反符号（Max(-0,+0)→+0），表现为保留第二操作数/经 f32 计算效果；
    根因是 f16 `np.maximum` 与经 f32 计算再转 f16 的差别。
  - `probe_negabs.py` 发现 `Neg` 的物理 padding 为 `-0`（`0x8000`），`Abs` padding
    为 `+0`；logical unpack 截断后不受影响，但 padded lanes 若被后续读取可能传播符号。
  - host legacy Max/Min 对 NaN 按 NumPy 语义传播；`Abs(-0)=+0`、`Neg(+0)=-0` 复测通过。
  - 列出覆盖缺口：±0 tie-break、legacy vs TileIR 一致性、Max/Min NaN、
    Neg 输出 padding `-0`、TileIR 路径的数值/符号用例。
- 结论：事实**正确**，且与 kc-guard3 Round 27 复核记录的既有边界
  F1（±0 tie-break）、F2（Neg padding）、F3（测试覆盖）一致；但其“发现新 bug”
  的表述把**已记录的既有边界**称为新问题，措辞过度，不能据此修改实现或宣称新回归。
- 有效性评估：**中高**。探针细致、能给出复现实验；但需要提供"已知边界清单"和
  "本轮改动范围"以避免将既有事项当新问题；建议其发现先由 lead 对照笔记确认。

## 3. 综合评估

| 维度 | free-iceman | free-beam |
|---|---|---|
| 任务正确性 | 高（simplify 全部正确） | 高（tie-break/padding/NaN 事实正确） |
| 结论克制度 | 较好（未夸大既有边界） | 一般（称已记录边界为"新 bug"） |
| 独立性 | 自写探针，未改仓库 | 自写探针，未改仓库 |
| 可复核性 | 命令和断言清晰 | 给出精确位模式与复现命令 |
| 速度 | 初测约 45 s，验证任务数分钟 | 初测约 7 s，验证任务较短 |

- **结论**：两个免费模型都可用于低风险只读验证、边界探测和测试补充建议，
  不能未经复核直接采信其"新 bug"结论；派发时应明确基线 commit、改动范围、
  已知边界与只读工作目录，要求用最小探针并给出复现命令与预期对照。
- 对后续并行分工的建议：`cnamw` 账号目前可跑 `beam-contributor`（`iceman` 需开
  workspace model access、`deepseek-v4.1-flash` 受配额限制），本账号两个免费模型
  均可跑；可按"iceman 做规则/逻辑复核，beam 做数值/位级探针"分工，lead 保留
  合并、回归和结论复核权。

## 4. 边界与未做

- 两个模型均未修改仓库、未执行设备任务、未访问用户数据；仅有只读验证。
- 未测试变参 Max/Min（Round 28 新增）——它们的验证针对 Round 27 主仓基线；
  后续如需要，可让其一验证 Round 28。
- 无正式准确率分数、无长期稳定性/速率统计；仅两次初测与两项验证任务样本。
- 费用：均为免费模型；`cnamw` 账号的付费 `deepseek-v4.1-flash` 未在本轮使用。
