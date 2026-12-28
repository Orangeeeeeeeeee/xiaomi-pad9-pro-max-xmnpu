# 超级小爱 / MiMo 端侧模型综合报告（整合稿）
> 性质：独立研究记录（MiMo/小爱侧），不纳入 xmnpu 编译器验收结论。

> 日期：2026-12-28；任务 Q39：将 Q35 资产清单、Q36 触发链、beam 运行时分析、beam loader 深挖、ds 设备状态五份已完成分析整合为面向用户与后续集成的单一报告。
> 性质：仅主机/离线整合；不触设备、不联网、不触发下载、不修改任何现有文件；仅新增本文件。
> 工作树 `.worktrees/qwen_mimo_report`，分支 `qwen/mimo-consolidated-report`，基线 `52bde77`。
> 证据分级：**[已验证]** = 设备只读实测或 APK 静态反汇编直接证据；**[推断]** = 由证据合理推断；**[未证实]** = 证据不足，待后续查证。
> 注意：五份源笔记分别在各自分支（`ce0d60a` / `416b47f` / `81fc62c` / `3de9b61` / `2c50d7a`），当前 main 尚未集成它们。

## 1. 一句话结论

**设备与三个 APK 中均未发现 MiMo LLM/LoRA 权重，且当前设备（yingtian）未启用端侧 MiMo（MiMo flags 全 false，`localMimoEnable` 逻辑上为 false）；"超级小爱"文本链的实际形态是端侧 agent 框架（`osbot.taiyi`）经 MimoAdapter 把 `taiyi` provider 路由到 `openai` provider 的 `mimo-omni`/`mimo-pro`，走 OpenAI-compatible HTTP 云端（`/v1/chat/completions`，默认 base `https://api.openai.com/v1`）——路由逻辑与 HTTP 客户端路径为代码级 [已验证]，"非本地推理、发往云端"为 [高置信推断]，MiMo 专属 endpoint/下载 URL/权重格式仍未证实。**

## 2. 设备与已安装组件现状

设备：小米平板 9 Pro Max（`M367FC`/`yingtian`），build `CP2A.260605.016`（Android 17），boot_id `26dedf3e-08ea-45fa-84f7-a615a0c1101a`，root 正常（KernelSU，`uid=0`，`u:r:ksu:s0`），核查期间未重启。本节全部为 ds 只读核查 [已验证]（`xmnpu-mimo-device-state.md` @ `2c50d7a`，2026-12-28 23:08–23:10，持设备锁串行执行）。

### 2.1 已安装包（`pm path` + `dumpsys package`）

| 包 | versionName / versionCode | 首装 / 更新 | 关键路径与状态 |
|---|---|---|---|
| `com.miui.voiceassist` | 8.2.81.10409 / 508002081 | 12-01 10:57:40 / 12-03 17:21:43 | `/data/app/~~ZzEJNG-.../base.apk` 254,233,509 B；出厂版 8.2.65.4714（`/product/priv-app/VoiceAssistAndroidT`） |
| `com.xiaomi.aiservice` | 4.2.17_7dc5946_261029_cn / 402017 | 12-01 10:57:40 / 12-03 17:25:13 | `base.apk` 13,019,846 B；出厂版 4.2.16_a4d501f_261028_cn |
| `com.xiaomi.mibrain.speech` | 1.6.5 / 65 | 12-01 10:57:44（出厂） | `/product/data-app/MIUIXiaoAiSpeechEngine/` 32,525,965 B |

注：lead 记录与 Q35 写作 "SpeechEngine 1.6.65"，设备 dumpsys 实测 versionName=1.6.5 / versionCode=65，以设备实测为准。

### 2.2 关键状态位与目录规模

- `device_info.json`（`/data/user_de/0/com.xiaomi.aiservice/taiyi/config/`，259 B，mtime 2026-12-24 08:19:46.778，sha256 `c9942e23…`）：`mimo_downloadable=false`、`mimo_downloaded=false`、`mimo_latest=false`、`support=true`、`device_model=yingtian`、`update_time=1798071586781`（与 mtime 毫秒级吻合）。
- 设备侧 `osbot.taiyi/config.json`（`/data/user/0/com.miui.voiceassist/files/agents/`，1800 B，mtime 2026-12-27 18:14:51）：`llm.model_id=null` [已验证]。
- `taiyi/model/`：6 个模型目录（NER/NLU/OCR/分词/视频分割，`.onnx`/`.minn`，合计约 172 MB，最大单文件 62.6 MB 视频分割）；`taiyi/plugin/`：14 个插件目录（约 194 MB），运行时库为 onnxruntime/paddle/mace/nova/tflite——**无 llama.cpp / MNN-LLM / vLLM / MiMo LLM 运行时**。
- 进程（`ps -A` 快照，总 814）：仅 `com.xiaomi.mibrain.speech`、`com.xiaomi.aiservice`、`com.miui.voiceassist(:core)`；**无 `llmprocess`/`mimoVlm`/`taiyi` 进程**。
- 负检索：相关目录无 `taiyi_hash.json`；应用数据目录无 `*mimo*`/`*llm*` 命中（唯一名称命中 `/data/local/tmp/npu/libmimodelsecurity.so`，4.78 MB，属既有 NPU 逆向目录，[推断] 为厂商模型安全库而非权重）；无 `*.gguf/*.safetensors/*.pt/*.pth/*.mnn/*.litertlm/*.task` 权重扩展名命中；`download_db`（12-04 写入）存在但未打开内容。

## 3. 资产与证据矩阵

| # | 结论 | 等级 | 来源 |
|---|---|---|---|
| 1 | 三个 APK 均不携带 MiMo LLM/LoRA 权重或词表 | [已验证]（高，约 90%） | Q35 @ `ce0d60a` §1/§5：zipfile 全量清单，最大模型资产仅 `CVLM-DLA.mnn` 7.1 MB；beam @ `81fc62c` §6 同结论 |
| 2 | APK 内 `osbot.taiyi` agent 配置：`model_id="taiyi/mimo_lora_offline_xiaoai"`、ctx=8192、max_output=1024、temperature=0.7、`scope=["debug"]`、version=0.0.7 | [已验证] | Q35 §3 / Q36 §2.4 / beam §5 证据表（APK assets 直接读取） |
| 3 | MiMo 权重走下载/插件通道而非内置 | [已验证]（dex 字符串 + 下载栈）；MiMo 专属 URL/文件名 [未证实] | Q35 §5：`mimoDownloadable=` 等、路径 `/data/user_de/0/com.xiaomi.aiservice/taiyi`；deepdive @ `3de9b61` §2.2/§3：下载 scene 仅 `text_llm/local_xiao_ai/device_ai_memory_llm`，无 MiMo 专属 scene；`AIDownload.c` @ `0x292ee8` 为通用下载器，URL 可能在服务端 AIConfig/Taiyi transfer 层 |
| 4 | AIService 声明 `mimoVlm`/`llm`/`vlm` 等服务进程（共 52 个），`MimoVlmService` `isLLM=true`，API 含 `mimo_vlm/mimo_dev/mimo_lora_*` | [已验证] | Q35 §3（`ai_process_list.json`）；beam §4.3：`MimoVlmService.a()` @ `0x200980`（classes.dex） |
| 5 | `mimo_dev` gating：需 VoiceAssist versionCode ≥ 508002020，且与 `sm_auditor` 联合 gating | [已验证]（代码） | beam §4.3：`AICoreProvider.a()` @ `0x1f6a04`、`configuration/e.n()` @ `0x1f29f4` |
| 6 | `localMimoEnable = mimoDownloaded && support`；`supportMimo = mimoDownloadable` | [已验证]（代码） | Q36 §2.3 / beam §4.1：`Le21/a;` @ `0x1167dc`/`0x116964`（classes10.dex） |
| 7 | 当前设备端侧 MiMo 不可用：flags 全 false → `localMimoEnable` 逻辑上为 false；且本版本未找到其静态调用点（可能未被主流程使用） | [已验证] | device_info flags 全 false（ds §2.2）× 代码逻辑（beam §4.1）；deepdive §2.4/§6：`localMimoEnable/supportMimo` 仅出现在 `Le21/a` 自身，无调用点/反射入口 |
| 8 | `osbot.taiyi` 为 builtin/sub agent（`execution_mode=sub`、`max_agent_depth=1`、无 standalone page）；`scope=["debug"]` 是检索分类标签而非硬可见性开关 | [已验证]（代码）；"普通用户查询不路由到它" [推断] | Q36 §2.1/§2.2：`AgentRegistry Lrj/o0`、`Lqj/t;->j` taxonomy 索引、`getAllForUI` 按 standalonePage 过滤 |
| 9 | 离线触发：断网/飞行模式时 active agent 切到 `osbot.taiyi`（离线源），恢复联网合并回 `osbot.main` | [已验证]（代码） | Q36 §2.3：`MiClawConversationManager Lq61/e`（classes13）`mergeOfflineContextIfReturningToMain`；离线字符串 `"<network unavailable, skip intent router, use offline sources>"` 等 |
| 10 | MimoAdapter：`taiyi` provider 的 MiMo 模型 → `openai` provider `mimo-omni`/`mimo-pro`，ctx window=131072，token 上限=1048576 | [已验证]（代码） | beam §4.2：`Lrm/a;` `adaptConfig` @ `0x541e6c`、`contextTokens` @ `0x541d50`（classes23.dex） |
| 11 | 文本 MiMo 走云端 OpenAI-compatible HTTP，非本地推理 | [高置信推断] | deepdive §7：`OpenAIClient/OpenAIResponsesClient` + `/v1/chat/completions`、默认 base `https://api.openai.com/v1`；adapter 改 provider 后不再走 Taiyi IPC；MiMo 专属 base URL 未在 APK 中找到（可配置/可能服务端下发） |
| 12 | 部分 MiMo 能力为服务端 API（`mimo-v2-asr`、`asr_provider_mimo`/`tts_provider_mimo`） | [已验证]（dex/arsc 字符串） | Q35 §5：`/v1/realtime?model=mimo-v2-asr`、resources.arsc 注册、`Xiaomi MiMo: Beijing-XiaomiMiMo-202601050182` |
| 13 | SpeechEngine 与 MiMo LLM 无关（仅 TTS/ASR 前端词典与声学模型） | [已验证]（负结果） | Q35 §3；beam §7.4（`asr_engine_mimo` 仅 VoiceAssist 侧字符串，SpeechEngine 无对应实现） |
| 14 | `CVLM-DLA.mnn`（7.1 MB）为视觉模型而非 LLM | [推断]（中高） | Q35 §4.1：张量名 `images`/`output0`、ViT 残片、尺寸与 8192 ctx LLM 量级不符；beam §7.5 未反编译调用方 |
| 15 | MiMo flags 生产者 = 下载完成回调派生，非 MiMo 专属下载状态 | [已验证]（代码） | deepdive §2.1/§4：`DownloadEngine.n` @ `0x1fd908`：scene `local_xiao_ai` 完成 → `Lv1/g.g(true,true,true)`；scene `text_llm` → 按 `configuration/e.n()`（`mimo_dev`+`sm_auditor` 联合 gating）派生 |
| 16 | AIService APK 无 MiMo 推理 native 库；`MimoVlmService` 仅进程/服务描述符 | [已验证] | deepdive §2.3/§5：native libs 仅 `libshadowhook/libbytehook/libxcrash`；无模型加载器/权重路径/格式；VoiceAssist native 仅 `libMNN.so`+`libCVLM-DLA.so`（视觉模型） |
| 17 | 设备 `model_id=null` 写入源未找到 | [未证实] | deepdive §6：`model_id` 仅作为 agent LLM override 字段（`AgentLlmOverride/AgentDefinition`）；null 可能来自 agent 初始化/服务端配置默认值 |

## 4. 链路解释（端侧小爱 → MiMo）

```
[首启]  APK assets/agents/osbot.taiyi/config.json
          --AgentConfigManager(Lrj/f).extractAssetsIfNeeded--> data/agents/osbot.taiyi/config.json
[加载]  AgentRegistry(Lrj/o0).loadAll → builtin i(id) 读 assets → AgentDefinition(scope=[debug], builtin, sub, depth=1)
[路由注册] TaiyiLifecycleManager(Lum/f).start → 注册 ModelConfig("taiyi/mimo_lora_offline_xiaoai",
          provider=taiyi, label=端侧, ctx=1848) 与 ModelConfig("taiyi/mimo_dev")；日志 "Taiyi route ready"
[适配]  isMimoModel(model)（contains "mimo"）→ MimoConfigHook(Ljj/a).beforeAgent/beforeModelCall
          → MimoAdapter(Lrm/a).adaptConfig：provider taiyi→"openai"，model→mimo-omni/mimo-pro，
            ctx window=131072，token 上限=1048576，system prompt 追加 <thinking-guide>，
            temperature/topP 默认 1.0/0.95（agent override 时保留原值）
[出口]  原 taiyi provider → Taiyi SDK ILLMManager IPC（com.xiaomi.aiservice.llmmanager.LLMManagerService）；
          但 adaptConfig 改 provider="openai" 后不再走该 IPC，改走 OpenAIClient/OpenAIResponsesClient
          HTTP /v1/chat/completions（默认 base https://api.openai.com/v1，可配置，MiMo 专属 endpoint 未找到）
          AIService 侧 MimoVlmService 仅进程/服务描述符（无加载器/权重），mimoVlm 进程当前未启动
[门控]  MiMo flags 生产者（deepdive §4）：DownloadEngine.n @0x1fd908 scene 完成回调——
          local_xiao_ai → Lv1/g.g(true,true,true)；text_llm → configuration/e.n() @0x1f29f4
          （mimo_dev+sm_auditor 联合 gating）；mimo_dev 另需 VoiceAssist versionCode≥508002020
          （AICoreProvider.a @0x1f6a04；本设备 508002081 已满足）；syncTsbMimoStatus @0x12de2c/0x2049a0
          → VoiceAssist Le21/a.localMimoEnable = mimoDownloaded && support（本版本无静态调用点）
[当前设备] mimo_downloadable/downloaded/latest 全 false → 端侧 MiMo 不可用
[回退]  Taiyi 路由初始化失败 → "CTA fallback will retry"；FallbackToModel；CLOUD_FIRST；
          离线 "network unavailable, skip intent router, use offline sources"
[离线触发] 断网/飞行 → Lq61/e active agent := osbot.taiyi（离线源/离线记忆）；联网 → 合并回 osbot.main
```

分级说明：
- 上述注册/适配/门控/回退逻辑均为**代码级 [已验证]**（androguard 反汇编，偏移见 §3；beam 笔记中 temperature/topP 的两个长整型默认值经主机解码为 double 位模式：1.0 与 0.95）。
- "适配后请求发往云端 OpenAI-compatible HTTP 服务、非本地推理"为 **[高置信推断]**（deepdive §7 已定位 `OpenAIClient` HTTP 路径与默认 base URL，且 adapter 改 provider 后不再走 Taiyi IPC）；但 MiMo 专属 base URL/endpoint 未在 APK 常量中找到（可配置、可能服务端下发），具体 endpoint 仍 **[未证实]**。
- "端侧 MiMo 不可用"的直接证据是 **flags 全 false 与无任何权重/运行时**；`localMimoEnable/supportMimo` 在本版本无静态调用点 [已验证]（负结果），不能以"该函数被调用返回 false"作为证据。
- 设备当前状态（flags 全 false、`model_id=null`、无 LLM 进程）为 **[已验证]**（ds 只读核查）。
- 分工边界 [推断]：VoiceAssist = agent 注册/会话/路由/钩子/UI；AIService = LLM 进程框架（mimoVlm 描述符）、下载（AIDownload/DownloadEngine）、能力位（device_info）；Taiyi SDK = IPC 桥与通用下载器。

## 5. 为什么 APK/设备上没有权重

**证据链**：
1. APK 侧 [已验证]：三个 APK 资产清单中无任何 LLM 量级文件（最大模型 7.1 MB 视觉模型）；dex 字符串显示权重走下载/插件通道（`mimoDownloadable=` 等、`/data/user_de/0/com.xiaomi.aiservice/taiyi`）。
2. 设备侧 [已验证]：`device_info.json` 三个 MiMo flag 全 false（`support=true` 仅表示设备具备能力位）；`model_id=null`；无 `taiyi_hash.json`；`taiyi/model` 仅 NER/NLU/OCR 等小模型（约 172 MB）；无 LLM 推理运行时库；无 LLM 进程；无权重扩展名文件；`download_db` 存在但无 mimo/llm 文件残留。
3. 包体侧 [已验证]（deepdive §2.3/§5）：AIService APK 无 MiMo 推理 native 库（仅 shadowhook/bytehook/xcrash），`MimoVlmService` 仅描述符；VoiceAssist native 仅 `libMNN.so`+`libCVLM-DLA.so`（视觉模型）；下载栈无 MiMo 专属 scene/URL/文件名。
4. 逻辑闭环 [已验证]：`localMimoEnable = mimoDownloaded && support`，`mimoDownloaded=false` → 端侧 MiMo 必然不可用 → agent 配置未绑定模型（`model_id=null`）与之一致。
5. flags 为 false 的可能原因 [推断]（deepdive §4）：`local_xiao_ai`/`text_llm` 场景未成功下载，或 `mimo_dev/sm_auditor` 配置 gating 未开启；版本码 gating 本设备已满足（508002081 ≥ 508002020），不是阻塞因素。

**时间线（ds §8，mtime/dumpsys [已验证]）**：

| 时间（+08:00） | 事件 |
|---|---|
| 12-01 10:57:40 | voiceassist/aiservice/speech 首次安装 |
| 12-01 10:58:35–36 | `taiyi/model`、`taiyi/plugin` 内置模型/插件落盘 |
| 12-03 17:21–17:25 | voiceassist → 8.2.81.10409、aiservice → 4.2.17 更新 |
| 12-04 08:42 | `download_db` 写入（内容未打开） |
| 12-24 08:19:46 | `device_info.json` 重写（`update_time` 与 mtime 毫秒级吻合） |
| 12-27 18:14:51 | `osbot.taiyi` config/profile/prompt 及 `agents/` 整体重写（与 `profileInstalled` 同分钟） |

**推断（ds §8）**：`device_info.json` 重写比 APK 更新晚约 21 天，非安装直接触发，疑为应用 12-24 主动刷新设备能力/状态；12-27 的 config 重写疑为 agent/profile 注册或刷新流程；具体触发者需日志/用户行为才能确认 [未证实]。

**`model_id=null` 的成因（Q36 §2.4 + deepdive §6，均 [未证实]）**：
1. 版本偏斜：data 目录 config 由旧版 APK 解包生成（null），`extractAssetsIfNeeded` 对已存在文件不覆盖，升级后残留；
2. 云控/agent 同步或 A2A 远程快照写入（builtin 保护仅在 `updateAgentConfig`，外部流程可能绕过）；
3. 有效配置视图/默认值：设备未开通端侧 MiMo（downloaded=false）或 agent 初始化/服务端配置默认即 null；deepdive 未找到写入路径。

## 6. 未解问题与最小下一步（按价值排序；只读优先，不鼓励盲探/触发下载）

1. **[beam，主机静态] MiMo 专属下载 URL/文件名/权重格式**：追踪 `DownloadEngine.j/k` 的 scene 注册、URL、目标路径、文件名与 hash；检查服务端下发的 `AIConfig` 与 Taiyi SDK transfer 层（deepdive §3 未在 dex 常量中找到 MiMo 专属 URL）。→ 回答"权重从哪来、什么格式"。
2. **[beam，主机静态] `mimo_dev/sm_auditor` 下发与 scene 下载触发条件**：确认服务端/云控如何决定 `local_xiao_ai/text_llm` 场景下载与 `mimo_*` flags（deepdive §4/§8.1）。
3. **[ds，设备只读] `mimoVlm` 进程与权重目录**：检查 `mimoVlm` 是否启动、加载的 `.so`/模型路径与日志；只读列出 `taiyi/model`、`plugin`、`files` 确认有无 `mimo*` 目录或新格式权重（deepdive §8.3/§8.4）。
4. **[ds，设备只读] `model_id=null` 来源与 `localMimoEnable` 访问方式**：agent config 生成/覆盖逻辑、是否反射/属性访问（deepdive §6/§8.5；静态未找到调用点与写入源）。
5. **[ds，设备只读，需授权] `download_db` 内容**：打开下载记录可确认是否曾有场景下载尝试；涉及用户数据边界，需 lead/用户明确授权后才做。**不建议触发下载实验**（避免盲探）。
6. **[可选] SpeechEngine `asr_engine_mimo` 对照**：确认是否独立实现，避免误判为 MiMo LLM（deepdive §8.6；Q35/beam 已初步排除其与 MiMo LLM 关联）。
7. **[低优先，主机] `scope=["debug"]` 精确过滤与 `CVLM-DLA.mnn` 调用方**：router 如何按 taxonomy.scope 选 agent（Q36 §4）；CVLM-DLA.mnn 用途反编译（Q35 §4.1，[推断] 为视觉模型）。

## 7. 引用来源与限制

**来源**：
- Q35 资产清单：`notes/xmnpu-mimo-xiaoai-assets-inventory.md` @ `ce0d60a`（分支 `qwen/mimo-assets-inventory`，worktree `.worktrees/qwen_mimo_assets`）
- Q36 触发链：`notes/xmnpu-mimo-xiaoai-voiceassist-flow.md` @ `416b47f`（分支 `qwen/mimo-voiceassist-flow`，worktree `.worktrees/qwen_mimo_voiceassist_flow`）
- beam 运行时：`notes/xmnpu-mimo-xiaoai-runtime-analysis.md` @ `81fc62c`（分支 `beam/mimo-runtime-analysis`，worktree `.worktrees/beam_mimo_runtime`）
- beam loader 深挖：`notes/xmnpu-mimo-loader-deepdive.md` @ `3de9b61`（同分支 `beam/mimo-runtime-analysis`，worktree `.worktrees/beam_mimo_runtime`）
- ds 设备状态：`notes/xmnpu-mimo-device-state.md` @ `2c50d7a`（分支 `ds/mimo-device-state`，worktree `.worktrees/ds_mimo_device`）
- lead 补充证据（本会话）：APK 拉取目录 `/tmp/xmnpu_mimo_xiaoai/`；包版本 VoiceAssist 8.2.81.10409（508002081）、SpeechEngine、AIService 4.2.17_7dc5946_261029_cn；boot_id `26dedf3e…`；APK 内无 MiMo LLM 权重。
- APK 输入：`/tmp/xmnpu_mimo_xiaoai/{voiceassist_base,MIUIXiaoAiSpeechEngine,aiservice_base}.apk`（sha256 见 Q35 §0）。

**限制 / 不包含项**：
- 未读取用户数据：会话/记忆正文、短信、相册、日志正文、`download_db` 内容、`config.json` 除 `model_id` 外字段、`profile.json`/`prompt.md` 内容。
- 未联网、未触发下载、未对设备做任何写入；设备证据全部来自 ds 只读核查（12-28 23:08–23:10，持锁串行）。
- 静态分析基于 androguard 反汇编 + 字符串扫描；混淆类 → 真名为推断（已注明不确定处）；未做 dex 深层反编译。
- `ps -A` 为单次快照，不排除瞬时进程；云控下发记录与服务端状态未验证。
- loader 深挖结论已纳入（`3de9b61`）；仍缺 MiMo 专属下载 URL/权重格式与 `mimoVlm` 实际加载器（中/低置信缺口）。
- 本报告仅整合，不修改任何现有文件；五份源笔记留在各自分支，main 尚未集成。

_生成：Q37 子代理 local-qwen4-mimo-report，2026-12-28；仅主机/离线。_