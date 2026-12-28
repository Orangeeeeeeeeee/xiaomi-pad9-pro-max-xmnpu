# MiMo / Taiyi 运行时链路静态分析（“超级小爱”）
> 性质：独立研究记录（MiMo/小爱侧），不纳入 xmnpu 编译器验收结论。

> 仅主机离线静态分析，不触设备/adb/su，不下载网络模型，不改代码，不 push。  
> 工作树：`.worktrees/beam_mimo_runtime`，分支 `beam/mimo-runtime-analysis`，基线 `3ad1cb4`。  
> 输入：`/tmp/xmnpu_mimo_xiaoai/`（APK + 已提取 assets）。

## 1. 方法与环境

- Python：`tools/mlvenv/bin/python`（androguard 4.1.4）；先 `logging.disable(logging.CRITICAL)`，用 `DalvikVMFormat`/`DEX` + `Analysis` + `DecompilerDAD`，避免 `AnalyzeAPK` 全量分析大 APK 的 DEBUG 洪泛。
- 辅助：`zipfile` 解包 APK assets/dex；`strings`/grep 定位字符串与类；jadx 1.5.5（需 `JAVA_HOME=/fs/1000/ftp/DeepSeek 工作区/tools/jdk-17.0.21.1+2`）仅作交叉参考，主证据来自 androguard。
- 分析对象：
  - `voiceassist_base.apk`：`com.miui.voiceassist` 8.2.81.10409，254,233,509 B，sha256 `18eb93ec…`
  - `MIUIXiaoAiSpeechEngine.apk`：`com.xiaomi.mibrain.speech` 1.6.5
  - `aiservice_base.apk`：`com.xiaomi.aiservice` 4.2.17_7dc5946_261029_cn
- 已提取资产：`voiceassist_assets/assets/agents/osbot.taiyi/{config.json,profile.json,prompt.md}` 与 `assets/model/CVLM-DLA.mnn`。

## 2. 设备端已知事实（lead 提供，只读）

- `/data/user/0/com.miui.voiceassist/files/agents/osbot.taiyi/config.json`：`llm.model_id=null`（agent 版本仍为 0.0.7）。
- `/data/user_de/0/com.xiaomi.aiservice/taiyi/model`：仅 `ner/nlu/ocr/segment/video_segment`（约 172 MB）；`plugin` 约 194 MB；无 `mimo/llm/vlm` 权重目录。
- `/data/user_de/0/com.xiaomi.aiservice/taiyi/config/device_info.json`：
  `{"ai_service_version_name":"4.2.17_7dc5946_261029_cn","ai_service_version_code":402017,"mimo_downloadable":false,"mimo_downloaded":false,"mimo_latest":false,"support":true,"device_model":"yingtian","update_time":1798071586781}`（mtime 2026-12-24 08:19）。
- `/data/user/0/com.xiaomi.aiservice/files`：无模型。

## 3. 核心结论

1. **APK 本身不携带 MiMo LLM 权重**；VoiceAssist assets 中最大模型仅为 `CVLM-DLA.mnn`（7.12 MB，输入 `images`，输出 `output0`，疑似视觉/多模态小模型），不是 LLM。
2. **当前设备（yingtian）未启用端侧 MiMo**：`support=true`，但 `mimo_downloadable/downloaded/latest` 全 `false`；VoiceAssist 的 `localMimoEnable()` 因 `mimoDownloaded=false` 返回 `false`。
3. **VoiceAssist 的 `osbot.taiyi` agent 在运行时经 `MimoAdapter` 从 `taiyi` provider 路由到 `openai` provider 的 `mimo-omni` / `mimo-pro`**（context window 131072，token 上限 1,048,576），这是 **端侧路由到云端 MiMo**，不是端侧本地权重推理。
4. **AIService 侧存在 `mimoVlm` 进程与 `mimo_dev` 配置链**（`isLLM=true`，API 含 `mimo_vlm/mimo_dev/mimo_lora_*`），但当前设备不可下载/未下载；它更像“可下载/可启用的端侧 VLM 组件”或服务端下发控制，而非 APK 内置模型。

## 4. 关键调用链

### 4.1 VoiceAssist：设备能力读取

- `voiceassist_base.apk` `classes10.dex`
  - `Le21/a;->get(Context)` @ `0x116adc`：读取 `/data/user_de/<uid>/com.xiaomi.aiservice/taiyi/config/device_info.json` 并解析为 `e21.b`。
  - `Le21/a;->localMimoEnable(Context)Z` @ `0x1167dc`：仅当 `mimoDownloaded && support` 为真才返回 true。
  - `Le21/a;->supportMimo(Context)Z` @ `0x116964`：返回 `mimoDownloadable`。

### 4.2 VoiceAssist：模型路由（MimoAdapter）

- `voiceassist_base.apk` `classes23.dex`
  - `Lrm/a;` 静态字段：
    - `f = {"mimo-omni","xiaomi/mimo","xiaomi/mimo-v2.5","mimo","mimo-v2.5"}`
    - `g = {"mimo-pro","xiaomi/mimo-pro","xiaomi/mimo-v2.5-pro","mimo-v2.5-pro"}`
  - `isMimoModel(model)` @ `0x541d3c`：`model.contains("mimo", ignoreCase=true)`。
  - `normalizeMimoModelName(model)` @ `0x541d98`：`f` → `"mimo-omni"`，`g` → `"mimo-pro"`。
  - `a(config)` @ `0x541e20`：若 `sourceModelId==null`，将 `taiyi/mimo_lora_offline_xiaoai` 映射为 `mimo-omni/mimo-pro`（`mimo-pro` 时保留）。
  - `adaptConfig(config)` @ `0x541e6c`：若 provider=`taiyi` 且是 MiMo 模型，则：
    - temperature 默认 `4607182418800017408`（agent override 时保留原值）
    - topP 默认 `4606732058837280358`（agent override 时保留原值）
    - context window = `Integer.valueOf(131072)`
    - system prompt 追加 `<thinking-guide>...`
    - provider 改为 `"openai"`，model 改为 `mimo-omni/mimo-pro`
    - 日志 `"Model routed: ... → ..."` / `"Agent overrides preserved: ..."`
  - `contextTokens(model,default)` @ `0x541d50`：MiMo 模型返回 `1048576`。
  - `resolveConfigForModel(config,targetModel,hasAgentOverrides)` @ `0x5420b8`：MiMo 目标走 `adaptConfig`；非 MiMo 目标走 `xiaomi/openai` 兼容配置。
- `Ljj/a;`（MimoConfigHook）
  - `beforeAgent(context)` @ `0x449368`：记录原 model，`setLlmConfig(adaptConfig(...))`，日志 `"Model adapted: ... → ..."`。
  - `beforeModelCall(context,iteration,tools)` @ `0x449494`：每轮重新 `adaptConfig`；若 tools 非空且未强制清空，则恢复 tools。

### 4.3 AIService：device_info 与 mimo 状态

- `aiservice_base.apk` `classes.dex`
  - `Lv1/g;->e()` @ `0x4e8c74`：读取 `device_info.json`（损坏时重建全配置）。
  - `Lv1/g;->d(JSONObject)` @ `0x4e8dd4`：写 `device_info.json.tmp` 后替换 `device_info.json`。
  - `Lv1/g;->g(boolean,boolean,boolean)` @ `0x4e907c`：synchronized 更新 `mimo_downloadable/mimo_downloaded/mimo_latest`（日志 `"updateMimoStatus: ..."`）。
  - `Lq1/a;-><clinit>()` @ `0x4c4ac8`：`mimo_dev` 属于 `q1.a.d` 集合；`mimo_lora_offline_xiaoai` 作为 `MimoVlmService` 的 model id。
  - `MimoVlmService.a()` @ `0x200980`：进程 `com.xiaomi.aiservice.llmprocess:mimoVlm`，`isLLM=true`，API 列表含 `mimo_vlm`、`mimo_dev`、`mimo_lora_offline_xiaoai`、`mimo_lora_user_profile_clue`、`mimo_lora_user_profile_merge`、`mimo_lora_total_device`。
  - `AICoreProvider.a(AIRequest)` @ `0x1f6a04`：`mimo_dev` 是否 enabled 取决于 VoiceAssist 版本码 `>= 508002020`（日志 `"isVoiceAssistVersionSupport versionCode=..."`）。
  - `configuration/e.n()` @ `0x1f29f4`：`mimo_dev` 与 `sm_auditor` 联合 gating（任一 disabled 则 mimo_dev disabled）。
  - `syncTsbMimoStatus`：`La7/s;->run()` @ `0x12de2c` 与 `com.xiaomi.aiservice.settings.a2;->invokeSuspend(...)` @ `0x2049a0` 调用更新（失败日志 `"syncTsbMimoStatus failed: ..."`）。
  - `com.xiaomi.push.x5;->i(Context)` @ `0x264eec` 与 `Lq1/a;->b(boolean)` @ `0x4c4bdc` 也读写 `device_info.json`。

## 5. 证据表

| 证据 | 来源 | 含义 |
|---|---|---|
| `osbot.taiyi/config.json`：`llm.model_id="taiyi/mimo_lora_offline_xiaoai"`，`context_window=8192`，`max_output_tokens=1024`，`enable_thinking=false`，`scope=["debug"]`，`version=0.0.7` | APK assets + 已提取文件 | VoiceAssist 内置 agent 声明使用 Taiyi MiMo 离线模型 |
| `profile.json`：`signature="端侧太一模型路由验证"` | APK assets | 该 agent 是路由/验证用途，非通用生产入口 |
| `CVLM-DLA.mnn`：7,124,844 B，字符串 `images` / `output0` | APK assets `assets/model/` | 视觉/多模态小模型，不是 LLM 权重 |
| APK 无大型 LLM 权重；assets 最大模型仅 7.12 MB | `zipfile` 清单 | 端侧 MiMo 权重不在 APK 中 |
| `device_info.json`：`mimo_downloadable/downloaded/latest=false`，`support=true`，`device_model=yingtian` | lead 提供设备只读事实 | 当前设备支持但未下载/不可下载 |
| VoiceAssist `osbot.taiyi/config.json`（设备）：`llm.model_id=null` | lead 提供设备只读事实 | 设备上 agent 未绑定本地 MiMo 模型 |
| AIService `taiyi/model`：仅 ner/nlu/ocr/segment/video_segment，无 mimo/llm/vlm | lead 提供设备只读事实 | 设备上无 MiMo/LLM/VLM 权重目录 |
| `Le21/a.localMimoEnable()` 返回 `mimoDownloaded && support` | `classes10.dex` @ `0x1167dc` | 本地 MiMo 启用条件明确 |
| `MimoAdapter.adaptConfig()` 将 `taiyi` provider 的 MiMo 模型路由为 `openai` provider `mimo-omni/mimo-pro` | `classes23.dex` @ `0x541e6c` | 运行时路由到云端 MiMo，而非本地权重 |
| `MimoConfigHook.beforeAgent/beforeModelCall` 调用 `adaptConfig` | `classes23.dex` @ `0x449368` / `0x449494` | 每次 agent/model 调用前重新路由 |
| `contextTokens(MiMo)=1048576`，context window=131072 | `classes23.dex` @ `0x541d50` / `0x541e6c` | 云端大上下文模型特征 |
| `ai_process_list.json`：`mimoVlm` 进程 `isLLM=true`，API 含 `mimo_vlm/mimo_dev/mimo_lora_*` | APK assets | AIService 具备 MiMo VLM 服务能力/进程定义 |
| `MimoVlmService.a()`：model id `mimo_lora_offline_xiaoai` | `classes.dex` @ `0x200980` | MiMo VLM 服务以同名模型 id 注册 |
| `AICoreProvider.a()`：`mimo_dev` enabled 需 VoiceAssist 版本码 `>=508002020` | `classes.dex` @ `0x1f6a04` | 服务端/版本 gating，非无条件本地启用 |

## 6. 权重 / 运行时判定

| 问题 | 判定 | 证据强度 |
|---|---|---|
| APK 是否携带 MiMo 权重 | 否 | 高（assets 清单 + CVLM-DLA.mnn 仅 7.12MB） |
| 当前设备是否启用端侧 MiMo | 否 | 高（device_info flags 全 false + localMimoEnable=false + model_id=null） |
| VoiceAssist 文本问答是否端侧本地推理 | 否，当前为端侧路由到云端 MiMo | 高（MimoAdapter provider taiyi→openai，model mimo-omni/mimo-pro） |
| AIService 是否存在 MiMo VLM 组件 | 是，但仅进程/服务定义，当前不可下载/未下载 | 中（进程定义 + device_info flags false） |
| 精确下载 URL/文件名/权重格式 | 未在分析的 APK 中找到 | 中（Taiyi/AIService 下载框架存在，但本次未追踪到 MiMo 专属下载入口） |
| `taiyi/mimo_lora_offline_xiaoai` 是否有本地权重格式约定 | 未确认 | 低（命名含 lora/offline/xiaoai，但无权重文件或 loader 证据） |

## 7. 未证实的假设 / 缺口

1. **下载入口未定位**：AIService 内含 `AIDownload` / `IDownloadManager` / `DownloadManager` 与 `/download/taiyi`、`/taiyi_hash.json`，但本次未追踪到 MiMo 专属下载 URL、文件名、存储路径与校验逻辑。
2. **`mimo_dev` 与 `mimoVlm` 的实际加载器未分析**：仅确认服务注册与 gating；未确认是否加载 `.mnn`/`.bin`/`.gguf` 等格式，也未确认模型存放目录（可能是 `/data/user_de/.../taiyi/model/mimo*` 或插件目录）。
3. **VoiceAssist 中 `localMimoEnable/supportMimo` 的调用点未找到**：字符串仅在 `Le21/a` 自身出现，可能通过反射/属性访问或未在本版本启用；不能证明它们已被主流程使用。
4. **SpeechEngine 与 MiMo 无关**：未发现 MiMo/LLM 下载链；`asr_engine_mimo` 仅 VoiceAssist 侧字符串，SpeechEngine 未见对应实现。
5. **CVLM-DLA.mnn 的精确用途未确认**：仅从 tensor 名 `images/output0` 推断为视觉模型；未反编译其调用方。
6. **设备上 `model_id=null` 的写入方未确认**：可能是 AIService 版本 gating 或 agent 初始化逻辑；本次未追踪到写 null 的代码路径。

## 8. 最小只读验证建议（不触设备写入）

1. 在 AIService dex 中追踪 `mimo_downloadable` 的生产者：搜索 `put("mimo_downloadable"` / `mimo_downloaded` / `mimo_latest` 的 JSON 构造点，以及 `syncTsbMimoStatus` 的网络请求与响应字段。
2. 追踪 `AIDownload` / `IDownloadManager` 的 `start/download` 调用栈，确认 MiMo 下载 scene、URL、目标路径与文件名。
3. 在 VoiceAssist dex 中搜索 `localMimoEnable` / `supportMimo` 的反射或属性访问，以及 `model_id` 的读写与 agent 初始化。
4. 对比 AIService assets/manifest 中 `mimoVlm` 进程的 native library 依赖（`.so`），确认是否需要端侧推理运行时（MNN/Taiyi SDK）。
5. 若 lead 能提供设备只读文件：`/data/user_de/0/com.xiaomi.aiservice/taiyi/config/*`、`/taiyi_hash.json`、下载目录清单，可进一步确认权重格式与路径；本分析不自行连接设备。

## 9. 产物

- 新增：`notes/xmnpu-mimo-xiaoai-runtime-analysis.md`
- 未修改其它文件；未 push；未触设备。