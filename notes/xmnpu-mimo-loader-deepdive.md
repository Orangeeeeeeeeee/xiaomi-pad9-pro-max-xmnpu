# MiMo / Taiyi 运行时链路深挖（loader / 下载 / mimoVlm）
> 性质：独立研究记录（MiMo/小爱侧），不纳入 xmnpu 编译器验收结论。

> 仅主机离线静态分析，不触设备/adb/su，不下载网络模型，不改代码，不 push。  
> 工作树：`.worktrees/beam_mimo_runtime`，分支 `beam/mimo-runtime-analysis`，基线 `81fc62c`。  
> 前置笔记：`notes/xmnpu-mimo-xiaoai-runtime-analysis.md`。

## 1. 方法与环境

- 使用 `tools/mlvenv/bin/python` 的 androguard 4.1.4；`logging.disable(logging.CRITICAL)`；主证据为 androguard 反编译/xref，`strings`/`zipfile` 仅辅助。
- 对象：`aiservice_base.apk`（`com.xiaomi.aiservice` 4.2.17）、`voiceassist_base.apk`（`com.miui.voiceassist` 8.2.81.10409）。
- 本轮新增追踪：`AIDownload/IDownloadManager`、`syncTsbMimoStatus`、`mimoVlm` 进程、VoiceAssist `localMimoEnable/supportMimo`、`model_id`、`openai` provider。

## 2. 关键结论

1. **MiMo flags 的生产者已定位到下载完成回调**：AIService `DownloadEngine.n(scene,state,success,listener)` 在 scene 完成时：
   - `scene == "local_xiao_ai"` → `Lv1/g.g(true,true,true)`（把 `mimo_downloadable/downloaded/latest` 全置 true）。
   - `scene == "text_llm"` → `Lv1/g.g(config)`，其中 booleans 来自 `configuration/e.n()`（`mimo_dev` 与 `sm_auditor` 联合 gating）。
   因此 `mimo_downloadable/downloaded/latest` 不是 MiMo 专属下载状态，而是“本地 XiaoAI/文本 LLM 场景下载 + 配置 gating”的派生状态。
2. **支持的下载 scene 仅 3 个**：`q1.a.<clinit>` 定义 `a = {text_llm, local_xiao_ai, device_ai_memory_llm}`；`q1.a.e` 把 `local_xiao_ai` 映射到 API 集 `{llm_runtime, sm_auditor}`，把 `text_llm` 映射到 `{creation, vlm_lora_entity_relation_graph}`。未发现名为 `mimo` 的下载 scene。
3. **AIService APK 不含 MiMo 推理 native 库**：仅 `libshadowhook/libbytehook/libxcrash`；`MimoVlmService` 只是进程/服务描述符，未见模型加载器、权重路径或格式。`mimoVlm` 更像可由 LLMManager/进程框架拉起的 capability，而不是 APK 内置端侧推理。
4. **VoiceAssist `localMimoEnable/supportMimo` 无静态调用点**：字符串只出现在 `Le21/a` 自身；未找到反射/属性访问调用。它们在本版本 APK 中很可能未被主流程使用。
5. **`openai` provider 路径判定为 HTTP 云端，不是 AIService IPC**：`MimoAdapter.adaptConfig` 把 `taiyi` provider 的 MiMo 模型改为 `provider="openai"`、`model=mimo-omni/mimo-pro`；VoiceAssist 有 `OpenAIClient/OpenAIResponsesClient` 与 HTTP 端点，而 Taiyi SDK 的 `ILLMManager` IPC 仅对应原 `taiyi` provider。未发现 MiMo 专属 LLM base URL，使用 OpenAI-compatible HTTP 客户端与可配置 base URL。

## 3. 下载栈与 scene/URL/路径

- `AIDownload.c`（`com.xiaomi.taiyi.sdk.download.a` @ `0x292ee8`）：scene = `request.a`，校验 `AIVersion.isServiceSupport`，构造 `AIRequest` download request，绑定 `ServiceConnector`。它是通用下载器，不暴露 MiMo 专属 URL。
- `DownloadEngine.n`（`com.xiaomi.aiservice.download.n` @ `0x1fd908`）：scene 完成后更新 `device_info.json`；`q1.a.a(scene)` 判断 scene 是否支持；`q1.a.e.get(scene)` 提供 API 集。
- `q1.a.<clinit>`（@ `0x4c4ac8`）：`d = {creation, llm, vlm, mimo_dev}`；`e = {text_llm->{creation, vlm_lora_entity_relation_graph}, local_xiao_ai->{llm_runtime, sm_auditor}}`。
- `q1.a.b(boolean)`（@ `0x4c4bdc`）：更新 `local_ai_service_enabled` 并写 `device_info.json.support`。
- 本轮**未定位** MiMo 专属下载 URL/文件名/目标路径/校验；下载 URL 可能在服务端下发的 AIConfig 或 Taiyi SDK transfer 层，不在已分析 dex 的常量中。

## 4. mimo flags 生产者与 syncTsb 路径

- `syncTsbMimoStatus` 调用者：
  - `La7/s.run` @ `0x12de2c`：case 3 → `configuration/e.n()` → `Lv1/g.g(a,b,c)`。
  - `com.xiaomi.aiservice.settings.a2.invokeSuspend` @ `0x2049a0`：对比 Triple，变化时更新。
- `configuration/e.n` @ `0x1f29f4`：`mimo_dev` 与 `sm_auditor` 联合 gating；任一 disabled 则 `mimo_dev` disabled。
- `AICoreProvider.a(AIRequest)` @ `0x1f6a04`：`mimo_dev` enabled 还需 VoiceAssist 版本码 `>=508002020`，日志 `"isVoiceAssistVersionSupport versionCode=..."`。
- `Lv1/g.g` @ `0x4e907c`：synchronized 写 `mimo_downloadable/mimo_downloaded/mimo_latest` 到 `device_info.json`。
- 结论：当前 yingtian `mimo_* = false` 的可能原因是 `local_xiao_ai`/`text_llm` 场景未成功下载，或 `mimo_dev/sm_auditor` 配置 gating 未开启，或 VoiceAssist 版本码不满足。

## 5. mimoVlm 进程与 native 依赖

- `MimoVlmService.a()` @ `0x200980`：进程 `com.xiaomi.aiservice.llmprocess:mimoVlm`，`isLLM=true`，API：`mimo_vlm`、`mimo_dev`、`mimo_lora_offline_xiaoai`、`mimo_lora_user_profile_clue`、`mimo_lora_user_profile_merge`、`mimo_lora_total_device`。
- AIService APK native libs 仅 `libshadowhook.so`、`libbytehook.so`、`libxcrash*.so`；**无 MNN/Taiyi/LLM 推理库**。
- VoiceAssist APK native libs 含 `libMNN.so`（2.6MB）与 `libCVLM-DLA.so`（60KB），对应 `CVLM-DLA.mnn` 视觉模型；未发现 MiMo LLM native 依赖。
- 本轮未找到 `mimoVlm` 实际启动/加载器、模型目录或格式；`MIMOVLM` 字符串仅在 `MimoVlmService.a()` 出现。

## 6. VoiceAssist `localMimoEnable/supportMimo/model_id`

- `Le21/a.get` @ `0x116adc`：读 `/data/user_de/<uid>/com.xiaomi.aiservice/taiyi/config/device_info.json`。
- `localMimoEnable` @ `0x1167dc`：`mimoDownloaded && support`。
- `supportMimo` @ `0x116964`：`mimoDownloadable`。
- 全 dex 字符串搜索：`localMimoEnable`/`supportMimo` 仅出现在 `classes10.dex` 的 `Le21/a` 自身；未找到调用点或反射入口。本版本可能未启用。
- `model_id` 字符串出现在 `classes4/7/23/28`；`classes23` 的 `AgentLlmOverride/AgentDefinition` 仅把 `model_id` 作为 agent LLM override 字段。未找到设备上 `osbot.taiyi/config.json` 的 `model_id=null` 写入路径；null 可能来自 agent 初始化/服务端配置默认值。

## 7. `openai` provider 判定

- `MimoAdapter.adaptConfig` @ `0x541e6c`：provider `taiyi` + MiMo 模型 → provider `"openai"`，model `mimo-omni/mimo-pro`，context window `131072`，token 上限 `1048576`。
- VoiceAssist 存在 `OpenAIClient/OpenAIResponsesClient` 与 HTTP 端点 `/v1/chat/completions`、`https://api.openai.com/v1` 默认 base URL；provider `"openai"` 对应 OpenAI-compatible HTTP 路径。
- 原 `taiyi` provider 对应 Taiyi SDK `ILLMManager` IPC（`com.xiaomi.aiservice.llmmanager.LLMManagerService`）；adapter 改 provider 后不再走该 IPC。
- 未发现 MiMo 专属 LLM base URL；Mimo TTS/ASR 使用 `wss://api.mify.mioffice.cn`，与文本 LLM 路径分离。
- 判定：**VoiceAssist 文本 MiMo 是端侧路由到云端 OpenAI-compatible HTTP 服务**，不是 AIService 本地 IPC，也不是端侧权重推理。

## 8. 仍未确认 / 最小只读验证清单（由 ds 执行）

1. 服务端/配置侧：追踪 `AIConfig` 中 `mimo_dev/sm_auditor` 的下发与 `local_xiao_ai/text_llm` scene 下载触发条件；确认是否需要特定 VoiceAssist 版本码 `>=508002020`。
2. 下载链：在 AIService 中追踪 `DownloadEngine.j/k` 的 scene 注册、URL、目标路径、文件名与 hash；检查 `/taiyi_hash.json`、`/download/taiyi`、下载目录。
3. 权重：设备只读列出 `/data/user_de/0/com.xiaomi.aiservice/taiyi/model`、`plugin`、`/data/user/0/com.xiaomi.aiservice/files`，确认是否存在 `mimo*` 目录或新格式权重。
4. 进程：只读检查 `mimoVlm` 进程是否启动、加载的 `.so`/模型路径、日志；确认是否需要 root/SELinux 访问。
5. VoiceAssist：只读检查 agent config 的生成/覆盖逻辑与 `model_id=null` 的来源；确认 `localMimoEnable` 是否通过反射/属性访问。
6. 对比 SpeechEngine：确认其 `asr_engine_mimo` 字符串是否对应独立实现，避免误判为 MiMo LLM。

## 9. 产物

- 新增：`notes/xmnpu-mimo-loader-deepdive.md`
- 未修改其它文件；未 push；未触设备。