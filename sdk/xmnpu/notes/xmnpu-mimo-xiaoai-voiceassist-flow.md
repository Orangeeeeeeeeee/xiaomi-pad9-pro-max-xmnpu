# 端侧小爱（osbot.taiyi）在 VoiceAssist APK 中的入口与触发链 — 静态分析
> 性质：独立研究记录（MiMo/小爱侧），不纳入 xmnpu 编译器验收结论。

> Q36 · 主机离线只读分析 · 不触设备/adb/su/NPU · 不 push · 仅新增本文件
> 基线 `3ad1cb4`，分支 `qwen/mimo-voiceassist-flow`。所有结论来自静态反汇编，未连设备。

## 0. 审计对象 / 版本 / SHA256

| 文件 | 包/版本 | 大小 | SHA256 |
|---|---|---|---|
| `/tmp/xmnpu_mimo_xiaoai/voiceassist_base.apk` | com.miui.voiceassist 8.2.81.10409（versionCode 508002081） | 254,233,509 B | `18eb93ec3b439aa9aa014fe7346207bd55d803a1d384fbb9242ed6c19f32c14f` |
| `/tmp/xmnpu_mimo_xiaoai/aiservice_base.apk` | com.xiaomi.aiservice 4.2.17 | 13,019,846 B | `10ec6ba09757cb33b9b1e1fe0f2caaaf8063fedd3bb545b878d1174f10eebafe` |
| `/tmp/xmnpu_mimo_xiaoai/MIUIXiaoAiSpeechEngine.apk` | com.xiaomi.mibrain.speech 1.6.5 | 32,525,965 B | `203b4404c35e1a40fcb22e75608dbe54e4a54d6e0d5ab5efa0c0c6c73521e205` |

VoiceAssist：minSdk 26 / targetSdk 33，32 个 dex，无 feature splits；主 Activity `com.xiaomi.voiceassistant.MainActivity`；关键服务 `com.aios.osbot.external.{ExternalAgentService,OSbotSpeechService,ExternalAsrService,CliCommandService}`、`com.aios.osbot.event.{TaskForegroundService,OSbotMessengerService}`。

## 1. 方法（命令 / 文件）

- 解包 32 个 dex 与 assets 到 `/tmp/q36_scratch/{dex,assets}/`（APK 只读，未修改）。
- `tools/mlvenv/bin/python` + androguard 4.1.4：类/方法/字段枚举、`get_instructions()` 反汇编、const-string 归因扫描。
- 逐 dex `strings -n 5` 关键词扫描（mimo/taiyi/osbot/localMimo/supportMimo/offline/airplane）。
- 归因扫描脚本：`an23.py`、`attr23.py`（classes23）、`attr1028.py`（classes10/28）、`find_ht.py`（定位 Lht/a）、`find_taiyi_ref.py`（osbot.taiyi 引用）。
- 定向反汇编：`dis23.py`（方法清单）、`dis_sel*.py`、`dis_offline.py`。输出留存 `/tmp/q36_scratch/{out23.txt,attr23.txt,attr1028.txt,dis23_methods.txt,dis_taiyi.txt,dis_scope*.txt,dis_offline.txt}`（可复核，未入库）。

## 2. 逐步证据

### 2.1 builtin agent 的注册 / 发现（osbot.taiyi 如何被加载）

- **AgentRegistry = `Lrj/o0;`（classes23，R8 混淆）**。`loadAll()` 经 `j()`/`k()` 两源加载，日志 `"AgentRegistry | Loaded N agents (M builtin)"`。
- builtin 加载器 `Lrj/o0;->i(String agentId)`：拼资源路径 `"agents/" + agentId + "/config.json"` → `Lxr/a0;->openAsset()`（AssetManager 包装）→ UTF-8 读文本 → `AgentDefinition.serializer()`（kotlinx.serialization）解码；再经 `u()`（→`Lyi/q$a`，prompt/target 解析）、`n()`（合并/覆盖）、enabled 覆盖表 `j:Map<agentId,Boolean>`（用 `AgentDefinition.copy$default` 覆写 enabled）、头像解析 `Ltu/b0;->resolveSafe()`，构造 `Lrj/d0;`（Agent 实例）。失败日志 `"AgentRegistry | Failed to load builtin agent from assets/{id}"`。
- **AgentConfigManager = `Lrj/f;`（classes23）**。`extractAssetsIfNeeded$runtime()` → `e("agents", dir)`：`listAssets("agents")`→`mkdirs`→逐文件 `d(file,dir,name)` 落盘到应用数据目录；失败日志 `"AgentConfigManager | Failed to extract agents assets"`。即 APK `assets/agents/` 首启解包到 data 目录。
- `registerAgentToDir(AgentDefinition, Continuation)`、`unregisterAgentDir`、`updateAgentConfig(String, AgentDefinition, Continuation)`、`updateAgentPrompt`、`setOnReload/getOnReload`（重载回调）。
- 目录解析 `Lrj/l0;`（AgentDirResolver）：`appDataDir/a2aDataDir/externalAgentDir/externalAgentsDir/peekAssetsAgentType`。

### 2.2 `scope:["debug"]` 的含义与可见性

- 全 32 dex 中 `AgentDefinition->getScope()` **唯一调用方**是 `Lqj/t;->j(Lrj/d0;)Lqj/a;`（classes23）：把 agent 的 id/name/displayName/summary/searchHint/description/tags/**scope**/profile.signature/expertise/welcomeOptions/capabilities 编入检索文档（`Lqj/t;->k(list, category, field, values, …)`），scope 归入 **category=`"taxonomy"`, field=`"scope"`**。即 scope 是 agent 检索/路由的**分类标签**，不是硬可见性开关。
- UI 列表过滤与 scope 无关：`Lrj/o0;->getAllForUI()` 按 `AgentDefinition.getHasStandalonePage()` 过滤；`getCallableAgents$runtime()` 按 `getEnabled() && isCallable()` 过滤。
- osbot.taiyi 配置：`type=builtin`、`execution_mode=sub`、`max_agent_depth=1`、无 standalone page 字段 → **不是顶层独立 agent**，只能被主 agent 派发（sub）。`scope=["debug"]` 将其标记为 debug/测试分类。
- 结论（推断）：普通用户查询（taxonomy scope=general）不会路由到 osbot.taiyi；它面向 debug/测试入口与离线场景，UI  agent 列表默认不展示。依据：scope 仅入检索索引 + sub/builtin + 无 standalone page。

### 2.3 触发"端侧小爱"的开关 / 场景（飞行 / 断网 / 无网）

- **会话层触发 = `Lq61/e;`（classes13，MiClawConversationManager）**。`mergeOfflineContextIfReturningToMain(Continuation)`：取 active agent（`h:AtomicReference<Pair>`，getFirst()=agentId），与 `"osbot.taiyi"` 比较（`Intrinsics.areEqual`），日志 `"MiClawConversationManager | mergeOfflineContextIfReturningToMain: previous=…"`；从 taiyi 返回 main 时经 `v(Pair,Pair,Cont)` 合并离线上下文。`E(Pair,Cont)`：active=="osbot.taiyi" 且新 agent 为主 agent（`Le21/f;->isMainAgent()`）→ 切回 `"osbot.main"` 并合并。即**离线时 active agent 切到 osbot.taiyi，恢复联网后合并回 osbot.main**。
- 离线场景字符串（classes28，`com.aios.osbot.memory.claw.search`）：`"<network unavailable, skip intent router, use offline sources>"`、`"hint=airplane mode or no connectivity, fast-fail"`、`"Ensure Airplane Mode is disabled"`、`SearchOrchestrator$searchOffline`、`OfflineLocalCompactor.kt`、`clawmemory_memorygate_OfflineMemoryGate`、`OfflineBudget(local=`。
- **设备能力门控 = `Le21/a;`（classes10，AIDeviceConfig）**：`get(Context)→Le21/b;`（解析 device_info：mimo_downloadable/mimo_downloaded/mimo_latest/support/deviceModel/aiServiceVersion/miclawVersion）。`localMimoEnable(Context)Z` ≈ `getMimoDownloaded() && getSupport()`，日志 `"AIDeviceConfig | localMimoEnable result=…, mimoDownloadable=…, mimoDownloaded=…, support=…"`；`supportMimo(Context)Z` 基于 `getMimoDownloadable()`。即**端侧小爱可用 = 设备支持(support) 且 模型已下载(mimoDownloaded)**。
- 对照 lead 设备 device_info.json（support=true, downloadable/downloaded/latest=false）→ `localMimoEnable=false`：该设备未下载端侧模型，端侧小爱模型不可用（会回退，见 §2.6）。

### 2.4 `llm.model_id` 默认值的使用 / 覆盖；设备为何为 null

- **Taiyi 路由 = `Lum/f;->start()`（classes23，TaiyiLifecycleManager）**：`Lqm/c;->setTaiyiClient(Lqm/e;)` 后，向模型注册表 `Ltm/b;->register(ModelConfig)` 注册两个端侧模型：
  - `ModelConfig("taiyi/mimo_lora_offline_xiaoai", provider="taiyi", model="mimo_lora_offline_xiaoai", …, label="端侧", tags=["taiyi"], ctx=1848, …)`
  - `ModelConfig("taiyi/mimo_dev", "taiyi", "mimo_dev", …, "端侧", ["taiyi"], 1848, …)`
  置 ready 标志 `g`，日志 `"TaiyiLifecycle | Taiyi route ready"`（重复调用记 `"Route already ready, skipping"`）。agent 配置 `llm.model_id="taiyi/mimo_lora_offline_xiaoai"` 即匹配此注册模型。
- **MimoConfigHook = `Ljj/a;`（classes23）**：`Lij/g;->configure(Lhj/e;)V`（LLM 路由配置）仅当 `Lrm/a;->isMimoModel(model)` 为真时把 `Ljj/a` 加入 agent/model-call 钩子列表；`Ljj/a;->beforeAgent()` 调 `Lrm/a;->adaptConfig(llmConfig)` 适配模型并 `ctx.setLlmConfig(...)`，日志 `"MimoConfigHook | Model adapted: {old} → {new}"`。即 model_id 在运行期经 MimoAdapter 规范化/适配。
- 设备 config.json `model_id=null` 的成因（静态无法定论，按证据排序的假设）：
  1. **版本偏斜**：data 目录 config.json 由旧版 APK 解包/早期流程生成（model_id 为 null），`extractAssetsIfNeeded` 对已存在文件不覆盖 → APK 升级后旧 null 残留（当前 APK 资源默认有值）。
  2. **云控/agent 同步或 A2A 远程快照写入**：`updateAgentConfig` 对 builtin 有保护（`"AgentConfigManager | Cannot update config of builtin agent '{id}', use updateAgentPrompt instead"`，仅 prompt 可改），但 A2A 远程快照 `Lyi/l;->parseRemoteAgentSnapshot$runtime` / agent 包下载等外部流程可能绕过该保护写 config；若服务端未给该设备下发 taiyi model_id，则同步为 null。
  3. **有效配置视图**：设备侧所见为运行期合并/云控覆盖视图，因设备未开通端侧 MiMo（downloaded=false）而 model_id 解析为 null。
  依据：builtin 保护只在 updateAgentConfig；device_info downloaded=false 与"无本地模型→null"一致。需设备/云控侧确认（超出静态范围）。

### 2.5 mimo / taiyi 关键词的 dex 引用图（混淆类 → 推断真名）

classes23 运行时类被 R8 混淆，序列化/AIDL 数据类保留真名（AgentDefinition/AgentLlmOverride/AgentType/AgentExecutionMode/ExternalAgentService/llm.router.ModelConfig 等）。映射：

| 混淆类 | 推断角色 | 关键方法/字符串 | dex |
|---|---|---|---|
| `Lrj/i0;` | AgentManager | `processUserInput$default/processAndCollect$default/execute/createChat/deleteAgent` | 23 |
| `Lrj/f;` | AgentConfigManager | `extractAssetsIfNeeded/registerAgentToDir/updateAgentConfig/updateAgentPrompt` | 23 |
| `Lrj/o0;` | AgentRegistry | `loadAll/get/isBuiltinAgent/getBuiltinAgentIds/getAllForUI/getCallableAgents/i(builtin加载)` | 23 |
| `Lrj/k1;` | AgentExecutor | `execute$default`，调 `Lrm/a;->isMimoModel` | 23 |
| `Lrm/a;` | **MimoAdapter** | `normalizeMimoModelName/isMimoModel/adaptConfig/resolveConfigForModel/resolveModel/contextTokens/getDebugThinkingOverride` | 23 |
| `Lum/f;` | TaiyiLifecycleManager | `start/initialize`，注册 ModelConfig，`setTaiyiClient` | 23 |
| `Lum/h;` | TaiyiLlmClient | `streamCompletion/c()/getDefaultHost/asTaiyiTaskException/buildComplianceError` | 23 |
| `Lum/p;` | TaiyiLlmClientImpl（SDK 桥） | `postChat/ensureInit/toSdkChatRequest→ChatRequest/SmAuditorAbility/probeAvailableHosts/getSupportedModels` | 23 |
| `Lqm/c;` / `Lqm/e;` | TaiyiClientHolder / 接口 | `setTaiyiClient/awaitTaiyiClient/taiyiClientReady/streamCompletion` | 23 |
| `Lsk/q;` | AppInitializer | `initialize`（Taiyi 路由失败→`"CTA fallback will retry"`；`"Failed to initialize AgentManager"`） | 23 |
| `Lsk/p3;` | LegacyFileMigration | `"agents/sub_agents_config.json"` | 23 |
| `Lij/g;` | LLM 路由/configure | `configure`（isMimoModel→注册 MimoConfigHook） | 23 |
| `Ljj/a;` | **MimoConfigHook** | `beforeAgent/afterAgent/beforeModelCall/…`，`"MimoConfigHook"` | 23 |
| `Lht/a;` | agent id 判定 | `isTaiyiAgent(String)Z` ≡ `"osbot.taiyi"` | 28 |
| `Lep/j;` | 文本生成 | `generateText/o()`，调 `Lrm/a;->isMimoModel` | 28 |
| `router/y0;`/`y0$f` | 模型路由 | `tierToModel`，`"mimo-omni"` | 28 |
| `Le21/a;`/`Le21/b;` | AIDeviceConfig/能力数据 | `localMimoEnable/supportMimo`；`mimoDownloadable/Downloaded/Latest` | 10 |
| `Le21/f;` | agent 助手 | `isMainAgent(String)` | 10 |
| `Lq61/e;` | MiClawConversationManager | `mergeOfflineContextIfReturningToMain/E/setAgentId/activeAgentId/recoverCloudSession` | 13 |

模型名串：`mimo-claw`、`mimo-omni`、`mimo-lite`、`mimo-v2.5`、`mimo_pro`、`mimo_lora_offline_xiaoai`、`mimo_dev`、`xiaomi/mimo(-pro)`、`xiaomi/mimo-v2.5-tts-streaming-beta`。设备标志（classes10）：`localMimoEnable/supportMimo/mimoDownloadable/Downloaded/Latest`（device_info 键 `mimo_downloadable/downloaded/latest`）。

### 2.6 VoiceAssist ↔ AIService / Taiyi SDK 桥接与回退

- **Taiyi SDK（classes8）**：`com.xiaomi.taiyi.sdk.llm.ipc.{ILLMClient,ILLMManager,ILLMService}`、`download/AIDownload`、`base/data/{AIModel,AIPlugin,AIRes,AIHost,AIName,AIConfig,AIDetail}`、`transfer/data/AITransfer`、`api/smauditor/SmAuditorAbility`、`Lq01/b;`=LlmKit；路径串 `"/data/user_de/0/com.xiaomi.aiservice/taiyi"`（Taiyi 数据目录在 AIService 下）。
- 桥：`Lum/p;`（TaiyiLlmClientImpl）构造 `com.xiaomi.taiyi.sdk.llm.data.{ChatRequest,TaskProtocol}`，`ensureInit/postChat`，经 `SmAuditorAbility` 内容审计，`probeAvailableHosts/getSupportedModels`；`Lum/h;`（TaiyiLlmClient）`streamCompletion` 经 `Lum/m`（bridge）+`Lum/c`（optimizer）；`Lqm/c;` 持有/await client。Taiyi SDK IPC（ILLMService）对接 AIService 侧 `com.xiaomi.aiservice.llmprocess.MimoVlmService`（进程 `com.xiaomi.aiservice.llmprocess:mimoVlm`，注册 `mimo_lora_*` API，见 aiservice_base.apk 与 lead 背景 ai_process_list.json）。
- **模型不可用回退**：`Lsk/q;->initialize` 中 Taiyi 路由失败仅记 `"Failed to initialize Taiyi route; CTA fallback will retry"`（非致命，重试）；`Lsm/g$c;->toString()` 含 `"FallbackToModel(fallbackModel="`（LLM 层回退到备用模型的状态）；classes23 配置合并 `"MD/JSON merge failed, fallback CLOUD_FIRST"`、`"Cleaned admin-offline cloud skill"`、`ADMIN_OFFLINE/DEVICE_OFFLINE/CLOUD_FIRST`；离线 `"network unavailable, skip intent router, use offline sources"`。即本地 MiMo 不可用（未下载/localMimoEnable=false）时回退云端（CLOUD_FIRST）或重试 Taiyi 路由，并用离线源/离线记忆兜底。

## 3. 触发条件模型图

```
[首启] assets/agents/osbot.taiyi/config.json --extractAssetsIfNeeded(Lrj/f)--> data/agents/osbot.taiyi/config.json
[加载] AgentRegistry(Lrj/o0).loadAll --i(id)--> openAsset agents/{id}/config.json --serializer--> AgentDefinition(scope=[debug],sub,builtin)
[路由] TaiyiLifecycle(Lum/f).start --register--> ModelConfig taiyi/mimo_lora_offline_xiaoai(端侧) + taiyi/mimo_dev ; setTaiyiClient
[门控] Le21/a.localMimoEnable = mimoDownloaded && support(device_info)   supportMimo = mimoDownloadable
[触发] 断网/飞行 --> MiClawConversationManager(Lq61/e) active agent := osbot.taiyi (sub, 离线源)
[适配] isMimoModel(model)==true --> MimoConfigHook(Ljj/a).beforeAgent --adaptConfig--> Model adapted: X→Y
[回退] 模型不可用 --> Lsk/q "CTA fallback will retry" / FallbackToModel(Lsm/g) / CLOUD_FIRST / offline sources
[恢复] 联网 --> active osbot.taiyi→osbot.main, mergeOfflineContextIfReturningToMain 合并上下文
```

## 4. 未解问题 / 与 AIService 侧分工边界

- 设备 config.json `model_id=null` 的确切写入方（版本偏斜 / 云控同步 / A2A 快照 / 有效视图）静态不可定论；需设备侧文件时间戳与云控下发记录。
- `scope=["debug"]` 在检索/派发侧的精确过滤逻辑（router 如何按 taxonomy.scope 选 agent）未完全展开（仅定位到 Lqj/t 索引与 Lq61/e 会话切换）。
- Taiyi SDK IPC（ILLMService）与 AIService `MimoVlmService` 的具体绑定（进程间连接、AIDownload 下载 mimo 权重的触发）在 VoiceAssist 侧只见 SDK 接口，实现在 AIService/系统侧（本任务只读，未深入 AIService dex 内部）。
- 端侧 MiMo 权重下载（mimoDownloadable→downloaded）的下载器/触发在 AIService（AIDownload）侧，VoiceAssist 仅读 device_info 能力位。
- 与 AIService 分工边界（推断）：VoiceAssist = agent 注册/会话/路由/钩子/UI；AIService = LLM 进程（mimoVlm/MimoVlmService）、模型下载（AIDownload）、能力位（device_info）；Taiyi SDK = IPC 桥。

## 5. 限制

- 纯静态分析（androguard 反汇编 + 字符串/归因扫描），**未触设备、未运行、未抓日志**；运行期行为（云控下发、实际路由）未验证。
- 混淆类→真名为基于字符串/调用关系的推断，已注明不确定处。
- 未合入其他笔记（Q35 权重结论、AIService 侧 ai_process_list 证据引自 lead 背景）；未修改代码/文档/SDK；APK 只读未改；未拉新设备数据。
- 证据脚本与输出留存 `/tmp/q36_scratch/`（临时，未入库），可按 §1 命令复现。