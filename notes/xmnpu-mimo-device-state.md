# 小米平板 9 Pro Max 端侧 MiMo / 小爱设备状态只读核查
> 性质：独立研究记录（MiMo/小爱侧），不纳入 xmnpu 编译器验收结论。

- 日期：2026-12-28 23:08–23:10（+08:00）
- 执行：ds-mimo-device（ds4.1 子代理，只读任务）
- 设备：`192.168.233.158:5555`，Xiaomi Pad 9 Pro Max（`M367FC` / `yingtian`），build `CP2A.260605.016`（Android 17）
- 性质：**纯只读元数据核查**；未写入/删除设备任何文件，未 push/pull，未安装/卸载、未重启、未运行 NPU 探针、未读取用户对话/短信/相册/日志正文。

## 0. 结论速览

| 项目 | 结果 | 证据类型 |
|---|---|---|
| 设备健康 | 全程在线、root 正常、boot_id 未变 | 已验证事实 |
| `device_info.json` 的 MiMo 状态 | `mimo_downloadable=false`、`mimo_downloaded=false`、`mimo_latest=false`、`support=true` | 已验证事实 |
| `taiyi_hash.json` | 未找到（aiservice/voiceassist 数据目录及 `/data/local/tmp` 均无） | 已验证事实（负结果） |
| `osbot.taiyi/config.json` 的 `model_id` | `null` | 已验证事实 |
| 设备上是否已有 MiMo 模型文件 | **无**（仅名称匹配到 `/data/local/tmp/npu/libmimodelsecurity.so`，属既有 NPU 逆向库，非 MiMo 大模型权重） | 已验证事实 + 推断 |
| taiyi 模型/插件 | 6 个模型目录、14 个插件目录，均为 NER/NLU/OCR/分镜/视频分割等 CPU/NPU 小模型（`.onnx`/`.minn`） | 已验证事实 |
| 运行进程 | 仅有 `com.xiaomi.mibrain.speech`、`com.xiaomi.aiservice`、`com.miui.voiceassist(:core)`；无 `llmprocess`/`mimoVlm`/`taiyi` 进程 | 已验证事实 |
| aiservice 下载残留 | 存在 `download_db`（12-04，4 KB + 41 KB WAL）与 `mirim_lock_state`；未发现 mimo/llm 文件 | 已验证事实（未打开 DB 内容） |
| `device_info.json` 更新时间 | 2026-12-24 08:19:46.778，与 `update_time=1798071586781`（08:19:46.781）一致；APK 安装/更新在 12-01 / 12-03，不同步 | 已验证事实 + 关联推断 |

## 1. 设备健康、锁与执行方式

所有 adb/su 命令均通过设备端锁串行执行（每次一个 `adb shell`，内部持有 flock）：

```bash
ADB="adb -s 192.168.233.158:5555"
$ADB shell "su -c '({ flock -x 9; <只读命令>; } 9< /data/local/tmp/fsr4_npu/.devlock)'"
```

前后核对（host `get-state` + 设备内 `id/boot_id/getprop`）：

| 时点 | adb get-state | `su -c id` | boot_id | model/build |
|---|---|---|---|---|
| 23:08:24（开始） | `device` | `uid=0(root) ... context=u:r:ksu:s0` | `26dedf3e-08ea-45fa-84f7-a615a0c1101a` | `M367FC` / `CP2A.260605.016` |
| 23:09:41（末次设备内核对） | `device` | 同上 | 同上（未变） | 同上 |
| 23:10:27（结束） | `device` | —（未再进设备） | — | — |

- 锁文件：`/data/local/tmp/fsr4_npu/.devlock`，0 字节，权限 `666`，mtime `2026-12-28 22:11:52.855 +0800`（核查期间未变化）。
- 持锁检查：`ls -l /proc/[0-9]*/fd | grep devlock` 仅见本次只读命令链自身的 4 个 fd；`ps -A` 中无 `xmnpu|fsr4|runner|npu_test|probe` 相关 NPU 运行进程。
- 未观察到异常输出、超时或 root 丢失；**未做任何写操作**。

## 2. `/data/user_de/0/com.xiaomi.aiservice/` 与 `taiyi/`

### 2.1 一级结构

```
/data/user_de/0/com.xiaomi.aiservice/       drwx---r-x  u0_a102:u0_a102  2026-12-01 10:58
├── cache/                                  (空)
├── code_cache/                             (空)
└── taiyi/                                  drwx---r-x  2026-12-01 10:58
    ├── config/                             drwx---r-x  2026-12-24 08:19:46.778
    │   └── device_info.json                -rwx---r-x  259 B  2026-12-24 08:19:46.778
    ├── model/                              drwx---r-x  2026-12-01 10:58
    └── plugin/                             drwx---r-x  2026-12-01 10:58
```

### 2.2 `config/device_info.json`（完整读取，仅 259 B 元数据）

- stat：`regular file | 259 B | mtime 2026-12-24 08:19:46.778 +0800 | mode 705 | u0_a102:u0_a102`
- sha256：`c9942e23521503dfbc568d6537c584fe8e2584139cd6b55656a2f2945205212b`
- 内容：

```json
{
  "ai_service_version_name": "4.2.17_7dc5946_261029_cn",
  "ai_service_version_code": 402017,
  "mimo_downloadable": false,
  "mimo_downloaded": false,
  "mimo_latest": false,
  "support": true,
  "device_model": "yingtian",
  "update_time": 1798071586781
}
```

- `update_time` 换算（host `date -d @1798071586.781`）：`2026-12-24 08:19:46 +0800` / `2026-12-24 00:19:46 UTC`，与文件 mtime 仅差 3 ms。
- 其中 `ai_service_version_name/code` 与已安装的 `com.xiaomi.aiservice` 更新版一致（见 §6）。

### 2.3 名称检索（负结果）

在 `taiyi/` 下对 `*hash*`、`*download*`、`*mimo*`、`*llm*`、`*vllm*` 做 `find -iname`：**0 命中**。
在 aiservice（user/0 与 user_de/0）、voiceassist（user/0 与 user_de/0）及 `/data/local/tmp` 下查找 `taiyi_hash.json`：**0 命中**。

### 2.4 `model/` 清单（6 个模型目录，mtime 均为 2026-12-01 10:58:36 附近）

| 模型目录 | 关键文件 | 大小（B） |
|---|---|---|
| `ner_model_travel_cpu/12` | `ner_10M_opset18_0918_cpu_dynamic_int8.onnx`；`tokenizer.json`(460,505)、`vocab.txt`(130,746)、`utilDicts/*` | 10,455,341 |
| `nlu_intent_model_cpu/2` | `intent_nlu_260610_dynamic_int8.onnx`；`vocab.txt`(109,540)、labels | 8,945,865 |
| `segment_model_npu_xring_o3/3` | `seg.minn`（NPU） | 4,640,908 |
| `video_segment_model_xring_o3/3` | `video_seg_F3_planB_20251204_qdq_sim_xnn2_1_5_json.minn`（NPU） | 62,577,036 |
| `nlu_intent_ime_model/3` | `intent_nlu_ime_int8.onnx`；`vocab.txt`(109,540) | 8,966,319 |
| `ocr_model_f3/2` | `minns/`（7 个 `.minn`：jp_ch/korean/latin_b1/ocr_det/ocr_hindi/ori_lan/pageOriDet）、`models/`（9 个 `.onnx`）、`labels/`（14 个词表）、`config.txt`(2,610) | 单文件 1.36–11.28 MB |

### 2.5 `plugin/` 清单（14 个插件目录，mtime 均为 2026-12-01 10:58:35–36；oat 文件 12-10）

`wechat_privacy/6`、`ner_travel_pligin_cpu/20`、`nlu_intent_cpu/3`、`framework_compat/5`、`lac/5`、`segment_v3_npu/4`、`schedule/5`、`video_segment_xring_o3/5`、`nlu_intent_ime_plugin/4`、`ner/1`、`framework_f3/6`、`wps/1`、`ocr_f3/5`、`ocr/1`。

每个插件含 `plugin-*.apk`（11 KB–12.5 MB）与 `lib/arm64-v8a/*.so`。观察到的运行时库：`libonnxruntime.so`（17.5–18.2 MB）、`libpaddle_light_api_shared.so`（4.46 MB）、`libmace_wrapper.so`（2.99 MB）、`libnova.so`（4.86–5.14 MB）、`libmiaimatting_v3_nova.so`、`libSEGModel.so`、`libmiocr.so`、`libtensorflowlite.so`（仅 wechat_privacy 插件）。
**未见** llama.cpp / MNN-LLM / vLLM / MiMo 等 LLM 推理运行时或权重。

## 3. `/data/user/0/com.miui.voiceassist/`

### 3.1 `files/agents/osbot.taiyi/config.json`

- stat：`regular file | 1800 B | mtime 2026-12-27 18:14:51.087 +0800 | mode 600 | u0_a126:u0_a126`
- sha256：`e45936747af13fba55654939e73fe414cf7f7c7fad423aa556641782448cebd1`
- 仅提取字段：`"model_id": null`
- 同目录 `profile.json`(501 B)、`prompt.md`(2,382 B) mtime 均为 2026-12-27 18:14，**未读取内容**（用户/agent 内容）。
- 目录结构：`files/` 顶层 mtime 2026-12-28 17:19；`agents/` 下共 38 个 agent 子目录（含 `osbot.main`、`osbot.chat`、`osbot.taiyi`、`com.miui.notes-*`、`a2a_*` 等）；`agents/` 目录 mtime 与 `osbot.taiyi/` 下文件 mtime 为 2026-12-27 18:14，与 `files/profileInstalled`（mtime 2026-12-27 18:14）同分钟。

### 3.2 `files/` 一级目录与下载目录

- `files/` 下 `ls` 总计 16,819 KB（约 16.4 MB）；最大条目为 `memory_activity_guide_video.mp4`（10,485,579 B），其余文件/目录均 ≤ 2 MB（`du -sm` 舍入后多为 1）。
- 顶层含：`agents/`、`CloudKit/`、`DeviceProfile/`、`a2a/`、`abtest/`、`datastore/`、`debug/`、`global_context_vars/`、`mcp/`、`memory/`、`memory_config/`、`memory_vector/`、`milink/`、`mmkv/`、`onetrack/`、`perf/`、`perfUploading/`、`privacypolicy/`、`profiles/`、`prompts/`、`security/`、`skills/`、`smartAlarm/`、`tombstone/`、`tool_recommend/`、`xiaomihome/` 等。
- **下载目录**：无名为 `download*` 的顶层目录；存在 `CloudKit/Download/`（`find -type f` 计 **0 个文件**，`du -sm` 1 MB）与 `CloudKit/Upload/`（1 MB）。
- 名称检索 `*mimo*`、`*llm*`（voiceassist 目录）：**0 命中**。
- `memory_vector/` 下有 `memory_flat.bin`、`daily_hnsw.bin`（用户记忆向量索引，非模型权重；未读内容）。

## 4. `/data/user/0/com.xiaomi.aiservice/`

### 4.1 一二级目录

```
/data/user/0/com.xiaomi.aiservice/          drwx------ u0_a102  2026-12-01 10:58
├── cache/oat_primary/
├── code_cache/
├── databases/                              mtime 2026-12-04 08:42
│   ├── download_db                         4096 B  mode 660  2026-12-04 08:42:01.902
│   ├── download_db-wal                     41232 B mode 600  2026-12-04 08:42:01.902
│   └── download_db-shm                     32768 B mode 600  2026-12-20 21:11:37.361
├── files/                                  mtime 2026-12-17 08:32
│   ├── mirim_lock_state                    1 B     mode 600  2026-12-23 10:00:27.613
│   ├── onetrack/、perf/、perfUploading/、tombstone*/（空）
│   ├── profileInstalled(24 B, 12-17 08:32)、profileinstaller_profileWrittenFor_lastUpdateTime.dat(8 B, 12-03 17:25)
│   ├── taiyi_plugin_data/{ocr_f3/5, nlu_intent_cpu/3, ner_travel_pligin_cpu/20}/（均空）
│   └── taiyi_plugin_persist/{ocr_f3, nlu_intent_cpu, ner_travel_pligin_cpu}/（均空）
└── shared_prefs/                           mtime 2026-12-28 22:50
```

- `cache/download_db.lck`：0 B，mode 600，mtime 2026-12-20 21:11:37.361。
- `databases/download_db*` 未打开内容（避免读取下载记录/用户信息）；仅按文件名与 stat 记录为“下载数据库残留”。

### 4.2 名称检索

- `find ... -iname "*mimo*" -o -iname "*llm*" -o -iname "*download*"`：仅命中上述 `download_db*` 文件；无 mimo/llm 文件。
- `files/` 与 `taiyi_plugin_*` 中无模型权重文件；`taiyi_plugin_data/persist` 为空目录结构。

## 5. 已安装相关包（`pm path` + `dumpsys package` 版本字段）

| 包名 | 生效 APK（`pm path`） | versionName / versionCode | firstInstallTime | lastUpdateTime | APK 文件 mtime / 大小 |
|---|---|---|---|---|---|
| `com.miui.voiceassist` | `/data/app/~~ZzEJNG-.../com.miui.voiceassist-A6FxIhoO0WfbmHQpIofosQ==/base.apk` | `8.2.81.10409` / `508002081` | 2026-12-01 10:57:40 | 2026-12-03 17:21:43 | 2026-12-03 17:21:39.765，254,233,509 B |
| `com.xiaomi.aiservice` | `/data/app/~~hh0AuK.../com.xiaomi.aiservice-koE620l4q4B7SPPvG1EFlw==/base.apk` | `4.2.17_7dc5946_261029_cn` / `402017` | 2026-12-01 10:57:40 | 2026-12-03 17:25:13 | 目录 mtime 2026-12-03 17:25，13,019,846 B |
| `com.xiaomi.mibrain.speech` | `/product/data-app/MIUIXiaoAiSpeechEngine/MIUIXiaoAiSpeechEngine.apk` | `1.6.5` / `65` | 2026-12-01 10:57:44 | 2026-12-01 10:57:44 | 32,525,965 B，mtime 2009-01-01（出厂镜像时间戳） |
| `com.miui.hybrid` | `/product/app/HybridPlatform/HybridPlatform.apk` | `1.30.7.3` / `13070353` | 2026-12-01 10:57:40 | 2026-12-01 10:57:40 | 57,387,216 B，mtime 2009-01-01（出厂镜像时间戳） |

- `dumpsys package` 同时列出出厂预装块（updated system app）：
  - voiceassist 出厂版 `8.2.65.4714`（`508002065`，`/product/priv-app/VoiceAssistAndroidT`，APK 251,498,651 B，mtime 2009-01-01）；
  - aiservice 出厂版 `4.2.16_a4d501f_261028_cn`（`402016`，`/product/priv-app/AIService`，APK 12,778,153 B，mtime 2009-01-01）。

## 6. 进程与 NPU/锁状态（只读）

- 23:09:03 `ps -A -o user,pid,ppid,args | grep -iE "llmprocess|mimo|taiyi|aiservice|voiceassist|mibrain"`：

```
u0_a245 16203  ... com.xiaomi.mibrain.speech
u0_a102 24324  ... com.xiaomi.aiservice
u0_a126 30190  ... com.miui.voiceassist
u0_a126 32167  ... com.miui.voiceassist:core
```

  无 `llmprocess`、`mimoVlm`、`taiyi` 命名的进程（`ps -A` 总进程数 814）。
- `/dev` 下存在 `npu_freq_qos_max`、`npu_freq_qos_min`（字符设备，仅 `ls` 查看，未读写）；未见其他 `npu*` 节点。
- 无 NPU runner/probe 进程在运行；`.devlock` 仅被本次只读命令链持有。
- 退出后 host `adb get-state` 仍为 `device`。

## 7. MiMo 模型文件检索（限定目录，负结果）

检索范围：`/data/user/0/com.miui.voiceassist`、`/data/user/0/com.xiaomi.aiservice`、`/data/user_de/0/com.xiaomi.aiservice`、`/data/user_de/0/com.miui.voiceassist`、`/data/local/tmp`。

- `find ... -iname "*mimo*"`：唯一命中 `/data/local/tmp/npu/libmimodelsecurity.so`
  - `regular file | 4,778,840 B | mtime 2026-12-14 17:54:12.652 | mode 644`
  - sha256 `d715bdd6a56529cd36953c78bdb0bf4f63dd5452657510d610e31369439a24a7`
  - 位于既有 NPU 逆向工作目录 `/data/local/tmp/npu/`（同目录有 `libxnnl.so`、`libxnumd.so`、`libNPURuntime.so` 等），名称更符合“Mi Model Security”库；**推断**其为厂商模型安全库而非 MiMo 大模型权重。
- `find ... -iname "*llm*"`：0 命中。
- 扩展名检索（限定上述目录）：`*.gguf`、`*.safetensors`、`*.pt`、`*.pth`、`*.tflite`、`*.mnn`、`*.litertlm`、`*.task` 均 **0 命中**。
- `*.bin`：app 数据目录仅 `voiceassist/files/memory_vector/{memory_flat.bin,daily_hnsw.bin}`（记忆向量索引）；`/data/local/tmp` 下均为既有 NPU/FSR4 探针数据（`fsr4_npu/`、`npu/elfs/` 65 个、`o3p_*.bin` 36 个、`lite_dump/`、`dump540*/` 等）。
- 大小 >20 MB 的应用数据文件：仅 `taiyi/model/video_segment_model_xring_o3/3/video_seg_F3_planB_20251204_qdq_sim_xnn2_1_5_json.minn`（62,577,036 B）。**不存在** GB 级 MiMo 权重。
- 结论：**限定范围内设备上无 MiMo 模型文件/下载残留**。

## 8. mtime / `update_time` / APK 安装时间关联

| 事件 | 时间（+08:00） | 来源 |
|---|---|---|
| voiceassist 首次安装 / aiservice 首次安装 | 2026-12-01 10:57:40（speech 10:57:44） | `dumpsys package` |
| `taiyi/model`、`taiyi/plugin` 全部内置模型/插件落盘 | 2026-12-01 10:58:35–36 | 文件 mtime |
| oat 编译产物（部分插件） | 2026-12-10 19:21 | 文件 mtime |
| voiceassist APK 更新至 8.2.81.10409 | 2026-12-03 17:21:39–43 | base.apk mtime / lastUpdateTime |
| aiservice APK 更新至 4.2.17 | 2026-12-03 17:25 | base.apk 目录 mtime / lastUpdateTime |
| `download_db` 写入 | 2026-12-04 08:42:01 | DB/WAL mtime |
| `mirim_lock_state` 写入 | 2026-12-23 10:00:27 | 文件 mtime |
| **`device_info.json` 写入 = `update_time`** | **2026-12-24 08:19:46.778 / .781** | mtime / 字段值 |
| `osbot.taiyi/config.json`、`profile.json`、`prompt.md` 及 `agents/` 更新 | 2026-12-27 18:14:51（文件）/ 18:14（目录） | 文件/目录 mtime、`profileInstalled` 同分钟 |
| voiceassist/aiservice 运行期写盘（`shared_prefs`/`databases`/`files` 目录 mtime） | 2026-12-28 17:19–22:53 | 目录 mtime |

- **已验证事实**：`device_info.json` 的 mtime 与其内部 `update_time` 完全吻合（毫秒级）；该时间比 aiservice APK 更新晚约 21 天（12-03 → 12-24），比 voiceassist APK 更新同样晚约 21 天；首次安装及模型落盘在 12-01。
- **推断**：`device_info.json` 的重写不是由 APK 安装/更新直接触发，更像是应用在 12-24 主动刷新设备能力/状态；`config.json` 等 agent 配置在 12-27 18:14 被整体重写（与 `profileInstalled` 同分钟），疑为 agent/profile 注册或刷新流程；具体触发原因无法在不读日志/用户行为的前提下确认。
- **推断（与 `model_id=null` 一致）**：当前小爱 agent 配置未绑定模型 ID，且设备侧 `mimo_downloaded=false`，与“设备上尚无端侧 MiMo”一致。

## 9. 无法读取 / 未检查 / 限制

- 未读取：任何会话/记忆正文、短信、相册、日志、`download_db` 内容、`config.json` 除 `model_id` 外字段、`profile.json`/`prompt.md`、agent session 数据、用户文件；因此无法确认 `model_id` 为 null 的原因、12-24/12-27 写盘的触发者、`mirim_lock_state` 的语义。
- 未检查范围外路径（如 `/data/misc`、`/data/system`、其他用户目录、云端状态）；APK 内部字符串/资产未解包分析（判断 MiMo 能力是否存在 APK 内属另一任务）。
- 未测试设备是否可下载 MiMo（只读任务，不触发下载）。
- 设备端 `ps -A` 在单次快照时取样；不排除瞬时进程。

## 10. 复现命令（只读、持锁）

```bash
ADB="adb -s 192.168.233.158:5555"
$ADB get-state
$ADB shell "su -c '({ flock -x 9; \
  id; cat /proc/sys/kernel/random/boot_id; getprop ro.product.model; getprop ro.build.display.id; \
  stat -c \"%s|%y|%a|%n\" /data/user_de/0/com.xiaomi.aiservice/taiyi/config/device_info.json; \
  sha256sum /data/user_de/0/com.xiaomi.aiservice/taiyi/config/device_info.json; \
  cat /data/user_de/0/com.xiaomi.aiservice/taiyi/config/device_info.json; \
  } 9< /data/local/tmp/fsr4_npu/.devlock)'"

# voiceassist agent 配置（仅元数据 + model_id）
$ADB shell "su -c '({ flock -x 9; \
  stat -c \"%s|%y|%a|%n\" /data/user/0/com.miui.voiceassist/files/agents/osbot.taiyi/config.json; \
  sha256sum /data/user/0/com.miui.voiceassist/files/agents/osbot.taiyi/config.json; \
  grep -oE \"\\\"model_id\\\"[^,}]*\" /data/user/0/com.miui.voiceassist/files/agents/osbot.taiyi/config.json; \
  } 9< /data/local/tmp/fsr4_npu/.devlock)'"

# 目录树与 MiMo 检索
$ADB shell "su -c '({ flock -x 9; \
  find /data/user_de/0/com.xiaomi.aiservice/taiyi -maxdepth 4 -exec stat -c \"%F|%s|%y|%a|%n\" {} +; \
  find /data/user/0/com.miui.voiceassist /data/user/0/com.xiaomi.aiservice \
       /data/user_de/0/com.xiaomi.aiservice /data/local/tmp -iname \"*mimo*\" 2>/dev/null; \
  } 9< /data/local/tmp/fsr4_npu/.devlock)'"

# 包版本与进程
$ADB shell "su -c '({ flock -x 9; \
  for p in com.miui.voiceassist com.xiaomi.aiservice com.xiaomi.mibrain.speech com.miui.hybrid; do \
    pm path \$p; dumpsys package \$p | grep -E \"versionName=|versionCode=|firstInstallTime=|lastUpdateTime=|codePath=\"; done; \
  ps -A -o pid,args | grep -iE \"llmprocess|mimo|taiyi|aiservice|voiceassist|mibrain\"; \
  } 9< /data/local/tmp/fsr4_npu/.devlock)'"
```

> 执行记录：本任务仅在 worktree 新增本文件并本地提交；设备侧无任何写入、无 push/pull、无安装/卸载/重启；未修改 Timeline。
