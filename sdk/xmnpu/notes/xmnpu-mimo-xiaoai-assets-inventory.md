# 超级小爱 APK 中 MiMo 端侧模型资产清单（Q35，主机离线）
> 性质：独立研究记录（MiMo/小爱侧），不纳入 xmnpu 编译器验收结论。

- 日期：2026-12-28；任务：分析设备超级小爱 APK 是否携带 MiMo 端侧 LLM/LoRA 权重。
- 范围：仅主机/离线资产层分析（zipfile 遍历 + 头部/strings 检查）；不做 dex 深层反编译（运行时链路由另一代理负责）；不触设备/adb/su/NPU。
- 背景：VoiceAssist `assets/agents/osbot.taiyi/config.json` 用 `llm.model_id="taiyi/mimo_lora_offline_xiaoai"`（context_window=8192，max_output_tokens=1024，temperature=0.7）。

## 0. 环境与输入

- 工作树：`.worktrees/qwen_mimo_assets`，分支 `qwen/mimo-assets-inventory`，基线 `3ad1cb4`；分析工具 `tools/mlvenv/bin/python`（zipfile/re/strings/sqlite3），临时目录 `/tmp/qwen_mimo_work/`（测后清理）。
- 输入（只读拉取到主机，`/tmp/xmnpu_mimo_xiaoai/`）：

| 文件 | 版本 | 大小 (B) | sha256 |
|---|---|---|---|
| voiceassist_base.apk | 8.2.81.10409 | 254,233,509 | `18eb93ec3b439aa9aa014fe7346207bd55d803a1d384fbb9242ed6c19f32c14f` |
| MIUIXiaoAiSpeechEngine.apk | 1.6.65 | 32,525,965 | `203b4404c35e1a40fcb22e75608dbe54e4a54d6e0d5ab5efa0c0c6c73521e205` |
| aiservice_base.apk | 4.2.17 | 13,019,846 | `10ec6ba09757cb33b9b1e1fe0f2caaaf8063fedd3bb545b878d1174f10eebafe` |

## 1. 结论（TL;DR）

**三个 APK 均不携带 MiMo LLM/LoRA 权重或词表**（置信度：高，约 90%）。
APK 内最大"模型"资产仅 7.1MB（CVLM-DLA.mnn，视觉模型），与 LLM 量级（数百 MB）完全不符；
dex 字符串显示 MiMo 模型走**下载/插件通道**（`mimoDownloadable=`、`/data/user_de/0/com.xiaomi.aiservice/taiyi`），
且 aiservice 仅声明 LLM/VLM 服务进程而不内置权重；部分 MiMo 能力（`mimo-v2-asr`）为服务端 API。

## 2. 各 APK 概览

| APK | 条目数 | 解压后扫描字节 | 最大资产 | 模型类扩展名 |
|---|---|---|---|---|
| voiceassist_base | 12,093 | 409,851,574 | libv8runtime.so 18.9MB；最大模型 CVLM-DLA.mnn 7.1MB | .mnn×1、.tflite×2、.bin×1、.model×1、.bundle×9、.dic×16 |
| MIUIXiaoAiSpeechEngine | 2,383 | 62,887,626 | aitts_sent_dict_idx.db 12.8MB | .bin×4、.db×1 |
| aiservice_base | 2,066 | 13,805,625 | classes.dex 8.8MB | **无模型资产** |

## 3. 关键词资产清单（mimo|taiyi|model|weight|lora|llm|vocab|token|embed，按大小排序）

### voiceassist_base.apk
| 大小 (B) | APK 内路径 | 判定 |
|---|---|---|
| 7,124,844 | assets/model/CVLM-DLA.mnn | MNN 视觉模型（见 §4.1） |
| 5,150,685 | assets/1000289318 | 穿山甲广告 SDK 插件包（内嵌 ZIP/APK，非模型） |
| 2,356,739 | assets/wakeupModel/model_wayne_lavender.bin | Kaldi nnet3 唤醒词模型 |
| 1,905,455 | name-matcher-lr.model | 拼音逻辑回归（文本格式） |
| 1,637,568 / 1,637,264 | assets/flexkws/conf/ns_phone_model_0.0.1_batch{2,1}/final.tflite | TFLite KWS 声学编码器 |
| 1,202,971 | assets/memorynew.bundle | React Native JS 包（非权重） |
| 1,065,002 | assets/suggestsetting.bundle | 同上（共 9 个 .bundle，合计 7.0MB） |
| 1,368 / 2,382 / 501 | assets/agents/osbot.taiyi/{config.json,prompt.md,profile.json} | taiyi 端侧小爱 agent 配置（引用 mimo_lora） |
| 842 | assets/llm_welcome_message_data_mock.json | LLM 聊天 UI mock 数据 |
| 998 | assets/model-distance-calculations.json | 设备性能系数表（Nexus 4 等） |
| ~11.7MB×16 / 223KB×18 / 77KB×14 | lite/*.dic、main2012.dic 等；res/*.pcm；*.dat | LM/拼音词典、音频样本、联系人 NLP 数据（均非权重） |

### MIUIXiaoAiSpeechEngine.apk
| 大小 (B) | APK 内路径 | 判定 |
|---|---|---|
| 12,798,976 | assets/aitts_sent_dict_idx.db | SQLite TTS 词典（chn_dict/eng_dict/chn_pron_dict/chn_char_dict） |
| 8,416,186 | assets/gqlanf_common_back_ce_local.v2.1.0.bin | 自定义二进制（VER=0.4，浮点数据，无可读张量名；疑 ASR 声学后端） |
| 8,139,894 | assets/local_front.bin | 前端数据：含拼音声调串（zhang4-ren2-n）+图结构，疑 G2P/文本前端 |
| 151,694 | assets/miphone_jtgddh_v0.1.0.bin | Kaldi NNET int8 小 DNN（DNN_NNET VER=1.I8，<linear>/<sigmoid>） |

### aiservice_base.apk
无模型资产；仅 dex/resources/fonts/crash 库。`assets/ai_process_list.json`（17KB）声明 52 个服务进程，
含 `mimoVlm`（MimoVlmService，apiList: mimo_vlm/mimo_dev…）、`llm`（LlmService，isLLM=true）、
`vlm`（VlmService，apiList 含 **vlm_lora_qwen_caption**）、`cloudApi`、`intent`——**只声明服务，不带权重**。

## 4. 候选分类与证据

### 4.1 CVLM-DLA.mnn（7.1MB）——视觉模型，非 LLM
- 扩展名 .mnn + 同包 `lib/arm64-v8a/libMNN.so`（2.6MB）与 `libCVLM-DLA.so`（60KB）→ MNN flatbuffer 运行时配套。
- strings 仅见张量名 `images`、`output0`、`images___tr4122`、UUID `9ee8d1ab-4c27-…` 与 `ViT` 残片；无 mimo/taiyi/lora/llm/token/vocab 字样；7.1MB 与 8192 上下文 LLM 量级不符。关联 agent：`osbot.content_assistant-import_vlm`（图片导入笔记 VLM）。

### 4.2 语音链资产——唤醒/KWS/TTS，非 LLM
- wakeupModel .bin：strings 含 `nnet3`、`--keyword-seq`、`mfcc_conf`、`cmn_conf`、`--num-mel-bins` → Kaldi 唤醒词模型（wayne_lavender 为唤醒词代号）。
- flexkws final.tflite：TFL3 magic 确认 TFLite；model.config 标注 `encmodel_64ms_spec_sisdr_77data_model_25_bs2_out_mask`、float32、model_type=4(valley/ORT) → 关键词 spotting 声学编码器。配套 libflexkws.so、libwakeup-engine.so、libvad2.so。
- aitts_sent_dict_idx.db：SQLite 头确认；表为中英发音/字符词典 → TTS 文本前端词典。
- gqlanf/local_front/miphone .bin：自定义/Kaldi NNET 格式，均为 ASR/TTS 声学或前端模型。

### 4.3 非模型干扰项
- `.bundle`×9：头为 `var __BUNDLE_START_TIME__=…` → React Native JS 包；`assets/1000289318`：内嵌 ZIP（PK 头），含 libPglbizssdk_ml.so/libpanglearmor.so/mapnaveinfoox111.dex 等 → 穿山甲广告 SDK 插件。
- `res/jTs.json` 与 speechengine `classes.dex` 的 "mimo" 命中分别为 base64 巧合子串（ImOjbd/MiMOBD）与 `com.xiaomi.mimotion`（显示动效），均误匹配。

## 5. "APK 是否携带 MiMo 端侧权重"——结论与依据

**结论：不携带**（置信度高）。依据：
1. 尺寸排除：全部资产中无 >12.8MB 的模型类文件；最大模型 7.1MB 为视觉模型；LLM/LoRA 权重（即便 4-bit 量化）不可能藏于现有任何资产。
2. 内容排除：所有 .mnn/.tflite/.bin/.db 的 strings/头部均无 mimo/taiyi/lora/vocab/token/embed 权重线索。
3. 下载通道证据（voiceassist dex）：`mimoDownloadable=`、`mimoDownloaded=`、`mimoLatest=`；
   路径 `/com.xiaomi.aiservice/taiyi`、`/data/user_de/0/com.xiaomi.aiservice/taiyi`；
   taiyi SDK 类 `AIModel/AIPlugin/AIResource/AILibrary/AIHost` → 模型经插件/资源系统按需下发。
4. 服务声明证据（aiservice）：mimoVlm/llm/vlm 进程与 apiList（mimo_vlm、vlm_lora_qwen_caption）存在但无权重文件。
5. 云端证据：dex 含 `/v1/realtime?model=mimo-v2-asr`；resources.arsc 注册 `asr_provider_mimo`、`tts_provider_mimo`、
   `Xiaomi MiMo: Beijing-XiaomiMiMo-202601050182` → 部分 MiMo 能力为服务端/Provider 形式。

**缺失假设**：`taiyi/mimo_lora_offline_xiaoai` 权重应在运行时经 taiyi 插件系统下载至
`/data/user_de/0/com.xiaomi.aiservice/taiyi`（dex 中可见路径），或经 cloudApi 进程走云端；
APK 仅含 agent 配置与调用链。验证需设备侧只读检查该目录（本任务不触设备）。

## 6. 限制

- 未做 dex 深层反编译：mimo/taiyi 字符串计数（voiceassist classes8.dex 330 处、classes23.dex 171 处、aiservice classes.dex 413 处）仅证明代码引用，运行时加载逻辑由另一代理分析。
- gqlanf/local_front .bin 为自定义格式，仅凭 strings/结构推断用途，未解析权重布局；版本号来自主动拉取记录，未二次核验。
- 不排除权重以极端混淆形式藏于小资产中，但尺寸分布（§5 依据1）已实质排除。

## 7. 复现命令

```bash
cd "/vol1/1000/DeepSeek 工作区/小米Pad项目"
sha256sum /tmp/xmnpu_mimo_xiaoai/*.apk
# 资产遍历/关键词过滤（zipfile + re；KW=mimo|taiyi|model|weight|lora|llm|vocab|token|embed）
tools/mlvenv/bin/python -c "
import zipfile,re
KW=re.compile(r'mimo|taiyi|model|weight|lora|llm|vocab|token|embed',re.I)
for apk in ['voiceassist_base','MIUIXiaoAiSpeechEngine','aiservice_base']:
    z=zipfile.ZipFile(f'/tmp/xmnpu_mimo_xiaoai/{apk}.apk')
    m=sorted(((i.file_size,i.filename) for i in z.infolist() if KW.search(i.filename)),reverse=True)
    print(apk,len(z.infolist()),'entries; top:',m[:8])"
# 候选头部/strings 示例
strings -n 5 <(unzip -p /tmp/xmnpu_mimo_xiaoai/voiceassist_base.apk assets/model/CVLM-DLA.mnn) | grep -iE "images|output|ViT|mimo|lora"
unzip -p /tmp/xmnpu_mimo_xiaoai/MIUIXiaoAiSpeechEngine.apk assets/aitts_sent_dict_idx.db | head -c 16  # "SQLite format 3"
```

_生成：Q35 子代理 local-qwen4-mimo-assets，2026-12-28；仅主机离线分析。_