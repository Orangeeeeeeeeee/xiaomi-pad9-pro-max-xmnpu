# xmnpu P2 AB2a 增量 SDK 同步（2026-12-24 08:33）

> 触发：P2 GEMM 探针新增 AB2a（3 描述符 DemoAdd ABI，M=8,K=1,N=512 f32，128 词，
> box 512×1 + dispatch=8，全 8 行 16,384 B 逐字节比较）；kc-guard3 独立复核登记
> （guard §9.65，`gemm_probe_ab2a_3desc_f32`，strict waived=11；`--no-waiver` 仍 FAIL 11），
> lead 专用 runner 单窗真机 PASS；同步根工作区变更到 `sdk/xmnpu/` 快照。
> 同步范围仅 `tools/` 顶层与 `notes/`；`artifacts/`、`models/`、ELF/plan/证据与二进制不随 SDK 同步。

## copied 13（root/SDK 逐文件 SHA-256 一致）

新增 tools 4：
- `tools/xmnpu_p2_gemm_ab2.py`（55,328 B，sha256 `6f73d59abb4d78ab7de7486c6588933afa75301c9a68aba17cfddd5db4f08e88`）
- `tools/test_xmnpu_p2_gemm_ab2.py`（26,464 B，sha256 `eb7c34e8236d1ff7b0ec2fca193b3cb95c548b0a21e0c8100317fa84f9953657`）
- `tools/xmnpu_p2_gemm_ab2_run.py`（18,975 B，sha256 `1086ac0725dbe80c076e9888ec56d82df640cfd4107a4efb1cffc3c945b27821`）
- `tools/test_xmnpu_p2_gemm_ab2_run.py`（6,865 B，sha256 `d2dca66f1e5991b5a044419d1c9f1acddebcc2071091591747db91cf2989f31e`）

变更 tools 2：
- `tools/xmnpu_guard.py`（631,684 B，sha256 `554e54e87d000fda8aa50f58f941a17b767f2a1ca28cef94bbd4a97aa1263cf6`，§9.65 AB2a 登记）
- `tools/test_xmnpu_guard.py`（392,325 B，sha256 `e43340623fca2b88398923e1dbd1c9a1db694c309638a7a5cbe3360d88e3f282`，guard 204/204）

新增 notes 2：
- `notes/xmnpu-guard-review-gemm-ab2.md`（14,988 B，sha256 `fc9a22bdfbc14de4fa3d9a5e45921d15b136ff781dc0801f564db7ba41e126b9`）
- `notes/xmnpu-p2-gemm-ab2.md`（28,443 B，sha256 `74d9e8f13d6ec9484272574fcd0300646becbb99ad5f221c86729f410a2e6917`）

变更 notes 4：
- `notes/xmnpu-guard.md`（406,781 B，sha256 `f596edf3160ac2c33c144c7707832a98a525fa2ddba4d184b6f38a5882011fd9`，§9.65 真机回填）
- `notes/xmnpu-p2-gemm-next.md`（27,351 B，sha256 `2943c82c07954e2db968ffa48a221057e99b6b162af9232fa374900d316aac09`，AB2a 进展补记）
- `notes/xmnpu-toolchain-status.md`（129,115 B，sha256 `4a180dcdbd979453bc8aec4f8a4cc6020e011a37f18c5acd09e1b198510178fd`，§61）
- `notes/xmnpu-v1-acceptance.md`（62,147 B，sha256 `76c7050ae57c9695502deef890dfa00bbcc63cace309a82c433069a056205213`，08:33 校准）

## 状态与验证

- AB2a（M=8,K=1,N=512 f32，3 描述符 DemoAdd ABI slots 0/2/4 + u32 6/7/8，3 TMA + 3 u32，
  box 512×1 + dispatch=8，A 窗口 lane0=A[m,0]，B 8 行复制 B[0,:]，16,384 B 全 8 行比较；
  128 词、ELF 2,672 B sha `7cca64e1…`、plan 757 B sha `ac50c5c5…`、input 32,768 B sha
  `3efc6fd9…`、expected sha `e751b161…`）；`test_xmnpu_p2_gemm_ab2.py` 269/269。
- guard 独立复核登记（kc-guard3）：`gemm_probe_ab2a_3desc_f32`、`PLAN_GEMM_AB2A_*` nonwaivable；
  11 条 policy-only strict errors（2×d4c/06 @54,71 + 9×d60 既有 variant，无新形式、无新增 waiver）；
  lead 决定保留 DemoAdd 三描述符前缀（word8 为 load-config、d44 在 12/75），不以字面 word8 d44 为门。
  登记后 strict `PASS (waived=11)`；`--no-waiver` 仍 FAIL 11。
- 真机唯一单窗 2026-12-24 08:27:28 PASS（专用 runner `--run --confirm-window`，attempts=1、
  无重试、无变体切换）：evidence `artifacts/xmnpu/p2gemm_static/evidence_ab2a_20261224_082728/`；
  out 16,384 B，`out[0:16384]` sha `e751b1614f0e3dd1df206882350a8e7ea1fc938639ceef03b86c369348a081ef`
  == expected；runner adb_rc=0/rc=0（0.125 s）、attempts=1、retry=false；plan nodes=1、args=6、
  dispatch=8；health 前后 ok、boot_id `26dedf3e…` 未变、uid=0、cleanup rc=0、无 FROZEN。
- 离线回归（2026-12-24 08:28–08:31）：QA 26/26（34.7 s）、guard 204/204、preflight 65/65、AB2a 269/269、
  AB2 runner 9/9、AB1a 454/454、AB1b 342/342、AB0 250/250、AB0 device 66/66、gemm static 1145/1145、
  gemm static device 74/74、registry 7/7、e2e 29/29、e2e registry 3/3；`xmnpu_p2_gemm_ab2_run.py --check`
  为 `GUARD ... PASS (waived=11)` / `AB2a RUN PRECHECK: PASS`。
- 边界：B 8 行是 `B[0,:]` 复制（掩盖 B 行映射错误），A rows2/3 ±0 输出均 +0；未证明 B box8、
  3 描述符 8 行 C_SETUP、K=8 累加、动态 A gather、f16/int8、性能与 Gate M2；`loop8` 仍 fail-closed、
  device NOT RUN；旧冻结表/`DEVICE_FAILED` 不变；SDK 无 `models/`、`artifacts/`、ELF/plan/evidence。

## 同步后终版

- **233 tools / 212 篇 notes**（notes/ 215 文件），全 SDK 1,320 文件 / 295,350,488 B（约 295.3 MB），
  含本记录与 `sdk/xmnpu/README.md`、`sdk/xmnpu/CHANGELOG.md`、`sdk/README.md` 更新；已清理 `__pycache__`。
- 仅根仓库（不入 SDK）：根 `README.md`、`models/`、`.github/`、`artifacts/`、ELF/plan/evidence。
