# FSR 4.1.2 Lite 真机实时显示（NativeActivity 查看器 + pipeline --live）

日期：2026-12-16

## 目标
在不修改系统分区的前提下，用普通 Android App 进程把 O3 NPU + Mali GPU 产出的 1080p 超分帧实时显示在平板全屏窗口上（供游戏/系统显示接入验证）。

## 组成
1. **采集/超分侧**：`fsr412_lite_pipeline` 新增 `--in-dir <目录>`（按文件名循环读取 `*.rgba16f` 960×540 输入帧）与 `--live <path.rgba8>`（每帧把 Vulkan K2 输出 1920×1080 RGBA16F 转成 RGBA8，写入 `<path>.tmp` 后 `rename()` 原子替换，供显示进程轮询）。改动源码：`tools/npu/src/fsr412_lite_pipeline.cpp`（工作区与 SDK 副本一致），修复 `.rgba16f` 后缀长度 9→8 的笔误。
2. **显示侧（查看器 APK）**：`tools/android-build/app/`
   - `AndroidManifest.xml`：`com.dsh.fsr4lite`，`android.app.NativeActivity`，`lib_name=main`，横屏全屏 Theme，LAUNCHER。
   - `main.c`：NativeActivity + `android_native_app_glue`；`APP_CMD_INIT_WINDOW` 时设沉浸全屏并启动渲染线程，轮询 `<internalDataPath>/live/frame.rgba8`（实际路径 `/data/user/0/com.dsh.fsr4lite/files/live/frame.rgba8`，即 `internalDataPath == files`），用 `stat` 的 ino/mtime/size 判断更新，`ANativeWindow_lock` 写入后 `unlockAndPost`。读帧循环每 6ms 轮询，无帧时等待。
   - `build_app.sh`：NDK r27c 编译 `libmain.so`（`-landroid -llog -lm`），`aapt2 link` + `zip` 打包 `.so`、`zipalign`、`apksigner` v2 签名。**环境要点**：本机提取的 Ubuntu JRE 20/24 的 `conf/security/java.security` 等是悬空符号链接，需从 `jre-debs/openjdk-17-jre-headless.deb` 的 `etc/java-17-openjdk/` 复制真实文件替换到 `jre/usr/lib/jvm/java-17-openjdk-amd64/conf/`；路径含中文，运行 Java 需 `LC_ALL=C.UTF-8 LANG=C.UTF-8`；`bt/android-15/apksigner` 包装脚本会加 `-Djava.library.path=bt/lib`（内含旧 libnio.so 与 JDK17 冲突），改为直接 `java -cp $BT/lib/apksigner.jar com.android.apksigner.ApkSignerTool ...`。
   - 构建产物：`tools/android-build/app/build/fsr4lite-viewer.apk`（16,601 B，签名证书 CN=FSR4Lite，SHA-256 `0b6e20443c276efabfe759695cb27c7023e43fd81fe3e6c36aa6c2b87c6140ec`）。
3. **反作弊/权限边界**：查看器 App 自身不调用 NPU/Vulkan，只读私有目录里的 RGBA8 文件；超分仍由 root shell（`u:r:ksu:s0`）运行的 `fsr412_lite_pipeline` 完成，NPU 依赖 `/dev/hpc-cdev`（untrusted_app/shell 域被 SELinux 拒绝）。写帧目录 `/data/user/0/com.dsh.fsr4lite/files/live` 由 root 创建（`u:object_r:app_data_file:s0`，权限 777），文件权限 0666/0644，App 可正常读取；不触碰任何系统分区。

## 真机验证（平板 192.168.233.158:5555，uid 0 / ksu）
- 安装：`adb install -r fsr4lite-viewer.apk` 成功；`am start -n com.dsh.fsr4lite/android.app.NativeActivity` 后 `topResumedActivity=...NativeActivity t642`；logcat：`I fsr4lite: INIT_WINDOW path=/data/user/0/com.dsh.fsr4lite/files/live/frame.rgba8`。
- 推帧：`frames/f00000.rgba16f`（合成测试图）、`f00001.rgba16f`（桌面截图），root shell：
  `./fsr412_lite_pipeline --data data --weights lite_weights.bin --in-dir frames --out fo_live --frames 200 --live /data/user/0/com.dsh.fsr4lite/files/live/frame.rgba8`
  → `SUMMARY frames=30 avg total=28.8 min=25.5 max=49.9 wall=895.5 avg_fps=33.50 pre=0.4 npu=20.7 post=1.3`；logcat 出现 `I fsr4lite: displayed frame 1 / 61 / 121 / 181 / 241`，证明 App 持续读取并上屏新帧。
- 屏幕验证：`adb exec-out screencap -p > out/fsr4lite_shot2.png`（2272×3408 截图，RGB 均值 131、min 25、max 242、非黑像素 100%），缩小后目视为全屏的 1080p 超分画面（合成测试图：彩格 + 噪点背景），确认查看器通路工作。截图副本：`sdk/npu/fsr412_lite/demo/tablet_viewer_shot.png`。

## 使用
- 主机一键：`ADB=/usr/lib/android-sdk/platform-tools/adb LITE_PYTHON=tools/mlvenv/bin/python bash sdk/device/run_lite_viewer.sh input.png 300`
  （内部：PNG→960×540 RGBA16F → 推 `frames/f00000.rgba16f` → 安装 APK → 启动 Activity → root 起 `fsr412_lite_pipeline --in-dir frames --out fo_live --frames 300 --live .../files/live/frame.rgba8` → 输出 logcat/SUMMARY）。
- 查看器 APK 与源码：`sdk/npu/fsr412_lite/viewer/{fsr4lite-viewer.apk, main.c, AndroidManifest.xml, build_app.sh}`。

## 已知限制/后续
- 查看器为全屏播放器形态，尚未做成系统级悬浮层或游戏内叠加；DroidDeck 层若走 xnnl NPU 后端需重写其 `fsr4_qnn` 后端（`fsr4_qnn.h` 27 个导出为 QNN/FastRPC/AHB 专有）并处理层内放行/显示合成。
- 每帧 host→device 由 root 进程以文件方式投递（30+ fps），进一步可改为共享内存/binder/虚拟显示 Surface；当前已满足验证与手动演示。
- App 通过 `internalDataPath` 取私有目录，若更换包名/系统路径需同步脚本里的 `FILES` 与查看器路径。
