# ComfyUI 节点冒烟与稳定性测试

用合成输入向指定的 ComfyUI 实例串行提交工作流，检查目标节点来自预期的包、能完成执行，并返回符合预期的预览。运行器只用 Python 标准库。目标实例需要事先安装并启用对应节点。

## 常规冒烟覆盖范围

| 检查 | 当前覆盖 | 通过条件 |
| --- | ---: | --- |
| 节点注册 | 默认检查所选工作流的目标节点 | 节点 ID 存在，且注册模块与清单中的包名一致 |
| 文本预览 | 60 例 | `PreviewAny` 的文本包含预期片段 |
| 图像预览 | 49 例 | `PreviewImage` 返回临时 PNG，文件结构、块校验和与图像尺寸通过检查 |

[用例清单](cases.json) 目前包含 **109 个包的 109 条工作流**，每包取一个目标节点。目标镜像的 170 个工作流包中还有 61 个未纳入常规自动执行，部分需要特定模型、受控文件、外部服务、专用硬件或独占环境。编号有空缺，按文件名前三位选择。注册检查和执行检查分别计数。

这些用例可发现启动漏装、同名节点被覆盖、执行异常、预览尺寸错误等问题。图像检查不比较像素，文本检查不要求全文相等。参数配置节点通过也不能证明其下游模型能完成推理。服务端采用新版节点包时，保留 `--no-deps` 安装方式。用例的资源要求如下。

| 用例 | 节点包版本 | 运行条件 |
| --- | --- | --- |
| `001` 人像遮罩 | `a-person-mask-generator-offline@1.1.0` | Linux x86_64、CPython 3.12、glibc 2.28+。包内已含 MediaPipe 和模型，默认无需另配虚拟环境。 |
| `012` 人脸裁剪 | `comfyui-autocropfaces-offline@1.0.8` | 包内带两份 RetinaFace 权重。无脸用例检查原图输出，实际检脸另测。 |
| `122` RTX HDR | `nvidia-rtx-nodes-comfyui-offline@0.2.7` | 需要 CUDA 设备、驱动与 NVIDIA VFX 0.2.0.0。该版本已随包附带 SDK。 |

上表列出安装版本和执行前提。CPU 环境下 `122` 无法通过，需在部署后的 GPU 实例上单独验收。

## ComfyUI 0.49 注册检查

[部署清单](inventories/deployment-170.json) 核对 **4,892 个自定义节点 ID，来自 171 个注册模块**。检查会比对 `/object_info` 返回的 `python_module`。缺少节点会报告 `missing`，同名节点被其他模块接管会报告 `provider_conflict`。文件名沿用早期编号，便于已有作业继续使用。

| 检查范围 | 数量 | 计数方式 |
| --- | ---: | --- |
| Registry 工作流包 | 170 | 在 4,699 个原有 ID 上增加 192 个，共 4,891 个。每个 ID 只登记一个生效来源 |
| Registry 工具扩展 | 4 | 没有画布节点，保留在[安装清单](inventories/offline-174.json)中，注册检查跳过空列表 |
| Core 随附的独立模块 | 1 | `custom_nodes/websocket_image_save.py` 提供 `SaveImageWebsocket`，单独核对来源 `custom_nodes.websocket_image_save` |

Core 内置的 `SplitImageChannels` 不在自定义节点统计内。`KJSplitImageChannels`、`LaMaInpainting`、`RES4LYFConditioningMultiply` 和 `WanBlockSwapLocal` 继续保留。若只检查 174 个 Registry 安装包，可以将 `--inventory` 设为 `inventories/offline-174.json`。

在 Jenkins 选择 `standard`，将 `INVENTORY_FILE` 设为 `inventories/deployment-170.json` 并勾选 `REGISTRATION_ONLY`。命令行可运行同一检查。

```sh
python3 -B check.py --inventory inventories/deployment-170.json --registration-only
```

### 本次新增的 192 个 Registry 节点

| 节点包 | 版本 | 新增 ID | 主要覆盖范围 |
| --- | --- | ---: | --- |
| `comfyui-jakeupgrade-offline` | 2.8.0 | 91 | 包括 `CM_FloatToInt JK`、`CM_IntToFloat JK` |
| `comfyui-ycnodes-offline` | 1.0.6 | 27 | 图像处理和遮罩 |
| `comfy-mtb-offline` | 0.5.16 | 25 | 包括 `Load Whisper (mtb)`、`Audio To Text (mtb)` |
| `comfyui-mixlab-nodes-offline` | 0.47.2 | 20 | 音视频、语音和三维处理 |
| `comfyui-art-venture-offline` | 1.1.16 | 8 | 加载器、适配器和采样器 |
| `comfyui-controlnet-aux-offline` | 1.2.1 | 7 | 包括 `DWPreprocessor` 和姿态绘制 |
| `comfyui-rmbg-offline` | 3.3.6 | 5 | 包括 `SAM3Segment` |
| `comfyui-wanvideowrapper-offline` | 1.4.14 | 4 | FantasyPortrait |
| `comfyui-painternodes-offline` | 1.4.12 | 2 | `PainterVideoCombine`、`PainterVideoCombine2` |
| `comfyui-facefusionapi-node-offline` | 1.0.4 | 1 | `FacefusionAPINode` |
| `comfyui_ultimatesdupscale-offline` | 1.7.6 | 1 | `UltimateSDUpscaleGuider` |
| `scheduler-monitor-offline` | 1.0.6 | 1 | `SchedulerMonitorNode` |

注册检查不会提交工作流，也不验证模型推理或外部服务。常规冒烟仍为 109 条工作流。执行 Whisper、SAM3、DWPose 或 FantasyPortrait 前请按对应包说明准备本地模型和运行依赖。说话人分离还需配置 Pyannote 或 NeMo。`FacefusionAPINode` 依赖外部接口，本地 `FaceFusionNode` 的用例只覆盖本地引擎。监控服务需单独配置和验证。

### 语音模型生命周期回归

这四个版本保留原有节点 ID 和注册来源，工作流清单的计数不变。独立的离线包回归覆盖下表场景，不计入上方 109 条常规工作流。

| 版本与变更 | 核对内容 |
| --- | --- |
| [Chatterbox 1.1.1](https://github.com/allenflux/comfyui-for-chatterbox-offline/blob/main/OFFLINE-RUNTIME.md) | 默认音色合成、Perth 水印检测、Whisper 转写比对、显存回收与中断清理 |
| [Qwen3-TTS 1.1.1](https://github.com/allenflux/comfyui-fl-qwen3tts-offline/pull/2) | 12 Hz 模型、编解码器、缓存提示张量和中断后的重新加载 |
| [VoxCPM2 0.3.8](https://github.com/allenflux/comfyui-voxcpm2-offline/pull/1) | `force_offload`、自动复用、异常清理和临时 PCM WAV。真实权重测试只加载和卸载模型 |
| [MTB 0.5.16](https://github.com/allenflux/comfy-mtb-offline/pull/1) | Whisper 解码长度、注意力掩码、分段转录与模型卸载 |

### Chatterbox 完整合成检查

可单独提交[中文示例](examples/Chatterbox-zh.api.json)或[英文示例](examples/Chatterbox-en.api.json)。工作流连接 `ChatterboxTTS` 和 `PreviewAudio`，使用默认音色，生成临时 FLAC。先按[离线说明](https://github.com/allenflux/comfyui-for-chatterbox-offline/blob/main/OFFLINE-RUNTIME.md)安装六份模型文件和 Perth 水印文件。

检查任务完成状态及临时音频，预期为 24 kHz 单声道、非静音。需要检查水印与卸载时，可运行节点包内的 `tests/check_real_synthesis.py`。固定种子用于复测，跨设备的波形与时长可能不同。

## 旧工作流和节点来源

以下两个节点保留原来的 `class_type`、输入和输出顺序。

| 工作流节点 | 当前注册来源 | 安装说明 |
| --- | --- | --- |
| `PainterI2V` | [PainterNodes 1.4.12](https://github.com/allenflux/comfyui-painternodes-offline) | 已包含图生视频节点。独立 PainterI2V 1.0.3 仅供未安装 PainterNodes 的环境使用。 |
| `SimpleGenImageInterface` | [Extra API 0.1.3](https://github.com/allenflux/comfyui-extra-api-offline) | API Tools 1.1.9 保留 11 条 HTTP 路由，画布注册数为 0。单独安装 API Tools 的环境需补装 Extra API。 |

[旧工作流兼容性回归](examples/legacy-nodes/)可作为独立的 Jenkins 步骤运行。它核对两份旧 Painter 工作流中第 183 号节点的连线和输出、三种图片输入的 13 个接口输出以及 5 类异常后的恢复。使用真实 Wan VAE 时会额外验证 5 帧编码。

## 本地 Wan 与在线 Dreamina

Dreamina 1.0.6 保留三个在线节点。文生视频可选节点参数或环境变量，两个图生视频节点各有独立的配置要求，详见[服务配置表](examples/Wan-2.1-T2V.md#dreamina-服务配置)。`config_contract` 模式检查文生视频缺配置时的错误和恢复，不提交远程生成任务。

本地文生视频可直接导入 [Wan 界面工作流](examples/Wan-2.1-T2V.workflow.json)。[使用说明](examples/Wan-2.1-T2V.md) 列出了模型文件、API 模板和无声 MP4 的输出方式。安装了 R3 节点并挂载对应模型的实例无需再装节点。

## 本地 FaceFusion 验证

`comfyui-facefusion-node-offline@1.1.0` 内置引擎。模型和同名校验文件放在 `ComfyUI/models/facefusion`。常规用例 026 仅检查检测参数。可靠性模式 `config_contract` 以小尺寸纯色图检查缺少目标时的错误提示，随后运行恢复用例。

使用 [图片模板](examples/FaceFusion-image.api.json) 或 [视频模板](examples/FaceFusion-video.api.json) 单独测试真实推理。将获授权的 `source.png` 和 `target.png` 或 `target.mp4` 放在实例输入目录。将模板作为 `POST /prompt` 的 `prompt` 字段提交，并检查执行历史中的节点 3 和输出文件。模板需要 CUDA 和真实模型，会写入输出目录，未加入默认批量任务。请勿将个人素材或密钥提交到本仓库。

### 5090 上的三项可选回归

三张图均使用 CUDA。将 JSON 作为 `POST /prompt` 的 `prompt` 字段，串行提交。按返回的 `prompt_id` 查询执行历史，确认 3 号节点没有命中执行缓存，并解码校验 `output/FaceFusionChecks` 中的文件。测试会保留输出，请为定时任务设置保留期限。

| 工作流 | 输入与处理器 | 输出检查 |
| --- | --- | --- |
| [合成图片](examples/FaceFusion-smoke-image.api.json) | 纯色输入，启用人脸增强 | PNG，192 × 160 |
| [合成视频](examples/FaceFusion-smoke-video.api.json) | 纯色帧批次，启用人脸增强 | H.264 MP4，192 × 160，7 帧，24 fps |
| [同图换脸](examples/FaceFusion-same-image.api.json) | 同一张公开样图，默认 `hyperswap_1a_256` | PNG，512 × 512，输出与输入存在像素差异 |

前两项无需预置图片，验证执行与编码。第三项使用 [scikit-image 0.25.2 的 astronaut.png](https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/data/astronaut.png)。在输入目录预置为 `ff110-fixture-88431cd9-f1939afb.png`，SHA-256 为 `88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5`。这三项均不评价跨人物换脸效果或长视频稳定性。

## 先运行一条

在装有 Python 3.10 或更高版本的执行机上进入仓库根目录。先运行离线自检，确认工作流与断言一致。这一步不会连接 ComfyUI。

```sh
python3 -B -m unittest -v test_check test_reliability
```

将 `COMFY_URL` 设为测试实例的 **API 根地址**。可以包含反向代理前缀，请直接使用最终地址，去掉账号、密码、查询参数和页面片段。默认值仅适用于本机的 8188 端口。

```sh
python3 check.py --registration-only --only 005
python3 check.py --only 005
```

`005` 验证整数计算和文本预览。下面的命令可以分别执行指定图像与文本用例、运行全部用例、要求服务端报告 CUDA 设备。

```sh
python3 check.py --only 005,015
python3 check.py
python3 check.py --require-cuda
```

若需要对刚执行过的用例做独立验证，请先阅读下方缓存说明。需要认证时，命令行可通过受保护的环境变量 `COMFY_API_TOKEN` 发送 Bearer 令牌；针对反向代理或 Cloudflare Access 保护的 HTTPS 实例，也可通过 `COMFY_COOKIE`（完整 Cookie 字符串或 `CF_Authorization` 值）或 `CF_ACCESS_CLIENT_ID` / `CF_ACCESS_CLIENT_SECRET` 传参鉴权。远程调用请使用 HTTPS，避免把凭据写入命令、工作流和构建参数。

## 可选的可靠性测试

以下三种模式都要求空闲的 CUDA 测试实例。先确认没有其他任务，并为每次测试指定新的报告目录。建议先运行一轮。

| 模式 | 检查内容 |
| --- | --- |
| `negative` | 提交无效类型、缺失参数、断开的连接、越界尺寸、错误脚本等异常输入。每例后更换输入，重新执行对应的正常工作流并检查输出。此模式只运行一遍 |
| `soak` | 轮换输入值、图像尺寸和批量大小，重复执行一组图像和数值工作流并核对预览 |
| `vae` | 每轮运行 4 组 [VAE 编解码测试](examples/vae-roundtrip.json)，服务端需事先准备可由 VAE 加载器选择的 `ae.safetensors` |

```sh
python3 -B reliability.py --mode negative --url "$COMFY_URL" --rounds 1 --reports reports/negative-1
python3 -B reliability.py --mode soak --url "$COMFY_URL" --rounds 1 --reports reports/soak-1
python3 -B reliability.py --mode vae --url "$COMFY_URL" --rounds 1 --reports reports/vae-1
```

在 ComfyUI 同一 Linux 容器内，PID 1 为服务进程并使用 cgroup v2 时，可用默认本机地址加 `--local-cgroup` 记录进程 RSS、容器用量和内存事件。远程 Jenkins 不读取执行机的 cgroup。

可靠性测试采样服务端可用内存、显存和 PyTorch 保留显存。发现队列占用、资源余量不足或监测异常时会停止后续提交。采样可能漏掉瞬时峰值，单次可用内存下降也不足以判断内存泄漏。对比多轮相同负载后的趋势，并结合服务端容器的内存事件、重启记录和日志判断是否发生 OOM。请勿在共享实例上故意耗尽内存。

## 接入 Jenkins

1. 使用支持 Declarative Pipeline、JUnit 和归档构件的 Jenkins，选择具备 POSIX shell 与 Python 3 的执行机。执行机需要能访问测试实例，CUDA 设备在 ComfyUI 服务端检查。
2. 从受信任的分支加载 [Jenkinsfile](Jenkinsfile)。限制能修改任务、指定目标地址或查看构建记录的人员。公共仓库中不需要存放部署地址或密钥。
3. 在私有任务中填写参数。建议首次设置 `ONLY=005` 并勾选 `REGISTRATION_ONLY`，确认网络和注册信息后取消勾选。常规模式留空 `ONLY` 可运行当前清单中的所有用例。

| 参数 | 默认值 | 用途 |
| --- | --- | --- |
| `COMFY_URL` | 空，必填 | 可从执行机访问的 ComfyUI API 根地址。构建参数对有权限的人可见 |
| `TEST_MODE` | `standard` | 默认执行 `check.py`，可改选 `negative`、`soak` 或 `vae`。后三种模式要求清空 `ONLY` 并关闭 `REGISTRATION_ONLY`，否则构建在提交前失败 |
| `SOAK_ROUNDS` | `6` | `soak` 和 `vae` 的轮数，范围为 1 至 100 |
| `ONLY` | 空 | 以英文逗号分隔的三位用例编号，例如 `005,015`，不要加空格 |
| `REGISTRATION_ONLY` | 关闭 | 只查询系统与节点注册信息，不向队列提交任务 |
| `REQUIRE_CUDA` | 关闭 | 仅控制常规模式。开启后要求 `/system_stats` 中至少一个设备的类型为 `cuda`，不保证每条工作流都使用 GPU |

流水线禁止同一任务并发运行，整次构建上限为 180 分钟。仓库没有配置定时触发。设置定时任务时，请在私有 Jenkins 配置中提供目标地址，并为任务预留独占测试实例。公开模板会移除继承的 API 令牌，防止凭据被发送至构建参数指定的地址。需认证的实例可由受控代理接入，或在私有流水线中先校验并固定目标地址，再绑定凭据。

## 缓存、队列与报告

- 若 ComfyUI 报告命中了目标节点缓存，结果为 `cached`。即使预览正确，本次也没有证明节点重新执行。需要每次重跑时，可为专用测试实例启用 `--cache-none`。运行器不会清理服务端缓存或中断其他任务。
- 提交前发现队列非空会返回 `busy`。超时、显存不足、部分限流或服务不可用错误也会停止后续提交。未执行的用例通常标为 `stopped`。客户端超时后已提交的任务可能仍在运行，请先检查服务端队列。
- 常规模式默认单例轮询时限为 90 秒，可用 `--timeout` 调整。单次 HTTP 请求超时最长 30 秒。运行器会访问 `/system_stats`、`/object_info`、`/prompt`、`/history` 以及临时图像的 `/view`。
- 常规模式本地报告默认写入 `reports/`，可通过 `--reports` 改目录。Jenkins 使用按构建编号隔离的目录，归档 `summary.json` 与 `junit.xml`，并发布 JUnit 结果。可靠性模式还会归档 `metrics.json`，其中包含逐例状态、耗时、资源采样和停止原因。建议仅在私有任务中保存这些报告。
- JSON 的 `counts` 汇总执行结果，`packages` 单列注册检查。JUnit 把 `cached`、`busy`、`stopped` 记为跳过。只要存在失败或跳过，运行器就返回非零退出码，流水线不会把这次运行标成全部通过。

## 扩展检查范围

[workflows](workflows/) 中的文件是 API 格式的节点图。新增用例时，请选用可重复生成的合成数据，让目标节点的输出实际连接到 `PreviewImage` 或 `PreviewAny`，并在 [cases.json](cases.json) 声明文件名、包名、目标和预览节点编号，以及尺寸或文本断言。提交前运行本地自检。

若要覆盖没有安全执行用例的包，可在私有环境中用 `--inventory` 指定部署清单。该文件的 `packages` 数组中每项包含 `name` 和 `class_types`，后者为节点 ID 列表。仓库根目录若存在 `inventory.json`，其格式应为包名到节点 ID 列表的映射。显式清单优先，空列表会被跳过。提供清单后，`--only` 只筛选执行用例，注册检查仍覆盖清单中的全部非空项。

[offline-172.json](inventories/offline-172.json) 保留旧版安装包的静态提取结果，部分动态注册节点未列出。[deployment-r3.json](inventories/deployment-r3.json) 保留旧的 169 个来源和 4,700 个 ID，供 R3 环境核对。

## 增强能力（缓存刷新、随机纹理图、OOM 边界保护与内存泄漏检测）

- **防缓存真执行（`--bust-cache`）**：在 `check.py` 运行前调用 `POST /free` 清理 ComfyUI 执行缓存，避免常驻实例命中 `cached` 跳过真实执行。
- **随机纹理图输入（`--random-images` / `--image-url`）**：
  - 默认使用纯 Python 标准库实时生成带渐变、几何色块与高频纹理的随机 PNG，通过 `POST /upload/image` 覆盖写入固定临时文件名（不堆积磁盘），并将工作流中的 `EmptyImage` 替换为 `LoadImage`（批次 > 1 自动衔接 `RepeatImageBatch`）。
  - 如需使用自有 HTTP 存储服务中的图片，可额外传入 `--image-url <URL>`（或环境变量 `COMFY_RANDOM_IMAGE_URL`），runner 会自动下载上传并通过核心 `ImageScale` 节点适配到工作流目标分辨率。
- **前端离线资源巡检（`--check-extensions`）**：拉取 `/extensions` 列表，校验非核心扩展 JS/CSS 返回 HTTP 200 且不含常见外网 CDN 链接。
- **真实 OOM 边界预检（`reliability.py --mode oom_guard`）**：向 `ImageResizeKJv2`（CPU/GPU）、`VHS_DuplicateImages`、`TransitionMask+`、`MaskExpandBatch+` 发送极小输入但输出需求 96–512 GiB 的边界请求，断言 `_offline_memory` 预检毫秒级优雅拒绝且随后正常恢复工作流通过。
- **脱敏缺失配置契约（`reliability.py --mode config_contract`）**：安全校验已安装的脱敏 API/媒体节点在缺配置或空输入时快速返回明确报错，不发起真实外部请求。
- **Soak 内存泄漏净增量检测**：`reliability.py --mode soak` 支持 `--soak-profile extended`（新增 KJNodes 缩放 + VHS 帧批处理）、`--random-images`，并在前后释放缓存对比 RAM/VRAM 净下降量（`--max-ram-drop-gib` / `--max-vram-drop-gib`）。
- **VAE 模式提供方配置**：`reliability.py --mode vae` 新增 `--clahe-package any`，可兼容未安装 `comfyui-off-suite-offline` 但安装了其他 `Apply CLAHE` 节点的环境。
- **重模型与视频生成真推理（`reliability.py --mode heavy_video`）**：自动从 `/object_info` 探测已挂载的重模型与视频权重，按序执行 **FLUX.1-dev 12B FP8 → Wan2.1 14B T2V GGUF（17 帧 + 33 帧阶梯 + `VHS_VideoCombine` H.264 MP4 真实编码与 `ftyp` 封装校验）→ 反向切回 FLUX.1-dev 12B**，并在结束卸载模型后记录峰值 VRAM / RAM 及卸载残留量。
- **长时间混合工况耐力压测与 Pod 重启检测（`endurance.py`）**：支持自定义持续时长（`--duration-hours`，如 8–10 小时通宵压测），循环混合 109 条工作流（随机纹理图）、长稳批处理、OOM 边界、畸形参数、脱敏契约、真实 VAE 与 12B/14B 视频生成（默认过程不调用 `/free`）。通过 `/history` 滚动金丝雀、`temp/` 临时图 404 金丝雀与 502/503 断链探活三信号实时捕捉 Pod 重启；配合 `--stop-on-restart` 一旦检测到重启立即终止并归档现场报告（`endurance_summary.json`、`endurance_timeline.jsonl`、`junit.xml`）。
