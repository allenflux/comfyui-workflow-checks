# 本地 Wan 2.1 文生视频与在线 Dreamina

Dreamina 1.0.6 继续提供一个文生视频和两个图生视频节点，需要连接已配置的服务。本地 Wan 2.1 使用挂载的模型生成无声视频。两种方式可以在同一台 5090 上使用，导入下方模板不会修改现有 Dreamina 工作流。

## 选择模板

| 用途 | 文件 | 设置 | 输出 |
| --- | --- | --- | --- |
| 拖进 ComfyUI 编辑 | [界面工作流](Wan-2.1-T2V.workflow.json) | 512 × 320，33 帧，20 步 | 写入 output/WanLocal |
| 后端调用 | [API 工作流](Wan-2.1-T2V.api.json) | 与界面版相同 | 写入 output/WanLocal |
| 快速检查 | [冒烟工作流](Wan-2.1-T2V-smoke.api.json) | 480 × 320，17 帧，3 步 | 临时 MP4，不写入 output |

三份模板都用 H.264、16 fps、单批次，输出无声。API 文件是节点图，提交到 ComfyUI 的 `POST /prompt` 时将它放入请求体的 `prompt` 字段。在执行历史中检查第 10 号节点的 `gifs` 和 MP4 文件。短片只用于验证流程，正式使用时按质量、显存和时长调整。

## 本地依赖

| 位置 | 文件或版本 |
| --- | --- |
| 扩散模型 | `models/diffusion_models/Wan2.1_gguf/wan2.1-t2v-14b-Q5_0.gguf` |
| 文本编码器 | `models/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors` |
| VAE | `models/vae/wan_2.1_vae.safetensors` |
| R3 已含节点 | `comfyui-gguf-offline@2.0.6`、`comfyui-videohelpersuite-offline@1.8.1` |

目录均相对于 ComfyUI。若权重已挂载到其他搜索路径，请按节点下拉列表选择对应名称，无需重复复制。安装参数保持 `--mode local --no-deps --exit-on-fail`。工作流本身不需要 Dreamina 服务地址、令牌或在线下载。

## 在工作流中选择生成方式

1. 在模板中修改 5 号正向提示词和 6 号负向提示词。7 号控制宽、高、帧数，8 号控制种子和步数。视频帧数使用 4 的倍数加 1。以 16 fps 计，33 帧约 2.06 秒，81 帧约 5.06 秒。扩大尺寸或增加帧数前先用小样本验证显存。
2. 若后续节点接收 IMAGE，将原文生视频输出改接 9 号 VAEDecode 的图像批次。10 号负责保存视频。原服务的任务状态、帧率、帧数和音频端口需分别处理。需要声音时给 10 号的 audio 接口连接本地音频。

## Dreamina 服务配置

| 1.0.6 节点 | 运行时配置 |
| --- | --- |
| 文生视频 `DreaminaSeedanceTextToVideo` | `use_env_url=true` 时读取 `DREAMINA_BASE_URL`。若在节点中填写 `base_url`，请关闭 `use_env_url`。 |
| 图生视频 `DreaminaSeedanceImageToVideo` | 读取 `DREAMINA_BASE_URL`。这个版本始终使用环境配置。 |
| 2.0 图生视频 `DreaminaSeedance20ImageToVideo` | 提交及轮询使用 `DREAMINA_TASK_BASE_URL` 和 `FRW_API_KEY`。上传本地图片还需 `DREAMINA_UPLOAD_BASE_URL`。提供现成的 `image_url` 可跳过上传。 |

服务地址应填写带协议的完整地址。认证信息由部署环境提供，避免写入工作流。Jenkins 的 `dreamina_missing_base_url` 故意关闭环境变量并传入空值，判断时应同时查看预期拒绝和后续恢复结果。该测试不验证远程服务是否可用。

## 验证范围

两份 API 图均通过断网 ComfyUI 的参数和连接校验。5090 已有相同的三个模型。抽查记录中，17 帧和 33 帧的三步视频各成功 3 次，采样均未命中缓存。历史 33 帧用例另启用了分块卸载。新增的 20 步模板未做 GPU 成片验收。模板不加入默认 Jenkins 用例，避免每轮都生成持久化视频。
