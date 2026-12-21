# 旧工作流兼容性回归

可以在运行中的实例上检查实际注册来源和执行结果，也可以在独立 CPU 进程中逐项对照新旧 ZIP。两种检查均不会向现有 ComfyUI 安装目录写入节点。

## 在运行中的 ComfyUI 上测试

三个 API 工作流均使用合成输入，生成临时预览。它们不会运行扩散采样，也不会写入正式输出目录。

| 工作流 | 输入及关键连线 | 预期结果 |
| --- | --- | --- |
| [SimpleGenImageInterface](SimpleGenImageInterface.api.json) | `22` 号节点使用内嵌 RGBA 图片，`model=none` 要求存在至少一个本地 checkpoint | 第 11、12 号输出分别预览图片和蒙版，尺寸都为 96 × 64。文本预览包含 `A blue tile` |
| [PainterI2V](PainterI2V.api.json) | 保留 `workflows.json` 中的 `183` 号节点和四路输入，运动幅度 1.15 | 解码第 2 号输出，得到 5 帧 96 × 64 的预览 |
| [PainterI2V 连线版](PainterI2V-linked.api.json) | 按旧对比工作流连接尺寸和帧数，共七路输入，运动幅度 1.2 | 同上，并检查 Easy Use 的整数连线 |

Painter 测试使用 `umt5_xxl_fp8_e4m3fn_scaled.safetensors` 和 `wan_2.1_vae.safetensors`。两个工作流以合成色块替换原始首帧，缩小尺寸后直接解码初始潜变量。预览用于检查执行路径与尺寸，无法判断运动或生成质量。

在 Jenkins 的独立 Shell 步骤中从仓库根目录运行。设置 `COMFY_URL` 指向空闲测试实例，默认连接本机 8188 端口。凭据按[主文档](../../README.md)通过环境变量注入。

```sh
python3 -B examples/legacy-nodes/live.py --run --report reports/legacy-live.json
```

省略 `--run` 可只查注册来源、端口与模型选项。执行时逐条检查队列，随机改变输入颜色或种子，并拒绝目标节点命中缓存的结果。脚本核对临时 PNG 的数量、尺寸与 CRC。超时后不会打断其他任务。

## 在独立进程中对照新旧 ZIP

在已安装 ComfyUI 依赖的 Python 环境里运行。将 `COMFY_ROOT` 设为包含 `nodes.py` 和 `execution.py` 的源码目录，将 `NODE_ARCHIVES` 指向以下五个 ZIP 所在的目录。

| 本地文件 | 用途 |
|---|---|
| `comfyui-painteri2v-offline-1.0.3.zip` | 旧版节点和两份工作流样例 |
| `comfyui-painternodes-offline-1.4.11.zip` | 提供 `PainterI2V` |
| `comfyui-api-tools-offline-1.1.8.zip` | 旧接口、路由和执行行为对照 |
| `comfyui-api-tools-offline-1.1.9.zip` | 保留 HTTP 路由，移除重名节点注册 |
| `comfyui-extra-api-offline-0.1.3.zip` | 提供 `SimpleGenImageInterface` |

脚本在加载任何节点前，按 [PINS](legacy_probe.py) 中的 SHA-256 逐个核验文件。缺包或内容不一致会退出。测试令牌在本地临时生成，报告不记录令牌。ZIP、模型和凭据均无需提交到仓库。

### 在 Jenkins 中运行

从仓库根目录执行以下 Shell 步骤。每个加载顺序使用独立的 Python 进程。可设置 `WAN_VAE` 指向本地 Wan 2.1 VAE 的 `.safetensors` 文件，增加真实编码检查。

```sh
set -eu
set -- --archives "$NODE_ARCHIVES" --comfy-root "$COMFY_ROOT"
if [ -n "${WAN_VAE:-}" ]; then
    set -- "$@" --wan-vae "$WAN_VAE"
fi
probe=examples/legacy-nodes/legacy_probe.py
python -B "$probe" "$@" --report reports/legacy-extra-first.json
python -B "$probe" "$@" --api-first --report reports/legacy-api-first.json
```

任一命令非零退出即判失败。成功后归档当前构建的 `reports/legacy-*-first.json`，两份报告均应包含 `"passed": true`。请保留 Python 断言，脚本会拒绝使用 `-O` 运行。

### 离线对照范围

- 对照两份旧工作流中第 183 号节点的原始连线和参数，用合成条件和测试 VAE 运行 832 × 480、81 帧的片段。逐项比较正向条件、负向条件和潜变量。指定真实 VAE 时另测 96 × 64、5 帧。
- 按旧接口构造无图、RGB 和 RGBA 请求，核对 13 个输出。检查无模型、模型名错误、无效 Base64、非图片、超限输入及异常后的恢复。
- 对比 11 条 API Tools 路由，在进程内调用模型列表处理函数，验证未配置、未授权和授权时分别返回 503、401 和 200。

本测试使用临时模型文件名和本地请求，不做完整视频采样、GPU 性能测试或外部 HTTP 连通性检查。报告中的 `missing_optional_modules` 会列出本机缺少的显卡监控或音频依赖。
