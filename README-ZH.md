# WorldSeek-Embedding-Mini

<p align="center">
  <b>语言</b>: <a href="./README.md">English</a> | 简体中文
</p>

<p align="center">
  <img src="./image/worldseek_logo.png" alt="WorldSeek logo" width="260">
</p>

> [!Note]
> 本仓库包含 WorldSeek-Embedding-Mini 的三种格式：SafeTensors（vLLM，NVIDIA GPU）、GGUF（llama.cpp）和 ONNX。ONNX 分为电脑版（CPU、NVIDIA CUDA、Windows DirectML）和手机版（高通 QNN，运行在骁龙 NPU 上）两套，各自独立。每种格式都附带配置文件、分词器和推理脚本。
>
> 所有格式来自同一次训练，输出位于同一个向量空间。SafeTensors 和 ONNX 电脑版保留训练得到的量化码；GGUF 和 ONNX 手机版为适配各自的引擎另行处理，分数略低。各格式的准确率见[推理速度与格式一致性](#推理速度与格式一致性)。

WorldSeek-Embedding-Mini 把文本、图像和图文组合编码为同一空间中的 **768 维向量**，用于以文搜图、以图搜图、图文问答检索、相似度计算和分类。它沿用 Google EmbeddingGemma 2 的文本与视觉结构，以 Qwen3-VL-Embedding-8B 和 WeMM-Embedding-9B 为教师，直接在混合 3/4 位量化格式上做蒸馏训练。权重文件只有 **196 MB**，在 MMEB-V2 图像 36 个任务上取得 **60.8** 的平均 Hit@1，比 bf16 源模型的公开分数高 3.5 分，权重仅为后者的 22%。

---

## 资源

- 官网：https://www.worldseek-ai.com/
- ModelScope: https://modelscope.cn/models/WorldSeek-AI/WorldSeek-Embedding-Mini
- Hugging Face: https://huggingface.co/WorldSeek-AI/WorldSeek-Embedding-Mini 
- 技术报告：https://arxiv.org/abs/2612.28382

---

## 模型文件

| 格式及仓库内目录 | 适用引擎 | 模型文件大小 | 含配套文件的下载大小 | 模型文件 |
| --- | --- | ---: | ---: | --- |
| SafeTensors<br>`WorldSeek-Embedding-Mini/` | vLLM 加随附插件 · NVIDIA GPU | 196.15 MB | **228.49 MB** | [model.safetensors](WorldSeek-Embedding-Mini/model.safetensors) |
| GGUF mixed34<br>`WorldSeek-Embedding-Mini-GGUF/` | llama.cpp · CUDA | 283.04 MB | **283.04 MB** | [WorldSeek-Embedding-Mini-mixed34.gguf](WorldSeek-Embedding-Mini-GGUF/WorldSeek-Embedding-Mini-mixed34.gguf)<br>[mmproj-WorldSeek-Embedding-Mini-mixed34.gguf](WorldSeek-Embedding-Mini-GGUF/mmproj-WorldSeek-Embedding-Mini-mixed34.gguf) |
| ONNX 电脑版<br>`WorldSeek-Embedding-Mini-ONNX/` | ONNX Runtime · CPU / NVIDIA CUDA / DirectML | 224.74 MB | **228.23 MB** | [desktop-text-native34.onnx](WorldSeek-Embedding-Mini-ONNX/desktop-text-native34.onnx)<br>[desktop-text-native34.weights](WorldSeek-Embedding-Mini-ONNX/desktop-text-native34.weights)<br>[desktop-vision-native34-960x672.onnx](WorldSeek-Embedding-Mini-ONNX/desktop-vision-native34-960x672.onnx)<br>[native-embedding.bin](WorldSeek-Embedding-Mini-ONNX/native-embedding.bin) |
| ONNX 手机版<br>`WorldSeek-Embedding-Mini-ONNX-QNN/` | ONNX Runtime · 高通 QNN HTP | 214.15 MB | **223.55 MB** | [text-body-native34.onnx](WorldSeek-Embedding-Mini-ONNX-QNN/text-body-native34.onnx)<br>[vision70-native34.onnx](WorldSeek-Embedding-Mini-ONNX-QNN/vision70-native34.onnx)<br>[mini-shared.weights](WorldSeek-Embedding-Mini-ONNX-QNN/mini-shared.weights)<br>[native-embedding.bin](WorldSeek-Embedding-Mini-ONNX-QNN/native-embedding.bin) |

- SafeTensors 保留训练得到的量化码，加载时需要配套的分词器、配置和插件；目录内含标准分词器 `tokenizer.json`（32.17 MB）。
- GGUF 将权重重新量化，文本主干与视觉投影器分别存放；视觉投影器是带 `mmproj-` 前缀的文件，其中的位置嵌入表以 FP16 保存。分词器内置于文本 GGUF 中。
- ONNX 电脑版保留训练得到的量化码，不做激活值量化，序列长度可变，图片按 960×672 编码。手机版通过高通 QNN 在骁龙手机的 NPU 上运行，为此固定了输入形状并做了激活值量化，图片按 480×336 编码。两者的下载大小都包含压缩分词器和脚本；手机版还包含部署脚本、已编译的 arm64 程序和源码。
- 大小按字节数计算，1 MB = 1,000,000 字节。推理引擎、驱动和系统运行库需另行安装。

---

## 模型特点

- **图文统一向量空间**：文本、图像、图文组合都输出 L2 归一化的 768 维向量，向量点积即余弦相似度，可以直接混合检索。
- **小体积、高图像分数**：196 MB 的权重在 MMEB-V2 图像任务上超过 877.6 MB 的 bf16 源模型和 387.7 MB 的官方 int4/int8 版本。
- **训练时即量化**：从蒸馏阶段起就在最终的混合 3/4 位格式上训练，而不是训练完成后再量化，发布的权重就是训练时使用的量化码。
- **多种推理入口**：vLLM 提供 OpenAI 兼容的 `/v1/embeddings` 接口；llama.cpp 适合轻量部署；ONNX 电脑版可在 CPU、NVIDIA 显卡，或在 Windows 上通过 DirectML 用任意显卡运行，手机版可在骁龙手机的 NPU 上独立提供 HTTP 服务。

---

## 架构

WorldSeek-Embedding-Mini 使用 EmbeddingGemma 2 的文本–图像结构，未做修改，去掉了音频分支。图像先切成 16×16 图块，经 16 层视觉编码器、3×3 池化和 768 → 512 投影，变成视觉 token，填入文本序列中的图片占位。文本编码器共 24 层，每层包含注意力、门控前馈网络和 PLE（逐层输入嵌入）分支。最后对所有 token 做掩码平均池化，投影到 768 维并做 L2 归一化。

<p align="center">
  <img src="./image/architecture-ZH.png" alt="WorldSeek-Embedding-Mini 架构图" width="90%">
</p>

全部线性层按每 128 个权重一组量化，每组保存一个 16 位缩放系数和一个 4 位零点。注意力和 PLE 分支使用 4 位；前馈网络在文本编码器前 18 层和视觉编码器前 10 层使用 3 位，其余层使用 4 位。词向量表使用 3 位，按 256 个一组量化，24 个特殊 token 的向量不量化。全部 438.8M 参数平均每个参数占 3.58 位（含缩放系数和零点）。推理时内核把权重分块展开为 bf16 再计算，累加使用 fp32，因此量化减少的是存储和显存带宽，不降低计算精度。

---

## 模型概览

| 特性 | 值 |
|---|---|
| 类型 | 文本 / 图像嵌入模型 |
| 参数量 | 438,760,472（文本编码器 0.27B） |
| 向量维度 | 768，L2 归一化 |
| 支持的输入 | 文本、图像、图文组合 |
| 每张图的视觉 token | 280 |
| 权重格式 | 混合 3/4 位量化（分组 128；词向量表分组 256） |
| 权重文件大小 | 196.15 MB（SafeTensors） |
| 源模型 | Google EmbeddingGemma 2 |
| 蒸馏教师 | Qwen3-VL-Embedding-8B、WeMM-Embedding-9B |
| 推理后端 | vLLM（随附插件）/ llama.cpp / ONNX Runtime（CPU、CUDA、DirectML、高通 NPU） |
| 许可协议 | Apache 2.0 |

---

## Benchmark 结果

以下分数均为 Hit@1 或 MTEB 的标准指标，越高越好。WorldSeek-Embedding-Mini 的分数用 SafeTensors 权重、每张图 280 个视觉 token、官方评测代码测得。评测前剔除了与训练数据重叠的 2,402 个查询（共 36,000 个），剔除前后的总分都是 60.8。

### 准确率与权重大小

<p align="center">
  <img src="./image/accuracy-size-ZH.png" alt="MMEB-V2 准确率与权重大小" width="100%">
</p>

### MMEB-V2 图像

<p align="center">
  <img src="./image/MMEB-V2-ZH.png" alt="MMEB-V2 图像 benchmark 对比" width="90%">
</p>

提升主要来自分布内任务（20 个任务，62.7 分），这些任务的训练集参与了蒸馏；分布外任务（16 个任务）为 58.4 分，与源模型公开的 59.4 分基本持平，差距在统计误差范围内。与参数量大得多的模型相比，差距仍然明显：比 Qwen3-VL-Embedding-2B 低 14.2 分，比两个 8B、9B 教师低 19.3 和 21.1 分，问答类任务差距最大。

### MMTEB 文本

<p align="center">
  <img src="./image/MMTEB-ZH.png" alt="MMTEB 文本 benchmark 对比" width="90%">
</p>

在文本检索上，WorldSeek-Embedding-Mini 以源模型 22% 的体积拿到 60.4 分，与源模型的 60.5 分持平，也高于 BGE-M3（54.6）和 mE5-large-instruct（57.1）。按任务平均为 57.8 分（源模型用同一套流程复跑为 60.5 分），差距主要来自分类（−5.0 分）和双语挖掘（−4.6 分）。

### 推理速度与格式一致性

<p align="center">
  <img src="./image/speed-ZH.png" alt="推理速度" width="100%">
</p>

不同格式在 MMEB-V2 的 GQA 子任务上的准确率。该任务共 1,000 道题，每题在 1,000 个候选答案中排序；最后一列剔除了 212 道与训练数据重叠的题。

| 设备与引擎 | 权重格式 | Hit@1（1,000 题） | 剔除重叠后（788 题） |
| --- | --- | ---: | ---: |
| RTX PRO 6000 · vLLM | SafeTensors | 72.50% | 73.48% |
| RTX PRO 6000 · llama.cpp | GGUF | 71.60% | 72.46% |
| RTX 3070 · vLLM | SafeTensors | 72.60% | 73.60% |
| RTX PRO 6000 · ONNX Runtime CUDA | ONNX 电脑版 | 72.80% | 73.98% |
| AMD EPYC 9335 · ONNX Runtime CPU | ONNX 电脑版 | 72.80% | 73.98% |

ONNX 电脑版在 RTX PRO 6000 上编码一条 128 token 文本约 17 毫秒，一张 960×672 图片加 16 个正文 token 约 49 毫秒（只计推理，不含加载和预处理）。

---

## 提示词

查询和文档使用不同的前缀，图片不加前缀：

| 输入 | 格式 |
| --- | --- |
| 检索查询 | `task: search result \| query: {查询内容}` |
| 被检索的文本 | `title: none \| text: {文本内容}` |
| 图片 | 直接传入图片，不加前缀 |

建库和查询应使用相同的前缀约定，否则检索效果会明显下降。

---

## 快速开始

下载所选格式时保留仓库内的目录结构。以下命令从模型仓库根目录执行。

### SafeTensors · vLLM

使用支持 BF16 的 NVIDIA GPU，在同一 Python 环境中安装支持 `embedding_gemma2` 的 vLLM、Triton、NumPy 和 Pillow。已验证版本为 vLLM v0.35.0（Python 3.12）。下载完整的 `WorldSeek-Embedding-Mini/` 目录后，在 vLLM 环境中安装一次随附的插件。

```bash
python -m pip install --no-deps ./WorldSeek-Embedding-Mini
```

启动嵌入服务：

```bash
VLLM_PLUGINS=worldseek_mini vllm serve ./WorldSeek-Embedding-Mini \
  --served-model-name worldseek-embedding-mini --runner pooling --dtype bfloat16 \
  --pooler-config '{"seq_pooling_type":"MEAN","use_activation":true}' \
  --max-model-len 8192 --max-num-seqs 8 --gpu-memory-utilization 0.30 \
  --host 127.0.0.1 --port 8000
```

服务就绪后，在另一个终端发送文本：

```bash
curl -fsS http://127.0.0.1:8000/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"worldseek-embedding-mini","input":"task: search result | query: 一只趴在键盘上的猫","encoding_format":"float"}'
```

响应中的 `data[0].embedding` 是一个 768 维的归一化向量。插件使用 `lowbit.json` 中的量化配置和 Triton 内核直接读取打包权重。[插件入口](WorldSeek-Embedding-Mini/worldseek_mini_vllm.py)

**使用限制**：打包权重需要 NVIDIA GPU、CUDA 和 Triton，不能用 `AutoModel.from_pretrained` 或 sentence-transformers 直接加载，需通过随附的 vLLM 插件或 `worldseek_mini_hf.py` 使用。打包权重降低了显存和存储占用，但 vLLM 下的吞吐低于反量化后的 bf16 权重，图片请求尤其明显。

### GGUF · llama.cpp

使用 llama.cpp `b12774` 或更新版本的 CUDA 构建。处理图片时需要同时加载视觉投影器：

```bash
llama-server -m WorldSeek-Embedding-Mini-GGUF/WorldSeek-Embedding-Mini-mixed34.gguf \
  --mmproj WorldSeek-Embedding-Mini-GGUF/mmproj-WorldSeek-Embedding-Mini-mixed34.gguf \
  --embedding --pooling mean --image-max-tokens 280 \
  -ngl 99 -c 2048 -np 1 --flash-attn off \
  --alias worldseek-embedding-mini --host 127.0.0.1 --port 8080
```

发送纯文本时，可复用上面的 `curl` 命令，将端口改为 `8080`。

**使用限制**：GGUF 权重经过重新量化，GQA 准确率比 SafeTensors 低约 1 个百分点。

<details>
<summary>以文搜图示例（Python）</summary>

将 `photo.jpg` 换成一张本地 JPEG，即可得到它与查询文本的余弦相似度。对多张候选图片按这个分数降序排列，即可用文本搜图。

```python
import base64
from math import hypot
from pathlib import Path

import requests


def embed(value):
    response = requests.post(
        "http://127.0.0.1:8080/v1/embeddings",
        json={"model": "worldseek-embedding-mini", "input": value, "encoding_format": "float"},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["data"][0]["embedding"]


query = embed("task: search result | query: 一只趴在键盘上的猫")
jpeg = base64.b64encode(Path("photo.jpg").read_bytes()).decode("ascii")
image_part = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + jpeg}}
picture = embed([{"content": [image_part]}])
similarity = sum(a * b for a, b in zip(query, picture)) / (hypot(*query) * hypot(*picture))
print(f"{similarity:.4f}")
```

### ONNX 电脑版 · CPU / CUDA / DirectML

电脑版使用 ONNX Runtime 1.24 或更新版本，按后端选择安装包（这几个包不能装在同一个环境里）：

| 后端 | 安装命令 |
| --- | --- |
| CPU | `python -m pip install -r WorldSeek-Embedding-Mini-ONNX/requirements.txt` |
| NVIDIA CUDA | `python -m pip install onnxruntime-gpu numpy pillow tokenizers`（需要 CUDA 12 和 cuDNN 9） |
| Windows DirectML（任意显卡，包括 AMD、Intel 核显） | `python -m pip install onnxruntime-directml numpy pillow tokenizers` |

```bash
python WorldSeek-Embedding-Mini-ONNX/embed.py --text 'task: search result | query: a cat on a keyboard' > text.json
python WorldSeek-Embedding-Mini-ONNX/embed.py --image photo.jpg > image.json
python WorldSeek-Embedding-Mini-ONNX/embed.py --provider cuda --text 'task: question answering | query: What color is the cat?' \
  --image photo.jpg > query.json
```

每条命令向标准输出写出一个 768 维的归一化向量。`--provider` 可选 `cpu`（默认）、`cuda` 或 `dml`。批量处理时，在同一个 Python 进程里多次调用 `embed.encode(...)`，可复用已加载的模型。

[embed.py](WorldSeek-Embedding-Mini-ONNX/embed.py) 负责分词、词向量查表、图像预处理和输出归一化。图片保留宽高比缩放进 960×672 画布，灰色居中补边，编码为 280 个视觉 token。序列最长 1,024 个位置：纯文本最多 1,022 个正文 token，带一张图时最多 740 个。文本主干从 `desktop-text-native34.weights` 读取外部权重，两个文件须放在同一目录。

`scripts/` 中是从 SafeTensors 权重重新导出电脑版 ONNX 并逐层核对权重的脚本。

**使用限制**：在 CPU 上编码一张图需要数秒（32 核 AMD EPYC 9335 约 2 秒，22 线程的 Intel 处理器约 5 秒），有 NVIDIA 显卡时建议使用 CUDA。电脑版把所有图片补边到 960×672，与 vLLM 的图像预处理不同，宽高比差别较大的图片两者编码结果会有差异，建库和查询宜使用同一种引擎。DirectML 已在 Intel Core Ultra 9 185H 的 Arc 核显上验证：输出与 CPU 一致，一张图约 2.9 秒、一条 128 token 文本约 0.19 秒，图片比同机 CPU（约 5.7 秒）快约一倍。

### ONNX 手机版 · 高通 QNN

> QNN（Qualcomm AI Engine Direct）是高通提供的 AI 推理软件栈，用于在骁龙芯片的 Hexagon NPU 上运行模型；HTP（Hexagon Tensor Processor）是其中负责张量计算的硬件单元。手机版通过 ONNX Runtime 的 QNN 执行后端（QNN EP）调用 HTP，因此文件夹以 `-QNN` 结尾。

手机版在骁龙手机上运行，由手机负责分词、图片预处理、NPU 推理和 HTTP 接口。图片按 480×336 编码为 70 个视觉 token，细节少于其他格式；序列固定为 128 个位置：纯文本最多 126 个正文 token，带图时最多 54 个。实测机型为 Redmi K60 Pro 和 Redmi K50G，环境为 ONNX Runtime 1.29.0、QNN EP 2.8.0 和 QAIRT 2.52.0。

首次部署时，在电脑上通过 ADB 把文件传给一台已授权的 arm64 骁龙手机。将最后一个参数换成该机型的 Android arm64 ONNX Runtime 和 QNN 库目录；部署过运行库的手机可省略该参数。多台设备同时在线时，先设置 `ANDROID_SERIAL`。

```bash
sh WorldSeek-Embedding-Mini-ONNX-QNN/android/install-phone.sh /path/to/arm64-v8a
```

从电脑执行以下命令，让手机在后台启动服务。命令返回后可以断开 ADB。

```bash
adb shell 'cd /data/local/tmp/worldseek-mini && ./phone-service.sh start'
```

首次加载模型可能需要几分钟。将 `PHONE_IP` 换成手机的 Wi-Fi 地址，从同一局域网的设备请求；手机本机也可用 `127.0.0.1`。服务默认监听全部网卡的 8081 端口，仅供可信局域网访问。

```bash
curl -fsS http://PHONE_IP:8081/health
curl -fsS http://PHONE_IP:8081/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"input":"task: search result | query: 一只趴在键盘上的猫"}'
```

响应的 `data[0].embedding` 是 768 维归一化向量。图片请求在 JSON 中传入 JPEG 或 PNG 图片字节的 Base64 字段 `image_base64`，图文请求同时提供 `input` 和 `image_base64`。查看状态或停止服务时，把启动命令中的 `start` 换成 `status` 或 `stop`；手机重启后需重新执行 `start`。

<details>
<summary>运行库、源码和电脑端校验</summary>

从三个 Android AAR 的 `jni/arm64-v8a/` 目录提取运行库并放在同一目录，包括 `libonnxruntime.so`、`libonnxruntime_providers_qnn.so`、`libQnnHtp.so` 及适配手机 Hexagon 架构的 Stub 和 Skel。[ONNX Runtime 1.29.0](https://repo.maven.apache.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/1.29.0/) · [QNN EP 2.8.0](https://repo.maven.apache.org/maven2/com/qualcomm/qti/onnxruntime-android-qnn/2.8.0/) · [QNN Runtime 2.52.0](https://repo.maven.apache.org/maven2/com/qualcomm/qti/qnn-runtime/2.52.0/) · [QNN 后端文档](https://onnxruntime.ai/docs/execution-providers/QNN-ExecutionProvider.html)

仓库附带已编译的 arm64 服务端和 QNN 工作进程。[手机 HTTP 源码](WorldSeek-Embedding-Mini-ONNX-QNN/android/src/phone-server/src/main.rs) · [手机预处理源码](WorldSeek-Embedding-Mini-ONNX-QNN/android/src/phone-server/src/input.rs) · [QNN 源码](WorldSeek-Embedding-Mini-ONNX-QNN/android/src/qnn_embed.cpp) · [HTTP 服务第三方声明](WorldSeek-Embedding-Mini-ONNX-QNN/android/src/phone-server/THIRD_PARTY_NOTICES.txt) · [QNN 工作进程第三方声明](WorldSeek-Embedding-Mini-ONNX-QNN/android/bin/NOTICE.txt)

如需从源码重建工作进程，设置 `ANDROID_NDK_HOME`、`NDK_HOST_TAG`、`ORT_INCLUDE_DIR` 和 `QNN_LIB_DIR` 后执行：

```bash
"$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/$NDK_HOST_TAG/bin/aarch64-linux-android28-clang++" \
  -std=c++17 -O2 -static-libstdc++ -Wl,-z,max-page-size=16384 -I"$ORT_INCLUDE_DIR" \
  WorldSeek-Embedding-Mini-ONNX-QNN/android/src/qnn_embed.cpp -L"$QNN_LIB_DIR" -lonnxruntime \
  -o WorldSeek-Embedding-Mini-ONNX-QNN/android/bin/qnn_embed
```

手机版文件夹里的 [embed.py](WorldSeek-Embedding-Mini-ONNX-QNN/embed.py) 可在电脑 CPU 上运行同一组手机模型，用于核对输出；加 `--prepare-for-android INPUT.bin` 可生成 `qnn_embed` 的输入文件。

</details>

---

## 局限性

- **文本分类和双语挖掘偏弱**：这两类任务比源模型低 4 到 5 分，以它们为主的场景，建议先在自己的数据上评估。
- **与大模型的差距**：图像分数仍明显低于 2B 及以上的多模态嵌入模型，问答类任务差距最大。
- **分布外任务**：MMEB-V2 的提升主要来自分布内任务；分布外任务与源模型基本持平，没有明显提升。
- **视觉 token 预算**：每张图从 280 个视觉 token 降到 140 个，MMEB-V2 约降 2 分（60.8 → 58.7）。

各格式的使用限制见[快速开始](#快速开始)中对应的小节。

---

## 训练

训练从 EmbeddingGemma 2 的 bf16 权重开始，全程在最终的混合 3/4 位格式上进行：先把源模型迁移到量化格式，再以 Qwen3-VL-Embedding-8B 和 WeMM-Embedding-9B 为教师分阶段蒸馏，最后对两个阶段的权重取平均后量化。详细流程和消融实验见技术报告。

---

## 致谢

WorldSeek-Embedding-Mini 以 [Google EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) 为基础，蒸馏教师为 [Qwen3-VL-Embedding-8B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-8B) 和 [WeMM-Embedding-9B](https://huggingface.co/tencent/WeMM-Embedding-9B)。感谢 Google、通义千问团队和腾讯发布这些模型。本模型与上述机构无关联，上述机构不对本模型作任何背书。

---

## 引用

如果你在研究或项目中使用本模型，请引用本模型发布，并同时引用上述上游模型：

```bibtex
@misc{wen2026worldseekembeddingmini196mbmultimodal,
      title={WorldSeek-Embedding-Mini: 196 MB Multimodal Embeddings via Grid-Native Distillation}, 
      author={Dailiang Wen and Zhaocheng Lin and Yijun Liang and Zhaokai Liang},
      year={2026},
      eprint={2612.28382},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2612.28382}, 
}
```

---

## 许可

模型权重采用 Apache License 2.0。使用和部署须同时遵守上游 Gemma 的使用政策。[许可证全文](LICENSE) · [上游署名](NOTICE) · [Gemma 使用政策](https://ai.google.dev/gemma/prohibited_use_policy)
