---
license: apache-2.0
pipeline_tag: feature-extraction
language:
  - multilingual
tasks:
  - multi-modal-embedding
  - image-text-retrieval
tags:
  - embedding
  - multimodal-embedding
  - sentence-similarity
  - quantized
  - vllm
  - gguf
  - onnx
---

# WorldSeek-Embedding-Mini

<p align="center">
  <b>Language</b>: English | <a href="./README-ZH.md">简体中文</a>
</p>

<p align="center">
  <img src="./image/worldseek_logo.png" alt="WorldSeek logo" width="260">
</p>

> [!Note]
> This repository contains WorldSeek-Embedding-Mini in three formats: SafeTensors (vLLM, NVIDIA GPU), GGUF (llama.cpp) and ONNX. ONNX comes in two independent packages, a desktop version (CPU, NVIDIA CUDA, Windows DirectML) and an Android version (Qualcomm QNN, running on Snapdragon NPUs). Each format ships with its configuration files, tokenizer and inference scripts.
>
> All formats come from the same training run and produce embeddings in the same vector space. SafeTensors and the ONNX desktop version keep the trained quantization codes; GGUF and the ONNX Android version are adapted to their engines and score slightly lower. See [Inference speed and format consistency](#inference-speed-and-format-consistency) for the accuracy of each format.

WorldSeek-Embedding-Mini encodes text, images and image–text pairs into one space of **768-dimensional vectors**, for text-to-image and image-to-image search, visual question answering by retrieval, similarity and classification. It keeps the text and vision architecture of Google EmbeddingGemma 2 and is distilled from Qwen3-VL-Embedding-8B and WeMM-Embedding-9B directly in a mixed 3/4-bit quantized format. The weight file is only **196 MB**, and the model reaches a mean Hit@1 of **60.8** on the 36 MMEB-V2 image tasks: 3.5 points above the published score of its bf16 source at 22% of its size.

---

## Resources

- Website: https://www.worldseek-ai.com/
- ModelScope: https://modelscope.cn/models/WorldSeek-AI/WorldSeek-Embedding-Mini
- Hugging Face: https://huggingface.co/WorldSeek-AI/WorldSeek-Embedding-Mini
- Technical report: https://arxiv.org/abs/2612.28382

---

## Model Files

| Format and directory | Engine | Model files | Download with supporting files | Files |
| --- | --- | ---: | ---: | --- |
| SafeTensors<br>`WorldSeek-Embedding-Mini/` | vLLM with the bundled plugin · NVIDIA GPU | 196.15 MB | **228.49 MB** | [model.safetensors](WorldSeek-Embedding-Mini/model.safetensors) |
| GGUF mixed34<br>`WorldSeek-Embedding-Mini-GGUF/` | llama.cpp · CUDA | 283.04 MB | **283.04 MB** | [WorldSeek-Embedding-Mini-mixed34.gguf](WorldSeek-Embedding-Mini-GGUF/WorldSeek-Embedding-Mini-mixed34.gguf)<br>[mmproj-WorldSeek-Embedding-Mini-mixed34.gguf](WorldSeek-Embedding-Mini-GGUF/mmproj-WorldSeek-Embedding-Mini-mixed34.gguf) |
| ONNX desktop<br>`WorldSeek-Embedding-Mini-ONNX/` | ONNX Runtime · CPU / NVIDIA CUDA / DirectML | 224.74 MB | **228.23 MB** | [desktop-text-native34.onnx](WorldSeek-Embedding-Mini-ONNX/desktop-text-native34.onnx)<br>[desktop-text-native34.weights](WorldSeek-Embedding-Mini-ONNX/desktop-text-native34.weights)<br>[desktop-vision-native34-960x672.onnx](WorldSeek-Embedding-Mini-ONNX/desktop-vision-native34-960x672.onnx)<br>[native-embedding.bin](WorldSeek-Embedding-Mini-ONNX/native-embedding.bin) |
| ONNX Android<br>`WorldSeek-Embedding-Mini-ONNX-QNN/` | ONNX Runtime · Qualcomm QNN HTP | 214.15 MB | **223.55 MB** | [text-body-native34.onnx](WorldSeek-Embedding-Mini-ONNX-QNN/text-body-native34.onnx)<br>[vision70-native34.onnx](WorldSeek-Embedding-Mini-ONNX-QNN/vision70-native34.onnx)<br>[mini-shared.weights](WorldSeek-Embedding-Mini-ONNX-QNN/mini-shared.weights)<br>[native-embedding.bin](WorldSeek-Embedding-Mini-ONNX-QNN/native-embedding.bin) |

- SafeTensors keeps the trained quantization codes and needs the bundled tokenizer, configuration and plugin; the directory contains the standard `tokenizer.json` (32.17 MB).
- GGUF re-quantizes the weights and stores the text backbone and the vision projector separately; the projector is the file with the `mmproj-` prefix, and its position-embedding table is stored in FP16. The tokenizer is built into the text GGUF.
- The ONNX desktop version keeps the trained quantization codes without activation quantization, accepts variable sequence lengths and encodes images at 960×672. The Android version runs on the NPU of Snapdragon phones through Qualcomm QNN; for this it fixes its input shapes, quantizes activations and encodes images at 480×336. Both downloads include the compressed tokenizer and scripts; the Android one also includes the deployment scripts, the compiled arm64 programs and their sources.
- Sizes are in bytes, 1 MB = 1,000,000 bytes. Inference engines, drivers and system runtimes are installed separately.

---

## Highlights

- **One space for text and images**: text, images and image–text pairs all produce L2-normalized 768-dimensional vectors; the dot product is the cosine similarity, so they can be searched together.
- **Small size, strong image scores**: the 196 MB weights score higher on MMEB-V2 image tasks than the 877.6 MB bf16 source and the 387.7 MB official int4/int8 release.
- **Trained in its quantized format**: distillation runs in the final mixed 3/4-bit format from the start instead of quantizing after training; the released weights are the codes used during training.
- **Several ways to serve**: vLLM with an OpenAI-compatible `/v1/embeddings` endpoint, llama.cpp for lightweight deployment, the ONNX desktop version on CPU, NVIDIA GPUs or any GPU through DirectML on Windows, and the ONNX Android version as a standalone HTTP service on the NPU of Snapdragon phones.

---

## Architecture

WorldSeek-Embedding-Mini uses the text–image architecture of EmbeddingGemma 2 without modification, with the audio branch removed. Images are cut into 16×16 patches and pass a 16-layer vision encoder, 3×3 pooling and a 768 → 512 projection; the resulting visual tokens fill the image slots of the text sequence. Each of the 24 text-encoder layers applies attention, a gated feed-forward network and a per-layer-embedding (PLE) branch. The embedding is the masked mean of all tokens, projected to 768 dimensions and L2-normalized.

<p align="center">
  <img src="./image/architecture-EN.png" alt="WorldSeek-Embedding-Mini architecture" width="90%">
</p>


All linear layers are quantized in groups of 128 weights, each group storing a 16-bit scale and a 4-bit zero point. Attention and PLE layers use 4 bits; feed-forward layers use 3 bits in the first 18 text layers and the first 10 vision layers and 4 bits in the others. The token-embedding table uses 3 bits in groups of 256, with the 24 special-token rows kept unquantized. Across all 438.8M parameters this is 3.58 bits per parameter, scales and zero points included. At inference the kernels expand weight tiles to bf16 and accumulate in fp32, so the low bit widths reduce storage and memory traffic, not arithmetic precision.

---

## Model Overview

| Property | Value |
|---|---|
| Type | Text / image embedding model |
| Parameters | 438,760,472 (text encoder 0.27B) |
| Embedding dimension | 768, L2-normalized |
| Inputs | Text, image, image + text |
| Visual tokens per image | 280 |
| Weight format | Mixed 3/4-bit (groups of 128; token embedding in groups of 256) |
| Weight file size | 196.15 MB (SafeTensors) |
| Source model | Google EmbeddingGemma 2 |
| Distillation teachers | Qwen3-VL-Embedding-8B, WeMM-Embedding-9B |
| Inference backends | vLLM (bundled plugin) / llama.cpp / ONNX Runtime (CPU, CUDA, DirectML, Qualcomm NPU) |
| License | Apache 2.0 |

---

## Benchmark Results

Scores are Hit@1 or the standard MTEB metrics; higher is better. WorldSeek-Embedding-Mini is evaluated with the SafeTensors weights, 280 visual tokens per image and the official evaluation code. 2,402 of the 36,000 MMEB-V2 queries that overlap with the training data were identified; the overall score is 60.8 with and without them.

### Accuracy vs. weight size

<p align="center">
  <img src="./image/accuracy-size-EN.png" alt="MMEB-V2 accuracy vs. weight size" width="100%">
</p>

### MMEB-V2 image

<p align="center">
  <img src="./image/MMEB-V2-EN.png" alt="MMEB-V2 image benchmark" width="100%">
</p>

The gain comes mainly from the 20 in-distribution tasks (62.7), whose training splits are used in distillation; on the 16 out-of-distribution tasks the model scores 58.4, on par with the published 59.4 of its source within the statistical uncertainty. Much larger models remain clearly ahead: Qwen3-VL-Embedding-2B by 14.2 points and the 8B and 9B teachers by 19.3 and 21.1 points, with the largest gap on question answering.

### MMTEB text

<p align="center">
  <img src="./image/MMTEB-EN.png" alt="MMTEB text benchmark" width="100%">
</p>

On text retrieval the model scores 60.4 at 22% of its source's size, on par with the source's 60.5 and above BGE-M3 (54.6) and mE5-large-instruct (57.1). Mean (Task) is 57.8 (60.5 for the source re-run with the same pipeline); the gap comes mainly from classification (−5.0 points) and bitext mining (−4.6 points).

### Inference speed and format consistency

<p align="center">
  <img src="./image/speed-EN.png" alt="Inference speed" width="100%">
</p>

Accuracy of the formats on the GQA task of MMEB-V2: 1,000 questions, each ranked against 1,000 candidate answers; the last column removes 212 questions that overlap with the training data.

| Device and engine | Weight format | Hit@1 (1,000) | Without overlap (788) |
| --- | --- | ---: | ---: |
| RTX PRO 6000 · vLLM | SafeTensors | 72.50% | 73.48% |
| RTX PRO 6000 · llama.cpp | GGUF | 71.60% | 72.46% |
| RTX 3070 · vLLM | SafeTensors | 72.60% | 73.60% |
| RTX PRO 6000 · ONNX Runtime CUDA | ONNX desktop | 72.80% | 73.98% |
| AMD EPYC 9335 · ONNX Runtime CPU | ONNX desktop | 72.80% | 73.98% |

On an RTX PRO 6000 the ONNX desktop version encodes a 128-token text in about 17 ms and a 960×672 image with 16 text tokens in about 49 ms (inference only, excluding loading and preprocessing).

---

## Prompts

Queries and documents use different prefixes; images take no prefix:

| Input | Format |
| --- | --- |
| Search query | `task: search result \| query: {query}` |
| Text being searched | `title: none \| text: {text}` |
| Image | Pass the image directly, without a prefix |

Use the same prefix convention when building the index and when querying; mixing them noticeably lowers retrieval quality.

---

## Quick Start

Keep the repository's directory layout when downloading a format. The commands below run from the repository root.

### SafeTensors · vLLM

Use an NVIDIA GPU with BF16 support and install, in one Python environment, a vLLM build that supports `embedding_gemma2`, Triton, NumPy and Pillow. Verified with vLLM v0.35.0 (Python 3.12). After downloading the whole `WorldSeek-Embedding-Mini/` directory, install the bundled plugin once in the vLLM environment:

```bash
python -m pip install --no-deps ./WorldSeek-Embedding-Mini
```

Start the embedding server:

```bash
VLLM_PLUGINS=worldseek_mini vllm serve ./WorldSeek-Embedding-Mini \
  --served-model-name worldseek-embedding-mini --runner pooling --dtype bfloat16 \
  --pooler-config '{"seq_pooling_type":"MEAN","use_activation":true}' \
  --max-model-len 8192 --max-num-seqs 8 --gpu-memory-utilization 0.30 \
  --host 127.0.0.1 --port 8000
```

Once the server is ready, send text from another terminal:

```bash
curl -fsS http://127.0.0.1:8000/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"worldseek-embedding-mini","input":"task: search result | query: a cat lying on a keyboard","encoding_format":"float"}'
```

`data[0].embedding` in the response is a normalized 768-dimensional vector. The plugin reads the packed weights directly with the quantization configuration in `lowbit.json` and Triton kernels. [Plugin entry point](WorldSeek-Embedding-Mini/worldseek_mini_vllm.py)

**Limitations**: the packed weights need an NVIDIA GPU, CUDA and Triton and cannot be loaded with `AutoModel.from_pretrained` or sentence-transformers; use the bundled vLLM plugin or `worldseek_mini_hf.py`. They reduce GPU memory and storage, but under vLLM their throughput is lower than that of de-quantized bf16 weights, especially for images.

### GGUF · llama.cpp

Use a CUDA build of llama.cpp `b12774` or later. Load the projector as well to process images:

```bash
llama-server -m WorldSeek-Embedding-Mini-GGUF/WorldSeek-Embedding-Mini-mixed34.gguf \
  --mmproj WorldSeek-Embedding-Mini-GGUF/mmproj-WorldSeek-Embedding-Mini-mixed34.gguf \
  --embedding --pooling mean --image-max-tokens 280 \
  -ngl 99 -c 2048 -np 1 --flash-attn off \
  --alias worldseek-embedding-mini --host 127.0.0.1 --port 8080
```

For text, reuse the `curl` command above with port `8080`.

**Limitations**: the GGUF weights are re-quantized, and GQA accuracy is about one point below SafeTensors.

<details>
<summary>Text-to-image search example (Python)</summary>

Replace `photo.jpg` with a local JPEG to get its cosine similarity to the query. Sorting several candidate images by this score in descending order gives text-to-image search.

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


query = embed("task: search result | query: a cat lying on a keyboard")
jpeg = base64.b64encode(Path("photo.jpg").read_bytes()).decode("ascii")
image_part = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + jpeg}}
picture = embed([{"content": [image_part]}])
similarity = sum(a * b for a, b in zip(query, picture)) / (hypot(*query) * hypot(*picture))
print(f"{similarity:.4f}")
```

</details>

### ONNX desktop · CPU / CUDA / DirectML

The desktop version uses ONNX Runtime 1.24 or later. Install the package for your backend (these packages cannot share an environment):

| Backend | Install |
| --- | --- |
| CPU | `python -m pip install -r WorldSeek-Embedding-Mini-ONNX/requirements.txt` |
| NVIDIA CUDA | `python -m pip install onnxruntime-gpu numpy pillow tokenizers` (requires CUDA 12 and cuDNN 9) |
| Windows DirectML (any GPU, including AMD and Intel integrated graphics) | `python -m pip install onnxruntime-directml numpy pillow tokenizers` |

```bash
python WorldSeek-Embedding-Mini-ONNX/embed.py --text 'task: search result | query: a cat on a keyboard' > text.json
python WorldSeek-Embedding-Mini-ONNX/embed.py --image photo.jpg > image.json
python WorldSeek-Embedding-Mini-ONNX/embed.py --provider cuda --text 'task: question answering | query: What color is the cat?' \
  --image photo.jpg > query.json
```

Each command writes a normalized 768-dimensional vector to standard output. `--provider` is `cpu` (default), `cuda` or `dml`. For batch work, call `embed.encode(...)` repeatedly in one Python process to reuse the loaded models.

[embed.py](WorldSeek-Embedding-Mini-ONNX/embed.py) handles tokenization, the token-embedding lookup, image preprocessing and output normalization. Images are fitted into a 960×672 canvas (aspect ratio kept, centered on grey) and encoded as 280 visual tokens. Sequences hold up to 1,024 positions: up to 1,022 text tokens for text alone and up to 740 with one image. The text backbone reads its external weights from `desktop-text-native34.weights`, so the two files must stay in the same directory.

`scripts/` contains the scripts that re-export the desktop ONNX models from the SafeTensors weights and check every quantized layer.

**Limitations**: encoding an image on CPU takes seconds (about 2 s on a 32-core AMD EPYC 9335, about 5 s on a 22-thread Intel processor); use CUDA when an NVIDIA GPU is available. The desktop version pads every image to 960×672, unlike vLLM's image preprocessing, so images with very different aspect ratios are encoded somewhat differently by the two; use one engine for both the index and the queries. DirectML is verified on the Arc integrated GPU of an Intel Core Ultra 9 185H: outputs match CPU, an image takes about 2.9 s and a 128-token text about 0.19 s, about twice as fast as the same machine's CPU for images (about 5.7 s).

### ONNX Android · Qualcomm QNN

> QNN (Qualcomm AI Engine Direct) is Qualcomm's AI inference software stack for running models on the Hexagon NPU of Snapdragon chips; HTP (Hexagon Tensor Processor) is the hardware unit inside it that performs tensor computation. The Android version reaches the HTP through the QNN execution provider (QNN EP) of ONNX Runtime, hence the `-QNN` suffix of its folder.
>

The Android version runs on Snapdragon phones; the phone handles tokenization, image preprocessing, NPU inference and the HTTP interface. Images are encoded at 480×336 as 70 visual tokens, with less detail than the other formats, in a fixed sequence of 128 positions: up to 126 text tokens for text alone and up to 54 with an image. Tested on Redmi K60 Pro and Redmi K50G with ONNX Runtime 1.29.0, QNN EP 2.8.0 and QAIRT 2.52.0.

For the first deployment, push the files from a computer over ADB to an authorized arm64 Snapdragon phone. Replace the last argument with the directory of the Android arm64 ONNX Runtime and QNN libraries for that phone; it can be omitted once the libraries are installed. With several devices connected, set `ANDROID_SERIAL` first.

```bash
sh WorldSeek-Embedding-Mini-ONNX-QNN/android/install-phone.sh /path/to/arm64-v8a
```

Start the service in the background on the phone; ADB can be disconnected once the command returns.

```bash
adb shell 'cd /data/local/tmp/worldseek-mini && ./phone-service.sh start'
```

Loading the models may take a few minutes the first time. Replace `PHONE_IP` with the phone's Wi-Fi address and send requests from the same LAN, or use `127.0.0.1` on the phone itself. The service listens on port 8081 on all interfaces and is meant for trusted networks only.

```bash
curl -fsS http://PHONE_IP:8081/health
curl -fsS http://PHONE_IP:8081/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"input":"task: search result | query: a cat lying on a keyboard"}'
```

`data[0].embedding` in the response is a normalized 768-dimensional vector. For images, pass the Base64 of the JPEG or PNG bytes in the `image_base64` field; for image–text requests provide both `input` and `image_base64`. Replace `start` with `status` or `stop` to check or stop the service; run `start` again after the phone restarts.

<details>
<summary>Runtime libraries, sources and checking on a computer</summary>

Extract the runtime libraries from the `jni/arm64-v8a/` directories of three Android AARs into one directory: `libonnxruntime.so`, `libonnxruntime_providers_qnn.so`, `libQnnHtp.so`, and the Stub and Skel libraries for the phone's Hexagon architecture. [ONNX Runtime 1.29.0](https://repo.maven.apache.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/1.29.0/) · [QNN EP 2.8.0](https://repo.maven.apache.org/maven2/com/qualcomm/qti/onnxruntime-android-qnn/2.8.0/) · [QNN Runtime 2.52.0](https://repo.maven.apache.org/maven2/com/qualcomm/qti/qnn-runtime/2.52.0/) · [QNN execution provider](https://onnxruntime.ai/docs/execution-providers/QNN-ExecutionProvider.html)

The repository includes the compiled arm64 server and QNN worker. [Phone HTTP source](WorldSeek-Embedding-Mini-ONNX-QNN/android/src/phone-server/src/main.rs) · [Phone preprocessing source](WorldSeek-Embedding-Mini-ONNX-QNN/android/src/phone-server/src/input.rs) · [QNN source](WorldSeek-Embedding-Mini-ONNX-QNN/android/src/qnn_embed.cpp) · [HTTP server third-party notices](WorldSeek-Embedding-Mini-ONNX-QNN/android/src/phone-server/THIRD_PARTY_NOTICES.txt) · [QNN worker third-party notices](WorldSeek-Embedding-Mini-ONNX-QNN/android/bin/NOTICE.txt)

To rebuild the worker from source, set `ANDROID_NDK_HOME`, `NDK_HOST_TAG`, `ORT_INCLUDE_DIR` and `QNN_LIB_DIR`, then run:

```bash
"$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/$NDK_HOST_TAG/bin/aarch64-linux-android28-clang++" \
  -std=c++17 -O2 -static-libstdc++ -Wl,-z,max-page-size=16384 -I"$ORT_INCLUDE_DIR" \
  WorldSeek-Embedding-Mini-ONNX-QNN/android/src/qnn_embed.cpp -L"$QNN_LIB_DIR" -lonnxruntime \
  -o WorldSeek-Embedding-Mini-ONNX-QNN/android/bin/qnn_embed
```

[embed.py](WorldSeek-Embedding-Mini-ONNX-QNN/embed.py) in the Android folder runs the same phone models on a computer's CPU to check their output; `--prepare-for-android INPUT.bin` writes an input file for `qnn_embed`.

</details>

---

## Limitations

- **Text classification and bitext mining are weaker**: these two task types score 4 to 5 points below the source; for workloads dominated by them, evaluate on your own data first.
- **Gap to larger models**: image scores remain clearly below multimodal embedders of 2B parameters and more, most of all on question answering.
- **Out-of-distribution tasks**: the MMEB-V2 gain comes mainly from in-distribution tasks; out-of-distribution tasks are on par with the source, without a clear gain.
- **Visual-token budget**: lowering the budget from 280 to 140 visual tokens per image costs about 2 points on MMEB-V2 (60.8 → 58.7).

See the corresponding section of [Quick Start](#quick-start) for the limitations of each format.

---

## Training

Training starts from the bf16 weights of EmbeddingGemma 2 and runs entirely in the final mixed 3/4-bit format: the source is first moved onto the quantized format, then distilled in stages from Qwen3-VL-Embedding-8B and WeMM-Embedding-9B, and the weights of two stages are finally averaged and quantized. The technical report describes the full pipeline and its ablations.

---

## Acknowledgements

WorldSeek-Embedding-Mini is built on [Google EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) and distilled from [Qwen3-VL-Embedding-8B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-8B) and [WeMM-Embedding-9B](https://huggingface.co/tencent/WeMM-Embedding-9B). We thank Google, the Qwen team and Tencent for releasing these models. This model is not affiliated with or endorsed by these organizations.

---

## Citation

If you use this model in research or a project, please cite this release together with the upstream models above:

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

## License

The model weights are released under the Apache License 2.0. Use and deployment are also subject to the upstream Gemma usage policy. [License](LICENSE) · [Upstream attribution](NOTICE) · [Gemma usage policy](https://ai.google.dev/gemma/prohibited_use_policy)
