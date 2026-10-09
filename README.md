# GPT-From-Scratch (PyTorch Implementation)

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)

这是一个基于 **Stanford CS336 (Spring 2025)** Assignment 1 完成的 GPT 语言模型从零实现项目。

本项目不依赖 HuggingFace `transformers` 库中的模型代码，而是完全使用 PyTorch 原生算子手写实现了现代 LLM（如 LLaMA 架构）的核心组件。项目包含完整的 BPE 分词器、Transformer 模型架构、预训练循环以及文本生成脚本。

**Disclaimer:** This repository is a personal implementation of the CS336 assignment. The project structure and tests are Copyright Stanford University. The implementation details are my own work. Please adhere to the Honor Code if you are a current student.

## 📋 核心特性 (Key Features)

### 🛠️ 从零实现的核心组件 (Hand-crafted Components)
*   **Transformer Decoder**: 现代 GPT 风格的解码器架构。
*   **RoPE (Rotary Positional Embedding)**: 实现旋转位置编码，提升长序列外推能力。
*   **RMSNorm**: 使用根均方层归一化替代传统的 LayerNorm。
*   **SwiGLU**: 采用 SiLU 激活函数的门控线性单元前馈网络。
*   **BPE Tokenizer**: 手写字节级对编码分词器（Byte-Level BPE），支持训练、编码与解码。
*   **Efficient Attention**: 实现带 Causal Mask 的多头自注意力机制。

### ⚙️ 优化与训练 (Optimization & Training)
*   **Optimizer**: 手写实现 **AdamW** 优化器（解耦权重衰减）。
*   **Scheduler**: 带线性预热（Warmup）的 **Cosine** 学习率调度策略。
*   **Stability**: 实现数值稳定的交叉熵损失函数（Cross Entropy Loss）与梯度裁剪（Gradient Clipping）。
*   **Checkpointing**: 支持模型与优化器状态的保存与断点续训。

### 🎯 文本生成 (Inference)
*   支持 **Temperature Sampling**（温度采样）控制生成多样性。
*   支持 **Top-k / Top-p (Nucleus) Sampling**。
*   KV Cache (基础支持)。


## 🚀 快速开始 (Quick Start)

### 1. 安装依赖

项目要求 **Python 3.11+**，具体依赖版本以 `pyproject.toml` 和 `uv.lock` 为准。以下命令使用 Bash，适用于 Linux、macOS 或 Windows WSL；除克隆命令外，均在仓库根目录执行。

```bash
# 克隆仓库（仓库名使用下划线）
git clone https://github.com/DomiiArrogaa/cs336_assignment1.git
cd cs336_assignment1
```

安装依赖时选择以下一种方式即可。

**方式 A：使用 uv**（需预先安装 uv）：

```bash
uv sync --python 3.11
```

后续示例使用 `uv run python`，确保脚本运行在项目环境中。

**方式 B：使用 pip**（需预先安装 Python 3.11）：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

采用 pip 方式时，保持虚拟环境激活，并将后续命令中的 `uv run python` 替换为 `python`。

### 2. 准备训练集与验证集

本节使用 **TinyStoriesV2-GPT4** 数据。请从 [TinyStories 数据集仓库](https://huggingface.co/datasets/roneneldan/TinyStories/tree/main) 下载 `TinyStoriesV2-GPT4-train.txt` 和 `TinyStoriesV2-GPT4-valid.txt`，创建 `data/` 目录后将两个文件放入其中：

```bash
mkdir -p data
```

```text
data/
├── TinyStoriesV2-GPT4-train.txt
└── TinyStoriesV2-GPT4-valid.txt
```

**注意：当前演示链路使用 tiktoken 的 GPT-2 分词器，而不是项目中手写的 BPE 分词器。** 训练、验证和生成必须使用同一套分词规则；当前 `train.py` 和 `generate.py` 的 `vocab_size` 均为 `50257`。

先生成训练数据：

```bash
uv run python scripts/prepare_data.py
```

当前 `scripts/prepare_data.py` **只生成 `data/train.bin`，不会生成验证集文件**。还需使用相同分词器将独立的验证集转换为 `data/val.bin`：

```bash
uv run python - <<'PY'
from pathlib import Path
import numpy as np
import tiktoken

source = Path("data/TinyStoriesV2-GPT4-valid.txt")
if not source.is_file():
    raise FileNotFoundError(f"找不到验证集文件：{source}")

enc = tiktoken.get_encoding("gpt2")
tokens = enc.encode(source.read_text(encoding="utf-8"), allowed_special={"<|endoftext|>"})
if not tokens:
    raise ValueError("验证集为空，请检查下载的文件。")
np.asarray(tokens, dtype=np.uint16).tofile("data/val.bin")
print(f"已生成 data/val.bin，共 {len(tokens)} 个 token")
PY
```

完成后应同时存在 `data/train.bin` 和 `data/val.bin`，两者均为 `uint16` 格式。两份数据各自的 token 数应大于训练配置中的 `context_length`。不要将 `train.bin` 复制成 `val.bin`，否则验证数据会与训练数据重合。当前训练集预处理脚本会一次性读取并编码完整文本，处理全量数据前请留意内存占用。

### 3. 训练模型

```bash
uv run python train.py
```

训练配置位于 `train.py` 顶部，可调整 `batch_size`、`max_iters`、`d_model`、`num_layers` 等参数以适配硬件。脚本在 CUDA 可用时使用 GPU，否则使用 CPU；模型配置调整后，生成脚本中的对应配置也需要同步修改。

训练过程中会在终端输出 Loss，并保存以下检查点：

- `out/ckpt_best.pt`：验证损失最优的检查点。
- `out/final_model.pt`：训练结束时的检查点。

根目录 `train.py` 当前每次从头训练，不会自动加载已有检查点继续训练。

### 4. 文本生成

完成训练并生成检查点后运行：

```bash
uv run python generate.py
```

`generate.py` 默认读取 `out/final_model.pt`。使用最优检查点时，将脚本中的 `MODEL_PATH` 改为 `os.path.join("out", "ckpt_best.pt")`。

生成脚本的 `vocab_size`、`d_model`、`d_ff`、`num_layers`、`num_heads`、`context_length` 和 `rope_theta` 应与训练设置一致。提示词在 `prompt_text` 中修改，生成长度、温度和 Top-k 在脚本末尾的 `generate(...)` 调用中调整；当前根目录脚本没有实现这些选项的命令行参数解析，也未使用 KV Cache。

## 📊 实验结果

示例生成结果 (TinyStories):
> Once upon a time, there was a little girl named Sue. Sue loved to play with her toy. She would run, jump, and jump. One day, it started to rain. Sue tried to balance, but she could not do it. Then, a big wind came and blew her toy away. Sue was very sad. She did not know what to do. She wanted to go to the rain to make her even more fun. Sue tried to jump in the rain, but she forgot to be careful.She got stuck in a tree, and her toy weapon started to fa11. She fell down, and her toy fell into the rain. Sue was very sad and cried. Her mom came into their room and saw what happened. Sue's mom gave her a hug and told her that she was sick and might hurt. Sue felt bad for not sharing her toy. From that day on,Sue had a fun friend who helped others and always tried to help them find things.

## 📚 致谢

本项目是 Stanford CS336 课程作业的独立实现版本。感谢课程提供的指导框架。
