# GPT-From-Scratch (PyTorch Implementation)

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)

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

推荐使用 `uv` 或 `pip` 安装项目为可编辑模式：

```bash
# 克隆仓库
git clone https://github.com/DomiiArrogaa/cs336-assignment1.git
cd cs336-assignment1

# 安装依赖
pip install -e .
# 或者使用 uv
uv sync
```

### 2. 准备数据

本项目默认使用 **TinyStories** 数据集进行演示。

1.  下载数据集（需要手动下载 `TinyStoriesV2-GPT4-train.txt` 和 `valid.txt`）。
2.  将 `.txt` 文件放入 `data/` 目录。
3.  运行预处理脚本将文本转换为二进制 token 文件：

```bash
python scripts/prepare_data.py
```

运行后，`data/` 目录下应生成 `train.bin` 和 `val.bin`。

### 3. 训练模型

直接运行根目录下的训练脚本。你可以修改 `train.py` 中的 `TransformerLM` 配置参数（如 `d_model`, `n_layers`）来适配你的硬件。

```bash
python train.py
```

训练过程中，Loss 日志将打印在终端，模型权重会自动保存在 `out/` 目录下。

### 4. 文本生成

训练完成后（或加载预训练权重），使用生成脚本体验模型的创作能力：

```bash
python generate.py
```

## 📊 实验结果

示例生成结果 (TinyStories):
> Once upon a time, there was a little girl named Sue. Sue loved to play with her toy. She would run, jump, and jump. One day, it started to rain. Sue tried to balance, but she could not do it. Then, a big wind came and blew her toy away. Sue was very sad. She did not know what to do. She wanted to go to the rain to make her even more fun. Sue tried to jump in the rain, but she forgot to be careful.She got stuck in a tree, and her toy weapon started to fa11. She fell down, and her toy fell into the rain. Sue was very sad and cried. Her mom came into their room and saw what happened. Sue's mom gave her a hug and told her that she was sick and might hurt. Sue felt bad for not sharing her toy. From that day on,Sue had a fun friend who helped others and always tried to help them find things.

## 📚 致谢

本项目是 Stanford CS336 课程作业的独立实现版本。感谢课程提供的指导框架。