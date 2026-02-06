# file: scripts/prepare_data.py
import os
import numpy as np
import tiktoken

# 1. 你的数据路径
input_path = "data/TinyStoriesV2-GPT4-train.txt"
output_path = "data/train.bin"

if not os.path.exists(input_path):
    print(f"Error: 找不到 {input_path}，请确认文件位置！")
    exit()

print(f"正在读取 {input_path} ...")
with open(input_path, "r", encoding="utf-8") as f:
    data = f.read()

# 2. 使用 GPT-2 Tokenizer 编码
print("正在 Tokenizing (这可能需要几秒钟)...")
enc = tiktoken.get_encoding("gpt2")
tokens = enc.encode(data, allowed_special={"<|endoftext|>"})

# 3. 转存为 uint16 的 Numpy 数组
print(f"正在保存到 {output_path} ...")
tokens_np = np.array(tokens, dtype=np.uint16)
tokens_np.tofile(output_path)
print(f"完成！总 Token 数: {len(tokens_np)}")