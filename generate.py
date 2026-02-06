import torch
import torch.nn.functional as F
import tiktoken
import os
import argparse

# ==============================================================================
# 🧩 模块导入
# ==============================================================================
from cs336_basics.transformer import TransformerLM

# ==============================================================================
# ⚙️ 配置参数 (必须严格匹配 train.py)
# ==============================================================================
# 这里的参数必须和 train.py 里一模一样，否则加载权重时会报错形状不匹配
vocab_size = 50257       
d_model = 512
d_ff = 1344
num_layers = 4
num_heads = 16
context_length = 256
rope_theta = 10000.0

# 这里的 dropout 在生成时通常设为 0，因为我们需要确定性的结果（或者由 temperature 控制）
attn_pdrop = 0.0
resid_pdrop = 0.0

# 设备配置
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# 模型路径
MODEL_PATH = os.path.join("out", "final_model.pt") 
# 如果你想加载验证集效果最好的模型，可以用这个：
# MODEL_PATH = os.path.join("out", "ckpt_best.pt")

def load_trained_model():
    print(f"Loading model architecture...")
    
    # 1. 初始化模型架构 (空的壳子)
    model = TransformerLM(
        vocab_size=vocab_size,
        context_length=context_length,
        d_model=d_model,
        num_layers=num_layers,
        num_heads=num_heads,
        d_ff=d_ff,
        attn_pdrop=attn_pdrop,
        resid_pdrop=resid_pdrop,
        rope_theta=rope_theta,
    ).to(device)

    # 2. 加载训练好的权重
    if not os.path.exists(MODEL_PATH):
        print(f"❌ 错误: 找不到模型文件 {MODEL_PATH}")
        print("请先运行 train.py 完成训练。")
        exit()

    print(f"Loading weights from {MODEL_PATH}...")
    try:
        checkpoint = torch.load(MODEL_PATH, map_location=device)
        
        # 兼容性处理：检查是直接保存的 state_dict 还是包含 optimizer 等信息的 dict
        if isinstance(checkpoint, dict) and 'model' in checkpoint:
            # 你的 save_checkpoint 通常保存的是 {'model': ..., 'optimizer': ...}
            state_dict = checkpoint['model']
        elif isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint

        # 加载权重，strict=False 可以容忍一些不匹配（比如 dropout mask 的差异）
        # 但如果核心参数不对，这里还是会报错
        model.load_state_dict(state_dict, strict=True)
        print("✅ 模型加载成功！")
        
    except Exception as e:
        print(f"❌ 加载出错: {e}")
        print("💡 提示: 请检查 generate.py 中的 d_model 等参数是否与 train.py 完全一致。")
        exit()
        
    model.eval() # 🚨 关键：切换到评估模式，关闭 Dropout
    return model

def generate(model, prompt, max_new_tokens=200, temperature=0.8, top_k=40):
    """
    文本生成核心函数
    """
    # 使用 GPT-2 的分词器 (和你训练时用的 vocab_size 50257 匹配)
    try:
        enc = tiktoken.get_encoding("gpt2")
    except:
        print("⚠️ 警告: 无法加载 tiktoken gpt2，请确保已安装 tiktoken")
        return

    # 编码 Prompt
    input_ids = enc.encode(prompt)
    input_tensor = torch.tensor(input_ids, dtype=torch.long, device=device).unsqueeze(0)

    print(f"\n📝 Prompt: {prompt}")
    print(f"🌡️ Params: Temp={temperature}, Top-K={top_k}")
    print("-" * 50)
    print(prompt, end="", flush=True) # 先打印开头

    generated_tokens = []

    for _ in range(max_new_tokens):
        # 1. 截断 context，防止超过模型最大长度 (256)
        cond = input_tensor[:, -context_length:]

        # 2. 模型前向传播
        with torch.no_grad():
            logits = model(cond)
        
        # 3. 取最后一个 token 的预测结果
        logits = logits[:, -1, :] 

        # --- 采样策略 ---
        
        # Temperature (温度调节)
        # 温度越高(>1.0)越混乱，温度越低(<1.0)越保守
        logits = logits / temperature

        # Top-K 截断
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float('Inf')

        # 转概率分布
        probs = F.softmax(logits, dim=-1)

        # 随机采样
        next_token = torch.multinomial(probs, num_samples=1)
        
        # --- 结束 ---

        # 这里的 50256 是 GPT-2 的 <|endoftext|>，如果是 TinyStories 可能不需要
        if next_token.item() == 50256:
            break

        input_tensor = torch.cat((input_tensor, next_token), dim=1)
        generated_tokens.append(next_token.item())
        
        # 实时流式打印
        try:
            token_str = enc.decode([next_token.item()])
            print(token_str, end="", flush=True)
        except:
            pass

    print("\n" + "="*50)
    return enc.decode(generated_tokens)

if __name__ == "__main__":
    # 1. 加载模型
    model = load_trained_model()
    
    # 2. 定义开头 (Prompt)
    # TinyStories 数据集通常是关于小孩子的故事，用这样的开头效果最好
    prompt_text = "Once upon a time, there was a little girl named Sue."
    
    # 3. 开始生成
    # 可以尝试调整 temperature: 
    # 0.5 (更连贯但重复), 0.8 (正常), 1.0 (更有创造力但可能胡言乱语)
    generate(model, prompt=prompt_text, max_new_tokens=200, temperature=0.8, top_k=50)