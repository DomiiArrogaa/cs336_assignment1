import os
import time
import math
import numpy as np
import torch

# ==============================================================================
# 🧩 模块导入
# ==============================================================================
from cs336_basics.transformer import TransformerLM
from cs336_basics.optimizer import AdamW, get_lr_cosine_schedule, gradient_clipping
from cs336_basics.loss import cross_entropy
from cs336_basics.data import get_batch
from cs336_basics.utils import save_checkpoint

# ==============================================================================
# ⚙️ 1. 配置参数
# ==============================================================================
# I/O 配置
out_dir = 'out'  # 👈 已修改为 out
os.makedirs(out_dir, exist_ok=True)

# -------------------------------------------------------------------------
# 🚨 关键参数：词表大小
# -------------------------------------------------------------------------
# 如果你之前是用 Problem 7.2 的要求生成的 tokenizer，这里是 10000
# 如果报错 "index out of range"，请尝试改为 50257 (GPT-2 标准大小)
vocab_size = 50257

# 模型参数 (TinyStories 推荐配置)
d_model = 512
d_ff = 1344
num_layers = 4
num_heads = 16
context_length = 256
rope_theta = 10000.0
attn_pdrop = 0.1
resid_pdrop = 0.1

# 优化器参数
learning_rate = 3e-4
min_lr = learning_rate * 0.01
weight_decay = 1e-2
grad_clip_norm = 1.0
betas = (0.9, 0.999)

# 训练参数
batch_size = 16
max_iters = 5000       
warmup_iters = int(0.05 * max_iters) 

# Logging
log_interval = 10
eval_interval = 200    
eval_iters = 20        

# System
device = 'cuda' if torch.cuda.is_available() else 'cpu'
compile_model = False 

torch.manual_seed(1337)

# ==============================================================================
# 📥 2. 数据加载 (适配 .bin 文件)
# ==============================================================================
# 指向你的 bin 文件路径
train_path = os.path.join("data", "train.bin")
val_path = os.path.join("data", "val.bin")

def load_dataset(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"❌ 错误：找不到文件 {path}，请检查路径或运行数据预处理脚本。")
    
    # 使用 memmap 模式，无需把整个文件读入内存
    return np.memmap(path, dtype=np.uint16, mode='r')

print(f"Loading training data from {train_path}...")
train_data = load_dataset(train_path)

print(f"Loading validation data from {val_path}...")
val_data = load_dataset(val_path)

# ==============================================================================
# 🧠 3. 模型初始化
# ==============================================================================
print("Initializing model...")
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
)
model.to(device)

if compile_model:
    print("Compiling model...")
    model = torch.compile(model)

print(f"Number of parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

# ==============================================================================
# 🔧 4. 优化器
# ==============================================================================
optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay, betas=betas)

# ==============================================================================
# 📊 5. 辅助评估函数
# ==============================================================================
@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split, data_source in [('train', train_data), ('val', val_data)]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(data_source, batch_size, context_length, device)
            logits = model(X)
            loss = cross_entropy(logits.view(-1, vocab_size), Y.view(-1))
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

# ==============================================================================
# 🔄 6. 训练循环
# ==============================================================================
print(f"🚀 Starting training for {max_iters} steps on {device}...")
global_start_time = time.time()
best_val_loss = float('inf')

for iter_num in range(1, max_iters + 1):

    # A. LR Schedule
    lr = get_lr_cosine_schedule(iter_num, learning_rate, min_lr, warmup_iters, max_iters)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    # B. Forward & Backward
    X, Y = get_batch(train_data, batch_size, context_length, device)
    logits = model(X)
    loss = cross_entropy(logits.view(-1, vocab_size), Y.view(-1))

    loss.backward()
    gradient_clipping(model.parameters(), grad_clip_norm)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    # C. Logging
    if iter_num % log_interval == 0:
        dt = time.time() - global_start_time
        print(f"step {iter_num}: loss {loss.item():.4f}, lr {lr:.2e}, time {dt:.2f}s")

    # D. Evaluation & Checkpoint
    if iter_num % eval_interval == 0 or iter_num == max_iters:
        print(f"Running evaluation at step {iter_num}...")
        losses = estimate_loss()
        print(f"--> step {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

        if losses['val'] < best_val_loss:
            best_val_loss = losses['val']
            # 保存效果最好的模型
            save_checkpoint(model, optimizer, iter_num, os.path.join(out_dir, 'ckpt_best.pt'))
            print(f"✅ Saved best model to {out_dir}/ckpt_best.pt")

# 保存最终模型
save_checkpoint(model, optimizer, max_iters, os.path.join(out_dir, 'final_model.pt'))
print(f"🎉 Training finished! Best Val Loss: {best_val_loss:.4f}")