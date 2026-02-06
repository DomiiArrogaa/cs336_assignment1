import torch
import torch.nn as nn
from typing import Optional
from jaxtyping import Float, Int
from torch import Tensor

class Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.xavier_normal_(self.weight)

    def forward(self, x: Float[Tensor, "... d_in"]) -> Float[Tensor, "... d_out"]:
        return x @ self.weight.T

class Embedding(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim))
        nn.init.normal_(self.weight)

    def forward(self, x: Int[Tensor, "..."]) -> Float[Tensor, "... d_model"]:
        return self.weight[x]

class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: Tensor) -> Tensor:
        x_fp32 = x.float()
        squared_mean = x_fp32.pow(2).mean(dim=-1, keepdim=True)
        normed = x_fp32 * torch.rsqrt(squared_mean + self.eps)
        return normed.to(x.dtype) * self.weight

class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w1 = Linear(d_model, d_ff)
        self.w2 = Linear(d_ff, d_model)
        self.w3 = Linear(d_model, d_ff)

    def forward(self, x: Tensor) -> Tensor:
        gate = self.w1(x)
        gate_activation = gate * torch.sigmoid(gate)
        value = self.w3(x)
        inner = gate_activation * value
        return self.w2(inner)

class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int = 2048):
        super().__init__()
        self.d_k = d_k
        self.theta = theta
        
        freqs = 1.0 / (theta ** (torch.arange(0, d_k, 2).float() / d_k))
        t = torch.arange(max_seq_len).float()
        freqs_m = torch.outer(t, freqs)
        
        self.register_buffer("cos_cached", freqs_m.cos())
        self.register_buffer("sin_cached", freqs_m.sin())

    def forward(self, x: Tensor, token_positions: Tensor) -> Tensor:
        cos = self.cos_cached[token_positions]
        sin = self.sin_cached[token_positions]
        
        if x.ndim == 4:
            cos = cos.unsqueeze(1)
            sin = sin.unsqueeze(1)
            
        x_reshaped = x.view(*x.shape[:-1], -1, 2)
        x1 = x_reshaped[..., 0]
        x2 = x_reshaped[..., 1]
        
        out_x1 = x1 * cos - x2 * sin
        out_x2 = x1 * sin + x2 * cos
        
        out = torch.stack([out_x1, out_x2], dim=-1).flatten(-2)
        return out

def softmax(x: Tensor, dim: int) -> Tensor:
    max_val = x.max(dim=dim, keepdim=True).values
    x_safe = x - max_val
    exp_x = x_safe.exp()
    sum_exp = exp_x.sum(dim=dim, keepdim=True)
    return exp_x / sum_exp

def scaled_dot_product_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    mask: Optional[Tensor] = None
) -> Tensor:
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1)
    scores = scores / (d_k ** 0.5)
    
    if mask is not None:
        min_val = torch.finfo(scores.dtype).min
        scores = scores.masked_fill(~mask.bool(), min_val)
        
    attn_weights = softmax(scores, dim=-1)
    return attn_weights @ v

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, attn_pdrop: float = 0.0, rope: Optional[RotaryPositionalEmbedding] = None):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        
        self.q_proj = Linear(d_model, d_model)
        self.k_proj = Linear(d_model, d_model)
        self.v_proj = Linear(d_model, d_model)
        self.output_proj = Linear(d_model, d_model)
        
        self.attn_pdrop = attn_pdrop
        self.rope = rope

    def forward(self, x: Tensor, token_positions: Optional[Tensor] = None) -> Tensor:
        B, T, C = x.shape
        
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        
        q = q.view(B, T, self.num_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.d_head).transpose(1, 2)
        
        if self.rope is not None and token_positions is not None:
            q = self.rope(q, token_positions)
            k = self.rope(k, token_positions)
        
        mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
        attn_out = scaled_dot_product_attention(q, k, v, mask=mask)
        
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, C)
        return self.output_proj(attn_out)

class TransformerBlock(nn.Module):
    def __init__(
        self, 
        d_model: int, 
        num_heads: int, 
        d_ff: int, 
        attn_pdrop: float, 
        resid_pdrop: float, 
        rope: RotaryPositionalEmbedding
    ):
        super().__init__()
        self.ln1 = RMSNorm(d_model, eps=1e-5)
        self.attn = MultiHeadAttention(d_model, num_heads, attn_pdrop, rope=rope)
        self.ln2 = RMSNorm(d_model, eps=1e-5)
        self.ffn = FeedForward(d_model, d_ff)

    def forward(self, x: Tensor, token_positions: Optional[Tensor] = None) -> Tensor:
        resid = x
        x = self.ln1(x)
        x = self.attn(x, token_positions)
        x = resid + x
        
        resid = x
        x = self.ln2(x)
        x = self.ffn(x)
        x = resid + x
        
        return x

class TransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        attn_pdrop: float,
        resid_pdrop: float,
        rope_theta: float,
    ):
        super().__init__()
        self.token_embeddings = Embedding(vocab_size, d_model)
        
        d_head = d_model // num_heads
        self.rope = RotaryPositionalEmbedding(rope_theta, d_head, context_length)
        
        self.layers = nn.ModuleList([
            TransformerBlock(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                attn_pdrop=attn_pdrop,
                resid_pdrop=resid_pdrop,
                rope=self.rope
            )
            for _ in range(num_layers)
        ])
        
        self.ln_final = RMSNorm(d_model, eps=1e-5)
        self.lm_head = Linear(d_model, vocab_size)

    def forward(self, indices: Tensor) -> Tensor:
        B, T = indices.shape
        x = self.token_embeddings(indices)
        positions = torch.arange(T, device=indices.device).unsqueeze(0).expand(B, -1)
        
        for layer in self.layers:
            x = layer(x, positions)
            
        x = self.ln_final(x)
        logits = self.lm_head(x)
        
        return logits