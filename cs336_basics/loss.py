import torch
from torch import Tensor

def cross_entropy(logits: Tensor, targets: Tensor) -> Tensor:
    c = logits.max(dim=-1, keepdim=True).values
    shifted_logits = logits - c
    sum_exp = torch.exp(shifted_logits).sum(dim=-1)
    log_sum_exp = torch.log(sum_exp) + c.squeeze(-1)
    target_logits = logits.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    loss = log_sum_exp - target_logits
    return loss.mean()