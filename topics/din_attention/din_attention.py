"""DIN Attention：局部激活单元。要求见同目录下的 README.md。"""

import torch
import torch.nn as nn


class DINAttention(nn.Module):
    def __init__(self, dim, hidden=32):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(4*dim,hidden),
            nn.PReLU(),
            nn.Linear(hidden,1)
        )

    def forward(self, target, history, mask=None):  # [B, dim], [B, L, dim], [B, L] -> [B, dim]
        B,L,dim = history.shape
        target = target.unsqueeze(1).expand(B,L,dim)
        X = torch.concat([target,history,target-history,target*history],dim=-1)  # [B,L,4*dim]
        interests = self.mlp(X).squeeze(-1)  # [B,L]
        if mask is not None:
            interests = interests.masked_fill(mask == 0,0.0)
        return (interests.unsqueeze(-1)*history).sum(dim=1)

