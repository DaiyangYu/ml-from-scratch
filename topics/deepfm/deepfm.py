"""DeepFM。要求见同目录下的 README.md。"""

import torch
import torch.nn as nn


class DeepFM(nn.Module):
    def __init__(self, field_dims, dim=16, hidden=64):
        super().__init__()
        field_dims = list(field_dims)
        self.w0 = nn.Parameter(torch.zeros(1))
        vocab_size = sum(field_dims)
        self.linear = nn.Embedding(vocab_size,1)
        self.emb = nn.Embedding(vocab_size,dim)
        self.dnn = nn.Sequential(
            nn.Linear(len(field_dims)*dim,hidden),
            nn.ReLU(),
            nn.Linear(hidden,1)
        )
        nn.init.zeros_(self.linear.weight)
        nn.init.normal_(self.emb.weight, std=0.01)
        offsets = torch.cumsum(
            torch.tensor([0]+field_dims[:-1],dtype=torch.long),dim=0
        )
        self.register_buffer("offsets",offsets)
    def forward(self, feat_ids):  # [B, F] -> [B]
        x = self.offsets + feat_ids  # [B,F]
        linear_part = self.linear(x).sum(dim=1).squeeze(dim=-1)  # [B,]
        v = self.emb(x)  # [B,F,dim]
        square_of_sum = v.sum(dim=1).pow(2)  # [B,dim]
        sum_of_square = v.pow(2).sum(dim=1)  # [B,dim]
        cross = 0.5*(square_of_sum-sum_of_square).sum(dim=1)
        dnn_out = self.dnn(v.flatten(1)).squeeze(-1)
        return self.w0+linear_part+cross+dnn_out
 
