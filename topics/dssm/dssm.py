"""DSSM 双塔。要求见同目录下的 README.md。"""

import torch
import torch.nn as nn
import torch.nn.functional as F

def make_tower(in_dim,hidden,out_dim):
    return nn.Sequential(
        nn.Linear(in_dim,hidden),
        nn.ReLU(),
        nn.Linear(hidden,out_dim)
    )

class DSSM(nn.Module):
    def __init__(self, user_dim, item_dim, out_dim=64, hidden=128):
        super().__init__()
        self.user_tower = make_tower(user_dim,hidden,out_dim)
        self.item_tower = make_tower(item_dim,hidden,out_dim)

    def encode_user(self, user_feats):  # [B, user_dim] -> [B, out_dim]
        return F.normalize(self.user_tower(user_feats),dim=-1)  

    def encode_item(self, item_feats):  # [B, item_dim] -> [B, out_dim]
        return F.normalize(self.item_tower(item_feats),dim=-1)

    def forward(self, user_feats, item_feats):  # -> [B]
        return (self.encode_user(user_feats) * self.encode_item(item_feats)).sum(dim=-1)  # [B, ]
