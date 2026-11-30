"""Wide & Deep 的参考实现。手写时不要看；写完后用 `uv run drill diff wide_deep --ref` 对照。"""

import torch
import torch.nn as nn


def make_offsets(field_dims):
    return torch.tensor([0, *field_dims[:-1]], dtype=torch.long).cumsum(dim=0)


class WideAndDeep(nn.Module):
    def __init__(self, wide_field_dims, deep_field_dims, dense_dim=0, emb_dim=16, hidden=64):
        super().__init__()
        wide_field_dims = list(wide_field_dims)
        deep_field_dims = list(deep_field_dims)
        self.w0 = nn.Parameter(torch.zeros(1))

        # Wide 侧：稀疏离散及人工交叉特征查单列表（等价于多域稀疏逻辑回归），负责记忆
        self.wide_linear = nn.Embedding(sum(wide_field_dims), 1)
        nn.init.zeros_(self.wide_linear.weight)
        self.register_buffer("wide_offsets", make_offsets(wide_field_dims))

        # Deep 侧：细粒度离散特征 Embedding + 连续数值特征拼接后进 MLP，负责泛化
        self.emb = nn.Embedding(sum(deep_field_dims), emb_dim)
        nn.init.normal_(self.emb.weight, std=0.01)
        self.register_buffer("deep_offsets", make_offsets(deep_field_dims))

        # 第一层输入维度 = Deep 特征域个数 × emb_dim + 连续特征维度（不要误用词表总大小）
        deep_in_dim = len(deep_field_dims) * emb_dim + dense_dim
        self.deep = nn.Sequential(
            nn.Linear(deep_in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, wide_ids, deep_ids, dense_x=None):
        wide_out = self.wide_linear(wide_ids + self.wide_offsets).squeeze(-1).sum(dim=1)  # [B]
        deep_in = self.emb(deep_ids + self.deep_offsets).flatten(1)  # [B, F_deep * emb_dim]
        if dense_x is not None:
            # 原论文：连续特征拼进 Deep 侧，而不是放进 Wide 侧
            deep_in = torch.cat([deep_in, dense_x.float()], dim=1)
        deep_out = self.deep(deep_in).squeeze(-1)  # [B]
        # 两部分的 logit 相加，sigmoid 留给外层的 BCEWithLogitsLoss
        return self.w0 + wide_out + deep_out
