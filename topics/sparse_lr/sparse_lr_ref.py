"""多域稀疏逻辑回归的参考实现。手写时不要看；写完后用 `uv run drill diff sparse_lr --ref` 对照。"""

import torch
import torch.nn as nn


class SparseLR(nn.Module):
    def __init__(self, field_dims):
        super().__init__()
        field_dims = list(field_dims)
        self.w0 = nn.Parameter(torch.zeros(1))
        # 所有特征域共用一张单列 Embedding 表，等价于与极稀疏的多域 one-hot 向量做内积，但无需构造 one-hot
        self.linear = nn.Embedding(sum(field_dims), 1)
        # nn.Embedding 默认是 N(0, 1)，F 个域相加方差为 F；一阶线性模型初始化为 0 可保证初始 logit = 0
        nn.init.zeros_(self.linear.weight)
        # 各域在合并表中的起始偏移：[0, V_0, V_0 + V_1, ...]。
        # 必须用 register_buffer：普通属性不会随 model.to(device) 迁移设备，nn.Parameter 则会被优化器更新
        offsets = torch.tensor([0, *field_dims[:-1]], dtype=torch.long).cumsum(dim=0)
        self.register_buffer("offsets", offsets)

    def forward(self, x):  # [B, F]
        # squeeze(-1) 只去掉最后一维；写成无参的 squeeze() 在 B=1 时会把 batch 维也挤掉
        return self.linear(x + self.offsets).squeeze(-1).sum(dim=1) + self.w0  # [B]
