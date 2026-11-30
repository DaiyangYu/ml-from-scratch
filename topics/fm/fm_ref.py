"""FM 的参考实现。手写时不要看；写完后用 `uv run drill diff fm --ref` 对照。"""

import torch
import torch.nn as nn


class FM(nn.Module):
    def __init__(self, field_dims, dim=16):
        super().__init__()
        field_dims = list(field_dims)
        num_features = sum(field_dims)
        self.w0 = nn.Parameter(torch.zeros(1))
        self.linear = nn.Embedding(num_features, 1)  # 一阶权重 w_i
        self.emb = nn.Embedding(num_features, dim)   # 隐向量 v_i
        # nn.Embedding 默认 N(0, 1)：多域交叉方差为 C(F, 2)·dim·σ^4，F=47、dim=16 时 std ≈ 131.5！
        # 一阶权重可置 0；二阶隐向量必须用小方差随机初始化（不能置 0，否则 ∂<v_i,v_j>/∂v_i = v_j = 0 无法更新）
        nn.init.zeros_(self.linear.weight)
        nn.init.normal_(self.emb.weight, std=0.01)
        offsets = torch.tensor([0, *field_dims[:-1]], dtype=torch.long).cumsum(dim=0)
        self.register_buffer("offsets", offsets)

    def forward(self, feat_ids, feat_vals=None):  # [B, F], [B, F] | None -> [B]
        idx = feat_ids + self.offsets
        w = self.linear(idx).squeeze(-1)  # [B, F]
        v = self.emb(idx)                 # [B, F, dim]
        if feat_vals is not None:
            vals = feat_vals.float()
            w = w * vals
            # 把特征值 x_i 先乘进隐向量得到 u_i = v_i * x_i，后续平方和化简公式与 x_i=1 时完全一致
            v = v * vals.unsqueeze(-1)
        linear_part = w.sum(dim=1)        # [B]
        # Σ_{i<j} <u_i, u_j> = 0.5 * ((Σ u_i)² − Σ u_i²)，在每个隐维度上分别成立，最后对隐维度求和
        square_of_sum = v.sum(dim=1).pow(2)    # [B, dim] 先求和再平方
        sum_of_square = v.pow(2).sum(dim=1)    # [B, dim] 先平方再求和
        cross = 0.5 * (square_of_sum - sum_of_square).sum(dim=1)  # [B]
        return self.w0 + linear_part + cross
