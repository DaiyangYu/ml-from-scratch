"""DeepFM 的参考实现。手写时不要看；写完后用 `uv run drill diff deepfm --ref` 对照。"""

import torch
import torch.nn as nn


class DeepFM(nn.Module):
    def __init__(self, field_dims, dim=16, hidden=64):
        super().__init__()
        field_dims = list(field_dims)
        num_features = sum(field_dims)
        n_fields = len(field_dims)

        self.w0 = nn.Parameter(torch.zeros(1))
        self.linear = nn.Embedding(num_features, 1)  # 一阶权重 w_i
        # FM 分支和 DNN 分支共用这一张表，这是 DeepFM 相对 Wide & Deep 的核心改进；不要给两个分支各建一张
        self.emb = nn.Embedding(num_features, dim)
        nn.init.zeros_(self.linear.weight)
        nn.init.normal_(self.emb.weight, std=0.01)  # 避免默认 N(0, 1) 导致多域二阶交叉项初始 logit 爆炸

        self.dnn = nn.Sequential(
            nn.Linear(n_fields * dim, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        offsets = torch.tensor([0, *field_dims[:-1]], dtype=torch.long).cumsum(dim=0)
        self.register_buffer("offsets", offsets)

    def forward(self, feat_ids):  # [B, F] -> [B]
        idx = feat_ids + self.offsets
        v = self.emb(idx)                                    # [B, F, dim]，两个分支都从它出发
        # FM 分支：一阶项 + 二阶交叉项（低阶显式交叉）
        linear_part = self.linear(idx).squeeze(-1).sum(dim=1)  # [B]
        square_of_sum = v.sum(dim=1).pow(2)                  # [B, dim] 先求和再平方
        sum_of_square = v.pow(2).sum(dim=1)                  # [B, dim] 先平方再求和
        cross = 0.5 * (square_of_sum - sum_of_square).sum(dim=1)  # [B]
        # DNN 分支：同一个 v 拼平后送入多层感知机（高阶隐式交叉）
        dnn_out = self.dnn(v.flatten(1)).squeeze(-1)         # [B]
        return self.w0 + linear_part + cross + dnn_out
