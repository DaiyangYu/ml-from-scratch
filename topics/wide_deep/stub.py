"""Wide & Deep。要求见同目录下的 README.md。"""

import torch
import torch.nn as nn


class WideAndDeep(nn.Module):
    def __init__(self, wide_field_dims, deep_field_dims, dense_dim=0, emb_dim=16, hidden=64):
        super().__init__()
        raise NotImplementedError

    def forward(self, wide_ids, deep_ids, dense_x=None):  # [B, F_w], [B, F_d], [B, D] | None -> [B]
        raise NotImplementedError
