"""DeepFM。要求见同目录下的 README.md。"""

import torch
import torch.nn as nn


class DeepFM(nn.Module):
    def __init__(self, field_dims, dim=16, hidden=64):
        super().__init__()
        raise NotImplementedError

    def forward(self, feat_ids):  # [B, F] -> [B]
        raise NotImplementedError
