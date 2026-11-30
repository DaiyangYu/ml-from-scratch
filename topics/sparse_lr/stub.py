"""多域稀疏逻辑回归。要求见同目录下的 README.md。"""

import torch
import torch.nn as nn


class SparseLR(nn.Module):
    def __init__(self, field_dims):
        super().__init__()
        raise NotImplementedError

    def forward(self, x):  # [B, F] -> [B]
        raise NotImplementedError
