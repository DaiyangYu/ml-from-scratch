"""PLE：渐进式分层提取网络。要求见同目录下的 README.md。"""

import torch
import torch.nn as nn


class CGC(nn.Module):
    def __init__(
        self,
        in_dim,
        expert_dim,
        num_tasks=2,
        num_specific_experts=2,
        num_shared_experts=2,
        is_last=False,
    ):
        super().__init__()
        raise NotImplementedError

    def forward(self, task_inputs, shared_input):
        # task_inputs: 长度为 num_tasks 的列表，每项 [B, in_dim]；shared_input: [B, in_dim]
        # 返回 (task_outputs, shared_output)；is_last=True 时 shared_output 为 None
        raise NotImplementedError


class PLE(nn.Module):
    def __init__(
        self,
        in_dim,
        expert_dim,
        num_tasks=2,
        num_specific_experts=2,
        num_shared_experts=2,
        num_levels=2,
    ):
        super().__init__()
        raise NotImplementedError

    def forward(self, x):  # [B, in_dim] -> 长度为 num_tasks 的列表，每项 [B, expert_dim]
        raise NotImplementedError
