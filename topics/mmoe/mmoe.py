"""MMoE：多门控混合专家。要求见同目录下的 README.md。"""

import torch
import torch.nn as nn


class MMoE(nn.Module):
    def __init__(self, in_dim, expert_dim, num_experts=4, num_tasks=2):
        super().__init__()
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(in_dim,expert_dim),
                nn.ReLU(),
                nn.Linear(expert_dim,expert_dim))
            for _ in range(num_experts)])
        self.gates = nn.ModuleList([
            nn.Linear(in_dim,num_experts) for _ in range(num_tasks)
        ])

    def forward(self, x):  # [B, in_dim] -> 长度为 num_tasks 的列表，每项 [B, expert_dim]
        experts_out = torch.stack([expert(x) for expert in self.experts],dim=1)  # [B,num_experts,expert_dim]
        task_inputs = []
        for gate in self.gates:
            weight = torch.softmax(gate(x), dim=-1) # [B,num_experts]
            task_inputs.append((weight[:,:,None]*experts_out).sum(dim=1))   # [B,expert_dim]
        return task_inputs