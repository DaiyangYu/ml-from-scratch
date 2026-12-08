"""PLE 的参考实现。手写时不要看；写完后用 `uv run drill diff ple --ref` 对照。"""

import torch
import torch.nn as nn


def make_expert(in_dim, expert_dim):
    return nn.Sequential(
        nn.Linear(in_dim, expert_dim),
        nn.ReLU(),
        nn.Linear(expert_dim, expert_dim),
    )


class CGC(nn.Module):
    """单层抽取网络（Customized Gate Control）。"""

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
        self.num_tasks = num_tasks
        self.is_last = is_last

        # 每个任务各自拥有一组专属专家；外层按任务索引，内层按专家索引
        self.specific_experts = nn.ModuleList([
            nn.ModuleList([make_expert(in_dim, expert_dim) for _ in range(num_specific_experts)])
            for _ in range(num_tasks)
        ])
        # 所有任务共用的共享专家
        self.shared_experts = nn.ModuleList([
            make_expert(in_dim, expert_dim) for _ in range(num_shared_experts)
        ])

        # 任务 k 的门控只融合「任务 k 专属专家 + 共享专家」（切断与其他任务专属专家的连接）
        self.task_gates = nn.ModuleList([
            nn.Linear(in_dim, num_specific_experts + num_shared_experts)
            for _ in range(num_tasks)
        ])
        # 中间层额外有共享门控，融合「全部任务的专属专家 + 共享专家」；最后一层直连任务塔，不建共享门控
        self.shared_gate = (
            None
            if is_last
            else nn.Linear(in_dim, num_tasks * num_specific_experts + num_shared_experts)
        )

    def forward(self, task_inputs, shared_input):
        # 任务 k 的专属专家接收本层任务 k 的输入；共享专家接收本层共享输入
        specific_outs = [
            [expert(task_inputs[k]) for expert in experts_k]
            for k, experts_k in enumerate(self.specific_experts)
        ]
        shared_outs = [expert(shared_input) for expert in self.shared_experts]

        task_outputs = []
        for k in range(self.num_tasks):
            # 论文公式 (4)：顺序固定为先任务 k 的专属专家，再共享专家
            selected = torch.stack(specific_outs[k] + shared_outs, dim=1)  # [B, m_k + m_s, expert_dim]
            # 高层门控以本层任务输入（即上一层该任务 gate 的输出）作为 selector，而非原始输入 x
            weight = torch.softmax(self.task_gates[k](task_inputs[k]), dim=-1)  # [B, m_k + m_s]
            task_outputs.append((weight.unsqueeze(-1) * selected).sum(dim=1))  # [B, expert_dim]

        if self.is_last:
            return task_outputs, None

        # 共享模块融合本层全部专家：按任务顺序拼出全部专属专家，再接共享专家
        all_specific = [out for outs_k in specific_outs for out in outs_k]
        all_selected = torch.stack(all_specific + shared_outs, dim=1)  # [B, K*m_k + m_s, expert_dim]
        shared_weight = torch.softmax(self.shared_gate(shared_input), dim=-1)  # [B, K*m_k + m_s]
        shared_output = (shared_weight.unsqueeze(-1) * all_selected).sum(dim=1)  # [B, expert_dim]
        return task_outputs, shared_output


class PLE(nn.Module):
    """渐进式分层提取网络（任务塔之前的部分）。"""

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
        self.num_tasks = num_tasks
        self.levels = nn.ModuleList([
            CGC(
                in_dim=in_dim if level == 0 else expert_dim,
                expert_dim=expert_dim,
                num_tasks=num_tasks,
                num_specific_experts=num_specific_experts,
                num_shared_experts=num_shared_experts,
                is_last=(level == num_levels - 1),
            )
            for level in range(num_levels)
        ])

    def forward(self, x):  # [B, in_dim] -> 长度为 num_tasks 的列表，每项 [B, expert_dim]
        # 第 1 层所有模块均以原始输入 x 作为输入；高层沿用上一层各自的 gate 输出
        task_inputs = [x] * self.num_tasks
        shared_input = x
        for layer in self.levels:
            task_inputs, shared_input = layer(task_inputs, shared_input)
        return task_inputs
