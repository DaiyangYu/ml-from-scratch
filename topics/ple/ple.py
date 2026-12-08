"""PLE：渐进式分层提取网络。要求见同目录下的 README.md。"""

import torch
import torch.nn as nn

def make_expert(in_dim,expert_dim):
    return nn.Sequential(
        nn.Linear(in_dim,expert_dim),
        nn.ReLU(),
        nn.Linear(expert_dim,expert_dim)
    )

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
        self.num_tasks = num_tasks
        self.is_last = is_last
        self.specific_experts = nn.ModuleList([
            nn.ModuleList([make_expert(in_dim,expert_dim) for _ in range(num_specific_experts)]) for _ in range(num_tasks)
        ])
        self.shared_experts = nn.ModuleList([make_expert(in_dim,expert_dim) for _ in range(num_shared_experts)])
        self.task_gates = nn.ModuleList([
            nn.Linear(in_dim,num_specific_experts+num_shared_experts) for _ in range(num_tasks)
        ])
        self.shared_gate = None if is_last else nn.Linear(in_dim,num_tasks*num_specific_experts+num_shared_experts)
    def forward(self, task_inputs, shared_input):
        # task_inputs: 长度为 num_tasks 的列表，每项 [B, in_dim]；shared_input: [B, in_dim]
        # 返回 (task_outputs, shared_output)；is_last=True 时 shared_output 为 None
        specific_outputs = [[expert(task_inputs[k]) for expert in experts] for k,experts in enumerate(self.specific_experts)]  # List of List of [B,expert_dim] 
        shared_outputs = [expert(shared_input) for expert in self.shared_experts]

        task_outputs = []
        for k in range(self.num_tasks):
            selected = torch.stack(specific_outputs[k]+shared_outputs,dim=1) # [B,num_specific_experts+num_shared_experts,expert_dim]
            weight = torch.softmax(self.task_gates[k](task_inputs[k]),dim=-1)  #[B,num_specific_experts+num_shared_experts]
            task_outputs.append((weight.unsqueeze(-1)*selected).sum(dim=1))  # [B,num_experts]

        if self.is_last:
            return task_outputs,None
        all_specific = [output for outputs in specific_outputs for output in outputs]
        all_selected = torch.stack(all_specific+shared_outputs,dim=1)  # [B,num_tasks*num_specific_experts+num_shared_experts,expert_dim]
        shared_weight = torch.softmax(self.shared_gate(shared_input),dim=-1)
        shared_outputs = (shared_weight.unsqueeze(-1)*all_selected).sum(dim=1)  # [B,expert_dim]
        return task_outputs,shared_outputs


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
        self.num_tasks = num_tasks
        self.levels = nn.ModuleList([
            CGC(in_dim=in_dim if level == 0 else expert_dim,
                expert_dim=expert_dim,
                num_tasks=num_tasks,
                num_specific_experts=num_specific_experts,
                num_shared_experts=num_shared_experts,
                is_last=(level==num_levels-1)) for level in range(num_levels)
        ])

    def forward(self, x):  # [B, in_dim] -> 长度为 num_tasks 的列表，每项 [B, expert_dim]
        task_inputs = [x]*self.num_tasks
        shared_input = x
        for layer in self.levels:
            task_inputs,shared_input = layer(task_inputs,shared_input)
        return task_inputs
