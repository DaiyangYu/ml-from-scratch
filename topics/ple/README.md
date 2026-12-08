# PLE：渐进式分层提取网络

建议用时：15 分钟

## 要实现什么

在 `ple.py` 中实现 PLE（Tang et al., RecSys 2020）任务塔之前的部分，由两个类组成，后者依次堆叠前者：

1. `CGC(nn.Module)`：单层抽取网络（Customized Gate Control）。
   - 每个任务有自己的一组专属专家（`num_specific_experts` 个），所有任务共用一组共享专家（`num_shared_experts` 个），每个专家是两层的多层感知机；
   - 每个任务有一个自己的 gate，以该任务本层的输入作为 selector，只融合「**本任务专属专家 + 共享专家**」（不连接其他任务的专属专家）；
   - 当 `is_last=False`（中间层）时，额外有一个共享 gate，以共享模块本层的输入作为 selector，融合本层**全部任务的专属专家 + 共享专家**；
   - 当 `is_last=True`（最后一层）时，不需要共享 gate。
2. `PLE(nn.Module)`：堆叠 `num_levels` 层 `CGC`。
   - 第 1 层（`level = 0`）所有任务模块与共享模块都以原始输入 `x` 作为输入；
   - 更高层（`level >= 1`）中，各任务模块与共享模块分别接收上一层对应 gate 的输出作为本层专家和 gate 的输入；
   - 只有最后一层设置 `is_last=True`。

## 接口

### `CGC(in_dim, expert_dim, num_tasks=2, num_specific_experts=2, num_shared_experts=2, is_last=False)`

参数名（测试按名字读写权重，必须一致）：

| 属性 | 定义 |
| --- | --- |
| `specific_experts` | `nn.ModuleList`，长度为 `num_tasks`；第 `k` 项是 `nn.ModuleList`，包含 `num_specific_experts` 个专家，每个是 `nn.Sequential(nn.Linear(in_dim, expert_dim), nn.ReLU(), nn.Linear(expert_dim, expert_dim))` |
| `shared_experts` | `nn.ModuleList`，包含 `num_shared_experts` 个结构相同的专家 |
| `task_gates` | `nn.ModuleList`，包含 `num_tasks` 个 `nn.Linear(in_dim, num_specific_experts + num_shared_experts)` |
| `shared_gate` | `is_last=False` 时为 `nn.Linear(in_dim, num_tasks * num_specific_experts + num_shared_experts)`；`is_last=True` 时为 `None` |

gate 权重与专家输出拼接的固定顺序（确保权重对齐）：

- 任务 `k` 的 gate：依次对应 `specific_experts[k]` 的全部专家，再接 `shared_experts` 的全部专家。
- 共享 gate（`is_last=False`）：按任务顺序 `0 .. num_tasks - 1` 依次对应各任务的 `specific_experts[k]`，最后接 `shared_experts`。

`forward(task_inputs, shared_input)`：

- `task_inputs`：长度为 `num_tasks` 的列表，第 `k` 项形状 `[B, in_dim]`；
- `shared_input`：形状 `[B, in_dim]`；
- 返回二元组 `(task_outputs, shared_output)`：`task_outputs` 是长度为 `num_tasks` 的列表（每项 `[B, expert_dim]`）；`is_last=False` 时 `shared_output` 形状为 `[B, expert_dim]`，`is_last=True` 时 `shared_output` 为 `None`。

### `PLE(in_dim, expert_dim, num_tasks=2, num_specific_experts=2, num_shared_experts=2, num_levels=2)`

| 属性 | 定义 |
| --- | --- |
| `levels` | `nn.ModuleList`，包含 `num_levels` 个 `CGC`；第 0 层输入维度为 `in_dim`，其余层输入维度为 `expert_dim`；只有最后一层 `is_last=True` |

`forward(x)`：`x` 的形状是 `[B, in_dim]`，返回一个长度为 `num_tasks` 的列表，第 `k` 项是第 `k` 个任务的表示，形状 `[B, expert_dim]`。

## 必须正确处理的情况

- `num_levels=1`（退化为单层 CGC）和 `num_levels >= 2`（多层 PLE）。
- `in_dim` 与 `expert_dim` 相等或不相等都要正确。
- `expert_dim` 与单个 gate 融合的专家总数相等或不相等都要正确。
- 只有一个任务、每组只有一个专家的情况。
- 梯度隔离与渐进式路由：单层 CGC 中任务 A 的损失不对任务 B 的专属专家产生梯度；多层 PLE 中顶层仍隔离，但底层任务 B 的专属专家会通过底层共享 gate 间接影响高层共享专家。

## 不要求

- 各任务的任务塔、动态损失权重、样本空间掩码损失与训练循环

## 检验方式

- 取出各层专家和 gate 的权重，按论文公式（Eq. 2–7）逐样本手算后对比。
- 验证单层 CGC 的梯度隔离性质与多层 PLE 的跨层渐进式路由性质。
- 与参考实现在相同权重下对比。
