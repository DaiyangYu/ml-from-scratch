"""PLE 的测试。"""

import pytest
import torch

from drill.testing import assert_close, paired, randomize
from ple import CGC, PLE
from ple_ref import CGC as RefCGC
from ple_ref import PLE as RefPLE


def expert_by_formula(expert, sample):
    first, second = expert[0], expert[2]
    hidden = torch.clamp(first.weight @ sample + first.bias, min=0)
    return second.weight @ hidden + second.bias


def gate_fuse_by_formula(gate, selector, expert_outputs):
    logits = gate.weight @ selector + gate.bias
    shifted = logits - logits.max()
    weights = shifted.exp() / shifted.exp().sum()
    return sum(w * out for w, out in zip(weights, expert_outputs))


def cgc_by_formula(layer, task_inputs, shared_input):
    """按论文公式 (2)-(6) 逐样本计算单层 CGC 的输出。"""
    batch_size = shared_input.shape[0]
    num_tasks = len(layer.specific_experts)

    task_rows = [[] for _ in range(num_tasks)]
    shared_rows = []
    for i in range(batch_size):
        specific_outs = [
            [expert_by_formula(expert, task_inputs[k][i]) for expert in layer.specific_experts[k]]
            for k in range(num_tasks)
        ]
        shared_outs = [expert_by_formula(expert, shared_input[i]) for expert in layer.shared_experts]

        for k in range(num_tasks):
            fused = gate_fuse_by_formula(
                layer.task_gates[k], task_inputs[k][i], specific_outs[k] + shared_outs
            )
            task_rows[k].append(fused)

        if layer.shared_gate is not None:
            all_specific = [out for outs_k in specific_outs for out in outs_k]
            shared_rows.append(
                gate_fuse_by_formula(layer.shared_gate, shared_input[i], all_specific + shared_outs)
            )

    task_outputs = [torch.stack(rows).detach() for rows in task_rows]
    shared_output = torch.stack(shared_rows).detach() if layer.shared_gate is not None else None
    return task_outputs, shared_output


def ple_by_formula(model, x):
    """按论文公式逐层、逐样本计算 PLE 的输出。"""
    num_tasks = len(model.levels[0].specific_experts)
    task_inputs = [x] * num_tasks
    shared_input = x
    for layer in model.levels:
        task_inputs, shared_input = cgc_by_formula(layer, task_inputs, shared_input)
    return task_inputs


def check_task_outputs(actual, expected):
    assert isinstance(actual, (list, tuple)), f"forward 应返回列表，实际为 {type(actual).__name__}"
    assert len(actual) == len(expected), f"返回的列表长度应等于任务数 {len(expected)}，实际为 {len(actual)}"
    for k, (mine, theirs) in enumerate(zip(actual, expected)):
        assert_close(mine, theirs, f"第 {k} 个任务的表示")


def test_parameters_follow_readme():
    paired(CGC, RefCGC, 6, 5, num_tasks=3, num_specific_experts=2, num_shared_experts=1, is_last=False)
    paired(CGC, RefCGC, 6, 5, num_tasks=3, num_specific_experts=2, num_shared_experts=1, is_last=True)
    paired(PLE, RefPLE, 7, 5, num_tasks=3, num_specific_experts=2, num_shared_experts=3, num_levels=1)
    paired(PLE, RefPLE, 7, 5, num_tasks=3, num_specific_experts=2, num_shared_experts=3, num_levels=2)
    paired(PLE, RefPLE, 7, 5, num_tasks=2, num_specific_experts=1, num_shared_experts=2, num_levels=3)


def test_cgc_last_layer_has_no_shared_gate():
    layer = CGC(6, 5, num_tasks=2, num_specific_experts=2, num_shared_experts=2, is_last=True)
    assert layer.shared_gate is None, "is_last=True 时 shared_gate 应为 None"
    x = torch.randn(3, 6)
    task_outs, shared_out = layer([x, x], x)
    assert shared_out is None, "is_last=True 时 shared_output 应为 None"
    assert len(task_outs) == 2


@pytest.mark.parametrize("is_last", [False, True])
def test_cgc_matches_formula(is_last):
    torch.manual_seed(0)
    layer = randomize(
        CGC(6, 5, num_tasks=3, num_specific_experts=2, num_shared_experts=3, is_last=is_last),
        seed=0,
    )
    # 故意给不同任务和共享模块传入不同张量，模拟高层输入，检验 selector 和专家输入是否正确对应
    task_inputs = [torch.randn(4, 6) for _ in range(3)]
    shared_input = torch.randn(4, 6)
    actual_tasks, actual_shared = layer(task_inputs, shared_input)
    expected_tasks, expected_shared = cgc_by_formula(layer, task_inputs, shared_input)
    check_task_outputs(actual_tasks, expected_tasks)
    if is_last:
        assert actual_shared is None, "is_last=True 时 shared_output 应为 None"
    else:
        assert_close(actual_shared, expected_shared, "共享门控的输出")


@pytest.mark.parametrize(
    "batch, in_dim, expert_dim, num_tasks, n_spec, n_shared, num_levels",
    [
        (4, 6, 5, 2, 2, 3, 2),  # 标准两层 PLE，in_dim != expert_dim，专属与共享专家数不等
        (4, 5, 5, 2, 2, 2, 2),  # in_dim == expert_dim（防止高层误传原始 x 而不报错）
        (3, 5, 4, 2, 2, 2, 2),  # expert_dim == n_spec + n_shared（防止权重补维位置出错而不报错）
        (4, 6, 5, 3, 2, 1, 1),  # 单层 CGC
        (3, 6, 4, 2, 1, 2, 3),  # 三层 PLE
        (2, 5, 3, 1, 2, 2, 2),  # 只有一个任务
        (5, 4, 3, 2, 1, 1, 2),  # 每组只有一个专家
    ],
)
def test_ple_matches_formula(batch, in_dim, expert_dim, num_tasks, n_spec, n_shared, num_levels):
    torch.manual_seed(0)
    model = randomize(
        PLE(
            in_dim,
            expert_dim,
            num_tasks=num_tasks,
            num_specific_experts=n_spec,
            num_shared_experts=n_shared,
            num_levels=num_levels,
        ),
        seed=0,
    )
    x = torch.randn(batch, in_dim)
    check_task_outputs(model(x), ple_by_formula(model, x))


def test_cgc_gradient_isolation():
    """单层 CGC 中，任务 0 的损失只能影响任务 0 专属专家与共享专家，绝不能影响任务 1 的专属专家。"""
    torch.manual_seed(1)
    model = randomize(
        PLE(6, 5, num_tasks=2, num_specific_experts=2, num_shared_experts=2, num_levels=1),
        seed=1,
    )
    x = torch.randn(4, 6)
    outputs = model(x)
    outputs[0].sum().backward()

    layer = model.levels[0]
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in layer.specific_experts[0].parameters()), (
        "任务 0 的专属专家应对任务 0 的损失有非零梯度"
    )
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in layer.shared_experts.parameters()), (
        "共享专家应对任务 0 的损失有非零梯度"
    )
    for p in layer.specific_experts[1].parameters():
        assert p.grad is None or p.grad.abs().max() == 0, (
            "单层 CGC 中，任务 0 的损失不应向任务 1 的专属专家传递梯度"
        )
    for p in layer.task_gates[1].parameters():
        assert p.grad is None or p.grad.abs().max() == 0, (
            "单层 CGC 中，任务 0 的损失不应向任务 1 的门控传递梯度"
        )


def test_ple_progressive_routing_gradients():
    """两层 PLE 中：顶层任务 1 专属专家仍与任务 0 隔离，但底层任务 1 专属专家经由底层共享 gate 间接影响任务 0。"""
    torch.manual_seed(2)
    model = randomize(
        PLE(6, 5, num_tasks=2, num_specific_experts=2, num_shared_experts=2, num_levels=2),
        seed=2,
    )
    x = torch.randn(4, 6)
    outputs = model(x)
    outputs[0].sum().backward()

    top_layer = model.levels[1]
    bottom_layer = model.levels[0]
    for p in top_layer.specific_experts[1].parameters():
        assert p.grad is None or p.grad.abs().max() == 0, (
            "顶层中，任务 0 的损失不应向任务 1 的专属专家传递梯度"
        )
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in bottom_layer.specific_experts[1].parameters()
    ), "两层 PLE 中，底层任务 1 的专属专家应通过底层共享 gate 间接接收到来自任务 0 的非零梯度"


def test_identical_experts_give_expert_output():
    """同一层所有专家权重相同时，在相同输入下无论 gate 权重如何，输出都应等于单个专家的输出。"""
    torch.manual_seed(3)
    layer = randomize(
        CGC(5, 4, num_tasks=2, num_specific_experts=2, num_shared_experts=2, is_last=False),
        seed=3,
    )
    ref_state = layer.shared_experts[0].state_dict()
    for experts_k in layer.specific_experts:
        for expert in experts_k:
            expert.load_state_dict(ref_state)
    for expert in layer.shared_experts[1:]:
        expert.load_state_dict(ref_state)

    x = torch.randn(6, 5)
    single = layer.shared_experts[0](x).detach()
    task_outs, shared_out = layer([x, x], x)
    for k, out in enumerate(task_outs):
        assert_close(out, single, f"专家完全相同时第 {k} 个任务的表示（权重之和应为 1）")
    assert_close(shared_out, single, "专家完全相同时共享模块的输出（权重之和应为 1）")


def test_different_tasks_produce_different_outputs():
    torch.manual_seed(4)
    model = randomize(PLE(6, 5, num_tasks=3, num_specific_experts=2, num_shared_experts=2, num_levels=2), seed=4)
    x = torch.randn(4, 6)
    outputs = model(x)
    assert not torch.allclose(outputs[0], outputs[1]), "不同任务的表示不应相同"
    assert not torch.allclose(outputs[1], outputs[2]), "不同任务的表示不应相同"


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("num_levels, in_dim, expert_dim", [(1, 8, 6), (2, 8, 6), (2, 6, 6), (3, 7, 5)])
def test_matches_reference(seed, num_levels, in_dim, expert_dim):
    torch.manual_seed(seed)
    model, reference = paired(
        PLE,
        RefPLE,
        in_dim,
        expert_dim,
        num_tasks=3,
        num_specific_experts=2,
        num_shared_experts=3,
        num_levels=num_levels,
        seed=seed,
    )
    x = torch.randn(5, in_dim)
    check_task_outputs(model(x), [out.detach() for out in reference(x)])
