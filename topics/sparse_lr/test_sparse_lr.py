"""多域稀疏逻辑回归的测试。"""

import pytest
import torch
import torch.nn.functional as F

from drill.testing import assert_close, paired, randomize
from sparse_lr import SparseLR
from sparse_lr_ref import SparseLR as Reference


def random_local_ids(batch, field_dims, seed=0):
    generator = torch.Generator().manual_seed(seed)
    cols = [torch.randint(0, dim, (batch,), generator=generator) for dim in field_dims]
    return torch.stack(cols, dim=1)


def by_one_hot(model, x, field_dims):
    """按等价数学定义计算：每个特征域各自转成 one-hot 再拼接，与权重向量做内积加偏置。"""
    one_hots = [F.one_hot(x[:, j], num_classes=dim).float() for j, dim in enumerate(field_dims)]
    dense_x = torch.cat(one_hots, dim=1)  # [B, sum(field_dims)]
    weight = model.linear.weight.detach().squeeze(-1)  # [sum(field_dims)]
    bias = model.w0.detach().squeeze()
    return dense_x @ weight + bias


def test_parameters_and_buffers_follow_readme():
    paired(SparseLR, Reference, [4, 7, 3, 10])


def test_initial_weights_and_logits_are_zero():
    field_dims = [20] * 47  # 模拟多特征域场景：若保留 N(0, 1) 默认初始化，47 个域之和标准差接近 7
    model = SparseLR(field_dims)
    x = random_local_ids(16, field_dims, seed=0)
    with torch.no_grad():
        logits = model(x)
    assert_close(logits, torch.zeros(16), "初始状态下的输出（w0 和 linear 权重均应初始化为 0）")


def test_offsets_move_with_module_apply():
    # register_buffer 注册的张量会随模块转换；普通 Python 属性不会被 _apply 处理
    model = SparseLR([3, 5, 2])
    moved = []
    model._apply(lambda t: (moved.append(t.shape), t)[1])
    assert (3,) in moved, "offsets 没有随模块注册为 buffer（model.to(device) 时将留在原设备上）"


@pytest.mark.parametrize(
    "batch, field_dims",
    [
        (5, [4, 7, 3, 10]),
        (1, [5, 8, 2]),   # B = 1：检查没有误用无参 squeeze() 挤掉 batch 维
        (4, [9]),         # F = 1：只有一个特征域
        (6, [1, 1, 1]),   # 每个域词表大小为 1
    ],
)
def test_matches_one_hot_dot_product(batch, field_dims):
    model = randomize(SparseLR(field_dims), seed=1)
    x = random_local_ids(batch, field_dims, seed=2)
    assert_close(model(x), by_one_hot(model, x, field_dims), "原始 logit")


def test_different_fields_do_not_share_weights():
    # 两个域的局部 id 都是 0，但它们应当查合并表中不同位置的权重
    model = SparseLR([3, 4])
    with torch.no_grad():
        model.linear.weight.copy_(torch.arange(7, dtype=torch.float32).unsqueeze(-1))
        model.w0.fill_(0.5)
    # 域 0 取局部 0（全局 0，权重 0），域 1 取局部 0（全局 3，权重 3） -> 0 + 3 + 0.5 = 3.5
    out = model(torch.tensor([[0, 0], [2, 1]]))
    assert_close(out, torch.tensor([3.5, 2.0 + 4.0 + 0.5]), "跨特征域偏移后的 logit")


def test_output_is_raw_logit_and_trains_with_bce():
    field_dims = [6, 8, 5]
    model = randomize(SparseLR(field_dims), seed=3, scale=3.0)
    x = random_local_ids(32, field_dims, seed=4)
    logits = model(x)
    assert logits.min().item() < 0 or logits.max().item() > 1, "forward 应返回未过 sigmoid 的原始 logit"
    loss = F.binary_cross_entropy_with_logits(logits, torch.zeros(32))
    loss.backward()
    assert model.linear.weight.grad is not None and model.linear.weight.grad.abs().sum() > 0
    assert model.w0.grad is not None and model.w0.grad.abs().sum() > 0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_reference(seed):
    field_dims = [10, 25, 4, 12, 8]
    model, reference = paired(SparseLR, Reference, field_dims, seed=seed)
    x = random_local_ids(9, field_dims, seed=seed)
    assert_close(model(x), reference(x), "logit")
