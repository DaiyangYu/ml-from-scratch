"""FM 的测试。"""

import pytest
import torch

from drill.testing import assert_close, paired, randomize
from fm import FM
from fm_ref import FM as Reference


def random_local_ids(batch, field_dims, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.stack([torch.randint(0, d, (batch,), generator=generator) for d in field_dims], dim=1)


def by_definition(model, feat_ids, feat_vals=None):
    """按定义逐样本两重循环计算：w0 + Σ w_i x_i + Σ_{i<j} <v_i, v_j> x_i x_j。"""
    global_ids = (feat_ids + model.offsets).tolist()
    vals_list = feat_vals.tolist() if feat_vals is not None else [[1.0] * feat_ids.size(1) for _ in range(feat_ids.size(0))]
    outputs = []
    for ids, vals in zip(global_ids, vals_list):
        y = model.w0.detach().clone().squeeze()
        for i, xi in zip(ids, vals):
            y = y + model.linear.weight[i, 0] * xi
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                y = y + torch.dot(model.emb.weight[ids[a]], model.emb.weight[ids[b]]) * (vals[a] * vals[b])
        outputs.append(y)
    return torch.stack(outputs).detach()


def test_parameters_and_buffers_follow_readme():
    paired(FM, Reference, [8, 12, 5, 20], dim=8)


def test_initial_logits_do_not_explode_and_emb_gets_gradients():
    # 模拟 47 个特征域、dim=16：若保留 nn.Embedding 默认 N(0, 1)，交叉项标准差约 131.5，初始 logit 会飙到 ±100~300
    torch.manual_seed(0)
    field_dims = [20] * 47
    model = FM(field_dims, dim=16)
    assert model.w0.detach().abs().sum().item() == 0, "w0 应初始化为 0"
    feat_ids = random_local_ids(32, field_dims, seed=0)
    logits = model(feat_ids)
    assert logits.abs().max().item() < 5.0, (
        f"47 个特征域下初始 logit 最大绝对值高达 {logits.abs().max().item():.1f}，请对 Embedding 做小方差初始化（避免默认 N(0,1) 爆炸）"
    )
    logits.sum().backward()
    assert model.emb.weight.grad is not None and model.emb.weight.grad.abs().sum().item() > 0, (
        "反向传播后 emb 没有梯度（二阶隐向量不能全初始化为 0，否则处在鞍点上无法更新）"
    )


@pytest.mark.parametrize(
    "batch, field_dims, dim",
    [
        (4, [5, 8, 6, 4, 7], 8),
        (1, [4, 6], 3),           # B = 1
        (3, [3, 4, 2, 5, 3, 4], 1),
        (2, [10], 4),             # F = 1：只有一个域，二阶交叉项为 0
    ],
)
def test_matches_definition_without_feat_vals(batch, field_dims, dim):
    model = randomize(FM(field_dims, dim=dim), seed=0)
    feat_ids = random_local_ids(batch, field_dims, seed=1)
    assert_close(model(feat_ids), by_definition(model, feat_ids))


@pytest.mark.parametrize(
    "batch, field_dims, dim",
    [
        (5, [6, 1, 8, 1, 4], 8),  # 混合离散特征域与连续特征域（词表大小为 1）
        (1, [3, 5, 2], 4),
        (3, [7], 4),
    ],
)
def test_matches_definition_with_float_feat_vals(batch, field_dims, dim):
    generator = torch.Generator().manual_seed(2)
    model = randomize(FM(field_dims, dim=dim), seed=2)
    feat_ids = random_local_ids(batch, field_dims, seed=3)
    feat_vals = torch.randn(batch, len(field_dims), generator=generator) * 1.5
    assert_close(model(feat_ids, feat_vals), by_definition(model, feat_ids, feat_vals), "带浮点特征值时的输出")


def test_zero_feat_val_masks_out_that_field():
    model = randomize(FM([5, 6, 7], dim=4), seed=4)
    feat_ids = torch.tensor([[2, 4, 1], [0, 3, 5]])
    feat_vals = torch.tensor([[1.0, 0.0, 2.5], [0.0, -1.5, 0.0]])
    assert_close(model(feat_ids, feat_vals), by_definition(model, feat_ids, feat_vals), "含 0 特征值时的输出")


@pytest.mark.parametrize("with_vals", [False, True])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_reference(seed, with_vals):
    field_dims = [10, 15, 1, 8, 12, 6, 1, 9]
    model, reference = paired(FM, Reference, field_dims, dim=16, seed=seed)
    feat_ids = random_local_ids(8, field_dims, seed=seed)
    feat_vals = torch.randn(8, len(field_dims), generator=torch.Generator().manual_seed(seed)) if with_vals else None
    assert_close(model(feat_ids, feat_vals), reference(feat_ids, feat_vals))
