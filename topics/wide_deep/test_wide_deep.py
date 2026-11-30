"""Wide & Deep 的测试。"""

import pytest
import torch

from drill.testing import assert_close, paired, randomize
from wide_deep import WideAndDeep
from wide_deep_ref import WideAndDeep as Reference


def random_local_ids(batch, field_dims, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.stack([torch.randint(0, d, (batch,), generator=generator) for d in field_dims], dim=1)


def by_structure(model, wide_ids, deep_ids, dense_x=None):
    """按结构逐样本计算：w0 + Wide 稀疏查表和 + Deep 的多层感知机输出。"""
    first, second = model.deep[0], model.deep[2]
    w_global = (wide_ids + model.wide_offsets).tolist()
    d_global = (deep_ids + model.deep_offsets).tolist()
    rows = []
    for idx, (w_ids, d_ids) in enumerate(zip(w_global, d_global)):
        wide_logit = model.w0.detach().squeeze() + sum(model.wide_linear.weight[i, 0] for i in w_ids)
        parts = [model.emb.weight[i] for i in d_ids]
        if dense_x is not None:
            parts.append(dense_x[idx].float())
        deep_in = torch.cat(parts)
        hidden = torch.clamp(first.weight @ deep_in + first.bias, min=0)
        deep_logit = second.weight[0] @ hidden + second.bias[0]
        rows.append(wide_logit + deep_logit)
    return torch.stack(rows).detach()


def test_parameters_and_buffers_follow_readme():
    paired(WideAndDeep, Reference, [10, 20, 30], [5, 8, 12, 6], dense_dim=3, emb_dim=6, hidden=10)
    paired(WideAndDeep, Reference, [15, 25], [8, 12], dense_dim=0, emb_dim=4, hidden=8)


def test_deep_input_dim_uses_fields_plus_dense_dim():
    model = WideAndDeep([100, 200], [50, 80, 70, 100], dense_dim=5, emb_dim=4, hidden=12)
    assert tuple(model.emb.weight.shape) == (300, 4), "Embedding 表的行数应为 deep_field_dims 之和"
    assert model.deep[0].in_features == 4 * 4 + 5, "Deep 第一层输入维度应为 F_deep × emb_dim + dense_dim"


def test_initial_output_scale_is_bounded():
    torch.manual_seed(0)
    wide_dims = [50] * 30
    deep_dims = [30] * 26
    model = WideAndDeep(wide_dims, deep_dims, dense_dim=13, emb_dim=16, hidden=64)
    w_ids = random_local_ids(16, wide_dims, seed=1)
    d_ids = random_local_ids(16, deep_dims, seed=2)
    dense_x = torch.randn(16, 13)
    logits = model(w_ids, d_ids, dense_x)
    assert logits.abs().max().item() < 3.0, (
        f"多特征域下初始 logit 最大绝对值达 {logits.abs().max().item():.2f}，请检查 wide_linear 零初始化与 emb 小方差初始化"
    )


@pytest.mark.parametrize(
    "batch, wide_dims, deep_dims, dense_dim, emb_dim, hidden",
    [
        (4, [9, 15, 6], [10, 12, 8, 5], 0, 6, 10),
        (4, [9, 15, 6], [10, 12, 8, 5], 3, 6, 10),
        (1, [5, 7], [6, 8, 4], 2, 4, 8),   # B = 1
        (2, [10], [8], 0, 3, 4),           # 单特征域
    ],
)
def test_matches_structure(batch, wide_dims, deep_dims, dense_dim, emb_dim, hidden):
    torch.manual_seed(0)
    model = randomize(WideAndDeep(wide_dims, deep_dims, dense_dim=dense_dim, emb_dim=emb_dim, hidden=hidden))
    w_ids = random_local_ids(batch, wide_dims, seed=1)
    d_ids = random_local_ids(batch, deep_dims, seed=2)
    dense_x = torch.randn(batch, dense_dim) if dense_dim > 0 else None
    assert_close(model(w_ids, d_ids, dense_x), by_structure(model, w_ids, d_ids, dense_x))


def test_output_is_logit_not_probability():
    model = randomize(WideAndDeep([8, 10], [6, 9, 5], dense_dim=2, emb_dim=4, hidden=8), seed=2, scale=2.0)
    out = model(random_local_ids(64, [8, 10], 0), random_local_ids(64, [6, 9, 5], 1), torch.randn(64, 2) * 3)
    assert out.min().item() < 0 or out.max().item() > 1, "输出应为原始 logit，不应过 sigmoid"


@pytest.mark.parametrize("dense_dim", [0, 4])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_reference(seed, dense_dim):
    wide_dims = [20, 35, 15]
    deep_dims = [12, 18, 9, 14, 7]
    model, reference = paired(WideAndDeep, Reference, wide_dims, deep_dims, dense_dim=dense_dim, emb_dim=16, hidden=64, seed=seed)
    w_ids = random_local_ids(8, wide_dims, seed=seed)
    d_ids = random_local_ids(8, deep_dims, seed=seed + 10)
    dense_x = torch.randn(8, dense_dim, generator=torch.Generator().manual_seed(seed)) if dense_dim > 0 else None
    assert_close(model(w_ids, d_ids, dense_x), reference(w_ids, d_ids, dense_x), atol=1e-4)
