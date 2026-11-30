"""DeepFM 的测试。"""

import pytest
import torch

from drill.testing import assert_close, paired, randomize
from deepfm import DeepFM
from deepfm_ref import DeepFM as Reference


def random_local_ids(batch, field_dims, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.stack([torch.randint(0, d, (batch,), generator=generator) for d in field_dims], dim=1)


def fm_by_definition(model, ids):
    """单个样本的 FM 部分，按定义计算：w0 + Σ w_i + Σ_{i<j} <v_i, v_j>。"""
    y = model.w0.detach().clone().squeeze()
    for i in ids:
        y = y + model.linear.weight[i, 0]
    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            y = y + torch.dot(model.emb.weight[ids[a]], model.emb.weight[ids[b]])
    return y


def dnn_by_hand(model, ids):
    """单个样本的 DNN 部分：各特征域的 embedding 依次拼接后过两层感知机。"""
    first, second = model.dnn[0], model.dnn[2]
    dnn_in = torch.cat([model.emb.weight[i] for i in ids])
    hidden = torch.clamp(first.weight @ dnn_in + first.bias, min=0)
    return second.weight[0] @ hidden + second.bias[0]


def by_definition(model, feat_ids):
    global_ids = (feat_ids + model.offsets).tolist()
    rows = [fm_by_definition(model, ids) + dnn_by_hand(model, ids) for ids in global_ids]
    return torch.stack(rows).detach()


def test_parameters_and_buffers_follow_readme():
    # 参数名检查同时保证只有一张 Embedding 表，FM 分支和 DNN 分支没有各建一张
    paired(DeepFM, Reference, [8, 12, 10, 6, 14], dim=8, hidden=12)


def test_initial_logits_do_not_explode_and_emb_gets_gradients():
    torch.manual_seed(0)
    field_dims = [20] * 47
    model = DeepFM(field_dims, dim=16, hidden=64)
    assert model.w0.detach().abs().sum().item() == 0, "w0 应初始化为 0"
    feat_ids = random_local_ids(32, field_dims, seed=0)
    logits = model(feat_ids)
    assert logits.abs().max().item() < 5.0, (
        f"47 个特征域下初始 logit 最大绝对值高达 {logits.abs().max().item():.1f}，请对 Embedding 做合理初始化"
    )
    # 把 DNN 最后一层权重置 0，单独检验 FM 二阶交叉项对 emb 是否有非零梯度（拦截 emb 全零初始化鞍点）
    with torch.no_grad():
        model.dnn[2].weight.zero_()
    model.zero_grad()
    model(feat_ids).sum().backward()
    assert model.emb.weight.grad is not None and model.emb.weight.grad.abs().sum().item() > 0, (
        "emb 不能全初始化为 0，否则 FM 二阶交叉项在起点没有梯度"
    )


@pytest.mark.parametrize(
    "batch, field_dims, dim, hidden",
    [
        (4, [6, 8, 5, 4, 7], 8, 12),
        (1, [40, 60], 3, 4),      # B = 1
        (3, [4, 5, 3, 6], 1, 5),  # 隐向量只有 1 维
        (2, [20], 4, 6),          # F = 1：只有一个特征域，没有二阶交叉项
    ],
)
def test_matches_definition(batch, field_dims, dim, hidden):
    model = randomize(DeepFM(field_dims, dim=dim, hidden=hidden), seed=0)
    feat_ids = random_local_ids(batch, field_dims, seed=1)
    assert_close(model(feat_ids), by_definition(model, feat_ids), atol=1e-4)


def test_both_branches_read_the_same_embedding_table():
    model = randomize(DeepFM([5, 6, 4, 5], dim=5, hidden=8), seed=2)
    feat_ids = random_local_ids(3, [5, 6, 4, 5], seed=2)
    with torch.no_grad():
        model.emb.weight.mul_(-0.7).add_(0.3)
    assert_close(model(feat_ids), by_definition(model, feat_ids), "改动 emb 之后的输出", atol=1e-4)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_reference(seed):
    field_dims = [10, 15, 8, 12, 6, 9, 14, 11]
    model, reference = paired(DeepFM, Reference, field_dims, dim=16, hidden=64, seed=seed)
    feat_ids = random_local_ids(8, field_dims, seed=seed)
    assert_close(model(feat_ids), reference(feat_ids), atol=1e-4)
