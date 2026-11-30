"""ESMM 的测试。"""

import math

import pytest
import torch

from drill.testing import assert_close, paired, randomize
from esmm import ESMM, esmm_loss
from esmm_ref import ESMM as Reference
from esmm_ref import esmm_loss as reference_loss


def tower_logit_by_hand(tower, x):
    """逐样本计算一个塔输出的原始 logit：W2 · relu(W1 x + b1) + b2。"""
    first, second = tower[0], tower[2]
    rows = []
    for sample in x:
        hidden = torch.clamp(first.weight @ sample + first.bias, min=0)
        rows.append(second.weight[0] @ hidden + second.bias[0])
    return torch.stack(rows).detach()


def bce_from_prob_double(p, y):
    y = y.double()
    p = p.double()
    return (-(y * torch.log(p) + (1 - y) * torch.log(1 - p))).mean().float()


def test_parameters_follow_readme():
    paired(ESMM, Reference, 7, hidden=5)


@pytest.mark.parametrize("batch, in_dim, hidden", [(6, 8, 10), (1, 3, 4), (4, 1, 2)])
def test_forward_and_predict_proba_match_hand_computation(batch, in_dim, hidden):
    torch.manual_seed(0)
    model = randomize(ESMM(in_dim, hidden=hidden))
    x = torch.randn(batch, in_dim)
    exp_ctr_logit = tower_logit_by_hand(model.ctr_tower, x)
    exp_cvr_logit = tower_logit_by_hand(model.cvr_tower, x)

    logits = model(x)
    assert isinstance(logits, (tuple, list)) and len(logits) == 2, "forward 应返回 (ctr_logit, cvr_logit) 两项"
    assert_close(logits[0], exp_ctr_logit, "ctr_logit")
    assert_close(logits[1], exp_cvr_logit, "cvr_logit")

    probs = model.predict_proba(x)
    assert isinstance(probs, (tuple, list)) and len(probs) == 3, "predict_proba 应返回 (p_ctr, p_cvr, p_ctcvr) 三项"
    exp_p_ctr = torch.sigmoid(exp_ctr_logit)
    exp_p_cvr = torch.sigmoid(exp_cvr_logit)
    assert_close(probs[0], exp_p_ctr, "p_ctr")
    assert_close(probs[1], exp_p_cvr, "p_cvr")
    assert_close(probs[2], exp_p_ctr * exp_p_cvr, "p_ctcvr")


def test_ctcvr_never_exceeds_ctr_or_cvr():
    model = randomize(ESMM(5, hidden=6), seed=2)
    p_ctr, p_cvr, p_ctcvr = model.predict_proba(torch.randn(16, 5))
    assert (p_ctcvr <= p_ctr + 1e-6).all(), "pCTCVR 不应大于 pCTR"
    assert (p_ctcvr <= p_cvr + 1e-6).all(), "pCTCVR 不应大于 pCVR"


LOSS_CASES = [
    ([2.0, -1.5, 0.4, -0.8], [0.5, -2.5, -1.2, 0.3], [1, 0, 1, 0], [1, 0, 0, 0]),
    ([0.8, -0.4, 1.4], [-0.3, 0.9, 1.1], [1, 1, 1], [0, 1, 1]),
    ([-1.7], [-2.2], [0], [0]),
    ([0.0, -1.1, 1.1, 0.4, -0.6], [-2.0, 0.2, 2.5, -2.8, 0.1], [0, 1, 1, 0, 1], [0, 0, 1, 0, 1]),
]


@pytest.mark.parametrize("z_ctr, z_cvr, click, conversion", LOSS_CASES)
@pytest.mark.parametrize("label_type", [torch.long, torch.float32, torch.bool])
def test_loss_matches_high_precision_formula(z_ctr, z_cvr, click, conversion, label_type):
    z_ctr, z_cvr = torch.tensor(z_ctr), torch.tensor(z_cvr)
    click_t = torch.tensor(click).to(label_type)
    conv_t = torch.tensor(conversion).to(label_type)
    p_ctr_d = torch.sigmoid(z_ctr.double())
    p_ctcvr_d = p_ctr_d * torch.sigmoid(z_cvr.double())
    expected = bce_from_prob_double(p_ctr_d, click_t) + bce_from_prob_double(p_ctcvr_d, conv_t)
    loss = esmm_loss(z_ctr, z_cvr, click_t, conv_t)
    assert_close(loss, expected, f"标签类型为 {label_type} 时的损失")


def test_extreme_logits_stay_finite_and_keep_nonzero_gradients():
    """核心数值稳定性检验：logit = ±50 时，若先过 sigmoid 再算 binary_cross_entropy，float32 下 p=1.0 会使梯度变为 0。"""
    # 情况 1：模型极度高估（z1=50, z2=50），真实未点击未转化（click=0, conversion=0）
    # ctr_loss ≈ 50，ctcvr_loss ≈ -log(2 * e^-50) = 50 - ln 2
    z1 = torch.tensor([50.0], requires_grad=True)
    z2 = torch.tensor([50.0], requires_grad=True)
    loss_high = esmm_loss(z1, z2, torch.tensor([0]), torch.tensor([0]))
    assert torch.isfinite(loss_high), "极端正 logit 下 esmm_loss 出现了 inf 或 nan"
    assert_close(loss_high, torch.tensor(50.0 + 50.0 - math.log(2.0)), "z=(50,50)、y=(0,0) 时的损失", atol=1e-4)
    loss_high.backward()
    assert z1.grad is not None and abs(z1.grad.item()) > 0.1, "z=50 时 ctr_logit 梯度归零了（不能先 sigmoid 再调 BCELoss）"
    assert z2.grad is not None and abs(z2.grad.item()) > 0.1, "z=50 时 cvr_logit 梯度归零了（不能先 sigmoid 再调 BCELoss 或硬截断）"

    # 情况 2：模型极度低估（z1=-50, z2=-50），真实点击且转化（click=1, conversion=1）
    # ctr_loss ≈ 50，ctcvr_loss ≈ 50 + 50 = 100，总计 150
    z1_low = torch.tensor([-50.0], requires_grad=True)
    z2_low = torch.tensor([-50.0], requires_grad=True)
    loss_low = esmm_loss(z1_low, z2_low, torch.tensor([1]), torch.tensor([1]))
    assert torch.isfinite(loss_low), "极端负 logit 下 esmm_loss 出现了 inf 或 nan"
    assert_close(loss_low, torch.tensor(150.0), "z=(-50,-50)、y=(1,1) 时的损失", atol=1e-4)
    loss_low.backward()
    assert z1_low.grad is not None and abs(z1_low.grad.item()) > 0.1, "z=-50 时 ctr_logit 梯度丢失"
    assert z2_low.grad is not None and abs(z2_low.grad.item()) > 0.1, "z=-50 时 cvr_logit 梯度丢失"


def test_loss_backpropagates_to_both_towers():
    model = randomize(ESMM(5, hidden=6), seed=4)
    z_ctr, z_cvr = model(torch.randn(10, 5))
    click = torch.tensor([1, 0, 1, 1, 0, 0, 1, 0, 1, 1])
    conversion = torch.tensor([1, 0, 0, 1, 0, 0, 0, 0, 1, 0])
    loss = esmm_loss(z_ctr, z_cvr, click, conversion)
    assert loss.dim() == 0, "损失应为标量"
    loss.backward()
    assert model.cvr_tower[0].weight.grad is not None and model.cvr_tower[0].weight.grad.abs().sum() > 0
    assert model.ctr_tower[0].weight.grad is not None and model.ctr_tower[0].weight.grad.abs().sum() > 0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_reference(seed):
    model, reference = paired(ESMM, Reference, 12, hidden=16, seed=seed)
    x = torch.randn(9, 12, generator=torch.Generator().manual_seed(seed))
    z_ctr, z_cvr = model(x)
    ref_z_ctr, ref_z_cvr = reference(x)
    assert_close(z_ctr, ref_z_ctr, "ctr_logit")
    assert_close(z_cvr, ref_z_cvr, "cvr_logit")
    for name, mine, theirs in zip(["p_ctr", "p_cvr", "p_ctcvr"], model.predict_proba(x), reference.predict_proba(x)):
        assert_close(mine, theirs, name)
    click = torch.randint(0, 2, (9,), generator=torch.Generator().manual_seed(seed + 1))
    conversion = click * torch.randint(0, 2, (9,), generator=torch.Generator().manual_seed(seed + 2))
    assert_close(esmm_loss(z_ctr, z_cvr, click, conversion), reference_loss(ref_z_ctr, ref_z_cvr, click, conversion), "损失")
