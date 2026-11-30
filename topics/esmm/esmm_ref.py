"""ESMM 的参考实现。手写时不要看；写完后用 `uv run drill diff esmm --ref` 对照。"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def make_tower(in_dim, hidden):
    # 塔尾不加 Sigmoid：训练在 logit 上做以保证数值稳定且兼容 AMP，推理需要概率时再调 predict_proba
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))


class ESMM(nn.Module):
    def __init__(self, in_dim, hidden=64):
        super().__init__()
        # 两个塔结构相同、参数各自独立；完整模型里它们共享底层的 Embedding
        self.ctr_tower = make_tower(in_dim, hidden)
        self.cvr_tower = make_tower(in_dim, hidden)

    def forward(self, x):  # [B, in_dim] -> (ctr_logit, cvr_logit)
        return self.ctr_tower(x).squeeze(-1), self.cvr_tower(x).squeeze(-1)

    def predict_proba(self, x):  # [B, in_dim] -> (p_ctr, p_cvr, p_ctcvr)
        ctr_logit, cvr_logit = self.forward(x)
        p_ctr = torch.sigmoid(ctr_logit)
        p_cvr = torch.sigmoid(cvr_logit)
        # 核心关系：pCTCVR = pCTR × pCVR
        return p_ctr, p_cvr, p_ctr * p_cvr


def esmm_loss(ctr_logit, cvr_logit, click, conversion):
    # 两项都在全部曝光样本上计算：不能给 CVR 单独加只在点击样本上的损失，否则退回样本选择偏差（SSB）
    ctr_loss = F.binary_cross_entropy_with_logits(ctr_logit, click.float())

    y = conversion.float()
    log_p_ctcvr = F.logsigmoid(ctr_logit) + F.logsigmoid(cvr_logit)
    # 1 - σ(z1)σ(z2) = [(1+e^-z1)(1+e^-z2) - 1] / [(1+e^-z1)(1+e^-z2)] = σ(z1)σ(z2)(e^-z1 + e^-z2 + e^(-z1-z2))
    # 若直接写 F.binary_cross_entropy(sigmoid(z1)*sigmoid(z2), y)，float32 下 z>=20 时 p=1.0 会触发截断导致梯度归零
    neg_terms = torch.stack([-ctr_logit, -cvr_logit, -ctr_logit - cvr_logit], dim=-1)
    log_1_minus_p = log_p_ctcvr + torch.logsumexp(neg_terms, dim=-1)
    ctcvr_loss = -(y * log_p_ctcvr + (1.0 - y) * log_1_minus_p).mean()
    return ctr_loss + ctcvr_loss
