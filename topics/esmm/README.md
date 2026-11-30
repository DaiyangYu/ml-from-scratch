# ESMM：全空间多任务模型

建议用时：12 分钟

## 要实现什么

在 `esmm.py` 中实现 ESMM（Ma et al., 2018）的模型结构与数值稳定的全空间损失：

- `ESMM(nn.Module)`：输入共享特征表示 `x`，两个结构相同的塔分别输出点击率原始 logit `ctr_logit` 和点击后转化率原始 logit `cvr_logit`；另提供 `predict_proba(x)` 返回推理阶段所需的三个概率 `(p_ctr, p_cvr, p_ctcvr)`，其中 `p_ctcvr = p_ctr * p_cvr`。
- `esmm_loss(ctr_logit, cvr_logit, click, conversion)`：在**全部曝光样本**上联合计算 CTR 二元交叉熵与 CTCVR 二元交叉熵之和（各自对 batch 取平均后直接相加）。

> **为什么要输出 logit 并在对数域算损失？**
> 如果在塔尾直接接 `nn.Sigmoid()` 再传给 `F.binary_cross_entropy(p, y)`：在 `float32` 下只要 `logit >= 20`，`sigmoid(logit)` 就会舍入成精确的 `1.0`，负样本上的 `log(1 - p)` 触发底层 `-100` 截断后**梯度直接变成 `0.0`（彻底锁死）**，而且 `F.binary_cross_entropy` 在 `torch.autocast` 混合精度下会直接报错。
> 提示：将 `1 - σ(z1)σ(z2)` 通分展开，可化为 `σ(z1)σ(z2) · (e^{-z1} + e^{-z2} + e^{-z1 - z2})`，从而完全用 `F.logsigmoid` 和 `torch.logsumexp` 写出数值精确的 `log(1 - p_ctcvr)`。

## 接口

构造：`ESMM(in_dim, hidden=64)`

参数名（测试按名字读写权重，必须一致）：

| 属性 | 定义 |
| --- | --- |
| `ctr_tower` | `nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))`（不含 `Sigmoid`） |
| `cvr_tower` | 结构同上 |

方法：

- `forward(x)`：`x` 形状 `[B, in_dim]`，返回二元组 `(ctr_logit, cvr_logit)`，每项形状 `[B]`。
- `predict_proba(x)`：`x` 形状 `[B, in_dim]`，返回三元组 `(p_ctr, p_cvr, p_ctcvr)`，每项形状 `[B]`。

函数 `esmm_loss(ctr_logit, cvr_logit, click, conversion)`：

- `ctr_logit`、`cvr_logit`：`[B]` 的原始 logit
- `click`：`[B]`，是否点击（0 或 1）
- `conversion`：`[B]`，是否点击且转化（0 或 1）；标签可能是整数、布尔或浮点类型
- 返回 0 维标量张量

## 必须正确处理的情况

- 当 `ctr_logit`、`cvr_logit` 取极端大值或小值（例如 `±50`）且与标签相反时，`esmm_loss` 仍为有限值（无 `nan`/`inf`），且对两个 logit 的梯度均**不为 0**。

## 不要求

- 底层共享 Embedding 层（这里直接以共享表示 `x` 为输入）
- 训练循环、评估

## 检验方式

- 取出两个塔的权重逐样本手算 logit 与概率，核对 `p_ctcvr = p_ctr * p_cvr`。
- 用 `float64` 高精度公式核对一般值下的损失，并在 `±50` 极端 logit 下核对损失及非零梯度。
- 与参考实现在相同权重下对比。
