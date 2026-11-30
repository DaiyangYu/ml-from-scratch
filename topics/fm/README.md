# FM：因子分解机

建议用时：15 分钟

## 要实现什么

在 `fm.py` 中实现多域特征下的 `FM(nn.Module)`（Rendle, 2010）。每个样本有 `F` 个特征域，各域词表大小为 `field_dims = [V_0, ..., V_{F-1}]`，输出未过 sigmoid 的原始 logit：

```
ŷ = w0 + Σ_{i=0}^{F-1} w_i x_i + Σ_{0 <= i < j < F} <v_i, v_j> x_i x_j
```

其中 `w_i` 是第 `i` 个特征域被激活特征的一阶权重，`v_i` 是它的 `dim` 维隐向量，`x_i` 是该特征的浮点取值（全离散/分桶场景下 `feat_vals=None`，即所有 `x_i = 1`；存在连续数值特征或加权特征时由 `feat_vals` 给出）。

二阶交叉项必须用线性复杂度 `O(F · dim)` 的化简写法，不能写两重循环。

## 接口

构造：`FM(field_dims, dim=16)`

参数与 Buffer 名（测试按名字读写权重，必须一致）：

| 名称 | 类型与定义 |
| --- | --- |
| `w0` | `nn.Parameter`，形状 `[1]`，初始化为 0 |
| `linear` | `nn.Embedding(sum(field_dims), 1)`，一阶权重，初始化为 0（或极小值） |
| `emb` | `nn.Embedding(sum(field_dims), dim)`，二阶隐向量，必须做小方差非零随机初始化 |
| `offsets` | 通过 `register_buffer` 注册的 `torch.long` 张量，形状 `[F]`，各域在合并表中的起始行号 |

`forward(feat_ids, feat_vals=None)`：

- `feat_ids`：形状 `[B, F]` 的整数张量，第 `j` 列取值在 `[0, field_dims[j])`
- `feat_vals`：形状 `[B, F]` 的浮点张量或 `None`（`None` 表示所有特征值均为 1）
- 返回形状 `[B]` 的原始 logit（不过 sigmoid）

## 必须正确处理的情况

- **初始化不能用 `nn.Embedding` 默认的 `N(0, 1)`，也不能把 `emb` 全置 0**：
  - 默认 `N(0, 1)` 下交叉项方差为 `C(F, 2) · dim · σ^4`，47 个域、`dim=16` 时初始标准差超过 130，logit 直接飙到 ±100～300 导致梯度饱和；
  - 若把 `emb` 全初始化为 0，由于 `∂<v_i, v_j>/∂v_i = v_j = 0`，二阶隐向量将永远学不出梯度（鞍点）。
- `feat_vals` 不为 `None` 时，一阶项和二阶交叉项都要乘上对应的特征值。
- `B = 1` 或 `F = 1` 时返回形状仍为 `[B]`（`F = 1` 时二阶交叉项为 0）。

## 不要求

- 输出过 sigmoid、损失函数、训练循环

## 检验方式

- 检查多特征域下新建模型的初始 logit 尺度，以及反向传播时 `emb` 的梯度非零。
- 与按定义写的两重循环（含浮点 `feat_vals`）逐样本对比。
- 与参考实现在相同随机权重下对比。
