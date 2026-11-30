# DeepFM

建议用时：15 分钟

## 要实现什么

在 `deepfm.py` 中实现多域特征下的 `DeepFM(nn.Module)`（Guo et al., 2017）。每个样本有 `F` 个特征域，各域词表大小为 `field_dims = [V_0, ..., V_{F-1}]`（全离散/分桶特征设定，特征值均取 1）。输出未过 sigmoid 的原始 logit：

```
ŷ = ŷ_FM + ŷ_DNN
ŷ_FM = w0 + Σ_i w_i + Σ_{i<j} <v_i, v_j>
```

- **FM 部分**：`w_i` 是第 `i` 个域被激活特征的一阶权重，`v_i` 是它的 `dim` 维隐向量。二阶交叉项必须用线性复杂度 `O(F · dim)` 的化简写法。
- **DNN 部分**：一个多层感知机，输入是该样本全部特征域的 `dim` 维隐向量依次拼接（**与 FM 二阶部分共享同一张 Embedding 表 `emb`，这是 DeepFM 相对 Wide & Deep 的核心改进**）。

## 接口

构造：`DeepFM(field_dims, dim=16, hidden=64)`

参数与 Buffer 名（测试按名字读写权重，必须一致；不能给两个分支各建一张 Embedding 表）：

| 名称 | 类型与定义 |
| --- | --- |
| `w0` | `nn.Parameter`，形状 `[1]`，初始化为 0 |
| `linear` | `nn.Embedding(sum(field_dims), 1)`，一阶权重，初始化为 0 |
| `emb` | `nn.Embedding(sum(field_dims), dim)`，共享隐向量表，做小方差非零随机初始化 |
| `dnn` | `nn.Sequential(nn.Linear(len(field_dims) * dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))` |
| `offsets` | `register_buffer` 注册的 `torch.long` 张量，形状 `[F]`，各域起始行号 |

`forward(feat_ids)`：`feat_ids` 是形状 `[B, F]` 的整数张量（第 `j` 列取值 `[0, field_dims[j])`），返回形状 `[B]` 的原始 logit（不过 sigmoid）。

## 必须正确处理的情况

- `emb` 不能用 `nn.Embedding` 默认的 `N(0, 1)`（否则多特征域下 FM 二阶交叉项初始标准差会飙到上百），也不能全初始化为 0（否则二阶交叉项无梯度且对称性无法打破）。
- `B = 1` 或 `F = 1` 时返回形状仍为 `[B]`。

## 不要求

- 连续特征值的加权处理（见 `fm`）
- 损失函数与训练循环

## 检验方式

- 检查多特征域下新建模型的初始 logit 尺度，以及反向传播后 `emb` 梯度非零。
- FM 部分按定义用两重循环逐样本计算，DNN 部分取出权重手算，二者相加后对比。
- 与参考实现在相同权重下对比。
