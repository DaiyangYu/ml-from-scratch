# Wide & Deep

建议用时：12 分钟

## 要实现什么

在 `wide_deep.py` 中实现 Google 原论文（Cheng et al., 2016）的 `WideAndDeep(nn.Module)`，输出点击率预估的原始 logit：

- **Wide 部分（记忆）**：输入原始离散特征及人工构造的交叉离散特征 ID `wide_ids`（共 `F_wide` 个域，词表大小列表为 `wide_field_dims`），实质上就是一个多域稀疏逻辑回归（见 `sparse_lr`）。
- **Deep 部分（泛化）**：输入细粒度离散特征 ID `deep_ids`（共 `F_deep` 个域，词表大小列表为 `deep_field_dims`），经同一张 Embedding 表查表展平；若存在连续数值特征 `dense_x`（维度 `dense_dim`），将其与展平的 Embedding 向量拼接（**注意：原论文中连续数值特征进入 Deep 侧，而不是放进 Wide 侧**），再送入多层感知机。
- 两部分的线性输出加上全局偏置合成一个原始 logit（不过 sigmoid），联合训练。

## 接口

构造：`WideAndDeep(wide_field_dims, deep_field_dims, dense_dim=0, emb_dim=16, hidden=64)`

参数与 Buffer 名（测试按名字读写权重，必须一致）：

| 名称 | 类型与定义 |
| --- | --- |
| `w0` | `nn.Parameter`，形状 `[1]`，初始化为 0 |
| `wide_linear` | `nn.Embedding(sum(wide_field_dims), 1)`，Wide 侧权重，初始化为 0 |
| `wide_offsets` | `register_buffer` 注册的 `torch.long` 张量，形状 `[F_wide]` |
| `emb` | `nn.Embedding(sum(deep_field_dims), emb_dim)`，Deep 侧 Embedding，做小方差随机初始化 |
| `deep_offsets` | `register_buffer` 注册的 `torch.long` 张量，形状 `[F_deep]` |
| `deep` | `nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))`，其中 `in_dim` 需要结合 `deep_field_dims`、`emb_dim` 与 `dense_dim` 自己确定 |

`forward(wide_ids, deep_ids, dense_x=None)`：

- `wide_ids`：`[B, F_wide]` 的整数张量
- `deep_ids`：`[B, F_deep]` 的整数张量
- `dense_x`：`dense_dim > 0` 时为 `[B, dense_dim]` 的浮点张量，`dense_dim == 0` 时为 `None`
- 返回 `[B]` 的原始 logit（不过 sigmoid）

## 必须正确处理的情况

- `wide_linear` 初始化为 0，`emb` 做小方差非零初始化，避免多域场景下初始 logit 过大。
- `dense_dim == 0`（无连续特征）与 `dense_dim > 0`（连续特征按在展平 Embedding **之后**的顺序拼接进入 `deep`）都要正确。
- `B = 1` 时返回形状仍为 `[1]`。

## 不要求

- 人工交叉特征本身的构造过程
- Wide 侧使用 FTRL、Deep 侧使用 AdaGrad 的双优化器训练循环

## 检验方式

- 检查新建模型的初始输出尺度。
- 取出各层权重，按结构逐样本手算（含无 `dense_x` 与有 `dense_x` 两种情况）后对比。
- 与参考实现在相同权重下对比。
