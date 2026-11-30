# SASRec：自注意力序列推荐

建议用时：20 分钟

## 要实现什么

在 `sasrec.py` 中实现 `SASRec(nn.Module)`（Kang & McAuley, 2018）：把用户的行为序列编码成每个位置上的表示，位置 `t` 的表示只依赖位置 `t` 及之前的**真实** item，用来预测下一个 item。

结构：item 向量加上可学习的位置向量，依次经过若干个 Transformer Block，最后过一次 LayerNorm。

Transformer Block 不需要重写，`sasrec_given.py` 已经提供，骨架里已经导入：

- `EncoderBlock(d_model, num_heads, d_ff)`：Pre-LN 的编码器块，不含 dropout。
- 调用方式 `block(x, mask)`：`x` 形状 `[B, L, d_model]`；`mask` 中取值为 0（或 `False`）的位置表示该查询不能看到该键，非 0（或 `True`）表示可以看到，形状可以广播到 `[B, heads, L, L]`；`mask=None` 表示全部可见。

## 接口

构造：`SASRec(num_items, max_len=50, dim=64, num_heads=4, num_layers=2)`

参数名（测试按名字读写权重，必须一致）：

| 属性 | 定义 |
| --- | --- |
| `item_emb` | `nn.Embedding(num_items + 1, dim, padding_idx=0)`，item 的 id 从 1 开始，0 留给 padding |
| `pos_emb` | `nn.Embedding(max_len, dim)`，序列的第 `t` 个位置（从 0 开始）用第 `t` 行 |
| `blocks` | `nn.ModuleList`，包含 `num_layers` 个 `EncoderBlock(dim, num_heads, 4 * dim)` |
| `ln` | `nn.LayerNorm(dim)`，作用在最后一个 Block 的输出上 |

初始化要求：

- `item_emb` 和 `pos_emb` 都需要做小方差随机初始化（避免 `dim=64` 下默认 `N(0, 1)` 使点积初始标准差放大 `sqrt(dim) = 8` 倍），**同时必须保证 `item_emb.weight[0]` 仍为全零向量**（注意：直接调用 `nn.init.normal_(item_emb.weight, ...)` 会把 `padding_idx=0` 那一行也覆盖成非零随机数，且反向传播不会更新它）。

方法：

- `forward(seq)`：`seq` 是形状 `[B, L]` 的整数张量，`L <= max_len`，序列在左侧用 `0` 补齐。返回形状 `[B, L, dim]`，即经过最后的 `ln` 之后各位置的表示。
- `score(seq, cand_items)`：`cand_items` 是形状 `[B, K]` 的候选 item id。用序列最后一个位置的表示与每个候选 item 的向量做点积，返回形状 `[B, K]` 的分数。候选 item 的向量取自 `item_emb`。

## 因果与左侧 Padding 的处理

1. **注意力掩码（核心易错点）**：
   - 真实行为位置 `t`（`seq[:, t] != 0`）**只能看到 `s <= t` 且 `seq[:, s] != 0` 的真实键**，绝对不能看到左侧的 padding 键（即使把 padding 位置的输入置零，`LayerNorm` 和 `Wk, Wv` 仍带有偏置且 `exp(q·k) > 0`，不屏蔽 padding 键会导致短序列高比例注意力权重泄漏到 padding 上）。
   - 同时要注意：左侧 padding 位置自身的查询如果一个键都看不到，整行全为 `-inf` 会使 `softmax` 产生 `NaN`（且反向传播中 `0 * NaN` 仍是 `NaN`）。需要让 padding 查询至少能看到一个合法位置（例如对角线自身），从而彻底避免 `NaN`。
2. **Padding 隐状态置零**：在进入第一个 Block 之前，以及每个 Block 的输出上，把 `seq == 0` 位置的隐状态置零（最后的 `ln` 之后不再置零）。

## 必须正确处理的情况

- 位置 `t` 的输出不受位置 `t` 之后的 item 影响。
- 真实行为位置的表示不受左侧 padding 位置（例如改动各层 `Wk.bias` / `Wv.bias` 在 padding 键上的响应）污染。
- 序列左侧有 padding 时，前向输出和反向传播梯度都不能出现 `NaN`。

## 不要求

- 重写 Transformer Block
- dropout、损失函数、负采样、训练

## 检验方式

- 检查新建模型的初始打分尺度以及 `item_emb.weight[0]` 全零。
- 修改序列后面的 item，检查前面位置的输出不变。
- 验证单真实元素带左侧 padding 时，注意力完全集中在该真实元素自身（不被左侧 padding 稀释），且前向/反向均无 `NaN`。
- 与参考实现在相同权重下对比。
