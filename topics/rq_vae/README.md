# RQ-VAE：残差量化

建议用时：15 分钟

## 要实现什么

在 `rq_vae.py` 中实现 `ResidualQuantizer(nn.Module)`，即 RQ-VAE 中间的残差量化部分。TIGER（Rajput et al., 2023）用它把 item 的向量变成一串离散的码（语义 ID）。

共有 `num_levels` 层，每层有一个独立的码本，码本里有 `codebook_size` 个 `dim` 维的码字。对输入向量 `z`：

```
r_1 = z
对第 l 层（l = 1 … num_levels）：
    c_l = 第 l 层码本中与 r_l 的欧氏距离最小的码字的编号
    e_l = 第 l 层码本的第 c_l 个码字
    r_{l+1} = r_l − e_l
```

`(c_1, …, c_L)` 就是这个向量的语义 ID，量化结果是各层码字之和 `Σ_l e_l`。

损失（`sg` 表示停止梯度，`mse` 表示对全部元素取平均的均方误差）：

```
loss = Σ_l [ mse(sg[r_l], e_l) + beta × mse(r_l, sg[e_l]) ]
```

前一项更新码本，后一项（commitment loss）约束输入。各层的损失相加，不取平均。

## 关键工程与梯度要求

1. **距离计算的空间复杂度**：必须用平方和展开 `||r||² + ||e||² - 2 r·eᵀ` 计算 `[B, codebook_size]` 的距离矩阵，**不能用 `r.unsqueeze(1) - e.unsqueeze(0)` 这种 `[B, codebook_size, dim]` 的三维广播**（大 batch、大码本下会直接显存/内存溢出）。
2. **码本初始化**：`nn.Embedding` 默认的 `N(0, 1)` 使每个码字初始模长高达 `sqrt(dim)`，而后续层量化的是逐层缩小的残差，过大初始化极易导致码本坍缩。需要对每层码本做小范围随机初始化（如 `uniform_(-1/K, 1/K)` 或 `normal_(std=0.02)`；不能全初始化成相同值，否则所有样本只会命中第 0 号码字）。
3. **直通估计与层间梯度隔离**：
   - 返回的 `z_q` 数值上等于 `Σ_l e_l`，但反向传播时 `z_q` 对 `z` 的梯度等同于恒等映射，且 `z_q` 不向码本传梯度。
   - 计算下一层残差 `r_{l+1} = r_l - e_l` 时必须断开 `e_l` 对本层码本的梯度，保证每层码本只从本层损失项获得梯度。

## 接口

构造：`ResidualQuantizer(num_levels, codebook_size, dim, beta=0.25)`

参数名（测试按名字读写权重，必须一致）：

| 属性 | 定义 |
| --- | --- |
| `codebooks` | `nn.ModuleList`，含 `num_levels` 个 `nn.Embedding(codebook_size, dim)` |

`forward(z)`：`z` 是形状 `[B, dim]` 的张量，返回 `(z_q, loss, codes)`：

- `z_q`：形状 `[B, dim]`
- `loss`：标量张量
- `codes`：形状 `[B, num_levels]` 的整数张量（`torch.long`），第 `l` 列是第 `l` 层的码字编号

## 不要求

- 编码器、解码器和重构损失
- 用 k-means 初始化码本、Sinkhorn 均衡分配、指数滑动平均更新、语义 ID 冲突消解

## 检验方式

- 检查新建量化器的码本初始尺度与码字多样性。
- 逐样本、逐层、逐码字按定义循环计算，对比码、量化结果和损失。
- 按定义手工推出损失对 `z` 和对各层码本的梯度，与自动求导的结果对比。
- 大 batch、大码本下的限内存子进程测试（拦截三维广播）。
- 与参考实现在相同权重下对比。
