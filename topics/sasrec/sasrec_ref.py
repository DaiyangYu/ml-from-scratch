"""SASRec 的参考实现。手写时不要看；写完后用 `uv run drill diff sasrec --ref` 对照。"""

import torch
import torch.nn as nn

from sasrec_given import EncoderBlock


class SASRec(nn.Module):
    def __init__(self, num_items, max_len=50, dim=64, num_heads=4, num_layers=2):
        super().__init__()
        self.item_emb = nn.Embedding(num_items + 1, dim, padding_idx=0)  # 0 留给 padding
        self.pos_emb = nn.Embedding(max_len, dim)
        # Transformer / 序列推荐惯例：用小方差初始化，避免最后与候选 item 点积时方差放大 dim 倍
        nn.init.normal_(self.item_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        # 易错点：nn.init.normal_ 会把 padding_idx=0 那一行也覆盖成随机数，必须手动重新置零
        with torch.no_grad():
            self.item_emb.weight[0].zero_()

        self.blocks = nn.ModuleList([EncoderBlock(dim, num_heads, 4 * dim) for _ in range(num_layers)])
        # Pre-LN 的 Block 输出没有经过归一化，所以堆叠之后要再补一次 LayerNorm
        self.ln = nn.LayerNorm(dim)

    def forward(self, seq):  # seq: [B, L]，左侧 padding，0 是 pad
        B, L = seq.shape
        valid = seq != 0                                       # [B, L]
        keep = valid.unsqueeze(-1)                             # [B, L, 1]
        pos = torch.arange(L, device=seq.device).unsqueeze(0)  # [1, L]
        x = (self.item_emb(seq) + self.pos_emb(pos)) * keep    # [B, L, dim]，padding 位置置零

        # 因果 mask 结合 key padding mask：真实查询 t 只看 s <= t 且非 pad 的键（避免注意力泄漏到 pad 的偏置上）；
        # 并与单位阵取或：真实查询本身已在对角线上不受影响，而左侧 pad 查询至少能看到自身，避免全 -inf 导致 softmax 出 NaN
        causal = torch.tril(torch.ones(L, L, dtype=torch.bool, device=seq.device))
        eye = torch.eye(L, dtype=torch.bool, device=seq.device)
        attn_mask = (causal & valid.view(B, 1, 1, L)) | eye    # [B, 1, L, L]

        for block in self.blocks:
            x = block(x, attn_mask) * keep
        return self.ln(x)  # 位置 t 的输出用来预测第 t + 1 个 item

    def score(self, seq, cand_items):  # cand_items: [B, K]
        # 左侧 padding 保证了最后一个位置一定是最近的一次真实行为
        seq_out = self.forward(seq)[:, -1]    # [B, dim]
        cand_emb = self.item_emb(cand_items)  # [B, K, dim]，候选 item 与序列里的 item 共用一张表
        return (seq_out.unsqueeze(1) * cand_emb).sum(-1)  # [B, K]
