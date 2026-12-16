"""RQ-VAE：残差量化。要求见同目录下的 README.md。"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualQuantizer(nn.Module):
    def __init__(self, num_levels, codebook_size, dim, beta=0.25):
        super().__init__()
        self.beta = beta
        self.codebooks = nn.ModuleList([nn.Embedding(codebook_size,dim) for _ in range(num_levels)])
        bound = 1/codebook_size
        for codebook in self.codebooks:
            nn.init.uniform_(codebook.weight,-bound,bound)
    def forward(self, z):  # [B, dim] -> z_q [B, dim], loss 标量, codes [B, num_levels]
        residual = z  # [B, dim]
        quantized = torch.zeros_like(z)  # [B,dim]
        loss = z.new_zeros(())  # ()
        codes = []
        for codebook in self.codebooks:
            weight = codebook.weight  # [K,dim]
            distances = residual.pow(2).sum(dim=1,keepdim=True) + weight.pow(2).sum(dim=1) - 2*residual@weight.T  # [B,K]
            index = distances.argmin(dim=-1)  # [B,]
            e = codebook(index)  # [B,dim]
            loss = loss + F.mse_loss(e,residual.detach()) + self.beta*F.mse_loss(residual,e.detach())
            quantized = quantized+e
            residual = residual - e.detach()
            codes.append(index)  # list of [B,]
        z_q = z + (quantized-z).detach()
        return z_q, loss, torch.stack(codes,dim=-1)

