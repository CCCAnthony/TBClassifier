from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class MLPProjector(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 512, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=1)


class SCANHead(nn.Module):
    def __init__(self, in_dim: int, num_clusters: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, num_clusters)

    def forward(self, x):
        return self.linear(x)


class CCModel(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, proj_dim: int, num_clusters: int):
        super().__init__()
        self.projector = MLPProjector(in_dim, hidden_dim, proj_dim)
        self.cluster_head = nn.Sequential(
            nn.Linear(proj_dim, num_clusters),
        )

    def forward(self, x):
        z = self.projector(x)
        logits = self.cluster_head(z)
        return z, logits


class GraphEncoder(nn.Module):
    """Small GraphSAGE-style encoder without torch-geometric."""
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.lin1_self = nn.Linear(in_dim, hidden_dim)
        self.lin1_nei = nn.Linear(in_dim, hidden_dim)
        self.lin2_self = nn.Linear(hidden_dim, out_dim)
        self.lin2_nei = nn.Linear(hidden_dim, out_dim)

    @staticmethod
    def aggregate(x, edge_index):
        src, dst = edge_index
        agg = torch.zeros_like(x)
        agg.index_add_(0, dst, x[src])
        deg = torch.zeros(x.size(0), device=x.device, dtype=x.dtype)
        deg.index_add_(0, dst, torch.ones_like(dst, dtype=x.dtype))
        return agg / deg.clamp_min(1.0).unsqueeze(1)

    def forward(self, x, edge_index):
        n1 = self.aggregate(x, edge_index)
        h = F.relu(self.lin1_self(x) + self.lin1_nei(n1))
        n2 = self.aggregate(h, edge_index)
        z = self.lin2_self(h) + self.lin2_nei(n2)
        return F.normalize(z, dim=1)
