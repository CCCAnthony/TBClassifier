from __future__ import annotations

import torch
import torch.nn.functional as F


def nt_xent(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    """Symmetric in-batch InfoNCE between matching rows of two views."""
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    logits = z1 @ z2.T / temperature
    labels = torch.arange(z1.size(0), device=z1.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def scan_loss(anchor_logits: torch.Tensor, neighbor_logits: torch.Tensor, entropy_weight: float = 2.0):
    """
    SCAN-style neighbor consistency + entropy balance.
    Positive pairs are mined nearest neighbors in a fixed feature space.
    """
    pa = F.softmax(anchor_logits, dim=1)
    pn = F.softmax(neighbor_logits, dim=1)
    similarity = torch.sum(pa * pn, dim=1).clamp_min(1e-8)
    consistency = -torch.log(similarity).mean()

    mean_p = pa.mean(dim=0).clamp_min(1e-8)
    entropy = -torch.sum(mean_p * torch.log(mean_p))
    loss = consistency - entropy_weight * entropy
    return loss, consistency.detach(), entropy.detach()


def cluster_contrastive_loss(q1: torch.Tensor, q2: torch.Tensor, temperature: float = 1.0):
    """
    Contrastive Clustering-style cluster-level contrast:
    each cluster column in view 1 matches the same cluster column in view 2.
    """
    c1 = F.normalize(q1.T, dim=1)
    c2 = F.normalize(q2.T, dim=1)
    logits = c1 @ c2.T / temperature
    labels = torch.arange(c1.size(0), device=c1.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def balance_entropy(q: torch.Tensor) -> torch.Tensor:
    p = q.mean(dim=0).clamp_min(1e-8)
    return -torch.sum(p * torch.log(p))
