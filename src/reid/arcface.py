"""A small ArcFace projection head trained on top of frozen features.

The backbone stays frozen (we have no GPU); only a linear projection is
learned, using the gallery images of the known individuals. ArcFace adds an
angular margin ``m`` to the angle between an embedding and its own class
centre, which pulls photos of the same animal together and pushes different
animals apart on the unit sphere.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


class ArcFaceHead(torch.nn.Module):
    def __init__(self, in_dim: int, n_classes: int, emb_dim: int = 256, s: float = 30.0, m: float = 0.3):
        super().__init__()
        self.proj = torch.nn.Linear(in_dim, emb_dim)
        self.centres = torch.nn.Parameter(torch.randn(n_classes, emb_dim) * 0.01)
        self.s, self.m = s, m

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proj(F.normalize(x, dim=1)), dim=1)

    def logits(self, x: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        cos = self.embed(x) @ F.normalize(self.centres, dim=1).T
        if y is None:
            return self.s * cos
        theta = torch.acos(cos.clamp(-1 + 1e-6, 1 - 1e-6))
        target = torch.cos(theta + self.m)
        onehot = F.one_hot(y, cos.shape[1]).bool()
        return self.s * torch.where(onehot, target, cos)


def train_arcface(feats: np.ndarray, labels: np.ndarray, epochs: int = 150, lr: float = 3e-3,
                  weight_decay: float = 1e-3, emb_dim: int = 256, seed: int = 0, dropout: float = 0.2) -> ArcFaceHead:
    torch.manual_seed(seed)
    classes, y = np.unique(labels, return_inverse=True)
    x = torch.from_numpy(feats).float()
    y = torch.from_numpy(y).long()
    head = ArcFaceHead(x.shape[1], len(classes), emb_dim=emb_dim)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(x), generator=g)
        for i in range(0, len(x), 256):
            idx = perm[i:i + 256]
            xb = F.dropout(x[idx], p=dropout, training=True)
            loss = F.cross_entropy(head.logits(xb, y[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    return head.eval()


@torch.no_grad()
def project(head: ArcFaceHead, feats: np.ndarray) -> np.ndarray:
    return head.embed(torch.from_numpy(feats).float()).numpy()
