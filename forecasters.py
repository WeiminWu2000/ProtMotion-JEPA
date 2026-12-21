"""Direct eight-frame forecasters for a fixed, CORE-aligned protein."""

import torch
from torch import nn
from torch.nn import functional as F
import numpy as np


def reference():
    return torch.from_numpy(np.load("reference.npy"))


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o))


class TemporalTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("ref", reference())
        self.input = nn.Linear(642 + 8, 128)
        self.position = nn.Parameter(torch.randn(1, 8, 128) * 0.02)
        self.blocks = nn.Sequential(
            *[
                nn.TransformerEncoderLayer(
                    128,
                    4,
                    256,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(2)
            ]
        )
        self.output = nn.Sequential(nn.LayerNorm(128), mlp(128, 256, 642))

    def forward(self, x, z):
        h = (
            self.input(torch.cat([((x - self.ref) / 10).flatten(2), z], -1))
            + self.position
        )
        return x[:, -1] + self.output(self.blocks(h)[:, -1]).reshape(-1, 214, 3)


def norm(v):
    return (v.square().sum(-1) + 1e-8).sqrt()


class EGNNLayer(nn.Module):
    """Invariant scalar messages, equivariant relative-position updates."""

    def __init__(self):
        super().__init__()
        self.edge = mlp(24 * 2 + 3, 32, 24)
        self.coord = mlp(24, 16, 1)
        self.update = mlp(48, 48, 24)
        self.norm = nn.LayerNorm(24)

    def forward(self, s, v, p, adj, attrs):
        rel = p[:, adj] - p.unsqueeze(2)
        dist = norm(rel)[..., None]
        src = s.unsqueeze(2).expand(-1, -1, adj.size(1), -1)
        m = self.edge(torch.cat([src, s[:, adj], dist / 6, attrs], -1))
        p = p + (self.coord(m) * rel).mean(2)
        return self.norm(s + self.update(torch.cat([s, m.mean(2)], -1))), v, p


class GVP(nn.Module):
    """Channel mixing on vectors, scalar processing of norms and scalar vector gates."""

    def __init__(self, si, vi, so, vo):
        super().__init__()
        hidden = max(vi, vo)
        self.vh = nn.Linear(vi, hidden, bias=False)
        self.vo = nn.Linear(hidden, vo, bias=False)
        self.s = nn.Linear(si + hidden, so)
        self.gate = nn.Linear(so, vo)

    def forward(self, s, v):
        hidden = self.vh(v.transpose(-1, -2))
        h = F.silu(self.s(torch.cat([s, norm(hidden.transpose(-1, -2))], -1)))
        return h, self.vo(hidden).transpose(-1, -2) * self.gate(h).sigmoid()[..., None]


class GVPLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.message = GVP(51, 5, 24, 4)
        self.update = GVP(48, 8, 24, 4)
        self.norm = nn.LayerNorm(24)

    def forward(self, s, v, p, adj, attrs):
        rel = (p[:, adj] - p.unsqueeze(2)) / 6
        src = s.unsqueeze(2).expand(-1, -1, adj.size(1), -1)
        m, w = self.message(
            torch.cat([src, s[:, adj], norm(rel)[..., None], attrs], -1),
            torch.cat([v[:, adj], rel.unsqueeze(-2)], -2),
        )
        ds, dv = self.update(
            torch.cat([s, m.mean(2)], -1), torch.cat([v, w.mean(2)], -2)
        )
        return self.norm(s + ds), v + dv, p


class ProteinGraph(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        ref = reference()
        self.register_buffer("ref", ref)
        dist = torch.cdist(ref, ref)
        adj = dist.argsort(1)[:, 1:7]
        self.register_buffer("adj", adj)
        ii = torch.arange(214)[:, None]
        self.register_buffer(
            "attributes", torch.stack([dist[ii, adj] / 6, (adj - ii).float() / 214], -1)
        )
        self.residue = nn.Parameter(torch.randn(214, 12) * 0.1)
        self.global_context = mlp(64, 24, 8)
        self.node = mlp(12 + 8 + 8 + 9, 48, 24)
        self.layers = nn.ModuleList(
            [(EGNNLayer if kind == "egnn" else GVPLayer)() for _ in range(2)]
        )
        self.vectors = nn.Linear(11, 4, bias=False)
        self.readout = mlp(24, 48, 15 if kind == "gvp" else 11)
        if kind == "egnn":
            del self.vectors

    def forward(self, x, z):
        # Gram-Schmidt on three reference chords. The frame co-transforms
        # with the protein under rotations, reflections and translations.
        ref = self.ref
        vectors = ref[[20, 90, 175]] - ref[[5, 58, 140]]
        a = F.normalize(vectors[0], dim=0)
        b = F.normalize(vectors[1] - (vectors[1] @ a) * a, dim=0)
        c = F.normalize(vectors[2] - (vectors[2] @ a) * a - (vectors[2] @ b) * b, dim=0)
        basis = torch.stack([a, b, c])
        p = x[:, -1]
        offsets = torch.cat(
            [(x[:, :7] - p[:, None]), ((p - ref) / 5)[:, None]], 1
        ).transpose(1, 2)
        axes = basis.expand(len(x), 214, 3, 3)
        v0 = torch.cat([offsets, axes], 2)
        local = (offsets[:, :, [0, 6, 7]] @ basis.T).flatten(2)
        context = self.global_context(z.flatten(1))[:, None].expand(-1, 214, -1)
        s = self.node(
            torch.cat(
                [self.residue.expand(len(x), -1, -1), context, norm(offsets), local], -1
            )
        )
        v = (
            self.vectors(v0.transpose(-1, -2)).transpose(-1, -2)
            if self.kind == "gvp"
            else None
        )
        attrs = self.attributes.expand(len(x), -1, -1, -1)
        for layer in self.layers:
            s, v, p = layer(s, v, p, self.adj, attrs)
        if v is not None:
            v0 = torch.cat([v0, v], 2)
        return p + (self.readout(s)[..., None] * v0).sum(2)


def model(kind):
    assert kind in ("transformer", "egnn", "gvp")
    return TemporalTransformer() if kind == "transformer" else ProteinGraph(kind)
