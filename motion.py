"""State-dependent temporal filtering of the eight observed structures."""

from common import read, save, sha, np, Path
from fit import torch, dataset, split, rms, bypath, check_lock
from linear_jepa import fit_projection


def data_for(train_ids=None, held=None):
    if train_ids is None:
        tr, _, st = dataset("train")
        va, n, _ = dataset("val", st)
        return tr, va, n, st
    original = split["train"]
    try:
        split["train"] = train_ids
        tr, _, st = dataset("train")
        split["train"] = held
        va, n, _ = dataset("train", st)
    finally:
        split["train"] = original
    return tr, (*va[:3], None), n, st


def features(tr, other, mode):
    if mode == "coords":
        x = tr[0].flatten(2).double()
        v = other[0].flatten(2).double()
        mu = x[:, -1].mean(0)
        _, w = torch.linalg.eigh((x[:, -1] - mu).T @ (x[:, -1] - mu))
        w = w.flip(1)[:, :8]
    else:
        state = fit_projection(tr, mode == "future")
        x = tr[1].flatten(2).double()
        v = other[1].flatten(2).double()
        mu = state["mean"].double()
        w = state["encoder"].double().flip(1)
    z = (x - mu) @ w
    scale = z[:, -1].std(0)
    return z / scale, (v - mu) @ w / scale


def gate(z, kind):
    # Coarse state is inferred only from observed structures.
    t = z[:, -3:, 0].mean(1)
    one = torch.ones_like(t)[:, None]
    if kind == "constant":
        return one
    if kind == "linear":
        return torch.cat([one, t[:, None]], 1)
    centers = torch.linspace(-2, 2, 9, dtype=z.dtype)
    r = torch.exp(-0.5 * ((t[:, None] - centers) / 0.38) ** 2)
    if kind == "rbf":
        return torch.cat([one, r], 1)
    return torch.cat([one, r, z[:, -3:, 1:4].mean(1)], 1)


def spatial(x, mode):
    if mode == "global":
        return None
    if mode == "position":
        a = x[:, -1]
    if mode == "fluctuation":
        a = x[:, -1] - x[:, 0]
    if mode == "velocity":
        a = x[:, -1] - x[:, -2]
    if mode == "chain":
        a = torch.eye(214, dtype=x.dtype).diff(dim=0)
        return torch.kron(
            torch.linalg.eigh(a.T @ a).eigenvectors.contiguous(),
            torch.eye(3, dtype=x.dtype),
        )
    return torch.linalg.eigh(a.T @ a).eigenvectors.flip(1)


def design(g, x):
    return torch.einsum("ng,ntd->ndgt", g, x).flatten(2)


def prior_fit(x, y, g, bounds):
    # Pool normal equations over output coordinates within each spectral band.
    weights = []
    for i, j in zip(bounds, bounds[1:]):
        base = torch.einsum("nti,nsi->nts", x[:, :, i:j], x[:, :, i:j])
        cross = torch.einsum("nti,ni->nt", x[:, :, i:j], y[:, i:j])
        A = torch.einsum("nts,ng,nh->gths", base, g, g).reshape(8 * g.size(1), -1)
        b = (g.T @ cross).flatten()
        A.diagonal().add_(1e-4 * len(x) * (j - i))
        weights.append(torch.linalg.solve(A, b).view(-1, 8))
    return weights


def prior_apply(x, g, bounds, weights):
    return torch.cat(
        [
            torch.einsum("nt,ntd->nd", g @ w, x[:, :, i:j])
            for w, i, j in zip(weights, bounds, bounds[1:])
        ],
        1,
    )


def spectrum(x, y, v, mode):
    U = spatial(x, mode)
    if U is None:
        return x, y, v, None, [0, 642]
    bounds = (
        [0, 1, 4, 12, 32, 80, 160, 320, 500, 642]
        if mode != "chain"
        else [0, 3, 9, 24, 60, 150, 300, 480, 642]
    )
    return x @ U, y @ U, v @ U, U, bounds


def center(tr, va):
    x = tr[0].flatten(2).double()
    y = tr[2].flatten(1).double()
    mu = x.mean(0)
    bias = y.mean(0)
    return x - mu, y - bias, va[0].flatten(2).double() - mu, mu, bias


def screen():
    check_lock()
    tr, va, n, st = data_for()
    x, y, v, mu, bias = center(tr, va)
    codes = {m: features(tr, va, m) for m in ["coords", "control", "future"]}
    scores = {}
    for space in ["global", "position", "velocity", "fluctuation", "chain"]:
        a, b, c, U, bounds = spectrum(x, y, v, space)
        for mode, (z, vz) in codes.items():
            for kind in ["constant", "linear", "rbf", "multi"]:
                if kind == "constant" and mode != "coords":
                    continue
                g, h = gate(z, kind), gate(vz, kind)
                w = prior_fit(a, b, g, bounds)
                pred = prior_apply(c, h, bounds, w)
                pred = bias + (pred @ U.T if U is not None else pred)
                value = float(bypath(rms(pred.view(-1, 214, 3), va[2]), n).mean())
                scores["/".join([space, mode, kind])] = value
                print(space, mode, kind, value, flush=True)
    save("advance/filter_screen.json", scores)


if __name__ == "__main__":
    screen()
