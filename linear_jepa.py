"""Rank-constrained prediction from current to future frozen ESM-IF1 features."""

import torch
from pathlib import Path


def fit_projection(train, future, rank=8, ridge=10.0):
    z = train[1][:, -1].flatten(1).double()
    target = train[3].flatten(1).double() if future else z
    mean = z.mean(0)
    x = z - mean
    y = target - target.mean(0)
    # Solve min ||X W - Y||² / n + ridge ||W||² subject to rank(W)<=rank.
    # The right singular space of L^-1 X'Y/n is the optimal output subspace
    # where L L' = X'X/n + ridge I.
    cov = x.T @ x / len(x)
    cross = x.T @ y / len(x)
    L = torch.linalg.cholesky(cov + ridge * torch.eye(x.size(1), dtype=x.dtype))
    white = torch.linalg.solve_triangular(L, cross, upper=False)
    eigen, v = torch.linalg.eigh(white.T @ white)
    decoder = v[:, -rank:]
    encoder = torch.cholesky_solve(cross @ decoder, L)
    approx = (x @ encoder) @ decoder.T
    scale = approx.square().mean().sqrt()
    assert torch.isfinite(scale) and scale > 1e-6
    error = float((approx - y).square().mean())
    regularizer = float(ridge * encoder.square().sum())
    assert (
        abs(
            error * y.size(1)
            + regularizer
            - float(y.square().sum() / len(x) - eigen[-rank:].sum())
        )
        < 1e-6
    )
    return dict(
        mean=mean.float(),
        encoder=encoder.float(),
        decoder=decoder.float(),
        scale=scale.float(),
        target_mse=error,
        zero_mse=float(y.square().mean()),
    )


def transform(data, state):
    x, z, y, f = data
    flat = z.flatten(2)
    features = (
        ((flat - state["mean"]) @ state["encoder"])
        @ state["decoder"].T
        / state["scale"]
    )
    return x, features.reshape_as(z), y, f


def project(name, data, fit=False):
    dest = Path("runs") / (name + ".pt")
    if fit and not dest.exists():
        state = fit_projection(data, name == "linear_future")
        tmp = dest.with_suffix(".tmp")
        torch.save(state, tmp)
        tmp.replace(dest)
    state = torch.load(dest, map_location="cpu", weights_only=True)
    return transform(data, state)
