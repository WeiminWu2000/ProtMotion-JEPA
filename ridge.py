"""Coordinate-only regularized displacement regression."""

import torch
from common import save, np, sha, Path
from fit import dataset, check_lock, rms, bypath


def design(x):
    return x.flatten(1)


def predict_ridge(x, state):
    return x[:, -1] + (
        (design(x) - state["mean"]) @ state["W"] + state["bias"]
    ).reshape(-1, 214, 3)


if __name__ == "__main__":
    check_lock()
    train, _, stats = dataset("train")
    val, n, _ = dataset("val", stats)
    x = design(train[0]).double()
    y = (train[2] - train[0][:, -1]).flatten(1).double()
    mean = x.mean(0)
    bias = y.mean(0)
    x -= mean
    y -= bias
    # Solve in the dual, with a shared decomposition across ridge strengths.
    K = x @ x.T
    s, u = torch.linalg.eigh(K)
    a = u.T @ y
    cross = (design(val[0]).double() - mean) @ x.T @ u
    scores = {}
    for alpha in np.logspace(-1, 6, 15):
        pred = val[0][:, -1] + (cross @ (a / (s[:, None] + alpha)) + bias).reshape(
            -1, 214, 3
        )
        scores[str(float(alpha))] = float(bypath(rms(pred, val[2]), n).mean())
        print(alpha, scores[str(float(alpha))], flush=True)
    alpha = float(min(scores, key=scores.get))
    W = x.T @ (u @ (a / (s[:, None] + alpha)))
    state = dict(mean=mean.float(), bias=bias.float(), W=W.float())
    v = float(bypath(rms(predict_ridge(val[0], state), val[2]), n).mean())
    assert abs(v - min(scores.values())) < 1e-5
    file = "runs/bench/ridge.pt"
    torch.save(state, file)
    save(
        "benchmark/ridge.json",
        dict(
            validation=v,
            alpha=alpha,
            grid=scores,
            files={file: sha(file)},
            source=sha(__file__),
        ),
    )
