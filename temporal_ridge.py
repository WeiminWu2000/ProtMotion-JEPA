"""Coordinate ridge with a shared temporal prior and optional frozen latent features."""

from fit import torch, dataset, rms, bypath, check_lock
from common import np, sha, save, read
from train_bench import codes


def encode(data, variant):
    x = data[0].flatten(2).double()
    z = codes(data, variant).flatten(1).double()
    return x, z


def forecast(data, state):
    x, z = encode(data, state["variant"])
    centered = x - state["mean"]
    pred = state["bias"] + torch.einsum("ntd,t->nd", centered, state["prior"])
    pred += centered.flatten(1) @ state["W"] + (z - state["zmean"]) @ state["V"]
    return pred.view(-1, 214, 3)


def fit():
    check_lock()
    tr, _, stats = dataset("train")
    val, n, _ = dataset("val", stats)
    x = tr[0].flatten(2).double()
    mean = x.mean(0)
    y = tr[2].flatten(1).double()
    bias = y.mean(0)
    x -= mean
    y -= bias
    # One shared set of eight coefficients estimated from all training residues.
    xx = x.transpose(1, 2).reshape(-1, 8)
    prior = torch.linalg.solve(xx.T @ xx, xx.T @ y.reshape(-1))
    residual = y - torch.einsum("ntd,t->nd", x, prior)
    vx = val[0].flatten(2).double() - mean
    offset = bias + torch.einsum("ntd,t->nd", vx, prior)
    X = x.flatten(1)
    H = vx.flatten(1)
    s, u = torch.linalg.eigh(X @ X.T)
    A = u.T @ residual
    cross = H @ X.T @ u
    print("prior", prior, flush=True)
    for variant in ["plain", "control", "future"]:
        key = "temporal_" + variant
        z = codes(tr, variant).flatten(1).double()
        zm = z.mean(0)
        Z = z - zm
        vz = codes(val, variant).flatten(1).double() - zm
        G = u.T @ Z
        best = float("inf")
        trials = []
        for alpha in [300.0, 1000.0, 3000.0, 10000.0, 30000.0, 100000.0]:
            D = (s[:, None] + alpha).reciprocal()
            base = offset + cross @ (D * A)
            adj = vz - cross @ (D * G)
            normal = G.T @ (D * G)
            rhs = G.T @ (D * A)
            # Exact block elimination, equivalent to fitting [X, scale * Z].
            for scale in [0.0] if variant == "plain" else [0.25, 1.0, 4.0, 16.0]:
                V = (
                    torch.linalg.solve(
                        normal + torch.eye(64, dtype=normal.dtype) / scale**2, rhs
                    )
                    if scale
                    else torch.zeros_like(rhs)
                )
                pred = (base + adj @ V).view(-1, 214, 3)
                score = float(bypath(rms(pred, val[2]), n).mean())
                trials.append([alpha, scale, score])
                if score < best:
                    best = score
                    chosen = [alpha, scale]
                    state = dict(
                        mean=mean,
                        bias=bias,
                        prior=prior,
                        V=V,
                        zmean=zm,
                        variant=variant,
                    )
                    beta = D * (A - G @ V)
        state["W"] = X.T @ (u @ beta)
        exact = float(bypath(rms(forecast(val, state), val[2]), n).mean())
        assert abs(best - exact) < 1e-7
        path = "runs/bench/" + key + ".pt"
        torch.save(state, path)
        print(key, chosen, best, flush=True)
        save(
            "benchmark/" + key + ".json",
            dict(
                validation=best,
                alpha_scale=chosen,
                trials=trials,
                files={path: sha(path)},
                source=sha(__file__),
            ),
        )


if __name__ == "__main__":
    fit()
