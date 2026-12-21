"""Select shared coordinate features first, then compare frozen latent targets."""

from adaptive import prepare, trunk, extra
from motion import data_for, torch, bypath, rms, features, save, check_lock


def evaluate(tr, va, n, choices=None):
    x, v, g, k, r, base = prepare(tr, va)
    X, H = trunk(x, g, "dual"), trunk(v, k, "dual")
    z, h = features(tr, va, "coords")

    def score(pred):
        return bypath(rms(pred.reshape(-1, 214, 3), va[2]), n)

    def pair(features, other):
        return features - features.mean(0), other - features.mean(0)

    def solve(a, b, alpha):
        a, b = pair(a, b)
        M = a.T @ a
        M.diagonal().add_(alpha)
        return base + b @ torch.cholesky_solve(a.T @ r, torch.linalg.cholesky(M))

    def coordinate(scale):
        return torch.cat([X, z.flatten(1) * scale], 1), torch.cat(
            [H, h.flatten(1) * scale], 1
        )

    trials = []
    if choices is None:
        for scale in [0, 1, 3, 10, 30]:
            a, b = coordinate(scale)
            for alpha in [1000, 2000, 3000, 5000, 10000]:
                trials.append([float(score(solve(a, b, alpha)).mean()), scale, alpha])
        best, scale, alpha = min(trials)
        print("coordinate", best, scale, alpha, flush=True)
    else:
        scale, alpha = choices["coords"]
    a, b = coordinate(scale)
    a, b = pair(a, b)
    M = a.T @ a
    M.diagonal().add_(alpha)
    L = torch.linalg.cholesky(M)
    coef = torch.cholesky_solve(a.T @ r, L)
    initial = base + b @ coef
    predictions = {"coords": initial}
    selected = {"coords": [scale, alpha]}
    logs = {"coords": trials}
    for mode in ["control", "future"]:
        z0, h0 = features(tr, va, mode)
        trials = []
        best = float("inf")
        for kind in (
            ["mean", "history", "nonlinear"] if choices is None else [choices[mode][0]]
        ):
            Z, V = pair(extra(z0, kind), extra(h0, kind))
            G = a.T @ Z
            D = torch.cholesky_solve(G, L)
            normal = Z.T @ Z - G.T @ D
            rhs = Z.T @ (r - a @ coef)
            for weight in (
                [0, 0.03, 0.1, 0.3, 1, 3, 10] if choices is None else [choices[mode][1]]
            ):
                pred = initial
                if weight:
                    reg = torch.eye(len(normal), dtype=a.dtype) * (alpha / weight**2)
                    pred = initial + (V - b @ D) @ torch.linalg.solve(normal + reg, rhs)
                value = float(score(pred).mean())
                trials.append([value, kind, weight])
                if value < best:
                    best = value
                    selected[mode] = [kind, weight]
                    predictions[mode] = pred
        kind, weight = selected[mode]
        Z, V = extra(z0, kind) * weight, extra(h0, kind) * weight
        direct = solve(torch.cat([a, Z], 1), torch.cat([b, V], 1), alpha)
        assert torch.allclose(direct, predictions[mode], atol=1e-8, rtol=0)
        logs[mode] = trials
    return (
        selected,
        logs,
        {k: score(p).tolist() for k, p in predictions.items()},
        predictions,
    )


if __name__ == "__main__":
    check_lock()
    selected, logs, scores, _ = evaluate(*data_for()[:3])
    print(selected, {k: sum(v) / len(v) for k, v in scores.items()})
    save("advance/validation.json", dict(selected=selected, trials=logs, scores=scores))
