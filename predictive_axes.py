"""Matched regularized canonical directions for current and future ESM features."""

from bridge import (
    embeddings,
    ridge,
    groups,
    np,
    load,
    inner,
    domains,
    sha,
    lock,
    root,
    read,
    loss,
    t,
)
from bridge_modes import load_rows, decompose, fit
from scipy.linalg import cholesky, solve_triangular, svd

keys = ["present", "future"]
cuts = [0, 16, 64, 192, 512]


def whiten(X):
    G = X.T @ X
    G.flat[:: len(G) + 1] += 0.5 * np.trace(G) / len(G)
    return cholesky(G, lower=True)


def latent(X, H, T, R):
    # Fit the latent predictor in regularized whitened coordinates.
    L = whiten(X)
    A = solve_triangular(L, X.T, lower=True).T
    B = solve_triangular(L, H.T, lower=True).T
    U = solve_triangular(whiten(T), T.T, lower=True).T
    left, s, right = svd(A.T @ U, full_matrices=False)
    pred = (B @ left) * s
    # Regress coordinate error on the corresponding target canonical scores.
    target = U @ right.T
    decoder = ridge(target, R, 0.5)
    parts = [pred[:, i:j] @ decoder[i:j] for i, j in zip(cuts, cuts[1:])]
    np.testing.assert_allclose(
        sum(parts), B @ (A.T @ U) @ (right.T @ decoder), atol=1e-9, rtol=1e-9
    )
    return parts


def corrections(p, v):
    a, b, mu, sd = embeddings(p, True)
    h = embeddings(v, False)
    assert set(p["path"]).isdisjoint(v["path"])
    C, D = [r["present"].reshape(len(r["path"]), -1) for r in (p, v)]
    C, D = C - C.mean(0), D - C.mean(0)
    err = (p["truth"] - p["present"]).reshape(len(C), -1)
    err -= err.mean(0)
    out = {k: [np.zeros_like(v["present"]) for _ in cuts[1:]] for k in keys}
    for j, m in enumerate(domains):
        x = (a[:, :, j] - mu[j]) / sd[j]
        z = (h[:, :, j] - mu[j]) / sd[j]

        def features(q):
            return np.column_stack([q.mean(1), q[:, -2:].mean(1) - q[:, :3].mean(1)])

        X, H = features(x), features(z)
        X, H = X - X.mean(0), H - X.mean(0)
        w = ridge(C, X, 0.1)
        X, H = X - C @ w, H - D @ w
        for key, T in zip(keys, [x[:, -1], (b[:, j] - mu[j]) / sd[j]]):
            T = T - T.mean(0)
            T -= C @ ridge(C, T, 0.1)
            pieces = latent(X, H, T, err[:, np.repeat(m, 3)])
            for i, d in enumerate(pieces):
                out[key][i][:, m] = d.reshape(len(H), -1, 3)
    return out


def evaluate(i, weights):
    p = inner(i) if i < 5 else load([f"fold{n}" for n in range(5)])
    v = load([f"fold{i}" if i < 5 else "validation"])
    r = load_rows(i)
    for k in ["path", "truth", "t"]:
        np.testing.assert_array_equal(v[k], r[k])
    truth = v.pop("truth")
    corr = corrections(p, {"present": v["present"], "path": v["path"]})
    base = r["present"]
    rows = {"base": loss(base, truth).tolist()}
    for k in keys:
        Z = np.stack([a for d in corr[k] for a in decompose(base, d)], -1).reshape(
            len(base), 642, 8
        )
        if i == 5:
            A = np.concatenate([(base - truth).reshape(len(base), 642, 1), Z], axis=-1)
            weights[k] = fit((A.transpose(0, 2, 1) @ A) / 214, np.eye(8), 0.25).tolist()
        pred = base + (Z @ weights[k]).reshape(base.shape)
        rows[k] = loss(pred, truth).tolist()
    print(i, {k: float(np.mean(v)) for k, v in rows.items()}, flush=True)
    return rows


def main():
    plan = dict(
        files={
            f: sha(f)
            for f in [
                "predictive_axes.py",
                "bridge.py",
                "bridge_modes.py",
                "bridge/modes.json",
                "nested_fit.py",
                "manifest.json",
            ]
        },
        cuts=cuts,
        rule="Both arms share the strongest prior present forecast, regularization, eight calibration coefficients, input features, and data. Only the time of the latent target differs. Fit coefficients on validation. Compare future with present, baseline and prior modes JEPA using corrected fold t and Holm. Development only.",
    )
    lock("axes_plan.json", plan)
    weights = {}
    val = evaluate(5, weights)
    lock(
        "axes_weights.json",
        dict(plan=sha(root / "axes_plan.json"), weights=weights, validation=val),
    )
    folds = [evaluate(i, weights) for i in range(5)]
    vals = {k: np.concatenate([r[k] for r in folds]) for k in val}
    old = read(root / "modes.json")["paths"]
    np.testing.assert_allclose(vals["base"], old["present"], atol=1e-10, rtol=0)
    vals["prior_jepa"] = np.array(old["jepa"])
    stats = {}
    for k in ["present", "base", "prior_jepa"]:
        d = vals[k] - vals["future"]
        f = np.array(
            [x.mean() for x in np.split(d, np.cumsum(list(map(len, groups)))[:-1])]
        )
        se = np.sqrt(
            (0.2 + np.mean([len(g) / (160 - len(g)) for g in groups])) * f.var(ddof=1)
        )
        stats[k] = dict(
            gain=float(d.mean()),
            wins=int((d > 0).sum()),
            fold_gains=f.tolist(),
            p=float(2 * t.sf(abs(f.mean() / se), 4)),
        )
    last = 0
    for i, s in enumerate(sorted(stats.values(), key=lambda x: x["p"])):
        last = min(1, max(last, (len(stats) - i) * s["p"]))
        s["holm"] = last
    means = {k: float(v.mean()) for k, v in vals.items()}
    lock(
        "axes.json",
        dict(
            model=sha(root / "axes_weights.json"),
            means=means,
            comparisons=stats,
            folds=folds,
        ),
    )
    print(means, stats)


if __name__ == "__main__":
    main()
