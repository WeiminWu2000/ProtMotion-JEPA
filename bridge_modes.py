"""Separate domain motion from deformation in the paired development forecasts."""

from bridge import np, domains, Path, read, sha, root, lock, groups, t
from scipy.optimize import minimize


def load_rows(i):
    file = Path(f"runs/bridge/{i}.npz")
    meta = read(root / f"cache{i}.json")
    assert meta["sha"] == sha(file) and meta["paired"] == sha(root / "paired.json")
    with np.load(file) as r:
        return {k: r[k] for k in r.files}


def decompose(x, d):
    # Orthogonal projection onto infinitesimal translations and rotations.
    rigid = np.zeros_like(d)
    for m in domains:
        z = x[:, m] - x[:, m].mean(1, keepdims=True)
        y = d[:, m]
        gram = z.transpose(0, 2, 1) @ z
        inertia = np.trace(gram, axis1=1, axis2=2)[:, None, None] * np.eye(3) - gram
        rhs = np.cross(z, y).sum(1)
        omega = np.linalg.solve(inertia, rhs[..., None])[..., 0]
        rigid[:, m] = y.mean(1, keepdims=True) + np.cross(omega[:, None], z)
    flex = d - rigid
    np.testing.assert_allclose((rigid * flex).sum((1, 2)), 0, atol=1e-9)
    return rigid, flex


def design(r):
    x = r["present"]
    # Both comparisons start from the same strongest present control.
    channels = [r["supervised"] - x] + [
        r[k + str(i)] for k in ("present", "supervised") for i in range(4)
    ]
    channels += [r["future"] - x] + [r["future" + str(i)] for i in range(4)]
    return np.stack([part for d in channels for part in decompose(x, d)], -1).reshape(
        len(x), 642, -1
    )


def moments(r):
    truth = r.pop("truth")
    z = design(r)
    A = np.concatenate([(r["present"] - truth).reshape(len(z), 642, 1), z], axis=-1)
    return (A.transpose(0, 2, 1) @ A) / 214


def scores(G, w):
    c = np.r_[1, w]
    return np.sqrt(np.einsum("nij,i,j->n", G, c, c)).reshape(-1, 32).mean(1)


def fit(G, P, reg):
    H = np.einsum("nij,jk->nik", G[:, 1:, 1:], P)
    M = P.T @ H
    b = G[:, 0, 1:] @ P
    scale = np.sqrt(np.diag(M.mean(0)))
    M = M / scale[:, None] / scale[None, :]
    b = b / scale

    def obj(w):
        mw = M @ w
        errors = np.sqrt(G[:, 0, 0] + (mw + 2 * b) @ w)
        return errors.mean() + reg * (w @ w), ((mw + b) / errors[:, None]).mean(
            0
        ) + 2 * reg * w

    opt = minimize(
        obj,
        np.zeros(len(scale)),
        jac=True,
        method="L-BFGS-B",
        options=dict(ftol=1e-15, gtol=1e-10, maxiter=1000),
    )
    assert opt.success or np.linalg.norm(opt.jac) < 1e-7, opt.message
    return P @ (opt.x / scale)


def main():
    lock(
        "modes_plan.json",
        dict(
            source=sha(__file__),
            base=sha(root / "paired.json"),
            rule="Fit separate rigid and deformation coefficients on validation with ridge 0.25. Shared nine control channels plus five JEPA channels. Paired corrected fold t vs refit control and previous paired JEPA, Holm. Unpenalized pooled optima are diagnostic only.",
        ),
    )
    identity = np.eye(28)
    modes = {
        "control": identity[:, :18],
        "jepa": identity,
        "scale": identity[:, 18:20].sum(1, keepdims=True),
        "split": identity[:, 18:20],
    }
    val = moments(load_rows(5))
    W = {k: fit(val, P, 0.25) for k, P in modes.items()}
    W["present"] = np.zeros(28)
    W["paired"] = modes["scale"][:, 0]
    lock(
        "modes_weights.json",
        dict(
            plan=sha(root / "modes_plan.json"),
            weights={k: v.tolist() for k, v in W.items()},
            validation={k: float(scores(val, w).mean()) for k, w in W.items()},
        ),
    )
    grams = []
    old = read(root / "paired.json")
    for i in range(5):
        G = moments(load_rows(i))
        for k, b in [("present", "present"), ("paired", "future")]:
            np.testing.assert_allclose(
                scores(G, W[k]), old["folds"][i][b], atol=1e-10, rtol=0
            )
        grams.append(G)
    all_g = np.concatenate(grams)
    vals = {k: scores(all_g, w) for k, w in W.items()}
    means = {k: float(v.mean()) for k, v in vals.items()}
    stats = {}
    for k in ["control", "paired"]:
        dif = vals[k] - vals["jepa"]
        f = np.array([(scores(g, W[k]) - scores(g, W["jepa"])).mean() for g in grams])
        se = np.sqrt(
            (0.2 + np.mean([len(g) / (160 - len(g)) for g in groups])) * f.var(ddof=1)
        )
        stats[k] = dict(
            gain=float(dif.mean()),
            wins=int((dif > 0).sum()),
            fold_gains=f.tolist(),
            p=float(2 * t.sf(abs(f.mean() / se), 4)),
        )
    a, b = sorted(stats.values(), key=lambda x: x["p"])
    a["holm"] = min(1, 2 * a["p"])
    b["holm"] = max(a["holm"], b["p"])
    diagnostic = {}
    for k, P in modes.items():
        w = fit(all_g, P, 0.0)
        diagnostic[k] = dict(
            in_sample_minimum=float(scores(all_g, w).mean()),
            paired_weights=w[18:20].tolist(),
        )
    print(means, stats, diagnostic)
    lock(
        "modes.json",
        dict(
            model=sha(root / "modes_weights.json"),
            means=means,
            comparisons=stats,
            diagnostic_only=diagnostic,
            paths={k: v.tolist() for k, v in vals.items()},
        ),
    )


if __name__ == "__main__":
    main()
