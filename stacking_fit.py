"""Fit calibration on path-disjoint first-stage predictions without test data."""

from common import read, save, sha, np, Path, domains, history

root = Path("stacking")
cache = Path("runs/stacking")
arms = ["supervised", "present", "future"]
manifest = read("manifest.json")


def load(tags):
    pieces = []
    for tag in tags:
        path = cache / (tag + ".npz")
        record = read(root / (tag + ".json"))
        assert record["sha"] == sha(path) and record["design"] == sha(
            root / "design.json"
        )
        with np.load(path) as raw:
            assert np.array_equal(raw["path"], np.repeat(record["held"], 32))
            pieces.append({k: raw[k] for k in raw.files})
    return {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]}


def observed(p):
    frames = []
    for i, key in enumerate(p["path"][::32]):
        path = "cache/" + key + ".npy"
        assert sha(path) == manifest["paths"][key]["aligned"]
        t = p["t"][32 * i : 32 * (i + 1)]
        assert t.tolist() == manifest["paths"][key]["origins"]
        frames.append(np.load(path)[history(t), :, 1, :])
    return np.concatenate(frames).astype(float)


def state(x):
    recent = x[:, -3:].mean(1)
    c, n, lid_center = [recent[:, mask].mean(1) for mask in domains]
    a = np.linalg.norm(n - lid_center, axis=1)
    b = np.linalg.norm(c - lid_center, axis=1)
    speed = np.sqrt(np.square(x[:, -1] - x[:, 0]).mean((1, 2)))
    return np.stack([a, b, speed], 1)


def gates(s, mu, sd, kind):
    t = (s - mu) / sd
    if kind == "flat":
        return np.ones((len(t), 1))
    if kind == "linear":
        return np.column_stack([np.ones(len(t)), t])
    centers = np.linspace(-2, 2, 7)
    z = np.exp(-0.5 * ((t[:, 0, None] - centers) / 0.6) ** 2)
    return z / z.sum(1, keepdims=True)


def basis(p, x, key, kind):
    anchor = p[key]
    parts = [p["old_" + key] - anchor]
    if kind != "blend":
        names = ["local_supervised", "head_baseline", "head_geometry", "head_direct"]
        if key != "supervised":
            names += ["head_present", "local_present"]
        if key == "future":
            names += ["head_future", "local_future"]
        parts.extend([p[k] - anchor for k in names])
    if kind == "motion":
        parts.extend(
            [
                x[:, -1] - anchor,
                x.mean(1) - anchor,
                x[:, -3:].mean(1) - anchor,
                x[:, 0] - anchor,
            ]
        )
    return np.stack(parts, -1)


def loss(p, y):
    return np.sqrt(np.square(p - y).sum(-1).mean(-1)).reshape(-1, 32).mean(1)


def fit(p, v):
    x, h = observed(p), observed(v)
    s, u = state(x), state(h)
    mu, sd = s.mean(0), s.std(0)
    all_scores = {}
    winners = {}
    for key in arms:
        trials = [[float(loss(v[key], v["truth"]).mean()), "identity", "flat", 0.0]]
        best = trials[0]
        model = dict(choice=best)
        err = p["truth"] - p[key]
        wt = 1 / np.sqrt(np.square(err).sum(-1).mean(-1))
        for kind in ["blend", "heads", "motion"]:
            Z = basis(p, x, key, kind)
            V = basis(v, h, key, kind)
            info = []
            for mask in domains:
                A = Z[:, mask].reshape(len(x), -1, Z.shape[-1])
                y = err[:, mask].reshape(len(x), -1)
                G = (A.transpose(0, 2, 1) @ A) * wt[:, None, None]
                B = np.einsum("nki,nk->ni", A, y) * wt[:, None]
                info.append((G, B))
            for gate in ["flat", "linear", "rbf"]:
                g = gates(s, mu, sd, gate)
                q = gates(u, mu, sd, gate)
                numerics = []
                for G, B in info:
                    gram = np.einsum("nij,nb,nc->bicj", G, g, g, optimize=True).reshape(
                        g.shape[1] * Z.shape[-1], -1
                    )
                    scale = np.maximum(gram.diagonal(), 1e-10)
                    rhs = (g.T @ B).ravel()
                    numerics.append((gram, scale, rhs))
                for reg in [0.0001, 0.003, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]:
                    W = []
                    pred = v[key].copy()
                    for mask, (M, scale, rhs) in zip(domains, numerics):
                        w = np.linalg.solve(M + np.diag(scale * reg), rhs).reshape(
                            g.shape[1], -1
                        )
                        pred[:, mask] += np.einsum("nrci,ni->nrc", V[:, mask], q @ w)
                        W.append(w.tolist())
                    entry = [float(loss(pred, v["truth"]).mean()), kind, gate, reg]
                    trials.append(entry)
                    if entry[0] < best[0]:
                        best = entry
                        model = dict(choice=best, W=W, mu=mu.tolist(), sd=sd.tolist())
            del Z, V
        all_scores[key] = trials
        winners[key] = model
        print(key, trials[0], best, flush=True)
    return winners, all_scores


def apply(p, x, models):
    result = {}
    for key, m in models.items():
        pred = p[key].copy()
        _, kind, gate, _ = m["choice"]
        if kind != "identity":
            q = gates(state(x), np.array(m["mu"]), np.array(m["sd"]), gate)
            V = basis(p, x, key, kind)
            for mask, w in zip(domains, m["W"]):
                pred[:, mask] += np.einsum(
                    "nrci,ni->nrc", V[:, mask], q @ np.asarray(w)
                )
        result[key] = pred
    return result


def main():
    cfg = dict(
        source=sha(__file__),
        features=sha(root / "design.json"),
        selection="Equal grids for all arms including no calibration. Choose lowest mean whole-path validation RMSD. Learn coefficients on out-of-fold training predictions only.",
    )
    spec = root / "calibration.json"
    if spec.exists():
        assert cfg == read(spec)
    else:
        save(spec, cfg)
    tr = load([f"fold{i}" for i in range(5)])
    va = load(["validation"])
    assert sorted(tr["path"][::32]) == sorted(manifest["split"]["train"][1:])
    assert (
        set(va["path"]).isdisjoint(tr["path"])
        and list(va["path"][::32]) == manifest["split"]["val"]
    )
    models, grid = fit(tr, va)
    preds = apply(va, observed(va), models)
    for k, v in preds.items():
        np.testing.assert_allclose(
            loss(v, va["truth"]).mean(), models[k]["choice"][0], atol=1e-10, rtol=0
        )
    save(root / "calibration_grid.json", grid)
    save(root / "model.json", models)


if __name__ == "__main__":
    main()
