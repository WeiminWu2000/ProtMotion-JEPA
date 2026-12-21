"""Development-only forecasts of latent variation beyond the predicted pose."""

from common import np, read, save, Path, sha, history, domains, weight
from nested_fit import inner, groups, estimate, load, loss, arms, manifest
from scipy.linalg import solve
from scipy.stats import t

root = Path("bridge")


def embeddings(p, training):
    hist = []
    future = []
    unique = []
    for k in p["path"][::32]:
        assert k in manifest["split"]["train"] or (
            not training and k in manifest["split"]["val"]
        )
        ts = np.asarray(manifest["paths"][k]["origins"])
        with np.load(f"cache/{k}.npz") as r:
            assert (
                r["path"] == k
                and r["checkpoint"] == weight
                and r["alignment"] == manifest["paths"][k]["aligned"]
            )
            ids = r["frame"]
            z = r["z"]

            def lookup(a):
                ix = np.searchsorted(ids, a)
                assert np.array_equal(ids[ix], a)
                return z[ix]

            hist.append(lookup(history(ts)))
            if training:
                unique.append(lookup(np.unique(history(ts))))
                future.append(lookup(ts + 10))
    if not training:
        return np.concatenate(hist)
    u = np.concatenate(unique)
    sd = u.std(0, dtype=float)
    return (
        np.concatenate(hist),
        np.concatenate(future),
        u.mean(0, dtype=float),
        np.maximum(sd, max(1e-6, 0.01 * np.median(sd[sd > 0]))),
    )


def ridge(x, y, reg):
    g = x.T @ x
    g.flat[:: len(g) + 1] += reg * np.trace(g) / len(g)
    return solve(g, x.T @ y, assume_a="pos")


def innovations(p, v):
    a, b, mu, sd = embeddings(p, True)
    h = embeddings(v, False)
    assert set(p["path"]).isdisjoint(v["path"])
    # Use one shared non-JEPA pose to remove the predictable structural trend.
    C, D = [r["present"].reshape(len(r["path"]), -1) for r in (p, v)]
    C, D = C - C.mean(0), D - C.mean(0)
    R = (p["truth"] - p["present"]).reshape(len(C), -1)
    R = R - R.mean(0)
    res = {k: [np.zeros_like(v["present"]) for _ in range(4)] for k in arms}
    for j, m in enumerate(domains):
        x = (a[:, :, j] - mu[j]) / sd[j]
        q = (h[:, :, j] - mu[j]) / sd[j]
        y = (b[:, j] - mu[j]) / sd[j]

        def remove(z):
            z = z - z.mean(0)
            return z - C @ ridge(C, z, 0.1)

        region = R[:, np.repeat(m, 3)]
        target = {
            "supervised": region,
            "present": remove(x[:, -1]),
            "future": remove(y),
        }
        for idx, w in enumerate([np.ones(8), 0.5 ** np.arange(7, -1, -1)]):

            def pooled(z):
                return np.einsum("ntd,t->nd", z, w / w.sum())

            X, H = pooled(x), pooled(q)
            X, H = X - X.mean(0), H - X.mean(0)
            W = ridge(C, X, 0.1)
            X, H = X - C @ W, H - D @ W
            for s, reg in enumerate([0.3, 3.0]):
                g = X.T @ X
                g.flat[:: len(g) + 1] += reg * np.trace(g) / len(g)
                K = solve(g, H.T, assume_a="pos").T @ X.T
                for k, T in target.items():
                    pred = K @ T
                    if k != "supervised":
                        pred = pred @ ridge(T, region, 0.3)
                    res[k][2 * idx + s][:, m] = pred.reshape(len(H), -1, 3)
    return res


def run(i, choice=None):
    p = inner(i) if i < 5 else load([f"fold{j}" for j in range(5)])
    v = load([f"fold{i}" if i < 5 else "validation"])
    y = v.pop("truth")
    base = estimate(p, v)
    terms = innovations(p, v)
    scores = {}
    grid = {}
    for k in arms:
        a = base["adaptive_" + k]
        scores["prior_" + k] = loss(a, y).tolist()
        if choice is None:
            grid[k] = [
                [float(loss(a + gain * d, y).mean()), j, gain]
                for j, d in enumerate(terms[k])
                for gain in [0.0, 0.03, 0.1, 0.3, 0.6, 1.0]
            ]
            _, j, gain = min(grid[k])
        else:
            j, gain = choice[k]
        scores[k] = loss(a + gain * terms[k][j], y).tolist()
    return scores, grid


def lock(name, d):
    f = root / name
    if f.exists():
        assert read(f) == d
    else:
        save(f, d)


def main():
    pairs = [["future", k] for k in ["present", "supervised", "prior_future"]] + [
        ["present", "prior_present"]
    ]
    lock(
        "design.json",
        dict(
            files={
                k: sha(k)
                for k in [
                    "bridge.py",
                    "nested_fit.py",
                    "nested/plan.json",
                    "nested/results.json",
                    "stacking_fit.py",
                    "manifest.json",
                ]
            },
            pairs=pairs,
            method="Select by mean validation path RMSD including no change. Corrected fold t with Holm over four comparisons. Development data only.",
        ),
    )
    scores, grid = run(5)
    choice = {k: min(grid[k])[1:] for k in arms}
    lock("validation.json", dict(grid=grid, choice=choice, scores=scores))
    print(choice, {k: np.mean(v) for k, v in scores.items()}, flush=True)
    prior = read("nested/results.json")
    for k in arms:
        np.testing.assert_allclose(
            np.mean(scores["prior_" + k]),
            prior["validation"]["adaptive_" + k],
            atol=1e-10,
            rtol=0,
        )
    folds = []
    for i in range(5):
        f, _ = run(i, choice)
        for k in arms:
            np.testing.assert_allclose(
                f["prior_" + k], prior["folds"][i]["adaptive_" + k], atol=1e-10, rtol=0
            )
        folds.append(f)
        print(i, {k: np.mean(v) for k, v in f.items()}, flush=True)
    vals = {k: np.concatenate([r[k] for r in folds]) for k in scores}
    stats = {}
    for a, b in pairs:
        diff = vals[b] - vals[a]
        f = np.array([np.mean(r[b]) - np.mean(r[a]) for r in folds])
        se = np.sqrt(
            (0.2 + np.mean([len(g) / (160 - len(g)) for g in groups])) * f.var(ddof=1)
        )
        stats[a + " vs " + b] = dict(
            gain=float(diff.mean()),
            wins=int((diff > 0).sum()),
            fold_gains=f.tolist(),
            p=float(2 * t.sf(abs(f.mean() / se), 4)) if se else 1.0,
        )
    last = 0
    for i, r in enumerate(sorted(stats.values(), key=lambda x: x["p"])):
        last = min(1, max(last, (len(pairs) - i) * r["p"]))
        r["holm"] = last
    means = {k: float(v.mean()) for k, v in vals.items()}
    lock(
        "results.json",
        dict(
            validation=sha(root / "validation.json"),
            design=sha(root / "design.json"),
            means=means,
            comparisons=stats,
            folds=folds,
        ),
    )
    print(means, stats)


if __name__ == "__main__":
    main()
