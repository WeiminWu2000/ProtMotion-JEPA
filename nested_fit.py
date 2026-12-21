"""Compare the locked stack with motion-aware calibration on development paths."""

from common import domains, np, read, save, sha, Path
from stacking_fit import load, observed, state, gates, basis, loss, arms, manifest
from scipy.stats import t

root = Path("nested")
groups = read(root / "design.json")["groups"]


def inner(i):
    rows = []
    for j in range(5):
        if i == j:
            continue
        tag = "pair" + "".join(map(str, sorted([i, j])))
        meta = read(root / (tag + ".json"))
        file = Path("runs/nested") / (tag + ".npz")
        assert meta["sha"] == sha(file) and meta["design"] == sha(root / "design.json")
        assert set(meta["held"]) == set(groups[i] + groups[j])
        assert meta["fit"] == [
            k for k in manifest["split"]["train"] if k not in meta["held"]
        ]
        with np.load(file) as r:
            idx = np.isin(r["path"], groups[j])
            assert np.array_equal(r["path"][idx], np.repeat(groups[j], 32))
            rows.append({k: r[k][idx] for k in r.files})
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}


def conditions(x):
    s = state(x)
    return np.column_stack([s, s[:, 0] - state(x[:, :3])[:, 0]])


def weights(s, mu, sd, adaptive):
    g = gates(s, mu, sd, "rbf")
    if not adaptive:
        return g
    return np.column_stack([g, ((s - mu) / sd)[:, 1:]])


def estimate(p, v):
    x, h = observed(p), observed(v)
    s, u = conditions(x), conditions(h)
    mu, sd = s.mean(0), s.std(0)
    results = {}
    for key in arms:
        assert read("stacking/model.json")[key]["choice"][1:] == [
            "motion",
            "rbf",
            0.0001,
        ]
        err = p["truth"] - p[key]
        wt = 1 / np.sqrt(np.square(err).sum(-1).mean(-1))
        Z = basis(p, x, key, "motion")
        V = basis(v, h, key, "motion")
        preds = {name: v[key].copy() for name in ["locked", "adaptive"]}
        for mask in domains:
            A = Z[:, mask].reshape(len(x), -1, Z.shape[-1])
            y = err[:, mask].reshape(len(x), -1)
            G = (A.transpose(0, 2, 1) @ A) * wt[:, None, None]
            B = np.einsum("nki,nk->ni", A, y) * wt[:, None]
            for name, pred in preds.items():
                g = weights(s, mu, sd, name == "adaptive")
                q = weights(u, mu, sd, name == "adaptive")
                M = np.einsum("nij,nb,nc->bicj", G, g, g, optimize=True).reshape(
                    g.shape[1] * Z.shape[-1], -1
                )
                w = np.linalg.solve(
                    M + np.diag(np.maximum(M.diagonal(), 1e-10) * 1e-4),
                    (g.T @ B).ravel(),
                ).reshape(g.shape[1], -1)
                pred[:, mask] += np.einsum("nrci,ni->nrc", V[:, mask], q @ w)
        for name, pred in preds.items():
            results[name + "_" + key] = pred
        del Z, V
    return results


def evaluate(i):
    p = inner(i)
    v = load([f"fold{i}"])
    assert set(v["path"]) == set(groups[i]) and set(p["path"]).isdisjoint(v["path"])
    y = v.pop("truth")
    preds = estimate(p, v)
    return {k: loss(z, y).tolist() for k, z in preds.items()}


def main():
    pairs = [
        (a + "_future", a + "_" + b)
        for a in ["locked", "adaptive"]
        for b in ["present", "supervised"]
    ]
    pairs.append(("adaptive_future", "locked_future"))
    plan = dict(
        source=sha(__file__),
        features=sha("stacking_fit.py"),
        design=sha(root / "design.json"),
        pairs=[list(r) for r in pairs],
        method="Two-sided corrected paired t across 5 folds, Holm over five contrasts. Exploratory. Earlier component settings and blends are fixed across folds.",
    )
    if (root / "plan.json").exists():
        assert read(root / "plan.json") == plan
    else:
        save(root / "plan.json", plan)
    train = load([f"fold{i}" for i in range(5)])
    v = load(["validation"])
    y = v.pop("truth")
    val = {k: float(loss(z, y).mean()) for k, z in estimate(train, v).items()}
    for k in arms:
        np.testing.assert_allclose(
            val["locked_" + k],
            read("stacking/model.json")[k]["choice"][0],
            rtol=0,
            atol=1e-10,
        )
    del train, v
    folds = []
    for i in range(5):
        folds.append(evaluate(i))
        print("completed", i, flush=True)
    vals = {k: np.concatenate([r[k] for r in folds]) for k in folds[0]}
    means = {k: float(v.mean()) for k, v in vals.items()}
    ratios = [len(g) / (160 - len(g)) for g in groups]
    comparisons = {}
    for a, b in pairs:
        d = vals[b] - vals[a]
        f = np.array([np.mean(row[b]) - np.mean(row[a]) for row in folds])
        se = np.sqrt((0.2 + np.mean(ratios)) * f.var(ddof=1))
        comparisons[a + " vs " + b] = dict(
            gain=float(d.mean()),
            wins=int((d > 0).sum()),
            fold_gains=f.tolist(),
            p=float(2 * t.sf(abs(f.mean() / se), 4)),
        )
    last = 0
    for n, r in enumerate(sorted(comparisons.values(), key=lambda x: x["p"])):
        last = min(1, max(last, (len(pairs) - n) * r["p"]))
        r["holm"] = last
    result = dict(
        plan=sha(root / "plan.json"),
        validation=val,
        means=means,
        comparisons=comparisons,
        folds=folds,
    )
    file = root / "results.json"
    if file.exists():
        prev = read(file)
        assert prev["plan"] == result["plan"]
        for k in ["validation", "means", "comparisons"]:
            assert prev[k] == result[k]
        for old, new in zip(prev["folds"], folds, strict=True):
            for k in new:
                np.testing.assert_allclose(old[k], new[k], rtol=0, atol=1e-10)
    else:
        save(file, result)
    print(means)
    for k, r in comparisons.items():
        print(k, r["gain"], r["wins"], r["holm"])


if __name__ == "__main__":
    main()
