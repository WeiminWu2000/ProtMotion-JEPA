"""Frozen, exploratory replay using only observed inputs at prediction time."""

from common import np, read, sha, history, domains, weight
from bridge import embeddings, ridge, load, estimate, loss, root, lock, manifest
from predictive_axes import latent, decompose
from scipy.stats import binomtest


def past(v):
    acc = []
    for k in v["path"][::32]:
        with np.load(f"cache/{k}.npz") as f:
            assert (
                f["checkpoint"] == weight
                and f["path"] == k
                and f["alignment"] == manifest["paths"][k]["aligned"]
            )
            ids = history(np.array(manifest["paths"][k]["origins"]))
            ix = np.searchsorted(f["frame"], ids)
            np.testing.assert_array_equal(f["frame"][ix], ids)
            acc.append(f["z"][ix])
    return np.concatenate(acc)


def predict(p, v, weights):
    assert "truth" not in v and set(p["path"]).isdisjoint(v["path"])
    a, b, mu, sd = embeddings(p, True)
    h = past(v)
    base = estimate(p, v)["adaptive_present"]
    C, D = [r["present"].reshape(len(r["path"]), -1) for r in (p, v)]
    C, D = C - C.mean(0), D - C.mean(0)
    err = (p["truth"] - p["present"]).reshape(len(C), -1)
    err -= err.mean(0)
    parts = {key: np.zeros((4, *base.shape)) for key in weights}
    for j, m in enumerate(domains):
        x = (a[:, :, j] - mu[j]) / sd[j]
        z = (h[:, :, j] - mu[j]) / sd[j]
        R = err[:, np.repeat(m, 3)]

        def residual(T):
            T = T - T.mean(0)
            return T - C @ ridge(C, T, 0.1)

        def source(X, H):
            X, H = X - X.mean(0), H - X.mean(0)
            w = ridge(C, X, 0.1)
            return X - C @ w, H - D @ w

        X, H = source(x.mean(1), z.mean(1))
        now = residual(x[:, -1])
        base[:, m] += 0.3 * (H @ ridge(X, now, 0.3) @ ridge(now, R, 0.3)).reshape(
            len(z), -1, 3
        )

        def movie(q):
            return np.hstack((q.mean(1), q[:, -2:].mean(1) - q[:, :3].mean(1)))

        X, H = source(movie(x), movie(z))
        for key, T in [
            ("present", now),
            ("future", residual((b[:, j] - mu[j]) / sd[j])),
        ]:
            for lidx, d in enumerate(latent(X, H, T, R)):
                parts[key][lidx][:, m] = d.reshape(len(z), -1, 3)
    out = {"base": base}
    for k, w in weights.items():
        Z = np.stack([a for d in parts[k] for a in decompose(base, d)], -1)
        out[k] = base + Z @ np.array(w)
    return out


def holm(p):
    ix = np.argsort(p)
    return np.minimum(
        1, np.maximum.accumulate(np.array(p)[ix] * np.arange(len(p), 0, -1))
    )[np.argsort(ix)]


def main():
    family = [
        "present",
        "base",
        "stacked_present",
        "stacked_supervised",
        "transformer",
        "gvp",
        "egnn",
    ]
    files = [
        "axes_eval.py",
        "bridge/axes_weights.json",
        "bridge/axes.json",
        "bridge/axes_plan.json",
        "bridge/validation.json",
        "stacking/plan.json",
        "stacking/test.json",
        "runs/stacking/predictions.npz",
        "runs/bench/predictions.npz",
        "stacking_fit.py",
        "common.py",
    ]
    assert all(sha(k) == v for k, v in read(root / "axes_plan.json")["files"].items())
    assert read(root / "validation.json")["choice"]["present"] == [0, 0.3]
    spec = read(root / "axes_weights.json")
    assert read(root / "axes.json")["model"] == sha(root / "axes_weights.json")
    lock(
        "axes_evaluation.json",
        dict(
            files={f: sha(f) for f in files},
            family=family,
            rule="One exploratory replay on the reused test split. No selection. Exact paired two-sided sign flips with Holm over seven controls. Separately Holm-adjusted two-sided sign tests. Whole-path bootstrap seed 42, 10000 draws.",
        ),
    )
    p = load([f"fold{i}" for i in range(5)])
    v = load(["validation"])
    y = v.pop("truth")
    for k, r in predict(p, v, spec["weights"]).items():
        np.testing.assert_allclose(
            loss(r, y), spec["validation"][k], rtol=0, atol=1e-10
        )
    print("Validation replay passed", flush=True)
    ids = manifest["split"]["test"]
    with np.load("runs/stacking/predictions.npz") as f:
        v = {k[4:]: f[k] for k in f.files if k.startswith("raw_")}
        v.update(path=f["path"], t=f["t"])
        assert np.array_equal(v["path"], np.repeat(ids, 32))
        out = predict(p, v, spec["weights"])
        y = f["truth"]
        scores = {k: loss(z, y) for k, z in out.items()}
        for k in ["future", "present", "supervised"]:
            scores["stacked_" + k] = loss(f[k], y)
    with np.load("runs/bench/predictions.npz") as ref:
        for k, r in [("path", v["path"]), ("t", v["t"]), ("truth", y)]:
            np.testing.assert_array_equal(ref[k], r)
        for k, expected in read("stacking/plan.json")["baseline_scores_A"].items():
            scores[k] = np.mean(
                [loss(ref[f"{k}_plain_{s}"].astype(float), y) for s in [17, 42, 73]],
                axis=0,
            )
            assert round(float(scores[k].mean()), 6) == expected
    old = read("stacking/test.json")
    assert old["paths"] == ids
    for k in family[2:] + ["stacked_future"]:
        np.testing.assert_allclose(
            scores[k], old["scores"][k.removeprefix("stacked_")], atol=1e-10, rtol=0
        )
    d = np.column_stack([scores[k] - scores["future"] for k in family])
    counts = np.zeros(len(family), int)
    for start in range(0, 2**20, 16384):
        signs = 1.0 - 2 * (
            (np.arange(start, start + 16384)[:, None] >> np.arange(20)) & 1
        )
        counts += (np.abs(signs @ d) >= np.abs(d.sum(0)) - 1e-13).sum(0)
    flip = counts / (2**20)
    signs = [binomtest(int((x > 0).sum()), int((x != 0).sum())).pvalue for x in d.T]
    ix = np.random.default_rng(42).integers(20, size=(10000, 20))
    stats = {}
    for i, k in enumerate(family):
        x = d[:, i]
        stats[k] = dict(
            gain=float(x.mean()),
            wins=int((x > 0).sum()),
            percent=float(100 * x.mean() / scores[k].mean()),
            interval=np.quantile(x[ix].mean(1), [0.025, 0.975]).tolist(),
            p=float(flip[i]),
            holm=float(holm(flip)[i]),
            holm_sign=float(holm(signs)[i]),
        )
    means = {k: float(z.mean()) for k, z in scores.items()}
    np.savez("runs/bridge/axes_test.npz", **out, truth=y, path=v["path"], t=v["t"])
    lock(
        "axes_test.json",
        dict(
            plan=sha(root / "axes_evaluation.json"),
            paths=ids,
            means=means,
            comparisons=stats,
            scores={k: z.tolist() for k, z in scores.items()},
        ),
    )
    print(means, stats)


if __name__ == "__main__":
    main()
