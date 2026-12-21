"""Check frozen splits, coordinate scores and the seven simultaneous comparisons."""

from common import read, sha, np
from scipy.stats import t


def main():
    plan = read("bridge/axes_evaluation.json")
    assert all(sha(k) == v for k, v in plan["files"].items())
    test = read("bridge/axes_test.json")
    assert test["plan"] == sha("bridge/axes_evaluation.json")
    manifest = read("manifest.json")
    assert test["paths"] == manifest["split"]["test"]
    with np.load("runs/bridge/axes_test.npz") as r:
        np.testing.assert_array_equal(r["path"], np.repeat(test["paths"], 32))
        for i, k in enumerate(test["paths"]):
            y = np.load("cache/" + k + ".npy")[
                np.array(manifest["paths"][k]["origins"]) + 10, :, 1, :
            ]
            np.testing.assert_array_equal(y, r["truth"][32 * i : 32 * i + 32])
        for k in ["future", "present", "base"]:
            a = np.linalg.norm((r[k] - r["truth"]).reshape(640, -1), axis=1) / np.sqrt(
                214
            )
            np.testing.assert_allclose(
                a.reshape(20, 32).mean(1), test["scores"][k], rtol=0, atol=1e-12
            )
    for k, a in test["scores"].items():
        assert abs(np.mean(a) - test["means"][k]) < 1e-12
    with np.load("runs/bench/predictions.npz") as b:
        for k, v in read("stacking/plan.json")["baseline_scores_A"].items():
            scores = []
            for seed in (17, 42, 73):
                err = b[f"{k}_plain_{seed}"].astype(float) - b["truth"]
                scores.append(
                    (np.linalg.norm(err.reshape(640, -1), axis=1) / np.sqrt(214))
                    .reshape(20, 32)
                    .mean(1)
                )
            np.testing.assert_allclose(
                np.mean(scores, 0), test["scores"][k], atol=1e-12, rtol=0
            )
            assert round(float(np.mean(scores)), 6) == v
    raw = []
    sign = []
    from math import comb

    ix = np.random.default_rng(42).integers(20, size=(10000, 20))
    for k in plan["family"]:
        d = np.subtract(test["scores"][k], test["scores"]["future"])
        row = test["comparisons"][k]
        assert (d > 0).sum() == row["wins"] and abs(d.mean() - row["gain"]) < 1e-12
        sums = np.array([0.0])
        for x in d:
            sums = np.r_[sums + x, sums - x]
        p = np.mean(np.abs(sums) >= abs(d.sum()) - 1e-13)
        assert p == row["p"]
        raw.append((p, k))
        np.testing.assert_allclose(
            np.percentile(d[ix].mean(1), [2.5, 97.5]),
            row["interval"],
            rtol=0,
            atol=1e-12,
        )
        count = min(int((d > 0).sum()), int((d < 0).sum()))
        assert np.all(d != 0)
        sign.append((min(1, 2 * sum(comb(20, j) for j in range(count + 1)) / 2**20), k))
    adj = 0
    for i, (p, k) in enumerate(sorted(sign)):
        adj = min(1, max(adj, p * (len(sign) - i)))
        assert adj == test["comparisons"][k]["holm_sign"]
    adj = 0
    for i, (p, k) in enumerate(sorted(raw)):
        adj = min(1, max(adj, p * (len(raw) - i)))
        assert adj == test["comparisons"][k]["holm"]
    dev = read("bridge/axes.json")
    n = np.array([len(f["base"]) for f in dev["folds"]])
    assert n.sum() == 159
    for k, r in dev["comparisons"].items():
        g = np.asarray(r["fold_gains"])
        err = g.std(ddof=1) * np.sqrt(0.2 + np.mean(n / (160 - n)))
        assert abs(2 * t.cdf(-abs(g.mean()) / err, 4) - r["p"]) < 1e-10
    print(
        "Verified development tests, all 640 test targets and exact paired tests for seven controls."
    )


if __name__ == "__main__":
    main()
