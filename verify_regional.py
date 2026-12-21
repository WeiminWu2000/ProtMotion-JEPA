"""Reconstruct every contrast and paired test from saved coordinates in NumPy."""

from common import np, read, sha, Path, lid
import csv
import sys
from math import comb

stacked = sys.argv[1:] == ["stacking"]
root = Path("stacking" if stacked else "regional")
plan = read(root / ("plan.json" if stacked else "comparison_plan.json"))
split = read("manifest.json")["split"]
assert plan["baseline_scores_A"] == {
    "transformer": 0.658774,
    "gvp": 0.646302,
    "egnn": 0.644231,
}
if stacked:
    from stacking_fit import apply, observed

    for spec in ["design", "evaluation"]:
        assert all(
            sha(k) == h for k, h in read(root / (spec + ".json"))["files"].items()
        )
    config = read(root / "evaluation.json")
    choices = read(root / "model.json")
    grid = read(root / "calibration_grid.json")
    assert config["primary"] == min(
        ["present", "supervised"], key=lambda k: choices[k]["choice"][0]
    )
    assert all(
        min(rows, key=lambda x: x[0]) == choices[k]["choice"]
        for k, rows in grid.items()
    )
    for k, rows in grid.items():
        assert [r[1:] for r in rows] == [r[1:] for r in grid["future"]]
    held = []
    for i in range(5):
        rec = read(root / f"fold{i}.json")
        assert rec["held"] == read(f"regional/joint{i}.json")["held"]
        assert rec["sha"] == sha(f"runs/stacking/fold{i}.npz")
        held += rec["held"]
    assert sorted(held) == sorted(split["train"][1:])
    assert read(root / "validation.json")["held"] == split["val"]
    stats = read(root / "stability.json")
    assert stats["model"] == sha(root / "model.json")
    for key, v in stats["scores"].items():
        np.testing.assert_allclose(
            np.mean(v["validation"]), choices[key]["choice"][0], atol=1e-10, rtol=0
        )
else:
    for design in ["design", "stack_design", "evaluation"]:
        assert all(
            sha(k) == v for k, v in read(root / (design + ".json"))["files"].items()
        )
    grid = read(root / "search.json")
    assert [x[1:] for x in grid["trials"]["future"]] == [
        x[1:] for x in grid["trials"]["present"]
    ]
    assert all(min(rows) == grid["best"][key] for key, rows in grid["trials"].items())
    config = read(root / "joint_lock.json")
    assert config["winner"] == min(
        ["future", "future_only"], key=config["validation"].get
    )
    assert config["primary"] == min(
        ["supervised", "present"], key=config["validation"].get
    )
    assert (
        config["validation"][config["winner"]]
        < read("readout/blend_lock.json")["validation"]["future"]
    )
    rows = [read(root / f"joint{i}.json") for i in range(5)]
    assert sorted(sum([r["held"] for r in rows], [])) == sorted(split["train"][1:])
    for i, r in enumerate(rows):
        assert r["lock"] == sha(root / "joint_lock.json")
        ref = read(root / f"stack{i}.json")
        assert r["held"] == ref["held"] == read(root / f"fold{i}.json")["held"]
        for k in ["present", "supervised", "future"]:
            np.testing.assert_allclose(
                r["scores"]["future_only" if k == "future" else k],
                ref["scores"][k],
                atol=1e-9,
                rtol=0,
            )
    cv = read(root / "joint_cv.json")
    for k in ["present", "supervised", "future", "old_future"]:
        raw = np.concatenate(
            [r["scores"][config["winner"] if k == "future" else k] for r in rows]
        )
        np.testing.assert_allclose(raw.mean(), cv["mean_A"][k], atol=1e-11, rtol=0)
    assert cv["mean_A"]["future"] < cv["mean_A"]["old_future"]
result = read(root / "test.json")
assert result["paths"] == split["test"] and result["primary"] == config["primary"]
with (
    np.load(f"runs/{root}/predictions.npz") as f,
    np.load("runs/readout/predictions.npz") as old,
    np.load("runs/bench/predictions.npz") as bench,
):
    assert np.array_equal(f["path"], np.repeat(split["test"], 32))
    for key in ["path", "t", "truth"]:
        assert np.array_equal(f[key], old[key]) and np.array_equal(f[key], bench[key])
    for k in split["test"]:
        idx = f["path"] == k
        origins = np.array(read("manifest.json")["paths"][k]["origins"])
        np.testing.assert_array_equal(origins, f["t"][idx])
        np.testing.assert_array_equal(
            f["truth"][idx], np.load("cache/" + k + ".npy")[origins + 10, :, 1, :]
        )

    def score(x):
        assert x.shape == (640, 214, 3) and np.isfinite(x).all()
        d = np.linalg.norm(x.astype(float) - f["truth"], axis=-1)
        return np.sqrt(np.mean(d * d, axis=1)).reshape(20, 32).mean(1)

    values = {k: score(f[k]) for k in ["supervised", "present", "future"]}
    for k in values:
        dist = np.linalg.norm(np.diff(f[k], axis=1), axis=-1)
        fraction = np.mean((dist > 4.2) | (dist < 3.4))
        error = np.sqrt(
            ((f[k][:, lid] - f["truth"][:, lid]) ** 2).sum(-1).mean(-1)
        ).mean()
        np.testing.assert_allclose(
            [error, fraction],
            [
                result["diagnostics"][k]["lid_A"],
                result["diagnostics"][k]["outside_fraction"],
            ],
            atol=1e-10,
            rtol=0,
        )
    if stacked:
        with np.load("runs/regional/predictions.npz") as regional:
            for k in ["supervised", "present", "future"]:
                np.testing.assert_allclose(
                    regional[k], f["raw_" + k], atol=1e-8, rtol=0
                )
            values.update(
                regional_present=score(regional["present"]),
                regional_future=score(regional["future"]),
                readout_present=score(old["present"]),
                readout_future=score(old["future"]),
            )
        raw = {k[4:]: f[k] for k in f.files if k.startswith("raw_")}
        rerun = apply(raw, observed(f), choices)
        for k, v in rerun.items():
            np.testing.assert_allclose(f[k], v, atol=1e-9, rtol=0)
        # All non-predictive forecasts must be invariant to the predictive components.
        for k in raw:
            if "future" in k:
                raw[k] = np.full_like(raw[k], np.nan)
        controls = apply(
            raw, observed(f), {k: choices[k] for k in ["supervised", "present"]}
        )
        for k, v in controls.items():
            np.testing.assert_allclose(f[k], v, atol=1e-9, rtol=0)
    else:
        values.update(
            previous_non_jepa=score(old["present"]),
            previous_future=score(old["future"]),
        )
    for k, expected in plan["baseline_scores_A"].items():
        values[k] = np.mean(
            [score(bench[f"{k}_plain_{s}"]) for s in [17, 42, 73]], axis=0
        )
        assert round(float(values[k].mean()), 6) == expected
for k, v in values.items():
    np.testing.assert_allclose(v, result["scores"][k], atol=1e-10, rtol=0)
    np.testing.assert_allclose(v.mean(), result["mean_A"][k], atol=1e-10, rtol=0)
    if k == "future":
        continue
    d = v - values["future"]
    rec = result["paired"][k]
    w = int((d > 0).sum())
    n = int((d != 0).sum())
    assert rec["wins"] == w
    assert (
        abs(
            rec["sign_p"]
            - min(1.0, sum(comb(n, j) for j in range(min(w, n - w) + 1)) * 2 ** (1 - n))
        )
        < 1e-12
    )
    draws = np.random.default_rng(42).choice(d, (10000, len(d)))
    np.testing.assert_allclose(
        np.percentile(draws.mean(1), [2.5, 97.5]), rec["interval_A"], atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(
        [d.mean(), 100 * d.mean() / v.mean()],
        [rec["gain_A"], rec["percent"]],
        atol=1e-10,
        rtol=0,
    )
    if k in plan["family"]:
        # Enumerate subset sums as an independent exact sign-flip check.
        sums = np.array([0.0])
        for x in d:
            sums = np.concatenate((sums + x, sums - x))
        assert np.mean(abs(sums) >= abs(d.sum()) - 1e-13) == rec["flip_p"]
for key in ["flip_p", "sign_p"]:
    val = 0
    for i, k in enumerate(
        sorted(plan["family"], key=lambda k: result["paired"][k][key])
    ):
        rec = result["paired"][k]
        val = max(val, min(1.0, (len(plan["family"]) - i) * rec[key]))
        assert abs(rec["holm_" + key] - val) < 1e-12
with open(root / "comparison.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(
        [
            "model",
            "RMSD_A",
            "gain_A",
            "gain_percent",
            "wins",
            "low_A",
            "high_A",
            "holm_flip_p",
            "holm_sign_p",
        ]
    )
    for k, v in sorted(values.items(), key=lambda pair: pair[1].mean()):
        r = result["paired"].get(k, {})
        writer.writerow(
            [
                k,
                v.mean(),
                r.get("gain_A"),
                r.get("percent"),
                r.get("wins"),
                *r.get("interval_A", ["", ""]),
                r.get("holm_flip_p"),
                r.get("holm_sign_p"),
            ]
        )
print(
    "Verified five folds, 640 targets, three seeds per neural baseline, all paired differences, intervals and Holm-adjusted tests."
)
