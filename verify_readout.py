"""Recompute paired summaries and verify the supervised reference per held-out path."""

from common import read, sha, np, domains
from math import comb
from pathlib import Path

base = Path("readout")
design = read(base / "design.json")
lock = read(base / "lock.json")
assert design["source"] == sha("latent_readout.py") and design["previous"] == sha(
    "temporal/lock.json"
)
assert lock["design"] == sha(base / "design.json") and lock["validation"] == sha(
    base / "validation.json"
)
grid = read(base / "validation.json")
for key, rows in grid["trials"].items():
    assert min(rows) == grid["best"][key]
    if key != "baseline":
        assert min(row for row in rows if len(row) > 1)[1:] == lock["diagnostic"][key]
for k in ["present", "geometry"]:
    assert [r[1:] for r in grid["trials"][k]] == [
        r[1:] for r in grid["trials"]["future"]
    ]
held = []
arms = {}
for i in range(5):
    row = read(base / f"fold{i}.json")
    prior = read(f"temporal/fold{i}.json")
    assert row["lock"] == sha(base / "lock.json") and row["held"] == prior["held"]
    held += row["held"]
    np.testing.assert_allclose(
        row["scores"]["baseline"], prior["scores"]["supervised"], atol=1e-9, rtol=0
    )
    for k, v in row["scores"].items():
        assert len(v) == len(row["held"]) and np.isfinite(v).all()
        arms.setdefault(k, []).extend(v)
split = read("manifest.json")["split"]
assert sorted(held) == sorted(split["train"][1:]) and set(held).isdisjoint(
    split["test"] + split["val"]
)
for method, stats in read(base / "cv.json").items():
    values = {
        k: np.array(
            v if method == "nonzero" or len(grid["best"][k]) > 1 else arms["baseline"]
        )
        for k, v in arms.items()
    }
    for k, v in values.items():
        np.testing.assert_allclose(np.mean(v), stats["mean_A"][k], atol=1e-12, rtol=0)
        if k == "future":
            continue
        rec = stats["paired"][k]
        d = v - values["future"]
        n = int(np.count_nonzero(d))
        w = int(sum(d > 0))
        assert w == rec["wins"]
        p = min(1.0, sum(comb(n, j) for j in range(min(w, n - w) + 1)) * 2 ** (1 - n))
        assert abs(rec["sign_p"] - p) < 1e-12
        draws = np.random.default_rng(42).choice(d, (10000, len(d)))
        np.testing.assert_allclose(
            np.percentile(draws.mean(1), [2.5, 97.5]), rec["interval_A"], atol=1e-12
        )
print(
    "Verified all folds, selected settings, path-level baseline parity and paired statistics."
)

deleted_lock = read(base / "deletion_lock.json")
assert deleted_lock["design"] == sha(base / "deletion_design.json")
assert read(base / "deletion_design.json")["source"] == sha("cross_readout.py")
assert read(base / "deletion_design.json")["parent"] == sha(base / "lock.json")
assert deleted_lock["grid"] == sha(base / "deletion_grid.json")
grid = read(base / "deletion_grid.json")
for k, rows in grid.items():
    assert min(rows)[1:] == deleted_lock["settings"][k]
    assert [v[1:] for v in rows] == [v[1:] for v in grid["future"]]
deleted = {"prior_" + k: np.asarray(v) for k, v in arms.items()}
rows = [read(base / f"deleted{i}.json") for i in range(5)]
assert all(r["lock"] == sha(base / "deletion_lock.json") for r in rows)
assert sum([r["held"] for r in rows], []) == held
for k in grid:
    deleted[k] = np.concatenate([r["scores"][k] for r in rows])
summary = read(base / "deletion_cv.json")
for k, v in deleted.items():
    assert v.shape == (159,) and np.isfinite(v).all()
    np.testing.assert_allclose(summary["mean_A"][k], v.mean(), atol=1e-12, rtol=0)
    if k == "future":
        continue
    rec = summary["paired"][k]
    delta = v - deleted["future"]
    np.testing.assert_allclose(rec["gain_A"], delta.mean(), atol=1e-12, rtol=0)
    w = int((delta > 0).sum())
    n = int(np.count_nonzero(delta))
    assert w == rec["wins"]
    assert (
        abs(
            rec["sign_p"]
            - min(1.0, sum(comb(n, j) for j in range(min(w, n - w) + 1)) * 2 ** (1 - n))
        )
        < 1e-12
    )
    samples = np.random.default_rng(42).choice(delta, (10000, len(delta)))
    np.testing.assert_allclose(
        np.percentile(samples.mean(1), [2.5, 97.5]),
        rec["interval_A"],
        atol=1e-12,
        rtol=0,
    )
print("Verified path deletion grids and paired comparisons with all previous controls.")

domain_lock = read(base / "domain_lock.json")
assert domain_lock["design"] == sha(base / "domain_design.json")
assert all(sha(k) == v for k, v in read(base / "domain_design.json")["files"].items())
assert domain_lock["grid"] == sha(base / "domain_grid.json")
domain_grid = read(base / "domain_grid.json")
for key, settings in domain_lock["settings"].items():
    assert min(domain_grid[key])[1:] == settings
    if key != "direct":
        assert [r[1:] for r in domain_grid[key]] == [
            r[1:] for r in domain_grid["future"]
        ]
summary = read(base / "domain_cv.json")
vals = domain_lock["validation"]
assert (
    summary["primary"]
    == domain_lock["primary"]
    == min((k for k in vals if k != "future"), key=vals.get)
)
records = [read(base / f"domain{i}.json") for i in range(5)]
assert sum([r["held"] for r in records], []) == held
assert all(r["lock"] == sha(base / "domain_lock.json") for r in records)
for area in ["all", "core", "nmp", "lid"]:
    scores = {
        k: np.concatenate([r["scores"][k][area] for r in records])
        for k in records[0]["scores"]
    }
    if area == "all":
        np.testing.assert_allclose(
            scores["baseline"], arms["baseline"], rtol=0, atol=1e-9
        )
        scores.update(
            {"pooled_" + k: np.array(v) for k, v in arms.items() if k != "baseline"}
        )
        scores.update(
            {
                "deleted_" + k: v
                for k, v in deleted.items()
                if not k.startswith("prior_")
            }
        )
    assert set(scores) == set(summary[area]["mean_A"])
    for k, v in scores.items():
        assert v.shape == (159,) and np.isfinite(v).all()
        np.testing.assert_allclose(
            summary[area]["mean_A"][k], v.mean(), rtol=0, atol=1e-12
        )
        if k == "future":
            continue
        delta = v - scores["future"]
        rec = summary[area]["paired"][k]
        np.testing.assert_allclose(delta.mean(), rec["gain_A"], rtol=0, atol=1e-12)
        n, w = int(np.count_nonzero(delta)), int(sum(delta > 0))
        assert w == rec["wins"]
        assert (
            abs(
                rec["sign_p"]
                - min(
                    1.0,
                    sum(comb(n, j) for j in range(min(w, n - w) + 1)) * 2 ** (1 - n),
                )
            )
            < 1e-12
        )
        draws = np.random.default_rng(42).choice(delta, (10000, len(delta)))
        np.testing.assert_allclose(
            np.percentile(draws.mean(1), [2.5, 97.5]),
            rec["interval_A"],
            atol=1e-12,
            rtol=0,
        )
print(
    "Verified domain choices, held-out path identities and whole-protein and regional results."
)

spec = read(base / "blend_design.json")
cfg = read(base / "blend_lock.json")
assert all(sha(path) == digest for path, digest in spec["files"].items())
assert cfg["design"] == sha(base / "blend_design.json")
for key, weights in cfg["weights"].items():
    w = np.asarray(weights)
    assert w.shape == (3, 5) and (w[:, 0] == 1.0).all()
    assert (w >= 0).all() and (w <= 1.5).all() and ((8 * w) % 1 == 0).all()
    for j, target in enumerate(["geometry", "direct", "present", "future"], 1):
        if target not in spec["families"][key]:
            assert (w[:, j] == 0.0).all()
records = [read(base / f"blend{i}.json") for i in range(5)]
assert all(r["lock"] == sha(base / "blend_lock.json") for r in records)
assert sum([r["held"] for r in records], []) == held
stats = read(base / "blend_cv.json")
assert stats["primary"] == min(["supervised", "present"], key=cfg["validation"].get)
scores = {
    k: np.concatenate([row["scores"][k] for row in records])
    for k in records[0]["scores"]
}
for k, v in scores.items():
    assert v.shape == (159,) and np.isfinite(v).all()
    np.testing.assert_allclose(stats["mean_A"][k], v.mean(), atol=1e-12, rtol=0)
    if k == "future":
        continue
    diff = v - scores["future"]
    rec = stats["paired"][k]
    w = int((diff > 0).sum())
    n = int((diff != 0).sum())
    assert w == rec["wins"]
    assert (
        abs(
            rec["sign_p"]
            - min(1.0, sum(comb(n, j) for j in range(min(w, n - w) + 1)) * 2 ** (1 - n))
        )
        < 1e-12
    )
    draws = np.random.default_rng(42).choice(diff, (10000, len(diff)))
    np.testing.assert_allclose(
        np.percentile(draws.mean(1), [2.5, 97.5]), rec["interval_A"], rtol=0, atol=1e-12
    )
print("Verified frozen domain weights, allowed inputs and paired comparisons.")

evaluation = read(base / "evaluation.json")
assert all(sha(k) == v for k, v in evaluation["files"].items())
test = read(base / "test.json")
assert test["primary"] == evaluation["primary"] == cfg["primary"]
assert test["paths"] == split["test"]
with (
    np.load("runs/readout/predictions.npz") as p,
    np.load("runs/temporal/predictions.npz") as old,
):
    for key in ["path", "t", "truth"]:
        assert np.array_equal(p[key], old[key])
    for key, w in cfg["weights"].items():
        y = p["local_baseline"].copy()
        for mask, weights in zip(domains, w):
            for name, c in zip(
                ["geometry", "direct", "present", "future"], weights[1:]
            ):
                y[:, mask] += c * (
                    p["local_" + name][:, mask] - p["local_baseline"][:, mask]
                )
        np.testing.assert_allclose(y, p[key], rtol=0, atol=1e-10)
    for key, stored in test["scores"].items():
        errors = np.sqrt(((p[key] - p["truth"]) ** 2).sum(-1).mean(-1))
        assert errors.shape == (640,) and np.isfinite(errors).all()
        scores = np.array([errors[p["path"] == path].mean() for path in split["test"]])
        np.testing.assert_allclose(scores, stored, rtol=0, atol=1e-9)
        np.testing.assert_allclose(
            scores.mean(), test["mean_A"][key], rtol=0, atol=1e-9
        )
        if key == "future":
            continue
        rec = test["paired"][key]
        d = scores - test["scores"]["future"]
        w = int((d > 0).sum())
        n = int((d != 0).sum())
        assert rec["wins"] == w
        assert (
            abs(
                rec["sign_p"]
                - min(
                    1.0,
                    sum(comb(n, j) for j in range(min(w, n - w) + 1)) * 2 ** (1 - n),
                )
            )
            < 1e-12
        )
        draws = np.random.default_rng(42).choice(d, (10000, len(d)))
        np.testing.assert_allclose(
            np.percentile(draws.mean(1), [2.5, 97.5]),
            rec["interval_A"],
            rtol=0,
            atol=1e-9,
        )
print(
    "Replayed domain weights and independently verified 640 test forecasts per model."
)
