"""Independently rescore saved predictions with NumPy."""

from math import comb
import sys
from common import read, sha, np

root = sys.argv[1] if len(sys.argv) > 1 else "history"
assert root in {"history", "innovation", "temporal"}
lock = read(f"{root}/lock.json" if root != "temporal" else "temporal/evaluation.json")
assert all(sha(p) == digest for p, digest in lock["files"].items())
manifest = read("manifest.json")
split = manifest["split"]
folds = [read(f"{root}/fold{i}.json") for i in range(5)]
held = sum([row["held"] for row in folds], [])
assert sorted(held) == sorted(split["train"][1:])
assert not set(held).intersection(split["val"] + split["test"])
cv = read(f"{root}/cv.json")
for key, mean in cv["mean_A"].items():
    values = np.concatenate([row["scores"][key] for row in folds])
    np.testing.assert_allclose(values.mean(), mean, atol=1e-10, rtol=0)
test = read(f"{root}/test.json")
assert test["paths"] == split["test"]
with (
    np.load(f"runs/{root}/predictions.npz") as pred,
    np.load("runs/advance/predictions.npz") as prior,
):
    for key in ["t", "path", "truth"]:
        assert np.array_equal(pred[key], prior[key])
    for path in split["test"]:
        mask = pred["path"] == path
        t = pred["t"][mask]
        assert t.tolist() == manifest["paths"][path]["origins"]
        assert np.array_equal(
            pred["truth"][mask], np.load("cache/" + path + ".npy")[t + 10, :, 1, :]
        )
    if root == "temporal":
        with np.load("runs/innovation/predictions.npz") as older:
            for key in ["future", "control", "supervised", "no_aux"]:
                assert np.array_equal(pred["prior_" + key], older[key])
    if root == "innovation":
        with np.load("runs/history/predictions.npz") as older:
            for key in ["future", "control"]:
                assert np.array_equal(pred["previous_" + key], older[key])
    for key, stored in test["scores"].items():
        y = pred[key] if key in pred else prior[key.removeprefix("prior_")]
        assert np.isfinite(y).all() and y.shape == (640, 214, 3)
        errors = np.sqrt(np.square(y.astype(float) - pred["truth"]).sum(-1).mean(-1))
        s = np.array([errors[pred["path"] == p].mean() for p in test["paths"]])
        np.testing.assert_allclose(s, stored, atol=1e-9, rtol=0)
        np.testing.assert_allclose(s.mean(), test["mean_A"][key], atol=1e-9, rtol=0)
assert all(row["lock"] == sha(f"{root}/lock.json") for row in folds)
if root == "temporal":
    val = {
        "mean_A": {
            k: v[0]
            for k, v in read("temporal/validation.json")["selected"].items()
            if k != "future_change"
        }
    }
else:
    val = read(f"{root}/selection.json")
assert test["primary"] == min(
    (k for k in val["mean_A"] if k != "future"), key=val["mean_A"].get
)
for key, rec in test["paired"].items():
    d = np.array(test["scores"][key]) - test["scores"]["future"]
    wins = int((d > 0).sum())
    count = int((d != 0).sum())
    assert rec["wins"] == wins
    p = min(
        1.0,
        2 * sum(comb(count, k) for k in range(min(wins, count - wins) + 1)) / 2**count,
    )
    assert abs(p - rec["sign_p"]) < 1e-12
    ix = np.random.default_rng(42).choice(d, size=(10000, len(d)))
    np.testing.assert_allclose(
        np.percentile(ix.mean(1), [2.5, 97.5]), rec["interval_A"], atol=1e-12
    )
    np.testing.assert_allclose(d.mean(), rec["gain_A"], atol=1e-12)
print(
    "Verified locks, 159 held-out training paths, 640 targets and all paired test scores."
)
