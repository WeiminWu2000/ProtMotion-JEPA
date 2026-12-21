"""Independently rescore saved predictions with NumPy."""

from common import read, sha, np

lock = read("advance/lock.json")
assert all(sha(p) == digest for p, digest in lock["files"].items())
manifest = read("manifest.json")
split = manifest["split"]
folds = [read(f"advance/fold{i}.json") for i in range(5)]
held = sum([row["held"] for row in folds], [])
assert sorted(held) == sorted(split["train"][1:])
assert not set(held).intersection(split["val"] + split["test"])
cv = read("advance/cv.json")
for key, mean in cv["mean_A"].items():
    values = np.concatenate([row["scores"][key] for row in folds])
    np.testing.assert_allclose(values.mean(), mean, atol=1e-10, rtol=0)
test = read("advance/test.json")
assert test["paths"] == split["test"]
with (
    np.load("runs/advance/predictions.npz") as pred,
    np.load("runs/bench/predictions.npz") as prior,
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
    for key, stored in test["scores"].items():
        y = pred[key] if key in pred else prior[key]
        assert np.isfinite(y).all() and y.shape == (640, 214, 3)
        errors = np.sqrt(np.square(y.astype(float) - pred["truth"]).sum(-1).mean(-1))
        s = np.array([errors[pred["path"] == p].mean() for p in test["paths"]])
        np.testing.assert_allclose(s, stored, atol=1e-9, rtol=0)
        np.testing.assert_allclose(s.mean(), test["mean_A"][key], atol=1e-9, rtol=0)
print(
    "Verified locks, 159 held-out training paths, 640 targets and all paired test scores."
)
