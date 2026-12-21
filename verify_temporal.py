"""Audit development-only selection and trajectory-level paired gains."""

from common import read, sha, np
from math import comb

design = read("temporal/design.json")
lock = read("temporal/lock.json")
dev = read("temporal/validation.json")
cv = read("temporal/cv.json")
assert design["source"] == lock["source"] == sha("temporal_pool.py")
assert lock["grid"] == sha("temporal/validation.json")
grid = dev["trials"]
assert all(row[1] in design["pools"] for rows in grid.values() for row in rows)
for k, rows in grid.items():
    assert min(rows) == dev["selected"][k]
    assert min(rows)[1:] == lock["choices"][k]
    if k != "supervised":
        assert [r[1:] for r in rows] == [r[1:] for r in grid["future"]]
winner = min(["future", "future_change"], key=dev["selected"].get)
primary = min(["supervised", "control", "past_change"], key=dev["selected"].get)
assert (
    cv["winner"] == lock["winner"] == winner
    and cv["control"] == lock["control"] == primary
)
folds = [read(f"temporal/fold{i}.json") for i in range(5)]
split = read("manifest.json")["split"]
held = sum([row["held"] for row in folds], [])
assert sorted(held) == sorted(split["train"][1:])
assert set(held).isdisjoint(split["val"] + split["test"])
assert all(row["lock"] == sha("temporal/lock.json") for row in folds)
for i, row in enumerate(folds):
    assert all(len(scores) == len(row["held"]) for scores in row["scores"].values())
    assert row["held"] == read(f"innovation/fold{i}.json")["held"]
    d = np.subtract(row["scores"][primary], row["scores"][winner])
    np.testing.assert_allclose(np.mean(d), cv["fold_gains_A"][i], atol=1e-12, rtol=0)


def scores(key):
    return np.concatenate([row["scores"][key] for row in folds])


for k, record in cv["paired"].items():
    delta = scores(k) - scores(winner)
    n = len(delta)
    w = int(sum(delta > 0))
    assert n == 159 and w == record["wins"]
    np.testing.assert_allclose(record["gain_A"], delta.mean(), atol=1e-12)
    ix = np.random.default_rng(42).choice(delta, (10000, n))
    ci = np.percentile(ix.mean(1), [2.5, 97.5])
    np.testing.assert_allclose(ci, record["interval_A"], atol=1e-12)
    nz = int(sum(delta != 0))
    p = min(1.0, sum(comb(nz, j) for j in range(min(w, nz - w) + 1)) * 2 ** (1 - nz))
    assert abs(record["sign_p"] - p) < 1e-12
assert cv["passed"] == (
    min(cv["fold_gains_A"]) > 0 and cv["paired"][primary]["interval_A"][0] > 0
)
print(
    "Verified validation grid, all 159 held-out path identities, paired estimates and screen decision."
)
