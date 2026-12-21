"""Report all five exploratory primary comparisons, including unfavorable rounds."""

import csv
from math import comb
from common import read, save, np, lid

rounds = ["advance", "history", "innovation", "temporal", "readout"]
current = read("readout/test.json")
ids = current["paths"]
assert len(set(ids)) == 20
records = []
for name in rounds:
    result = read(name + "/test.json")
    assert result["paths"] == ids
    control = result.get("primary", "control")
    d = np.subtract(result["scores"][control], result["scores"]["future"])
    assert (d != 0).all()
    w = int((d > 0).sum())
    p = min(1.0, 2 * sum(comb(20, i) for i in range(min(w, 20 - w) + 1)) / 2**20)
    assert p == result["paired"][control]["sign_p"]
    # Secondary sensitivity analysis on the mean, assuming sign symmetry.
    count = 0
    for start in range(0, 2**20, 2**14):
        ix = np.arange(start, start + 2**14, dtype=np.int64)
        signs = 1 - 2 * ((ix[:, None] >> np.arange(20)) & 1)
        count += int((np.abs(signs @ d) >= abs(d.sum()) - 1e-14).sum())
    records.append(
        dict(
            round=name,
            control=control,
            gain_A=float(d.mean()),
            wins=w,
            sign_p=p,
            flip_p=count / 2**20,
        )
    )
for key in ["sign_p", "flip_p"]:
    upper = 0
    for i, r in enumerate(sorted(records, key=lambda r: r[key])):
        upper = max(upper, min(1.0, r[key] * (len(records) - i)))
        r["holm_" + key] = upper
save("readout/rounds.json", records)

with open("benchmark/paths.csv") as f:
    rows = list(csv.DictReader(f))
assert [r["path"] for r in rows] == ids
series = {k: np.array([float(r[k]) for r in rows]) for k in rows[0] if k != "path"}
series.update({k: np.asarray(v) for k, v in current["scores"].items()})
with open("readout/comparison.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(
        [
            "method",
            "mean_A",
            "minus_future_A",
            "relative_reduction_percent",
            "future_wins",
            "lower_A",
            "upper_A",
            "sign_p",
        ]
    )
    for key, v in sorted(series.items(), key=lambda kv: kv[1].mean()):
        d = v - series["future"]
        lo, hi = np.quantile(
            np.random.default_rng(42).choice(d, (10000, len(d))).mean(1), [0.025, 0.975]
        )
        w = int((d > 0).sum())
        n = int((d != 0).sum())
        p = min(1.0, 2 * sum(comb(n, i) for i in range(min(w, n - w) + 1)) / 2**n)
        writer.writerow(
            [key, v.mean(), d.mean(), 100 * d.mean() / v.mean(), w, lo, hi, p]
        )
with np.load("runs/readout/predictions.npz") as pred:
    stats = {}
    for k in ["future", "present", "supervised"]:
        x = pred[k]
        distance = np.linalg.norm(np.diff(x, axis=1), axis=2)
        err = np.sqrt(np.square(x[:, lid] - pred["truth"][:, lid]).sum(-1).mean(-1))
        stats[k] = dict(
            lid_A=float(err.reshape(20, 32).mean(1).mean()),
            outside_fraction=float(((distance < 3.4) | (distance > 4.2)).mean()),
        )
    save("readout/diagnostics.json", stats)
print(records[-1])
