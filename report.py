"""Reduce origins within each path, then compute paired cross-seed differences."""

from common import *
import base64, csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

cfg = read("protocol.yaml")
files = read("runs/locked.json")
assert all(sha(k) == v for k, v in files.items())
p = np.load("runs/predictions.npz")
keys = cfg["split"]["test"]
seeds = cfg["seeds"]
methods = ["persistence", "velocity"] + [a + str(s) for a in "BC" for s in seeds]
truth = p["truth"].astype(float)
with open("windows.csv", "w", newline="") as out:
    w = csv.writer(out)
    w.writerow(["method", "path", "t", "target", "rmsd_A", "lid_A", "outside_fraction"])
    raw = {}
    for name in methods:
        y = p[name].astype(float)
        squared = ((y - truth) ** 2).sum(-1)
        d = np.linalg.norm(np.diff(y, axis=1), axis=-1)
        values = np.stack(
            [
                np.sqrt(squared.mean(1)),
                np.sqrt(squared[:, lid].mean(1)),
                ((d < 3.4) | (d > 4.2)).mean(1),
            ],
            axis=1,
        )
        for k, t, row in zip(p["path"], p["t"], values):
            w.writerow([name, k, t, t + 10, *row])
        raw[name] = np.stack([values[p["path"] == k].mean(0) for k in keys])
for a in "BC":
    raw[a] = np.mean([raw[a + str(s)] for s in seeds], axis=0)
diff = {
    str(s): float((raw["B" + str(s)] - raw["C" + str(s)])[:, 0].mean()) for s in seeds
}
delta = (raw["B"] - raw["C"])[:, 0]
boot = cfg["bootstrap"]
draw = (
    np.random.default_rng(boot["seed"])
    .choice(delta, (boot["paths_with_replacement"], len(keys)))
    .mean(1)
)
ci = np.percentile(draw, boot["percentiles"]).tolist()
fields = ["rmsd_A", "lid_A", "outside_fraction"]
summary = {name: dict(zip(fields, v.mean(0).tolist())) for name, v in raw.items()}
runs = {}
for name in methods[2:]:
    info = read("runs/" + name + ".json")
    runs[name] = {k: info[k] for k in ["parameters", "seconds", "selected"]}
    runs[name]["validation_A"] = info["epochs"][info["selected"] - 1]["val"]
metrics = dict(
    paths=len(keys),
    windows=len(truth),
    scores=summary,
    B_minus_C_A=diff,
    mean_A=float(delta.mean()),
    conditional95_A=ci,
    runs=runs,
)
save("metrics.json", metrics)
with open("metrics.csv", "w", newline="") as out:
    w = csv.writer(out)
    w.writerow(["method", *fields, "B_minus_C_A", "ci_low_A", "ci_high_A"])
    for name, row in summary.items():
        w.writerow(
            [
                name,
                *row.values(),
                diff.get(name[1:], "") if name.startswith("C") else "",
                "",
                "",
            ]
            if name != "C"
            else [name, *row.values(), delta.mean(), *ci]
        )
with open("paths.csv", "w", newline="") as out:
    w = csv.writer(out)
    w.writerow(["path", *raw, "B_minus_C_A"])
    for i, k in enumerate(keys):
        w.writerow([k, *[v[i, 0] for v in raw.values()], delta[i]])

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": "#172c39",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
    }
)
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.35), layout="constrained")
labels = ["Persistence", "Velocity", "B · Temporal", "C · + JEPA"]
scores = [summary[k]["rmsd_A"] for k in ["persistence", "velocity", "B", "C"]]
a.barh(
    range(4), scores, color=["#93a1a9", "#93a1a9", "#147e80", "#2256ce"], height=0.55
)
a.set(
    yticks=range(4),
    yticklabels=labels,
    xlim=(0, max(scores) * 1.24),
    xlabel="Mean path Cα RMSD (Å)   ·   lower is better",
)
a.invert_yaxis()
for i, v in enumerate(scores):
    a.text(v + max(scores) * 0.02, i, f"{v:.4f}", va="center")
a.set_title("Ten saved frames ahead", loc="left", weight="bold", pad=15)
b.axvline(0, color="#a0aeb3", ls="--")
b.scatter(np.sort(delta), np.arange(len(keys)), color="#2256ce", s=28)
b.errorbar(
    delta.mean(),
    -2,
    xerr=[[delta.mean() - ci[0]], [ci[1] - delta.mean()]],
    fmt="D",
    color="#ac5d10",
    capsize=5,
)
b.set(
    yticks=[-2, 9.5],
    yticklabels=["Mean and\n95% interval", "20 paths"],
    xlabel="B − C (Å)   ·   positive favors JEPA",
    ylim=(-4, 21),
)
b.set_title("Paired differences across seeds", loc="left", weight="bold", pad=15)
b.ticklabel_format(axis="x", style="plain", useOffset=False)
fig.savefig("demo/results.svg")
plt.close(fig)


def encode(a):
    return base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode()


records = []
for k in keys:
    sel = p["path"] == k
    ts = p["t"][sel]
    h = p["history"][sel]
    assert np.array_equal(h, np.load("cache/" + k + ".npy")[history(ts), :, 1])
    records.append(
        dict(
            id=k,
            t=ts.tolist(),
            history=encode(h),
            truth=encode(p["truth"][sel]),
            B=encode(p["B42"][sel]),
            C=encode(p["C42"][sel]),
        )
    )
Path("demo/data.js").write_text(
    "const study="
    + json.dumps(dict(paths=records, metrics=metrics), separators=(",", ":"))
    + ";\n"
)
print(json.dumps(metrics, indent=2))
