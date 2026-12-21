"""Show the size and consistency of paired gains on the reused test set."""

import matplotlib
import sys

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import read, np

root = sys.argv[1] if len(sys.argv) > 1 else "history"
assert root in {"history", "innovation", "readout", "regional", "stacking"}
test = read(f"{root}/test.json")
primary = test["primary"]
scores = test["scores"]
colors = ["#03786E", "#B34D33"]
fig, axes = plt.subplots(
    1, 2, figsize=(10, 4.6), gridspec_kw={"width_ratios": [1.1, 1]}
)
fig.subplots_adjust(left=0.08, right=0.97, top=0.73, bottom=0.24, wspace=0.35)
fig.text(
    0.055,
    0.91,
    "AdK forecasts with state-dependent weights"
    if root == "stacking"
    else "Regional JEPA and the strongest non-JEPA control"
    if root == "regional"
    else "Eight-frame JEPA on adenylate kinase"
    if root == "history"
    else "Domain-specific forecasts of adenylate kinase"
    if root == "readout"
    else "Predicting residual motion in adenylate kinase",
    size=17,
    weight="bold",
    color="#192f43",
)
fig.text(
    0.055,
    0.84,
    "Exploratory comparison on 20 previously examined DIMS paths, 32 forecasts per path",
    size=10,
    color="#465568",
)
a, b = axes
names = {
    "coords": "Coordinates",
    "direct": "Direct ESM",
    "control": "Tuned reconstruction",
    "matched": "Matched reconstruction",
    "future": "Linear JEPA",
}
if root == "innovation":
    if "no_aux" in scores:
        names["no_aux"] = "Matched supervision"
    names.update(
        supervised="Coordinate supervision",
        future="JEPA",
        previous_control="Prior reconstruction",
    )
if root == "readout":
    names = dict(
        previous_future="Previous JEPA",
        local_baseline="Previous supervised",
        local_geometry="Local coordinate correction",
        local_future="Local ESM correction",
        supervised="Supervised blend",
        present="Present ESM blend",
        future="Future ESM blend",
    )
if root == "regional":
    names = dict(
        transformer="Transformer",
        gvp="GVP-GNN",
        egnn="EGNN",
        previous_non_jepa="Previous non-JEPA",
        previous_future="Previous JEPA",
        supervised="Supervised",
        present="Present ESM control",
        future="Regional JEPA",
    )
if root == "stacking":
    names = dict(
        transformer="Transformer",
        gvp="GVP-GNN",
        egnn="EGNN",
        regional_present="Regional non-JEPA",
        readout_future="Previous best JEPA",
        supervised="Supervised",
        present="Present ESM control",
        future="Stacked JEPA",
    )
keys = sorted(names, key=lambda k: test["mean_A"][k], reverse=True)
values = [test["mean_A"][k] for k in keys]
for i, k in enumerate(keys):
    c = colors[0] if k == "future" else "#455c73"
    a.text(
        0,
        i,
        names[k],
        transform=a.get_yaxis_transform(),
        va="center",
        color=c,
        fontsize=10,
        weight="bold" if k == "future" else "normal",
    )
    a.text(
        0.99,
        i,
        f"{values[i]:.6f}",
        transform=a.get_yaxis_transform(),
        ha="right",
        va="center",
        color=c,
        fontsize=11,
        weight="bold" if k == "future" else "normal",
    )
    a.axhline(i + 0.5, color="#dbe3e6", lw=0.8)
a.set_ylim(len(keys) - 0.4, -0.5)
a.axis("off")
a.set_title(
    "Mean path RMSD (Å)  ·  lower is better", loc="left", fontsize=11, weight="bold"
)
d = 1000 * (np.array(scores[primary]) - scores["future"])
order = np.argsort(d)
b.bar(
    np.arange(len(d)),
    d[order],
    color=[colors[int(x < 0)] for x in d[order]],
    width=0.78,
)
b.axhline(0, color="#39485b", lw=0.8)
b.spines[["top", "left", "right"]].set_visible(False)
b.spines["bottom"].set_color("#ced9dd")
b.set_xticks([])
b.tick_params(axis="y", length=0, labelsize=9)
b.set_xlabel("One bar per path, sorted by difference", fontsize=9)
b.set_title("RMSD reduction (10⁻³ Å)", loc="left", fontsize=11, weight="bold")
fig.text(
    0.08,
    0.105,
    f"Against {names[primary].lower().replace('esm', 'ESM')}, JEPA improved {sum(d > 0)} of {len(d)} paths. Positive bars favor JEPA.",
    size=10,
    color="#192f43",
)
lo, hi = test["paired"][primary]["interval_A"]
fig.text(
    0.08,
    0.05,
    f"Mean reduction {d.mean() / 1000:.6f} Å    ·    95% path bootstrap interval [{lo:.6f}, {hi:.6f}] Å",
    size=9,
    color="#465568",
)
fig.savefig(f"{root}/comparison.png", dpi=175)
