"""Draw the measured benchmark and paired effects. No model selection here."""

import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import read, np

m = read("benchmark/metrics.json")["scores"]
rows = list(csv.DictReader(open("benchmark/paths.csv")))
names = {
    "transformer": "Transformer",
    "egnn": "EGNN",
    "gvp": "GVP-GNN",
    "ridge": "Coordinate Ridge",
    "B": "ESM-IF1 + GRU",
    "linear_future": "Linear JEPA + GRU",
    "temporal_plain": "Temporal Ridge",
    "temporal_control": " + reconstruction",
    "temporal_future": " + Linear JEPA",
}
order = [
    "B",
    "linear_future",
    "transformer",
    "egnn",
    "gvp",
    "ridge",
    "temporal_plain",
    "temporal_control",
    "temporal_future",
]
ink = "#172f3e"
teal = "#00746c"
blue = "#184dc9"
gray = "#637a89"
plt.rcParams.update(
    {
        "font.size": 11,
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#bac9d0",
        "svg.fonttype": "none",
    }
)
fig, (ax, b) = plt.subplots(
    1, 2, figsize=(13, 5.9), gridspec_kw={"width_ratios": [1.23, 1]}
)
fig.subplots_adjust(left=0.17, right=0.96, top=0.73, bottom=0.23, wspace=0.31)
fig.text(
    0.028, 0.918, "Forecasting adenylate kinase opening", weight="bold", fontsize=20
)
fig.text(
    0.028,
    0.85,
    "8 observed frames   /   10 frames ahead   /   20 previously examined test paths   /   640 windows",
    color=gray,
    fontsize=12,
)
ax.set_title(
    "Mean path Cα RMSD  ·  lower is better",
    loc="left",
    weight="bold",
    fontsize=12,
    pad=13,
)
score = np.array([m[k]["rmsd_A"] for k in order])
lo = np.floor(score.min() * 100) / 100 - 0.005
hi = score.max() + 0.019
for i, (k, v) in enumerate(zip(order, score)):
    color = (
        blue if k == "temporal_future" else teal if k == "temporal_control" else gray
    )
    ax.plot([lo, v], [i, i], lw=1.6, color="#d4e0e4")
    ax.scatter(v, i, color=color, s=56, zorder=3)
    ax.text(v + 0.002, i, f"{v:.5f}", va="center", color=color, fontsize=10)
ax.set(
    xlim=(lo, hi),
    ylim=(len(order) - 0.45, -0.55),
    yticks=range(len(order)),
    yticklabels=[names[k] for k in order],
    xlabel="RMSD (Å)",
)
ax.tick_params(axis="y", length=0, pad=7)
ax.axhline(5.5, color="#c4d4dc", ls="--")
delta = (
    np.sort([float(r["temporal_control"]) - float(r["temporal_future"]) for r in rows])
    * 1000
)
d = m["temporal_control"]
b.set_title(
    "Reconstruction − JEPA  ·  positive favors JEPA",
    loc="left",
    weight="bold",
    fontsize=12,
    pad=13,
)
b.axvline(0, color="#82939d", ls="--", lw=1.3)
b.scatter(
    delta, np.arange(len(delta)), s=30, color=[blue if x > 0 else teal for x in delta]
)
avg = d["minus_future_A"] * 1000
low, high = np.array(d["ci95_A"]) * 1000
b.errorbar(avg, -2, xerr=[[avg - low], [high - avg]], color=ink, capsize=5, fmt="D")
b.set(
    ylim=(-3.3, 20),
    yticks=[-2, 9.5],
    yticklabels=["Mean", "20 paths"],
    xlabel="Paired RMSD difference (10⁻³ Å)",
)
b.tick_params(axis="y", length=0)
fig.text(
    0.028,
    0.09,
    f"Linear JEPA improved {d['future_wins']} of 20 paths. Mean gain {avg / 1000:.6f} Å   ·   95% path bootstrap interval [{low / 1000:.6f}, {high / 1000:.6f}] Å.",
    weight="bold",
)
fig.text(
    0.028,
    0.035,
    "Exploratory comparison on directed DIMS simulations. Neural results average three seeds. Ridge fits are deterministic.",
    color=gray,
    fontsize=10,
)
for ext in ("svg", "png"):
    fig.savefig("benchmark/comparison." + ext, dpi=135)
