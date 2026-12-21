"""Plot the neural baselines and the matched target comparison from saved scores."""

from pathlib import Path
import json
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


def plot_baselines(root, doc):
    models = [
        ("transformer", "Transformer", "#915826", "^"),
        ("gvp", "GVP-GNN", "#79569e", "s"),
        ("egnn", "EGNN", "#416a9b", "D"),
        ("future", "ProtMotion-JEPA", "#00796e", "o"),
    ]
    ink = "#162f42"
    scores = {key: np.asarray(doc["scores"][key]) for key, *_ in models}
    n = len(doc["paths"])
    order = np.argsort(scores["future"])
    fig, ax = plt.subplots(figsize=(10, 4.9))
    fig.subplots_adjust(left=0.10, right=0.96, bottom=0.19, top=0.69)
    wins = np.ones(n, dtype=bool)
    for offset, (key, label, color, marker) in zip([0, -0.14, 0.14, 0], models):
        y = scores[key]
        np.testing.assert_allclose(y.mean(), doc["means"][key], atol=1e-12, rtol=0)
        if key != "future":
            wins &= y > scores["future"]
            np.testing.assert_allclose(
                100 * (1 - scores["future"].mean() / y.mean()),
                doc["comparisons"][key]["percent"],
            )
        ax.scatter(
            np.arange(n) + offset,
            y[order],
            marker=marker,
            color=color,
            s=52 if key == "future" else 34,
            label=label,
            zorder=3,
            edgecolors="white",
            linewidths=0.5,
        )
    fig.text(
        0.055,
        0.90,
        f"ProtMotion-JEPA beat all three baselines on {wins.sum()} of {n} paths",
        size=17,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.055,
        0.825,
        "Mean Cα RMSD per path (Å)  ·  Lower is better  ·  32 forecasts per path",
        size=12,
        color=ink,
    )
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.01),
        ncol=4,
        frameon=False,
        borderaxespad=0,
        handletextpad=0.3,
        labelcolor=ink,
    )
    ax.set(
        xticks=np.arange(n),
        xticklabels=[doc["paths"][i].split("_")[0][-3:] for i in order],
        xlim=(-0.6, n - 0.4),
    )
    ax.tick_params(length=0, pad=6, colors=ink, labelsize=9)
    ax.grid(axis="y", color="#dae2e8", lw=0.8)
    ax.set_xlabel(
        "DIMS path ID, ordered by ProtMotion-JEPA error", labelpad=12, color=ink
    )
    ax.spines[:].set_visible(False)
    fig.savefig(
        root / "baseline_paths.svg",
        metadata={
            "Date": None,
            "Title": "Test RMSD for ProtMotion-JEPA and three neural baselines",
        },
    )
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parent / "bridge"
    doc = json.loads((root / "axes_test.json").read_text())
    diff = np.subtract(doc["scores"]["present"], doc["scores"]["future"]) * 1000
    assert int((diff > 0).sum()) == doc["comparisons"]["present"]["wins"]
    order = np.argsort(diff)
    mpl.rcParams.update(
        {
            "svg.fonttype": "none",
            "svg.hashsalt": "protmotion-jepa",
            "font.family": "DejaVu Sans",
            "font.size": 11,
        }
    )
    plot_baselines(root, doc)
    ink = "#162f42"
    teal = "#00796e"
    rust = "#b44b33"
    fig, ax = plt.subplots(figsize=(10, 4.5))
    fig.subplots_adjust(left=0.105, bottom=0.22, right=0.96, top=0.76)
    fig.text(
        0.06,
        0.89,
        f"Future features improved {sum(diff > 0)} of {len(diff)} paths",
        weight="bold",
        size=19,
        color=ink,
    )
    fig.text(
        0.06,
        0.81,
        "Current-target error minus future-target error, in thousandths of an ångström",
        color=ink,
        size=12,
    )
    ax.axhline(0, color=ink, lw=1)
    ax.axhline(diff.mean(), color="#677987", lw=1.2, ls="--")
    ax.text(
        0.1, diff.mean() + 0.04, f"Mean  +{diff.mean():.3f}", color=ink, fontsize=10
    )
    for j, i in enumerate(order):
        col = teal if diff[i] > 0 else rust
        ax.vlines(j, 0, diff[i], color=col, lw=3)
        ax.scatter(
            j, diff[i], color=col, s=54, zorder=3, marker="o" if diff[i] > 0 else "v"
        )
    ax.set(
        xticks=np.arange(len(diff)),
        xticklabels=[doc["paths"][i].split("_")[0][-3:] for i in order],
        ylim=(-0.38, 0.94),
        xlim=(-0.65, len(diff) - 0.35),
        yticks=[-0.3, 0, 0.3, 0.6, 0.9],
    )
    ax.tick_params(length=0, pad=7, colors=ink, labelsize=9)
    ax.set_xlabel("DIMS path ID, ordered by change in error", labelpad=12, color=ink)
    ax.spines[:].set_visible(False)
    fig.savefig(
        root / "paired_paths.svg",
        metadata={
            "Date": None,
            "Title": "Forecast error difference on each of 20 DIMS paths",
        },
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
