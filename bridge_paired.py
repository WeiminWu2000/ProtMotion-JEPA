"""Apply the same present-feature correction in both arms, without retuning."""

from bridge import (
    root,
    groups,
    inner,
    load,
    loss,
    np,
    read,
    sha,
    estimate,
    innovations,
    lock,
    t,
)


def main():
    prev = read(root / "results.json")
    val = read(root / "validation.json")
    assert prev["validation"] == sha(root / "validation.json")
    j, gain = val["choice"]["present"]
    lock(
        "paired_plan.json",
        dict(
            source=sha(__file__),
            inputs=sha(root / "results.json"),
            base=sha("bridge.py"),
            correction=[j, gain],
            rule="Identical validation-selected present correction on both prior forecasts. Compare to the strongest non-JEPA arm. Development only. No selection.",
        ),
    )
    results = []
    for i in [5, 0, 1, 2, 3, 4]:
        p = inner(i) if i < 5 else load([f"fold{n}" for n in range(5)])
        v = load([f"fold{i}" if i < 5 else "validation"])
        truth = v.pop("truth")
        prior = estimate(p, v)
        d = gain * innovations(p, v)["present"][j]
        row = {
            k: loss(prior["adaptive_" + k] + d, truth).tolist()
            for k in ["present", "future"]
        }
        ref = prev["folds"][i] if i < 5 else val["scores"]
        np.testing.assert_allclose(row["present"], ref["present"], rtol=0, atol=1e-10)
        print(i, {k: float(np.mean(v)) for k, v in row.items()}, flush=True)
        results.append(row)
        del p, v, prior
    diffs = np.concatenate(
        [np.subtract(r["present"], r["future"]) for r in results[1:]]
    )
    f = np.array([np.mean(r["present"]) - np.mean(r["future"]) for r in results[1:]])
    se = np.sqrt(
        (0.2 + np.mean([len(g) / (160 - len(g)) for g in groups])) * f.var(ddof=1)
    )
    metrics = dict(
        means={
            k: float(np.mean(np.concatenate([r[k] for r in results[1:]]))) for k in row
        },
        gain=float(diffs.mean()),
        wins=int((diffs > 0).sum()),
        fold_gains=f.tolist(),
        exploratory_p=float(2 * t.sf(abs(f.mean() / se), 4)),
    )
    print(metrics)
    lock(
        "paired.json",
        dict(
            plan=sha(root / "paired_plan.json"),
            metrics=metrics,
            validation=results[0],
            folds=results[1:],
        ),
    )


if __name__ == "__main__":
    main()
