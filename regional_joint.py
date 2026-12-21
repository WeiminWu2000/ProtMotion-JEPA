"""Measure the incremental value of predictive heads on the full present-feature model."""

from regional_stack import (
    components,
    combine,
    directions,
    forms,
    tune,
    metric,
    score,
    root,
    read,
    save,
    sha,
    freeze,
    check_lock,
    np,
    torch,
    domains,
    split,
    data_for,
    summarize,
)


def predict(prev, local, weights):
    out = combine(prev, local, read(root / "stack_lock.json")["weights"])
    out["future_only"] = out["future"]
    base, terms = directions(prev, local, "present")
    _, extra = directions(prev, local, "future")
    terms += extra[-2:]
    mixed = base.clone()
    for mask, w in zip(domains, weights):
        for term, c in zip(terms, w[1:]):
            if c:
                mixed[:, mask] += c * term[:, mask]
    out["future"] = mixed
    return out


def fit_weights(tr, va, n):
    prev, local = components(tr, va[:2])
    base, terms = directions(prev, local, "present")
    _, extra = directions(prev, local, "future")
    G = forms(base, terms + extra[-2:], va[2])
    W = tune(G)
    predicted = predict(prev, local, W.tolist())
    vals = score(predicted, va[2], n)
    np.testing.assert_allclose(metric(G, W).numpy(), vals["future"], rtol=0, atol=1e-10)
    return W.tolist(), {k: float(np.mean(v)) for k, v in vals.items()}


def main():
    check_lock()
    prior = read(root / "stack_lock.json")
    freeze(
        root / "joint_design.json",
        dict(
            source=sha(__file__),
            previous=sha(root / "stack_lock.json"),
            plan=sha(root / "comparison_plan.json"),
            rule="Consider the union of present and predictive heads with the same weight grid. Keep the lowest validation RMSD predictive candidate, and use precisely the same present and supervised controls. Report both predictive variants on development data.",
        ),
    )
    lock = root / "joint_lock.json"
    if not lock.exists():
        W, means = fit_weights(*data_for()[:3])
        for k in ["supervised", "present"]:
            assert abs(means[k] - min(prior["validation"][k].values())) < 1e-10
        winner = min(["future", "future_only"], key=means.get)
        freeze(
            lock,
            dict(
                weights=W,
                validation=means,
                winner=winner,
                primary=prior["primary"],
                design=sha(root / "joint_design.json"),
            ),
        )
    opt = read(lock)
    assert opt["design"] == sha(root / "joint_design.json")
    print(opt["validation"], opt["winner"], flush=True)
    rows = []
    for i in range(5):
        ref = read(f"readout/blend{i}.json")
        held = ref["held"]
        keep = [k for k in split["train"] if k not in held]
        assert set(held).isdisjoint(keep) and len(keep) + len(held) == 160
        f = root / f"joint{i}.json"
        if not f.exists():
            tr, va, n, _ = data_for(keep, held)
            prev, local = components(tr, va[:2])
            pred = predict(prev, local, opt["weights"])
            scores = score(pred, va[2], n)
            for key in ["future", "present", "supervised"]:
                scores["old_" + key] = ref["scores"][key]
            save(f, dict(held=held, scores=scores, lock=sha(lock)))
        row = read(f)
        assert row["held"] == held and row["lock"] == sha(lock)
        rows.append(row["scores"])
        print(i, {k: np.mean(v) for k, v in row["scores"].items()}, flush=True)
    totals = {k: np.concatenate([s[k] for s in rows]) for k in rows[0]}
    if opt["winner"] == "future_only":
        totals["future"], totals["full"] = totals.pop("future_only"), totals["future"]
    save(root / "joint_cv.json", summarize(totals))


if __name__ == "__main__":
    main()
