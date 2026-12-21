"""Re-fit the validation-selected closed-form estimators on disjoint paths."""

from motion import (
    read,
    save,
    sha,
    np,
    Path,
    split,
    dataset,
    torch,
    rms,
    bypath,
    check_lock,
    data_for,
)
from paired_motion import evaluate
from fit import freeze, paths
from math import comb


def summarize(scores):
    f = np.array(scores["future"])
    stats = {}
    ix = np.random.default_rng(42).integers(len(f), size=(10000, len(f)))
    for key, values in scores.items():
        if key == "future":
            continue
        d = np.array(values) - f
        w = int((d > 0).sum())
        n = int((d != 0).sum())
        stats[key] = dict(
            gain_A=float(d.mean()),
            percent=float(100 * d.mean() / np.mean(values)),
            wins=w,
            interval_A=np.quantile(d[ix].mean(1), [0.025, 0.975]).tolist(),
            sign_p=min(
                1.0, 2 * sum(comb(n, j) for j in range(min(w, n - w) + 1)) / 2**n
            ),
        )
    return dict(mean_A={k: float(np.mean(v)) for k, v in scores.items()}, paired=stats)


def fit_predict(tr, va, n, choices):
    assert va[3] is None
    masked = (*va[:2], torch.zeros_like(va[2]), None)
    selected, _, _, pred = evaluate(tr, masked, n, choices)
    assert selected == choices
    return {k: p.reshape(-1, 214, 3) for k, p in pred.items()}


def score(pred, truth, n):
    return {k: bypath(rms(v, truth), n).tolist() for k, v in pred.items()}


def main():
    check_lock()
    val = read("advance/validation.json")
    choices = val["selected"]
    assert choices["control"] == choices["future"]
    files = [
        "motion.py",
        "adaptive.py",
        "paired_motion.py",
        __file__,
        "advance/validation.json",
        "advance/grid.json",
        "advance/filter_screen.json",
        "benchmark/lock.json",
        "linear_jepa.py",
        "fit.py",
        "common.py",
        "manifest.json",
    ]
    freeze(
        "advance/lock.json",
        dict(
            files={Path(p).name if p == __file__ else p: sha(p) for p in files},
            choices=choices,
            primary="control minus future mean trajectory RMSD in Angstroms. Exploratory reuse of 20 test paths. Whole-path bootstrap 10000 seed 42. Two-sided sign test.",
        ),
    )
    ids = split["train"]
    records = []
    for i, group in enumerate(
        np.array_split(np.random.default_rng(42).permutation(ids[1:]), 5)
    ):
        held = group.tolist()
        fit_ids = [k for k in ids if k not in held]
        assert ids[0] in fit_ids and not set(held).intersection(fit_ids)
        dest = Path(f"advance/fold{i}.json")
        if not dest.exists():
            tr, va, n, _ = data_for(fit_ids, held)
            scores = score(fit_predict(tr, va, n, choices), va[2], n)
            save(dest, dict(held=held, scores=scores, lock=sha("advance/lock.json")))
        record = read(dest)
        assert record["held"] == held and record["lock"] == sha("advance/lock.json")
        records.append(record)
        print(i, summarize(record["scores"])["mean_A"], flush=True)
    cv = {k: sum([r["scores"][k] for r in records], []) for k in choices}
    assert len(cv["future"]) == 159
    save("advance/cv.json", summarize(cv))
    tr, va, n, st = data_for()
    val_scores = score(fit_predict(tr, va, n, choices), va[2], n)
    for k in choices:
        np.testing.assert_allclose(val_scores[k], val["scores"][k], rtol=0, atol=1e-9)
    te, n, _ = dataset("test", st)
    pred = fit_predict(tr, te, n, choices)
    scores = score(pred, te[2], n)
    ids = np.repeat(split["test"], n)
    ts = np.concatenate([paths[k]["origins"] for k in split["test"]])
    with np.load("runs/bench/predictions.npz") as old:
        assert (
            np.array_equal(ids, old["path"])
            and np.array_equal(ts, old["t"])
            and np.array_equal(old["truth"], te[2].numpy())
        )
        scores.update(
            score(
                {
                    k: torch.from_numpy(old[k])
                    for k in [
                        "temporal_future",
                        "equal_scale_control",
                        "temporal_plain",
                    ]
                },
                te[2],
                n,
            )
        )
    np.savez(
        "runs/advance/predictions.npz",
        path=ids,
        t=ts,
        truth=te[2].numpy(),
        **{k: v.numpy() for k, v in pred.items()},
    )
    result = dict(paths=split["test"], scores=scores, **summarize(scores))
    save("advance/test.json", result)
    print(summarize(scores), flush=True)


if __name__ == "__main__":
    main()
