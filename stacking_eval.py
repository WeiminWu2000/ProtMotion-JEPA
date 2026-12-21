"""Evaluate locked out-of-fold calibration and replay the requested neural baselines."""

from stacking_fit import root, cache, read, save, sha, np, arms, apply, loss
from stack_features import extract
from regional_eval import comparison, holm
from audit_motion import summarize
from fit import freeze, dataset, paths, split, check_lock
from common import lid


def main():
    check_lock()
    plan = read(root / "plan.json")
    assert all(sha(p) == h for p, h in read(root / "design.json")["files"].items())
    assert read(root / "stability.json")["model"] == sha(root / "model.json")
    models = read(root / "model.json")
    primary = min(["present", "supervised"], key=lambda k: models[k]["choice"][0])
    assert models["future"]["choice"][0] < min(
        read("regional/joint_lock.json")["validation"]["future"],
        models[primary]["choice"][0],
    )
    sources = [
        "stacking_eval.py",
        "stacking_check.py",
        "stacking/stability.json",
        "stacking_fit.py",
        "stack_features.py",
        "regional_eval.py",
        "stacking/plan.json",
        "stacking/model.json",
        "stacking/calibration_grid.json",
        "stacking/design.json",
        "stacking/calibration.json",
        "runs/readout/predictions.npz",
        "runs/regional/predictions.npz",
        "runs/bench/predictions.npz",
        "manifest.json",
    ]
    freeze(
        root / "evaluation.json",
        dict(primary=primary, files={p: sha(p) for p in sources}),
    )
    tr, _, st = dataset("train")
    te, n, _ = dataset("test", st)
    assert set(n) == {32} and te[3] is None
    ids = np.repeat(split["test"], n)
    ts = np.concatenate([paths[k]["origins"] for k in split["test"]])
    y = te[2].numpy()
    raw = {k: v.numpy() for k, v in extract(tr, te[:2]).items()}
    out = apply(raw, te[0].numpy().astype(float), models)
    scores = {k: loss(v, y) for k, v in out.items()}
    with (
        np.load("runs/regional/predictions.npz") as regional,
        np.load("runs/readout/predictions.npz") as prior,
        np.load("runs/bench/predictions.npz") as ref,
    ):
        for f in (regional, prior, ref):
            for k, v in [("truth", y), ("t", ts), ("path", ids)]:
                np.testing.assert_array_equal(f[k], v)
        for k in arms:
            np.testing.assert_allclose(regional[k], raw[k], rtol=0, atol=1e-8)
            np.testing.assert_allclose(prior[k], raw["old_" + k], rtol=0, atol=1e-8)
        for k in ["future", "present"]:
            scores["regional_" + k] = loss(regional[k], y)
            scores["readout_" + k] = loss(prior[k], y)
        for k, expected in plan["baseline_scores_A"].items():
            scores[k] = np.mean(
                [
                    loss(ref[f"{k}_plain_{s}"].astype(float), y)
                    for s in plan["neural_seeds"]
                ],
                axis=0,
            )
            assert round(float(scores[k].mean()), 6) == expected
    f = plan["family"]
    stats = summarize(scores)
    d = np.stack([scores[k] - scores["future"] for k in f], axis=1)
    p = comparison(d)
    a = holm(p)
    b = holm([stats["paired"][k]["sign_p"] for k in f])
    for i, k in enumerate(f):
        stats["paired"][k].update(
            flip_p=float(p[i]), holm_flip_p=float(a[i]), holm_sign_p=float(b[i])
        )
    diag = {}
    for k, v in out.items():
        dist = np.linalg.norm(np.diff(v, axis=1), axis=-1)
        diag[k] = dict(
            lid_A=float(loss(v[:, lid], y[:, lid]).mean()),
            outside_fraction=float(np.mean((dist < 3.4) | (dist > 4.2))),
        )
    np.savez(
        cache / "predictions.npz",
        truth=y,
        path=ids,
        t=ts,
        **out,
        **{"raw_" + k: v for k, v in raw.items()},
    )
    save(
        root / "test.json",
        dict(
            primary=primary,
            paths=split["test"],
            scores={k: v.tolist() for k, v in scores.items()},
            diagnostics=diag,
            **stats,
        ),
    )
    print(stats["mean_A"], flush=True)


if __name__ == "__main__":
    main()
