"""One locked replay against the requested baselines and non-JEPA controls."""

from regional_stack import (
    components,
    score,
    root,
    read,
    save,
    sha,
    freeze,
    check_lock,
    arms,
    np,
    split,
    summarize,
)
from regional_joint import predict
from fit import dataset, paths
from common import lid
import csv


def comparison(diffs):
    # Enumerate all sign assignments, in batches to limit memory.
    n = len(diffs)
    assert n == 20
    count = np.zeros(diffs.shape[1], dtype=int)
    for offset in range(0, 2**n, 2**14):
        numbers = np.arange(offset, offset + 2**14)
        signs = 1.0 - 2.0 * ((numbers[:, None] >> np.arange(n)) & 1)
        count += (np.abs(signs @ diffs) >= np.abs(diffs.sum(0)) - 1e-13).sum(0)
    return count / (2**n)


def holm(p):
    p = np.asarray(p)
    i = np.argsort(p)
    adjusted = np.minimum(1.0, np.maximum.accumulate(p[i] * np.arange(len(p), 0, -1)))
    return adjusted[np.argsort(i)]


def selected(prev, local, config):
    out = predict(prev, local, config["weights"])
    if config["winner"] == "future_only":
        out["future"] = out["future_only"]
    return {k: out[k] for k in arms}


def locked():
    check_lock()
    for name in ["design", "stack_design"]:
        assert all(
            sha(k) == v for k, v in read(root / (name + ".json"))["files"].items()
        )
    config = read(root / "joint_lock.json")
    assert config["design"] == sha(root / "joint_design.json")
    assert read(root / "joint_design.json")["source"] == sha("regional_joint.py")
    assert config["primary"] == min(
        ["present", "supervised"], key=config["validation"].get
    )
    prev = read("readout/blend_lock.json")
    stats = read(root / "joint_cv.json")
    plan = read(root / "comparison_plan.json")
    assert config["validation"][config["winner"]] < prev["validation"]["future"]
    assert stats["mean_A"]["future"] < stats["mean_A"]["old_future"]
    files = [
        "regional_eval.py",
        "regional_joint.py",
        "regional/joint_lock.json",
        "regional/joint_cv.json",
        "regional/joint_design.json",
        "regional/stack_lock.json",
        "regional/stack_cv.json",
        "regional/comparison_plan.json",
        "regional/stack_design.json",
        "regional/design.json",
        "regional/settings.json",
        "readout/blend_lock.json",
        "runs/readout/predictions.npz",
        "runs/bench/predictions.npz",
        "benchmark/paths.csv",
        "manifest.json",
    ]
    freeze(
        root / "evaluation.json",
        dict(files={p: sha(p) for p in files}, primary=config["primary"], plan=plan),
    )
    tr, _, st = dataset("train")
    val, n, _ = dataset("val", st)
    prev_val, model_val = components(tr, val[:2])
    validation = score(selected(prev_val, model_val, config), val[2], n)
    for k in arms:
        assert (
            abs(
                np.mean(validation[k])
                - config["validation"][config["winner"] if k == "future" else k]
            )
            < 1e-9
        )
    print("Verified validation replay", flush=True)
    te, n, _ = dataset("test", st)
    assert te[3] is None and set(n) == {32} and len(n) == 20
    old, local = components(tr, te[:2])
    output = selected(old, local, config)
    ids = np.repeat(split["test"], n)
    ts = np.concatenate([paths[k]["origins"] for k in split["test"]])
    scores = score(output, te[2], n)
    with (
        np.load("runs/readout/predictions.npz") as prev,
        np.load("runs/bench/predictions.npz") as ref,
    ):
        for archive in [prev, ref]:
            for k, x in [("t", ts), ("truth", te[2].numpy()), ("path", ids)]:
                assert np.array_equal(archive[k], x)
        for k in arms:
            np.testing.assert_allclose(prev[k], old[k].numpy(), atol=1e-8, rtol=0)
        scores.update(
            score(
                {"previous_non_jepa": old["present"], "previous_future": old["future"]},
                te[2],
                n,
            )
        )
        with open("benchmark/paths.csv") as f:
            rows = list(csv.DictReader(f))
        assert [r["path"] for r in rows] == split["test"]
        for k, expected in plan["baseline_scores_A"].items():
            per_seed = []
            for seed in plan["neural_seeds"]:
                err = ref[f"{k}_plain_{seed}"].astype(float) - ref["truth"]
                per_seed.append(
                    np.sqrt((err**2).sum(-1).mean(-1)).reshape(20, 32).mean(1)
                )
            values = np.mean(per_seed, axis=0)
            np.testing.assert_allclose(
                values, [float(r[k]) for r in rows], atol=1e-10, rtol=0
            )
            assert round(float(values.mean()), 6) == expected
            scores[k] = values.tolist()
    family = plan["family"]
    stats = summarize(scores)
    d = np.stack([np.subtract(scores[k], scores["future"]) for k in family], 1)
    flip = comparison(d)
    adj = holm(flip)
    sign = holm([stats["paired"][k]["sign_p"] for k in family])
    for i, k in enumerate(family):
        stats["paired"][k].update(
            flip_p=float(flip[i]), holm_flip_p=float(adj[i]), holm_sign_p=float(sign[i])
        )
    diagnostics = {}
    for k, v in output.items():
        distance = np.linalg.norm(np.diff(v.numpy(), axis=1), axis=2)
        diagnostics[k] = dict(
            lid_A=float(
                np.sqrt(
                    np.square(v.numpy()[:, lid] - te[2].numpy()[:, lid])
                    .sum(-1)
                    .mean(-1)
                ).mean()
            ),
            outside_fraction=float(np.mean((distance < 3.4) | (distance > 4.2))),
        )
    np.savez(
        "runs/regional/predictions.npz",
        truth=te[2].numpy(),
        path=ids,
        t=ts,
        **{k: v.numpy() for k, v in output.items()},
    )
    save(
        root / "test.json",
        dict(
            paths=split["test"],
            primary=config["primary"],
            scores=scores,
            diagnostics=diagnostics,
            **stats,
        ),
    )
    print(stats["mean_A"], flush=True)


if __name__ == "__main__":
    locked()
