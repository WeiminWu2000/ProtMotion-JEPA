"""Compare validation-selected eight-frame estimators on identical path splits."""

from common import Path, read, save, sha, np
from fit import paths, split, torch, freeze, dataset, check_lock
from motion import data_for
from audit_motion import summarize, score
from history_jepa import histories, embed, shared, adjust

root = Path("history")


def predict(tr, va, n, choices, check=False):
    assert va[3] is None
    unseen = (*va[:2], None, None)
    from adaptive import prepare

    state = shared(tr, unseen)
    *_, r, base = prepare(tr, unseen)
    a, b = state[:2]
    raw, other = histories(tr, unseen, choices["direct"][0])
    raw_scale = choices["direct"][1]
    ar = torch.cat([a, raw * raw_scale], 1)
    br = torch.cat([b, other * raw_scale], 1)
    M = ar.T @ ar
    M.diagonal().add_(3000.0)
    L = torch.linalg.cholesky(M)
    W = torch.cholesky_solve(ar.T @ r, L)
    combined = ar, br, L, r - ar @ W, base + br @ W
    pred = {"coords": state[-1], "direct": combined[-1]}
    for key in ["control", "future", "matched"]:
        use_raw, mode, ridge, rank, scale = choices[
            "future" if key == "matched" else key
        ]
        chosen = combined if use_raw else state
        pair = histories(tr, unseen, mode)
        z, v = embed(pair, tr[3] if key == "future" else tr[1][:, -1], ridge, rank)
        pred[key] = next(adjust(chosen, z, v, [scale]))[1]
        if check:
            A = torch.cat([chosen[0], z * scale], 1)
            B = torch.cat([chosen[1], v * scale], 1)
            M = A.T @ A
            M.diagonal().add_(3000.0)
            joint = base + B @ torch.linalg.solve(M, A.T @ r)
            torch.testing.assert_close(joint, pred[key], atol=1e-8, rtol=0)
    return {k: v.view(-1, 214, 3) for k, v in pred.items()}


def run():
    check_lock()
    val = read(root / "validation.json")
    stacked = read(root / "stack.json")
    for spec in (val, stacked):
        assert [row[1:] for row in spec["trials"]["future"]] == [
            row[1:] for row in spec["trials"]["control"]
        ]
    choices = {"direct": val["selected"]["direct"]}
    expected = {"direct": min(val["trials"]["direct"])[0]}
    for key in ["control", "future"]:
        best, raw, params = min(
            (min(spec["trials"][key])[0], raw, min(spec["trials"][key])[1:])
            for raw, spec in enumerate([val, stacked])
        )
        choices[key] = [raw, *params]
        expected[key] = best
    files = [
        "history_jepa.py",
        "history_stack.py",
        "history/stack.json",
        "audit_history.py",
        "audit_motion.py",
        "history/validation.json",
        "history/development.json",
        "advance/lock.json",
        "advance/test.json",
        "runs/advance/predictions.npz",
        "manifest.json",
    ]
    for p, h in read("advance/lock.json")["files"].items():
        assert sha(p) == h
    freeze(
        root / "lock.json",
        dict(
            files={p: sha(p) for p in files},
            choices=choices,
            primary="Validation-best non-JEPA versus future, mean path RMSD. Also report matched, tuned reconstruction and direct ESM. Reused test. Whole-path bootstrap 10000 draws seed 42 and two-sided exact sign tests.",
        ),
    )
    ids = split["train"]
    rows = []
    for i, group in enumerate(
        np.array_split(np.random.default_rng(42).permutation(ids[1:]), 5)
    ):
        held = group.tolist()
        fit_ids = [k for k in ids if k not in held]
        assert ids[0] in fit_ids and not set(held).intersection(fit_ids)
        dest = root / f"fold{i}.json"
        if not dest.exists():
            tr, va, n, _ = data_for(fit_ids, held)
            sc = score(predict(tr, va, n, choices), va[2], n)
            save(dest, dict(held=held, scores=sc, lock=sha(root / "lock.json")))
        row = read(dest)
        assert row["held"] == held and row["lock"] == sha(root / "lock.json")
        rows.append(row)
        print(i, summarize(row["scores"])["mean_A"], flush=True)
    cv = {k: sum([row["scores"][k] for row in rows], []) for k in rows[0]["scores"]}
    save(root / "cv.json", summarize(cv))
    tr, va, n, st = data_for()
    vs = score(predict(tr, va, n, choices, True), va[2], n)
    means = summarize(vs)["mean_A"]
    for k in choices:
        assert abs(means[k] - expected[k]) < 1e-9
    primary = min((k for k in means if k != "future"), key=means.get)
    freeze(root / "selection.json", dict(primary=primary, mean_A=means))
    print("validation", means, flush=True)
    te, n, _ = dataset("test", st)
    pred = predict(tr, te, n, choices)
    sc = score(pred, te[2], n)
    ids = np.repeat(split["test"], n)
    ts = np.concatenate([paths[k]["origins"] for k in split["test"]])
    with np.load("runs/advance/predictions.npz") as prev:
        for k, v in [("path", ids), ("truth", te[2].numpy()), ("t", ts)]:
            assert np.array_equal(prev[k], v)
        np.testing.assert_allclose(
            prev["coords"], pred["coords"].numpy(), atol=1e-8, rtol=0
        )
        sc.update(
            score(
                {
                    "prior_" + k: torch.from_numpy(prev[k])
                    for k in ["future", "control"]
                },
                te[2],
                n,
            )
        )
    np.savez(
        "runs/history/predictions.npz",
        path=ids,
        t=ts,
        truth=te[2].numpy(),
        **{k: v.numpy() for k, v in pred.items()},
    )
    save(
        root / "test.json",
        dict(primary=primary, paths=split["test"], scores=sc, **summarize(sc)),
    )
    print(summarize(sc), flush=True)


if __name__ == "__main__":
    run()
