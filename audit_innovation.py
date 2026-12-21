"""Lock validation choices, refit per fold and independently check the projected solves."""

from common import Path, np, read, save, sha
from fit import dataset, paths, split, freeze, check_lock, torch
from motion import data_for
from history_jepa import shared, histories
from innovation import latent, projection
from joint_target import joint
from audit_motion import summarize, score

root = Path("innovation")


def select():
    candidates = {}
    for name in ["calibrated", "wide", "joint"]:
        rows = read(root / (name + ".json"))["trials"]
        assert [v[1:] for v in rows["future"]] == [v[1:] for v in rows["control"]]
        for name, items in rows.items():
            candidates.setdefault(name, []).extend(items)
    return {k: min(v) for k, v in candidates.items()}


def forecast(tr, observed, settings, check=False):
    va = (*observed, None, None)
    a, b, L, r, base = state = shared(tr, va)
    targets = {
        "future": tr[3].flatten(1).double(),
        "control": tr[1][:, -1].flatten(1).double(),
        "supervised": tr[2].flatten(1).double(),
    }
    config = {**settings, "matched": settings["future"]}
    if len(settings["future"]) == 6:
        config["no_aux"] = [*settings["future"][:-1], 0.0]
        targets["no_aux"] = targets["supervised"]
    if check:
        from adaptive import prepare

        *_, res, offset = prepare(tr, va)
    pred = {"coords": base}
    for mode in sorted({v[1] for v in config.values()}):
        active = [k for k, v in config.items() if v[1] == mode]
        z, v = histories(tr, va, mode)
        S, cross, V, B = latent(
            state,
            z,
            v,
            {
                k: targets["control" if k == "matched" else k]
                for k in set(active) | {"supervised"}
                if k != "direct"
            },
        )
        for k in active:
            _, _, strength, *extra = config[k]
            if k == "direct":
                penalty = strength
                A = S.clone()
                A.diagonal().add_(len(z) * penalty)
                W = torch.cholesky_solve(B, torch.linalg.cholesky(A))
                pred[k] = base + V @ W
                u, w = z, v
            else:
                rank, penalty, *weight = extra
                if weight:
                    E = joint(
                        S,
                        cross["supervised"],
                        cross[k],
                        len(z) * strength,
                        weight[0],
                        rank,
                    )
                else:
                    E = projection(S, cross[k], len(z) * strength, rank)
                assert E.shape[1] == rank
                Q = torch.linalg.qr(E, mode="reduced").Q
                A = Q.T @ S @ Q
                A.diagonal().add_(len(z) * penalty)
                W = torch.cholesky_solve(Q.T @ B, torch.linalg.cholesky(A))
                pred[k] = base + (V @ Q) @ W
                u, w = z @ Q, v @ Q
            if check:
                # Independent joint ridge solve in the original sample space.
                scale = (3000 / (len(z) * penalty)) ** 0.5
                H = torch.cat([a, u * scale], 1)
                J = torch.cat([b, w * scale], 1)
                M = H.T @ H
                M.diagonal().add_(3000.0)
                reference = offset + J @ torch.linalg.solve(M, H.T @ res)
                torch.testing.assert_close(pred[k], reference, atol=1e-8, rtol=0)
    return {k: p.view(-1, 214, 3) for k, p in pred.items()}


def audit():
    check_lock()
    settings = select()
    for name in ["advance", "history"]:
        for path, digest in read(name + "/lock.json")["files"].items():
            assert sha(path) == digest
    files = [
        "innovation.py",
        "joint_target.py",
        "innovation/joint.json",
        "audit_innovation.py",
        "innovation/wide.json",
        "innovation/calibrated.json",
        "history/lock.json",
        "history/selection.json",
        "runs/history/predictions.npz",
    ]
    freeze(
        root / "lock.json",
        dict(
            settings=settings,
            files={p: sha(p) for p in files},
            design="Lowest validation mean trajectory RMSD among non-JEPA methods compared with future ESM. Previously viewed test. Bootstrap by trajectory, 10000 seed 42, two-sided sign test.",
        ),
    )
    tr, va, n, st = data_for()
    valid = score(forecast(tr, va[:2], settings, True), va[2], n)
    means = summarize(valid)["mean_A"]
    for k, row in settings.items():
        assert abs(means[k] - row[0]) < 1e-8, (k, means[k], row)
    means["previous_control"] = read("history/selection.json")["mean_A"]["control"]
    primary = min((k for k in means if k != "future"), key=means.get)
    freeze(root / "selection.json", dict(mean_A=means, primary=primary))
    print("validation", means, primary, flush=True)
    ids = split["train"]
    cv = []
    for i, group in enumerate(
        np.array_split(np.random.default_rng(42).permutation(ids[1:]), 5)
    ):
        held = group.tolist()
        keep = [k for k in ids if k not in held]
        assert ids[0] in keep and set(keep).isdisjoint(held)
        dest = root / f"fold{i}.json"
        prior = read(f"history/fold{i}.json")
        assert prior["held"] == held
        if not dest.exists():
            train, other, counts, _ = data_for(keep, held)
            scores = score(forecast(train, other[:2], settings), other[2], counts)
            scores["previous_control"] = prior["scores"]["control"]
            save(dest, dict(held=held, scores=scores, lock=sha(root / "lock.json")))
            del train, other
        row = read(dest)
        assert row["lock"] == sha(root / "lock.json") and row["held"] == held
        cv.append(row["scores"])
        print(i, summarize(cv[-1])["mean_A"], flush=True)
    pooled = {k: sum([s[k] for s in cv], []) for k in cv[0]}
    save(root / "cv.json", summarize(pooled))
    te, n, _ = dataset("test", st)
    pred = forecast(tr, te[:2], settings)
    ids = np.repeat(split["test"], n)
    ts = np.concatenate([paths[k]["origins"] for k in split["test"]])
    with np.load("runs/history/predictions.npz") as prev:
        for k, v in [("truth", te[2].numpy()), ("path", ids), ("t", ts)]:
            assert np.array_equal(prev[k], v)
        np.testing.assert_allclose(
            prev["coords"], pred["coords"].numpy(), rtol=0, atol=1e-8
        )
        for k in ["control", "future"]:
            pred["previous_" + k] = torch.from_numpy(prev[k])
    scores = score(pred, te[2], n)
    np.savez(
        "runs/innovation/predictions.npz",
        path=ids,
        t=ts,
        truth=te[2].numpy(),
        **{k: v.numpy() for k, v in pred.items()},
    )
    save(
        root / "test.json",
        dict(paths=split["test"], primary=primary, scores=scores, **summarize(scores)),
    )
    print("test", summarize(scores)["mean_A"], flush=True)


if __name__ == "__main__":
    audit()
