"""Independent joint ridge implementation of the frozen temporal pooling comparison."""

from common import read, save, sha, np
from fit import dataset, check_lock, torch, split, freeze, paths
from temporal_pool import pool, centered, shared, latent, joint, root
from adaptive import prepare
from audit_motion import score, summarize


def predict(tr, observed, choices):
    other = (*observed, None, None)
    state = shared(tr, other)
    a, b = state[:2]
    *_, r, offset = prepare(tr, other)
    present = tr[1][:, -1].flatten(1).double()
    future = tr[3].flatten(1).double()
    targets = {
        "supervised": tr[2].flatten(1).double(),
        "future": future,
        "control": present,
        "past_change": present - tr[1][:, :3].flatten(2).double().mean(1),
        "future_change": future - present,
    }
    predictions = {}
    for mode in sorted({c[0] for c in choices.values()}):
        z, v = centered(pool(tr, mode), pool(other, mode))
        S, C, _, _ = latent(state, z, v, targets)
        for k, (m, weight, rank, penalty) in choices.items():
            if mode != m:
                continue
            E = joint(S, C["supervised"], C[k], len(z) * 0.03, weight, rank)
            Q = (
                torch.linalg.qr(E, mode="reduced").Q
                * (3000 / (len(z) * penalty)) ** 0.5
            )
            X = torch.cat([a, z @ Q], 1)
            H = torch.cat([b, v @ Q], 1)
            M = X.T @ X
            M.diagonal().add_(3000.0)
            predictions[k] = (offset + H @ torch.linalg.solve(M, X.T @ r)).view(
                -1, 214, 3
            )
    return predictions


def main():
    check_lock()
    design = read(root / "lock.json")
    assert design["source"] == sha("temporal_pool.py") and design["grid"] == sha(
        root / "validation.json"
    )
    assert read(root / "cv.json")["passed"] and design["winner"] == "future"
    files = [
        "temporal_eval.py",
        "temporal_pool.py",
        "temporal/lock.json",
        "temporal/cv.json",
        "runs/innovation/predictions.npz",
        "innovation/lock.json",
        "history/lock.json",
        "advance/lock.json",
    ]
    for name in ["advance", "history", "innovation"]:
        for p, h in read(name + "/lock.json")["files"].items():
            assert sha(p) == h
    freeze(
        root / "evaluation.json",
        dict(
            files={p: sha(p) for p in files},
            primary=design["control"],
            description="Reused test paths, no further model selection. Two-sided sign test and 10000 whole-path bootstrap samples with seed 42.",
        ),
    )
    tr, _, st = dataset("train")
    val, n, _ = dataset("val", st)
    valid = score(predict(tr, val[:2], design["choices"]), val[2], n)
    for k, entry in read(root / "validation.json")["selected"].items():
        assert abs(np.mean(valid[k]) - entry[0]) < 1e-9
    print("Validated all five independent joint solves", flush=True)
    te, n, _ = dataset("test", st)
    pred = predict(tr, te[:2], design["choices"])
    ids = np.repeat(split["test"], n)
    ts = np.concatenate([paths[k]["origins"] for k in split["test"]])
    with np.load("runs/innovation/predictions.npz") as prev:
        for k, x in [("path", ids), ("t", ts), ("truth", te[2].numpy())]:
            assert np.array_equal(prev[k], x)
        for k in ["future", "control", "supervised", "no_aux"]:
            pred["prior_" + k] = torch.from_numpy(prev[k])
    sc = score(pred, te[2], n)
    np.savez(
        "runs/temporal/predictions.npz",
        path=ids,
        t=ts,
        truth=te[2].numpy(),
        **{k: v.numpy() for k, v in pred.items()},
    )
    save(
        root / "test.json",
        dict(
            paths=split["test"], primary=design["control"], scores=sc, **summarize(sc)
        ),
    )
    print(summarize(sc)["mean_A"])


if __name__ == "__main__":
    main()
