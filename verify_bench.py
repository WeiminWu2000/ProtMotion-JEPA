"""Independent direct dual solves and paired whole-path checks."""

import csv
from common import read, sha, save, np, Path
from fit import torch, dataset, split, check_lock, cfg
from train_bench import codes


def solve(train, hold, variant, alpha, scale):
    x = train[0].flatten(2).double()
    y = train[2].flatten(1).double()
    hx = hold[0].flatten(2).double()
    if variant == "ridge":
        weight = torch.zeros(8, dtype=x.dtype)
        weight[-1] = 1
    else:
        # Independent least-squares solution to the shared temporal prior.
        x0 = x - x.mean(0)
        weight = torch.linalg.lstsq(
            x0.transpose(1, 2).reshape(-1, 8),
            (y - y.mean(0)).reshape(-1, 1),
            driver="gels",
        ).solution[:, 0]
    target = y - weight @ x
    X = x.flatten(1)
    H = hx.flatten(1)
    if scale:
        X = torch.cat([X, scale * codes(train, variant).flatten(1).double()], 1)
        H = torch.cat([H, scale * codes(hold, variant).flatten(1).double()], 1)
    H = H - X.mean(0)
    X -= X.mean(0)
    gram = X @ X.T
    gram.diagonal().add_(alpha)
    beta = torch.cholesky_solve(target - target.mean(0), torch.linalg.cholesky(gram))
    return (weight @ hx + target.mean(0) + H @ (X.T @ beta)).view(-1, 214, 3).numpy()


def control():
    check_lock()
    tr, _, stats = dataset("train")
    va, n, _ = dataset("val", stats)
    alpha, scale = read("benchmark/temporal_future.json")["alpha_scale"]
    assert alpha == 3000.0 and scale == 1.0
    for variant in ["control", "future"]:
        y = solve(tr, va, variant, alpha, scale)
        score = float(
            np.linalg.norm((y - va[2].numpy()).reshape(len(y), -1), axis=1).mean()
            / np.sqrt(214)
        )
        expect = next(
            v
            for a, b, v in read("benchmark/temporal_" + variant + ".json")["trials"]
            if a == alpha and b == scale
        )
        assert abs(score - expect) < 1e-7
    save(
        "benchmark/equal_scale.json",
        dict(
            source=sha(__file__),
            alpha=alpha,
            scale=scale,
            validation_control=next(
                v
                for a, b, v in read("benchmark/temporal_control.json")["trials"]
                if a == alpha and b == scale
            ),
            validation_future=score,
        ),
    )


def verify():
    lock = read("benchmark/lock.json")
    assert all(sha(k) == v for k, v in lock["files"].items())
    check_lock()
    tr, _, stats = dataset("train")
    te, n, _ = dataset("test", stats)
    metrics = read("benchmark/metrics.json")["scores"]
    file = np.load("runs/bench/predictions.npz")
    truth = te[2].numpy()
    assert np.array_equal(file["truth"], truth)
    assert np.array_equal(file["path"], np.repeat(split["test"], n))
    ids = file["path"]
    ts = file["t"]
    assert len(set(zip(ids, ts))) == 640
    for i, k in enumerate(split["test"]):
        x = np.load("cache/" + k + ".npy")[:, :, 1]
        assert np.array_equal(x[ts[ids == k] + 10], truth[ids == k])
    for method in ["ridge", "temporal_plain", "temporal_control", "temporal_future"]:
        opt = read("benchmark/" + method + ".json")
        alpha, scale = opt["alpha_scale"] if method != "ridge" else (opt["alpha"], 0.0)
        y = solve(tr, te, method.removeprefix("temporal_"), alpha, scale)
        np.testing.assert_allclose(file[method], y, atol=3e-5, rtol=1e-6)

    def errors(y):
        return (
            (np.linalg.norm((y - truth).reshape(len(y), -1), axis=1) / np.sqrt(214))
            .reshape(len(n), -1)
            .mean(1)
        )

    for name, m in metrics.items():
        if name in ["transformer", "gvp", "egnn"]:
            keys = [f"{name}_plain_{s}" for s in cfg["seeds"]]
        elif len(m["per_run_A"]) == 3:
            keys = [f"{name}_{s}" for s in cfg["seeds"]]
        else:
            keys = [name]
        scores = np.stack([errors(file[k].astype(float)) for k in keys])
        np.testing.assert_allclose(scores.mean(1), m["per_run_A"], atol=1e-8)
        delta = scores.mean(0) - errors(file["temporal_future"])
        rng = np.random.default_rng(42)
        ci = np.percentile(
            [np.mean(delta[rng.integers(0, 20, 20)]) for _ in range(2000)], [2.5, 97.5]
        )
        np.testing.assert_allclose(ci, m["ci95_A"], atol=1e-9)
        assert abs(delta.mean() - m["minus_future_A"]) < 1e-9
    groups = [read(f"benchmark/cv{i}.json") for i in range(5)]
    held = sum([g["held"] for g in groups], [])
    assert len(set(held)) == len(held) == 159 and set(held) == set(split["train"][1:])
    assert len(list(csv.DictReader(open("benchmark/windows.csv")))) == 640 * sum(
        len(m["per_run_A"]) for m in metrics.values()
    )
    print(
        "Verified locked checkpoints, 640 targets, direct ridge solutions, all seed scores, path intervals and 159 CV assignments."
    )


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["control"]:
        control()
    else:
        verify()
