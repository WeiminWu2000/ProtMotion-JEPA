"""Development-only test of whether forecast latent residuals correct held-out poses."""

from common import Path, save, read, sha, np
from fit import check_lock, split, torch, freeze, rms, bypath
from motion import data_for
from temporal_pool import shared, latent, joint, centered, pool
from audit_motion import summarize

root = Path("readout")


def design(tr, observed):
    unseen = (*observed, None, None)
    state = shared(tr, unseen)
    a, b, L, r, base = state
    z, v = centered(pool(tr, "recent"), pool(unseen, "recent"))
    Y = tr[2].flatten(1).double()
    S, C, V, B = latent(state, z, v, {"Y": Y})
    E = joint(S, C["Y"], C["Y"], len(z) * 0.03, 0.0, 256)
    Q = torch.linalg.qr(E, mode="reduced").Q
    A = Q.T @ S @ Q
    A.diagonal().add_(len(z))
    F = torch.linalg.cholesky(A)

    # Remove the same fitted coordinate and supervised ESM terms from each response.
    def partial(t):
        t = t - t.mean(0)
        return t - a @ torch.cholesky_solve(a.T @ t, L)

    def residual(t):
        return t - Z @ torch.cholesky_solve(Q.T @ z.T @ t, F)

    Z = partial(z) @ Q
    forecast = base + (V @ Q) @ torch.cholesky_solve(Q.T @ B, F)
    return (
        forecast,
        residual(r),
        residual(partial(z)),
        V - (V @ Q) @ torch.cholesky_solve(Q.T @ S, F),
        partial,
        residual,
    )


def candidates(tr, observed, choices=None):
    base, r, x, h, partial, residual = design(tr, observed)
    yield "baseline", (), base
    targets = {
        "future": tr[3].flatten(1).double(),
        "present": tr[1][:, -1].flatten(1).double(),
        "geometry": tr[2].flatten(1).double(),
    }
    n = len(x)
    G = x.T @ x
    for alpha in (
        [0.1, 1.0, 10.0]
        if not choices
        else sorted(set(p[0] for p in choices.values() if p))
    ):
        M = G.clone()
        M.diagonal().add_(n * alpha)
        kernel = h @ torch.cholesky_solve(x.T, torch.linalg.cholesky(M))
        for key, target in targets.items():
            if choices and (not choices[key] or alpha != choices[key][0]):
                continue
            y = residual(partial(target))
            # Decode the predicted residual, never the observed held-out embedding.
            estimated = kernel @ y
            D = y.T @ y
            rhs = y.T @ r
            for beta in [0.01, 0.1, 1.0, 10.0] if not choices else [choices[key][1]]:
                H = D.clone()
                H.diagonal().add_(beta * D.diagonal().mean())
                delta = estimated @ torch.cholesky_solve(rhs, torch.linalg.cholesky(H))
                for gain in [0.1, 0.3, 1.0, 3.0] if not choices else [choices[key][2]]:
                    yield key, (alpha, beta, gain), base + gain * delta
        if not choices or (choices["direct"] and choices["direct"][0] == alpha):
            for gain in (
                [0.03, 0.1, 0.3, 1.0] if not choices else [choices["direct"][1]]
            ):
                yield "direct", (alpha, gain), base + gain * (kernel @ r)


def measure(tr, va, n, choices=None):
    rows = {}
    for k, args, p in candidates(tr, va[:2], choices):
        vals = bypath(rms(p.reshape(-1, 214, 3), va[2]), n)
        if choices:
            rows[k] = vals.tolist()
        else:
            rows.setdefault(k, []).append([float(vals.mean()), *args])
    if choices:
        for k, args in choices.items():
            if not args:
                rows[k] = rows["baseline"]
    return rows


def main():
    check_lock()
    for folder in [
        "temporal/evaluation",
        "innovation/lock",
        "history/lock",
        "advance/lock",
    ]:
        for p, h in read(folder + ".json")["files"].items():
            if not p.startswith("runs/"):
                assert sha(p) == h
    freeze(
        root / "design.json",
        dict(
            source=sha(__file__),
            previous=sha("temporal/lock.json"),
            rule="Validation selects a nonnegative correction including zero per arm. Five disjoint training folds, fixed settings. No test access. Compare with uncorrected supervised forecast, direct correction, geometry and present targets.",
        ),
    )
    if not (root / "validation.json").exists():
        rows = measure(*data_for()[:3])
        for k in rows:
            if k != "baseline":
                rows[k] += rows["baseline"]
        save(
            root / "validation.json",
            dict(trials=rows, best={k: min(v) for k, v in rows.items()}),
        )
    best = read(root / "validation.json")["best"]
    print("validation", best, flush=True)
    choices = {k: v[1:] for k, v in best.items() if k != "baseline"}
    # Always measure the best nonzero direction as a diagnostic when validation rejects it.
    for key, params in choices.items():
        if not params:
            choices[key] = min(
                v for v in read(root / "validation.json")["trials"][key] if len(v) > 1
            )[1:]
    freeze(
        root / "lock.json",
        dict(
            design=sha(root / "design.json"),
            validation=sha(root / "validation.json"),
            diagnostic=choices,
        ),
    )
    ids = split["train"]
    results = []
    for i, g in enumerate(
        np.array_split(np.random.default_rng(42).permutation(ids[1:]), 5)
    ):
        held = g.tolist()
        fit_ids = [k for k in ids if k not in held]
        assert not set(fit_ids).intersection(held) and ids[0] in fit_ids
        path = root / f"fold{i}.json"
        if not path.exists():
            scores = measure(*data_for(fit_ids, held)[:3], choices)
            save(path, dict(held=held, scores=scores, lock=sha(root / "lock.json")))
        row = read(path)
        assert row["held"] == held and row["lock"] == sha(root / "lock.json")
        prior = read(f"temporal/fold{i}.json")
        assert prior["held"] == held
        np.testing.assert_allclose(
            row["scores"]["baseline"], prior["scores"]["supervised"], rtol=0, atol=1e-9
        )
        results.append(row["scores"])
        print(i, {k: np.mean(v) for k, v in results[-1].items()}, flush=True)
    scores = {k: np.concatenate([s[k] for s in results]) for k in results[0]}
    chosen = {
        k: v if len(best[k]) > 1 else scores["baseline"] for k, v in scores.items()
    }
    save(root / "cv.json", dict(selected=summarize(chosen), nonzero=summarize(scores)))


if __name__ == "__main__":
    main()
