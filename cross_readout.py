"""Exclude each path from its latent-to-error decoder using block ridge deletion."""

from latent_readout import (
    design,
    root,
    check_lock,
    read,
    save,
    freeze,
    sha,
    torch,
    data_for,
    bypath,
    rms,
    np,
    split,
    summarize,
)


def deleted(y, r, beta):
    # Training rows for each path are contiguous. No within-path decoder self-fit.
    assert len(y) % 32 == 0
    D = y.T @ y
    D.diagonal().add_(beta * D.diagonal().mean())
    inv = torch.cholesky_solve(y.T, torch.linalg.cholesky(D))
    n = len(y) // 32
    blocks = y.view(n, 32, -1) @ inv.T.reshape(n, 32, -1).transpose(1, 2)
    e = r - y @ (inv @ r)
    adj = torch.linalg.solve(torch.eye(32, dtype=y.dtype) - blocks, e.view(n, 32, -1))
    out = r - adj.flatten(0, 1)
    # Check the first block via explicit deletion with the identical ridge penalty.
    w = torch.linalg.solve(D - y[:32].T @ y[:32], y[32:].T @ r[32:])
    torch.testing.assert_close(y[:32] @ w, out[:32], atol=1e-8, rtol=0)
    return out


def run(tr, va, n, settings=None):
    base, r, x, h, partial, residual = design(tr, va[:2])
    targets = {
        "future": tr[3].flatten(1).double(),
        "present": tr[1][:, -1].flatten(1).double(),
        "geometry": tr[2].flatten(1).double(),
    }

    def metric(p):
        return bypath(rms(p.reshape(-1, 214, 3), va[2]), n)

    scores = {}
    for key, target in targets.items():
        rows = [[float(metric(base).mean()), 0.0, 0.0, 0.0]]
        if settings and settings[key][-1] == 0:
            scores[key] = metric(base).tolist()
            continue
        y = residual(partial(target))
        for beta in [settings[key][1]] if settings else [0.01, 0.1, 1.0, 10.0]:
            corrected = deleted(y, r, beta)
            D = x.T @ x
            rhs = x.T @ corrected
            for alpha in [settings[key][0]] if settings else [0.1, 1.0, 10.0]:
                M = D.clone()
                M.diagonal().add_(alpha * len(x))
                delta = h @ torch.cholesky_solve(rhs, torch.linalg.cholesky(M))
                for gain in (
                    [settings[key][2]] if settings else [0.1, 0.3, 0.6, 1.0, 3.0]
                ):
                    value = metric(base + gain * delta)
                    if settings:
                        scores[key] = value.tolist()
                    else:
                        rows.append([float(value.mean()), alpha, beta, gain])
        if not settings:
            scores[key] = rows
            print(key, min(rows), flush=True)
    return scores


def main():
    check_lock()
    assert sha("latent_readout.py") == read(root / "design.json")["source"]
    assert all(len(p["origins"]) == 32 for p in read("manifest.json")["paths"].values())
    freeze(
        root / "deletion_design.json",
        dict(
            source=sha(__file__),
            parent=sha(root / "lock.json"),
            rule="Development only. Fit the same grid with whole-path decoder deletion across three targets. Keep prior tuned arms as controls. No test inputs.",
        ),
    )
    f = root / "deletion_grid.json"
    if not f.exists():
        save(f, run(*data_for()[:3]))
    settings = {k: min(v)[1:] for k, v in read(f).items()}
    freeze(
        root / "deletion_lock.json",
        dict(settings=settings, design=sha(root / "deletion_design.json"), grid=sha(f)),
    )
    rows = []
    for i in range(5):
        old = read(root / f"fold{i}.json")
        held = old["held"]
        keep = [k for k in split["train"] if k not in held]
        assert len(keep) + len(held) == 160 and set(held).isdisjoint(keep)
        dest = root / f"deleted{i}.json"
        if not dest.exists():
            sc = run(*data_for(keep, held)[:3], settings)
            save(
                dest, dict(held=held, scores=sc, lock=sha(root / "deletion_lock.json"))
            )
        row = read(dest)
        assert row["held"] == held and row["lock"] == sha(root / "deletion_lock.json")
        scores = {
            **row["scores"],
            **{"prior_" + k: v for k, v in old["scores"].items()},
        }
        print(i, {k: np.mean(v) for k, v in row["scores"].items()}, flush=True)
        rows.append(scores)
    all_scores = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    save(root / "deletion_cv.json", summarize(all_scores))


if __name__ == "__main__":
    main()
