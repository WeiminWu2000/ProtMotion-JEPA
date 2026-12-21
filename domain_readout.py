"""Local residual prediction with fixed CORE, NMP and LID partitions."""

from common import np, read, save, sha, domains, Path
from fit import check_lock, freeze, rms, bypath, torch, split
from latent_readout import design, data_for, summarize
from cross_readout import deleted

root = Path("readout")
arms = ["future", "present", "geometry", "direct"]
masks = [torch.as_tensor(np.repeat(m, 3)) for m in domains]


def kernel(x, h, alpha):
    M = x.T @ x
    M.diagonal().add_(len(x) * alpha)
    return h @ torch.cholesky_solve(x.T, torch.linalg.cholesky(M))


def forecast(tr, observed, chosen=None):
    base, r, x, h, partial, residual = design(tr, observed)
    yield "baseline", [], base
    targets = {
        "future": tr[3].flatten(1).double(),
        "present": tr[1][:, -1].flatten(1).double(),
        "geometry": tr[2].flatten(1).double(),
    }
    y = {k: residual(partial(t)) for k, t in targets.items()}
    for local in [True, False]:
        for alpha in [0.1, 1.0, 10.0]:
            active = [k for k in arms if not chosen or chosen[k][:2] == [local, alpha]]
            if not active:
                continue
            if local:
                K = [
                    kernel(xx, hh, alpha)
                    for xx, hh in zip(x.chunk(3, 1), h.chunk(3, 1))
                ]
            else:
                K = [kernel(x, h, alpha)] * 3
            for key in active:
                for beta in (
                    [chosen[key][2]]
                    if chosen
                    else ([0.0] if key == "direct" else [0.01, 0.1, 1.0])
                ):
                    for drop in (
                        [chosen[key][3]]
                        if chosen
                        else ([False] if key == "direct" else [False, True])
                    ):
                        delta = torch.empty_like(base)
                        for j, mask in enumerate(masks):
                            truth = r[:, mask]
                            if key == "direct":
                                fit = truth
                            else:
                                t = (
                                    y[key][:, mask]
                                    if key == "geometry"
                                    else y[key].chunk(3, 1)[j]
                                )
                                if drop:
                                    fit = deleted(t, truth, beta)
                                else:
                                    D = t.T @ t
                                    D.diagonal().add_(beta * D.diagonal().mean())
                                    fit = t @ torch.cholesky_solve(
                                        t.T @ truth, torch.linalg.cholesky(D)
                                    )
                            delta[:, mask] = K[j] @ fit
                        for gain in (
                            [chosen[key][4]] if chosen else [0.03, 0.1, 0.3, 0.6, 1.0]
                        ):
                            yield (
                                key,
                                [local, alpha, beta, drop, gain],
                                base + gain * delta,
                            )
    if chosen:
        for k in arms:
            if not chosen[k]:
                yield k, [], base


def measure(tr, va, n, chosen=None):
    rows = {}
    for key, config, pred in forecast(tr, va[:2], chosen):
        p = pred.view(-1, 214, 3)
        s = bypath(rms(p, va[2]), n)
        if chosen:
            assert key not in rows
            rows[key] = {
                "all": s.tolist(),
                **{
                    k: bypath(rms(p[:, m], va[2][:, m]), n).tolist()
                    for k, m in zip(["core", "nmp", "lid"], domains)
                },
            }
        else:
            rows.setdefault(key, []).append([float(s.mean()), *config])
    assert set(rows) == set(arms + ["baseline"])
    return rows


def main():
    check_lock()
    assert torch.stack(masks).sum(0).eq(1).all()
    assert all(len(p["origins"]) == 32 for p in read("manifest.json")["paths"].values())
    files = [
        "domain_readout.py",
        "latent_readout.py",
        "cross_readout.py",
        "common.py",
        "temporal_pool.py",
        "readout/deletion_lock.json",
        "readout/lock.json",
    ]
    freeze(
        root / "domain_design.json",
        dict(
            files={p: sha(p) for p in files},
            rule="Choose on whole-protein validation means. Identical target grids for future, present, and coordinate decoders. Include zero correction. Main comparison against the validation-best non-JEPA from both local and pooled designs. Report every domain, never select by domain scores. Training and validation only.",
        ),
    )
    grid = root / "domain_grid.json"
    if not grid.exists():
        trials = measure(*data_for()[:3])
        for key in arms:
            trials[key] += trials["baseline"]
        save(grid, trials)
    trials = read(grid)
    best = {k: min(rows) for k, rows in trials.items()}
    settings = {k: best[k][1:] for k in arms}
    print("selected", best, flush=True)
    validation = {k: row[0] for k, row in best.items()}
    validation.update(
        {
            "pooled_" + k: v[0]
            for k, v in read(root / "validation.json")["best"].items()
            if k not in ["future", "baseline"]
        }
    )
    validation.update(
        {
            "deleted_" + k: min(v)[0]
            for k, v in read(root / "deletion_grid.json").items()
            if k != "future"
        }
    )
    primary = min((k for k in validation if k != "future"), key=validation.get)
    freeze(
        root / "domain_lock.json",
        dict(
            design=sha(root / "domain_design.json"),
            grid=sha(grid),
            primary=primary,
            settings=settings,
            validation=validation,
        ),
    )
    groups = []
    for i in range(5):
        old = read(root / f"fold{i}.json")
        prev = read(root / f"deleted{i}.json")
        held = old["held"]
        assert held == prev["held"]
        keep = [k for k in split["train"] if k not in held]
        assert len(keep) + len(held) == 160 and set(keep).isdisjoint(held)
        dest = root / f"domain{i}.json"
        if not dest.exists():
            scores = measure(*data_for(keep, held)[:3], settings)
            save(
                dest,
                dict(scores=scores, held=held, lock=sha(root / "domain_lock.json")),
            )
        row = read(dest)
        assert row["held"] == held and row["lock"] == sha(root / "domain_lock.json")
        scores = row["scores"]
        np.testing.assert_allclose(
            scores["baseline"]["all"], old["scores"]["baseline"], atol=1e-9, rtol=0
        )
        for tag, source in [("pooled", old), ("deleted", prev)]:
            for key, values in source["scores"].items():
                if key != "baseline":
                    scores[tag + "_" + key] = {"all": values}
        groups.append(scores)
        print(
            i,
            {k: np.mean(v["all"]) for k, v in scores.items() if "_" not in k},
            flush=True,
        )
    output = {}
    for area in ["all", "core", "nmp", "lid"]:
        vec = {
            k: np.concatenate([row[k][area] for row in groups])
            for k in groups[0]
            if area in groups[0][k]
        }
        output[area] = summarize(vec)
    save(root / "domain_cv.json", dict(primary=primary, **output))


if __name__ == "__main__":
    main()
