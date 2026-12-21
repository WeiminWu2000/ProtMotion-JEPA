"""Fit regional multitask regressions for the fixed eight-frame AdK forecast."""

from common import read, save, sha, Path, np, domains
from fit import torch, check_lock, freeze, split, rms, bypath
from motion import data_for
from temporal_pool import shared, latent, centered, pool, joint
from audit_motion import summarize

root = Path("regional")
arms = ["supervised", "present", "future"]
masks = [torch.tensor(np.repeat(m, 3)) for m in domains]


def generate(tr, observed, chosen=None):
    unseen = (*observed, None, None)
    state = shared(tr, unseen)
    base = state[-1]
    y = tr[2].flatten(1).double()
    target = {
        "future": tr[3].flatten(1).double(),
        "present": tr[1][:, -1].flatten(1).double(),
    }
    for mode in (
        ["recent", "trend", "mean"]
        if chosen is None
        else sorted({p[0] for p in chosen.values()})
    ):
        z, v = centered(pool(tr, mode), pool(unseen, mode))
        S, C, V, B = latent(state, z, v, dict(supervised=y, **target))
        for local in (
            ([0.0, 0.35, 1.0] if mode == "recent" else [0.0])
            if not chosen
            else sorted({p[1] for p in chosen.values() if p[0] == mode})
        ):
            # The mixing coefficient controls how strongly nonlocal feature blocks contribute.
            tasks = [k for k in arms if not chosen or chosen[k][:2] == [mode, local]]
            for key in tasks:
                for weight in (
                    [chosen[key][2]]
                    if chosen
                    else ([0.0] if key == "supervised" else [0.1, 1.0, 10.0])
                ):
                    outputs = {}
                    for j, mask in enumerate(masks):
                        scale = torch.full((1536,), local, dtype=z.dtype)
                        scale[j * 512 : (j + 1) * 512] = 1.0
                        use = scale > 0
                        w = scale[use]
                        M = S[use][:, use] * w[:, None] * w[None, :]
                        coord = C["supervised"][use][:, mask] * w[:, None]
                        aux = (
                            coord
                            if key == "supervised"
                            else C[key][use, j * 512 : (j + 1) * 512] * w[:, None]
                        )
                        ranks = [chosen[key][3]] if chosen else [16, 48, 96, 192, 320]
                        cap = min(int(mask.sum()), max(ranks))
                        E = joint(M, coord, aux, len(z) * 0.03, weight, cap)
                        E = w[:, None] * E
                        H = V[:, use] @ E
                        R = E.T @ B[use][:, mask]
                        gram = E.T @ S[use][:, use] @ E
                        reg = len(z) * (E.T @ (E / (w[:, None] ** 2)))
                        for rank in ranks:
                            q = min(cap, rank)
                            for penalty in (
                                [chosen[key][4]]
                                if chosen
                                else [0.1, 0.3, 0.6, 1.0, 2.0, 4.0]
                            ):
                                W = torch.linalg.solve(
                                    (gram + penalty * reg)[:q, :q], R[:q]
                                )
                                if (rank, penalty) not in outputs:
                                    outputs[rank, penalty] = base.clone()
                                outputs[rank, penalty][:, mask] += H[:, :q] @ W
                    for (rank, penalty), pred in outputs.items():
                        yield (
                            key,
                            [mode, local, weight, rank, penalty],
                            pred.view(-1, 214, 3),
                        )


def measure(tr, va, n, chosen=None):
    result = {k: [] for k in arms}
    for key, params, p in generate(tr, va[:2], chosen):
        value = bypath(rms(p, va[2]), n)
        if chosen:
            result[key] = value.tolist()
        else:
            result[key].append([float(value.mean()), *params])
            if len(result[key]) % 30 == 0:
                print(key, params[:3], min(result[key]), flush=True)
    return result


def main():
    check_lock()
    files = [
        "regional.py",
        "history_jepa.py",
        "adaptive.py",
        "motion.py",
        "joint_target.py",
        "innovation.py",
        "temporal_pool.py",
        "readout/blend_lock.json",
        "readout/blend_cv.json",
        "manifest.json",
    ]
    freeze(
        root / "design.json",
        dict(
            files={p: sha(p) for p in files},
            rule="Use validation whole-path RMSD to tune each arm. Compare to previous locked readout. Never use test results for selection.",
        ),
    )
    grid = root / "search.json"
    if not grid.exists():
        rows = measure(*data_for()[:3])
        save(grid, dict(trials=rows, best={k: min(v) for k, v in rows.items()}))
    best = read(grid)["best"]
    chosen = {k: best[k][1:] for k in arms}
    print("validation", best, flush=True)
    freeze(
        root / "settings.json",
        dict(source=sha(root / "design.json"), grid=sha(grid), choices=chosen),
    )
    rows = []
    for i in range(5):
        prior = read(f"readout/blend{i}.json")
        held = prior["held"]
        keep = [k for k in split["train"] if k not in held]
        assert len(held) + len(keep) == 160 and set(keep).isdisjoint(held)
        path = root / f"fold{i}.json"
        if not path.exists():
            scores = measure(*data_for(keep, held)[:3], chosen)
            scores.update({"prior_" + k: prior["scores"][k] for k in arms})
            save(path, dict(held=held, scores=scores, lock=sha(root / "settings.json")))
        row = read(path)
        assert row["held"] == held and row["lock"] == sha(root / "settings.json")
        rows.append(row["scores"])
        print(i, {k: np.mean(v) for k, v in row["scores"].items()}, flush=True)
    save(
        root / "cv.json",
        summarize({k: np.concatenate([r[k] for r in rows]) for k in rows[0]}),
    )


if __name__ == "__main__":
    main()
