"""Development-only comparison of time pooling with and without latent forecasting."""

from common import save, read, sha, Path, np
from fit import check_lock, torch, split, rms, bypath, freeze
from motion import data_for
from innovation import shared, latent
from history_jepa import centered
from joint_target import joint
from audit_motion import summarize

root = Path("temporal")
pools = {
    "trend": [1 / 24] * 3 + [1 / 8] * 4 + [3 / 8],
    "recent": [0.65**i for i in reversed(range(8))],
    "fast": [0.35**i for i in reversed(range(8))],
    "last": [0] * 7 + [1],
    "mean": [1] * 8,
    "slope": [-3, -2, -1, 0, 1, 2, 3, 4],
    "change": [-1, -1, -1, -1, 1, 1, 1, 1],
}


def pool(data, mode):
    z = data[1].flatten(2).double()
    w = torch.tensor(pools[mode], dtype=z.dtype)
    w = w / w.abs().sum()
    return torch.einsum("ntd,t->nd", z, w)


def run(tr, va, n, choices=None):
    state = shared(tr, (*va[:2], None, None))
    Y = tr[2].flatten(1).double()
    present = tr[1][:, -1].flatten(1).double()
    future = tr[3].flatten(1).double()
    earlier = tr[1][:, :3].flatten(2).double().mean(1)
    targets = {
        "supervised": Y,
        "control": present,
        "future": future,
        "past_change": present - earlier,
        "future_change": future - present,
    }
    log = {k: [] for k in targets}
    for mode in pools:
        keys = [k for k in log if not choices or choices[k][0] == mode]
        if not keys:
            continue
        z, v = centered(pool(tr, mode), pool(va, mode))
        S, C, V, B = latent(
            state, z, v, {k: targets[k] for k in set(keys) | {"supervised"}}
        )
        for k in keys:
            for weight in (
                [choices[k][1]]
                if choices
                else ([0.0] if k == "supervised" else [0.1, 1.0])
            ):
                ranks = [choices[k][2]] if choices else [64, 128, 192, 256, 384]
                E = joint(S, C["supervised"], C[k], len(z) * 0.03, weight, max(ranks))
                H, R = V @ E, E.T @ B
                gram, reg = E.T @ S @ E, len(z) * (E.T @ E)
                for rank in ranks:
                    for penalty in (
                        [choices[k][3]] if choices else [0.3, 0.6, 1.0, 1.5, 3.0]
                    ):
                        W = torch.linalg.solve(
                            (gram + penalty * reg)[:rank, :rank], R[:rank]
                        )
                        pred = state[-1] + H[:, :rank] @ W
                        losses = bypath(rms(pred.view(-1, 214, 3), va[2]), n)
                        if choices:
                            log[k] = losses.tolist()
                        else:
                            log[k].append(
                                [float(losses.mean()), mode, weight, rank, penalty]
                            )
        if not choices:
            print(mode, {k: round(min(v)[0], 7) for k, v in log.items()}, flush=True)
    return log


def main():
    check_lock()
    for name in ["advance", "history", "innovation"]:
        for path, digest in read(name + "/lock.json")["files"].items():
            assert sha(path) == digest
    design = dict(
        source=sha(__file__),
        pools=pools,
        rule="Validation selects each arm, then compare the best future target against all validation-tuned controls on five training folds. No test access. Require lower mean RMSD in every fold versus strongest control and a positive paired 95% lower bound before further evaluation.",
    )
    freeze(root / "design.json", design)
    if not (root / "validation.json").exists():
        log = run(*data_for()[:3])
        save(
            root / "validation.json",
            dict(trials=log, selected={k: min(rows) for k, rows in log.items()}),
        )
    selected = read(root / "validation.json")["selected"]
    print("selected", selected, flush=True)
    winner = min(["future", "future_change"], key=selected.get)
    control = min(["supervised", "control", "past_change"], key=selected.get)
    choices = {k: v[1:] for k, v in selected.items()}
    freeze(
        root / "lock.json",
        dict(
            source=sha(__file__),
            grid=sha(root / "validation.json"),
            winner=winner,
            control=control,
            choices=choices,
        ),
    )
    ids = split["train"]
    records = []
    for i, g in enumerate(
        np.array_split(np.random.default_rng(42).permutation(ids[1:]), 5)
    ):
        held = g.tolist()
        keep = [k for k in ids if k not in held]
        assert ids[0] in keep and set(held).isdisjoint(keep)
        file = root / f"fold{i}.json"
        if not file.exists():
            scores = run(*data_for(keep, held)[:3], choices)
            save(file, dict(held=held, scores=scores, lock=sha(root / "lock.json")))
        row = read(file)
        assert row["held"] == held and row["lock"] == sha(root / "lock.json")
        records.append(row["scores"])
        print(i, {k: np.mean(v) for k, v in row["scores"].items()}, flush=True)
    all_scores = {k: np.concatenate([row[k] for row in records]) for k in choices}
    diffs = [float(np.mean(row[control]) - np.mean(row[winner])) for row in records]
    stats = summarize(
        {
            "future": all_scores[winner],
            **{k: all_scores[k] for k in ["control", "supervised", "past_change"]},
        }
    )
    passed = min(diffs) > 0 and stats["paired"][control]["interval_A"][0] > 0
    save(
        root / "cv.json",
        dict(
            winner=winner, control=control, fold_gains_A=diffs, passed=passed, **stats
        ),
    )
    print("passed", passed, flush=True)


if __name__ == "__main__":
    main()
