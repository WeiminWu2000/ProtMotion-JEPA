"""Select domain correction strengths on whole-protein validation RMSD."""

from domain_readout import (
    forecast,
    root,
    read,
    save,
    sha,
    torch,
    freeze,
    data_for,
    np,
    split,
    check_lock,
    summarize,
)
from common import domains

# The same coordinate correction and direct regression are available in both arms.
families = {
    "supervised": ["geometry", "direct"],
    "present": ["geometry", "direct", "present"],
    "future": ["geometry", "direct", "future"],
}


def forms(tr, va, n):
    settings = read(root / "domain_lock.json")["settings"]
    pred = {k: p.reshape(-1, 214, 3) for k, _, p in forecast(tr, va[:2], settings)}
    error = pred["baseline"] - va[2]
    matrices = []
    assert set(n) == {32}
    for mask in domains:
        a = torch.stack(
            [error[:, mask]]
            + [
                (pred[k][:, mask] - pred["baseline"][:, mask])
                for k in ["geometry", "direct", "present", "future"]
            ],
            -1,
        ).flatten(1, 2)
        matrices.append((a.transpose(1, 2) @ a) / 214)
    G = torch.stack(matrices, 1)
    assert torch.isfinite(G).all()
    return G


def metric(G, W):
    return (
        torch.einsum("ndij,di,dj->n", G, W, W).clamp_min(0).sqrt().view(-1, 32).mean(1)
    )


def tune(G, keys):
    # Finite coordinate search with fixed order, global score and identical starts.
    names = ["geometry", "direct", "present", "future"]
    W = torch.zeros((3, 5), dtype=G.dtype)
    W[:, 0] = 1.0
    values = torch.arange(0, 1.51, 0.125, dtype=G.dtype)
    for _ in range(12):
        old = W.clone()
        for name in keys:
            j = names.index(name) + 1
            for d in range(3):
                current = torch.einsum("ndij,di,dj->n", G, W, W)
                gradient = 2 * (G[:, d, j] @ W[d])
                diff = values - W[d, j]
                trial = (
                    current[:, None]
                    + gradient[:, None] * diff
                    + G[:, d, j, j, None] * diff**2
                )
                W[d, j] = values[trial.clamp_min(0).sqrt().mean(0).argmin()]
        if torch.equal(old, W):
            break
    return W


def main():
    check_lock()
    d = read(root / "domain_design.json")
    assert all(sha(p) == h for p, h in d["files"].items())
    freeze(
        root / "blend_design.json",
        dict(
            files={
                p: sha(p)
                for p in [
                    "readout_blend.py",
                    "readout/domain_lock.json",
                    "readout/domain_cv.json",
                ]
            },
            families=families,
            rule="Tune all correction strengths using whole-pose validation RMSD. Compare future against validation-best non-JEPA and report the previous local coordinate fit. Training folds refit all base estimators. Development only.",
        ),
    )
    lock = root / "blend_lock.json"
    if not lock.exists():
        G = forms(*data_for()[:3])
        settings = {k: tune(G, v) for k, v in families.items()}
        val = {k: float(metric(G, W).mean()) for k, W in settings.items()}
        primary = min(["supervised", "present"], key=val.get)
        freeze(
            lock,
            dict(
                design=sha(root / "blend_design.json"),
                weights={k: v.tolist() for k, v in settings.items()},
                validation=val,
                primary=primary,
            ),
        )
    opt = read(lock)
    assert opt["design"] == sha(root / "blend_design.json")
    print("validation", opt["validation"], opt["primary"], flush=True)
    rows = []
    for i in range(5):
        prev = read(root / f"domain{i}.json")
        held = prev["held"]
        keep = [k for k in split["train"] if k not in held]
        assert len(held) + len(keep) == 160 and set(keep).isdisjoint(held)
        dest = root / f"blend{i}.json"
        if not dest.exists():
            G = forms(*data_for(keep, held)[:3])
            scores = {
                k: metric(G, torch.tensor(w, dtype=G.dtype)).tolist()
                for k, w in opt["weights"].items()
            }
            for j, k in enumerate(
                ["baseline", "geometry", "direct", "present", "future"]
            ):
                W = torch.zeros((3, 5), dtype=G.dtype)
                W[:, 0] = W[:, j] = 1.0
                ref = metric(G, W).tolist()
                np.testing.assert_allclose(
                    ref, prev["scores"][k]["all"], atol=1e-9, rtol=0
                )
                scores["local_" + k] = ref
            save(dest, dict(scores=scores, held=held, lock=sha(lock)))
        row = read(dest)
        assert row["held"] == held and row["lock"] == sha(lock)
        rows.append(row["scores"])
        print(i, {k: np.mean(row["scores"][k]) for k in families}, flush=True)
    all_scores = {k: np.concatenate([row[k] for row in rows]) for k in rows[0]}
    save(root / "blend_cv.json", dict(primary=opt["primary"], **summarize(all_scores)))


if __name__ == "__main__":
    main()
