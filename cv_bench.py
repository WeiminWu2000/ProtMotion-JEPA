"""Cross-check validation-fixed regularization on disjoint groups of training paths."""

from fit import torch, dataset, split, check_lock, bypath, rms
from common import np, read, save, sha, Path
from linear_jepa import fit_projection


def fold(train_ids, held):
    # The original training path used as the rigid-body reference stays in every fit.
    old = split.copy()
    try:
        split.update(train=train_ids, val=held)
        tr, _, stats = dataset("train")
        # These shards include training targets. Discard the latent target before inference.
        split["train"] = held
        cached, n, _ = dataset("train", stats)
        va = (*cached[:3], None)
    finally:
        split.update(old)
    x = tr[0].flatten(2).double()
    y = tr[2].flatten(1).double()
    vx = va[0].flatten(2).double() - x.mean(0)
    x = x - x.mean(0)
    bias = y.mean(0)
    y = y - bias
    xx = x.transpose(1, 2).reshape(-1, 8)
    prior = torch.linalg.solve(xx.T @ xx, xx.T @ y.reshape(-1))
    target = y - torch.einsum("ntd,t->nd", x, prior)
    base = bias + torch.einsum("ntd,t->nd", vx, prior)
    X = x.flatten(1)
    K = X @ X.T
    cross = vx.flatten(1) @ X.T
    scores = {}
    for variant in ["plain", "control", "future"]:
        alpha, scale = read("benchmark/temporal_" + variant + ".json")["alpha_scale"]
        if variant == "plain":
            gram = K.clone()
            test = cross
        else:
            state = fit_projection(tr, variant == "future")

            def embed(data):
                z = (
                    (data[1].flatten(2) - state["mean"])
                    @ state["encoder"]
                    / state["scale"]
                    * (8 / 1536) ** 0.5
                )
                return z.flatten(1).double() * scale

            z = embed(tr)
            vz = embed(va) - z.mean(0)
            z = z - z.mean(0)
            gram = K + z @ z.T
            test = cross + vz @ z.T
        gram.diagonal().add_(alpha)
        weights = torch.cholesky_solve(target, torch.linalg.cholesky(gram))
        pred = (base + test @ weights).reshape(-1, 214, 3)
        scores[variant] = bypath(rms(pred, va[2]), n).tolist()
    return scores


if __name__ == "__main__":
    check_lock()
    ids = split["train"]
    all_scores = []
    for i, group in enumerate(
        np.array_split(np.random.default_rng(42).permutation(ids[1:]), 5)
    ):
        held = group.tolist()
        fit_ids = [k for k in ids if k not in held]
        assert set(held).isdisjoint(fit_ids) and ids[0] in fit_ids
        p = Path(f"benchmark/cv{i}.json")
        if not p.exists():
            save(p, dict(held=held, source=sha(__file__), scores=fold(fit_ids, held)))
        result = read(p)
        assert result["held"] == held and result["source"] == sha(__file__)
        all_scores.append(result["scores"])
        print(i, {k: np.mean(v) for k, v in result["scores"].items()}, flush=True)
    a = {k: np.concatenate([row[k] for row in all_scores]) for k in all_scores[0]}
    save(
        "benchmark/cv.json",
        dict(
            paths=len(a["future"]),
            mean={k: float(v.mean()) for k, v in a.items()},
            folds=[
                {k: float(np.mean(v)) for k, v in row.items()} for row in all_scores
            ],
            wins_vs_control=int((a["future"] < a["control"]).sum()),
        ),
    )
