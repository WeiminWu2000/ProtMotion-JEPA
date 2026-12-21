"""Combine regional forecasts and local readouts with a common validation objective."""

from regional import (
    generate,
    root,
    arms,
    check_lock,
    read,
    save,
    sha,
    freeze,
    np,
    torch,
    domains,
    split,
    data_for,
    summarize,
)
from eval_readout import apply
from audit_motion import score
from readout_blend import metric


def components(tr, obs):
    prev = apply(tr, obs, read("readout/blend_lock.json"))
    local = {
        k: p for k, _, p in generate(tr, obs, read(root / "settings.json")["choices"])
    }
    return prev, local


def directions(prev, local, key):
    base = local["supervised"]
    old = prev["local_baseline"]
    terms = [old - base, prev["local_geometry"] - old, prev["local_direct"] - old]
    if key != "supervised":
        terms.extend([prev["local_" + key] - old, local[key] - base])
    return base, terms


def forms(base, terms, truth):
    G = []
    for m in domains:
        X = torch.stack([p[:, m] for p in [base - truth, *terms]], -1).flatten(1, 2)
        G.append((X.transpose(1, 2) @ X) / 214)
    return torch.stack(G, 1)


def tune(G):
    size = G.shape[-1]
    W = torch.zeros((3, size), dtype=G.dtype)
    W[:, 0] = 1.0
    values = torch.arange(0.0, 1.51, 0.125, dtype=G.dtype)
    for iteration in range(20):
        old = W.clone()
        for j in range(1, size):
            for d in range(3):
                current = torch.einsum("ndij,di,dj->n", G, W, W)
                grad = 2 * (G[:, d, j] @ W[d])
                diff = values - W[d, j]
                trial = (
                    current[:, None]
                    + grad[:, None] * diff
                    + G[:, d, j, j, None] * diff**2
                )
                W[d, j] = values[trial.clamp_min(0).sqrt().mean(0).argmin()]
        if torch.equal(W, old):
            break
    return W


def combine(prev, local, settings):
    pred = {}
    for key, spec in settings.items():
        if spec == "old":
            pred[key] = prev[key]
        elif spec == "local":
            pred[key] = local[key]
        else:
            base, terms = directions(prev, local, key)
            out = base.clone()
            for m, w in zip(domains, spec):
                for alpha, p in zip(w[1:], terms):
                    if alpha:
                        out[:, m] += alpha * p[:, m]
            pred[key] = out
    return pred


def select(tr, va, n):
    prev, local = components(tr, va[:2])
    config = {}
    validation = {}
    for key in arms:
        base, terms = directions(prev, local, key)
        G = forms(base, terms, va[2])
        W = tune(G)
        vals = {"stack": float(metric(G, W).mean())}
        for tag, outputs in [("old", prev), ("local", local)]:
            vals[tag] = float(np.mean(score({key: outputs[key]}, va[2], n)[key]))
        pick = min(vals, key=vals.get)
        config[key] = W.tolist() if pick == "stack" else pick
        validation[key] = vals
    direct = score(combine(prev, local, config), va[2], n)
    for k in arms:
        assert abs(np.mean(direct[k]) - min(validation[k].values())) < 1e-10
    return config, validation


def main():
    check_lock()
    files = [
        "regional.py",
        "regional_stack.py",
        "regional/settings.json",
        "regional/comparison_plan.json",
        "readout_blend.py",
        "eval_readout.py",
        "domain_readout.py",
        "latent_readout.py",
        "readout/blend_lock.json",
        "readout/domain_lock.json",
    ]
    freeze(
        root / "stack_design.json",
        dict(
            files={p: sha(p) for p in files},
            rule="Compare previous, regional, and combined forecasts separately in each arm on the same validation objective. Same candidate weights for present and future. Report all arms.",
        ),
    )
    lock = root / "stack_lock.json"
    if not lock.exists():
        config, val = select(*data_for()[:3])
        freeze(
            lock,
            dict(
                design=sha(root / "stack_design.json"),
                weights=config,
                validation=val,
                primary=min(
                    ["present", "supervised"], key=lambda k: min(val[k].values())
                ),
            ),
        )
    opt = read(lock)
    assert opt["design"] == sha(root / "stack_design.json")
    print("validation", opt["validation"], flush=True)
    rows = []
    for i in range(5):
        ref = read(f"readout/blend{i}.json")
        held = ref["held"]
        keep = [p for p in split["train"] if p not in held]
        assert not set(keep).intersection(held) and len(keep) + len(held) == 160
        f = root / f"stack{i}.json"
        if not f.exists():
            tr, va, n, _ = data_for(keep, held)
            prev, local = components(tr, va[:2])
            sc = score(combine(prev, local, opt["weights"]), va[2], n)
            for k in arms:
                sc["old_" + k] = score({k: prev[k]}, va[2], n)[k]
                np.testing.assert_allclose(
                    sc["old_" + k], ref["scores"][k], atol=1e-9, rtol=0
                )
            save(f, dict(held=held, scores=sc, lock=sha(lock)))
        row = read(f)
        assert row["held"] == held and row["lock"] == sha(lock)
        rows.append(row["scores"])
        print(i, {k: np.mean(v) for k, v in row["scores"].items()}, flush=True)
    save(
        root / "stack_cv.json",
        summarize({k: np.concatenate([s[k] for s in rows]) for k in rows[0]}),
    )


if __name__ == "__main__":
    main()
