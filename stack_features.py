"""Cross-fit frozen forecast components on disjoint training paths."""

from common import Path, read, save, sha, np
from fit import check_lock, freeze, split, paths
from regional_stack import components, data_for, score
from regional_joint import predict

root = Path("stacking")
cache = Path("runs/stacking")


def extract(tr, observed):
    old, local = components(tr, observed)
    full = predict(old, local, read("regional/joint_lock.json")["weights"])
    out = {k: v for k, v in full.items() if k != "future_only"}
    out.update({"old_" + k: old[k] for k in ["present", "future", "supervised"]})
    out.update({"local_" + k: v for k, v in local.items()})
    out.update({"head_" + k[6:]: v for k, v in old.items() if k.startswith("local_")})
    return out


def record(tr, va, n, held, tag, reference):
    out = extract(tr, va[:2])
    scores = score(out, va[2], n)
    for k, values in reference.items():
        if k == "future_only":
            continue
        if np.isscalar(values):
            np.testing.assert_allclose(np.mean(scores[k]), values, rtol=0, atol=1e-9)
        else:
            np.testing.assert_allclose(scores[k], values, rtol=0, atol=1e-9)
    dest = cache / (tag + ".npz")
    tmp = cache / (tag + ".tmp.npz")
    np.savez(
        tmp,
        truth=va[2].numpy(),
        path=np.repeat(held, n),
        t=np.concatenate([paths[k]["origins"] for k in held]),
        **{k: v.numpy() for k, v in out.items()},
    )
    tmp.replace(dest)
    save(
        root / (tag + ".json"),
        dict(held=held, sha=sha(dest), design=sha(root / "design.json")),
    )
    print(tag, "reproduced", len(held), "paths", flush=True)


def main():
    check_lock()
    for p in [
        "regional/design.json",
        "regional/stack_design.json",
        "readout/domain_design.json",
        "readout/blend_design.json",
    ]:
        assert all(sha(k) == v for k, v in read(p)["files"].items())
    files = [
        "stack_features.py",
        "regional_joint.py",
        "regional/joint_lock.json",
        "regional/stack_lock.json",
        "regional/settings.json",
        "manifest.json",
        "fit.py",
        "common.py",
        "eval_readout.py",
        "regional_stack.py",
        "regional.py",
    ]
    freeze(
        root / "design.json",
        dict(
            files={k: sha(k) for k in files},
            rule="Recreate out-of-fold head predictions for the 159 non-reference training paths. Fit stacking weights only on those predictions. Choose regularization on 20 validation paths by mean path RMSD. No test access in feature construction.",
        ),
    )
    ids = split["train"]
    for i in range(6):
        tag = f"fold{i}" if i < 5 else "validation"
        if i < 5:
            ref = read(f"regional/joint{i}.json")
            held = ref["held"]
            keep = [x for x in ids if x not in held]
            assert (
                len(keep) + len(held) == len(ids)
                and set(keep).isdisjoint(held)
                and ids[0] in keep
            )
        else:
            held = split["val"]
        info = root / (tag + ".json")
        if info.exists() and (cache / (tag + ".npz")).exists():
            rec = read(info)
            assert (
                rec["held"] == held
                and rec["sha"] == sha(cache / (tag + ".npz"))
                and rec["design"] == sha(root / "design.json")
            )
            continue
        tr, va, n, _ = data_for(keep, held) if i < 5 else data_for()
        record(
            tr,
            va,
            n,
            held,
            tag,
            ref["scores"] if i < 5 else read("regional/joint_lock.json")["validation"],
        )
        del tr, va


if __name__ == "__main__":
    main()
