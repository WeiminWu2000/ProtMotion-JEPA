"""Refit base predictors excluding each pair of development folds."""

from itertools import combinations
from common import Path, read, save, sha, np
from fit import check_lock, freeze, split, paths
from stack_features import extract, data_for


def main():
    check_lock()
    files = read("stacking/design.json")["files"]
    assert all(sha(k) == v for k, v in files.items())
    groups = [read(f"stacking/fold{i}.json")["held"] for i in range(5)]
    ids = split["train"]
    assert sorted(sum(groups, [])) == sorted(ids[1:])
    freeze(
        Path("nested/design.json"),
        dict(
            groups=groups,
            source=sha(__file__),
            base=sha("stacking/design.json"),
            motion=sha("motion.py"),
            rule="Fixed prior regional blends. Refit base learners excluding both folds. Refit final calibration on inner predictions. Development only.",
        ),
    )
    for i, j in combinations(range(5), 2):
        held = groups[i] + groups[j]
        keep = [k for k in ids if k not in held]
        tag = f"pair{i}{j}"
        dest = Path(f"runs/nested/{tag}.npz")
        info = Path(f"nested/{tag}.json")
        meta = dict(held=held, fit=keep, design=sha("nested/design.json"))
        if dest.exists() and info.exists():
            assert read(info) == dict(meta, sha=sha(dest))
            continue
        tr, va, n, _ = data_for(keep, held)
        assert np.array_equal(n, np.full(len(held), 32))
        out = extract(tr, va[:2])
        tmp = dest.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            truth=va[2].numpy(),
            path=np.repeat(held, n),
            t=np.concatenate([paths[k]["origins"] for k in held]),
            **{k: v.numpy() for k, v in out.items()},
        )
        tmp.replace(dest)
        save(info, dict(meta, sha=sha(dest)))
        print(tag, len(keep), len(held), flush=True)
        del tr, va, out


if __name__ == "__main__":
    main()
