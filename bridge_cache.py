"""Rebuild matched development forecasts, preserving vector-valued corrections."""

from bridge import (
    read,
    sha,
    root,
    inner,
    load,
    estimate,
    innovations,
    loss,
    np,
    Path,
    lock,
)


def main():
    old = read(root / "paired.json")
    j, gain = read(root / "validation.json")["choice"]["present"]
    for i in [5, 0, 1, 2, 3, 4]:
        out = Path(f"runs/bridge/{i}.npz")
        meta = dict(
            source=sha(__file__),
            paired=sha(root / "paired.json"),
            base=sha("bridge.py"),
            calibration=sha("nested_fit.py"),
        )
        name = f"cache{i}.json"
        if out.exists() and (root / name).exists():
            assert read(root / name) == dict(meta, sha=sha(out))
            continue
        p = inner(i) if i < 5 else load([f"fold{n}" for n in range(5)])
        v = load([f"fold{i}" if i < 5 else "validation"])
        truth = v.pop("truth")
        prior = estimate(p, v)
        terms = innovations(p, v)
        d = gain * terms["present"][j]
        rows = {
            k: prior["adaptive_" + k] + d for k in ["present", "future", "supervised"]
        }
        for k in ["present", "future"]:
            ref = old["folds"][i] if i < 5 else old["validation"]
            np.testing.assert_allclose(loss(rows[k], truth), ref[k], rtol=0, atol=1e-10)
        tmp = out.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            **rows,
            **{k + str(n): z for k, ds in terms.items() for n, z in enumerate(ds)},
            truth=truth,
            path=v["path"],
            t=v["t"],
        )
        tmp.replace(out)
        lock(name, dict(meta, sha=sha(out)))
        print(i, flush=True)
        del p, v, terms, prior


if __name__ == "__main__":
    main()
