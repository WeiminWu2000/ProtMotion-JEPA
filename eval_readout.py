"""Frozen coordinate-space replay of the local readouts and their combinations."""

from common import domains, read, save, sha, np
from fit import torch, freeze, dataset, split, paths, check_lock
from domain_readout import root, forecast
from audit_motion import score, summarize


def apply(tr, observed, spec):
    raw = {
        k: p.reshape(-1, 214, 3)
        for k, _, p in forecast(
            tr, observed, read(root / "domain_lock.json")["settings"]
        )
    }
    out = {"local_" + k: p for k, p in raw.items()}
    for key, weights in spec["weights"].items():
        pred = raw["baseline"].clone()
        for m, w in zip(domains, weights):
            for arm, c in zip(["geometry", "direct", "present", "future"], w[1:]):
                if c:
                    pred[:, m] += c * (raw[arm][:, m] - raw["baseline"][:, m])
        out[key] = pred
    return out


def main():
    check_lock()
    for name in ["domain_design", "blend_design"]:
        assert all(
            sha(p) == v for p, v in read(root / (name + ".json"))["files"].items()
        )
    cfg = read(root / "blend_lock.json")
    primary = cfg["primary"]
    cv = read(root / "blend_cv.json")
    assert cv["primary"] == primary and cv["paired"][primary]["interval_A"][0] > 0
    for i in range(5):
        s = read(root / f"blend{i}.json")["scores"]
        assert np.mean(s["future"]) < np.mean(s[primary])
    files = [
        "eval_readout.py",
        "readout/blend_lock.json",
        "readout/domain_lock.json",
        "readout/blend_cv.json",
        "readout/blend_design.json",
        "readout/domain_design.json",
        "runs/temporal/predictions.npz",
        "manifest.json",
    ]
    freeze(
        root / "evaluation.json",
        dict(
            files={k: sha(k) for k in files},
            primary=primary,
            rule="Reused test, compare with validation-selected present-feature combination. Report supervised and uncombined predictors. Bootstrap 10000 paths draws seed 42 and exact two-sided sign test. No test tuning.",
        ),
    )
    tr, _, st = dataset("train")
    va, n, _ = dataset("val", st)
    val = score(apply(tr, va[:2], cfg), va[2], n)
    for k, v in cfg["validation"].items():
        np.testing.assert_allclose(np.mean(val[k]), v, rtol=0, atol=1e-10)
    for k in ["geometry", "present", "future", "baseline", "direct"]:
        np.testing.assert_allclose(
            np.mean(val["local_" + k]),
            read(root / "domain_lock.json")["validation"][k],
            rtol=0,
            atol=1e-10,
        )
    print("Independent validation replay passed", flush=True)
    te, n, _ = dataset("test", st)
    out = apply(tr, te[:2], cfg)
    ids = np.repeat(split["test"], n)
    ts = np.concatenate([paths[k]["origins"] for k in split["test"]])
    with np.load("runs/temporal/predictions.npz") as prev:
        for k, v in [("truth", te[2].numpy()), ("path", ids), ("t", ts)]:
            assert np.array_equal(prev[k], v)
        np.testing.assert_allclose(
            out["local_baseline"].numpy(), prev["supervised"], atol=1e-8, rtol=0
        )
        out["previous_future"] = torch.from_numpy(prev["future"])
    scores = score(out, te[2], n)
    np.savez(
        "runs/readout/predictions.npz",
        path=ids,
        t=ts,
        truth=te[2].numpy(),
        **{k: v.numpy() for k, v in out.items()},
    )
    save(
        root / "test.json",
        dict(primary=primary, paths=split["test"], scores=scores, **summarize(scores)),
    )
    print(summarize(scores)["mean_A"], flush=True)


if __name__ == "__main__":
    main()
