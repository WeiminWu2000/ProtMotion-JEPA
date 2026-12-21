"""Evaluate all new forecasters only after locking training and validation artifacts."""

import csv
from common import np, read, sha, lid, Path, save
from fit import torch, dataset, freeze, check_lock, split, cfg, paths, bypath, rms
from train_bench import make, predict, codes, check
from ridge import predict_ridge
from verify_bench import solve
from temporal_ridge import forecast

root = Path("benchmark")
seeds = cfg["seeds"]
neural = ["transformer", "egnn", "gvp"]
linear = ["ridge", "temporal_plain", "temporal_control", "temporal_future"]


def load(p):
    return torch.load(p, map_location="cpu", weights_only=True)


def lock():
    check_lock()
    fingerprints = {}
    for src in [
        "protocol.yaml",
        "runs/locked.json",
        "revision/locked.json",
        "benchmark_eval.py",
        "ridge.py",
        "temporal_ridge.py",
        "train_bench.py",
        "forecasters.py",
        "cv_bench.py",
        "benchmark/cv.json",
        "verify_bench.py",
        "benchmark/equal_scale.json",
        "runs/predictions.npz",
        "runs/revised_predictions.npz",
        *[f"benchmark/cv{i}.json" for i in range(5)],
    ]:
        fingerprints[src] = sha(src)
    for d in [read("protocol.yaml")["sha256"], read("revision/locked.json")]:
        assert all(sha(k) == v for k, v in d.items())
    val = {}
    for method in linear + neural:
        keys = [f"{method}_plain_{s}" for s in seeds] if method in neural else [method]
        scores = []
        for key in keys:
            file = "benchmark/" + key + ".json"
            info = read(file)
            fingerprints[file] = sha(file)
            if method in neural:
                assert len(info["epochs"]) == 20 and info["selected"] == 1 + info[
                    "epochs"
                ].index(min(info["epochs"]))
                assert info["validation"] == min(info["epochs"])
                assert all(sha(k) == v for k, v in info["sources"].items())
            elif method == "ridge":
                assert (
                    info["source"] == sha("ridge.py")
                    and abs(min(info["grid"].values()) - info["validation"]) < 1e-6
                )
            else:
                assert info["source"] == sha("temporal_ridge.py") and info[
                    "validation"
                ] == min(row[2] for row in info["trials"])
            for p, h in info["files"].items():
                assert sha(p) == h
                fingerprints[p] = h
            scores.append(info["validation"])
        val[method] = float(np.mean(scores))
    sensitivity = read(root / "equal_scale.json")
    assert sensitivity["source"] == sha("verify_bench.py")
    val["equal_scale_control"] = sensitivity["validation_control"]
    controls = [k for k in val if k != "temporal_future"]
    freeze(
        root / "lock.json",
        dict(
            files=fingerprints,
            validation=val,
            reference=min(controls, key=val.get),
            candidate="temporal_future",
            matched="temporal_control",
            design="Exploratory reuse of original 20 test paths. Whole-path percentile bootstrap, 2000 draws, seed 42. Positive difference favors future features.",
        ),
    )
    return val


def run_on(data, validate=False):
    out = {}
    for name in linear:
        state = load("runs/bench/" + name + ".pt")
        y = predict_ridge(data[0], state) if name == "ridge" else forecast(data, state)
        out[name] = y.numpy()
    for kind in neural:
        z = codes(data, "plain")
        for seed in seeds:
            key = f"{kind}_plain_{seed}"
            net = make(kind, seed)
            net.load_state_dict(load("runs/bench/" + key + ".best.pt"))
            if validate:
                check(net, data[0][:4], z[:4])
            out[key] = predict(net, data, z).numpy()
    return out


def measure():
    val = lock()
    with np.load("runs/stats.npz") as f:
        stats = f["mean"], f["std"]
    va, counts, _ = dataset("val", stats)
    for k, y in run_on(va, True).items():
        score = float(bypath(rms(torch.from_numpy(y), va[2]), counts).mean())
        expected = read(root / (k + ".json"))["validation"]
        assert abs(score - expected) < 2e-5, (k, score, expected)
    data, n, _ = dataset("test", stats)
    out = run_on(data)
    # Prespecified identical feature scaling, independently solved in the dual.
    tr, _, _ = dataset("train")
    opt = read(root / "equal_scale.json")
    out["equal_scale_control"] = solve(tr, data, "control", opt["alpha"], opt["scale"])
    y = data[2].numpy().astype(float)
    ids = np.repeat(split["test"], n)
    ts = np.concatenate([paths[k]["origins"] for k in split["test"]])
    with (
        np.load("runs/predictions.npz") as orig,
        np.load("runs/revised_predictions.npz") as revised,
    ):
        for f in (orig, revised):
            assert (
                np.array_equal(f["path"], ids)
                and np.array_equal(f["t"], ts)
                and np.array_equal(f["truth"], y)
            )
        for key in ["persistence", "velocity"]:
            out[key] = orig[key]
        for name in ["B", "C", "linear_control", "linear_future"]:
            for s in seeds:
                out[f"{name}_{s}"] = revised[f"{name}{s}"]
    np.savez("runs/bench/predictions.npz", truth=y, path=ids, t=ts, **out)
    grouped = {}
    with open(root / "windows.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "path", "t", "rmsd_A", "lid_A", "outside_fraction"])
        for key, pred in out.items():
            pred = pred.astype(float)
            assert pred.shape == y.shape and np.isfinite(pred).all()
            errors = ((pred - y) ** 2).sum(-1)
            d = np.linalg.norm(np.diff(pred, axis=1), axis=-1)
            m = np.column_stack(
                [
                    np.sqrt(errors.mean(1)),
                    np.sqrt(errors[:, lid].mean(1)),
                    ((d < 3.4) | (d > 4.2)).mean(1),
                ]
            )
            for path, t, row in zip(ids, ts, m):
                writer.writerow([key, path, t, *row])
            name = (
                key.rsplit("_", 1)[0].removesuffix("_plain")
                if key.rsplit("_", 1)[-1].isdigit()
                else key
            )
            grouped.setdefault(name, []).append(
                np.stack([m[ids == p].mean(0) for p in split["test"]])
            )
    agg = {k: np.mean(v, axis=0) for k, v in grouped.items()}
    measures = {}
    with open(root / "scores.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "model",
                "validation_A",
                "test_A",
                "lid_A",
                "outside_fraction",
                "minus_future_A",
                "lower_A",
                "upper_A",
                "future_wins",
            ]
        )
        for k in sorted(agg, key=lambda k: agg[k][:, 0].mean()):
            score = agg[k].mean(0)
            delta = agg[k][:, 0] - agg["temporal_future"][:, 0]
            ci = np.percentile(
                np.random.default_rng(42).choice(delta, (2000, len(delta))).mean(1),
                [2.5, 97.5],
            )
            valid = val.get(
                k, read("revision/selection.json")["validation"].get(k, {}).get("mean")
            )
            measures[k] = dict(
                validation=valid,
                rmsd_A=float(score[0]),
                lid_A=float(score[1]),
                outside_fraction=float(score[2]),
                per_run_A=[float(row[:, 0].mean()) for row in grouped[k]],
                minus_future_A=float(delta.mean()),
                ci95_A=ci.tolist(),
                future_wins=int(sum(delta > 0)),
            )
            w.writerow([k, valid, *score, delta.mean(), *ci, sum(delta > 0)])
    with open(root / "paths.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", *agg])
        for i, k in enumerate(split["test"]):
            w.writerow([k, *[v[i, 0] for v in agg.values()]])
    save(
        root / "metrics.json",
        dict(paths=len(n), windows=sum(n), exploratory=True, scores=measures),
    )
    print((root / "scores.csv").read_text())


if __name__ == "__main__":
    measure()
