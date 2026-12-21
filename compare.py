"""Lock a validation-selected JEPA revision, then rescore the previously seen test set."""

from linear_jepa import project
from revise import root, variants, seeds, run, development
from fit import (
    torch,
    nn,
    Forecast,
    predict,
    dataset,
    check_lock,
    freeze,
    cfg,
    split,
    paths,
)
from common import read, save, sha, np, lid, Path
import csv


def pilot(name, seed):
    return root / f"pilot_{name}{seed}.json"


def summary():
    scores = {}
    for name in ["B", "C", *variants]:
        rows = []
        for seed in seeds:
            if name in ["B", "C"]:
                rec = read(f"runs/{name}{seed}.json")
                rows.append(rec["epochs"][rec["selected"] - 1]["val"])
            else:
                rec = read(pilot(name, seed))
                rows.append(rec["validation"])
        scores[name] = dict(per_seed=rows, mean=float(np.mean(rows)))
    return scores


def select():
    check_lock()
    protocol = read("protocol.yaml")
    assert all(sha(k) == v for k, v in protocol["sha256"].items())
    scores = summary()
    candidates = [k for k in variants if variants[k][1] > 0 or k == "linear_future"]
    choice = min(candidates, key=lambda k: scores[k]["mean"])
    control = "masked_control" if choice.startswith("masked_") else "B"
    if choice == "linear_future":
        control = "linear_control"
    record = dict(
        linear_fit=dict(
            rank=8,
            ridge=10,
            inputs="training Z_t",
            targets=["Z_t", "Z_t+10"],
            frozen=True,
        ),
        linear_source=sha("linear_jepa.py"),
        validation=scores,
        chosen=choice,
        control=control,
        comparison="lowest three-seed validation mean among JEPA pilots; compare with matched masking or rank-8 present reconstruction",
        seeds=seeds,
        settings={k: list(v) for k, v in variants.items()},
        original=sha("runs/locked.json"),
        source=sha("revise.py"),
        evaluator=sha("compare.py"),
    )
    freeze(root / "selection.json", record)
    return choice, control


def complete(choice, control):
    arms = list(dict.fromkeys([choice, control]))
    hashes = {}
    for name in arms:
        if name == "B":
            continue
        if name.startswith("linear_"):
            key = "runs/" + name + ".pt"
            hashes[key] = sha(key)
        for seed in seeds:
            base = f"runs/revised_{name}{seed}"
            info = (
                pilot(name, seed)
                if name.startswith(("masked_", "linear_"))
                else root / f"full_{name}{seed}.json"
            )
            if not info.exists() or not Path(base + ".final.pt").exists():
                if "train" not in locals():
                    train, val, n = development()
                result = run(name, seed, train, val, n, cfg["epochs"], keep=True)
                assert result["epochs"][:6] == read(pilot(name, seed))["epochs"][:6]
                save(info, result)
            rec = read(info)
            assert (
                len(rec["epochs"]) == 20
                and min(rec["epochs"], key=lambda r: r["validation"])["epoch"]
                == rec["selected"]
            )
            for p in [str(info), base + ".best.pt", base + ".final.pt"]:
                hashes[p] = sha(p)
    hashes[str(root / "selection.json")] = sha(root / "selection.json")
    freeze(root / "locked.json", hashes)


def evaluate(choice, control):
    check_lock()
    assert all(sha(k) == v for k, v in read(root / "locked.json").items())
    with np.load("runs/stats.npz") as s:
        data, n, _ = dataset("test", (s["mean"], s["std"]))
    results = {}
    with np.load("runs/predictions.npz") as old:
        assert np.array_equal(old["truth"], data[2].numpy())
        results.update({f"{a}{s}": old[f"{a}{s}"] for a in "BC" for s in seeds})
    models = list(dict.fromkeys(["B", "C", control, choice]))
    for name in models[2:]:
        for seed in seeds:
            key = f"{name}{seed}"
            state = torch.load(
                "runs/revised_" + key + ".best.pt",
                weights_only=True,
                map_location="cpu",
            )
            net = Forecast("aux.2.weight" in state)
            if hasattr(net, "aux"):
                net.aux[-1] = nn.Linear(256, state["aux.2.weight"].shape[0])
            net.load_state_dict(state)
            inputs = project(name, data) if name.startswith("linear_") else data
            y = predict(net, inputs)
            if hasattr(net, "aux"):
                del net.aux
                assert torch.equal(y, predict(net, inputs))
            results[key] = y.numpy()
    truth = data[2].numpy().astype(float)
    ids = np.repeat(split["test"], n)
    ts = np.concatenate([paths[k]["origins"] for k in split["test"]])
    np.savez("runs/revised_predictions.npz", path=ids, t=ts, truth=truth, **results)
    metrics = {}
    path_scores = {}
    with open(root / "windows.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["model", "seed", "path", "t", "rmsd_A", "lid_A", "outside_fraction"]
        )
        for name in models:
            per = []
            for seed in seeds:
                y = results[f"{name}{seed}"].astype(float)
                err = ((y - truth) ** 2).sum(-1)
                d = np.linalg.norm(np.diff(y, axis=1), axis=2)
                v = np.column_stack(
                    [
                        np.sqrt(err.mean(1)),
                        np.sqrt(err[:, lid].mean(1)),
                        ((d < 3.4) | (d > 4.2)).mean(1),
                    ]
                )
                for k, t, row in zip(ids, ts, v):
                    writer.writerow([name, seed, k, t, *row])
                per.append(np.stack([v[ids == k].mean(0) for k in split["test"]]))
            per = np.stack(per)
            path_scores[name] = per[:, :, 0]
            metrics[name] = dict(
                zip(["rmsd_A", "lid_A", "outside_fraction"], per.mean((0, 1)).tolist())
            )
            metrics[name]["per_seed"] = per[:, :, 0].mean(1).tolist()
    differences = {}
    for ref in dict.fromkeys([control, "B", "C"]):
        diff = path_scores[ref] - path_scores[choice]
        paths_mean = diff.mean(0)
        boot = (
            np.random.default_rng(42)
            .choice(paths_mean, (2000, len(paths_mean)))
            .mean(1)
        )
        differences[ref] = dict(
            delta_A=float(diff.mean()),
            per_seed_A=diff.mean(1).tolist(),
            wins=int((paths_mean > 0).sum()),
            conditional95_A=np.percentile(boot, [2.5, 97.5]).tolist(),
        )
    record = dict(
        exploratory=True,
        selected=choice,
        matched_control=control,
        scores=metrics,
        reference_minus_selected=differences,
    )
    save(root / "metrics.json", record)
    print(record)


if __name__ == "__main__":
    choice, control = select()
    complete(choice, control)
    evaluate(choice, control)
