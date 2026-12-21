"""Independent checks for the selected low-rank follow-up."""

from common import read, sha, np, Path, lid
from fit import torch, dataset, check_lock, split, cfg, pair, predict
from linear_jepa import fit_projection, transform
from compare import summary

check_lock()
selection = read("revision/selection.json")
assert summary() == selection["validation"]
assert (
    selection["chosen"] == "linear_future" and selection["control"] == "linear_control"
)
for f, h in read("revision/locked.json").items():
    assert sha(f) == h
for f, h in read("protocol.yaml")["sha256"].items():
    assert sha(f) == h
train, _, stats = dataset("train")
val, n, _ = dataset("val", stats)
test, counts, _ = dataset("test", stats)
assert len(counts) == 20 and sum(counts) == 640
with np.load("runs/revised_predictions.npz") as f:
    pred = {k: f[k] for k in f.files}
assert np.array_equal(pred["truth"], test[2].numpy())
assert np.array_equal(pred["path"], np.repeat(split["test"], counts))
scores = read("revision/metrics.json")
by_path = {}
for name in ["linear_control", "linear_future"]:
    state = torch.load(f"runs/{name}.pt", map_location="cpu", weights_only=True)
    fitted = fit_projection(train, name == "linear_future")
    assert state["encoder"].shape == (1536, 8)
    assert state["target_mse"] < state["zero_mse"]
    for k in ["mean", "scale", "encoder", "decoder"]:
        torch.testing.assert_close(state[k], fitted[k])
    vx = transform(val, state)
    tx = transform(test, state)
    changed = transform(
        (test[0], test[1], test[2] * 0, torch.ones_like(test[1][:, -1])), state
    )
    assert torch.equal(tx[1], changed[1])
    paths = []
    for seed in cfg["seeds"]:
        key = name + str(seed)
        net = pair(seed)[0]
        net.load_state_dict(
            torch.load(
                "runs/revised_" + key + ".best.pt",
                weights_only=True,
                map_location="cpu",
            )
        )
        actual = predict(net, vx)
        err = (
            (actual - val[2])
            .square()
            .sum(-1)
            .mean(-1)
            .sqrt()
            .reshape(20, 32)
            .mean(1)
            .mean()
        )
        assert (
            abs(float(err) - read("revision/pilot_" + key + ".json")["validation"])
            < 1e-6
        )
        assert np.array_equal(predict(net, changed).numpy(), pred[key])
        d = np.linalg.norm(pred[key] - pred["truth"], axis=2)
        paths.append((np.linalg.norm(d, axis=1) / np.sqrt(214)).reshape(20, 32).mean(1))
    by_path[name] = np.stack(paths)
    np.testing.assert_allclose(
        by_path[name].mean(1), scores["scores"][name]["per_seed"], atol=1e-9
    )
    print(
        name,
        "training latent MSE",
        state["target_mse"],
        "mean predictor",
        state["zero_mse"],
    )
diff = by_path["linear_control"] - by_path["linear_future"]
rng = np.random.default_rng(42)
ci = np.percentile(
    [diff[:, rng.integers(0, 20, 20)].mean() for _ in range(2000)], [2.5, 97.5]
)
ref = scores["reference_minus_selected"]["linear_control"]
np.testing.assert_allclose(ci, ref["conditional95_A"], atol=1e-9)
assert (diff.mean(0) > 0).sum() == ref["wins"]
print(
    "Verified training-only fit, matching checkpoints, target independence, all per-seed scores and paired interval.",
    ci,
)
