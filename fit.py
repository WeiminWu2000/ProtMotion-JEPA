from common import *
import torch, time, sys, copy
from torch import nn
from torch.nn import functional as F

cfg = read("config.json")
manifest = read("manifest.json")
split = manifest["split"]
paths = manifest["paths"]
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    torch.cuda.set_per_process_memory_fraction(
        min(1, 16 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )


def tensor(a):
    return torch.as_tensor(a, device=device)


def sync():
    if device == "cuda":
        torch.cuda.synchronize()


def rms(x, y):
    return (x - y).square().sum(-1).mean(-1).sqrt()


def bypath(values, counts):
    return torch.stack([v.mean() for v in values.split(counts)])


class Forecast(nn.Module):
    def __init__(self, aux=False):
        super().__init__()
        self.register_buffer("ref", tensor(np.load("reference.npy")))
        self.embed = nn.Sequential(nn.Linear(1536, 128), nn.LayerNorm(128), nn.GELU())
        self.coord = nn.Linear(642, 32)
        self.gru = nn.GRU(160, 192, batch_first=True)
        self.norm = nn.LayerNorm(192)

        def head(n):
            return nn.Sequential(nn.Linear(192, 256), nn.GELU(), nn.Linear(256, n))

        self.pose = head(642)
        if aux:
            self.aux = head(1536)

    def forward(self, x, z):
        assert x.shape[1] == z.shape[1] == 8
        inp = torch.cat(
            [self.embed(z.flatten(2)), self.coord(((x - self.ref) / 10).flatten(2))], -1
        )
        h = self.norm(self.gru(inp)[1][0])
        return x[:, -1] + self.pose(h).view(-1, 214, 3), h

    def latent(self, h, z, target):
        pred = z[:, -1].detach() + self.aux(h).view(-1, 3, 512)
        return F.mse_loss(pred, target.detach())


def pair(seed):
    torch.manual_seed(seed)
    b = Forecast().to(device)
    c = Forecast(True).to(device)
    missing = c.load_state_dict(b.state_dict(), strict=False)
    assert all(k.startswith("aux.") for k in missing.missing_keys)
    assert all(torch.equal(v, c.state_dict()[k]) for k, v in b.state_dict().items())
    return b, c


def dataset(part, stats=None, limit=None):
    if part == "test":
        check_lock()
    xx, zz, yy, ff, hist, counts = [], [], [], [], [], []
    for k in split[part][:limit]:
        p = paths[k]
        a = Path("cache/" + k + ".npy")
        assert sha(a) == p["aligned"]
        x = np.load(a)[:, :, 1, :]
        ts = origins(len(x))
        assert ts.tolist() == p["origins"]
        ix = history(ts)
        with np.load(a.with_suffix(".npz")) as f:
            assert (
                f["path"] == k
                and f["checkpoint"] == weight
                and f["alignment"] == p["aligned"]
            )
            assert np.array_equal(f["frame"], frames(ts, part == "train"))
            z = np.full((len(x), 3, 512), np.nan, "f")
            z[f["frame"]] = f["z"]
        xx.append(x[ix])
        zz.append(z[ix])
        yy.append(x[ts + 10])
        counts.append(len(ts))
        if part == "train":
            hist.append(z[np.unique(ix)])
            ff.append(z[ts + 10])
    if stats is None:
        assert part == "train"
        h = np.concatenate(hist)
        mean = h.mean(0, dtype=float).astype("f")
        std = h.std(0, dtype=float).astype("f")
        floor = max(1e-6, 0.01 * np.median(std[std > 0]))
        assert np.median(std) > 1e-5
        stats = (mean, np.maximum(std, floor))

    def normalize(values):
        return tensor(((np.concatenate(values) - stats[0]) / stats[1]).astype("f"))

    data = (
        tensor(np.concatenate(xx)),
        normalize(zz),
        tensor(np.concatenate(yy)),
        normalize(ff) if ff else None,
    )
    assert all(v is None or torch.isfinite(v).all() for v in data)
    return data, counts, stats


def batches(seed, counts):
    rng = np.random.default_rng(seed)
    shape = (cfg["epochs"], cfg["steps"], cfg["batch"])
    path = rng.integers(len(counts), size=shape)
    return np.cumsum([0] + counts)[path] + rng.integers(np.asarray(counts)[path])


def smoke(data):
    x, z, y, f = [v[:4] for v in data]
    b, c = pair(42)
    start = copy.deepcopy(c.state_dict())
    out, h = c(x, z)
    assert torch.equal(out, b(x, z)[0])
    teacher = f.detach().requires_grad_()
    loss = c.latent(h, z, teacher)
    loss.backward()
    assert teacher.grad is None
    grads = [float(v.grad.norm()) for v in (c.embed[0].weight, c.gru.weight_ih_l0)]
    assert min(grads) > 0
    stripped = copy.deepcopy(c)
    del stripped.aux
    assert torch.equal(out, stripped(x, z)[0])
    opt = torch.optim.AdamW(c.parameters(), lr=0.001)
    initial = F.mse_loss(out, y).item()
    for _ in range(120):
        opt.zero_grad()
        pred, h = c(x, z)
        (F.mse_loss(pred, y) + 0.2 * c.latent(h, z, f)).backward()
        opt.step()
    final = F.mse_loss(c(x, z)[0], y).item()
    assert final < initial * 0.1, (initial, final)
    c.load_state_dict(start)
    assert torch.equal(c(x, z)[0], out)
    print("plumbing", initial, final, grads)
    return dict(initial=initial, final=final, gradient_norms=grads)


@torch.no_grad()
def predict(net, data):
    x, z = data[:2]
    net.eval()
    return torch.cat([net(a, b)[0] for a, b in zip(x.split(128), z.split(128))])


def checkpoint(net, path):
    tmp = Path(path + ".tmp")
    torch.save(net.state_dict(), tmp)
    tmp.replace(path)


def fit(net, arm, seed, idx, train, val, counts):
    base = f"runs/{arm}{seed}"
    if Path(base + ".json").exists():
        info = read(base + ".json")
        assert all(sha(k) == v for k, v in info["files"].items())
        return info
    opt = torch.optim.AdamW(
        net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"] * cfg["steps"])
    best = float("inf")
    log = []
    diag = [v[:64] for v in train]
    sync()
    start = time.perf_counter()
    for epoch, steps in enumerate(idx, 1):
        net.train()
        for ids in steps:
            x, z, y = [v[ids] for v in train[:3]]
            opt.zero_grad(set_to_none=True)
            pred, h = net(x, z)
            loss = F.mse_loss(pred, y)
            if arm == "C":
                loss = loss + cfg["jepa"][arm] * net.latent(h, z, train[3][ids])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), cfg["clip"])
            opt.step()
            sch.step()
        score = float(bypath(rms(predict(net, val), val[2]), counts).mean())
        row = dict(epoch=epoch, val=score)
        if arm == "C":
            with torch.no_grad():
                x, z, y, f = diag
                row.update(
                    J=float(net.latent(net(x, z)[1], z, f)),
                    zero=float(F.mse_loss(z[:, -1], f)),
                )
        log.append(row)
        if score < best:
            best, selected = score, epoch
            checkpoint(net, base + ".best.pt")
        print(base, row, flush=True)
    checkpoint(net, base + ".final.pt")
    sync()
    info = dict(
        seconds=time.perf_counter() - start,
        parameters=sum(p.numel() for p in net.parameters()),
        selected=selected,
        epochs=log,
        files={p: sha(p) for p in [base + ".best.pt", base + ".final.pt"]},
    )
    save(base + ".json", info)
    return info


def freeze(file, obj):
    if Path(file).exists():
        assert read(file) == obj, f"changed specification: {file}"
    else:
        save(file, obj)


def lock_record():
    files = {
        "protocol.yaml": sha("protocol.yaml"),
        "runs/stats.npz": sha("runs/stats.npz"),
    }
    for seed in cfg["seeds"]:
        for arm in "BC":
            base = f"runs/{arm}{seed}"
            info = read(base + ".json")
            assert len(info["epochs"]) == cfg["epochs"]
            assert (
                info["selected"] == min(info["epochs"], key=lambda e: e["val"])["epoch"]
            )
            files[base + ".json"] = sha(base + ".json")
            for kind in ["best", "final"]:
                file = base + "." + kind + ".pt"
                assert sha(file) == info["files"][file]
                files[file] = sha(file)
    return files


def check_lock():
    assert read("runs/locked.json") == lock_record()


def register():
    counts = [len(paths[k]["origins"]) for k in split["train"]]
    indices = {}
    for seed in cfg["seeds"]:
        p = f"runs/batches{seed}.npy"
        ix = batches(seed, counts)
        if Path(p).exists():
            assert np.array_equal(np.load(p), ix)
        else:
            np.save(p, ix)
        indices[p] = sha(p)
    first = split["test"][0]
    ts = paths[first]["origins"]
    sources = [
        "common.py",
        "prepare.py",
        "extract.py",
        "fit.py",
        "config.json",
        "manifest.json",
        "reference.npy",
        "data.txt",
        "model.txt",
        "report.py",
    ]
    freeze(
        "protocol.yaml",
        dict(
            **cfg,
            split=split,
            example=dict(path=first, t=ts[len(ts) // 2], seed=42),
            checkpoint=weight,
            profile=read("protocol.yaml")["profile"]
            if Path("protocol.yaml").exists()
            else read("profile.json"),
            sha256={**indices, **{p: sha(p) for p in sources}},
        ),
    )
    return counts


def train_all():
    counts = register()
    train, n, stats = dataset("train")
    assert n == counts
    val, vc, _ = dataset("val", stats)
    p = "runs/stats.npz"
    if Path(p).exists():
        with np.load(p) as old:
            assert all(
                np.array_equal(old[key], v) for key, v in zip(["mean", "std"], stats)
            )
    else:
        np.savez(p, mean=stats[0], std=stats[1])
    if not Path("runs/plumbing.json").exists():
        save("runs/plumbing.json", smoke(train))
    for seed in cfg["seeds"]:
        ix = tensor(np.load(f"runs/batches{seed}.npy"))
        for arm, net in zip("BC", pair(seed)):
            fit(net, arm, seed, ix, train, val, vc)
    freeze("runs/locked.json", lock_record())


def evaluate():
    check_lock()
    with np.load("runs/stats.npz") as f:
        data, n, _ = dataset("test", (f["mean"], f["std"]))
    x, z, y, _ = data
    preds = {
        "persistence": x[:, -1],
        "velocity": x[:, -1] + (10 / 7) * (x[:, -1] - x[:, 0]),
    }
    for seed in cfg["seeds"]:
        for arm in "BC":
            name = arm + str(seed)
            net = Forecast(arm == "C").to(device)
            net.load_state_dict(
                torch.load(
                    "runs/" + name + ".best.pt", map_location=device, weights_only=True
                )
            )
            preds[name] = predict(net, data)
            if arm == "C":
                del net.aux
                assert torch.equal(preds[name], predict(net, data))
    archive = dict(
        path=np.repeat(split["test"], n),
        t=np.concatenate([paths[k]["origins"] for k in split["test"]]),
        history=x.cpu().numpy(),
        truth=y.cpu().numpy(),
    )
    np.savez(
        "runs/predictions.npz",
        **archive,
        **{k: v.cpu().numpy() for k, v in preds.items()},
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["smoke"]:
        smoke(dataset("train", limit=1)[0])
    else:
        train_all()
        evaluate()
