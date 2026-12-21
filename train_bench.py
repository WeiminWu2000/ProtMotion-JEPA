import sys, time
from common import read, save, sha, np, Path
from fit import torch, nn, F, cfg, dataset, check_lock, bypath, rms, device
from forecasters import model


def codes(data, variant):
    if variant == "plain":
        return torch.zeros(len(data[0]), 8, 8, device=data[0].device)
    assert variant in ["control", "future"]
    state = torch.load(
        "runs/linear_" + variant + ".pt", weights_only=True, map_location=data[0].device
    )
    return (
        (data[1].flatten(2) - state["mean"])
        @ state["encoder"]
        / state["scale"]
        * (8 / 1536) ** 0.5
    )


@torch.no_grad()
def predict(net, data, z):
    net.eval()
    return torch.cat([net(x, c) for x, c in zip(data[0].split(64), z.split(64))])


def make(kind, seed):
    torch.manual_seed(seed)
    return model(kind).to(device)


def check(net, x, z):
    with torch.no_grad():
        pred = net(x, z)
        assert pred.shape == (len(x), 214, 3) and torch.isfinite(pred).all()
        if hasattr(net, "adj"):
            ref = net.ref.clone()
            rot = torch.tensor(
                [[0.6, 0.8, 0.0], [-0.8, 0.6, 0.0], [0.0, 0.0, -1.0]], device=device
            )
            net.ref.copy_(ref @ rot + 4)
            torch.testing.assert_close(
                net(x @ rot + 4, z), pred @ rot + 4, atol=0.0001, rtol=1e-5
            )
            net.ref.copy_(ref)
    net(x, z).square().mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
    net.zero_grad(set_to_none=True)


def train(kind, variant, seed, tr, val, n, z, vz):
    key = f"{kind}_{variant}_{seed}"
    base = "runs/bench/" + key
    record = "benchmark/" + key + ".json"
    sources = {
        p: sha(p)
        for p in [
            "forecasters.py",
            "train_bench.py",
            "config.json",
            f"runs/batches{seed}.npy",
        ]
    }
    if variant != "plain":
        sources["runs/linear_" + variant + ".pt"] = sha(
            "runs/linear_" + variant + ".pt"
        )
    if Path(record).exists():
        old = read(record)
        assert old["sources"] == sources and all(
            sha(k) == h for k, h in old["files"].items()
        )
        return
    idx = torch.as_tensor(np.load(f"runs/batches{seed}.npy"), device=device)
    net = make(kind, seed)
    check(net, tr[0][:4], z[:4])
    opt = torch.optim.AdamW(
        net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"] * cfg["steps"])
    log = []
    resume = Path(base + ".resume.pt")
    spent = 0.0
    if resume.exists():
        state = torch.load(resume, weights_only=True, map_location=device)
        assert state["sources"] == sources
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        sch.load_state_dict(state["sch"])
        log = state["log"]
        spent = state["spent"]
    start = time.monotonic()
    for epoch, batches in enumerate(idx, 1):
        if epoch <= len(log):
            continue
        net.train()
        for ids in batches:
            opt.zero_grad(set_to_none=True)
            pred = net(tr[0][ids], z[ids])
            loss = F.mse_loss(pred, tr[2][ids])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), cfg["clip"])
            opt.step()
            sch.step()
        score = float(bypath(rms(predict(net, val, vz), val[2]), n).mean())
        assert np.isfinite(score)
        if not log or score < min(log):
            torch.save(net.state_dict(), base + ".best.pt")
        log.append(score)
        elapsed = time.monotonic() - start + spent
        print(key, epoch, score, elapsed, flush=True)
        tmp = resume.with_suffix(".tmp")
        torch.save(
            dict(
                sources=sources,
                net=net.state_dict(),
                opt=opt.state_dict(),
                sch=sch.state_dict(),
                log=log,
                spent=elapsed,
            ),
            tmp,
        )
        tmp.replace(resume)
    torch.save(net.state_dict(), base + ".final.pt")
    save(
        record,
        dict(
            name=kind,
            variant=variant,
            seed=seed,
            sources=sources,
            epochs=log,
            validation=min(log),
            selected=log.index(min(log)) + 1,
            seconds=spent + time.monotonic() - start,
            device=device,
            parameters=sum(p.numel() for p in net.parameters()),
            files={p: sha(p) for p in [base + ".best.pt", base + ".final.pt"]},
        ),
    )
    resume.unlink()


if __name__ == "__main__":
    check_lock()
    assert all(sha(k) == h for k, h in read("protocol.yaml")["sha256"].items())
    print(device, torch.get_num_threads(), flush=True)
    tr, _, stats = dataset("train")
    val, n, _ = dataset("val", stats)
    for job in sys.argv[1:]:
        kind, variant = job.split("_")
        z, vz = codes(tr, variant), codes(val, variant)
        for seed in cfg["seeds"]:
            train(kind, variant, seed, tr, val, n, z, vz)
