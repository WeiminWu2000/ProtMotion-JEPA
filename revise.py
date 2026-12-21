"""Exploratory follow-up. Keeps the original locked experiment immutable."""

from linear_jepa import project
from fit import (
    Forecast,
    cfg,
    check_lock,
    dataset,
    pair,
    predict,
    rms,
    bypath,
    checkpoint,
    freeze,
    torch,
    F,
    nn,
    time,
    sys,
)
from common import Path, np, sha, read, save

root = Path("revision")
seeds = cfg["seeds"]
variants = {
    "linear_control": ("absolute", 0.0),
    "linear_future": ("absolute", 0.0),
    "weak": ("delta", 0.02),
    "absolute": ("absolute", 0.05),
    "projected": ("projected", 0.02),
    "motion": ("motion", 0.02),
    "masked_control": ("absolute", 0.0),
    "masked_future": ("absolute", 0.1),
    "masked_projected": ("projected", 0.02),
}


def targets(train, mode):
    x, z, y, f = train
    current = z[:, -1].flatten(1)
    future = f.flatten(1).detach()
    if mode == "delta":
        return future - current
    if mode == "absolute":
        return future
    # Directions in frozen embedding space covarying with backbone geometry.
    # Both views used to fit the projection are from the training split only.
    target, geom = (
        (future, y) if mode == "projected" else (future - current, y - x[:, -1])
    )
    geom = geom.flatten(1)
    center = target.mean(0)
    cov = (target - center).T @ (geom - geom.mean(0)) / len(geom)
    basis = torch.linalg.svd(cov, full_matrices=False).U[:, :16]
    projected = (target - center) @ basis
    return projected / projected.square().mean().sqrt().clamp_min(1e-6)


def load(seed):
    return torch.from_numpy(np.load(f"runs/batches{seed}.npy"))


def run(name, seed, train, val, counts, epochs, keep=False):
    mode, weight = variants[name]
    if name.startswith("linear_"):
        train = project(name, train, fit=True)
        val = project(name, val)
    target = targets(train, mode)
    b, net = pair(seed)
    if target.size(1) != 1536:
        net.aux[-1] = nn.Linear(256, target.size(1))
    assert not target.requires_grad
    assert torch.equal(
        b(*[a[:8] for a in train[:2]])[0], net(*[a[:8] for a in train[:2]])[0]
    )
    idx = load(seed)
    mask_rng = torch.Generator().manual_seed(seed + 1024)
    if weight == 0:
        del net.aux
    opt = torch.optim.AdamW(
        net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, cfg["epochs"] * cfg["steps"]
    )
    best = float("inf")
    log = []
    start = time.perf_counter()
    base = "runs/revised_" + name + str(seed)
    resume = Path(base + ".resume.pt")
    elapsed = 0.0
    if resume.exists():
        state = torch.load(resume, weights_only=True, map_location="cpu")
        assert state["source"] == sha(__file__)
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        mask_rng.set_state(state["rng"])
        log = state["log"]
        best, selected = state["best"], state["selected"]
        elapsed = state["elapsed"]
    for epoch, steps in enumerate(idx[:epochs], 1):
        if epoch <= len(log):
            continue
        net.train()
        for ids in steps:
            x, z, y = [a[ids] for a in train[:3]]
            opt.zero_grad(set_to_none=True)
            if name.startswith("masked_"):
                mask = torch.rand(z.shape, generator=mask_rng) >= 0.5
                z = z * mask * 2
            pred, h = net(x, z)
            coord = F.mse_loss(pred, y)
            aux = F.mse_loss(net.aux(h), target[ids]) if weight else 0.0
            loss = coord + weight * aux
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), cfg["clip"])
            opt.step()
            sched.step()
        score = float(bypath(rms(predict(net, val), val[2]), counts).mean())
        with torch.no_grad():
            diag = idx[0, 0]
            _, h = net(train[0][diag], train[1][diag])
            j = float(F.mse_loss(net.aux(h), target[diag])) if weight else None
        log.append(dict(epoch=epoch, validation=score, J=j))
        if score < best:
            best, selected = score, epoch
            if keep:
                checkpoint(net, base + ".best.pt")
        tmp = resume.with_suffix(".tmp")
        torch.save(
            dict(
                net=net.state_dict(),
                opt=opt.state_dict(),
                sched=sched.state_dict(),
                rng=mask_rng.get_state(),
                log=log,
                best=best,
                selected=selected,
                source=sha(__file__),
                elapsed=elapsed + time.perf_counter() - start,
            ),
            tmp,
        )
        tmp.replace(resume)
        print(name, seed, epoch, score, j, flush=True)
    if keep:
        checkpoint(net, base + ".final.pt")
    resume.unlink()
    return dict(
        name=name,
        seed=seed,
        selected=selected,
        validation=best,
        epochs=log,
        seconds=elapsed + time.perf_counter() - start,
        parameters=sum(v.numel() for v in net.parameters()),
    )


def development():
    check_lock()
    data, n, stats = dataset("train")
    val, vc, _ = dataset("val", stats)
    return data, val, vc


if __name__ == "__main__":
    data, val, vc = development()
    for name in variants:
        if sys.argv[1:] == ["unmasked"] and name.startswith("masked_"):
            continue
        if sys.argv[1:] == ["masked"] and not name.startswith("masked_"):
            continue
        for seed in seeds:
            path = root / f"pilot_{name}{seed}.json"
            if not path.exists():
                masked = name.startswith(("masked_", "linear_"))
                save(
                    path,
                    run(name, seed, data, val, vc, 20 if masked else 6, keep=masked),
                )
