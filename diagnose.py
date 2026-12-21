from fit import *

check_lock()
train, counts, stats = dataset("train")
val, n, _ = dataset("val", stats)
out = {}
for seed in cfg["seeds"]:
    for stage in ["best", "final"]:
        net = Forecast(True)
        net.load_state_dict(
            torch.load(
                f"runs/C{seed}.{stage}.pt", map_location="cpu", weights_only=True
            )
        )
        params = [
            p
            for k, p in net.named_parameters()
            if k.startswith(("embed", "coord", "gru", "norm"))
        ]
        rows = []
        for ix in np.load(f"runs/batches{seed}.npy")[0, :16]:
            x, z, y, f = [a[ix] for a in train]
            pred, h = net(x, z)
            g, j = [
                torch.cat(
                    [
                        v.flatten()
                        for v in torch.autograd.grad(loss, params, retain_graph=True)
                    ]
                )
                for loss in [F.mse_loss(pred, y), 0.2 * net.latent(h, z, f)]
            ]
            rows.append(
                [float(j.norm() / g.norm()), float(F.cosine_similarity(g, j, dim=0))]
            )
        with torch.no_grad():
            tr = float(bypath(rms(predict(net, train), train[2]), counts).mean())
            va = float(bypath(rms(predict(net, val), val[2]), n).mean())
        ratio, cos = np.mean(rows, axis=0)
        out[f"C{seed}.{stage}"] = dict(
            train=tr,
            val=va,
            weighted_gradient_ratio=ratio,
            cosine=cos,
            negative=int((np.array(rows)[:, 1] < 0).sum()),
        )
        print(seed, stage, out[f"C{seed}.{stage}"], flush=True)
x, z, y, f = train
for name, a in [("future", f), ("residual", f - z[:, -1]), ("motion", y - x[:, -1])]:
    a = a.flatten(1).double()
    a -= a.mean(0)
    eig = torch.linalg.eigvalsh(a.T @ a).flip(0)
    out[name] = {str(k): float(eig[:k].sum() / eig.sum()) for k in [1, 4, 16, 64]}
    print(name, out[name])
for name, d in [("train", train), ("validation", val)]:
    x, z, y, _ = d
    out[name + "_persistence"] = {
        str(k): float(rms(x[:, -k:].mean(1), y).mean()) for k in [1, 2, 4, 8]
    }
save("revision/diagnostics.json", out)
