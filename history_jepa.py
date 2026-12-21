"""Eight-frame reduced-rank regression on frozen ESM-IF1 targets."""

from common import save
from motion import data_for, features, torch, rms, bypath, check_lock
from adaptive import prepare, trunk


def centered(a, b):
    return a - a.mean(0), b - a.mean(0)


def shared(tr, va):
    x, v, g, k, r, base = prepare(tr, va)
    z, h = features(tr, va, "coords")

    def design(x, g, z):
        return torch.cat((trunk(x, g, "dual"), 3 * z.flatten(1)), 1)

    a, b = centered(design(x, g, z), design(v, k, h))
    M = a.T @ a
    M.diagonal().add_(3000.0)
    L = torch.linalg.cholesky(M)
    coef = torch.cholesky_solve(a.T @ r, L)
    return a, b, L, r - a @ coef, base + b @ coef


def histories(tr, va, mode):
    def pool(data):
        z = data[1].flatten(2).double()
        if mode == "avg":
            return z.mean(1)
        if mode == "trend":
            return z.mean(1) + (z[:, -1] - z[:, :3].mean(1)) * 0.25
        if mode == "dual":
            return torch.cat([z.mean(1), 0.5 * (z[:, -1] - z.mean(1))], 1)
        if mode == "motion":
            return z[:, -1] - z.mean(1)
        raise ValueError(mode)

    return centered(pool(tr), pool(va))


def embed(pair, target, ridge, rank):
    X, V = pair
    Y = target.double().flatten(1)
    Y = Y - Y.mean(0)
    M = X.T @ X
    M.diagonal().add_(ridge * len(X))
    L = torch.linalg.cholesky(M)
    C = torch.linalg.solve_triangular(L, X.T @ Y, upper=False)
    U = torch.linalg.eigh(C.T @ C).eigenvectors.flip(1)[:, :rank]
    E = torch.linalg.solve_triangular(L.T, C @ U, upper=True)
    a, b = X @ E, V @ E
    scale = a.std(0)
    return a / scale, b / scale


def adjust(state, z, v, scales):
    a, b, L, r, base = state
    G = a.T @ z
    D = torch.cholesky_solve(G, L)
    mat = z.T @ z - G.T @ D
    delta = v - b @ D
    rhs = z.T @ r
    for scale in scales:
        normal = mat + torch.eye(len(mat), dtype=a.dtype) * (3000 / scale**2)
        yield scale, base + delta @ torch.linalg.solve(normal, rhs)


def fit(tr, va, n, chosen=None, extend=False):
    state = shared(tr, va)
    preds = {"coords": state[-1]}

    def loss(pred):
        return float(bypath(rms(pred.view(-1, 214, 3), va[2]), n).mean())

    log = {}
    for variant, target in [("control", tr[1][:, -1]), ("future", tr[3])]:
        trials = []
        best = float("inf")
        if chosen:
            mode0, ridge0, rank0, scale0 = chosen[variant]
        for mode in [mode0] if chosen else ["avg", "trend", "dual"]:
            pair = histories(tr, va, mode)
            for ridge in (
                [ridge0]
                if chosen
                else ([0.03, 0.3, 1.0, 10.0, 100.0] if extend else [1.0, 10.0, 100.0])
            ):
                ranks = [rank0] if chosen else [2, 4, 8, 16, 32, 64, 128]
                if extend and not chosen:
                    ranks = [8, 16, 32, 64, 128, 256] if ridge <= 1 else [256]
                z, v = embed(pair, target, ridge, max(ranks))
                for rank in ranks:
                    for scale, pred in adjust(
                        state,
                        z[:, :rank],
                        v[:, :rank],
                        [scale0]
                        if chosen
                        else (
                            [0.15, 0.3, 0.6, 1.0, 1.5]
                            if extend
                            else [0.1, 0.3, 1.0, 3.0, 10.0]
                        ),
                    ):
                        value = 0 if chosen else loss(pred)
                        trials.append([value, mode, ridge, rank, scale])
                        if value < best:
                            preds[variant] = pred
                            best = value
                if not chosen:
                    print(variant, mode, ridge, min(trials), flush=True)
        log[variant] = trials
    if extend or chosen:
        trials = []
        best = float("inf")
        for mode in [chosen["direct"][0]] if chosen else ["avg", "trend", "dual"]:
            z, v = histories(tr, va, mode)
            for scale, pred in adjust(
                state,
                z,
                v,
                [chosen["direct"][1]]
                if chosen
                else [0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0],
            ):
                value = 0 if chosen else loss(pred)
                trials.append([value, mode, scale])
                if value < best:
                    best = value
                    preds["direct"] = pred
            if not chosen:
                print("direct", mode, min(trials), flush=True)
        log["direct"] = trials
    return preds, log


if __name__ == "__main__":
    check_lock()
    tr, va, n, _ = data_for()
    from common import read, Path

    if not Path("history/development.json").exists():
        _, first = fit(tr, va, n)
        save(
            "history/development.json",
            dict(
                trials=first, selected={k: min(rows)[1:] for k, rows in first.items()}
            ),
        )
    p, log = fit(tr, va, n, extend=True)
    for k, rows in read("history/development.json")["trials"].items():
        log[k].extend(rows)
    save(
        "history/validation.json",
        dict(trials=log, selected={k: min(rows)[1:] for k, rows in log.items()}),
    )
