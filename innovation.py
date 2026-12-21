"""Predict the part of the frozen representation left unexplained by coordinate history."""

from common import save
from fit import torch, rms, bypath, check_lock
from motion import data_for
from history_jepa import shared, histories


def residualize(state, z, v):
    a, b, L, r, base = state
    C = torch.cholesky_solve(a.T @ z, L)
    return z - a @ C, v - b @ C


def latent(state, z, v, targets):
    X, V = residualize(state, z, v)
    S = z.T @ X
    cross = {k: X.T @ (y - y.mean(0)) for k, y in targets.items()}
    return S, cross, V, z.T @ state[3]


def projection(S, cross, ridge, rank):
    reg = S.clone()
    reg.diagonal().add_(ridge)
    L = torch.linalg.cholesky(reg)
    C = torch.linalg.solve_triangular(L, cross, upper=False)
    U = torch.linalg.eigh(C.T @ C).eigenvectors.flip(1)[:, :rank]
    E = torch.linalg.solve_triangular(L.T, C @ U, upper=True)
    return E


def grid(tr, va, n, wide=False):
    state = shared(tr, va)
    targets = {
        "control": tr[1][:, -1].flatten(1).double(),
        "future": tr[3].flatten(1).double(),
    }
    if wide:
        targets["supervised"] = tr[2].flatten(1).double()
    trials = {key: [] for key in [*targets, "direct"]}

    def loss(pred):
        return float(bypath(rms(pred.reshape(-1, 214, 3), va[2]), n).mean())

    for mode in ["trend", "avg"] if wide else ["avg", "trend", "dual"]:
        z, v = histories(tr, va, mode)
        S, cross, V, B = latent(state, z, v, targets)
        for strength in [0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]:
            reg = S.clone()
            reg.diagonal().add_(len(z) * strength)
            direct = state[-1] + V @ torch.cholesky_solve(B, torch.linalg.cholesky(reg))
            trials["direct"].append([loss(direct), mode, strength])
        print("direct", mode, min(trials["direct"]), flush=True)
        for key, C in cross.items():
            for strength in (
                [0.0003, 0.003, 0.03, 0.3] if wide else [0.03, 0.3, 3.0, 30.0]
            ):
                E = projection(S, C, len(z) * strength, 896 if wide else 384)
                M = E.T @ S @ E
                penalty_matrix = len(z) * (E.T @ E)
                R = E.T @ B
                H = V @ E
                for rank in (
                    [64, 128, 256, 384, 512, 640, 768, 896]
                    if wide
                    else [16, 32, 64, 128, 256, 384]
                ):
                    if rank > E.shape[1]:
                        continue
                    for penalty in (
                        [0.1, 0.3, 0.6, 1.0, 2.0, 3.0, 6.0, 10.0]
                        if wide
                        else [0.3, 1.0, 3.0, 6.0, 10.0, 20.0, 40.0, 100.0]
                    ):
                        A = M[:rank, :rank].clone()
                        A.add_(penalty * penalty_matrix[:rank, :rank])
                        pred = state[-1] + H[:, :rank] @ torch.linalg.solve(A, R[:rank])
                        trials[key].append([loss(pred), mode, strength, rank, penalty])
            print(key, mode, min(trials[key]), flush=True)
    return trials


if __name__ == "__main__":
    check_lock()
    from common import Path

    tr, va, n, _ = data_for()
    for wide, name in [(False, "calibrated"), (True, "wide")]:
        dest = Path("innovation") / (name + ".json")
        if not dest.exists():
            log = grid(tr, va, n, wide)
            save(
                dest, dict(trials=log, selected={k: min(v)[1:] for k, v in log.items()})
            )
