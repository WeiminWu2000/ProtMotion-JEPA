"""Fit a shared bottleneck to the coordinate and frozen-embedding objectives."""

from innovation import latent, shared, histories, torch
from common import read, save
from motion import data_for, rms, bypath, check_lock


def joint(S, coord, aux, ridge, weight, rank):
    reg = S.clone()
    reg.diagonal().add_(ridge)
    L = torch.linalg.cholesky(reg)

    def gram(C):
        Z = torch.linalg.solve_triangular(L, C, upper=False)
        return (Z @ Z.T) / Z.square().sum()

    M = gram(coord) + weight * gram(aux)
    top = torch.linalg.eigh(M).eigenvectors.flip(1)[:, :rank]
    return torch.linalg.solve_triangular(L.T, top, upper=True)


def search():
    check_lock()
    tr, va, n, _ = data_for()
    state = shared(tr, va)
    targets = {
        "future": tr[3].flatten(1).double(),
        "control": tr[1][:, -1].flatten(1).double(),
        "supervised": tr[2].flatten(1).double(),
    }
    log = {"supervised": [], "control": [], "future": []}
    mode, alpha, _, _ = read("innovation/wide.json")["selected"]["supervised"]
    z, v = histories(tr, va, mode)
    S, C, V, B = latent(state, z, v, targets)
    for key in log:
        for weight in (
            [0.0] if key == "supervised" else [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
        ):
            E = joint(S, C["supervised"], C[key], len(z) * alpha, weight, 640)
            H = V @ E
            R = E.T @ B
            gram = E.T @ S @ E
            reg = len(z) * (E.T @ E)
            for rank in [32, 64, 128, 192, 256, 384, 512, 640]:
                for penalty in [0.3, 0.6, 1.0, 1.5, 2.0, 3.0]:
                    W = torch.linalg.solve(
                        (gram + penalty * reg)[:rank, :rank], R[:rank]
                    )
                    pred = state[-1] + H[:, :rank] @ W
                    val = float(bypath(rms(pred.view(-1, 214, 3), va[2]), n).mean())
                    log[key].append([val, mode, alpha, rank, penalty, weight])
            print(key, weight, min(log[key]), flush=True)
    save(
        "innovation/joint.json",
        dict(trials=log, selected={k: min(v)[1:] for k, v in log.items()}),
    )


if __name__ == "__main__":
    search()
