"""Evaluate predictive codes on top of a shared direct ESM ridge model."""

from history_jepa import shared, histories, embed, adjust
from common import read, save
from motion import torch, check_lock, data_for, bypath, rms
from adaptive import prepare


def stack(tr, va, n, choices, selection=None, verify=False):
    a, b, _, _, initial = shared(tr, va)
    *_, r, base = prepare(tr, va)
    raw, other = histories(tr, va, choices["direct"][0])
    weight = choices["direct"][1]
    a = torch.cat([a, weight * raw], 1)
    b = torch.cat([b, weight * other], 1)
    M = a.T @ a
    M.diagonal().add_(3000.0)
    L = torch.linalg.cholesky(M)
    W = torch.cholesky_solve(a.T @ r, L)
    state = a, b, L, r - a @ W, base + b @ W
    preds = {"coords": initial, "direct": state[-1]}
    logs = {}
    for variant in (
        ["control", "future", "matched"] if selection else ["control", "future"]
    ):
        target = tr[3] if variant == "future" else tr[1][:, -1]
        trials = []
        best = float("inf")
        if selection:
            mode0, ridge0, rank0, weight0 = selection[
                "future" if variant == "matched" else variant
            ]
        for mode in [mode0] if selection else ["avg", "trend", "dual"]:
            pair = histories(tr, va, mode)
            for ridge in [ridge0] if selection else [0.03, 0.3, 1.0, 10.0]:
                ranks = [rank0] if selection else [4, 8, 16, 32, 64, 128, 256]
                z, v = embed(pair, target, ridge, max(ranks))
                for rank in ranks:
                    for scale, pred in adjust(
                        state,
                        z[:, :rank],
                        v[:, :rank],
                        [weight0] if selection else [0.1, 0.3, 0.6, 1.0, 1.5, 3.0],
                    ):
                        value = (
                            0.0
                            if selection
                            else float(
                                bypath(rms(pred.view(-1, 214, 3), va[2]), n).mean()
                            )
                        )
                        trials.append([value, mode, ridge, rank, scale])
                        if value < best:
                            best = value
                            preds[variant] = pred
                        if verify:
                            A = torch.cat([a, z[:, :rank] * scale], 1)
                            B = torch.cat([b, v[:, :rank] * scale], 1)
                            K = A @ A.T
                            K.diagonal().add_(3000.0)
                            ref = base + (B @ A.T) @ torch.cholesky_solve(
                                r, torch.linalg.cholesky(K)
                            )
                            torch.testing.assert_close(ref, pred, atol=1e-8, rtol=0)
            if not selection:
                print(variant, mode, min(trials), flush=True)
        logs[variant] = trials
    return preds, logs


if __name__ == "__main__":
    check_lock()
    choices = read("history/validation.json")["selected"]
    tr, va, n, _ = data_for()
    p, log = stack(tr, va, n, choices)
    print("direct", float(bypath(rms(p["direct"].view(-1, 214, 3), va[2]), n).mean()))
    save(
        "history/stack.json",
        dict(trials=log, selected={k: min(rows)[1:] for k, rows in log.items()}),
    )
