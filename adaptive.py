"""Residual regression after a conformation-dependent temporal filter."""

from motion import (
    center,
    features,
    gate,
    spectrum,
    prior_fit,
    prior_apply,
    data_for,
    torch,
    bypath,
    rms,
    save,
    check_lock,
)


def prepare(tr, va):
    x, y, v, mu, bias = center(tr, va)
    z, h = features(tr, va, "coords")
    a, b, c, U, bounds = spectrum(x, y, v, "position")
    g, k = gate(z, "multi"), gate(h, "multi")
    w = prior_fit(a, b, g, bounds)
    residual = y - prior_apply(a, g, bounds, w) @ U.T
    base = bias + prior_apply(c, k, bounds, w) @ U.T
    return x, v, g, k, residual, base


def trunk(x, g, style):
    avg = x.mean(1)
    if style == "recent":
        avg = (avg + x[:, -1]) / 2
    if style == "dual":
        avg = torch.cat([avg, x[:, -1] - avg], 1)
    return torch.cat([avg, 10 * g[:, 1:10]], 1)


def extra(z, kind):
    if kind == "history":
        return z.flatten(1)
    if kind == "mean":
        return z.mean(1)
    return torch.cat([z.mean(1), gate(z, "multi")[:, 1:10] * 2], 1)


def grid():
    check_lock()
    tr, va, n, _ = data_for()
    x, v, g, k, r, base = prepare(tr, va)
    codes = {m: features(tr, va, m) for m in ["coords", "control", "future"]}
    out = []
    for style in ["mean", "recent", "dual"]:
        X, H = trunk(x, g, style), trunk(v, k, style)
        H = H - X.mean(0)
        X = X - X.mean(0)
        s, u = torch.linalg.eigh(X.T @ X)
        P, Q = X @ u, H @ u
        A = P.T @ r
        for alpha in [10, 30, 100, 300, 1000, 3000, 10000]:
            D = 1 / (s[:, None] + alpha)
            offset = base + Q @ (D * A)

            def record(pred, mode, kind, scale):
                score = float(bypath(rms(pred.view(-1, 214, 3), va[2]), n).mean())
                out.append([score, mode, style, alpha, kind, scale])

            record(offset, "plain", "none", 0)
            for mode, (z, h) in codes.items():
                for kind in ["history", "mean", "nonlinear"]:
                    Z, V = extra(z, kind), extra(h, kind)
                    V = V - Z.mean(0)
                    Z = Z - Z.mean(0)
                    G = P.T @ Z
                    normal = Z.T @ Z - G.T @ (D * G)
                    rhs = Z.T @ r - G.T @ (D * A)
                    adj = V - Q @ (D * G)
                    for scale in [0.03, 0.1, 0.3, 1.0, 3.0]:
                        B = torch.linalg.solve(
                            normal
                            + torch.eye(len(normal), dtype=X.dtype) * alpha / scale**2,
                            rhs,
                        )
                        record(offset + adj @ B, mode, kind, scale)
        for mode in ["plain", *codes]:
            print(
                min(row for row in out if row[1] == mode and row[2] == style),
                flush=True,
            )
        save("advance/grid.json", out)


if __name__ == "__main__":
    grid()
