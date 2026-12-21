"""Check coefficient stability and sensitivity to dropping each prediction fold."""

from stacking_fit import (
    root,
    read,
    save,
    sha,
    np,
    arms,
    load,
    observed,
    state,
    gates,
    basis,
    domains,
    loss,
    apply,
)


def check():
    tr = load([f"fold{i}" for i in range(5)])
    va = load(["validation"])
    x = observed(tr)
    h = observed(va)
    sizes = [len(read(root / f"fold{i}.json")["held"]) * 32 for i in range(5)]
    fold = np.repeat(np.arange(5), sizes)
    models = read(root / "model.json")
    checks = {}
    full = apply(va, h, models)
    for k in arms:
        m = models[k]
        value, kind, gate, reg = m["choice"]
        assert kind != "identity"
        Z = basis(tr, x, k, kind)
        V = basis(va, h, k, kind)
        y = tr["truth"] - tr[k]
        sw = 1 / np.sqrt(np.square(y).sum(-1).mean(-1))
        g = gates(state(x), m["mu"], m["sd"], gate)
        q = gates(state(h), m["mu"], m["sd"], gate)
        oof = tr[k].copy()
        withheld = np.broadcast_to(va[k], (5, *va[k].shape)).copy()
        for j, mask in enumerate(domains):
            a = Z[:, mask].reshape(len(x), -1, Z.shape[-1])
            b = y[:, mask].reshape(len(x), -1)
            G = (a.transpose(0, 2, 1) @ a) * sw[:, None, None]
            B = np.einsum("nki,nk->ni", a, b) * sw[:, None]
            mats = []
            rhs = []
            for i in range(5):
                use = fold == i
                f = g[use]
                mats.append(
                    np.einsum("nij,nb,nc->bicj", G[use], f, f, optimize=True).reshape(
                        f.shape[1] * Z.shape[-1], -1
                    )
                )
                rhs.append((f.T @ B[use]).flatten())
            for i in range(6):
                M = sum(t for r, t in enumerate(mats) if r != i)
                R = sum(t for r, t in enumerate(rhs) if r != i)
                W = np.linalg.solve(
                    M + np.diag(np.maximum(1e-10, M.diagonal()) * reg), R
                ).reshape(g.shape[1], -1)
                if i == 5:
                    np.testing.assert_allclose(W, m["W"][j], rtol=1e-6, atol=1e-7)
                    continue
                idx = np.flatnonzero(fold == i)
                local = oof[idx]
                local[:, mask] += np.einsum("nrci,ni->nrc", Z[idx][:, mask], g[idx] @ W)
                oof[idx] = local
                withheld[i][:, mask] += np.einsum("nrci,ni->nrc", V[:, mask], q @ W)
        checks[k] = dict(
            validation=loss(full[k], va["truth"]).tolist(),
            unadjusted=loss(va[k], va["truth"]).tolist(),
            leave_fold_out=loss(oof, tr["truth"]).tolist(),
            validation_without_fold=[
                float(loss(v, va["truth"]).mean()) for v in withheld
            ],
        )
        assert abs(np.mean(checks[k]["validation"]) - value) < 1e-10
        print(
            k,
            "validation range",
            min(checks[k]["validation_without_fold"]),
            max(checks[k]["validation_without_fold"]),
            "training diagnostic",
            np.mean(checks[k]["leave_fold_out"]),
            flush=True,
        )
        del Z, V
    save(
        root / "stability.json",
        dict(source=sha(__file__), model=sha(root / "model.json"), scores=checks),
    )


if __name__ == "__main__":
    check()
