from fit import *
import inspect


def test():
    order = np.random.default_rng(42).permutation(sorted(paths)).tolist()
    assert order == split["train"] + split["val"] + split["test"]
    assert len(set(order)) == len(set(p["coordinates"] for p in paths.values())) == 200
    assert list(map(len, split.values())) == [160, 20, 20]
    assert manifest["units"] == "Angstrom" and manifest["segment"] == "4AKE"
    assert [sum(m) for m in domains] == [146, 30, 38]
    assert len(origins(17)) == 0 and origins(18).tolist() == [7]
    for k in order:
        p = paths[k]
        ts = np.asarray(p["origins"])
        assert ts[0] == 7 and ts[-1] == p["frames"] - 11 and len(set(ts)) == 32
        ix = history(ts)
        assert (ix >= 0).all() and (ix[:, -1] == ts).all() and (np.diff(ix) == 1).all()
        assert np.all(ts + 10 < p["frames"])
        assert set(frames(ts, False)) == set(ix.ravel())
        assert set(frames(ts, True)) == set(ix.ravel()) | set(ts + 10)
    k = order[0]
    x = np.load("cache/" + k + ".npy")
    ref = np.load("reference.npy")
    np.testing.assert_allclose(x[0, :, 1], ref, atol=1e-5)
    assert 3.7 < np.median(np.linalg.norm(np.diff(x[:, :, 1], axis=1), axis=2)) < 3.9
    ca = np.arange(214) * 3 + 1
    q = x[5].reshape(-1, 3)
    rotated = q @ np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]]) + np.array([10, 4, 6])
    np.testing.assert_allclose(align(q, ca, ref), align(rotated, ca, ref), atol=1e-5)
    t = paths[k]["origins"][4]
    altered = x.copy()
    altered[t + 1 :] = np.nan

    def past(a):
        return np.stack([align(v.reshape(-1, 3), ca, ref) for v in a[history([t])[0]]])

    assert np.array_equal(past(x), past(altered))
    data, n, stats = dataset("train", limit=1)
    xx, zz, y, f = data
    assert np.array_equal(y[4].cpu().numpy(), x[t + 10, :, 1])
    assert np.array_equal(xx[4].cpu().numpy(), x[t - 7 : t + 1, :, 1])
    z = np.load("cache/" + k + ".npz")
    values = z["z"].copy()
    values[z["frame"] > t] = np.nan
    zi = np.searchsorted(z["frame"], np.arange(t - 7, t + 1))
    assert np.array_equal((values[zi] - stats[0]) / stats[1], zz[4].cpu().numpy())
    assert list(inspect.signature(Forecast.forward).parameters) == ["self", "x", "z"]
    assert torch.allclose(
        rms(y, y + tensor([3.0, 4.0, 0.0])), tensor(np.full(n[0], 5, "f"))
    )
    assert bypath(tensor([0.0, 0.0, 3.0]), [2, 1]).mean() == 1.5
    assert torch.equal(
        predict(pair(42)[0], data), predict(pair(42)[0], (xx, zz, y * 0, f * 0))
    )
    assert np.array_equal(batches(17, [2, 3]), batches(17, [2, 3]))
    smoke(data)
    print(
        "Passed split, units, alignment, indexing, causality, RMSD, pairing, gradients, auxiliary deletion and tiny fit."
    )


if __name__ == "__main__":
    test()
