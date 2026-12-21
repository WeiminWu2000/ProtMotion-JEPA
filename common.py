import json, hashlib
from pathlib import Path
import numpy as np

r = np.arange(1, 215)
nmp = (r >= 30) & (r <= 59)
lid = (r >= 122) & (r <= 159)
core = ~(nmp | lid)
domains = [core, nmp, lid]
weight = "be4ba36edec22a9bfaa4946ff6b2815f1f19d8a3d7e0eada8b796d5a0eae9fd4"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def save(p, d):
    tmp = Path(str(p) + ".tmp")
    tmp.write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    tmp.replace(p)


def read(p):
    return json.loads(Path(p).read_text())


def origins(T):
    return np.unique(
        np.rint(np.linspace(7, T - 11, min(32, max(T - 17, 0)))).astype(int)
    )


def history(ts):
    return np.asarray(ts)[:, None] + np.arange(-7, 1)


def frames(ts, train):
    h = history(ts).ravel()
    return np.unique(np.r_[h, np.asarray(ts) + 10] if train else h)


def align(x, ca, ref):
    a = x[ca[core]].astype(float)
    b = ref[core].astype(float)
    u, _, v = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0)))
    u[:, -1] *= np.sign(np.linalg.det(u @ v))
    rot = u @ v
    assert abs(np.linalg.det(rot) - 1) < 1e-8
    return ((x - a.mean(0)) @ rot + b.mean(0)).astype("f")
