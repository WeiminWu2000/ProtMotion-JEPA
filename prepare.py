from common import *
import MDAnalysis as mda, tarfile
from MDAnalysisData.adk_transitions import fetch_adk_transitions_DIMS, METADATA

data = fetch_adk_transitions_DIMS("raw")
root = Path("raw/adk_transitions_DIMS")
archive = root / "DIMS.tar.gz"
digest = sha(archive)
assert digest == METADATA["DIMS"]["ARCHIVE"]["tarfile"].checksum
with tarfile.open(archive) as tar:
    hashes = {
        str(Path(m.name)): hashlib.sha256(tar.extractfile(m).read()).hexdigest()
        for m in tar
        if m.isfile()
    }


def verify(p):
    k = str(Path(p).relative_to(root))
    assert sha(p) == hashes[k]
    return k


top = verify(data.topology)
u = mda.Universe(data.topology)
assert list(u.segments.segids) == ["4AKE"] and np.array_equal(u.residues.resids, r)
assert len(u.atoms) == 3341
names = u.residues.resnames.tolist()
idx = np.array(
    [
        [res.atoms.indices[res.atoms.names == a].item() for a in ("N", "CA", "C")]
        for res in u.residues
    ]
)
assert (np.diff(idx.ravel()) > 0).all()
i, j = u.bonds.indices.T
paths = {}
seen = set()
excluded = {}
for file in sorted(data.trajectories):
    k = verify(file)
    v = mda.Universe(data.topology, file)
    assert (
        v.trajectory.units["length"] == "Angstrom"
        and v.residues.resnames.tolist() == names
    )
    x = np.stack([s.positions.copy() for s in v.trajectory])
    h = hashlib.sha256(x.tobytes()).hexdigest()
    assert np.isfinite(x).all()
    longest = float(np.linalg.norm(x[:, i] - x[:, j], axis=-1).max())
    assert longest < 2.5, (k, longest)
    if len(x) < 18 or h in seen:
        excluded[k] = "short" if len(x) < 18 else "duplicate"
        continue
    seen.add(h)
    key = Path(k).stem
    paths[key] = dict(
        file=k,
        sha256=hashes[k],
        coordinates=h,
        frames=len(x),
        max_bond_A=longest,
        origins=origins(len(x)).tolist(),
    )
    np.save("cache/" + key + ".npy", x)
    v.trajectory.close()
order = np.random.default_rng(42).permutation(sorted(paths)).tolist()
n = len(order)
split = dict(
    train=order[: int(0.8 * n)],
    val=order[int(0.8 * n) : int(0.9 * n)],
    test=order[int(0.9 * n) :],
)
ref = np.load("cache/" + order[0] + ".npy")[0, idx[:, 1]]
np.save("reference.npy", ref)
for key in order:
    p = Path("cache/" + key + ".npy")
    x = np.load(p)
    bb = np.stack([align(frame, idx[:, 1], ref)[idx] for frame in x])
    np.save(p, bb)
    paths[key]["aligned"] = sha(p)
save(
    "manifest.json",
    dict(
        archive=digest,
        topology=hashes[top],
        segment="4AKE",
        residues=names,
        units="Angstrom",
        paths=paths,
        excluded=excluded,
        split=split,
        reference=sha("reference.npy"),
    ),
)
print(
    n,
    excluded,
    order[0],
    split["test"][0],
    sum(len(frames(paths[k]["origins"], k in split["train"])) for k in order),
)
