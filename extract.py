from common import *
import torch, esm, time, os, importlib.metadata as md
from esm.inverse_folding.util import CoordBatchConverter, get_encoder_output

torch.cuda.set_per_process_memory_fraction(
    min(1, 16 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
)
assert (
    Path(esm.__file__).resolve()
    == Path(md.distribution("fair-esm").locate_file("esm/__init__.py")).resolve()
)
assert sha("raw/model.pt") == weight
os.environ["TORCH_HOME"] = str(Path("raw").resolve())
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
model, alphabet = esm.pretrained.esm_if1_gvp4_t16_142M_UR50()
assert sum(p.numel() for p in model.parameters()) == 141662150
model.requires_grad_(False).eval().cuda()
convert = CoordBatchConverter(alphabet)
m = read("manifest.json")
pool = torch.tensor(
    np.stack([mask / mask.sum() for mask in domains]),
    device="cuda",
    dtype=torch.float32,
)


@torch.no_grad()
def batch(xs):
    coords, conf, _, _, pad = convert([(x, None, None) for x in xs], device="cuda")
    return model.encoder(coords, pad, conf, return_all_hiddens=False)["encoder_out"][0][
        1:-1
    ].transpose(0, 1)


start = time.time()
total = sum(
    len(frames(p["origins"], k in m["split"]["train"])) for k, p in m["paths"].items()
)
for number, k in enumerate(sum(m["split"].values(), [])):
    if number and os.getenv("SMOKE") == "1":
        break
    p = m["paths"][k]
    ids = frames(p["origins"], k in m["split"]["train"])
    out = Path("cache/" + k + ".npz")
    if out.exists():
        with np.load(out) as a:
            assert (
                a["alignment"] == p["aligned"]
                and a["checkpoint"] == weight
                and np.array_equal(a["frame"], ids)
                and np.isfinite(a["z"]).all()
            )
        continue
    src = out.with_suffix(".npy")
    assert sha(src) == p["aligned"]
    x = np.load(src)[ids]
    if number == 0:
        with torch.no_grad():
            official = torch.stack(
                [get_encoder_output(model, alphabet, a) for a in x[:3]]
            )
            batched = batch(x[:16])[:3]
            err = float((official - batched).abs().max())
            print(
                "max difference",
                err,
                "rms",
                float((official - batched).square().mean().sqrt()),
            )
            torch.testing.assert_close(official, batched, atol=0.002, rtol=0.001)
            assert len(x) >= 64
            torch.cuda.synchronize()
            tic = time.perf_counter()
    z = []
    for a in range(0, len(x), 16):
        z.append((pool @ batch(x[a : a + 16])).cpu().numpy())
        if number == 0 and a == 48:
            sec = time.perf_counter() - tic
            profile = dict(
                seconds64=sec,
                frames=total,
                projected_seconds=sec * total / 64,
                max_abs_diff=err,
                gpu=torch.cuda.get_device_name(),
                peak_bytes=torch.cuda.max_memory_allocated(),
                batch=16,
            )
            print(profile)
            save("profile.json", profile)
    z = np.concatenate(z)
    assert (
        z.shape == (len(ids), 3, 512)
        and z.dtype == np.float32
        and np.isfinite(z).all()
        and z.std(0).mean() > 0.00001
    )
    with out.with_suffix(".tmp").open("wb") as f:
        np.savez(f, path=k, frame=ids, alignment=p["aligned"], checkpoint=weight, z=z)
    out.with_suffix(".tmp").replace(out)
    print(number + 1, k, len(ids), z.std(0).mean(), round(time.time() - start, 2))
