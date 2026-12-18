"""Offline checks for vfx_texturegen (no diffusion model needed).

Run with the ComfyUI venv:  venv\\Scripts\\python.exe custom_nodes\\vfx_texturegen\\tests\\test_texturegen.py
"""
import math
import os
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
COMFY = os.path.dirname(os.path.dirname(PACK))
sys.path.insert(0, COMFY)
sys.path.insert(0, os.path.dirname(PACK))

from vfx_texturegen import seamless as sl          # noqa: E402
from vfx_texturegen import pbr as pbrlib           # noqa: E402
from vfx_texturegen.io_utils import write_exr, write_png   # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name + ("  " + detail if detail else ""))


def stones(size=512, seed=1, tileable=True):
    """Procedural cobblestones; tileable=False adds a left-right gradient + edge mismatch."""
    g = torch.Generator().manual_seed(seed)
    n = 40
    pts = torch.rand(n, 2, generator=g) * size
    ys, xs = torch.meshgrid(torch.arange(size).float(), torch.arange(size).float(), indexing="ij")
    best = torch.full((size, size), 1e9)
    second = torch.full((size, size), 1e9)
    cid = torch.zeros((size, size), dtype=torch.long)
    for i, (py, px) in enumerate(pts):
        dy = (ys - py).abs()
        dx = (xs - px).abs()
        if tileable:
            dy = torch.minimum(dy, size - dy)
            dx = torch.minimum(dx, size - dx)
        d = torch.sqrt(dy ** 2 + dx ** 2)
        upd = d < best
        second = torch.where(upd, best, torch.minimum(second, d))
        cid = torch.where(upd, torch.full_like(cid, i), cid)
        best = torch.where(upd, d, best)
    edge = (second - best).clamp(0, 12) / 12           # 0 at mortar
    tint = torch.rand(n, 3, generator=g) * 0.25 + torch.tensor([0.45, 0.38, 0.3])
    col = tint[cid] * (0.35 + 0.65 * edge[..., None])
    noise = torch.rand(size, size, 1, generator=g) * 0.08
    img = (col + noise).clamp(0, 1)
    if not tileable:
        img = (img * (0.7 + 0.5 * xs / size)[..., None]).clamp(0, 1)
    return img


# 1 identity model through both wrapper modes returns the input exactly
x = torch.randn(1, 128, 24, 40)
ident = lambda inp, t, **c: inp
for mode in ("roll", "blend4"):
    w = sl.make_seamless_wrapper(mode, seed=3)
    out = w(ident, {"input": x, "timestep": torch.tensor([0.7]), "c": {}, "cond_or_uncond": [0]})
    check(f"wrapper {mode}: identity preserved", torch.allclose(out, x, atol=1e-5),
          f"max err {float((out - x).abs().max()):.2e}")

# 2 an edge-blind model (zero-padded blur) leaves a seam; blend4 removes it
blur = torch.nn.Conv2d(1, 1, 9, padding=4, bias=False)
blur.weight.data[:] = 1 / 81


def edgy(inp, t, **c):
    return blur(inp.reshape(-1, 1, *inp.shape[-2:])).reshape(inp.shape)


z = torch.rand(1, 1, 64, 64)
circ = torch.nn.Conv2d(1, 1, 9, padding=4, padding_mode="circular", bias=False)
circ.weight.data[:] = 1 / 81
with torch.no_grad():
    truth = circ(z)[0, 0]                     # what an edge-aware (wrapping) model gives
    plain = edgy(z, None)[0, 0]
    b4 = sl.make_seamless_wrapper("blend4")(edgy, {"input": z, "timestep": torch.tensor([0.5]), "c": {}})[0, 0]
e_plain = float((plain - truth).abs().max())
e_b4 = float((b4 - truth).abs().max())
check("blend4 turns an edge-blind model into a wrapping one", e_b4 < 1e-5 and e_plain > 0.1,
      f"max error vs circular truth: plain {e_plain:.3f}, blend4 {e_b4:.1e}")

# 3 seam metric + periodic_smooth on a non-tileable texture
tile = stones(tileable=True)
non = stones(tileable=False)
s_tile = sl.seam_score(tile)["worst"]
s_non = sl.seam_score(non)["worst"]
fixed = sl.periodic_smooth(non)
s_fix = sl.seam_score(fixed)["worst"]
P = pbrlib.Periodic(512, 512, "cpu")
detail_kept = float(torch.corrcoef(torch.stack([
    (non - P.blur(non, 8)).flatten(), (fixed - P.blur(fixed, 8)).flatten()]))[0, 1])
check("seam metric flags only the non-tileable texture", s_tile >= 1.0 and s_non < 1.0,
      f"wrap continuity percentile: tileable {s_tile}%, non-tileable {s_non}%")
check("periodic_smooth keeps the detail", detail_kept > 0.9,
      f"high-frequency detail correlation {detail_kept:.3f} (structure cut by the border stays cut: {s_fix}%)")

# 4 PBR maps from a seamless texture are seamless; ranges valid
maps = pbrlib.derive(tile)
# exact periodicity test: deriving from a wrap-shifted texture must give the
# wrap-shifted maps (true only if every filter wraps around the border)
shifted = pbrlib.derive(torch.roll(tile, (101, 233), (0, 1)))
eq = max(float((torch.roll(maps[k], (101, 233), (0, 1)) - shifted[k]).abs().max()) for k in maps)
check("all derived maps are exactly periodic (shift-equivariant)", eq < 1e-3, f"max diff {eq:.1e}")
nrm = maps["normal"] * 2 - 1
unit = float((nrm.norm(dim=-1) - 1).abs().max())
check("normal map is unit length, +Z up", unit < 1e-3 and float(nrm[..., 2].min()) > 0,
      f"|n|-1 max {unit:.1e}, min z {float(nrm[..., 2].min()):.2f}")
# mortar (low luminance) must be low in height, high-occlusion, rougher
mortar = (pbrlib.luminance(tile) < 0.2)
stone = (pbrlib.luminance(tile) > 0.4)
h = maps["height"][..., 0]
ao = maps["ao"][..., 0]
r = maps["roughness"][..., 0]
check("mortar is lower, more occluded, rougher than stone",
      h[mortar].mean() < h[stone].mean() and ao[mortar].mean() < ao[stone].mean() and r[mortar].mean() > r[stone].mean(),
      f"height {h[mortar].mean():.2f}/{h[stone].mean():.2f}, ao {ao[mortar].mean():.2f}/{ao[stone].mean():.2f}, "
      f"rough {r[mortar].mean():.2f}/{r[stone].mean():.2f}")
# normal points away from higher ground: on a ramp rising to +x, nx < 0
yy, xx = torch.meshgrid(torch.arange(256.), torch.arange(256.), indexing="ij")
blob = torch.exp(-((xx - 128) ** 2 + (yy - 128) ** 2) / (2 * 20 ** 2))
blob = (0.2 + 0.6 * blob)[..., None].expand(256, 256, 3).contiguous()
bn = pbrlib.derive(blob, delight=0)["normal"] * 2 - 1
nx_left = float(bn[120:136, 100:110, 0].mean())     # ground rises toward +x here
ny_top = float(bn[100:110, 120:136, 1].mean())      # ground rises toward image-down here
check("normal signs (OpenGL): left of a bump nx<0, above a bump ny>0", nx_left < 0 and ny_top > 0,
      f"nx {nx_left:.3f}, ny {ny_top:.3f}")
# de-lighting flattens an applied lighting gradient
lit = (tile * torch.linspace(0.5, 1.5, 512)[None, :, None]).clamp(0, 1)
d0 = pbrlib.derive(lit, delight=0.0)["base_color"]
d1 = pbrlib.derive(lit, delight=1.0)["base_color"]
def lr_ratio(a):
    L = pbrlib.luminance(a)
    return float(L[:, -128:].mean() / L[:, :128].mean())
check("delight removes a lighting gradient", abs(lr_ratio(d1) - 1) < abs(lr_ratio(d0) - 1) * 0.3,
      f"right/left luminance {lr_ratio(d0):.2f} -> {lr_ratio(d1):.2f}")

# 5 writers round-trip
tmp = tempfile.mkdtemp()
sys.path.insert(0, os.path.join(os.path.dirname(PACK), "vfx_lightrig"))
from exr import read_exr      # noqa: E402  (the lightrig pack's EXR reader)
disp = maps["displacement"][..., 0].numpy()
write_exr(os.path.join(tmp, "d.exr"), disp)
layers, _ = read_exr(os.path.join(tmp, "d.exr"))
got = list(layers.values())[0]
got = list(got.values())[0]
check("float EXR round-trip is bit exact", np.array_equal(got, disp), f"max err {np.abs(got - disp).max():.1e}")
from PIL import Image  # noqa: E402
write_png(os.path.join(tmp, "h16.png"), maps["height"][..., 0].numpy(), 16)
g16 = np.asarray(Image.open(os.path.join(tmp, "h16.png"))).astype(np.float64) / 65535
check("16-bit gray PNG round-trip", np.abs(g16 - maps["height"][..., 0].numpy()).max() < 1e-4,
      f"levels used {len(np.unique(g16))}")
write_png(os.path.join(tmp, "n16.png"), maps["normal"].numpy(), 16)
raw = open(os.path.join(tmp, "n16.png"), "rb").read()
import zlib, struct   # noqa: E401,E402
ihdr = struct.unpack(">IIBB", raw[16:26])
idat_len = struct.unpack(">I", raw[33:37])[0]
dec = zlib.decompress(raw[41:41 + idat_len])
arr = np.frombuffer(dec, np.uint8).reshape(512, 1 + 512 * 6)[:, 1:].copy().view(">u2").reshape(512, 512, 3)
check("16-bit RGB PNG header + data", ihdr == (512, 512, 16, 2) and
      np.abs(arr / 65535 - maps["normal"].numpy()).max() < 1e-4)

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
