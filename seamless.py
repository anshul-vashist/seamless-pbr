"""Seamless (tileable) generation and seam measurement.

Three independent pieces, each usable on its own:

1. ``make_seamless_wrapper`` - a ComfyUI model-function wrapper that makes a
   diffusion transformer (Flux, Flux.2, SD3, ...) produce a latent that wraps
   around.  A transformer has no padding to switch to "circular", so instead
   the latent is shifted (rolled) before every model call and shifted back
   afterwards.  The image border then sits somewhere different in the model's
   view every time, and the content across the wrap is denoised as ordinary
   interior content.

   * ``roll``   - one model call per step, random shift per step (no extra cost).
   * ``blend4`` - four calls per step with shifts (0,0) (0,W/2) (H/2,0) (H/2,W/2),
     blended with a window that is zero within 1/8 of each call's own border,
     so no pixel's prediction comes from a call that saw it near an edge.  4x the cost,
     seamless by construction.

2. ``decode_seamless`` - VAE decode of a wrap-padded latent, then crop.  The
   decoder's convolutions see real neighbouring content across the border
   instead of zeros, which is what otherwise leaves a thin seam even when the
   latent itself tiles.  Works for any VAE, no model surgery.

3. ``periodic_smooth`` - Moisan's periodic + smooth decomposition.  Removes
   the smooth component that makes opposite edges disagree, leaving a
   tileable image with the texture detail untouched.  A deterministic last
   resort for any image (photos, scans, other generators).

``seam_score`` measures the result: how continuous the wrap line is, ranked
against every interior line of the same image (correlation of neighbouring
rows / columns).  A broken seam is an outlier; a good one is not.
"""
import math
import random

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------- model
def _window(n, device, dtype):
    """Weight by distance to this call's own border: exactly 0 within n/8,
    smoothstep up to 1 at n/4.  With shifts 0 and n/2 every position is at
    least n/4 from the border in one of the two calls, so the weights never
    sum to zero and no prediction made near an edge is ever used."""
    i = torch.arange(n, device=device, dtype=dtype) + 0.5
    d = torch.minimum(i, n - i)
    m = n / 8.0
    t = ((d - m) / m).clamp(0, 1)
    return t * t * (3 - 2 * t)


def make_seamless_wrapper(mode="blend4", seed=0, axes="both", prev=None):
    """Return a ``model_function_wrapper`` (apply_model, args) -> output."""
    dims_y = axes in ("both", "y")
    dims_x = axes in ("both", "x")

    def call(apply_model, args, x):
        if prev is not None:   # chain with a wrapper that was already set
            a = dict(args)
            a["input"] = x
            return prev(apply_model, a)
        return apply_model(x, args["timestep"], **args["c"])

    def wrapper(apply_model, args):
        x = args["input"]
        H, W = x.shape[-2], x.shape[-1]
        if mode == "roll":
            t = float(args["timestep"].flatten()[0])
            rng = random.Random(hash((round(t, 5), seed)))
            dy = rng.randrange(H) if dims_y else 0
            dx = rng.randrange(W) if dims_x else 0
            out = call(apply_model, args, torch.roll(x, (dy, dx), (-2, -1)))
            return torch.roll(out, (-dy, -dx), (-2, -1))

        # blend4 (or blend2 when only one axis wraps)
        sy = (0, H // 2) if dims_y else (0,)
        sx = (0, W // 2) if dims_x else (0,)
        wy = _window(H, x.device, torch.float32) if dims_y else torch.ones(H, device=x.device)
        wx = _window(W, x.device, torch.float32) if dims_x else torch.ones(W, device=x.device)
        w_model = wy[:, None] * wx[None, :]
        acc = None
        wsum = None
        for dy in sy:
            for dx in sx:
                out = call(apply_model, args, torch.roll(x, (dy, dx), (-2, -1)))
                out = torch.roll(out, (-dy, -dx), (-2, -1)).float()
                w = torch.roll(w_model, (-dy, -dx), (0, 1))
                acc = out * w if acc is None else acc + out * w
                wsum = w if wsum is None else wsum + w
        return (acc / wsum).to(x.dtype)

    return wrapper


# ----------------------------------------------------------------------- vae
def decode_seamless(vae, samples, pad=4, axes="both"):
    """Decode a latent with circular context; returns B,H,W,C like VAE.decode."""
    py = pad if axes in ("both", "y") else 0
    px = pad if axes in ("both", "x") else 0
    if samples.ndim != 4 or (py == 0 and px == 0):
        return vae.decode(samples)
    padded = F.pad(samples, (px, px, py, py), mode="circular")
    img = vae.decode(padded)
    sy = img.shape[1] // padded.shape[-2]
    sx = img.shape[2] // padded.shape[-1]
    return img[:, py * sy: img.shape[1] - py * sy, px * sx: img.shape[2] - px * sx, :]


# --------------------------------------------------------------- post fixes
def periodic_smooth(img):
    """Moisan periodic component of an image. img: H,W,C float tensor."""
    u = img.permute(2, 0, 1).double()           # C,H,W
    C, H, W = u.shape
    v = torch.zeros_like(u)
    v[:, 0, :] += u[:, -1, :] - u[:, 0, :]
    v[:, -1, :] += u[:, 0, :] - u[:, -1, :]
    v[:, :, 0] += u[:, :, -1] - u[:, :, 0]
    v[:, :, -1] += u[:, :, 0] - u[:, :, -1]
    q = torch.arange(H, dtype=torch.float64, device=u.device)[:, None]
    r = torch.arange(W, dtype=torch.float64, device=u.device)[None, :]
    den = 2 * torch.cos(2 * math.pi * q / H) + 2 * torch.cos(2 * math.pi * r / W) - 4
    den[0, 0] = 1.0
    s_hat = torch.fft.fft2(v) / den
    s_hat[:, 0, 0] = 0
    s = torch.fft.ifft2(s_hat).real
    return (u - s).permute(1, 2, 0).to(img.dtype)


def offset_half(img):
    """Shift by half the size so the wrap seam lands in the middle (inspection)."""
    H, W = img.shape[0], img.shape[1]
    return torch.roll(img, (H // 2, W // 2), (0, 1))


# ------------------------------------------------------------------ metrics
def _line_corr(L):
    """Pearson correlation of every row with the next one (last with first)."""
    a = L - L.mean(1, keepdim=True)
    b = torch.roll(a, -1, 0)
    return (a * b).sum(1) / torch.sqrt((a * a).sum(1) * (b * b).sum(1) + 1e-12)


def seam_score(img):
    """Seam visibility of an H,W,C image, per axis.

    Neighbouring rows of a real image are strongly correlated; across a broken
    seam they are not, even when their brightness statistics match.  So the
    correlation of the wrap line pair (last row with first row) is ranked
    against every interior line pair of the same image:

      percentile = % of interior line pairs that are LESS continuous than the wrap.
      < 1 %  -> the wrap is an outlier: a visible seam.
      >= 1 % -> the wrap is as continuous as the image's own structure.

    Returns {"x": {...}, "y": {...}, "worst": min percentile, "seam_visible": bool}.
    """
    x = img.float()[..., :3]
    L = (x * torch.tensor([0.2126, 0.7152, 0.0722], device=x.device)).sum(-1)
    out = {}
    for name, M in (("y", L), ("x", L.T)):
        c = _line_corr(M)
        inner, wrap = c[:-1], c[-1]
        out[name] = {"wrap_corr": round(float(wrap), 3),
                     "typical_corr": round(float(inner.median()), 3),
                     "percentile": round(float((inner < wrap).float().mean() * 100), 1)}
    out["worst"] = min(out["x"]["percentile"], out["y"]["percentile"])
    out["seam_visible"] = out["worst"] < 1.0
    return out


def tile_preview(img, n=2):
    return img.repeat(n, n, 1)
