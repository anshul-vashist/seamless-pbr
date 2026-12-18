"""Derive a PBR map set from one colour texture.

Deterministic image processing in the spirit of bitmap-to-material tools: no
model, same input + settings = same maps, every slider has a physical meaning.
Every filter is periodic (FFT blurs, wrap-around neighbours), so a seamless
input gives seamless maps.

All maps are H,W,C float32 tensors in 0..1 except ``displacement`` (signed,
0 = mid level, units = fraction of ``height_depth``).
"""
import math

import torch

LUMA = torch.tensor([0.2126, 0.7152, 0.0722])


# ------------------------------------------------------------------ helpers
def srgb_to_linear(c):
    return torch.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = c.clamp(0, 1)
    return torch.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def luminance(rgb):
    return (rgb * LUMA.to(rgb.device, rgb.dtype)).sum(-1)


class Periodic:
    """FFT gaussian blur on a fixed H,W grid (wraps around the borders)."""

    def __init__(self, H, W, device):
        self.H, self.W = H, W
        fy = torch.fft.fftfreq(H, device=device)[:, None]
        fx = torch.fft.rfftfreq(W, device=device)[None, :]
        self.f2 = fy ** 2 + fx ** 2

    def blur(self, a, sigma):
        """a: H,W or H,W,C ; sigma in pixels."""
        if sigma <= 0:
            return a
        resp = torch.exp(-2 * math.pi ** 2 * sigma ** 2 * self.f2)
        if a.ndim == 3:
            A = torch.fft.rfft2(a.permute(2, 0, 1))
            return torch.fft.irfft2(A * resp, s=(self.H, self.W)).permute(1, 2, 0)
        return torch.fft.irfft2(torch.fft.rfft2(a) * resp, s=(self.H, self.W))


def qtl(a, q):
    """torch.quantile on a strided subsample (quantile refuses > 16M values)."""
    flat = a.flatten()
    if flat.numel() > 4_000_000:
        flat = flat[:: flat.numel() // 4_000_000 + 1]
    return torch.quantile(flat, q)


def normalize01(a, lo_pct=0.5, hi_pct=99.5):
    lo = qtl(a, lo_pct / 100)
    hi = qtl(a, hi_pct / 100)
    return ((a - lo) / (hi - lo + 1e-8)).clamp(0, 1)


def gray3(a):
    return a[..., None].expand(*a.shape, 3).contiguous()


# --------------------------------------------------------------------- core
def derive(img_srgb,
           delight=0.8, light_radius=0.08,
           height_fine=0.3, height_medium=0.5, height_large=0.2, height_invert=False,
           height_blur=0.5,
           normal_strength=2.0, normal_format="OpenGL",
           bump_radius=2.0,
           ao_strength=1.0, ao_radius=0.02,
           roughness_base=0.6, roughness_contrast=0.5, roughness_invert=False,
           roughness_cavity=0.2,
           specular_level=0.5, specular_cavity=0.6,
           metallic=0.0, diffuse_ao=0.5):
    """img_srgb: H,W,3 float 0..1 (sRGB encoded). Returns dict of maps."""
    x = img_srgb.float()[..., :3]
    H, W = x.shape[:2]
    P = Periodic(H, W, x.device)
    size = math.sqrt(H * W)
    lin = srgb_to_linear(x.clamp(0, 1))
    L = luminance(lin)

    # --- de-lighting: divide out low-frequency shading -----------------------
    sig_light = max(1.0, light_radius * size)
    shade = P.blur(L, sig_light)
    shade = shade / (shade.mean() + 1e-8)
    gain = shade.clamp(min=0.05) ** (-delight)
    base_lin = (lin * gain[..., None]).clamp(0, 1)
    base = linear_to_srgb(base_lin)

    # --- height: weighted band-pass of perceptual luminance ------------------
    Lp = luminance(x)                         # sRGB-encoded luma ~ perceptual
    s1, s2, s3, s4 = 1.0 * size / 1024, 4.0 * size / 1024, 16.0 * size / 1024, 64.0 * size / 1024
    b1, b2, b3, b4 = (P.blur(Lp, s) for s in (s1, s2, s3, s4))
    fine, medium, large = b1 - b2, b2 - b3, b3 - b4

    def unit(a):
        return a / (a.std() + 1e-8)
    h = height_fine * unit(fine) + height_medium * unit(medium) + height_large * unit(large)
    if height_invert:
        h = -h
    h = P.blur(h, height_blur * size / 1024)
    height = normalize01(h)
    displacement = height - height.mean()           # 0 = mid level

    # --- normal: periodic central differences ---------------------------------
    k = normal_strength * size / 1024 * 4.0
    dx = (torch.roll(height, -1, 1) - torch.roll(height, 1, 1)) * 0.5 * k
    dy = (torch.roll(height, -1, 0) - torch.roll(height, 1, 0)) * 0.5 * k
    # image rows go down; OpenGL green = +Y up => slope in -row direction
    n = torch.stack([-dx, dy, torch.ones_like(dx)], -1)
    if normal_format == "DirectX":
        n[..., 1] = -n[..., 1]
    n = n / n.norm(dim=-1, keepdim=True)
    normal = n * 0.5 + 0.5

    # --- bump: fine relief only ------------------------------------------------
    hb = height - P.blur(height, bump_radius * size / 1024)
    bump = (0.5 + hb / (qtl(hb.abs(), 0.995) + 1e-8) * 0.5).clamp(0, 1)

    # --- ambient occlusion: how far below its surroundings each point sits ---
    occl = torch.zeros_like(height)
    for i, f in enumerate((0.25, 0.5, 1.0)):
        s = max(1.0, ao_radius * size * f)
        occl = occl + (P.blur(height, s) - height).clamp(min=0) / (i + 1)
    occl = occl / (qtl(occl, 0.99) + 1e-8)
    ao = (1 - ao_strength * occl).clamp(0, 1)

    # --- roughness ------------------------------------------------------------
    Lb = normalize01(luminance(base_lin) ** (1 / 2.2))
    sign = -1.0 if roughness_invert else 1.0
    rough = roughness_base + sign * roughness_contrast * (0.5 - Lb) + roughness_cavity * (1 - ao)
    roughness = rough.clamp(0.02, 1.0)
    gloss = 1 - roughness

    # --- specular level (dielectric F0 scale, 0.5 = 4%) ------------------------
    specular = (specular_level * (1 - specular_cavity * (1 - ao))).clamp(0, 1)

    metal = torch.full_like(height, float(metallic))
    diffuse = linear_to_srgb(base_lin * (1 - metallic) * (1 - diffuse_ao * (1 - ao))[..., None])

    return {
        "base_color": base,
        "diffuse": diffuse,
        "normal": normal,
        "height": gray3(height),
        "displacement": gray3(displacement),
        "bump": gray3(bump),
        "roughness": gray3(roughness),
        "glossiness": gray3(gloss),
        "specular": gray3(specular),
        "metallic": gray3(metal),
        "ao": gray3(ao),
    }


MAP_ORDER = ["base_color", "diffuse", "normal", "height", "displacement", "bump",
             "roughness", "glossiness", "specular", "metallic", "ao"]
