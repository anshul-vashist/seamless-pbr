"""Small deterministic lookdev renders of a PBR map set (no renderer needed).

* ``sphere``  - UV sphere, texture repeated, key + fill + ambient, GGX specular,
  tangent-space normal map, AO on ambient.  Shows the material response.
* ``plane``   - the texture tiled 3x3 on a flat plane under a grazing key light.
  Grazing light exaggerates relief, so a seam or a height discontinuity shows
  up as a line across the tiles.
"""
import math

import torch
import torch.nn.functional as F

from .pbr import srgb_to_linear, linear_to_srgb


def _sample(tex, u, v):
    """Bilinear wrap sampling. tex: H,W,C ; u,v any shape in texture repeats."""
    H, W, C = tex.shape
    t = tex.permute(2, 0, 1)[None]
    # tile 3x3 so grid_sample's border never matters, then sample the centre
    t = torch.cat([t, t, t], -1)
    t = torch.cat([t, t, t], -2)
    uu = (u % 1.0 + 1.0) / 3.0 * 2 - 1
    vv = (v % 1.0 + 1.0) / 3.0 * 2 - 1
    grid = torch.stack([uu, vv], -1)[None].float()
    out = F.grid_sample(t, grid, mode="bilinear", align_corners=False)
    return out[0].permute(1, 2, 0)


def _ggx(n_dot_h, n_dot_l, n_dot_v, rough, f0):
    a = (rough ** 2).clamp(min=1e-3)
    a2 = a * a
    d = a2 / (math.pi * ((n_dot_h ** 2) * (a2 - 1) + 1) ** 2)
    k = a / 2
    g = (n_dot_l / (n_dot_l * (1 - k) + k)) * (n_dot_v / (n_dot_v * (1 - k) + k))
    return d * g * f0 / (4 * n_dot_l * n_dot_v + 1e-4)


def _shade(maps, uv_u, uv_v, n_geo, t_geo, b_geo, view, lights, ambient):
    base = srgb_to_linear(_sample(maps["base_color"], uv_u, uv_v))
    nm = _sample(maps["normal"], uv_u, uv_v) * 2 - 1
    rough = _sample(maps["roughness"], uv_u, uv_v)[..., 0]
    spec = _sample(maps["specular"], uv_u, uv_v)[..., 0]
    metal = _sample(maps["metallic"], uv_u, uv_v)[..., 0]
    ao = _sample(maps["ao"], uv_u, uv_v)[..., 0]
    n = nm[..., 0:1] * t_geo + nm[..., 1:2] * b_geo + nm[..., 2:3] * n_geo
    n = n / n.norm(dim=-1, keepdim=True)
    n_dot_v = (n * view).sum(-1).clamp(min=1e-3)
    f0_d = 0.08 * spec
    diff_col = base * (1 - metal)[..., None]
    f0 = f0_d[..., None] * (1 - metal)[..., None] + base * metal[..., None]
    col = ambient * diff_col * ao[..., None]
    for ldir, lcol in lights:
        ldir = torch.tensor(ldir, dtype=torch.float32)
        ldir = ldir / ldir.norm()
        h = ldir + view
        h = h / h.norm(dim=-1, keepdim=True)
        n_dot_l = (n * ldir).sum(-1).clamp(min=0)
        n_dot_h = (n * h).sum(-1).clamp(min=0)
        s = _ggx(n_dot_h, n_dot_l.clamp(min=1e-3), n_dot_v, rough, 1.0)[..., None] * f0
        col = col + (diff_col / math.pi + s) * n_dot_l[..., None] * torch.tensor(lcol) * math.pi
    return col


def _tonemap(c):
    c = c / (1 + c * 0.15)
    return linear_to_srgb(c)


def render_sphere(maps, size=512, repeats=2.0, background=0.18):
    ys, xs = torch.meshgrid(torch.linspace(1, -1, size), torch.linspace(-1, 1, size), indexing="ij")
    r2 = xs ** 2 + ys ** 2
    inside = r2 <= 1
    z = torch.sqrt((1 - r2).clamp(min=0))
    n = torch.stack([xs, ys, z], -1)
    phi = torch.atan2(n[..., 0], n[..., 2])                  # around Y
    theta = torch.acos(n[..., 1].clamp(-1, 1))
    u = (phi / (2 * math.pi) + 0.5) * repeats * 2
    v = theta / math.pi * repeats
    t = torch.stack([torch.cos(phi), torch.zeros_like(phi), -torch.sin(phi)], -1)
    b = torch.cross(n, t, dim=-1)
    b = b / b.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    view = torch.tensor([0.0, 0.0, 1.0]).expand_as(n)
    lights = [((-0.6, 0.7, 0.5), (2.6, 2.5, 2.3)), ((0.8, 0.1, 0.4), (0.5, 0.55, 0.65))]
    col = _shade(maps, u, v, n, t, b, view, lights, ambient=0.25)
    out = _tonemap(col)
    bg = torch.full_like(out, background)
    return torch.where(inside[..., None], out, bg)


def render_plane(maps, size=768, tiles=3, light_elevation_deg=12.0):
    ys, xs = torch.meshgrid(torch.linspace(0, 1, size), torch.linspace(0, 1, size), indexing="ij")
    u = xs * tiles
    v = ys * tiles
    n = torch.tensor([0.0, 0.0, 1.0]).expand(size, size, 3)
    t = torch.tensor([1.0, 0.0, 0.0]).expand(size, size, 3)
    b = torch.tensor([0.0, 1.0, 0.0]).expand(size, size, 3)
    view = n
    el = math.radians(light_elevation_deg)
    lights = [((-math.cos(el) * 0.7, math.cos(el) * 0.7, math.sin(el)), (3.2, 3.1, 2.9))]
    col = _shade(maps, u, v, n, t, b, view, lights, ambient=0.15)
    return _tonemap(col)
