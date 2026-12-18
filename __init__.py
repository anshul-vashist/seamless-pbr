"""VFX TextureGen - seamless Flux textures and PBR map sets for the texturing pipeline.

Nodes (category VFX/TextureGen):
  Texture Prompt            material description -> albedo-scan style prompt
  Seamless Model (Tiling)   patch a Flux / DiT model so the latent wraps around
  Seamless VAE Decode       decode with wrap-around context (no edge seam)
  Seam Check / Fix          measure the seam, optional periodic+smooth fix, previews
  PBR Maps From Texture     base colour, diffuse, normal, height, displacement, bump,
                            roughness, glossiness, specular, metallic, AO
  PBR Lookdev Preview       lit sphere + grazing-light tiled plane
  Export PBR Set (Houdini)  16-bit PNG / float EXR set, manifest, Karma material script
"""
import json
import os
import re

import numpy as np
import torch

import folder_paths

from . import pbr as pbrlib
from . import preview as prev
from . import seamless as sl
from .houdini import houdini_script
from .io_utils import write_exr, write_png

CAT = "VFX/TextureGen"


# ------------------------------------------------------------------ prompt
STYLES = {
    "albedo scan": ("seamless tileable texture of {m}, top-down orthographic view, flat even overcast "
                    "lighting, no shadows, no perspective, no vignette, uniform scale across the frame, "
                    "high detail photogrammetry albedo scan"),
    "stylized": ("seamless tileable hand-painted stylized texture of {m}, top-down view, flat lighting, "
                 "clean readable shapes, game art texture"),
    "raw": "{m}",
}


class TexturePrompt:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "material": ("STRING", {"multiline": True, "default": "weathered red brick wall with grey mortar"}),
            "style": (list(STYLES), {"default": "albedo scan"}),
            "extra": ("STRING", {"multiline": True, "default": ""}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompt",)
    FUNCTION = "run"
    CATEGORY = CAT

    def run(self, material, style, extra):
        p = STYLES[style].format(m=material.strip())
        if extra.strip():
            p += ", " + extra.strip()
        return (p,)


# ---------------------------------------------------------------- seamless
AXES = ["both", "x", "y"]


class SeamlessModel:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "mode": (["blend4", "roll", "off"], {"default": "blend4",
                     "tooltip": "blend4: 4 shifted model calls per step blended with an edge-free window "
                                "(seamless by construction, 4x cost). roll: random wrap shift per step (no extra cost)."}),
            "axes": (AXES, {"default": "both"}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 2 ** 31 - 1}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "run"
    CATEGORY = CAT

    def run(self, model, mode, axes, seed):
        if mode == "off":
            return (model,)
        m = model.clone()
        prev_wrapper = m.model_options.get("model_function_wrapper")
        m.set_model_unet_function_wrapper(sl.make_seamless_wrapper(mode, seed, axes, prev_wrapper))
        return (m,)


class SeamlessVAEDecode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "samples": ("LATENT",),
            "vae": ("VAE",),
            "pad": ("INT", {"default": 4, "min": 0, "max": 32,
                    "tooltip": "Latent pixels of wrap-around context decoded on each side, then cropped."}),
            "axes": (AXES, {"default": "both"}),
        }}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = CAT

    def run(self, samples, vae, pad, axes):
        img = sl.decode_seamless(vae, samples["samples"], pad, axes)
        if img.ndim == 5:          # some VAEs return B,T,H,W,C
            img = img.reshape(-1, *img.shape[-3:])
        return (img.float().clamp(0, 1),)


class SeamCheckFix:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "fix": (["none", "periodic_smooth"], {"default": "none",
                    "tooltip": "periodic_smooth: Moisan decomposition - removes the low-frequency "
                               "mismatch between opposite edges, keeps all detail. Works on any image."}),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            "tiles": ("INT", {"default": 2, "min": 1, "max": 4}),
        }}

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("image", "tiled_preview", "offset_half", "report")
    FUNCTION = "run"
    CATEGORY = CAT

    def run(self, image, fix, strength, tiles):
        outs, tiled, off, lines = [], [], [], []
        for i in range(image.shape[0]):
            im = image[i, ..., :3].float()
            before = sl.seam_score(im)
            if fix == "periodic_smooth" and strength > 0:
                p = sl.periodic_smooth(im)
                im = (im + strength * (p - im)).clamp(0, 1)
            after = sl.seam_score(im)
            outs.append(im)
            tiled.append(sl.tile_preview(im, tiles))
            off.append(sl.offset_half(im))
            def fmt(r):
                return (f"x {r['x']['percentile']:.1f}% / y {r['y']['percentile']:.1f}% "
                        f"({'SEAM VISIBLE' if r['seam_visible'] else 'ok'})")
            lines.append(f"[{i}] wrap continuity percentile {fmt(before)}"
                         + (f"  ->  after fix {fmt(after)}" if fix != "none" else ""))
        lines.append("percentile = share of the image's own neighbouring lines that are less continuous "
                     "than the wrap; below 1% the seam stands out.")
        return (torch.stack(outs), torch.stack(tiled), torch.stack(off), "\n".join(lines))


# --------------------------------------------------------------------- PBR
PBR_DEFAULTS = dict(
    delight=("FLOAT", 0.8, 0.0, 1.0, 0.05, "Remove baked-in lighting: 0 keeps it, 1 divides out all low-frequency shading."),
    light_radius=("FLOAT", 0.08, 0.01, 0.5, 0.01, "Size of the shading removed by delight, as a fraction of the texture."),
    height_fine=("FLOAT", 0.3, 0.0, 2.0, 0.05, "Weight of fine detail (pores, grain) in the height map."),
    height_medium=("FLOAT", 0.5, 0.0, 2.0, 0.05, "Weight of medium forms (bricks, stones) in the height map."),
    height_large=("FLOAT", 0.2, 0.0, 2.0, 0.05, "Weight of large undulation in the height map."),
    height_blur=("FLOAT", 0.5, 0.0, 8.0, 0.25, "Pre-smoothing of height in pixels at 1K."),
    normal_strength=("FLOAT", 2.0, 0.0, 20.0, 0.1, "Slope multiplier for the normal map."),
    bump_radius=("FLOAT", 2.0, 0.5, 16.0, 0.5, "Bump keeps relief smaller than this (pixels at 1K)."),
    ao_strength=("FLOAT", 1.0, 0.0, 2.0, 0.05, "Darkness of cavities in AO."),
    ao_radius=("FLOAT", 0.02, 0.002, 0.2, 0.002, "Reach of AO as a fraction of the texture."),
    roughness_base=("FLOAT", 0.6, 0.0, 1.0, 0.01, "Average roughness."),
    roughness_contrast=("FLOAT", 0.5, 0.0, 2.0, 0.05, "How much darker areas get rougher (invert flips it)."),
    roughness_cavity=("FLOAT", 0.2, 0.0, 1.0, 0.05, "Extra roughness in occluded cavities (dirt)."),
    specular_level=("FLOAT", 0.5, 0.0, 1.0, 0.01, "Dielectric specular level; 0.5 = 4% reflectance (standard)."),
    specular_cavity=("FLOAT", 0.6, 0.0, 1.0, 0.05, "Cavity reduction of specular."),
    metallic=("FLOAT", 0.0, 0.0, 1.0, 0.01, "Constant metalness."),
    diffuse_ao=("FLOAT", 0.5, 0.0, 1.0, 0.05, "AO multiplied into the legacy diffuse map."),
)


class PBRMaps:
    @classmethod
    def INPUT_TYPES(cls):
        req = {"image": ("IMAGE",)}
        for k, (t, d, lo, hi, st, tip) in PBR_DEFAULTS.items():
            req[k] = (t, {"default": d, "min": lo, "max": hi, "step": st, "tooltip": tip})
        req["height_invert"] = ("BOOLEAN", {"default": False})
        req["roughness_invert"] = ("BOOLEAN", {"default": False})
        req["normal_format"] = (["OpenGL", "DirectX"], {"default": "OpenGL",
                                "tooltip": "OpenGL (+Y up) for Houdini/Karma/MaterialX; DirectX for Unreal."})
        return {"required": req}

    RETURN_TYPES = ("PBRSET", "IMAGE", "IMAGE", "IMAGE", "IMAGE", "IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("pbr", "base_color", "normal", "height", "roughness", "specular", "ao", "contact_sheet")
    FUNCTION = "run"
    CATEGORY = CAT

    def run(self, image, **kw):
        sets = []
        for i in range(image.shape[0]):
            maps = pbrlib.derive(image[i, ..., :3].float().cpu(), **kw)
            maps = {k: v.float().cpu() for k, v in maps.items()}
            sets.append({"maps": maps, "settings": dict(kw), "source": image[i, ..., :3].float().cpu(),
                         "seam": sl.seam_score(maps["height"])})
        st = lambda k: torch.stack([s["maps"][k] for s in sets])
        sheet = torch.stack([contact_sheet(s) for s in sets])
        return (sets, st("base_color"), st("normal"), st("height"), st("roughness"),
                st("specular"), st("ao"), sheet)


def contact_sheet(s, cell=256):
    from PIL import Image, ImageDraw
    keys = ["source"] + pbrlib.MAP_ORDER
    cols = 4
    rows = (len(keys) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell, rows * (cell + 18)), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    for i, k in enumerate(keys):
        m = s["source"] if k == "source" else s["maps"][k]
        if k == "displacement":
            m = (m * 2 + 0.5).clamp(0, 1)
        a = (m.clamp(0, 1).numpy() * 255).astype(np.uint8)
        im = Image.fromarray(a).resize((cell, cell), Image.BILINEAR)
        x, y = (i % cols) * cell, (i // cols) * (cell + 18)
        sheet.paste(im, (x, y + 18))
        draw.text((x + 4, y + 3), k, fill=(230, 230, 230))
    return torch.from_numpy(np.asarray(sheet).astype(np.float32) / 255)


class PBRPreview:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "pbr": ("PBRSET",),
            "sphere_repeats": ("FLOAT", {"default": 2.0, "min": 0.5, "max": 8.0, "step": 0.5}),
            "plane_tiles": ("INT", {"default": 3, "min": 1, "max": 6}),
            "light_elevation": ("FLOAT", {"default": 12.0, "min": 2.0, "max": 90.0, "step": 1.0}),
            "size": ("INT", {"default": 640, "min": 256, "max": 2048, "step": 64}),
        }}

    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("sphere", "tiled_plane")
    FUNCTION = "run"
    CATEGORY = CAT

    def run(self, pbr, sphere_repeats, plane_tiles, light_elevation, size):
        sph = [prev.render_sphere(s["maps"], size, sphere_repeats) for s in pbr]
        pln = [prev.render_plane(s["maps"], size, plane_tiles, light_elevation) for s in pbr]
        return (torch.stack(sph), torch.stack(pln))


# ------------------------------------------------------------------ export
def _safe(name):
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", name).strip("_") or "material"


class ExportPBR:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "pbr": ("PBRSET",),
            "name": ("STRING", {"default": "brick_wall"}),
            "subfolder": ("STRING", {"default": "textures"}),
            "naming": ("STRING", {"default": "{name}_{map}",
                       "tooltip": "File naming template; tokens {name} {map} {res}."}),
            "bit_depth_16": ("BOOLEAN", {"default": True,
                             "tooltip": "16-bit PNG for normal, height, bump, roughness (8-bit for colour maps)."}),
            "displacement_exr": ("BOOLEAN", {"default": True}),
            "houdini_material": ("BOOLEAN", {"default": True}),
            "displacement_scale": ("FLOAT", {"default": 0.02, "min": 0.0, "max": 10.0, "step": 0.005,
                                   "tooltip": "World-space displacement scale written into the Karma material."}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("folder",)
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = CAT

    COLOUR = {"base_color", "diffuse"}
    HIGH = {"normal", "height", "bump", "roughness", "glossiness"}

    def run(self, pbr, name, subfolder, naming, bit_depth_16, displacement_exr,
            houdini_material, displacement_scale):
        out_root = os.path.realpath(folder_paths.get_output_directory())
        lines = []
        last = None
        for idx, s in enumerate(pbr):
            nm = _safe(name) + (f"_{idx:02d}" if len(pbr) > 1 else "")
            folder = os.path.realpath(os.path.join(out_root, subfolder, nm))
            if not folder.startswith(out_root):
                raise ValueError("subfolder escapes the ComfyUI output directory")
            os.makedirs(folder, exist_ok=True)
            H, W = s["maps"]["height"].shape[:2]
            res = f"{W}x{H}" if W != H else f"{W // 1024}k" if W % 1024 == 0 else str(W)
            files = {}
            for k in pbrlib.MAP_ORDER:
                arr = s["maps"][k].numpy()
                base = naming.format(name=nm, map=k, res=res)
                if k == "displacement":
                    if displacement_exr:
                        p = os.path.join(folder, base + ".exr")
                        write_exr(p, arr[..., 0])
                        files[k] = p
                    continue
                gray = k not in ("base_color", "diffuse", "normal")
                data = arr[..., 0] if gray else arr
                bits = 16 if (bit_depth_16 and k in self.HIGH) else 8
                p = os.path.join(folder, base + ".png")
                write_png(p, data, bits)
                files[k] = p
            write_png(os.path.join(folder, naming.format(name=nm, map="source", res=res) + ".png"),
                      s["source"].numpy(), 8)
            manifest = {
                "name": nm, "resolution": [W, H], "files": {k: os.path.basename(v) for k, v in files.items()},
                "colorspace": {k: ("srgb_texture" if k in self.COLOUR else "raw") for k in files},
                "normal_format": s["settings"].get("normal_format", "OpenGL"),
                "displacement": {"file_type": "float32 EXR", "mid_level": 0.0,
                                 "scale_world": displacement_scale},
                "height_seam_ratio": s["seam"], "settings": s["settings"],
            }
            with open(os.path.join(folder, nm + "_manifest.json"), "w") as f:
                json.dump(manifest, f, indent=2)
            if houdini_material:
                maps_for_h = dict(files)
                if "displacement" not in maps_for_h:
                    maps_for_h["displacement"] = files["height"]
                with open(os.path.join(folder, nm + "_houdini_karma_material.py"), "w") as f:
                    f.write(houdini_script(nm, maps_for_h, displacement_scale,
                                           1.0))
            lines.append(f"{nm}: {len(files)} maps -> {folder}")
            last = folder
        text = "\n".join(lines)
        return {"ui": {"text": [text]}, "result": (last or "",)}


NODE_CLASS_MAPPINGS = {
    "VFXTex_TexturePrompt": TexturePrompt,
    "VFXTex_SeamlessModel": SeamlessModel,
    "VFXTex_SeamlessVAEDecode": SeamlessVAEDecode,
    "VFXTex_SeamCheckFix": SeamCheckFix,
    "VFXTex_PBRMaps": PBRMaps,
    "VFXTex_PBRPreview": PBRPreview,
    "VFXTex_ExportPBR": ExportPBR,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "VFXTex_TexturePrompt": "Texture Prompt",
    "VFXTex_SeamlessModel": "Seamless Model (Tiling)",
    "VFXTex_SeamlessVAEDecode": "Seamless VAE Decode",
    "VFXTex_SeamCheckFix": "Seam Check / Fix",
    "VFXTex_PBRMaps": "PBR Maps From Texture",
    "VFXTex_PBRPreview": "PBR Lookdev Preview",
    "VFXTex_ExportPBR": "Export PBR Set (Houdini)",
}
