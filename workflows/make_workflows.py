"""Write the example API workflows (run with any python).

flux_texture_to_pbr_api.json  prompt -> seamless FLUX.2 Klein texture -> PBR set -> Houdini
flux_seam_ab_api.json         same seed, plain vs seamless, for a seam comparison
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))

PBR = {"delight": 0.8, "light_radius": 0.08, "height_fine": 0.3, "height_medium": 0.5,
       "height_large": 0.2, "height_blur": 0.5, "normal_strength": 2.0, "bump_radius": 2.0,
       "ao_strength": 1.0, "ao_radius": 0.02, "roughness_base": 0.6, "roughness_contrast": 0.5,
       "roughness_cavity": 0.2, "specular_level": 0.5, "specular_cavity": 0.6, "metallic": 0.0,
       "diffuse_ao": 0.5, "height_invert": False, "roughness_invert": False, "normal_format": "OpenGL"}


def n(cls, title, **inputs):
    return {"class_type": cls, "_meta": {"title": title}, "inputs": inputs}


def loaders(w, size):
    w["1"] = n("UNETLoader", "Load FLUX.2 Klein 4B", unet_name="flux-2-klein-4b-fp8.safetensors",
               weight_dtype="default")
    w["2"] = n("CLIPLoader", "Load Qwen3 text encoder", clip_name="qwen_3_4b.safetensors", type="flux2")
    w["3"] = n("VAELoader", "Load FLUX.2 VAE", vae_name="flux2-vae.safetensors")
    w["4"] = n("VFXTex_TexturePrompt", "Texture prompt",
               material="weathered red brick wall with grey mortar", style="albedo scan", extra="")
    w["5"] = n("CLIPTextEncode", "Encode prompt", text=["4", 0], clip=["2", 0])
    w["6"] = n("ConditioningZeroOut", "Empty negative", conditioning=["5", 0])
    w["9"] = n("Flux2Scheduler", "Schedule (4 steps, distilled)", steps=4, width=size, height=size)
    w["10"] = n("KSamplerSelect", "Sampler", sampler_name="euler")
    w["11"] = n("RandomNoise", "Seed", noise_seed=1234)
    w["12"] = n("EmptyFlux2LatentImage", "Empty latent", width=size, height=size, batch_size=1)


def sample(w, model_ref, prefix):
    g, s, d = prefix + "0", prefix + "1", prefix + "2"
    w[g] = n("CFGGuider", "Guider", model=model_ref, positive=["5", 0], negative=["6", 0], cfg=1.0)
    w[s] = n("SamplerCustomAdvanced", "Sample", noise=["11", 0], guider=[g, 0], sampler=["10", 0],
             sigmas=["9", 0], latent_image=["12", 0])
    return s


def main_workflow(size=1024):
    w = {}
    loaders(w, size)
    w["7"] = n("VFXTex_SeamlessModel", "Seamless model (tiling)", model=["1", 0], mode="blend4", axes="both", seed=0)
    s = sample(w, ["7", 0], "2")
    w["30"] = n("VFXTex_SeamlessVAEDecode", "Seamless VAE decode", samples=[s, 0], vae=["3", 0], pad=4, axes="both")
    w["31"] = n("VFXTex_SeamCheckFix", "Seam check", image=["30", 0], fix="none", strength=1.0, tiles=2)
    w["32"] = n("VFXTex_PBRMaps", "PBR maps from texture", image=["31", 0], **dict(PBR, height_invert=True))  # light mortar
    w["33"] = n("VFXTex_PBRPreview", "Lookdev preview", pbr=["32", 0], sphere_repeats=2.0, plane_tiles=3,
                light_elevation=12.0, size=640)
    w["34"] = n("VFXTex_ExportPBR", "Export PBR set + Karma material", pbr=["32", 0], name="brick_wall",
                subfolder="textures", naming="{name}_{map}", bit_depth_16=True, displacement_exr=True,
                houdini_material=True, displacement_scale=0.02)
    w["40"] = n("SaveImage", "Save texture", images=["31", 0], filename_prefix="texturegen/brick_texture")
    w["41"] = n("SaveImage", "Save 2x2 tile check", images=["31", 1], filename_prefix="texturegen/brick_tiled")
    w["42"] = n("SaveImage", "Save contact sheet", images=["32", 7], filename_prefix="texturegen/brick_sheet")
    w["43"] = n("SaveImage", "Save sphere", images=["33", 0], filename_prefix="texturegen/brick_sphere")
    w["44"] = n("SaveImage", "Save tiled plane", images=["33", 1], filename_prefix="texturegen/brick_plane")
    return w


def ab_workflow(size=1024, mode="blend4"):
    w = {}
    loaders(w, size)
    plain = sample(w, ["1", 0], "2")
    w["7"] = n("VFXTex_SeamlessModel", "Seamless model (tiling)", model=["1", 0], mode=mode, axes="both", seed=0)
    seam = sample(w, ["7", 0], "5")
    w["30"] = n("VAEDecode", "Plain VAE decode", samples=[plain, 0], vae=["3", 0])
    w["31"] = n("VFXTex_SeamlessVAEDecode", "Seamless VAE decode", samples=[seam, 0], vae=["3", 0], pad=4, axes="both")
    w["32"] = n("VFXTex_SeamCheckFix", "Seam check plain", image=["30", 0], fix="none", strength=1.0, tiles=2)
    w["33"] = n("VFXTex_SeamCheckFix", "Seam check seamless", image=["31", 0], fix="none", strength=1.0, tiles=2)
    w["40"] = n("SaveImage", "Save plain offset", images=["32", 2], filename_prefix="texturegen/ab_plain_offset")
    w["41"] = n("SaveImage", "Save seamless offset", images=["33", 2], filename_prefix="texturegen/ab_seamless_offset")
    w["42"] = n("SaveImage", "Save plain tiled", images=["32", 1], filename_prefix="texturegen/ab_plain_tiled")
    w["43"] = n("SaveImage", "Save seamless tiled", images=["33", 1], filename_prefix="texturegen/ab_seamless_tiled")
    return w


if __name__ == "__main__":
    for name, wf in (("flux_texture_to_pbr_api.json", main_workflow()),
                     ("flux_seam_ab_api.json", ab_workflow())):
        with open(os.path.join(HERE, name), "w") as f:
            json.dump(wf, f, indent=1)
        print("wrote", name)
