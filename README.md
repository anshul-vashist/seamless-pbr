# VFX TextureGen — seamless Flux textures → PBR map sets → Houdini

A ComfyUI node pack that turns a material description (or an existing scan or photo) into a
**tileable texture plus a full PBR map set** and a **ready-to-use Karma MaterialX
material in Houdini 22**. It is built for the texturing department: deterministic,
artist-controllable, scriptable for batches.

```
"weathered red brick wall"                                       Houdini 22 / Karma
        │                                                                 ▲
 Texture Prompt ─► FLUX.2 Klein 4B ─► Seamless VAE ─► Seam Check ─► PBR Maps ─► Export ──┘
                    + Seamless Model     Decode                       │        (PNG16 / EXR32,
                      (tiling patch)                                  │         manifest, .py)
                                                                Lookdev Preview
```

Runs locally on an RTX 3080 10 GB: about **37 s per 1024² material** with the
seamless mode on (models already loaded).

## Nodes (category `VFX/TextureGen`)

| Node | What it does |
|---|---|
| **Texture Prompt** | Wraps a material description in an albedo-scan prompt: top-down, flat overcast light, no shadows, no perspective. Styles: `albedo scan`, `stylized`, `raw`. |
| **Seamless Model (Tiling)** | Patches the diffusion model so the image wraps around (see *How seamless works*). `blend4` (default) is seamless by construction at 4× sampling cost; `roll` adds no cost. |
| **Seamless VAE Decode** | Decodes with wrap-around context so the decoder doesn't create an edge seam. |
| **Seam Check / Fix** | Measures the seam, outputs a 2×2 tiled preview and a half-offset view (the seam moved to the centre). An optional `periodic_smooth` fix makes any image tile. |
| **PBR Maps From Texture** | base colour (de-lit), diffuse, normal, height, displacement, bump, roughness, glossiness, specular, metallic, AO, plus a contact sheet. |
| **PBR Lookdev Preview** | A lit sphere and a 3×3 tiled plane under grazing light, which shows relief and seams. No renderer needed. |
| **Export PBR Set (Houdini)** | Writes the maps (16-bit PNG, float32 EXR displacement), a `manifest.json` and a Houdini Python script that builds the Karma material. |

## Workflows

* `workflows/flux_texture_to_pbr_api.json`: prompt → seamless texture → maps → preview → export.
* `workflows/flux_seam_ab_api.json`: the same seed with and without the seamless patch, for comparison.
* `workflows/scan_to_pbr_api.json`: an existing image → tile fix → maps → export (no AI).
* `workflows/make_workflows.py` regenerates the two Flux workflows.

Models: `flux-2-klein-4b-fp8.safetensors` (diffusion_models), `qwen_3_4b.safetensors`
(text_encoders), `flux2-vae.safetensors` (vae). FLUX.2 Klein 4B is a distilled model: 4 steps, cfg 1.

## Batch automation

```
venv\Scripts\python.exe custom_nodes\vfx_texturegen\batch_materials.py materials.txt
```

`materials.txt`, one material per line (see `examples_materials.txt`):

```
# name       | description                               | seed | size | PBR overrides
brick_wall   | weathered red brick wall with grey mortar | 1234 |      | height_invert=true
rusted_metal | rusted steel plate with flaking blue paint | 99  | 1024 | roughness_base=0.7
```

The script uses only the standard library and ComfyUI's HTTP API, so it can run from a farm job, a Houdini
shelf tool or a terminal. A missing seed comes from the name (CRC32), so reruns
give the same result.

## In Houdini 22

Every export folder `output/textures/<name>/` contains `<name>_houdini_karma_material.py`.
Run it in the Python Source Editor, or `hython <file>`. It creates `/stage/<name>_matlib`
containing a real **Karma Material Builder**, the same one the shelf tool makes, with
editable nodes:

* `mtlximage` base colour (color3, `srgb_texture`) → `base_color`
* roughness, metallic (float, raw) → `specular_roughness`, `metalness`
* specular (float) × 2 → `specular` (a map value of 0.5 means the standard 4% reflectance)
* normal (vector3, raw) → `mtlxnormalmap` → `normal` (OpenGL, +Y up)
* displacement EXR (float, 0 = mid level) → `mtlxdisplacement` (scale from the export node)

Houdini also builds its UsdPreviewSurface viewport preview automatically.

## How seamless works (and why it's provable)

A diffusion **transformer** has no convolution padding to switch to "circular" mode, which is the usual
trick for UNet models. So the pack works at the model-call level instead:

* **blend4**: every denoising step calls the model four times on the latent shifted by
  (0,0), (0,W/2), (H/2,0) and (H/2,W/2), shifts each result back, and blends them with a window that is
  **exactly zero within 1/8 of that call's own border**. Every pixel is at least 1/4 of the size
  away from the border in one of the calls, so no prediction made at an image edge is ever
  used. The test suite checks this: a 9×9 blur that zero-pads its edges, run through blend4,
  equals the true wrap-around blur to 6×10⁻⁸.
* **roll**: one call per step with a random wrap shift. Free, but only statistically seamless.
* **Seamless VAE decode**: decodes the latent padded with 4 latent pixels of wrap-around
  context, then crops. Works with any VAE and changes nothing inside the model.

**Seam metric.** Neighbouring rows of a real image are strongly correlated, and rows across a
broken seam are not. The wrap row pair's correlation is ranked against every interior row pair of the same image.
Below the 1st percentile, the seam is flagged as visible. Same-seed comparison (brick):

| | vertical wrap: correlation | percentile | horizontal wrap: correlation | percentile |
|---|---|---|---|---|
| plain Flux | 0.02 (typical 0.70) | **0.3%: seam** | 0.62 (typical 0.88) | **0.1%: seam** |
| seamless | 0.32 (typical 0.74) | 4.8%: ok | 0.88 (typical 0.88) | 58%: ok |

All four example materials (brick, cobblestone, forest floor, rusted metal) pass.

## How the maps are derived

Deterministic image processing (the bitmap-to-material approach, not a neural net):
the same input and settings always give the same maps, and every slider has a meaning. **Every
filter wraps around the edges** (FFT Gaussian blurs, wrap-around differences), so seamless in
means seamless out. The tests check this exactly: deriving from a shifted texture gives the
shifted maps (max difference 5×10⁻⁶).

* **De-light / base colour**: divides out low-frequency shading (`delight`, `light_radius`).
* **Height**: weighted fine, medium and large band-pass of luminance (`height_fine/medium/large`).
  Dark is low by default. **Use `height_invert`** when the cavities are lighter than the
  surface (light mortar, chalky grout).
* **Displacement**: height minus its mean, written as a float32 EXR, so 0 means no displacement.
* **Normal**: wrap-around central differences of height, resolution-independent `normal_strength`,
  OpenGL or DirectX.
* **Bump**: height detail finer than `bump_radius`.
* **AO**: multi-scale "how far below its surroundings".
* **Roughness**: `roughness_base` ± `roughness_contrast` × luminance, plus extra roughness in cavities.
* **Specular**: the dielectric level (0.5 = 4%), reduced in cavities. **Glossiness** = 1 − roughness.
* **Diffuse** (legacy spec/gloss workflow): base colour × AO (`diffuse_ao`).

## Validation (on this machine)

* `tests/test_texturegen.py`: 13/13 pass. Wrapper identity; blend4 equals the wrap-around truth; seam
  metric flags only non-tileable input; maps exactly periodic; normal signs (OpenGL); unit normals;
  mortar is lower, more occluded and rougher than stone; de-lighting removes a gradient; EXR bit-exact;
  16-bit PNG round-trip.
* `tests/verify_houdini_material.py` (hython 22): the generated material has no node errors, all
  six images are on the right inputs with the right signature and colour space, displacement is
  wired, and the USD material has `kma:surface` and `kma:displacement` connected with every file resolving.
  Passes for `brick_wall` and `stones_scan`.

## Honest limits

* **Height from luminance is a heuristic.** It is right when cavities are darker; otherwise
  flip `height_invert`. It cannot recover true geometry the way photogrammetry does.
* **Metallic is a constant.** There is no per-region metal mask yet (e.g. bare steel vs paint).
* **`periodic_smooth` fixes colour mismatch, not cut structure.** A stone cut off by the border of a
  photo stays cut; the fix smears it. For generated textures, use the seamless model instead.
* `roll` mode is only statistically seamless; use `blend4` for production.
* Karma rendering can't be run headless on this machine (licensing), so the material is
  verified structurally in hython; the look was checked with the built-in preview renders.
