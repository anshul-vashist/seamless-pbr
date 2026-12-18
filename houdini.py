"""Generate a Houdini 22 Python script that builds a Karma MaterialX material.

The script creates (or reuses) a Material Library LOP in /stage and, inside it,
a real Karma Material Builder (the same subnet the shelf tool makes, via
voptoolutils), wired as:

    base_color  -> mtlximage(color3, srgb_texture) -> standard_surface.base_color
    roughness   -> mtlximage(float, raw)          -> specular_roughness
    specular    -> mtlximage(float, raw)          -> specular   (0.5 -> 1.0 weight)
    metallic    -> mtlximage(float, raw)          -> metalness
    normal      -> mtlximage(vector3, raw) -> mtlxnormalmap -> normal
    displacement-> mtlximage(float, raw, EXR)     -> mtlxdisplacement (scale)

Everything stays editable nodes; nothing is baked into code.
"""
import json


TEMPLATE = r'''# Built by ComfyUI VFX TextureGen - Karma MaterialX material
# Run in Houdini 22: Windows > Python Source Editor (or Python Shell), or hython.
import hou
import voptoolutils

MAT = {mat}

def build(stage_path="/stage", matlib_name=None):
    stage = hou.node(stage_path)
    name = MAT["name"]
    lib = stage.node(matlib_name or (name + "_matlib"))
    if lib is None:
        lib = stage.createNode("materiallibrary", matlib_name or (name + "_matlib"))
    old = lib.node(name)
    if old is not None:
        old.destroy()
    mat = voptoolutils._setupMtlXBuilderSubnet(
        destination_node=lib, name=name, mask=voptoolutils.KARMAMTLX_TAB_MASK,
        folder_label="Karma Material Builder", render_context="kma")
    surf = mat.node("mtlxstandard_surface")
    disp = mat.node("mtlxdisplacement")

    def image(label, path, signature, colorspace):
        n = mat.createNode("mtlximage", label)
        n.parm("signature").set(signature)
        n.parm("file").set(path)
        cs = n.parm("filecolorspace")
        if cs is not None and colorspace:
            cs.set(colorspace)
        return n

    maps = MAT["maps"]
    bc = image("base_color", maps["base_color"], "color3", "srgb_texture")
    surf.setNamedInput("base_color", bc, 0)
    rough = image("roughness", maps["roughness"], "default", "raw")
    surf.setNamedInput("specular_roughness", rough, 0)
    met = image("metallic", maps["metallic"], "default", "raw")
    surf.setNamedInput("metalness", met, 0)
    spec = image("specular", maps["specular"], "default", "raw")
    spec_mul = mat.createNode("mtlxmultiply", "specular_weight")
    spec_mul.parm("signature").set("default")   # "default" = float in Houdini mtlx menus
    spec_mul.setInput(0, spec, 0)
    spec_mul.parm("in2").set(2.0)          # 0.5 in the map = 1.0 weight (4% F0)
    surf.setNamedInput("specular", spec_mul, 0)
    nrm = image("normal", maps["normal"], "vector3", "raw")
    nmap = mat.createNode("mtlxnormalmap", "normalmap")
    nmap.setNamedInput("in", nrm, 0)
    if nmap.parm("scale") is not None:
        nmap.parm("scale").set(MAT["normal_scale"])
    surf.setNamedInput("normal", nmap, 0)
    dmap = image("displacement", maps["displacement"], "default", "raw")
    disp.setNamedInput("displacement", dmap, 0)
    disp.parm("scale").set(MAT["displacement_scale"])
    surf.parm("base").set(1.0)
    mat.layoutChildren()
    lib.layoutChildren()
    return mat

if __name__ in ("__main__", "builtins", "__builtin__"):
    print("built", build().path())
'''


def houdini_script(name, maps_abs, displacement_scale=0.02, normal_scale=1.0):
    mat = {
        "name": name,
        "maps": {k: v.replace("\\", "/") for k, v in maps_abs.items()},
        "displacement_scale": float(displacement_scale),
        "normal_scale": float(normal_scale),
    }
    return TEMPLATE.replace("{mat}", json.dumps(mat, indent=4))
