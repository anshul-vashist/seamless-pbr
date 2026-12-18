"""hython check: run an exported *_houdini_karma_material.py and inspect the result.

usage: hython verify_houdini_material.py <path to *_houdini_karma_material.py>

Checks the Karma Material Builder exists, every mtlximage points at an existing
file with the right signature / colour space, the shader wiring is complete,
and the material appears on the USD stage as a UsdShade Material with a
MaterialX surface + displacement.
"""
import os
import runpy
import sys

import hou

script = sys.argv[1]
ns = runpy.run_path(script, run_name="verify")
mat = ns["build"]()
lib = mat.parent()
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + ("  " + detail if detail else ""))


check("material builder is a MaterialX material subnet",
      mat.type().name() == "subnet" and mat.isMaterialFlagSet(), mat.path())
# Houdini's mtlximage signature menu calls float "default"
expect = {"base_color": ("color3", "srgb_texture"), "roughness": ("default", "raw"),
          "metallic": ("default", "raw"), "specular": ("default", "raw"),
          "normal": ("vector3", "raw"), "displacement": ("default", "raw")}
for name, (sig, cs) in expect.items():
    n = mat.node(name)
    f = n.parm("file").evalAsString() if n else ""
    got_cs = n.parm("filecolorspace").evalAsString() if n and n.parm("filecolorspace") else "?"
    check(f"image '{name}'", n is not None and os.path.isfile(f) and n.parm("signature").evalAsString() == sig
          and got_cs == cs, f"{os.path.basename(f)} sig={n.parm('signature').evalAsString() if n else '-'} cs={got_cs}")

surf = mat.node("mtlxstandard_surface")
wired = {surf.inputNames()[c.inputIndex()]: c.inputNode().name() for c in surf.inputConnections()}
check("standard_surface wiring", wired.get("base_color") == "base_color"
      and wired.get("specular_roughness") == "roughness" and wired.get("metalness") == "metallic"
      and wired.get("normal") == "normalmap" and wired.get("specular") == "specular_weight", str(wired))
disp = mat.node("mtlxdisplacement")
dcon = [c.inputNode().name() for c in disp.inputConnections()]
check("displacement wired + scaled", "displacement" in dcon and disp.parm("scale").eval() > 0,
      f"scale {disp.parm('scale').eval()}")
errs = [n.path() + ": " + " ".join(n.errors()) for n in mat.allSubChildren() if n.errors()]
check("no node errors", not errs, "; ".join(errs))

stage = lib.stage()
from pxr import Usd, UsdShade  # noqa: E402
prims = [p for p in stage.Traverse() if p.IsA(UsdShade.Material)]
check("UsdShade material on stage", len(prims) == 1, ", ".join(str(p.GetPath()) for p in prims))
if prims:
    m = UsdShade.Material(prims[0])
    surf_out = m.GetSurfaceOutput("kma")
    srcs = surf_out.GetConnectedSources()[0] if surf_out else []
    disp_out = m.GetDisplacementOutput("kma")
    dsrc = disp_out.GetConnectedSources()[0] if disp_out else []
    shader_ids = sorted({UsdShade.Shader(p).GetIdAttr().Get() for p in Usd.PrimRange(prims[0])
                         if p.IsA(UsdShade.Shader)})
    check("USD surface + displacement outputs connected", bool(srcs) and bool(dsrc), " ".join(shader_ids))
    files = []
    for p in Usd.PrimRange(prims[0]):
        if p.IsA(UsdShade.Shader):
            a = p.GetAttribute("inputs:file")
            if a and a.Get():
                files.append(a.Get().resolvedPath or a.Get().path)
    # 6 MaterialX images + 2 UsdUVTexture nodes of the auto viewport preview
    check("USD image shaders resolve to files", len(files) >= 6 and all(os.path.isfile(f) for f in files),
          f"{len(files)} file inputs, all exist")
    prev = m.GetSurfaceOutput().GetConnectedSources()[0]
    check("viewport preview surface present", bool(prev))
print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
