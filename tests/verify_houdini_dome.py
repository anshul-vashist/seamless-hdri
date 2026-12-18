"""Check an exported HDRI in Houdini 22 (run with hython):

    hython verify_houdini_dome.py <export folder>

Runs the generated *_houdini_dome.py in a fresh scene, then inspects the
nodes and the composed USD stage, and reads the EXR with Houdini's own
image library (independent of the writer that made it)."""
import glob
import json
import os
import sys

import hou

folder = os.path.abspath(sys.argv[1])
name = os.path.basename(folder)
manifest = json.load(open(os.path.join(folder, name + "_manifest.json")))
exr = os.path.join(folder, manifest["files"]["exr"]).replace("\\", "/")
results = []


def check(label, ok, detail=""):
    results.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + label + ("  " + detail if detail else ""))


ns = {"__name__": "verify"}
exec(open(glob.glob(os.path.join(folder, "*_houdini_dome.py"))[0]).read(), ns)
out = ns["build"]()
stage_node = hou.node("/stage")

errors = [(n.path(), n.errors()) for n in stage_node.allSubChildren() if n.errors()]
check("script builds with no node errors", not errors, str(errors[:3]))
dome = stage_node.node(name + "_dome")
check("dome light points at the EXR, lat-long",
      dome is not None and dome.evalParm("xn__inputstexturefile_r3ah") == exr
      and dome.evalParm("xn__inputstextureformat_06ah") == "latlong")
check("render node is the display node", out.isDisplayFlagSet(), out.path())

stage = out.stage()
from pxr import UsdLux, UsdShade, UsdGeom   # noqa: E402

light = stage.GetPrimAtPath("/lights/" + name)
ok = light.IsValid() and light.GetTypeName() in ("DomeLight", "DomeLight_1")
tex = light.GetAttribute("inputs:texture:file").Get() if ok else None
fmt = light.GetAttribute("inputs:texture:format").Get() if ok else None
check("USD dome light prim carries the texture, lat-long",
      ok and tex is not None and tex.path.replace("\\", "/") == exr and fmt == "latlong",
      f"{light.GetTypeName() if light.IsValid() else None} {tex} {fmt}")
bound = {}
for p in ("/lookdev/grey_ball", "/lookdev/chrome_ball", "/lookdev/ground"):
    prim = stage.GetPrimAtPath(p)
    m = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0] if prim.IsValid() else None
    bound[p] = m.GetPath().pathString if m else None
check("lookdev balls and ground exist with materials bound",
      bound == {"/lookdev/grey_ball": "/materials/grey18", "/lookdev/chrome_ball": "/materials/chrome",
                "/lookdev/ground": "/materials/ground"}, str(bound))
cam = stage.GetPrimAtPath("/lookdev/cam")
check("camera exists", cam.IsValid() and cam.IsA(UsdGeom.Camera))
rs = [p for p in stage.Traverse() if p.GetTypeName() == "RenderSettings"]
camrel = rs[0].GetRelationship("camera").GetTargets() if rs else []
check("Karma render settings use the lookdev camera", [str(t) for t in camrel] == ["/lookdev/cam"], str(camrel))

res = hou.imageResolution(exr)
check("Houdini reads the EXR at the exported size", tuple(res) == tuple(manifest["size"]), str(res))
try:
    import OpenImageIO as oiio
    buf = oiio.ImageBuf(exr)
    lum = oiio.ImageBufAlgo.channel_sum(buf, (0.2126, 0.7152, 0.0722))
    peak = oiio.ImageBufAlgo.computePixelStats(lum).max[0]
    want = manifest["info"]["stats"]["peak"]
    check("OpenImageIO peak luminance matches the manifest",
          abs(peak - want) <= 1e-3 * max(1.0, want), f"{peak:.3f} vs {want}")
except ImportError:
    print("SKIP OpenImageIO not available in this hython")

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
