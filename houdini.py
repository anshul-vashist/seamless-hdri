"""Generate a Houdini 22 script: Karma dome light from the HDRI, plus an
optional lookdev scene (grey ball, chrome ball, ground, camera, Karma render
settings) so a lighter can judge the HDRI with one click on Render.

Every piece is an ordinary LOP node - nothing is baked into code."""
import pprint

TEMPLATE = r'''# Built by ComfyUI VFX HDRIGen - Karma dome light + lookdev scene
# Run in Houdini 22: Windows > Python Source Editor, or hython.
import hou
import voptoolutils

CFG = {cfg}


def _material(lib, name, base_color, specular, roughness, metalness):
    old = lib.node(name)
    if old is not None:
        old.destroy()
    mat = voptoolutils._setupMtlXBuilderSubnet(
        destination_node=lib, name=name, mask=voptoolutils.KARMAMTLX_TAB_MASK,
        folder_label="Karma Material Builder", render_context="kma")
    s = mat.node("mtlxstandard_surface")
    s.parm("base").set(1.0)
    s.parmTuple("base_color").set(base_color)
    s.parm("specular").set(specular)
    s.parm("specular_roughness").set(roughness)
    s.parm("metalness").set(metalness)
    mat.layoutChildren()
    return mat


def build(stage_path="/stage", lookdev=None):
    stage = hou.node(stage_path)
    name = CFG["name"]
    lookdev = CFG["lookdev"] if lookdev is None else lookdev
    for n in list(stage.children()):
        if n.name().startswith(name + "_"):
            n.destroy()

    dome = stage.createNode("domelight", name + "_dome")
    dome.parm("primpath").set("/lights/" + name)
    dome.parm("xn__inputstexturefile_r3ah").set(CFG["exr"])
    dome.parm("xn__inputstextureformat_06ah").set("latlong")
    dome.parm("xn__inputsintensity_i0a").set(CFG["intensity"])
    dome.parm("xn__inputsexposure_vya").set(CFG["exposure"])
    dome.parm("ry").set(CFG["rotate_y"])
    dome.moveToGoodPosition()
    if not lookdev:
        dome.setDisplayFlag(True)
        return dome

    def chain(node):
        node.setInput(0, chain.last)
        node.setPosition(chain.last.position() + hou.Vector2(0, -1.2))
        chain.last = node
        return node
    chain.last = dome

    grey = chain(stage.createNode("sphere", name + "_grey_ball"))
    grey.parm("primpath").set("/lookdev/grey_ball")
    grey.parm("radius").set(0.5)
    grey.parmTuple("t").set((-0.6, 0.5, 0.0))
    chrome = chain(stage.createNode("sphere", name + "_chrome_ball"))
    chrome.parm("primpath").set("/lookdev/chrome_ball")
    chrome.parm("radius").set(0.5)
    chrome.parmTuple("t").set((0.6, 0.5, 0.0))
    ground = chain(stage.createNode("cube", name + "_ground"))
    ground.parm("primpath").set("/lookdev/ground")
    ground.parm("size").set(1.0)
    ground.parmTuple("s").set((8.0, 0.01, 8.0))
    ground.parmTuple("t").set((0.0, -0.005, 0.0))
    cam = chain(stage.createNode("camera", name + "_cam"))
    cam.parm("primpath").set("/lookdev/cam")
    cam.parmTuple("t").set((0.0, 0.9, 4.2))
    cam.parm("lookatenable").set(1)
    cam.parmTuple("lookatposition").set((0.0, 0.45, 0.0))
    cam.parm("focalLength").set(50)

    lib = chain(stage.createNode("materiallibrary", name + "_lookdev_mats"))
    _material(lib, "grey18", (0.18, 0.18, 0.18), 0.0, 0.5, 0.0)
    _material(lib, "chrome", (0.9, 0.9, 0.9), 1.0, 0.02, 1.0)
    _material(lib, "ground", (0.25, 0.25, 0.25), 0.5, 0.8, 0.0)
    lib.layoutChildren()

    assign = chain(stage.createNode("assignmaterial", name + "_assign"))
    pairs = [("/lookdev/grey_ball", "/materials/grey18"),
             ("/lookdev/chrome_ball", "/materials/chrome"),
             ("/lookdev/ground", "/materials/ground")]
    assign.parm("nummaterials").set(len(pairs))
    for i, (prim, mat) in enumerate(pairs, 1):
        assign.parm("primpattern%d" % i).set(prim)
        assign.parm("matspecpath%d" % i).set(mat)

    rnd = chain(stage.createNode("karma", name + "_render"))
    rnd.parm("camera").set("/lookdev/cam")
    rnd.parm("resolutionx").set(1280)
    rnd.parm("resolutiony").set(720)
    rnd.parm("picture").set("$HIP/render/" + name + "_lookdev.$F4.exr")
    rnd.setDisplayFlag(True)
    return rnd


if __name__ in ("__main__", "builtins", "__builtin__"):
    print("built", build().path())
'''


def houdini_script(name, exr_abs, rotate_y=0.0, intensity=1.0, exposure=0.0, lookdev=True):
    cfg = {"name": name, "exr": exr_abs.replace("\\", "/"), "rotate_y": float(rotate_y),
           "intensity": float(intensity), "exposure": float(exposure), "lookdev": bool(lookdev)}
    return TEMPLATE.replace("{cfg}", pprint.pformat(cfg, indent=4, sort_dicts=False))   # a Python literal (True, not true)
