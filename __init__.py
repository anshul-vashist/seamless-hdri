"""VFX HDRIGen - a sentence in, a 360 deg HDRI with a real sun out, ready as a
Karma dome light.

Nodes (category VFX/HDRIGen):
  HDRI Prompt                 scene description -> equirect panorama prompt
  Seamless 360 Model          patch a Flux / DiT model so the panorama wraps left-right
  Seamless 360 VAE Decode     decode with wrap-around context (no seam at the back)
  Level Horizon               find the sky/ground line, move it to 0 deg elevation
  Pole Fix                    band-limit rows by latitude: no pinch at zenith / nadir
  LDR to HDR (Sun)            linearise, lift highlights, find or place the sun at a
                              measured DNI/DHI ratio (sun vs sky)
  HDRI Preview                panorama, -4 / -8 EV brackets, chrome + 18% grey ball
  Export HDRI (Houdini)       float EXR, preview, manifest, Karma dome + lookdev script
"""
import json
import os
import re

import torch

import folder_paths

from . import hdri
from . import preview as prev
from . import seamless as sl
from .houdini import houdini_script
from .io_utils import write_exr, write_png

CAT = "VFX/HDRIGen"

STYLES = {
    "photographic hdri": ("360 degree equirectangular panorama of {s}, full spherical 2:1 lat-long "
                          "projection, perfectly level horizon across the exact middle of the image, "
                          "sky fills the upper half, ground fills the lower half, natural light, "
                          "photographic HDRI for image based lighting, sharp, no people, no text, "
                          "no watermark"),
    "raw": "{s}",
}


class HdriPrompt:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "scene": ("STRING", {"multiline": True,
                                 "default": "empty desert road at golden hour, low sun, clear sky"}),
            "style": (list(STYLES), {"default": "photographic hdri"}),
            "extra": ("STRING", {"multiline": True, "default": ""}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompt",)
    FUNCTION = "run"
    CATEGORY = CAT

    def run(self, scene, style, extra):
        p = STYLES[style].format(s=scene.strip())
        if extra.strip():
            p += ", " + extra.strip()
        return (p,)


class Seamless360Model:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "mode": (["blend", "roll", "off"], {"default": "blend",
                     "tooltip": "blend: 2 model calls per step (shift 0 and W/2) with an edge-free window, "
                                "seamless by construction, 2x cost. roll: random shift per step, no extra cost."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 2 ** 31 - 1}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "run"
    CATEGORY = CAT

    def run(self, model, mode, seed):
        if mode == "off":
            return (model,)
        m = model.clone()
        prev_wrapper = m.model_options.get("model_function_wrapper")
        m.set_model_unet_function_wrapper(
            sl.make_seamless_wrapper("blend4" if mode == "blend" else "roll", seed, "x", prev_wrapper))
        return (m,)


class Seamless360Decode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",), "vae": ("VAE",),
                             "pad": ("INT", {"default": 4, "min": 0, "max": 32})}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = CAT

    def run(self, samples, vae, pad):
        img = sl.decode_seamless(vae, samples["samples"], pad, "x")
        if img.ndim == 5:
            img = img.reshape(-1, *img.shape[-3:])
        return (img.float().clamp(0, 1),)


class LevelHorizon:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "mode": (["auto", "manual", "off"], {"default": "auto",
                     "tooltip": "auto: find the sky/ground boundary and move it to 0 deg elevation. "
                                "A generated panorama often drops its horizon below the middle row."}),
            "horizon_elevation": ("FLOAT", {"default": 0.0, "min": -45.0, "max": 45.0, "step": 0.5,
                                  "tooltip": "manual mode: elevation (deg) of the horizon in the input."}),
        }}

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "report")
    FUNCTION = "run"
    CATEGORY = CAT

    def run(self, image, mode, horizon_elevation):
        outs, lines = [], []
        for i in range(image.shape[0]):
            im = image[i, ..., :3].float()
            if mode == "off":
                outs.append(im)
                lines.append(f"[{i}] horizon levelling off")
                continue
            h = hdri.detect_horizon(im) if mode == "auto" else float(horizon_elevation)
            outs.append(hdri.level_horizon(im, h).clamp(0, 1).float())
            lines.append(f"[{i}] horizon found at {h:+.1f} deg -> moved to 0 deg"
                         if mode == "auto" else f"[{i}] horizon {h:+.1f} deg -> moved to 0 deg")
        return (torch.stack(outs), "\n".join(lines))


class PoleFix:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "softness": ("FLOAT", {"default": 1.5, "min": 0.5, "max": 4.0, "step": 0.1,
                         "tooltip": "Row cutoff = softness x cos(latitude) x Nyquist. Higher keeps more "
                                    "detail toward the poles; 1.5 leaves the equator untouched."}),
            "enable": ("BOOLEAN", {"default": True}),
        }}

    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("image", "offset_half", "report")
    FUNCTION = "run"
    CATEGORY = CAT

    def run(self, image, softness, enable):
        outs, offs, lines = [], [], []
        for i in range(image.shape[0]):
            im = image[i, ..., :3].float()
            H, W = im.shape[:2]
            before = hdri.pole_variation(im)
            if enable:
                im = hdri.pole_fix(im, softness).clamp(0, 1).float()
            after = hdri.pole_variation(im)
            seam = hdri.wrap_seam(im)
            lines.append(
                f"[{i}] {W}x{H} (aspect {W / H:.2f}, equirect needs 2.00)  "
                f"back seam percentile per latitude band: structure {seam['structure']} step {seam['step']} -> "
                f"{'VISIBLE SEAM' if seam['visible'] else 'ok'}  "
                f"pole azimuthal std top/bottom {before[0]:.4f}/{before[1]:.4f} -> {after[0]:.4f}/{after[1]:.4f}")
            outs.append(im)
            offs.append(prev.offset_half_x(im))
        return (torch.stack(outs), torch.stack(offs), "\n".join(lines))


class LdrToHdr:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "sun_mode": (["auto", "manual", "none"], {"default": "auto",
                         "tooltip": "auto: find the sun by its aureole (sky darkening far out) and by standing out "
                                    "from the sky at its own height; none if no clear sun. manual: azimuth / "
                                    "elevation. none: overcast."}),
            "sun_ratio": ("FLOAT", {"default": 6.0, "min": 0.0, "max": 30.0, "step": 0.1,
                          "tooltip": "Direct normal irradiance of the sun / diffuse sky irradiance on a "
                                     "horizontal plane (DNI/DHI). Clear day ~6-10, golden hour ~4-8, hazy 1-3."}),
            "sun_radius": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 5.0, "step": 0.05,
                           "tooltip": "Angular radius of the sun disc in degrees (real sun 0.27; "
                                      "1.0 renders with less noise and softer shadows)."}),
            "sun_azimuth": ("FLOAT", {"default": 0.0, "min": -180.0, "max": 180.0, "step": 0.5,
                            "tooltip": "manual mode. 0 = image centre, -180 left edge, +180 right edge."}),
            "sun_elevation": ("FLOAT", {"default": 35.0, "min": -10.0, "max": 90.0, "step": 0.5}),
            "highlight_ev": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 8.0, "step": 0.25,
                             "tooltip": "Stops added to clipped highlights (sky glow, lamps, reflections)."}),
            "threshold": ("FLOAT", {"default": 0.8, "min": 0.3, "max": 0.99, "step": 0.01}),
            "exposure_ev": ("FLOAT", {"default": 0.0, "min": -10.0, "max": 10.0, "step": 0.25}),
        }}

    RETURN_TYPES = ("HDRI", "IMAGE", "STRING")
    RETURN_NAMES = ("hdri", "preview", "report")
    FUNCTION = "run"
    CATEGORY = CAT

    def run(self, image, sun_mode, sun_ratio, sun_radius, sun_azimuth, sun_elevation,
            highlight_ev, threshold, exposure_ev):
        items, pv, lines = [], [], []
        for i in range(image.shape[0]):
            hdr, info = hdri.to_hdr(image[i], threshold, highlight_ev, sun_mode, sun_azimuth,
                                    sun_elevation, sun_ratio, sun_radius, exposure_ev)
            hdr = hdr.cpu()
            items.append({"hdr": hdr, "info": info})
            pv.append(prev.mark_sun(prev.tonemap(hdr.double(), prev.auto_ev(hdr)), info).float())
            lines.append(f"[{i}] " + _summary(info))
        return (items, torch.stack(pv), "\n".join(lines))


def _summary(info):
    st = info["stats"]
    s = (f"peak {st['peak']}  median {st['median']}  range {st['dynamic_range_stops']} stops  "
         f"irradiance up/down {st['irradiance_up']}/{st['irradiance_down']}")
    sun = info.get("sun")
    if sun:
        s += (f"  | sun az {sun['azimuth']} el {sun['elevation']} (u {sun['u']}), "
              f"DNI/DHI {sun['measured_ratio']}"
              + (f", detection score {sun['score']} (aureole {sun['aureole']}, standout {sun['standout']})"
                 if sun.get('score') is not None else ""))
    else:
        s += "  | no sun" + (f" ({info['note']})" if info.get("note") else "")
    return s


class HdriPreview:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"hdri": ("HDRI",),
                             "width": ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 64})}}

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("panel", "report")
    FUNCTION = "run"
    CATEGORY = CAT

    def run(self, hdri, width):
        panels, lines = [], []
        for i, it in enumerate(hdri):
            p, ev = prev.panel(it["hdr"], it["info"], width)
            panels.append(p)
            lines.append(f"[{i}] display exposure {ev:+.2f} EV (18% grey card facing up -> mid grey); "
                         f"rows: panorama (sun ringed) | -4 EV, -8 EV | chrome ball, 18% grey ball")
        h = max(p.shape[0] for p in panels)
        panels = [torch.nn.functional.pad(p, (0, 0, 0, 0, 0, h - p.shape[0])) for p in panels]
        return (torch.stack(panels), "\n".join(lines))


_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")


class ExportHdri:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "hdri": ("HDRI",),
            "name": ("STRING", {"default": "desert_road"}),
            "subfolder": ("STRING", {"default": "hdri"}),
            "lookdev_scene": ("BOOLEAN", {"default": True,
                              "tooltip": "Also build grey ball, chrome ball, ground, camera and Karma render settings."}),
            "dome_rotate_y": ("FLOAT", {"default": 0.0, "min": -360.0, "max": 360.0, "step": 1.0}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("folder",)
    FUNCTION = "run"
    CATEGORY = CAT
    OUTPUT_NODE = True

    def run(self, hdri, name, subfolder, lookdev_scene, dome_rotate_y):
        root = os.path.abspath(folder_paths.get_output_directory())
        folders = []
        for i, it in enumerate(hdri):
            nm = _SAFE.sub("_", name).strip("._") or "hdri"
            if len(hdri) > 1:
                nm += f"_{i:02d}"
            sub = _SAFE.sub("_", subfolder).strip("._") or "hdri"
            folder = os.path.abspath(os.path.join(root, sub, nm))
            if not folder.startswith(root + os.sep):
                raise ValueError("export folder escapes the output directory")
            os.makedirs(folder, exist_ok=True)
            hdr = it["hdr"].float().numpy()
            exr = os.path.join(folder, nm + ".exr")
            write_exr(exr, hdr)
            p, ev = prev.panel(it["hdr"], it["info"], 1024)
            write_png(os.path.join(folder, nm + "_preview.png"), p.numpy())
            tm = prev.tonemap(it["hdr"].double(), prev.auto_ev(it["hdr"])).float().numpy()
            write_png(os.path.join(folder, nm + "_ldr.png"), tm)
            script = os.path.join(folder, nm + "_houdini_dome.py")
            with open(script, "w", encoding="utf-8") as f:
                f.write(houdini_script(nm, exr, dome_rotate_y, 1.0, 0.0, lookdev_scene))
            H, W = hdr.shape[:2]
            manifest = {
                "name": nm, "format": "equirectangular (lat-long) float32 EXR, linear Rec.709",
                "size": [W, H], "convention": {
                    "elevation": "+90 top row, 0 middle row, -90 bottom row",
                    "azimuth": "0 at image centre, -180 left edge, +180 right edge",
                    "pole_axis": "+Y", "dome_rotate_y": dome_rotate_y},
                "display_exposure_ev": round(ev, 3), "info": it["info"],
                "files": {"exr": os.path.basename(exr), "preview": nm + "_preview.png",
                          "ldr": nm + "_ldr.png", "houdini": os.path.basename(script)},
            }
            with open(os.path.join(folder, nm + "_manifest.json"), "w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2)
            folders.append(folder)
        return {"ui": {"text": folders}, "result": ("\n".join(folders),)}


NODE_CLASS_MAPPINGS = {
    "VFXHdri_Prompt": HdriPrompt,
    "VFXHdri_Seamless360Model": Seamless360Model,
    "VFXHdri_Seamless360Decode": Seamless360Decode,
    "VFXHdri_LevelHorizon": LevelHorizon,
    "VFXHdri_PoleFix": PoleFix,
    "VFXHdri_LdrToHdr": LdrToHdr,
    "VFXHdri_Preview": HdriPreview,
    "VFXHdri_Export": ExportHdri,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "VFXHdri_Prompt": "HDRI Prompt",
    "VFXHdri_Seamless360Model": "Seamless 360 Model",
    "VFXHdri_Seamless360Decode": "Seamless 360 VAE Decode",
    "VFXHdri_LevelHorizon": "Level Horizon (Equirect)",
    "VFXHdri_PoleFix": "Pole Fix (Equirect)",
    "VFXHdri_LdrToHdr": "LDR to HDR (Sun)",
    "VFXHdri_Preview": "HDRI Preview (Balls)",
    "VFXHdri_Export": "Export HDRI (Houdini Karma)",
}
