"""Offline checks for vfx_hdrigen (no diffusion model needed).

Run with the ComfyUI venv:  venv\\Scripts\\python.exe custom_nodes\\vfx_hdrigen\\tests\\test_hdrigen.py
Every check compares against an exact answer (analytic integral, known
position, or an independent full-resolution computation).
"""
import math
import os
import struct
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
COMFY = os.path.dirname(os.path.dirname(PACK))
sys.path.insert(0, COMFY)
sys.path.insert(0, os.path.dirname(PACK))

import folder_paths                                   # noqa: E402
import vfx_hdrigen as pack                            # noqa: E402
from vfx_hdrigen import hdri                          # noqa: E402
from vfx_hdrigen import preview as prev               # noqa: E402
from vfx_hdrigen import seamless as sl                # noqa: E402
from vfx_hdrigen.houdini import houdini_script        # noqa: E402
from vfx_hdrigen.io_utils import write_exr            # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name + ("  " + detail if detail else ""))


def sky(H=256, seed=0, sun=None, clip=True, horizon=0.0, snow=None):
    """Synthetic LDR sRGB equirect: blue gradient sky, textured ground below
    `horizon` deg, optional sun (az, el, radius_deg) with a clipped core and an
    aureole that fades over ~40 deg, optional snow patch (az, el, radius_deg):
    a clipped white disc with no aureole."""
    W = 2 * H
    el, az = hdri.angles(H, W)
    e = el[:, None].expand(H, W)
    g = torch.Generator().manual_seed(seed)
    noise = torch.rand(H, W, generator=g, dtype=torch.float64)
    skyc = torch.stack([0.35 + 0.3 * (1 - e.clamp(0, 1)), 0.5 + 0.25 * (1 - e.clamp(0, 1)),
                        0.8 + 0.1 * (1 - e.clamp(0, 1))], -1)
    ground = torch.stack([0.35 + 0.15 * noise, 0.3 + 0.12 * noise, 0.25 + 0.1 * noise], -1)
    img = torch.where((e > math.radians(horizon))[..., None], skyc, ground)
    D = hdri.directions(H, W)
    if sun is not None:
        w = hdri.sun_disc_weight(H, W, sun[0], sun[1], sun[2])
        s = torch.tensor(hdri.dir_from_az_el(sun[0], sun[1]), dtype=torch.float64)
        ang = (D @ s).clamp(-1, 1).acos()
        aureole = 0.45 * torch.exp(-ang / math.radians(14.0)) * (e > math.radians(horizon))
        img = img + (w * 1.5 + aureole)[..., None]
    if snow is not None:
        img = torch.where((hdri.sun_disc_weight(H, W, *snow) > 0.5)[..., None], torch.ones_like(img), img)
    return img.clamp(0, 1) if clip else img


def read_exr(path):
    """Minimal reader for the uncompressed float32 scanline EXRs written here."""
    b = open(path, "rb").read()
    p = 8
    chans, box = [], None
    while b[p] != 0:
        e = b.index(b"\0", p); name = b[p:e].decode(); p = e + 1
        e = b.index(b"\0", p); p = e + 1
        size = struct.unpack("<i", b[p:p + 4])[0]; p += 4
        data = b[p:p + size]; p += size
        if name == "channels":
            q = 0
            while data[q] != 0:
                e = data.index(b"\0", q); chans.append(data[q:e].decode()); q = e + 1 + 16
        if name == "dataWindow":
            box = struct.unpack("<iiii", data)
    p += 1
    W, H = box[2] + 1, box[3] + 1
    p += 8 * H
    out = np.zeros((H, len(chans), W), np.float32)
    for y in range(H):
        p += 8
        out[y] = np.frombuffer(b[p:p + 4 * W * len(chans)], "<f4").reshape(len(chans), W)
        p += 4 * W * len(chans)
    order = {c: i for i, c in enumerate(chans)}
    return np.stack([out[:, order[c], :] for c in ("R", "G", "B")], -1)


# 1 geometry -------------------------------------------------------------
H, W = 128, 256
tot = float(hdri.solid_angle(H, W).sum() * W)
check("solid angle sums to 4 pi", abs(tot - 4 * math.pi) < 1e-9, f"{tot:.9f}")
worst = 0.0
for a, e in [(0, 0), (90, 10), (-135, 45), (179, -60), (12.5, 88)]:
    a2, e2 = hdri.az_el_from_dir(hdri.dir_from_az_el(a, e))
    worst = max(worst, abs(((a2 - a + 180) % 360) - 180), abs(e2 - e))
check("azimuth/elevation round trip", worst < 1e-6, f"max err {worst:.1e} deg")
D = hdri.directions(H, W)
cz = D[H // 2, W // 2]
check("image centre faces -Z, top row is +Y", cz[2] < -0.99 and D[0, 0, 1] > 0.99,
      f"centre {cz.numpy().round(3)}")

# 2 seamless in x only ---------------------------------------------------
def edge_blind(x, *_, **__):
    """Stand-in 'model': 6 passes of a 3x3 blur with ZERO padding - it cannot
    see across any border, like a transformer that never saw the wrap."""
    k = torch.ones(1, 1, 3, 3) / 9
    y = x
    for _ in range(6):
        y = torch.nn.functional.conv2d(y.reshape(-1, 1, *y.shape[-2:]), k, padding=1).reshape(y.shape)
    return y


def truth(x):
    k = torch.ones(1, 1, 3, 3) / 9
    y = x
    for _ in range(6):
        z = torch.nn.functional.pad(y.reshape(-1, 1, *y.shape[-2:]), (1, 1, 0, 0), mode="circular")
        z = torch.nn.functional.pad(z, (0, 0, 1, 1))
        y = torch.nn.functional.conv2d(z, k).reshape(y.shape)
    return y


x = torch.rand(1, 4, 32, 64, generator=torch.Generator().manual_seed(3))
wrap = sl.make_seamless_wrapper("blend4", 0, "x")
got = wrap(lambda inp, t, **c: edge_blind(inp), {"input": x, "timestep": torch.tensor([0.5]), "c": {}})
err = float((got - truth(x)).abs().max())
plain = float((edge_blind(x) - truth(x)).abs().max())
check("360 blend == model that truly wraps left-right", err < 1e-5, f"max err {err:.1e} (plain {plain:.3f})")

# 3 pole fix -------------------------------------------------------------
noise = torch.rand(256, 512, 3, generator=torch.Generator().manual_seed(5))
fixed = hdri.pole_fix(noise, 1.5)
def beyond_sphere(img, factor=2.0):
    """Azimuthal energy, in rows within 10 deg of a pole, at frequencies above
    `factor` x what a ring of that latitude can carry (cos(el) x W/2)."""
    Hh, Ww = img.shape[:2]
    el, _ = hdri.angles(Hh, Ww)
    F = torch.fft.rfft(img.double().permute(2, 0, 1), dim=-1).abs() ** 2
    k = torch.arange(F.shape[-1], dtype=torch.float64)
    mask = (k[None, :] > factor * torch.cos(el)[:, None] * Ww / 2) & (el.abs() > math.radians(80))[:, None]
    return float((F * mask).sum())


e0, e1 = beyond_sphere(noise), beyond_sphere(fixed)
check("pole detail the sphere cannot carry is removed", e1 < 0.01 * e0, f"energy kept {e1 / e0:.2e}")
eq = slice(120, 136)
rel = float((fixed[eq] - noise[eq]).pow(2).mean().sqrt() / (noise[eq] - noise[eq].mean()).pow(2).mean().sqrt())
check("equator detail kept (white noise, worst case)", rel < 0.15, f"relative change {rel:.3f}")
mean_err = float((fixed.mean(1) - noise.mean(1)).abs().max())
check("row means preserved", mean_err < 1e-6, f"{mean_err:.1e}")

good = sky(256, seed=2).float()
broken = good.clone(); broken[:, : good.shape[1] // 2] *= 0.9     # colour step at the back seam
roll = torch.roll(good, 37, 1)                                    # shape break at the back seam
roll[:, :37] = torch.flip(roll[:, :37], [0])
sg, sb, sr = hdri.wrap_seam(good), hdri.wrap_seam(broken), hdri.wrap_seam(roll)
check("back seam check: clean passes, colour step and broken shape flagged",
      not sg["visible"] and sb["visible"] and sr["visible"],
      f"worst {sg['worst']} / {sb['worst']} / {sr['worst']}")

# 4 horizon + sun detection ----------------------------------------------
low = sky(256, seed=4, horizon=-12.0)
h = hdri.detect_horizon(low)
lev = hdri.detect_horizon(hdri.level_horizon(low, h))
check("dropped horizon found and levelled to 0", abs(h + 12.0) < 1.5 and abs(lev) < 1.5,
      f"found {h:+.1f} (true -12.0), after levelling {lev:+.1f}")
img = sky(256, sun=(40.0, 25.0, 2.0), snow=(-100.0, 12.0, 4.0))
s = hdri.detect_sun(img)
ok = s is not None and abs(s["azimuth"] - 40) < 1.5 and abs(s["elevation"] - 25) < 1.5
check("sun found, clipped snow patch ignored", ok, f"{s and (s['azimuth'], s['elevation'], s['score'])} (true 40, 25)")
clouds = sky(256, sun=(-60.0, 25.0, 1.5))
for k in range(12):        # clipped cloud plateaus: hundreds of tied 'local maxima', all as bright as the sun
    clouds = torch.where((hdri.sun_disc_weight(256, 512, 40.0 + 12.0 * k, 20.0 + (k % 3) * 8.0, 4.0) > 0.5)[..., None],
                         torch.ones_like(clouds), clouds)
s2 = hdri.detect_sun(clouds)
check("sun still a candidate when clipped clouds fill the brightness ranking",
      s2 is not None and abs(s2["azimuth"] + 60) < 2 and abs(s2["elevation"] - 25) < 2,
      f"{s2 and (s2['azimuth'], s2['elevation'])} (true -60, 25)")
check("snow alone is not a sun", hdri.detect_sun(sky(256, snow=(-100.0, 12.0, 4.0))) is None)
check("no sun in an overcast sky", hdri.detect_sun(sky(256) * 0.85 + 0.1) is None)

# 5 sun energy (DNI / DHI) -----------------------------------------------
worst = 0.0
base = hdri.expand_highlights(sky(256), 0.8, 3.0)
for el in (1.0, 35.0, 70.0):
    out, info = hdri.inject_sun(base, -60.0, el, 6.0, 1.0)
    dhi = hdri.horizontal_irradiance(base)
    # independent: direct normal irradiance = integral of the added radiance over the sphere
    dni = float((hdri.luminance(out - base) * hdri.solid_angle(*base.shape[:2])).sum())
    worst = max(worst, abs(dni / dhi - 6.0) / 6.0, abs(info["measured_ratio"] - 6.0) / 6.0)
check("DNI/DHI delivered at low, mid and high sun", worst < 0.005, f"worst rel err {worst:.2e} (target 6.0)")

# 6 highlight expansion --------------------------------------------------
ramp = torch.linspace(0, 1, 101, dtype=torch.float64)[:, None, None].expand(101, 1, 3)
ex = hdri.expand_highlights(ramp, 0.8, 3.0)[:, 0, 0]
lin = hdri.srgb_to_linear(ramp)[:, 0, 0]
check("below threshold untouched, white lifted 3 stops",
      float((ex[:80] - lin[:80]).abs().max()) < 1e-12 and abs(float(ex[-1]) - 8.0) < 1e-9,
      f"white -> {float(ex[-1]):.3f}")

# 7 irradiance -----------------------------------------------------------
c = 0.7
uni = torch.full((128, 256, 3), c, dtype=torch.float64)
E = hdri.irradiance(uni, torch.tensor([[0.0, 1.0, 0.0], [0.3, -0.5, 0.81]]))
check("uniform sky: irradiance = pi x radiance (<0.5%)", float((E / (math.pi * c) - 1).abs().max()) < 0.005,
      f"{float(E[0, 0]):.6f} vs {math.pi * c:.6f}")
hdr, _ = hdri.to_hdr(sky(256, sun=(30.0, 40.0, 1.5)), sun_mode="auto", sun_ratio=6.0)
worst = 0.0
for n in ([0, 1, 0], [0.5, 0.5, -0.707], [-0.6, 0.2, 0.77], [0, -1, 0]):
    nn = torch.tensor(n, dtype=torch.float64); nn = nn / nn.norm()
    fast = hdri.irradiance(hdr, nn[None])[0]
    ref = hdri.irradiance_brute(hdr, nn)
    worst = max(worst, float(((fast - ref).abs() / ref.abs().clamp(min=1e-3)).max()))
check("fast irradiance vs full-res integral (with sun)", worst < 0.03, f"worst rel err {worst:.3%}")

# 8 lookdev balls --------------------------------------------------------
ch, gr = prev.balls(uni, 64)
mid = ch[32, 32]
check("chrome ball = 0.9 x environment, grey ball = 0.18 x radiance",
      abs(float(mid[0]) - 0.9 * c) < 1e-9 and abs(float(gr[32, 32, 0]) / (0.18 * c) - 1) < 0.005,
      f"chrome {float(mid[0]):.4f} grey {float(gr[32, 32, 0]):.5f}")

# 9 EXR keeps HDR values -------------------------------------------------
tmp = tempfile.mkdtemp()
p = os.path.join(tmp, "t.exr")
write_exr(p, hdr.numpy())
back = read_exr(p)
check("EXR round trip keeps values above 1", np.array_equal(back, hdr.numpy().astype(np.float32))
      and float(back.max()) > 100, f"peak {float(back.max()):.1f}")

# 10 houdini script runs (against a stand-in hou) ------------------------
import types   # noqa: E402
src = houdini_script("t", "C:/x/t.exr", 30.0)
stub = {"hou": types.ModuleType("hou"), "voptoolutils": types.ModuleType("voptoolutils")}
saved = {k: sys.modules.get(k) for k in stub}
sys.modules.update(stub)
try:
    ns = {"__name__": "check"}
    exec(src, ns)            # executes the module body, including the CFG literal
    cfg = ns["CFG"]
    okc = cfg["lookdev"] is True and cfg["exr"] == "C:/x/t.exr" and cfg["rotate_y"] == 30.0 and callable(ns["build"])
except Exception as e:   # noqa: BLE001
    okc, cfg = False, repr(e)
finally:
    for k, v in saved.items():
        if v is None:
            sys.modules.pop(k, None)
        else:
            sys.modules[k] = v
check("Houdini script executes, settings read back exactly", okc, str(cfg)[:80])

# 11 nodes end to end ----------------------------------------------------
folder_paths.set_output_directory(tmp)
img = sky(256, sun=(-20.0, 30.0, 2.0), horizon=-8.0).float()[None]
lv, rep0 = pack.LevelHorizon().run(img, "auto", 0.0)
im, off, rep = pack.PoleFix().run(lv, 1.5, True)
h, pv, rep2 = pack.LdrToHdr().run(im, "auto", 6.0, 1.0, 0, 35, 3.0, 0.8, 0.0)
panel, rep3 = pack.HdriPreview().run(h, 512)
res = pack.ExportHdri().run(h, "unit", "hdri", True, 0.0)
folder = res["result"][0]
files = sorted(os.listdir(folder))
check("nodes run end to end and export 5 files", len(files) == 5 and panel.shape[-1] == 3,
      ", ".join(files))
print(rep0)
print(rep.splitlines()[0])
print(rep2)

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
