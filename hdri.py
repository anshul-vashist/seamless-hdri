"""Equirectangular HDRI maths: sphere geometry, pole fix, LDR -> HDR, sun.

Conventions (all functions agree on them):
  * image is equirectangular (lat-long), H x W with W = 2H, rows top -> bottom
  * elevation  el = +90 deg at the top row, -90 deg at the bottom, 0 at the middle
  * azimuth    az = 0 at the image centre, -180 deg at the left edge, +180 at the right
  * Y up; direction = (cos el * sin az, sin el, -cos el * cos az): the image
    centre faces -Z.  (USD fixes only the pole axis of a dome light, not which
    way the centre faces; Houdini's dome rotation is exposed in the export.)
  * solid angle of a pixel is exact: (2 pi / W) * (sin el_top - sin el_bottom),
    so sums over the image integrate over the full sphere (4 pi).
"""
import math

import numpy as np
import torch

LUMA = (0.2126, 0.7152, 0.0722)


# ------------------------------------------------------------- colour
def srgb_to_linear(x):
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055).clamp(min=0) ** 2.4)


def linear_to_srgb(x):
    x = x.clamp(min=0)
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x.pow(1 / 2.4) - 0.055)


def luminance(x):
    return x[..., 0] * LUMA[0] + x[..., 1] * LUMA[1] + x[..., 2] * LUMA[2]


def _smoothstep(a, b, x):
    t = ((x - a) / max(b - a, 1e-9)).clamp(0, 1)
    return t * t * (3 - 2 * t)


# ------------------------------------------------------------- geometry
def angles(H, W, device="cpu", dtype=torch.float64):
    """Per-row elevation and per-column azimuth of pixel centres (radians)."""
    el = (0.5 - (torch.arange(H, device=device, dtype=dtype) + 0.5) / H) * math.pi
    az = ((torch.arange(W, device=device, dtype=dtype) + 0.5) / W - 0.5) * 2 * math.pi
    return el, az


def directions(H, W, device="cpu", dtype=torch.float64):
    el, az = angles(H, W, device, dtype)
    ce, se = torch.cos(el)[:, None], torch.sin(el)[:, None]
    sa, ca = torch.sin(az)[None, :], torch.cos(az)[None, :]
    return torch.stack([(ce * sa).expand(H, W), se.expand(H, W), (-ce * ca).expand(H, W)], -1)


def solid_angle(H, W, device="cpu", dtype=torch.float64):
    """Exact solid angle per pixel, shape H,1 (sums to 4 pi over the image)."""
    edges = (0.5 - torch.arange(H + 1, device=device, dtype=dtype) / H) * math.pi
    band = torch.sin(edges[:-1]) - torch.sin(edges[1:])
    return (band * (2 * math.pi / W))[:, None]


def dir_from_az_el(az_deg, el_deg):
    a, e = math.radians(az_deg), math.radians(el_deg)
    return (math.cos(e) * math.sin(a), math.sin(e), -math.cos(e) * math.cos(a))


def az_el_from_dir(d):
    x, y, z = (float(v) for v in d)
    n = math.sqrt(x * x + y * y + z * z) + 1e-12
    el = math.degrees(math.asin(max(-1.0, min(1.0, y / n))))
    az = math.degrees(math.atan2(x, -z))
    return az, el


def az_el_to_pixel(az_deg, el_deg, H, W):
    u = (az_deg / 360.0 + 0.5) % 1.0
    v = 0.5 - el_deg / 180.0
    return v * H - 0.5, u * W - 0.5     # row, col (pixel-centre coordinates)


# ------------------------------------------------------------- pole fix
def pole_fix(img, softness=1.5):
    """Band-limit every row to what the sphere can carry at its latitude.

    A row at elevation el is a circle of circumference cos(el) relative to the
    equator, yet the image gives it the full W pixels.  Detail a generator
    paints there at pixel scale is squeezed into a pinch / swirl at the poles.
    Each row is low-passed around the circle with a cutoff proportional to
    cos(el) (4th-order Butterworth, periodic by construction): the equator is
    untouched (gain at Nyquist 0.96 for softness 1.5), detail fades toward the
    poles, and the pole rows collapse to their mean colour - one point, as on
    the sphere.  Row means and the left/right wrap are preserved exactly.
    img: H,W,C.
    """
    H, W, C = img.shape
    el, _ = angles(H, W, img.device)
    f = torch.fft.rfft(img.permute(2, 0, 1).double(), dim=-1)            # C,H,K
    k = torch.arange(f.shape[-1], device=img.device, dtype=torch.float64)
    kc = (W / 2.0) * softness * torch.cos(el).clamp(min=1e-9)            # H
    att = 1.0 / (1.0 + (k[None, :] / kc[:, None]) ** 8)
    out = torch.fft.irfft(f * att[None], n=W, dim=-1)
    return out.permute(1, 2, 0).to(img.dtype)


def pole_variation(img, deg=3.0):
    """Mean azimuthal std of the rows within `deg` of each pole (pinch measure)."""
    H = img.shape[0]
    n = max(1, int(round(H * deg / 180.0)))
    L = luminance(img.float())
    return float(L[:n].std(1).mean()), float(L[-n:].std(1).mean())


def _rank(delta, tol=1e-6):
    """% of interior pairs less continuous than the wrap; ties count half
    (a perfectly flat band, e.g. a clean CG sky, ties everywhere -> 50 %)."""
    less = (delta > tol).float()
    tie = (delta.abs() <= tol).float()
    return round(float((less + 0.5 * tie).mean() * 100), 1)


def wrap_seam(img, bands=4):
    """Seam at the back of the dome (left edge meets right edge), measured
    per latitude band against that band's own neighbouring column pairs:

      structure - correlation of the wrap column pair (broken shapes, lines)
      step      - mean absolute difference across the wrap (colour / brightness jump,
                  which correlation cannot see)

    Each is a percentile: % of interior pairs that are LESS continuous than the
    wrap.  Under 1 % in any band = the wrap is an outlier = a visible seam.
    Bands matter: over the full height every column pair of a panorama is
    dominated by the same sky-to-ground gradient, which hides the seam."""
    from .seamless import _line_corr
    x = img.float()[..., :3]
    L = (x * torch.tensor(LUMA, device=x.device, dtype=x.dtype)).sum(-1)
    H = L.shape[0]
    st, sp = [], []
    for b in range(bands):
        M = L[b * H // bands:(b + 1) * H // bands].T          # W lines (columns)
        c = _line_corr(M)
        st.append(_rank(c[-1] - c[:-1]))
        d = (torch.roll(M, -1, 0) - M).abs().mean(1)
        sp.append(_rank(d[:-1] - d[-1]))
    worst = min(st + sp)
    return {"structure": st, "step": sp, "worst": worst, "visible": worst < 1.0}


# ------------------------------------------------------------- horizon
def detect_horizon(img, lo=-35.0, hi=15.0):
    """Elevation (deg) of the sky/ground boundary: the row where the row-mean
    luminance and blueness change fastest, searched between `lo` and `hi`.
    A generated panorama often drops its horizon below the middle row; a real
    camera's equirect has it at 0."""
    x = img.double()[..., :3]
    H = x.shape[0]
    el = 90.0 - (torch.arange(H, dtype=torch.float64) + 0.5) * 180.0 / H
    k = max(3, (H // 110) | 1)
    ker = torch.ones(1, 1, k, dtype=torch.float64) / k

    def smooth(v):
        return torch.nn.functional.conv1d(
            torch.nn.functional.pad(v[None, None], (k // 2, k // 2), mode="replicate"), ker)[0, 0]

    Lm = smooth(luminance(x).mean(1))
    Bm = smooth((x[..., 2] - x[..., 0]).mean(1))
    g = torch.gradient(Lm)[0].abs() + torch.gradient(Bm)[0].abs()
    g = torch.where((el > lo) & (el < hi), g, torch.full_like(g, -1.0))
    return float(el[int(g.argmax())])


def level_horizon(img, horizon_deg):
    """Remap rows so elevation `horizon_deg` lands on 0 and the poles stay put
    (piecewise linear in elevation, linear row interpolation; columns and the
    left/right wrap are untouched)."""
    H = img.shape[0]
    h = float(horizon_deg)
    e_new = 90.0 - (torch.arange(H, dtype=torch.float64) + 0.5) * 180.0 / H
    e_src = torch.where(e_new >= 0, h + (90.0 - h) * e_new / 90.0, h + (90.0 + h) * e_new / 90.0)
    r = ((90.0 - e_src) * H / 180.0 - 0.5).clamp(0, H - 1)
    r0 = r.floor().long()
    r1 = (r0 + 1).clamp(max=H - 1)
    t = (r - r0.double()).to(img.dtype)[:, None, None]
    return img[r0] * (1 - t) + img[r1] * t


# ------------------------------------------------------------- sun
def _blur_rows_cols(L, r):
    """Box blur, wrapping in x, clamped in y (radius r pixels)."""
    if r <= 0:
        return L
    k = 2 * r + 1
    x = torch.nn.functional.pad(L[None, None], (r, r, 0, 0), mode="circular")
    x = torch.nn.functional.pad(x, (0, 0, r, r), mode="replicate")
    return torch.nn.functional.avg_pool2d(x, k, stride=1)[0, 0]


def detect_sun(ldr, min_peak=0.8, min_aureole=0.15, min_score=0.01, work_width=1024):
    """Find the sun in a LEVELLED LDR sRGB equirect (H,W,3, 0..1), or None.

    Snow, white clouds and horizon haze are as bright as a sun in an LDR
    image, and a generated sun is not always clipped, so brightness alone
    decides nothing.  A sun leaves two marks a bright surface does not:

      aureole   the sky around it keeps getting darker far out:
                mean sky luminance 8-12 deg away minus 40-60 deg away
                (snow: drops at its edge, then flat; overcast: flat)
      standout  it is brighter than the sky at its own elevation 20-40 deg
                to either side (a glowing horizon band is not)

    Candidates are local maxima (5 deg) of luminance >= min_peak above -3 deg
    elevation.  score = aureole x standout; the best candidate is the sun if
    aureole >= min_aureole and score >= min_score.  Calibration (measured):
    suns 0.21-0.27, snow patches <= 0.12 (also low in a sky that brightens
    toward the horizon), overcast <= 0.05.  Few images - use sun_mode
    "manual" to override.  Runs on a copy at most
    `work_width` wide (0.35 deg per pixel at 1024).
    Returns {"azimuth","elevation","peak","aureole","standout","score",
             "core_radius_deg","color"}.
    """
    H0, W0 = ldr.shape[:2]
    x = ldr.double()[..., :3]
    if W0 > work_width:
        f = W0 // work_width
        x = torch.nn.functional.avg_pool2d(x.permute(2, 0, 1)[None], f)[0].permute(1, 2, 0)
    H, W = x.shape[:2]
    Lt = luminance(x)
    L = Lt.numpy()
    el_r, az_r = angles(H, W)
    el = el_r.numpy()[:, None]
    az = az_r.numpy()[None, :]
    Lb = _blur_rows_cols(Lt, 1)
    r5 = max(1, int(round(W * 5.0 / 360.0)))
    p = torch.nn.functional.pad(Lb[None, None], (r5, r5, 0, 0), mode="circular")
    p = torch.nn.functional.pad(p, (0, 0, r5, r5), mode="replicate")
    mx = torch.nn.functional.max_pool2d(p, 2 * r5 + 1, stride=1)[0, 0]
    cand = torch.nonzero((Lb >= mx - 1e-12) & (Lb >= min_peak) & (el_r[:, None] > math.radians(-3.0)))
    if cand.numel() == 0:
        return None
    # brightest first; 5-deg suppression below keeps one candidate per bright
    # patch (a clipped cloud is a plateau: every pixel of it is a local max)
    cand = cand[Lb[cand[:, 0], cand[:, 1]].argsort(descending=True)]
    D = directions(H, W)
    Dn = D.numpy()
    dw = solid_angle(H, W).numpy().repeat(W, 1)
    sky = np.broadcast_to(el > 0, L.shape)
    best = None
    seen = []
    for i, j in cand.tolist():
        d0 = D[i, j]
        if any(float((d0 * t).sum()) > math.cos(math.radians(5.0)) for t in seen):
            continue
        if len(seen) >= 40:
            break
        seen.append(d0)
        v = float(Lb[i, j])
        ang = (D @ d0).clamp(-1, 1).acos().numpy()
        r1 = sky & (ang > math.radians(8)) & (ang < math.radians(12))
        r2 = sky & (ang > math.radians(40)) & (ang < math.radians(60))
        daz = np.abs(((az - az_r[j].item() + math.pi) % (2 * math.pi)) - math.pi)
        side = (np.abs(el - el_r[i].item()) < math.radians(2.0)) & (daz > math.radians(20)) & (daz < math.radians(40))
        if r1.sum() < 4 or r2.sum() < 4 or side.sum() < 4:
            continue
        aureole = float(L[r1].mean() - L[r2].mean())
        standout = float(v - L[side].mean())
        score = max(aureole, 0.0) * max(standout, 0.0)
        if best is None or score > best["score"]:
            best = {"score": score, "aureole": aureole, "standout": standout, "v": v, "ang": ang}
    if best is None or best["aureole"] < min_aureole or best["score"] < min_score:
        return None
    ang, v = best["ang"], best["v"]
    core = (ang < math.radians(8.0)) & (L >= 0.97 * v)
    om = float(dw[core].sum())
    d = (Dn * (core * dw)[..., None]).sum((0, 1))
    d = d / (math.sqrt(float((d * d).sum())) + 1e-12)
    azs, els = az_el_from_dir(d)
    rad = math.sqrt(om / math.pi)
    lin = srgb_to_linear(x).numpy()
    ring = (ang > 2 * rad) & (ang < 5 * rad) & (L > 0.5) & ~core
    col = lin[ring].mean(0).tolist() if ring.sum() > 8 else [1.0, 0.96, 0.9]
    return {"azimuth": round(azs, 2), "elevation": round(els, 2), "peak": round(v, 3),
            "aureole": round(best["aureole"], 3), "standout": round(best["standout"], 3),
            "score": round(best["score"], 4), "core_radius_deg": round(math.degrees(rad), 2),
            "color": col}


def _sun_color(col, saturation=0.5):
    c = torch.as_tensor(col, dtype=torch.float64).clamp(min=1e-6)
    c = c / float(luminance(c))
    c = 1.0 + saturation * (c - 1.0)            # keep the tint, avoid a neon sun
    return c / float(luminance(c))


def horizontal_irradiance(hdr, up=True):
    """Luminance irradiance on a horizontal plane facing up (or down)."""
    H, W = hdr.shape[:2]
    D = directions(H, W, hdr.device)
    cosv = D[..., 1].clamp(min=0) if up else (-D[..., 1]).clamp(min=0)
    return float((luminance(hdr.double()) * cosv * solid_angle(H, W, hdr.device)).sum())


def sun_disc_weight(H, W, az_deg, el_deg, radius_deg, device="cpu"):
    D = directions(H, W, device)
    s = torch.tensor(dir_from_az_el(az_deg, el_deg), dtype=torch.float64, device=device)
    ang = torch.acos((D * s).sum(-1).clamp(-1, 1))
    r = math.radians(radius_deg)
    return 1.0 - _smoothstep(0.75 * r, 1.25 * r, ang)


def inject_sun(hdr, az_deg, el_deg, ratio=6.0, radius_deg=1.0, color=(1.0, 0.96, 0.9)):
    """Add a sun disc whose direct NORMAL irradiance is `ratio` x the diffuse
    sky irradiance on a horizontal plane (DNI / DHI, the meteorological pair):
    clear day ~6-10, golden hour ~4-8, hazy 1-3.  Defined for any elevation,
    including a sun on the horizon.  Returns (hdr, info)."""
    H, W = hdr.shape[:2]
    dw = solid_angle(H, W, hdr.device)
    w = sun_disc_weight(H, W, az_deg, el_deg, radius_deg, hdr.device)
    dhi = horizontal_irradiance(hdr)
    om = float((w * dw).sum())                     # effective solid angle of the disc
    L_sun = ratio * dhi / max(om, 1e-12)
    c = _sun_color(color).to(hdr.device)
    out = hdr.double() + (w * L_sun)[..., None] * c
    dni = float((w * L_sun * dw).sum())
    s = torch.tensor(dir_from_az_el(az_deg, el_deg), dtype=torch.float64)
    info = {"sun_radiance": round(L_sun, 3), "dhi": round(dhi, 5), "dni": round(dni, 5),
            "measured_ratio": round(dni / max(dhi, 1e-12), 4),
            "direct_on_horizontal": round(dni * max(float(s[1]), 0.0), 5)}
    return out.to(hdr.dtype), info


# ------------------------------------------------------------- LDR -> HDR
def expand_highlights(ldr, threshold=0.8, highlight_ev=3.0):
    """Linearise and lift the brightest parts back toward real light levels.
    A pixel at sRGB luminance >= 1 is raised by `highlight_ev` stops, a pixel
    below `threshold` is untouched, smooth in between; hue is preserved."""
    lin = srgb_to_linear(ldr.double().clamp(0, 1))
    s = _smoothstep(threshold, 1.0, luminance(ldr.double().clamp(0, 1)))
    return lin * torch.pow(2.0, highlight_ev * s * s)[..., None]


def to_hdr(ldr, threshold=0.8, highlight_ev=3.0, sun_mode="auto", sun_azimuth=0.0,
           sun_elevation=35.0, sun_ratio=6.0, sun_radius=1.0, exposure_ev=0.0):
    """LDR sRGB equirect (H,W,3) -> linear HDR equirect + info dict."""
    ldr = ldr[..., :3].double().clamp(0, 1)
    hdr = expand_highlights(ldr, threshold, highlight_ev)
    info = {"sun_mode": sun_mode, "sun": None}
    sun = None
    if sun_mode == "auto":
        sun = detect_sun(ldr)
        if sun is None:
            info["note"] = "no sun found (no bright spot with an aureole): treated as overcast / sunless"
    elif sun_mode == "manual":
        sun = {"azimuth": float(sun_azimuth), "elevation": float(sun_elevation),
               "color": [1.0, 0.96, 0.9], "peak": None}
    if sun is not None and sun_ratio > 0:
        if sun["elevation"] < 0.5:                    # keep the light above the ground plane
            sun["elevation_detected"] = sun["elevation"]
            sun["elevation"] = 0.5
        hdr, sinfo = inject_sun(hdr, sun["azimuth"], sun["elevation"], sun_ratio, sun_radius,
                                sun["color"])
        sun.update(sinfo)
        sun["radius_deg"] = sun_radius
        H, W = hdr.shape[:2]
        sun["pixel"] = [round(v, 1) for v in az_el_to_pixel(sun["azimuth"], sun["elevation"], H, W)]
        sun["u"] = round((sun["azimuth"] / 360.0 + 0.5) % 1.0, 4)
        info["sun"] = sun
    hdr = hdr * (2.0 ** exposure_ev)
    info["stats"] = stats(hdr)
    return hdr.float(), info


def stats(hdr):
    L = luminance(hdr.double()).flatten()
    q = torch.quantile(L[:: max(1, L.numel() // 200000)], torch.tensor([0.01, 0.5], dtype=torch.float64))
    peak = float(L.max())
    return {"peak": round(peak, 3), "median": round(float(q[1]), 5),
            "dynamic_range_stops": round(math.log2(peak / max(float(q[0]), 1e-6)), 2),
            "irradiance_up": round(horizontal_irradiance(hdr, True), 5),
            "irradiance_down": round(horizontal_irradiance(hdr, False), 5)}


# ------------------------------------------------------------- irradiance
def downsample(hdr, h=32):
    """Solid-angle-weighted block average to h x 2h (energy preserving)."""
    H, W = hdr.shape[:2]
    fy, fx = H // h, W // (2 * h)
    dw = solid_angle(H, W, hdr.device).expand(H, W)
    num = (hdr.double()[..., :3] * dw[..., None])[: h * fy, : 2 * h * fx]
    num = num.reshape(h, fy, 2 * h, fx, 3).sum((1, 3))
    den = dw[: h * fy, : 2 * h * fx].reshape(h, fy, 2 * h, fx).sum((1, 3))
    return num / den[..., None]


def irradiance(hdr, normals, h=32):
    """Exact cosine-weighted irradiance E(n) = sum L max(0, n.w) dw on a
    downsampled environment.  normals: N,3 -> N,3.  No SH ringing, so a small
    intense sun gives a correct terminator and a correct shadow side."""
    small = downsample(hdr, h)
    hs, ws = small.shape[:2]
    D = directions(hs, ws, hdr.device).reshape(-1, 3)
    Ldw = (small * solid_angle(hs, ws, hdr.device)[..., None]).reshape(-1, 3)
    cosv = (normals.double() @ D.T).clamp(min=0)
    return cosv @ Ldw


def irradiance_brute(hdr, n):
    """Full-resolution reference for a single normal."""
    H, W = hdr.shape[:2]
    D = directions(H, W, hdr.device)
    cosv = (D * torch.as_tensor(n, dtype=torch.float64)).sum(-1).clamp(min=0)
    return (hdr.double()[..., :3] * (cosv * solid_angle(H, W, hdr.device))[..., None]).sum((0, 1))
