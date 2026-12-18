"""Previews of an HDR equirect: tone-mapped panorama, exposure brackets,
chrome ball and 18% grey ball - the two balls every lighter checks first."""
import math

import torch

from . import hdri


def aces(x):
    """Narkowicz ACES filmic fit, linear -> display-linear 0..1."""
    x = x.clamp(min=0)
    return ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0, 1)


def tonemap(hdr, ev=0.0):
    return hdri.linear_to_srgb(aces(hdr * (2.0 ** ev))).clamp(0, 1)


def auto_ev(hdr):
    """Exposure that puts an 18% grey card facing up at mid-grey on screen."""
    e = max(hdri.horizontal_irradiance(hdr, True), 1e-6)
    grey = 0.18 * e / math.pi
    return math.log2(0.18 / grey)


def resize(img, h, w):
    x = img.permute(2, 0, 1)[None].float()
    x = torch.nn.functional.interpolate(x, size=(h, w), mode="area" if h < img.shape[0] else "bilinear",
                                        align_corners=None if h < img.shape[0] else False)
    return x[0].permute(1, 2, 0)


def sample(hdr, dirs):
    """Bilinear lookup of the equirect in world directions (wraps in azimuth)."""
    H, W = hdr.shape[:2]
    d = dirs.double()
    el = torch.asin(d[..., 1].clamp(-1, 1))
    az = torch.atan2(d[..., 0], -d[..., 2])
    fy = (0.5 - el / math.pi) * H - 0.5
    fx = (az / (2 * math.pi) + 0.5) * W - 0.5
    y0 = torch.floor(fy)
    x0 = torch.floor(fx)
    ty = (fy - y0)[..., None]
    tx = (fx - x0)[..., None]
    y0 = y0.long()
    x0 = x0.long()
    y1 = (y0 + 1).clamp(0, H - 1)
    y0 = y0.clamp(0, H - 1)
    x1 = (x0 + 1) % W
    x0 = x0 % W
    h = hdr.double()
    return ((h[y0, x0] * (1 - tx) + h[y0, x1] * tx) * (1 - ty)
            + (h[y1, x0] * (1 - tx) + h[y1, x1] * tx) * ty)


def balls(hdr, size=384):
    """Chrome ball and 18% grey ball, camera on +Z looking down -Z (it sees
    the image centre behind the balls).  Returns two linear H,W,3 images."""
    t = (torch.arange(size, dtype=torch.float64) + 0.5) / size * 2 - 1
    yy, xx = torch.meshgrid(-t, t, indexing="ij")
    r2 = xx * xx + yy * yy
    inside = r2 <= 1
    n = torch.stack([xx, yy, torch.sqrt((1 - r2).clamp(min=0))], -1)
    v = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float64)
    refl = v - 2 * (n * v).sum(-1, keepdim=True) * n
    chrome = sample(hdr, refl) * 0.9                       # 90% reflective chrome
    E = hdri.irradiance(hdr, n.reshape(-1, 3)).reshape(size, size, 3)
    grey = 0.18 * E / math.pi
    bg = torch.full((size, size, 3), 0.0, dtype=torch.float64)
    m = inside[..., None]
    return torch.where(m, chrome, bg), torch.where(m, grey, bg)


def mark_sun(img, info, color=(1.0, 0.25, 0.1)):
    """Draw a ring around the sun position on a display image (in place copy)."""
    sun = info.get("sun") if info else None
    if not sun:
        return img
    H, W = img.shape[:2]
    r, c = hdri.az_el_to_pixel(sun["azimuth"], sun["elevation"], H, W)
    yy = torch.arange(H, dtype=torch.float64)[:, None]
    xx = torch.arange(W, dtype=torch.float64)[None, :]
    dx = torch.remainder(xx - c + W / 2, W) - W / 2
    d = torch.sqrt((yy - r) ** 2 + dx ** 2)
    rad = max(6.0, W / 60)
    ring = ((d > rad) & (d < rad + max(2.0, W / 400)))[..., None]
    out = img.clone()
    return torch.where(ring, torch.tensor(color, dtype=out.dtype), out)


def panel(hdr, info=None, width=1024):
    """Contact sheet: panorama at auto exposure (sun ringed), the same
    panorama 4 and 8 stops darker (what survives is real HDR range), chrome
    and grey ball."""
    ev = auto_ev(hdr)
    pano = resize(hdr.float(), width // 2, width).double()
    top = mark_sun(tonemap(pano, ev), info)
    small = resize(hdr.float(), width // 4, width // 2).double()
    brk = torch.cat([tonemap(small, ev - 4), tonemap(small, ev - 8)], 1)
    ch, gr = balls(hdr, width // 2)
    bl = torch.cat([tonemap(ch, ev), tonemap(gr, ev)], 1)
    return torch.cat([top, brk, bl], 0).float(), ev


def offset_half_x(img):
    return torch.roll(img, img.shape[1] // 2, 1)
