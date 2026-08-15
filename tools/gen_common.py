"""Shared procedural-image helpers for the Abyssal asset generator.

Everything here works on float32 numpy arrays in linear-ish 0..1 space.
No external deps beyond numpy + Pillow.
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# ---------------------------------------------------------------- palette ---

# Near-black -> midnight blue -> abyssal teal -> biolume cyan -> coral pink
INK       = np.array([0.008, 0.016, 0.026], np.float32)
MIDNIGHT  = np.array([0.020, 0.055, 0.105], np.float32)
DEEP      = np.array([0.030, 0.090, 0.140], np.float32)
TEAL      = np.array([0.045, 0.170, 0.200], np.float32)
CYAN      = np.array([0.380, 0.920, 0.980], np.float32)
PALE      = np.array([0.640, 0.900, 0.930], np.float32)
CORAL     = np.array([1.000, 0.360, 0.450], np.float32)
AMBER     = np.array([0.900, 0.470, 0.240], np.float32)
RUST      = np.array([0.420, 0.210, 0.140], np.float32)
BONE      = np.array([0.760, 0.780, 0.740], np.float32)


def lerp(a, b, t):
    return a + (b - a) * t


def sat(x):
    return np.clip(x, 0.0, 1.0)


def smoothstep(e0, e1, x):
    d = np.asarray(e1, np.float32) - np.asarray(e0, np.float32)
    d = np.where(np.abs(d) < 1e-6, 1e-6, d)
    t = sat((x - e0) / d)
    return t * t * (3.0 - 2.0 * t)


# ------------------------------------------------------------------ blur ----

def _box1d(a, r, axis):
    if r < 1:
        return a
    a = np.swapaxes(a, axis, -1)
    n = a.shape[-1]
    pad = np.pad(a, [(0, 0)] * (a.ndim - 1) + [(r, r)], mode="edge")
    c = np.cumsum(pad, axis=-1, dtype=np.float64)
    z = np.zeros(c.shape[:-1] + (1,), np.float64)
    c = np.concatenate([z, c], axis=-1)
    out = (c[..., 2 * r + 1:2 * r + 1 + n] - c[..., 0:n]) / float(2 * r + 1)
    return np.swapaxes(out.astype(np.float32), axis, -1)


def blur(a, sigma, passes=3):
    """Fast gaussian approximation (repeated box)."""
    if sigma <= 0.3:
        return a
    r = max(1, int(round(sigma * 0.9)))
    out = a.astype(np.float32)
    for _ in range(passes):
        out = _box1d(out, r, 0)
        out = _box1d(out, r, 1)
    return out


def blur_rgb(a, sigma, passes=3):
    return np.stack([blur(a[..., i], sigma, passes) for i in range(a.shape[-1])], -1)


# ----------------------------------------------------------------- noise ----

def _up(small, h, w):
    im = Image.fromarray(small.astype(np.float32), mode="F")
    im = im.resize((w, h), Image.BICUBIC)
    return np.asarray(im, np.float32)


def value_noise(h, w, freq, seed):
    rng = np.random.default_rng(seed)
    fy = max(2, int(freq))
    fx = max(2, int(round(freq * w / max(1, h))))
    return _up(rng.random((fy, fx)).astype(np.float32), h, w)


def fbm(h, w, octaves=5, freq=3, seed=0, gain=0.5, lac=2.0):
    total = np.zeros((h, w), np.float32)
    amp = 1.0
    norm = 0.0
    f = float(freq)
    for o in range(octaves):
        total += amp * value_noise(h, w, f, seed * 977 + o * 131 + 7)
        norm += amp
        amp *= gain
        f *= lac
    return total / max(1e-6, norm)


def noise_line(w, freq=3, octaves=4, seed=0, gain=0.5):
    """1-D fbm across a width — horizontal frequency is honest (no aspect skew)."""
    rng = np.random.default_rng(seed)
    total = np.zeros(w, np.float32)
    amp, norm, f = 1.0, 0.0, float(freq)
    for o in range(octaves):
        n = max(2, int(f) + 1)
        small = rng.random((1, n)).astype(np.float32)
        total += amp * _up(small, 1, w)[0]
        norm += amp
        amp *= gain
        f *= 2.0
    return total / max(1e-6, norm)


def ridged(h, w, octaves=5, freq=3, seed=0):
    n = fbm(h, w, octaves, freq, seed)
    return 1.0 - np.abs(n * 2.0 - 1.0)


def warp(field, h, w, seed, amount=18.0, freq=3):
    """Domain-warp a field by an fbm offset (cheap, via index gather)."""
    dx = (fbm(h, w, 4, freq, seed + 11) - 0.5) * 2.0 * amount
    dy = (fbm(h, w, 4, freq, seed + 29) - 0.5) * 2.0 * amount
    yy, xx = np.mgrid[0:h, 0:w]
    sx = np.clip((xx + dx).astype(np.int32), 0, w - 1)
    sy = np.clip((yy + dy).astype(np.int32), 0, h - 1)
    return field[sy, sx]


# ------------------------------------------------------------- geometry -----

def grid(h, w):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return xx, yy


def dist_to_polyline(h, w, pts, chunk=None):
    """Min distance from every pixel to a polyline. Loops segments, running min."""
    xx, yy = grid(h, w)
    best = np.full((h, w), 1e9, np.float32)
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        vx, vy = x1 - x0, y1 - y0
        L2 = vx * vx + vy * vy
        if L2 < 1e-9:
            continue
        t = ((xx - x0) * vx + (yy - y0) * vy) / L2
        t = np.clip(t, 0.0, 1.0)
        px = x0 + t * vx - xx
        py = y0 + t * vy - yy
        np.minimum(best, np.sqrt(px * px + py * py), out=best)
    return best


def taper_stroke(h, w, pts, widths, soft=1.4):
    """Anti-aliased variable-width stroke mask from a polyline."""
    xx, yy = grid(h, w)
    acc = np.zeros((h, w), np.float32)
    n = len(pts) - 1
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        vx, vy = x1 - x0, y1 - y0
        L2 = vx * vx + vy * vy
        if L2 < 1e-9:
            continue
        t = np.clip(((xx - x0) * vx + (yy - y0) * vy) / L2, 0.0, 1.0)
        px = x0 + t * vx - xx
        py = y0 + t * vy - yy
        d = np.sqrt(px * px + py * py)
        wv = widths[i] + (widths[i + 1] - widths[i]) * t
        acc = np.maximum(acc, smoothstep(wv + soft, wv - soft, d))
    return acc


def stamp_stroke(canvas, pts, widths, soft=1.4, pad=5):
    """taper_stroke, but only over the stroke's bounding box (much faster)."""
    h, w = canvas.shape
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    m = max(widths) + soft + pad
    x0 = int(max(0, min(xs) - m)); x1 = int(min(w, max(xs) + m + 1))
    y0 = int(max(0, min(ys) - m)); y1 = int(min(h, max(ys) + m + 1))
    if x1 <= x0 or y1 <= y0:
        return
    local = [(px - x0, py - y0) for px, py in pts]
    sub = taper_stroke(y1 - y0, x1 - x0, local, widths, soft)
    view = canvas[y0:y1, x0:x1]
    np.maximum(view, sub, out=view)


def stamp_radial(canvas, cx, cy, r, power=2.0, gain=1.0):
    """Additive soft dot, bounding-box limited."""
    h, w = canvas.shape
    x0 = int(max(0, cx - r - 1)); x1 = int(min(w, cx + r + 2))
    y0 = int(max(0, cy - r - 1)); y1 = int(min(h, cy + r + 2))
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    canvas[y0:y1, x0:x1] += (sat(1.0 - d / max(1e-6, r)) ** power) * gain


def form_shade(mask, sigma=22.0, lx=-0.62, ly=-0.78, gain=30.0):
    """Rounded-volume lambert from the mask's own blurred distance field."""
    d = blur(mask, sigma)
    gx = np.gradient(d, axis=1)
    gy = np.gradient(d, axis=0)
    return sat(0.5 - (gx * lx + gy * ly) * gain)


def radial(h, w, cx, cy, r):
    xx, yy = grid(h, w)
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    return sat(1.0 - d / max(1e-6, r))


def draw_mask(h, w, fn, ss=2):
    """Rasterise with PIL at ss× then downsample -> free antialiasing."""
    im = Image.new("L", (w * ss, h * ss), 0)
    d = ImageDraw.Draw(im)
    fn(d, ss)
    im = im.resize((w, h), Image.LANCZOS)
    return np.asarray(im, np.float32) / 255.0


# ------------------------------------------------------------ compositing ---

def over(dst, src_rgb, alpha):
    """src over dst, alpha is HxW."""
    a = alpha[..., None]
    return dst * (1.0 - a) + src_rgb * a


def add_glow(img, mask, color, strength=1.0, sigma=14.0):
    g = blur(mask.astype(np.float32), sigma)
    return img + g[..., None] * np.asarray(color, np.float32) * strength


def fog(img, depth01, color, density=1.0):
    """depth01: 0 near, 1 far."""
    f = sat(depth01 * density)[..., None]
    return img * (1.0 - f) + np.asarray(color, np.float32) * f


def vignette(img, strength=0.55, power=1.6):
    h, w = img.shape[:2]
    xx, yy = grid(h, w)
    nx = (xx / w - 0.5) * 2.0
    ny = (yy / h - 0.5) * 2.0
    r = np.sqrt(nx * nx * 1.0 + ny * ny * 0.92)
    v = 1.0 - strength * np.clip(r, 0, 1.6) ** power
    return img * np.clip(v, 0.0, 1.0)[..., None]


def chromatic(img, amount=1.6):
    """Per-channel magnification — red widest, blue at base. Always upscales,
    so every channel can be centre-cropped back to the original frame."""
    h, w = img.shape[:2]
    out = img.copy()
    for ch, k in ((0, amount), (1, amount * 0.45), (2, 0.0)):
        if k <= 0:
            continue
        nw, nh = int(round(w + k * 2)), int(round(h + k * 2))
        if nw <= w or nh <= h:
            continue
        im = Image.fromarray(img[..., ch].astype(np.float32), "F").resize((nw, nh), Image.BICUBIC)
        a = np.asarray(im, np.float32)
        ox, oy = (nw - w) // 2, (nh - h) // 2
        out[..., ch] = a[oy:oy + h, ox:ox + w]
    return out


def grain(img, amount=0.028, seed=5, size=1.0):
    h, w = img.shape[:2]
    rng = np.random.default_rng(seed)
    n = rng.normal(0, 1, (int(h / size), int(w / size))).astype(np.float32)
    if size != 1.0:
        n = _up(n, h, w)
    lum = img.mean(-1, keepdims=True)
    return img + n[..., None] * amount * (0.35 + 0.65 * (1.0 - lum))


def bloom(img, threshold=0.62, strength=0.55):
    lum = img.mean(-1)
    b = np.clip(lum - threshold, 0, None)[..., None] * img
    acc = np.zeros_like(img)
    for s, wgt in ((6, 0.5), (18, 0.32), (48, 0.22)):
        acc += blur_rgb(b, s, passes=2) * wgt
    return img + acc * strength


def tonemap(img, exposure=1.0, contrast=1.06, lift=0.004):
    x = np.clip(img * exposure, 0, None)
    x = x / (1.0 + x * 0.72)          # soft filmic shoulder
    x = np.clip(x, 0, 1)
    x = (x - 0.5) * contrast + 0.5
    x = np.clip(x, 0, 1) * (1.0 - lift) + lift
    return np.clip(x, 0, 1)


def to_u8(img):
    return (np.clip(img, 0, 1) ** (1 / 2.2) * 255.0 + 0.5).astype(np.uint8)


def save_rgb(img, path, quality=80):
    Image.fromarray(to_u8(img), "RGB").save(path, "WEBP", quality=quality, method=6)


def save_rgba(img, alpha, path, quality=86):
    rgb = to_u8(img)
    a = (np.clip(alpha, 0, 1) * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(np.dstack([rgb, a]), "RGBA").save(
        path, "WEBP", quality=quality, method=6, exact=True, lossless=False
    )
