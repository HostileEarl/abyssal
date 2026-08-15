"""Generates the cinematic editorial stills for Abyssal.

Six frames, each composed as a shot rather than a texture:
  surface / twilight / wreck / garden / vent / chart
"""

import math
import os
import numpy as np
from PIL import Image, ImageDraw

from gen_common import (
    INK, MIDNIGHT, DEEP, TEAL, CYAN, PALE, CORAL, AMBER, RUST, BONE,
    lerp, sat, smoothstep, blur, blur_rgb, fbm, ridged, value_noise, warp,
    noise_line, grid, taper_stroke, stamp_stroke, stamp_radial, form_shade,
    radial, draw_mask, over, save_rgb, grain, bloom, vignette, chromatic,
    tonemap, to_u8,
)

OUT = os.path.join(os.path.dirname(__file__), "..", "assets", "img")
os.makedirs(OUT, exist_ok=True)

W, H = 1440, 900


def water_column(h, w, top=None, bottom=None, horizon=0.0, power=1.7):
    """Vertical light gradient — the dominant tonal structure of every frame."""
    top = MIDNIGHT * 1.9 if top is None else top
    bottom = INK * 0.55 if bottom is None else bottom
    t = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    t = sat((t - horizon) / max(1e-6, 1 - horizon)) ** power
    return (top[None, None, :] * (1 - t[..., None]) + bottom[None, None, :] * t[..., None]) \
        * np.ones((h, w, 1), np.float32)


def god_rays(h, w, cx, cy, angle, count, seed, spread=0.55, width=52,
             length=1.0, jitter=0.5):
    """Volumetric shafts fanning from a point light above."""
    xx, yy = grid(h, w)
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), np.float32)
    for i in range(count):
        a = angle + (i / max(1, count - 1) - 0.5) * spread + rng.normal(0, 0.02)
        ca, sa = math.cos(a), math.sin(a)
        # distance from the shaft's axis, and distance travelled along it
        px = (xx - cx) * ca + (yy - cy) * sa       # along
        py = -(xx - cx) * sa + (yy - cy) * ca      # across
        wd = width * (0.45 + rng.random() * 1.5)
        band = np.exp(-(py / wd) ** 2)
        travel = sat(px / (h * 1.5 * length))
        acc += band * (1.0 - travel) ** 2.6 * (0.5 + rng.random())
    acc *= 0.55 + 0.75 * fbm(h, w, 4, 5, seed + 3)
    acc *= smoothstep(0.0, 0.22, np.linspace(0, 1, h, dtype=np.float32))[:, None]
    return blur(acc, 5) * (1.0 / max(1, count * 0.55))


def caustics(h, w, seed, scale=6.0):
    n = warp(ridged(h, w, 3, scale, seed), h, w, seed + 5, 26, 3)
    n2 = warp(ridged(h, w, 3, scale * 1.7, seed + 11), h, w, seed + 7, 18, 4)
    c = smoothstep(0.62, 1.0, n * 0.6 + n2 * 0.5)
    return blur(c, 2.5)


def marine_snow(h, w, seed, count=900, near=0.5):
    """Three depth slices: crisp foreground motes, soft mid, bokeh haze."""
    rng = np.random.default_rng(seed)
    out = np.zeros((h, w), np.float32)
    for sigma, n, rad, gain in ((0.0, int(count * 0.55), (0.7, 1.9), 0.55),
                                (2.2, int(count * 0.32), (1.6, 3.6), 0.42),
                                (7.5, int(count * 0.13 * near), (5.0, 13.0), 0.22)):
        layer = np.zeros((h, w), np.float32)
        for _ in range(n):
            x, y = rng.random() * w, rng.random() * h
            r = rng.uniform(*rad)
            stamp_radial(layer, x, y, r, 1.7, gain * (0.4 + rng.random()))
        out += blur(layer, sigma) if sigma > 0 else layer
    return out


def finish(img, seed, exposure=1.0, bloom_t=0.30, bloom_s=0.55,
           vig=0.62, ca=2.2, gr=0.020, contrast=1.05):
    # these read at card size on a near-black page, so they carry more
    # exposure than a full-bleed frame would want
    img = bloom(img, bloom_t, bloom_s)
    img = vignette(img, vig, 1.5)
    img = tonemap(img, exposure * 1.62, contrast + 0.03)
    img = chromatic(img, ca)
    img = grain(img, gr, seed, 1.0)
    return np.clip(img, 0, 1)


# --------------------------------------------------------------- helpers ----

def backscatter(h, w, seed, strength=0.5, freq=2.5):
    """Diffuse haze that lets a dark subject read against the water."""
    n = fbm(h, w, 4, freq, seed)
    return blur(n, 28) * strength


def silhouette(img, mask, dark=0.94, fog=None, fog_amt=0.0):
    """Knock a subject into the frame as near-black, optionally fogged back."""
    base = (INK * 0.55) if fog is None else fog
    sub = np.ones_like(img) * base[None, None, :]
    if fog_amt:
        sub = lerp(sub, img, np.float32(fog_amt))
    return img * (1 - (mask * dark)[..., None]) + sub * (mask * dark)[..., None]


def rim_of(mask, dx=-4, dy=-5, sigma=4.0):
    r = sat(mask - np.roll(np.roll(blur(mask, sigma), dy, axis=0), dx, axis=1))
    return blur(r, 1.6)


def bell(canvas, cx, cy, rx, ry, n=90):
    """Jellyfish bell as a filled dome — used as bokeh and as subject."""
    h, w = canvas.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    dome = smoothstep(1.02, 0.96, d) * smoothstep(cy + ry * 0.62, cy + ry * 0.42, yy)
    np.maximum(canvas, dome, out=canvas)


# --------------------------------------------------------------- SURFACE ----

def gen_surface(seed=101):
    """Twelve metres down, looking back at the light."""
    h, w = H, W
    rng = np.random.default_rng(seed)
    img = water_column(h, w, MIDNIGHT * 3.0, INK * 1.1, 0.0, 1.25)

    sun = radial(h, w, w * 0.60, -h * 0.10, h * 0.95) ** 2.4
    img += sun[..., None] * lerp(PALE, CYAN, 0.30) * 0.34

    rays = god_rays(h, w, w * 0.60, -h * 0.12, 1.5708, 13, seed + 1,
                    spread=0.72, width=40, length=1.05)
    img += rays[..., None] * lerp(PALE, CYAN, 0.26) * 1.9

    caus = caustics(h, w, seed + 2, 4.0)
    surf_fall = (1.0 - np.linspace(0, 1, h, dtype=np.float32) ** 0.34)[:, None]
    img += (caus * surf_fall)[..., None] * PALE * 0.30
    img += (surf_fall ** 3)[..., None] * PALE * 0.10

    # kelp holds the edges of the frame so the centre stays open
    kelp = np.zeros((h, w), np.float32)
    for x0, lean in ((w * 0.045, 0.20), (w * 0.115, -0.12), (w * 0.19, 0.10),
                     (w * 0.88, -0.16), (w * 0.955, 0.14)):
        ph, amp = rng.random() * 6.28, 26 + rng.random() * 46
        top = h * (0.06 + rng.random() * 0.22)
        pts, wid = [], []
        for s in range(26):
            t = s / 25
            pts.append((x0 + math.sin(ph + t * 2.6) * amp * (0.2 + t) + lean * t * w * 0.08,
                        h + 30 - (h + 30 - top) * t))
            wid.append((9 + rng.random() * 6) * (1 - 0.72 * t) + 1.0)
        stamp_stroke(kelp, pts, wid, 1.5)
        side = 1
        for k in range(2, 25, 1):
            bx, by = pts[k]
            t = k / 25
            # blades stream downward alongside the stipe rather than spiking out
            drop = 0.62 + rng.random() * 0.34
            out = side * (0.30 + rng.random() * 0.34)
            ln = (230 + rng.random() * 230) * (1 - 0.30 * t)
            bp = [(bx + out * ln * u * (1.0 - 0.45 * u) + math.sin(u * 3.1 + k) * 15 * u,
                   by + drop * ln * u * (0.55 + 0.65 * u))
                  for u in np.linspace(0, 1, 12)]
            bw = [(7.5 + rng.random() * 3.5) *
                  max(0.0, math.sin(min(1.0, u * 1.05 + 0.10) * 3.1416)) ** 0.42 + 0.6
                  for u in np.linspace(0, 1, 12)]
            stamp_stroke(kelp, bp, bw, 1.4)
            side *= -1
    kelp = sat(kelp)
    img = silhouette(img, kelp, 0.88, INK * 0.95)
    img += rim_of(kelp, -3, -4, 3.0)[..., None] * lerp(TEAL, PALE, 0.45) * 0.55

    # a shoal turning in the shafts
    fish = np.zeros((h, w), np.float32)
    for _ in range(120):
        x = w * (0.24 + rng.random() * 0.44)
        y = h * (0.26 + rng.random() * 0.40)
        L = 6 + rng.random() * 11
        a = -0.22 + rng.normal(0, 0.14)
        stamp_stroke(fish, [(x, y), (x + math.cos(a) * L, y + math.sin(a) * L)], [2.0, 0.8], 1.1)
    fish = sat(fish)
    img = img * (1 - (fish * 0.55)[..., None])
    img += blur(fish, 1.4)[..., None] * PALE * 0.16

    img += marine_snow(h, w, seed + 4, 620, 0.7)[..., None] * PALE * 0.40
    img = finish(img, seed, 1.06, 0.30, 0.50, 0.44, 2.4, 0.0090)
    save_rgb(img, os.path.join(OUT, "surface.webp"), 72)
    return "surface.webp"


# -------------------------------------------------------------- TWILIGHT ----

def gen_twilight(seed=113):
    """Two hundred metres. The last of the light, and the first of the lights."""
    h, w = H, W
    rng = np.random.default_rng(seed)
    img = water_column(h, w, MIDNIGHT * 1.5, INK * 0.85, 0.0, 1.05)

    rays = god_rays(h, w, w * 0.30, -h * 0.62, 1.5708, 15, seed + 1,
                    spread=0.52, width=24, length=2.2)
    img += rays[..., None] * lerp(CYAN, PALE, 0.45) * 1.35
    img += backscatter(h, w, seed + 7, 0.030, 2.0)[..., None] * lerp(MIDNIGHT, TEAL, 0.4)

    # scattering layers — horizontal bands of suspended matter
    yl = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    for cy, thick, gain in ((0.36, 0.10, 0.022), (0.58, 0.16, 0.016)):
        band = np.exp(-((yl - cy) / thick) ** 2)
        img += (band * (0.5 + 0.9 * fbm(h, w, 3, 4, seed + int(cy * 100))))[..., None] \
            * lerp(MIDNIGHT, CYAN, 0.25) * gain

    # siphonophore — a colony strung out in open water
    cx, cy = w * 0.655, h * 0.15
    spine = [(cx + math.sin(t * 3.0) * 40 - t * 52, cy + t * h * 0.70)
             for t in np.linspace(0, 1, 46)]
    body = np.zeros((h, w), np.float32)
    nect = np.zeros((h, w), np.float32)
    stamp_stroke(body, spine, [3.4 * (1 - 0.45 * t) + 1.1 for t in np.linspace(0, 1, 46)], 1.2)
    for i, (px, py) in enumerate(spine):
        t = i / (len(spine) - 1)
        if i < 14:
            r = 15 * (1 - 0.3 * t) * (0.8 + 0.35 * math.sin(i * 2.1))
            bell(nect, px + math.sin(i * 1.3) * 7, py, r * 1.15, r * 0.78)
        elif i % 2 == 0:
            stamp_radial(nect, px, py, 6.5 * (1 - 0.4 * t) + 2.0, 1.9, 0.85)
        if i % 3 == 0 and i > 6:
            a = 1.75 + math.sin(i) * 0.55
            L = 55 + rng.random() * 130
            tent = [(px + math.cos(a) * L * s + math.sin(s * 7 + i) * 11, py + math.sin(a) * L * s)
                    for s in np.linspace(0, 1, 10)]
            stamp_stroke(body, tent, [1.5 * (1 - 0.7 * s) + 0.5 for s in np.linspace(0, 1, 10)], 1.0)
    nect = sat(nect)
    img += nect[..., None] * lerp(PALE, CYAN, 0.45) * 0.75
    img += blur(nect, 14)[..., None] * CYAN * 0.60
    img += blur(nect, 52)[..., None] * CYAN * 0.26
    img += blur(nect, 150)[..., None] * CYAN * 0.10
    img += body[..., None] * CYAN * 0.40
    img += blur(body, 10)[..., None] * CYAN * 0.18

    # a bell drifting close to the lens, thrown out of focus
    fg = np.zeros((h, w), np.float32)
    bell(fg, w * 0.135, h * 0.80, w * 0.115, h * 0.135)
    ring = sat(fg - blur(fg, 9))
    img += blur(fg, 30)[..., None] * lerp(CYAN, PALE, 0.35) * 0.070
    img += blur(ring, 14)[..., None] * lerp(PALE, CYAN, 0.4) * 0.30
    img += blur(fg, 90)[..., None] * CYAN * 0.075
    tent = np.zeros((h, w), np.float32)
    for i in range(14):
        x0 = w * 0.135 + (i - 7) * w * 0.014
        pts = [(x0 + math.sin(i + t * 5) * 16, h * 0.90 + t * h * 0.22) for t in np.linspace(0, 1, 8)]
        stamp_stroke(tent, pts, [3.0 * (1 - 0.5 * t) + 1 for t in np.linspace(0, 1, 8)], 1.4)
    img += blur(tent, 20)[..., None] * CYAN * 0.10

    spark = np.zeros((h, w), np.float32)
    for _ in range(90):
        stamp_radial(spark, rng.random() * w, rng.random() * h,
                     rng.uniform(3, 12), 2.2, rng.random() * 0.7)
    img += blur(spark, 5)[..., None] * lerp(CYAN, CORAL, 0.18) * 0.30

    img += marine_snow(h, w, seed + 4, 1150, 1.0)[..., None] * PALE * 0.40
    img = finish(img, seed, 1.05, 0.26, 0.60, 0.50, 2.0, 0.0099)
    save_rgb(img, os.path.join(OUT, "twilight.webp"), 72)
    return "twilight.webp"


# ----------------------------------------------------------------- WRECK ----

def gen_wreck(seed=127):
    """A bow out of the murk, raked by the submersible's lamp."""
    h, w = H, W
    rng = np.random.default_rng(seed)
    img = water_column(h, w, MIDNIGHT * 0.85, INK * 0.7, 0.0, 0.95)

    # the lamp fills the water behind the wreck so the silhouette can read
    lampc = (w * 0.02, h * 0.46)
    lamp = radial(h, w, lampc[0], lampc[1], w * 1.05) ** 1.5
    haze = backscatter(h, w, seed + 7, 1.0, 2.2)
    img += (lamp * (0.35 + 0.65 * haze))[..., None] * lerp(MIDNIGHT, TEAL, 0.55) * 1.35
    cone = god_rays(h, w, -w * 0.10, h * 0.44, 0.08, 6, seed + 8,
                    spread=0.38, width=120, length=1.7)
    img += cone[..., None] * lerp(PALE, CYAN, 0.5) * 0.30

    tiltd = math.radians(-7)
    piv = (w * 0.46, h * 0.74)

    def R(p):
        ca, sa = math.cos(tiltd), math.sin(tiltd)
        dx, dy = p[0] - piv[0], p[1] - piv[1]
        return (piv[0] + dx * ca - dy * sa, piv[1] + dx * sa + dy * ca)

    def P(d, ss, pts):
        d.polygon([(R(p)[0] * ss, R(p)[1] * ss) for p in pts], fill=255)

    def hullf(d, ss):
        # stem, sheer line falling aft, keel lost in the silt
        # sheer swept as a curve so the deck line reads as a ship, not a box
        sheer = []
        for i in range(29):
            t = i / 28
            x = w * (0.150 + t * 0.885)
            y = h * (0.288 + 0.262 * (t ** 0.55)) + math.sin(t * 5.0) * h * 0.006
            sheer.append((x, y))
        stem = [(w * 0.115, h * 0.335), (w * 0.132, h * 0.300)]
        P(d, ss, stem + sheer + [(w * 1.035, h * 1.10), (w * 0.250, h * 1.10),
                                 (w * 0.138, h * 0.860), (w * 0.100, h * 0.560)])

    def deckf(d, ss):
        P(d, ss, [(w * 0.385, h * 0.462), (w * 0.615, h * 0.492), (w * 0.610, h * 0.352),
                  (w * 0.400, h * 0.330)])
        P(d, ss, [(w * 0.640, h * 0.497), (w * 0.800, h * 0.508), (w * 0.795, h * 0.408),
                  (w * 0.648, h * 0.398)])
        P(d, ss, [(w * 0.430, h * 0.334), (w * 0.560, h * 0.346), (w * 0.556, h * 0.288),
                  (w * 0.436, h * 0.278)])

    hull_m = draw_mask(h, w, hullf, ss=2)
    deck_m = draw_mask(h, w, deckf, ss=2)

    rig = np.zeros((h, w), np.float32)
    mast_b, mast_t = R((w * 0.470, h * 0.300)), R((w * 0.452, h * 0.045))
    stamp_stroke(rig, [mast_b, mast_t], [10, 4.5], 1.3)
    yl, yr = R((w * 0.352, h * 0.130)), R((w * 0.572, h * 0.146))
    stamp_stroke(rig, [yl, yr], [4.5, 4.5], 1.2)
    for tgt in (yl, yr, R((w * 0.300, h * 0.430)), R((w * 0.700, h * 0.480))):
        stamp_stroke(rig, [mast_t, tgt], [1.3, 1.3], 0.9)
    for i in range(8):
        t = i / 7
        p0 = (mast_b[0] + (mast_t[0] - mast_b[0]) * t, mast_b[1] + (mast_t[1] - mast_b[1]) * t)
        stamp_stroke(rig, [p0, R((w * 0.310 + i * w * 0.010, h * 0.436 + i * h * 0.006))],
                     [1.0, 1.0], 0.9)
    # a davit, collapsed
    stamp_stroke(rig, [R((w * 0.700, h * 0.500)), R((w * 0.742, h * 0.392)),
                       R((w * 0.800, h * 0.372))], [5, 4, 3], 1.2)

    ship = sat(np.maximum(np.maximum(hull_m, deck_m), rig))

    # material: only the lamp-facing plating comes up out of black
    xx, _yy = grid(h, w)
    facing = sat(1.0 - xx / (w * 1.05)) ** 1.05
    rustn = warp(fbm(h, w, 6, 8, seed + 2), h, w, seed + 4, 26, 4)
    seams = smoothstep(0.88, 1.0, ridged(h, w, 3, 30, seed + 33))
    grit = fbm(h, w, 4, 55, seed + 12)
    plating = lerp(np.array([0.0050, 0.0080, 0.0105], np.float32),
                   lerp(RUST * 0.17, AMBER * 0.10, rustn[..., None]),
                   (smoothstep(0.46, 0.86, fbm(h, w, 4, 4.5, seed + 6)) * 0.55)[..., None])
    plating *= (0.55 + 0.75 * grit[..., None])
    plating *= (0.14 + 2.35 * (lamp * facing)[..., None])
    plating *= (1.0 - 0.55 * seams)[..., None]
    plating *= (0.45 + 0.95 * form_shade(ship, 80, -0.90, -0.44, 105.0)[..., None])
    plating *= (0.45 + 0.65 * sat(1.0 - blur(ship, 46) * 0.42)[..., None])

    img = img * (1 - ship[..., None]) + plating * ship[..., None]
    img += rim_of(ship, -5, -4, 4.5)[..., None] * lerp(TEAL, CYAN, 0.40) * 0.62

    glow = np.zeros((h, w), np.float32)
    for i in range(13):
        p = R((w * (0.315 + i * 0.040), h * (0.560 + math.sin(i * 0.9) * 0.010)))
        stamp_radial(glow, p[0], p[1], 6.0, 2.0, 0.85)
    for _ in range(110):
        px, py = rng.random() * w, rng.random() * h
        if ship[int(min(h - 1, py)), int(min(w - 1, px))] > 0.5:
            stamp_radial(glow, px, py, rng.uniform(3, 11), 2.4, 0.65)
    glow = sat(glow) * ship
    img += glow[..., None] * lerp(PALE, CORAL, 0.22) * 0.55
    img += blur(glow, 15)[..., None] * lerp(CYAN, CORAL, 0.30) * 0.38

    line = h * 0.885 - noise_line(w, 1.6, 4, seed + 41) * h * 0.085
    yy = np.mgrid[0:h, 0:w][0].astype(np.float32)
    bank = smoothstep(line[None, :] - 14, line[None, :] + 46, yy)
    bankc = lerp(MIDNIGHT * 0.45, INK * 1.6, fbm(h, w, 4, 8, seed + 43)[..., None])
    bankc *= (0.7 + 0.6 * fbm(h, w, 4, 46, seed + 45)[..., None])
    bankc *= (0.25 + 1.9 * lamp[..., None])
    img = lerp(img, bankc, (bank * 0.97)[..., None])

    # suspended silt in front of everything
    img = lerp(img, (lerp(MIDNIGHT, TEAL, 0.4) * 0.55)[None, None, :] * np.ones_like(img),
               (smoothstep(0.1, 1.0, fbm(h, w, 4, 3, seed + 51)) * 0.26 * (0.3 + 0.7 * lamp))[..., None])
    img += marine_snow(h, w, seed + 4, 1500, 1.4)[..., None] * PALE * 0.50
    img = finish(img, seed, 1.10, 0.28, 0.58, 0.50, 2.6, 0.0108)
    save_rgb(img, os.path.join(OUT, "wreck.webp"), 72)
    return "wreck.webp"


# ---------------------------------------------------------------- GARDEN ----

def gen_garden(seed=139):
    """The garden: everything here makes its own light."""
    h, w = H, W
    rng = np.random.default_rng(seed)
    img = water_column(h, w, MIDNIGHT * 0.75, INK * 0.55, 0.0, 0.95)
    img += backscatter(h, w, seed + 7, 0.045, 2.0)[..., None] * lerp(MIDNIGHT, TEAL, 0.5)

    branches = np.zeros((h, w), np.float32)
    tips = []

    def grow(x, y, ang, length, width, depth, scale):
        if depth <= 0 or width < 1.3:
            tips.append((x, y, width, scale))
            return
        pts, wid = [], []
        a = ang
        for s in range(7):
            t = s / 6
            pts.append((x + math.cos(a) * length * t, y + math.sin(a) * length * t))
            wid.append(width * (1 - 0.28 * t))
            a += rng.normal(0, 0.07)
        stamp_stroke(branches, pts, wid, 1.3)
        ex, ey = pts[-1]
        for i in range(2 if rng.random() < 0.65 else 3):
            grow(ex, ey, ang + (i - 0.5) * (0.48 + rng.random() * 0.34) + rng.normal(0, 0.09),
                 length * 0.74, wid[-1] * 0.78, depth - 1, scale)

    # a hero colony right of centre, smaller ones falling away left
    for (x, scale, depth) in ((w * 0.70, 1.55, 6), (w * 0.30, 0.85, 5), (w * 0.50, 0.60, 5),
                              (w * 0.06, 0.70, 5), (w * 0.92, 0.75, 5), (w * 0.86, 0.45, 4)):
        grow(x + rng.normal(0, 26), h * (1.06 + rng.random() * 0.05),
             -1.5708 + rng.normal(0, 0.16), h * 0.135 * scale, 24 * scale, depth, scale)
    branches = sat(branches)

    stalks = np.zeros((h, w), np.float32)
    pods = np.zeros((h, w), np.float32)
    for i in range(14):
        x = rng.random() * w
        hgt = h * (0.14 + rng.random() * 0.30)
        ph = rng.random() * 6.28
        pts = [(x + math.sin(ph + t * 2.0) * 26 * t, h * 1.02 - hgt * t) for t in np.linspace(0, 1, 14)]
        stamp_stroke(stalks, pts, [5.0 * (1 - 0.45 * t) + 1 for t in np.linspace(0, 1, 14)], 1.2)
        for j, (px, py) in enumerate(pts):
            if j > 4 and rng.random() < 0.72:
                stamp_radial(pods, px + rng.normal(0, 3), py + rng.normal(0, 3),
                             5 + rng.random() * 9, 2.0, 0.55 + rng.random() * 0.45)

    body = lerp(np.array([0.020, 0.006, 0.010], np.float32), CORAL * 0.10,
                fbm(h, w, 5, 16, seed + 2)[..., None])
    body *= (0.4 + 1.0 * form_shade(branches, 14, -0.6, -0.8, 26.0)[..., None])
    img = img * (1 - branches[..., None]) + body * branches[..., None]
    img = img * (1 - (stalks * 0.9)[..., None]) + (TEAL * 0.12)[None, None, :] * (stalks * 0.9)[..., None]
    img += rim_of(sat(branches + stalks), -3, -4, 3.0)[..., None] * lerp(CORAL, PALE, 0.35) * 0.30

    glow = np.zeros((h, w), np.float32)
    for (tx, ty, tw, scale) in tips:
        stamp_radial(glow, tx, ty, max(6, tw * 3.6), 1.9, 0.55 + 0.5 * scale)
    glow = sat(glow)
    pods = sat(pods)

    img += glow[..., None] * lerp(PALE, CORAL, 0.28) * 0.95
    img += blur(glow, 22)[..., None] * lerp(CORAL, CYAN, 0.30) * 0.60
    img += blur(glow, 80)[..., None] * CORAL * 0.26
    img += pods[..., None] * lerp(PALE, CYAN, 0.30) * 0.85
    img += blur(pods, 24)[..., None] * CYAN * 0.55
    img += blur(pods, 90)[..., None] * CYAN * 0.24

    # anemones on the seabed, discs of tentacles
    for _ in range(6):
        x, y = rng.random() * w, h * (0.86 + rng.random() * 0.14)
        r = 34 + rng.random() * 58
        disc = np.zeros((h, w), np.float32)
        for k in range(26):
            a = k / 26 * 6.283
            stamp_stroke(disc, [(x, y), (x + math.cos(a) * r, y + math.sin(a) * r * 0.42)],
                         [3.2, 1.0], 1.2)
        img += disc[..., None] * lerp(CYAN, PALE, 0.35) * 0.26
        img += blur(disc, 18)[..., None] * CYAN * 0.20

    # jellies drifting through, softened by distance
    for _ in range(6):
        x, y = rng.random() * w, rng.random() * h * 0.62
        r = 22 + rng.random() * 48
        j = np.zeros((h, w), np.float32)
        stamp_radial(j, x, y, r, 1.5, 1.0)
        s = 10 + rng.random() * 18
        img += blur(j, s)[..., None] * lerp(CYAN, CORAL, rng.random() * 0.35) * 0.16
        img += blur(j, s * 3)[..., None] * CYAN * 0.075

    img += marine_snow(h, w, seed + 4, 950, 1.1)[..., None] * PALE * 0.34
    img = finish(img, seed, 1.06, 0.26, 0.72, 0.46, 2.2, 0.0090)
    save_rgb(img, os.path.join(OUT, "garden.webp"), 72)
    return "garden.webp"


# ------------------------------------------------------------------ VENT ----

def gen_vent(seed=151):
    """A smoker at the trench floor — the only heat for a thousand kilometres."""
    h, w = H, W
    rng = np.random.default_rng(seed)
    img = water_column(h, w, MIDNIGHT * 0.55, INK * 0.5, 0.0, 0.95)

    # warm bounce from the vent field, and cold haze above it
    bounce = radial(h, w, w * 0.44, h * 1.02, h * 0.95) ** 1.6
    img += bounce[..., None] * lerp(AMBER, RUST, 0.45) * 0.075
    img += backscatter(h, w, seed + 7, 0.055, 1.8)[..., None] * lerp(MIDNIGHT, TEAL, 0.45)

    def stack(d, ss):
        for (bx, bw, bh, lean) in ((w * 0.42, 132, h * 0.72, -46),
                                   (w * 0.60, 82, h * 0.50, 30),
                                   (w * 0.28, 60, h * 0.38, 16)):
            pts = []
            n = 18
            jr = np.random.default_rng(int(bx) * 7 + 3)
            for i in range(n + 1):
                t = i / n
                y = h * 1.06 - bh * t
                x = (bx - bw * (1 - t * 0.58) + lean * t + math.sin(t * 8 + bx) * 11
                     + jr.normal(0, 16) + (28 if jr.random() < 0.18 else 0))
                pts.append((x * ss, y * ss))
            for i in range(n, -1, -1):
                t = i / n
                y = h * 1.06 - bh * t
                x = (bx + bw * (1 - t * 0.58) + lean * t + math.sin(t * 6 - bx) * 13
                     + jr.normal(0, 16) - (30 if jr.random() < 0.18 else 0))
                pts.append((x * ss, y * ss))
            d.polygon(pts, fill=255)
    chim = draw_mask(h, w, stack, ss=2)

    rock = lerp(np.array([0.0070, 0.0105, 0.0140], np.float32),
                np.array([0.0260, 0.0270, 0.0280], np.float32),
                fbm(h, w, 5, 14, seed + 3)[..., None])
    rock *= (0.30 + 1.15 * form_shade(chim, 70, -0.55, -0.80, 90.0)[..., None])
    rock *= (0.55 + 0.75 * fbm(h, w, 4, 50, seed + 7)[..., None])
    rock += (bounce * 0.55)[..., None] * lerp(AMBER, RUST, 0.5) * 0.30
    img = img * (1 - chim[..., None]) + rock * chim[..., None]
    img += rim_of(chim, -4, -4, 4.0)[..., None] * lerp(TEAL, CYAN, 0.30) * 0.55

    # plumes: dark against the haze, sheared right as they rise
    plume = np.zeros((h, w), np.float32)
    for (px, py, gain) in ((w * 0.42 - 46, h * 0.335, 0.085),
                           (w * 0.60 + 30, h * 0.560, 0.070),
                           (w * 0.28 + 16, h * 0.680, 0.055)):
        for i in range(90):
            t = i / 89
            x = px + t * 260 + math.sin(t * 3.4 + px) * 70 * t
            y = py - t * h * 0.40
            stamp_radial(plume, x, y, 22 + 135 * t, 1.5, gain * (1 - 0.45 * t))
    plume = blur(sat(plume * (0.40 + 1.25 * fbm(h, w, 5, 7, seed + 11))), 20)
    # lit from beneath, and it swallows the haze as it climbs
    img += blur(plume, 30)[..., None] * lerp(AMBER, RUST, 0.55) * 0.16
    img = lerp(img, (INK * 0.45)[None, None, :] * np.ones_like(img), sat(plume * 1.45)[..., None])
    img += blur(plume, 70)[..., None] * AMBER * 0.055

    heat = np.zeros((h, w), np.float32)
    for (px, py, r) in ((w * 0.42 - 46, h * 0.340, 52), (w * 0.60 + 30, h * 0.565, 34),
                        (w * 0.28 + 16, h * 0.685, 26)):
        stamp_radial(heat, px, py, r, 2.2, 1.0)
    heat = sat(heat)
    img += heat[..., None] * lerp(AMBER, CORAL, 0.30) * 0.90
    img += blur(heat, 30)[..., None] * AMBER * 0.50
    img += blur(heat, 110)[..., None] * lerp(AMBER, CORAL, 0.45) * 0.20

    # tube worms — fewer, larger, unmistakable
    worms = np.zeros((h, w), np.float32)
    tipsg = np.zeros((h, w), np.float32)
    for _ in range(90):
        x = w * (0.12 + rng.random() * 0.76)
        y = h * (0.88 + rng.random() * 0.14)
        L = 70 + rng.random() * 180
        a = -1.5708 + rng.normal(0, 0.26)
        pts = [(x + math.cos(a) * L * t + math.sin(t * 2.6) * 9, y + math.sin(a) * L * t)
               for t in np.linspace(0, 1, 8)]
        stamp_stroke(worms, pts, [8.0 * (1 - 0.30 * t) + 1.4 for t in np.linspace(0, 1, 8)], 1.3)
        stamp_radial(tipsg, pts[-1][0], pts[-1][1], 8.0, 2.0, 0.95)
    worms = sat(worms)
    img = img * (1 - (worms * 0.94)[..., None]) + \
        (lerp(BONE * 0.055, TEAL * 0.10, 0.35))[None, None, :] * (worms * 0.94)[..., None]
    img += rim_of(worms, -2, -3, 2.5)[..., None] * PALE * 0.20
    tipsg = sat(tipsg)
    img += tipsg[..., None] * CORAL * 0.85
    img += blur(tipsg, 18)[..., None] * CORAL * 0.45
    img += blur(tipsg, 70)[..., None] * CORAL * 0.16

    img += (smoothstep(0.72, 1.0, ridged(h, w, 3, 22, seed + 21)) * sat(1 - chim))[..., None] \
        * AMBER * 0.022
    img += marine_snow(h, w, seed + 4, 800, 0.9)[..., None] * PALE * 0.30
    img = finish(img, seed, 1.10, 0.26, 0.70, 0.48, 2.4, 0.0099)
    save_rgb(img, os.path.join(OUT, "vent.webp"), 72)
    return "vent.webp"


# ----------------------------------------------------------------- CHART ----

def gen_chart(seed=163):
    """A bathymetric survey plate — the frame's one piece of data."""
    h, w = H, W
    img = water_column(h, w, INK * 1.35, INK * 0.55, 0.0, 1.0)

    field = fbm(h, w, 5, 2.2, seed) * 0.76 + ridged(h, w, 4, 3.0, seed + 5) * 0.24
    field = warp(field, h, w, seed + 9, 52, 1.5)
    xx, yy = grid(h, w)
    trench = np.exp(-((yy - h * 0.58 - np.sin(xx / w * 4.2 + 0.6) * h * 0.10) / (h * 0.135)) ** 2)
    field = sat(field * (1 - 0.80 * trench) + 0.05)
    field = blur(field, 1.6)

    lines = np.zeros((h, w), np.float32)
    levels = 21
    for i in range(1, levels):
        d = np.abs(field - i / levels)
        lines = np.maximum(lines, smoothstep(0.0036, 0.0, d) * (1.0 if i % 5 else 1.7))
    lines = sat(lines)

    img += lines[..., None] * lerp(TEAL * 2.4, CYAN * 0.5, 0.30) * 0.80
    img += blur(lines, 9)[..., None] * CYAN * 0.075
    img += (trench * 0.5)[..., None] * lerp(MIDNIGHT, TEAL, 0.4) * 0.07

    gridm = np.zeros((h, w), np.float32)
    for gx in range(0, w, 140):
        gridm[:, gx:gx + 1] = 1.0
    for gy in range(0, h, 140):
        gridm[gy:gy + 1, :] = 1.0
    img += gridm[..., None] * TEAL * 0.13

    ticks = np.zeros((h, w), np.float32)
    for gx in range(0, w, 28):
        ticks[h - 18:h - 9, gx:gx + 1] = 1.0
        ticks[9:18, gx:gx + 1] = 1.0
    for gy in range(0, h, 28):
        ticks[gy:gy + 1, 9:18] = 1.0
        ticks[gy:gy + 1, w - 18:w - 9] = 1.0
    img += ticks[..., None] * TEAL * 0.50

    cx, cy = w * 0.615, h * 0.575
    mark = np.zeros((h, w), np.float32)
    for k in range(300):
        a = k / 300 * 6.283
        stamp_radial(mark, cx + math.cos(a) * 58, cy + math.sin(a) * 58, 1.5, 1.2, 0.55)
    for (ax, ay, bx, by) in ((-96, 0, -66, 0), (66, 0, 96, 0), (0, -96, 0, -66), (0, 66, 0, 96)):
        stamp_stroke(mark, [(cx + ax, cy + ay), (cx + bx, cy + by)], [1.4, 1.4], 0.9)
    mark = sat(mark)
    img += mark[..., None] * lerp(CORAL, PALE, 0.20) * 0.90
    img += blur(mark, 20)[..., None] * CORAL * 0.24

    img = finish(img, seed, 1.0, 0.32, 0.34, 0.40, 1.6, 0.0072, 1.02)
    save_rgb(img, os.path.join(OUT, "chart.webp"), 72)
    return "chart.webp"


if __name__ == "__main__":
    import sys
    fns = {"surface": gen_surface, "twilight": gen_twilight, "wreck": gen_wreck,
           "garden": gen_garden, "vent": gen_vent, "chart": gen_chart}
    only = sys.argv[1:]
    for k, fn in fns.items():
        if only and k not in only:
            continue
        name = fn()
        print(f"{name:16s} {os.path.getsize(os.path.join(OUT, name))/1024:7.1f} KB")
