"""Generates the alpha-preserving WebP foreground cutouts for Abyssal.

kelp / rock / hull (rusted metal) / jelly / coral / statue
All are bottom-anchored so they can be pinned to the base of the viewport.
"""

import math
import os
import numpy as np
from PIL import Image, ImageDraw

from gen_common import (
    INK, MIDNIGHT, DEEP, TEAL, CYAN, PALE, CORAL, AMBER, RUST, BONE,
    lerp, sat, smoothstep, blur, blur_rgb, fbm, ridged, value_noise, warp,
    grid, taper_stroke, stamp_stroke, stamp_radial, form_shade, radial, noise_line,
    draw_mask, over, save_rgba, grain, to_u8,
)

OUT = os.path.join(os.path.dirname(__file__), "..", "assets", "cutouts")
os.makedirs(OUT, exist_ok=True)


def shift(a, dx, dy):
    return np.roll(np.roll(a, dy, axis=0), dx, axis=1)


def rim_light(mask, dx=-3, dy=-3, sigma=3.0, gain=1.0):
    r = sat(mask - shift(blur(mask, sigma), dx, dy))
    return blur(r, 1.2) * gain


def edge_band(mask, sigma=4.0, gain=2.0):
    return sat(mask * (1.0 - blur(mask, sigma)) * gain)


def rot(p, c, a):
    ca, sa = math.cos(a), math.sin(a)
    dx, dy = p[0] - c[0], p[1] - c[1]
    return (c[0] + dx * ca - dy * sa, c[1] + dx * sa + dy * ca)


def ellipse_pts(cx, cy, rx, ry, n=40, ang=0.0, jag=0.0, rng=None):
    pts = []
    for i in range(n):
        a = i / n * 6.283185
        rr = 1.0 + (rng.normal(0, jag) if (jag and rng is not None) else 0.0)
        x, y = cx + math.cos(a) * rx * rr, cy + math.sin(a) * ry * rr
        pts.append(rot((x, y), (cx, cy), ang))
    return pts


# ------------------------------------------------------------------ KELP ----

def gen_kelp(seed=7):
    h, w = 1240, 1040
    rng = np.random.default_rng(seed)
    stipe_m = np.zeros((h, w), np.float32)
    blade_m = np.zeros((h, w), np.float32)
    bulb_m = np.zeros((h, w), np.float32)
    far_m = np.zeros((h, w), np.float32)

    n = 8
    for i in range(n):
        far = min(0.95, max(0.0, rng.random() * 1.1 - 0.05))
        x0 = 30 + (w - 60) * (i + 0.15 + rng.random() * 0.7) / n
        top = h * (0.03 + 0.40 * far ** 1.5)
        amp = 24 + 44 * rng.random()
        ph = rng.random() * 6.28
        freq = 1.1 + rng.random() * 1.3
        segs = 30
        pts, wid = [], []
        base_w = (17 - 9 * far) * (0.8 + 0.45 * rng.random())
        for s in range(segs + 1):
            t = s / segs
            y = h + 24 - (h + 24 - top) * t
            x = x0 + math.sin(ph + t * freq * 3.6) * amp * (0.20 + t)
            pts.append((x, y))
            wid.append(base_w * (1.0 - 0.70 * t) + 1.4)
        layer = np.zeros((h, w), np.float32)
        stamp_stroke(layer, pts, wid, 1.5)
        stipe_m = np.maximum(stipe_m, layer)
        far_m = np.maximum(far_m, layer * far)

        # strap blades trailing off the stipe, drooping with the current
        side = 1 if rng.random() < 0.5 else -1
        for k in range(4, segs, 2):
            t = k / segs
            bx, by = pts[k]
            ln = (250 - 120 * far) * (0.55 + 0.6 * rng.random()) * (0.95 - 0.30 * t)
            bw = (17 - 7 * far) * (0.65 + 0.55 * rng.random())
            base_a = -0.35 + side * 0.85 - t * 0.55        # droops, lifts near the top
            bp, bwid = [], []
            segs_b = 9
            for s in range(segs_b + 1):
                tt = s / segs_b
                a = base_a + math.sin(tt * 2.6 + ph) * 0.42 + tt * 0.55 * side
                bp.append((bx + math.cos(a) * ln * tt,
                           by + math.sin(a) * ln * tt + tt * tt * 26))
                bwid.append(bw * max(0.0, math.sin(min(1.0, tt * 1.25 + 0.12) * 3.1416)) ** 0.55 + 0.8)
            layer2 = np.zeros((h, w), np.float32)
            stamp_stroke(layer2, bp, bwid, 1.4)
            blade_m = np.maximum(blade_m, layer2)
            far_m = np.maximum(far_m, layer2 * far)
            # gas float at the blade base
            stamp_radial(bulb_m, bx + math.cos(base_a) * 12, by + math.sin(base_a) * 12,
                         7 - 2 * far, 1.1, 1.0)
            side *= -1

    bulb_m = sat(bulb_m)
    mask = sat(np.maximum(np.maximum(stipe_m, blade_m), bulb_m))
    far_m = blur(far_m, 4)

    tex = fbm(h, w, 5, 6, seed + 3)
    fine = fbm(h, w, 4, 30, seed + 9)
    ribs = ridged(h, w, 3, 60, seed + 17)

    base = lerp(np.array([0.0065, 0.0210, 0.0205], np.float32),
                np.array([0.0190, 0.0520, 0.0430], np.float32), tex[..., None])
    base = lerp(base, np.array([0.0230, 0.0410, 0.0300], np.float32),
                (blade_m * 0.5)[..., None])
    rgb = base * (0.50 + 0.62 * fine[..., None]) * (0.80 + 0.32 * ribs[..., None])
    rgb *= (0.40 + 0.85 * form_shade(mask, 10, -0.6, -0.8, 26.0)[..., None])
    rgb = lerp(rgb, DEEP * 0.40, (far_m * 0.85)[..., None])

    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    rgb *= (0.40 + 0.90 * (1.0 - yy) ** 1.25)

    r = rim_light(mask, -4, -5, 3.0)
    rgb += r[..., None] * lerp(TEAL * 0.95, CYAN * 0.30, 0.30)
    rgb += edge_band(bulb_m, 3, 1.6)[..., None] * PALE * 0.10

    glow = np.zeros((h, w), np.float32)
    idx = np.argwhere(stipe_m > 0.65)
    if len(idx):
        for (py, px) in idx[rng.integers(0, len(idx), 90)]:
            stamp_radial(glow, px, py, rng.integers(5, 14), 2.4, 1.0)
    glow = sat(glow) * mask
    rgb += blur(glow, 10)[..., None] * CYAN * 0.26 + glow[..., None] * PALE * 0.22

    alpha = np.minimum(mask * lerp(1.0, 0.68, far_m), 1.0)
    rgb = grain(rgb, 0.0054, seed)
    save_rgba(rgb, alpha, os.path.join(OUT, "kelp.webp"), 74)
    return "kelp.webp"


# ------------------------------------------------------------------ ROCK ----

def gen_rock(seed=11):
    """Individually-shaded boulders and shards, composited far -> near."""
    h, w = 800, 1800
    rng = np.random.default_rng(seed)
    pieces = []   # (mask, depth 0..1 near->far)

    def boulder_mask(cx, cy, rx, ry, jag, spike):
        def dr(d, ss):
            pts = []
            n = 34
            ph = rng.random() * 6.28
            for i in range(n):
                a = i / n * 6.283185
                rr = (1.0 + 0.16 * math.sin(a * 3 + ph) + 0.09 * math.sin(a * 7 - ph * 2)
                      + rng.normal(0, jag))
                if rng.random() < spike:
                    rr *= 1.30 + rng.random() * 0.55
                pts.append(((cx + math.cos(a) * rx * rr) * ss,
                            (cy + math.sin(a) * ry * rr) * ss))
            d.polygon(pts, fill=255)
        return draw_mask(h, w, dr, ss=2)

    def shard_mask(x, ybase, ht, wd, lean):
        def dr(d, ss):
            d.polygon([((x - wd) * ss, ybase * ss),
                       ((x + wd * 0.9) * ss, (ybase - ht * 0.06) * ss),
                       ((x + wd * 0.30 + lean) * ss, (ybase - ht) * ss),
                       ((x - wd * 0.50 + lean * 0.4) * ss, (ybase - ht * 0.52) * ss)], fill=255)
        return draw_mask(h, w, dr, ss=2)

    specs = [
        (5, (0.62, 0.78), (150, 290), 0.86, 0.16),
        (5, (0.84, 1.00), (200, 360), 0.46, 0.18),
        (4, (1.10, 1.30), (260, 450), 0.06, 0.20),
    ]
    for li, (cnt, cyr, rr, dep, sp) in enumerate(specs):
        for i in range(cnt):
            cx = w * (0.02 + 0.98 * (i + rng.random() * 0.85) / cnt)
            cy = h * (cyr[0] + rng.random() * (cyr[1] - cyr[0]))
            rx = rr[0] + rng.random() * (rr[1] - rr[0])
            ry = rx * (0.50 + rng.random() * 0.40)
            pieces.append((boulder_mask(cx, cy, rx, ry, 0.030 + li * 0.008, sp),
                           dep + rng.normal(0, 0.03)))
        for _ in range(2 + (2 - li)):
            x = rng.random() * w
            ht = h * (0.14 + rng.random() * 0.26) * (1.0 - li * 0.16)
            pieces.append((shard_mask(x, h * (0.70 + rng.random() * 0.32), ht,
                                      34 + rng.random() * 62, rng.normal(0, 26)),
                           dep + rng.normal(0, 0.03)))

    pieces.sort(key=lambda t: -t[1])          # far first

    strata = warp(fbm(h, w, 4, 4, seed + 5) * 0.55 + ridged(h, w, 4, 11, seed + 8) * 0.45,
                  h, w, seed + 21, 26, 3)
    grit = fbm(h, w, 4, 44, seed + 51)
    crack = smoothstep(0.80, 1.0, ridged(h, w, 4, 20, seed + 63))
    gx = np.gradient(blur(strata, 3), axis=1)
    gy = np.gradient(blur(strata, 3), axis=0)
    micro = sat(0.5 + (-gx * 0.9 - gy * 1.9) * 20.0)

    rgb = np.zeros((h, w, 3), np.float32)
    alpha = np.zeros((h, w), np.float32)

    for m, dep in pieces:
        dep = float(np.clip(dep, 0.0, 1.0))
        near = 1.0 - dep
        form = form_shade(m, 105, -0.60, -0.80, 130.0)
        base = lerp(np.array([0.0042, 0.0082, 0.0125], np.float32),
                    np.array([0.0150, 0.0215, 0.0260], np.float32),
                    (strata * 0.7 + grit * 0.3)[..., None])
        c = base * (0.16 + 1.35 * form[..., None]) * (0.50 + 0.75 * micro[..., None])
        c *= (1.0 - 0.60 * crack)[..., None]
        c = lerp(np.array([0.0075, 0.0175, 0.0300], np.float32), c,
                 np.float32(0.22 + 0.78 * near))
        c += rim_light(m, -3, -4, 2.6)[..., None] * lerp(TEAL, CYAN, 0.18) * (0.30 + 0.45 * near)

        if near > 0.75:
            g = np.zeros((h, w), np.float32)
            for _ in range(12):
                px, py = rng.random() * w, rng.random() * h
                if m[int(min(h - 1, py)), int(min(w - 1, px))] > 0.6:
                    stamp_radial(g, px, py, rng.integers(4, 11), 2.6, 1.0)
            g = sat(g) * m
            c += blur(g, 13)[..., None] * lerp(CYAN, CORAL, 0.18) * 0.26
            c += g[..., None] * PALE * 0.18

        # contact shadow so pieces sit in front of one another
        sh = sat(blur(np.roll(np.roll(m, -10, axis=0), 8, axis=1), 16) - m * 0.7)
        rgb *= (1.0 - 0.55 * sh)[..., None]

        rgb = rgb * (1 - m[..., None]) + c * m[..., None]
        alpha = sat(alpha * (1 - m) + m)

    rgb = grain(rgb, 0.0059, seed)
    save_rgba(rgb, alpha, os.path.join(OUT, "rock.webp"), 74)
    return "rock.webp"


# ------------------------------------------------------------------ HULL ----

def gen_hull(seed=23):
    h, w = 980, 1560
    rng = np.random.default_rng(seed)
    xx, yy = grid(h, w)

    # A torn section of hull plating, listing to port, sunk into the sediment.
    tilt = math.radians(-7.0)
    piv = (w * 0.46, h * 0.95)

    def torn_edge(p0, p1, amp, n=44):
        pts = []
        for i in range(n + 1):
            t = i / n
            x = p0[0] + (p1[0] - p0[0]) * t
            y = p0[1] + (p1[1] - p0[1]) * t
            nx, ny = -(p1[1] - p0[1]), (p1[0] - p0[0])
            L = math.hypot(nx, ny) or 1.0
            k = (rng.normal(0, 1) * 0.6 + math.sin(t * 17 + rng.random()) * 0.4) * amp
            pts.append((x + nx / L * k, y + ny / L * k))
        return pts

    A = (w * 0.06, h * 0.62)
    B = (w * 0.92, h * 0.30)
    C = (w * 0.97, h * 1.05)
    D = (w * 0.02, h * 1.05)

    def plate(d, ss):
        pts = torn_edge(A, B, 34) + torn_edge(B, C, 16) + [C, D]
        d.polygon([(rot(p, piv, tilt)[0] * ss, rot(p, piv, tilt)[1] * ss) for p in pts],
                  fill=255)
    plate_m = draw_mask(h, w, plate, ss=2)

    def holes(d, ss):
        for _ in range(6):
            cx = w * (0.12 + rng.random() * 0.78)
            cy = h * (0.48 + rng.random() * 0.42)
            rx = 26 + rng.random() * 95
            ry = rx * (0.42 + rng.random() * 0.7)
            p = _tear(cx, cy, rx, ry, rng)
            d.polygon([(rot(q, piv, tilt)[0] * ss, rot(q, piv, tilt)[1] * ss) for q in p], fill=255)
    hole_m = draw_mask(h, w, holes, ss=2)
    mask = sat(plate_m - hole_m)

    # frames + rivet seams following the plate's rake
    rib_m = np.zeros((h, w), np.float32)
    riv_m = np.zeros((h, w), np.float32)
    for i in range(7):
        x = w * (0.08 + i * 0.135)
        top = h * 0.34 + (x / w) * -h * 0.10 + rng.normal(0, 22)
        p0 = rot((x, top), piv, tilt)
        p1 = rot((x + rng.normal(0, 20), h * 1.02), piv, tilt)
        stamp_stroke(rib_m, [p0, p1], [26, 30], 1.6)
        steps = 30
        for j in range(steps):
            t = j / steps
            rx = p0[0] + (p1[0] - p0[0]) * t
            ry = p0[1] + (p1[1] - p0[1]) * t
            stamp_radial(riv_m, rx, ry, 5.5, 1.4, 1.0)
    rib_m = sat(rib_m) * mask
    riv_m = sat(riv_m) * mask

    rustn = warp(fbm(h, w, 6, 7, seed + 2), h, w, seed + 4, 24, 4)
    patch = smoothstep(0.40, 0.70, fbm(h, w, 4, 3.5, seed + 6))
    grit = fbm(h, w, 4, 60, seed + 12)
    streak = fbm(h, w, 3, 1.4, seed + 15)
    streak = np.maximum(streak, fbm(h, w, 4, 30, seed + 16) * 0.75)
    streak = _drip(streak)

    steel = lerp(np.array([0.0090, 0.0145, 0.0195], np.float32),
                 np.array([0.0250, 0.0320, 0.0370], np.float32), rustn[..., None])
    rust = lerp(RUST * 0.20, AMBER * 0.14, rustn[..., None])
    rgb = lerp(steel, rust, (patch * (0.30 + 0.50 * rustn))[..., None])
    rgb *= (0.60 + 0.50 * grit[..., None])
    rgb = lerp(rgb, rust * 0.62, (smoothstep(0.52, 0.92, streak) * 0.42)[..., None])

    rgb *= (0.42 + 0.92 * form_shade(mask, 46, -0.55, -0.83, 40.0)[..., None])
    gx = np.gradient(blur(rustn, 5), axis=1)
    gy = np.gradient(blur(rustn, 5), axis=0)
    rgb *= (0.66 + 0.72 * sat(0.5 + (-gx - gy * 1.8) * 20.0))[..., None]

    # frames read as a subtle swell; rivets as raised beads
    rgb += (blur(rib_m, 8) * 0.5)[..., None] * np.array([0.014, 0.021, 0.024], np.float32)
    hi = sat(shift(riv_m, -1, -1) - riv_m * 0.6)
    lo = sat(riv_m - shift(riv_m, -2, -2))
    rgb += hi[..., None] * BONE * 0.085
    rgb -= lo[..., None] * rgb * 0.45

    # encrusting growth along the seams
    enc = smoothstep(0.60, 0.88, fbm(h, w, 5, 14, seed + 27)) * sat(rib_m + 0.35)
    rgb = lerp(rgb, TEAL * 0.28, (enc * 0.40 * mask)[..., None])

    dep = sat(1.0 - yy / h) ** 1.45
    rgb = lerp(rgb, MIDNIGHT * 0.38, (dep * 0.68)[..., None])

    rgb += rim_light(mask, -3, -4, 3.0)[..., None] * TEAL * 0.85
    rgb += edge_band(sat(hole_m * plate_m), 5, 1.5)[..., None] * TEAL * 0.55

    g = np.zeros((h, w), np.float32)
    for _ in range(34):
        px, py = rng.random() * w, h * (0.40 + rng.random() * 0.6)
        if mask[int(min(h - 1, py)), int(min(w - 1, px))] > 0.6:
            stamp_radial(g, px, py, rng.integers(4, 11), 2.5, 1.0)
    g = sat(g) * mask
    rgb += blur(g, 14)[..., None] * CYAN * 0.24 + g[..., None] * PALE * 0.16

    alpha = sat(mask) * lerp(1.0, 0.62, dep)
    rgb = grain(rgb, 0.0072, seed)
    save_rgba(rgb, alpha, os.path.join(OUT, "hull.webp"), 74)
    return "hull.webp"


def _tear(cx, cy, rx, ry, rng):
    """Smoothly irregular opening — torn plate, not a cartoon splat."""
    ph, ph2, ph3 = rng.random() * 6.3, rng.random() * 6.3, rng.random() * 6.3
    pts = []
    for i in range(56):
        a = i / 56 * 6.283185
        rr = (1.0 + 0.26 * math.sin(a * 2 + ph) + 0.14 * math.sin(a * 3 - ph2)
              + 0.07 * math.sin(a * 5 + ph3))
        pts.append((cx + math.cos(a) * rx * rr, cy + math.sin(a) * ry * rr))
    return pts


def _drip(a):
    """Smear a field downward so rust reads as running corrosion."""
    out = a.copy()
    acc = a.copy()
    for k in (2, 5, 11, 23, 47):
        acc = np.maximum(acc * 0.965, np.roll(acc, k, axis=0) * 0.985)
        out = np.maximum(out, acc)
    return out


# ----------------------------------------------------------------- JELLY ----

def gen_jelly(seed=31):
    h, w = 1180, 900
    rng = np.random.default_rng(seed)
    xx, yy = grid(h, w)
    cx, cy = w * 0.5, h * 0.30
    rx, ry = w * 0.27, h * 0.170

    def bell(d, ss):
        poly = []
        for a in np.linspace(math.pi, 2 * math.pi, 110):
            k = 1.0 + 0.018 * math.sin(a * 6)
            poly.append(((cx + math.cos(a) * rx * k) * ss, (cy + math.sin(a) * ry * k) * ss))
        for a in np.linspace(0, math.pi, 110):
            sc = 1.0 + 0.052 * math.sin(a * 13)
            poly.append(((cx + math.cos(a) * rx * sc) * ss,
                         (cy + math.sin(a) * ry * 0.58 * sc) * ss))
        d.polygon(poly, fill=255)
    bell_m = draw_mask(h, w, bell, ss=2)

    arms = np.zeros((h, w), np.float32)
    for i in range(5):
        x0 = cx + (i - 2) * rx * 0.28
        ph = rng.random() * 6.28
        length = h * (0.28 + rng.random() * 0.18)
        pts, wid = [], []
        for s in range(25):
            t = s / 24
            pts.append((x0 + math.sin(ph + t * 3.4) * 30 * t + (i - 2) * 10 * t,
                        cy + ry * 0.46 + t * length))
            wid.append((24 - 15 * t) * (0.8 + 0.35 * rng.random()) * (0.35 + 0.9 * max(0.0, math.sin(min(1.0, t * 1.4 + 0.1) * 3.1416)) ** 0.4))
        stamp_stroke(arms, pts, wid, 2.2)

    tent = np.zeros((h, w), np.float32)
    for i in range(30):
        x0 = cx + math.cos(i / 30 * 6.283) * rx * (0.84 + rng.random() * 0.18)
        ph = rng.random() * 6.28
        amp = 12 + rng.random() * 40
        freq = 2.0 + rng.random() * 2.6
        length = h * (0.30 + rng.random() * 0.56)
        pts, wid = [], []
        for s in range(33):
            t = s / 32
            pts.append((x0 + math.sin(ph + t * freq * 3.0) * amp * (t ** 1.2)
                        + math.sin(ph * 2 + t * 9) * 4,
                        cy + ry * 0.52 + t * length))
            wid.append(3.2 * (1.0 - 0.78 * t) + 0.85)
        stamp_stroke(tent, pts, wid, 1.3)

    veins = ridged(h, w, 4, 16, seed + 3)
    radial_v = sat(1.0 - np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2))

    rgb = np.zeros((h, w, 3), np.float32)
    body = lerp(CYAN * 0.24, PALE * 0.46, (radial_v ** 1.6)[..., None])
    body = lerp(body, CORAL * 0.50, (smoothstep(0.50, 1.0, radial_v) * 0.45)[..., None])
    rgb += body * bell_m[..., None]
    rgb += (veins * bell_m * (0.20 + 0.45 * radial_v))[..., None] * CYAN * 0.38
    rgb *= (0.75 + 0.55 * form_shade(bell_m, 26, -0.5, -0.86, 26.0)[..., None])

    core = np.zeros((h, w), np.float32)
    for i in range(4):
        a = i / 4 * 6.283 + 0.7
        stamp_radial(core, cx + math.cos(a) * rx * 0.34, cy + ry * 0.10 + math.sin(a) * ry * 0.22,
                     rx * 0.26, 2.0, 1.0)
    core = sat(core) * bell_m
    rgb += core[..., None] * CORAL * 0.80
    rgb += blur(core, 24)[..., None] * CORAL * 0.32

    rgb += arms[..., None] * lerp(CORAL * 0.48, CYAN * 0.32, 0.45)
    rgb += tent[..., None] * CYAN * 0.38

    ring = edge_band(bell_m, 5, 1.8)
    rgb += ring[..., None] * PALE * 0.72
    rgb += blur(ring, 18)[..., None] * CYAN * 0.50

    halo = blur(sat(bell_m + arms * 0.6 + tent * 0.4), 50)
    rgb += halo[..., None] * CYAN * 0.28

    alpha = sat(bell_m * (0.30 + 0.42 * radial_v + 0.55 * ring)
                + arms * 0.58 + tent * 0.82 + halo * 0.18)
    alpha = np.minimum(alpha, 1.0)
    rgb = grain(rgb, 0.0036, seed)
    save_rgba(rgb, alpha, os.path.join(OUT, "jelly.webp"), 74)
    return "jelly.webp"


# ----------------------------------------------------------------- CORAL ----

def gen_coral(seed=43):
    h, w = 900, 1300
    rng = np.random.default_rng(seed)
    mask = np.zeros((h, w), np.float32)
    tips = []

    def branch(x, y, ang, length, width, depth):
        if depth <= 0 or width < 1.6:
            tips.append((x, y, width))
            return
        segs = 7
        pts, wid = [], []
        a = ang
        for s in range(segs + 1):
            t = s / segs
            pts.append((x + math.cos(a) * length * t, y + math.sin(a) * length * t))
            wid.append(width * (1.0 - 0.30 * t))
            a += rng.normal(0, 0.06)
        stamp_stroke(mask, pts, wid, 1.3)
        ex, ey = pts[-1]
        ew = wid[-1]
        n = 2 if rng.random() < 0.60 else 3
        for i in range(n):
            spread = (i - (n - 1) / 2) * (0.50 + rng.random() * 0.30)
            branch(ex, ey, ang + spread + rng.normal(0, 0.09),
                   length * (0.70 + rng.random() * 0.14),
                   ew * (0.745 + rng.random() * 0.075), depth - 1)

    for i in range(5):
        bx = w * (0.11 + i * 0.185) + rng.normal(0, 36)
        branch(bx, h + 40, -1.5708 + rng.normal(0, 0.20),
               h * (0.155 + rng.random() * 0.055), 42 + rng.random() * 14, 5)
    mask = sat(mask)

    fan = np.zeros((h, w), np.float32)
    fcx, fcy = w * 0.79, h * 1.10
    for i in range(40):
        a = -2.62 + i / 39 * 2.15
        pts, wid = [], []
        for s in range(16):
            t = s / 15
            r = h * 0.80 * t
            pts.append((fcx + math.cos(a + math.sin(t * 2.6) * 0.10) * r * 0.80,
                        fcy + math.sin(a) * r))
            wid.append(3.6 * (1 - 0.55 * t) + 0.7)
        stamp_stroke(fan, pts, wid, 1.2)
    # cross-links so the fan reads as mesh, not spokes
    for j in range(9):
        rr = h * 0.80 * (0.25 + j * 0.088)
        pts, wid = [], []
        for i in range(30):
            a = -2.62 + i / 29 * 2.15
            pts.append((fcx + math.cos(a) * rr * 0.80, fcy + math.sin(a) * rr))
            wid.append(1.9)
        stamp_stroke(fan, pts, wid, 1.1)
    fan = sat(fan)

    tex = fbm(h, w, 5, 14, seed + 2)
    bumps = fbm(h, w, 4, 52, seed + 7)

    rgb = np.zeros((h, w, 3), np.float32)
    body = lerp(np.array([0.0130, 0.0032, 0.0058], np.float32), CORAL * 0.082, tex[..., None])
    body *= (0.60 + 0.66 * bumps[..., None])
    body *= (0.45 + 0.95 * form_shade(mask, 9, -0.6, -0.8, 22.0)[..., None])
    rgb += body * mask[..., None]
    rgb += (fan * (1 - mask))[..., None] * lerp(CORAL * 0.05, TEAL * 0.22, 0.6)

    rgb += rim_light(mask, -3, -4, 2.4)[..., None] * lerp(CORAL, PALE, 0.30) * 0.32

    glow = np.zeros((h, w), np.float32)
    for (tx, ty, tw) in tips:
        stamp_radial(glow, tx, ty, max(6, tw * 3.0), 2.0, 1.0)
    glow = sat(glow)
    rgb += glow[..., None] * lerp(PALE, CORAL, 0.22) * 1.15
    rgb += blur(glow, 20)[..., None] * lerp(CORAL, CYAN, 0.25) * 0.60
    rgb += blur(glow, 58)[..., None] * CORAL * 0.20

    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    rgb *= (0.42 + 0.85 * (1 - yy) ** 1.15)

    alpha = np.minimum(sat(mask + fan * 0.52 + blur(glow, 24) * 0.28), 1.0)
    rgb = grain(rgb, 0.0045, seed)
    save_rgba(rgb, alpha, os.path.join(OUT, "coral.webp"), 74)
    return "coral.webp"


# ---------------------------------------------------------------- STATUE ----

def gen_statue(seed=57):
    h, w = 1250, 820
    rng = np.random.default_rng(seed)
    xx, yy = grid(h, w)
    cx = w * 0.50
    tilt = math.radians(6.5)
    piv = (cx, h * 0.98)

    hx, hy = cx - w * 0.005, h * 0.215          # head centre
    hrx, hry = w * 0.094, h * 0.086

    def R(p):
        return rot(p, piv, tilt)

    def poly(d, ss, pts, fill=255):
        d.polygon([(R(p)[0] * ss, R(p)[1] * ss) for p in pts], fill=fill)

    def figure(d, ss):
        # drapery / torso, buried at the base
        poly(d, ss, [(cx - w * 0.215, h * 1.02), (cx + w * 0.215, h * 1.02),
                     (cx + w * 0.180, h * 0.62), (cx + w * 0.150, h * 0.44),
                     (cx - w * 0.148, h * 0.44), (cx - w * 0.182, h * 0.62)])
        # shoulders — asymmetric, right one sheared off
        poly(d, ss, ellipse_pts(cx - w * 0.058, h * 0.442, w * 0.158, h * 0.058, 40, -0.06, 0, None))
        poly(d, ss, ellipse_pts(cx + w * 0.085, h * 0.450, w * 0.095, h * 0.048, 40, 0.10, 0, None))
        # neck
        poly(d, ss, [(cx - w * 0.042, h * 0.455), (cx + w * 0.042, h * 0.455),
                     (cx + w * 0.036, h * 0.300), (cx - w * 0.036, h * 0.300)])
        # head + cranium mass
        poly(d, ss, ellipse_pts(hx, hy, hrx, hry, 56, 0.0, 0, None))
        poly(d, ss, ellipse_pts(hx, hy - hry * 0.42, hrx * 1.04, hry * 0.72, 56, 0.0, 0, None))
        poly(d, ss, ellipse_pts(hx, hy + hry * 0.55, hrx * 0.78, hry * 0.50, 40, 0.0, 0, None))
        # nose bridge silhouette nudge
        poly(d, ss, [(hx - hrx * 0.10, hy - hry * 0.10), (hx + hrx * 0.14, hy + hry * 0.10),
                     (hx - hrx * 0.06, hy + hry * 0.30)])
        # broken raised arm
        poly(d, ss, [(cx + w * 0.135, h * 0.480), (cx + w * 0.243, h * 0.348),
                     (cx + w * 0.296, h * 0.388), (cx + w * 0.196, h * 0.524)])

    mask = draw_mask(h, w, figure, ss=2)

    ero = fbm(h, w, 5, 10, seed + 3)
    mask = sat(smoothstep(0.34, 0.54, blur(mask, 1.6) * (0.70 + 0.58 * ero)))
    frac = smoothstep(0.028, 0.0, np.abs((yy - h * 0.585) / h + (xx - cx) / w * 0.16
                                         + (fbm(h, w, 4, 9, seed + 19) - 0.5) * 0.055))
    mask = sat(mask - frac * 0.62)

    # sediment mound the figure is sinking into
    sed_line = h * 0.855 - noise_line(w, 2.5, 4, seed + 71) * h * 0.10
    sed = smoothstep(sed_line[None, :] - 8, sed_line[None, :] + 26, yy)
    sed = sat(sed)
    mask = sat(np.maximum(mask * (1.0 - sed * 0.96), sed))

    stone = fbm(h, w, 6, 8, seed + 5)
    pit = fbm(h, w, 4, 52, seed + 11)
    gx = np.gradient(blur(stone, 4), axis=1)
    gy = np.gradient(blur(stone, 4), axis=0)
    lam = sat(0.5 + (-gx * 1.5 - gy * 1.9) * 22.0)

    base = lerp(np.array([0.030, 0.042, 0.046], np.float32),
                np.array([0.098, 0.108, 0.104], np.float32), stone[..., None])
    rgb = base * (0.40 + 1.00 * lam[..., None]) * (0.72 + 0.5 * pit[..., None])
    rgb *= (0.45 + 0.95 * form_shade(mask, 26, -0.66, -0.75, 30.0)[..., None])

    # ---- carved features (shading only, light from upper-left)
    feat = np.zeros((h, w), np.float32)      # positive = catches light
    dark = np.zeros((h, w), np.float32)      # negative = recessed
    ex = hrx * 0.42
    for s in (-1, 1):
        p = R((hx + s * ex, hy + hry * 0.02))
        stamp_radial(dark, p[0], p[1], hrx * 0.30, 1.6, 1.0)
    p = R((hx, hy - hry * 0.30))
    stamp_radial(dark, p[0], p[1], hrx * 0.80, 1.8, 0.55)          # brow shadow
    nose = []
    nw = []
    for t in np.linspace(0, 1, 6):
        nose.append(R((hx - hrx * 0.02 + t * hrx * 0.04, hy - hry * 0.18 + t * hry * 0.50)))
        nw.append(hrx * (0.10 - 0.02 * t))
    stamp_stroke(feat, nose, nw, 1.6)
    p = R((hx + hrx * 0.12, hy + hry * 0.30))
    stamp_radial(dark, p[0], p[1], hrx * 0.22, 1.8, 0.7)           # nostril shadow
    lip = [R((hx - hrx * 0.30, hy + hry * 0.52)), R((hx + hrx * 0.28, hy + hry * 0.50))]
    stamp_stroke(dark, lip, [hrx * 0.09, hrx * 0.08], 1.8)
    p = R((hx, hy + hry * 1.02))
    stamp_radial(dark, p[0], p[1], hrx * 0.75, 1.6, 0.55)          # under-chin
    # drapery folds
    fx = cx - w * 0.20
    while fx < cx + w * 0.20:
        ph = rng.random() * 6.28
        sway = 10 + rng.random() * 16
        pts = [R((fx + math.sin(t * 2.0 + ph) * sway + t * rng.normal(0, 14),
                  h * (0.47 + t * 0.52))) for t in np.linspace(0, 1, 9)]
        wd = 6 + rng.random() * 9
        stamp_stroke(dark, pts, [wd] * 9, 2.6)
        stamp_stroke(feat, [(q[0] - wd * 1.25, q[1] - 3) for q in pts],
                     [wd * 0.42] * 9, 2.2)
        fx += w * 0.030 + rng.random() * w * 0.038

    feat = blur(sat(feat), 2.5) * mask
    dark = blur(sat(dark), 3.0) * mask
    rgb *= (1.0 - 0.62 * dark)[..., None]
    rgb += feat[..., None] * BONE * 0.030

    ao = sat(1.0 - blur(mask, 22) * 0.5)
    rgb *= (0.58 + 0.58 * ao[..., None])

    col = smoothstep(0.58, 0.86, fbm(h, w, 5, 12, seed + 31))
    colc = smoothstep(0.62, 0.90, fbm(h, w, 5, 18, seed + 37))
    rgb = lerp(rgb, CORAL * 0.26, (col * 0.50 * mask)[..., None])
    rgb = lerp(rgb, TEAL * 0.70, (colc * 0.42 * mask)[..., None])

    # sediment reads cooler and softer than the carved stone
    sedc = lerp(MIDNIGHT * 0.30, DEEP * 0.26, fbm(h, w, 4, 6, seed + 77)[..., None])
    sedc *= (0.70 + 0.55 * fbm(h, w, 4, 40, seed + 79)[..., None])
    sedc += rim_light(sed, -2, -3, 3.0)[..., None] * TEAL * 0.30
    rgb = lerp(rgb, sedc, (sed * 0.94)[..., None])

    glow = np.zeros((h, w), np.float32)
    for _ in range(46):
        px, py = rng.random() * w, rng.random() * h
        iy, ix = int(min(h - 1, py)), int(min(w - 1, px))
        if mask[iy, ix] > 0.6 and col[iy, ix] > 0.42:
            stamp_radial(glow, px, py, rng.integers(4, 12), 2.4, 1.0)
    glow = sat(glow) * mask
    rgb += glow[..., None] * PALE * 0.28 + blur(glow, 17)[..., None] * CORAL * 0.24

    rgb += rim_light(mask, -4, -5, 3.0)[..., None] * lerp(TEAL, CYAN, 0.28) * 0.75

    dep = sat(1.0 - yy / h) ** 1.6
    rgb = lerp(rgb, MIDNIGHT * 0.40, (dep * 0.46)[..., None])
    rgb *= 0.94

    alpha = sat(mask)
    rgb = grain(rgb, 0.0063, seed)
    save_rgba(rgb, alpha, os.path.join(OUT, "statue.webp"), 74)
    return "statue.webp"


if __name__ == "__main__":
    import sys
    only = sys.argv[1:] if len(sys.argv) > 1 else None
    fns = {"kelp": gen_kelp, "rock": gen_rock, "hull": gen_hull,
           "jelly": gen_jelly, "coral": gen_coral, "statue": gen_statue}
    for k, fn in fns.items():
        if only and k not in only:
            continue
        name = fn()
        p = os.path.join(OUT, name)
        print(f"{name:14s} {os.path.getsize(p)/1024:7.1f} KB")
