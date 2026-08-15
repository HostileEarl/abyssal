# Abyssal

A single-page, five-chapter descent into a fictional deep-sea trench, built as a
cinematic scrolling editorial. One continuous WebGL camera path runs from the
surface light down to the trench floor at 4 186 m; the page layered over it is a
scientific-editorial spread — oversized serif headings, a live depth tracker,
sonar labels, plates and a bathymetric chart.

Everything on the page is generated. No photographs, no icon sets, no remote
fonts, no frameworks, no build step, no analytics.

## Running it

Any static server works. From this directory:

```bash
python -m http.server 8899
```

Then open `http://localhost:8899`. All runtime paths are relative, so the site
also works unchanged from a GitHub Pages project subpath
(`https://user.github.io/repo/`).

## Layout

```
index.html              markup, copy, foreground layer stack
css/abyssal.css         the whole design system
js/main.js              scroll orchestration, reveals, nav, cursor, tracker
js/scene.js             the WebGL trench: geometry, shaders, post chain
vendor/three.module.min.js
assets/img/*.webp       six cinematic stills used in the editorial cards
assets/cutouts/*.webp   six alpha cutouts used as foreground layers
tools/                  the generators that produced everything in assets/
```

## The environmental layer (`js/scene.js`)

A single `CatmullRomCurve3` carries the camera from y = +14 to y = −258, with a
second curve carrying the look-at target so each chapter arrives on a composed
shot rather than a cut. Scroll sets a target `t`; the render loop eases toward
it and adds a slow ambient drift, so the sub always feels like it is being
carried rather than dragged.

Built at runtime: canyon walls and a back wall (displaced planes), the trench
floor, 150 instanced boulders, six terrace ledges, four wrecks (a tapered hull
with deck houses, funnel, mast, rigging and broken ribs), 46 instanced coral
colonies grown recursively, a statue on the floor, kelp near the surface, nine
volumetric god-ray planes, ~2 600 marine-snow motes, ~420 rising bubbles, and a
bioluminescent point field that pulses.

One custom `ShaderMaterial` covers every solid surface: lambert daylight that
fades with depth, a submersible lamp that travels with the camera, animated
caustics that only exist near the surface, a warm source at the vent field, a
Fresnel rim, and exponential depth fog whose colour warms toward the surface.
It applies `instanceMatrix` itself, since a raw vertex shader does not get that
for free.

Post-processing is hand-rolled rather than pulled from the addons: bright pass →
two ping-pong blur pairs → a composite pass doing bloom, radial chromatic
aberration, a filmic shoulder, linear→sRGB encode, film grain and a port
vignette.

Scenery is rejection-sampled against the camera path so nothing crowds the lens,
particles fade in the near field, and point sprites are size-clamped.

## Motion and reduced motion

Headings are split into words and revealed by a sine ripple over a linear
stagger — a swell passing through the line rather than a queue. Supporting
elements reveal individually. Foreground cutouts arrive at full opacity, stay
pinned while their chapter holds the frame, then fade and blur away during the
handoff to the next.

Under `prefers-reduced-motion: reduce` the complete reading experience is kept
and all movement is dropped: text is shown immediately, the scene renders only
when the reader scrolls (no drift, no particle motion, no eased interpolation),
the foreground stops blurring and parallaxing, the footage treatment stops, and
the custom cursor is disabled in favour of the system one.

## Regenerating the assets

The image generators are pure NumPy + Pillow and are deterministic:

```bash
cd tools
python gen_stills.py            # assets/img/*.webp   (or name one: wreck)
python gen_cutouts.py           # assets/cutouts/*.webp
```

`gen_common.py` holds the shared palette and the primitives they are painted
with — value/fbm/ridged noise, domain warping, box-approximated gaussian blur,
variable-width stroke stamping, form shading from a mask's own distance field,
bloom, chromatic aberration, grain, vignette and a filmic tonemap.

The stills are composed as shots, not textures: a water column, light shafts,
backscatter haze so dark subjects read, a subject, then foreground particulate.
The cutouts are bottom-anchored with true alpha so they can be pinned to the
base of the viewport.

## Accessibility

Semantic landmarks with labelled navigation, a skip link, one `h1` and four
`h2`s, alt text on every editorial image (decorative foreground layers are
`alt=""` inside an `aria-hidden` container), `aria-current` on the active
chapter, an `aria-pressed` footage toggle whose label flips between Play and
Pause, focus-visible outlines, Escape-to-close and focus restoration on the
mobile menu, and a scripting fallback that reveals all content if the module
fails to boot.
