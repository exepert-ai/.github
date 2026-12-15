"""Builds the org profile's pictures in this folder.

    python make_art.py <landing-page capture.png> <brain_vertex_low.obj>
    python make_art.py banners <exepert-lanes docs/media> <exepert-runner docs/media>

The capture is a 1440x1500 screenshot of https://www.exepert.com/ taken
logged out (headless Edge, SwiftShader WebGL); this script cuts the hero and
the AI Lab demo from it and frames them.

The banner's brain is the point cloud EXEPERT's particle brain is built from:
models/brain_vertex_low.obj from https://github.com/nxxcxx/Neural-Network
(MIT; see CREDITS.md). It turns 360 degrees every 24 seconds inside a
scanner frame, with callouts for its regions. The pixel crew is drawn from
the grids below: original characters.

Needs Pillow.
"""

import base64
import io
import math
import pathlib
import random
import sys

from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = pathlib.Path(__file__).resolve().parent

BG = "#07080a"
PANEL = "#0d0f13"
LIME = "#c8f000"
MAGENTA = "#ff3ea5"
CYAN = "#2de2e6"
TEXT = "#d4d7dd"
DIM = "#8a8f98"
FAINT = "#3a3f48"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, 'Liberation Mono', monospace"
SANS = "system-ui, -apple-system, 'Segoe UI', Inter, sans-serif"


def png_data_uri(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


# ---------------------------------------------------------------------------
# The banner


SPIN_SECONDS = 24  # one full turn
ORBIT_STOPS = 64  # keyframes per turn; straight lines between them stay within 0.12% of the circle
BANDS = 240  # dots turn in bands of equal angle around the spin axis (1.5 degrees each)
TIERS = tuple((colour, size) for colour in ("#2f6dff", "#3d82ff", "#4f97ff", "#6fb2ff", "#9ccaff") for size in (2.2, 3.2))


def orbit_keyframes(name: str, value, with_depth: bool) -> str:
    """One turn as ORBIT_STOPS keyframes. value(c) gives the transform at
    cos(angle) = c; with_depth adds the dots' stroke-opacity (front 1, back .12)."""
    stops = []
    for i in range(ORBIT_STOPS + 1):
        angle = 2 * math.pi * i / ORBIT_STOPS
        c, s = math.cos(angle), math.sin(angle)
        body = f"transform:{value(c)}"
        if with_depth:
            body += f";stroke-opacity:{0.56 - 0.44 * s:.3f}"
        stops.append(f"{100 * i / ORBIT_STOPS:.4f}%{{{body}}}")
    return f"@keyframes {name}{{{''.join(stops)}}}"


def load_brain(obj_path: pathlib.Path, stride: int = 7) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]]]:
    """The brain point cloud behind EXEPERT's particle brain: every vertex,
    and every `stride`-th one to draw.

    It is `models/brain_vertex_low.obj` from nxxcxx/Neural-Network (MIT; see
    CREDITS.md). Centred here: x runs across, y up, and the frontal lobe sits
    at -z.
    """
    raw = [
        tuple(float(value) for value in line.split()[1:4])
        for line in obj_path.read_text(encoding="utf-8").splitlines()
        if line.startswith("v ")
    ]
    mid = [(min(p[i] for p in raw) + max(p[i] for p in raw)) / 2 for i in range(3)]
    every = [(x - mid[0], y - mid[1], z - mid[2]) for x, y, z in raw]
    return every, every[::stride]


# Region callouts: a target on the region's surface (snapped to the nearest
# vertex), its label, what it does (textbook generalisations), and the slot
# its label sits in. Sides are chosen so labels in one slot come round apart.
REGIONS = [
    ("PARIETAL LOBE", "touch, spatial sense", (-35, 45, 40), ("left", "upper")),
    ("FRONTAL LOBE", "planning, decisions", (-35, 25, -70), ("left", "upper")),
    ("TEMPORAL LOBE", "hearing, memory", (-60, -30, -5), ("left", "lower")),
    ("MOTOR CORTEX", "movement", (30, 52, -10), ("right", "upper")),
    ("OCCIPITAL LOBE", "vision", (25, 0, 82), ("right", "upper")),
    ("TEMPORAL LOBE", "hearing, memory", (60, -30, -5), ("right", "lower")),
]


def phase_delay(phase: float) -> float:
    """The animation delay that makes cos(2πt/T) run as cos(2πt/T - phase)."""
    shift = (phase / (2 * math.pi)) * SPIN_SECONDS % SPIN_SECONDS
    return round(shift - SPIN_SECONDS, 3)


def brain_scan(cx: float, cy: float, scale: float, every, drawn) -> tuple[str, str]:
    """The turning brain and its region callouts; returns (svg, css).

    A dot at distance r from the spin axis and angle φ around it is drawn at
    x = r·cos(θ - φ), with depth r·sin(φ - θ). Dots with the same φ move
    together, so each band of φ is one path of dots, each at x = r, and the
    path's scaleX(cos) puts each where it belongs, whatever its r. Depth is
    its stroke-opacity (an opacity would need a layer per band). The dots
    are round stroke caps with a non-scaling stroke, so squeezing a band
    never squeezes a dot. Each band takes one colour and size from TIERS,
    and the bands' mix gives the cloud its spread.

    The page repaints the whole image whenever anything in it moves, and
    each animated shape adds to that, so the brain is BANDS shapes, each
    moving continuously, at whatever rate the screen refreshes.
    """
    rng = random.Random(5)
    half = SPIN_SECONDS / 2
    look = {band: rng.choice(TIERS) for band in range(BANDS)}
    bands: dict[int, list[tuple[float, float]]] = {}
    for x, y, z in drawn:
        band = round(math.atan2(z, x) / (2 * math.pi) * BANDS) % BANDS
        bands.setdefault(band, []).append((scale * math.hypot(x, z), -y * scale))
    dots = []
    for band, points in sorted(bands.items()):
        colour, size = look[band]
        path = "".join(f"M{r:.1f} {py:.1f}h.01" for r, py in points)
        delay = phase_delay(2 * math.pi * band / BANDS)
        dots.append(f'<path class="o" d="{path}" stroke="{colour}" stroke-width="{size}" style="animation-delay:{delay}s"/>')

    # Region callouts: labels in slots either side of the brain.
    hw = 285  # the label slots' distance from the centre
    slots_y = {"upper": -82, "lower": 66}
    callouts = []
    stretch_keyframes = []
    for name, role, target, (side, slot) in REGIONS:
        x, y, z = min(every, key=lambda p: sum((p[i] - target[i]) ** 2 for i in range(3)))
        amplitude = scale * math.hypot(x, z)
        phi = math.atan2(z, x)
        delay = phase_delay(phi)
        facing = (math.atan2(-x, z) % (2 * math.pi)) / (2 * math.pi) * SPIN_SECONDS
        show = round(facing - half, 3)
        py, sy = -y * scale, slots_y[slot]
        sign = -1 if side == "left" else 1
        edge = sign * hw
        knee = sign * (hw - 25)
        label_x = edge + sign * 16
        anchor = "end" if side == "left" else "start"
        stretch_keyframes.append(
            orbit_keyframes(f"st{len(callouts)}", lambda c, a=amplitude, k=knee: f"scaleX({a * c - k:.2f})", False)
            + orbit_keyframes(f"mk{len(callouts)}", lambda c, a=amplitude: f"translateX({a * c:.2f}px)", False)
        )
        callouts.append(
            f'<g class="co" style="animation-delay:{show}s">'
            f'<text x="{label_x + sign * 7}" y="{sy - 3}" text-anchor="{anchor}" class="m cn">{name}</text>'
            f'<text x="{label_x + sign * 7}" y="{sy + 12}" text-anchor="{anchor}" class="m cr">{role}</text>'
            f'<circle cx="{label_x}" cy="{sy}" r="2" fill="{LIME}"/>'
            f'<path d="M{label_x} {sy}H{knee}V{py:.1f}" fill="none" stroke="{LIME}" stroke-opacity=".7" stroke-width="1"/>'
            f'<g transform="translate({knee},{py:.1f})"><line class="sx" x1="0" y1="0" x2="1" y2="0" stroke="{LIME}" stroke-opacity=".7" '
            f'style="animation-name:st{len(callouts)};animation-delay:{delay}s"/></g>'
            f'<g class="ox" style="animation-name:mk{len(callouts)};animation-delay:{delay}s">'
            f'<circle r="7" cy="{py:.1f}" fill="none" stroke="{LIME}" stroke-width="1.2"/>'
            f'<circle r="2.2" cy="{py:.1f}" fill="{LIME}"/></g>'
            f"</g>"
        )

    svg = f"""
  <g transform="translate({cx},{cy})">{''.join(dots)}</g>
  <g transform="translate({cx},{cy})">{''.join(callouts)}</g>"""
    css = f"""
  .o{{animation:orbit {SPIN_SECONDS}s linear infinite;transform-origin:0 0;fill:none;stroke-linecap:round;vector-effect:non-scaling-stroke}}
  {orbit_keyframes("orbit", lambda c: f"scaleX({c if abs(c) > 0.001 else 0.001:.4f})", True)}
  .sx,.ox{{animation-duration:{SPIN_SECONDS}s;animation-timing-function:linear;animation-iteration-count:infinite}}
  {''.join(stretch_keyframes)}
  .co{{opacity:0;animation:callout {SPIN_SECONDS}s linear infinite}}
  @keyframes callout{{0%,41.6667%{{opacity:0}}46.875%,53.125%{{opacity:1}}58.3333%,100%{{opacity:0}}}}
  .cn{{font-size:12px;fill:{LIME};letter-spacing:2px;font-weight:700}}
  .cr{{font-size:12px;fill:{TEXT}}}"""
    return svg, css


def banner_svg(obj_path: pathlib.Path) -> str:
    w, h = 1280, 380
    cx, cy = 640, 190
    every, drawn = load_brain(obj_path)
    scan_svg, scan_css = brain_scan(cx, cy, 2.35, every, drawn)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="EXEPERT AI: the EXEPERT particle brain turns slowly, with callouts for each region as it comes round.">
<defs>
  <radialGradient id="glow" cx="50%" cy="50%" r="42%"><stop offset="0" stop-color="#0d2140" stop-opacity="0.95"/><stop offset="1" stop-color="{BG}" stop-opacity="0"/></radialGradient>
</defs>
<style>
  .m{{font-family:{MONO}}}
  {scan_css}
</style>
<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="14" fill="{BG}" stroke="{LIME}" stroke-opacity=".35"/>
<rect x="1" y="1" width="{w - 2}" height="{h - 2}" rx="13" fill="url(#glow)"/>
{scan_svg}
<text x="{w - 24}" y="{h - 18}" text-anchor="end" class="m" font-size="10" fill="{FAINT}">POINT CLOUD: NXXCXX/NEURAL-NETWORK (MIT) · ILLUSTRATIVE</text>
</svg>
"""


# ---------------------------------------------------------------------------
# The crew: original pixel characters

PALETTE = {
    "K": "#0b0c10",  # outline
    "H": "#1d2333",  # coat, dark
    "h": "#2d3550",  # coat, light
    "S": "#d9b694",  # skin
    "s": "#a8805f",  # skin shadow
    "V": LIME,       # visor / eyes
    "M": MAGENTA,
    "C": CYAN,
    "G": "#5b6270",  # metal, dark
    "g": "#9aa3b2",  # metal, light
    "W": "#eef2f6",  # highlight
    "P": "#262c3d",  # trousers
    "B": "#12141b",  # boots
    "R": "#7a1f4d",  # scarf shadow
}

# 16 x 24 each. "." is empty. Glow pixels (V, C, M) pulse.
RUNNER = """
................
.....KKKKKK.....
....KHHHHHHK....
...KHHhhhhHHK...
...KHhSSSSSHK...
...KHVVVVVVVK...
...KHSSSsSSHK...
...KHHSsssSHK...
....KMMMMMMK....
...KhRMMMMRhK...
..KhhhhhhhhhhK..
..KhHhhCChhHhK..
..KhHhhhhhhHhK..
.KShKhhhhhhKhSK.
.KS.KhhhhhhK.SK.
..C.KPPPPPPK....
..C.KPPKKPPK....
...CKPPK.KPPK...
....KPPK..KPPK..
....KPPK..KPPK..
...KBBBK..KBBK..
...KBBBK..KBBBK.
...KKKKK..KKKKK.
................
"""

WATCHER = """
................
....KKKKKKKK....
...KgggggggggK..
..KgGGGGGGGGgK..
..KgGSSSSSSGgK..
..KGVVKSSKVVGK..
..KGVVKSSKVVGK..
..KgSSSsSSSSgK..
...KSSsssSSK....
...KKSSSSSKK....
..KCHHHHHHHHCK..
.KhHHHhhhhHHHhK.
.KhHHHhVVhHHHhK.
.KhHHHhhhhHHHhK.
.KShHHhhhhHHhSK.
.KS.KHHHHHHK.SK.
....KPPPPPPK....
....KPPKKPPK....
....KPPK.KPPK...
....KPPK.KPPK...
....KPPK.KPPK...
...KBBBK.KBBBK..
...KKKKK.KKKKK..
................
"""

SYNTH = """
................
.....KKKKKK.....
....KWggggWK....
...KgggggggggK..
...KgGGGGGGgK...
...KgCCKKCCgK...
...KgGGGGGGgK...
...KgggMMgggK...
....KgggggggK...
.....KKGGKK.....
...KKggggggKK...
..KggGGGGGGggK..
..KgGGCCCCGGgK..
..KgGGGCCGGGgK..
..KggGGGGGGggK..
.KgK.KggggK.KgK.
.KCK.KGGGGK.KCK.
..K..KGGKGGK..K.
.....KGGKGGK....
.....KGGKGGK....
.....KggKggK....
....KgggKgggK...
....KKKKKKKKK...
................
"""

DECK = """
................
................
.......KK.......
.......KC.......
.......KK.......
.....KKKKKK.....
....KggggggK....
...KgGGGGGGgK...
..KgGKVVVVKGgK..
..KgGKVVVVKGgK..
..KgGGGGGGGGgK..
...KgggMMgggK...
....KKKKKKKK....
...KG......GK...
..KGK......KGK..
..KK........KK..
................
.....C....C.....
................
......C..C......
................
.......CC.......
................
................
"""

CREW = [
    ("RUNNER", "trains in exepert-runner", RUNNER),
    ("WATCHER", "keeps an eye on your lanes", WATCHER),
    ("SYNTH", "an agent, mid-task", SYNTH),
    ("DECK", "the drone with the uplink", DECK),
]


def sprite_rects(grid: str, scale: int) -> tuple[str, str]:
    """Solid pixels and glowing pixels, each as merged horizontal runs."""
    rows = [row for row in grid.strip("\n").split("\n")]
    width = max(len(row) for row in rows)
    solid, glow = [], []
    for y, row in enumerate(rows):
        row = row.ljust(width, ".")
        x = 0
        while x < width:
            key = row[x]
            if key == ".":
                x += 1
                continue
            run = 1
            while x + run < width and row[x + run] == key:
                run += 1
            rect = f'<rect x="{x * scale}" y="{y * scale}" width="{run * scale}" height="{scale}" fill="{PALETTE[key]}"/>'
            (glow if key in "VCM" else solid).append(rect)
            x += run
    return "".join(solid), "".join(glow)


def crew_svg() -> str:
    w, h = 1280, 360
    scale = 8
    slot = w / len(CREW)
    parts = []
    for index, (name, line, grid) in enumerate(CREW):
        sw, sh = 16 * scale, 24 * scale
        x = slot * index + (slot - sw) / 2
        y = 40
        solid, glow = sprite_rects(grid, scale)
        bob = "hover" if name == "DECK" else "bob"
        delay = index * 0.35
        parts.append(
            f'<g transform="translate({x:.0f},{y})">'
            f'<ellipse cx="{sw / 2}" cy="{sh + 10}" rx="{sw / 2.4:.0f}" ry="7" fill="{LIME}" opacity=".18"/>'
            f'<g class="{bob}" style="animation-delay:-{delay}s">{solid}<g class="glow" style="animation-delay:-{delay}s">{glow}</g></g>'
            f"</g>"
            f'<text x="{slot * index + slot / 2:.0f}" y="{y + sh + 52}" text-anchor="middle" class="n">{name}</text>'
            f'<text x="{slot * index + slot / 2:.0f}" y="{y + sh + 76}" text-anchor="middle" class="l">{line}</text>'
        )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="The crew: four original pixel characters">
<style>
  rect{{shape-rendering:crispEdges}}
  .n{{font-family:{MONO};font-size:15px;font-weight:700;letter-spacing:3px;fill:{LIME}}}
  .l{{font-family:{MONO};font-size:12px;fill:{DIM}}}
  .bob{{animation:bob 1.4s steps(2,end) infinite}}
  @keyframes bob{{0%,100%{{transform:translateY(0)}}50%{{transform:translateY(-6px)}}}}
  .hover{{animation:hover 2.2s steps(11,end) infinite}}
  @keyframes hover{{0%,100%{{transform:translateY(0)}}50%{{transform:translateY(-12px)}}}}
  .glow{{animation:glow 2.4s steps(6,end) infinite}}
  @keyframes glow{{0%,100%{{opacity:1}}50%{{opacity:.55}}}}
</style>
<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="14" fill="{BG}" stroke="{LIME}" stroke-opacity=".3"/>
<text x="24" y="30" font-family="{MONO}" font-size="12" fill="{DIM}" letter-spacing="2">// CREW.MANIFEST</text>
<line x1="40" y1="{40 + 24 * 8 + 18}" x2="{w - 40}" y2="{40 + 24 * 8 + 18}" stroke="{LIME}" stroke-opacity=".25"/>
{''.join(parts)}
</svg>
"""


# ---------------------------------------------------------------------------
# Framed screenshots


# ---------------------------------------------------------------------------
# The exepert-runner card: a still frame of the game, explained


def runner_card_svg() -> str:
    """A static card: the Runner game mid-jump, what the agent does and gets,
    and the determinism promise. Facts as in exepert-runner's README; the
    colours are the game's own render palette. Sized like the lanes card."""
    w, h = 1066, 492
    ground = 282
    sky, earth, mark = "#08080d", "#14151a", "#282a34"
    player, obstacle, hud = "#55b9ff", "#ff9e4a", "#b7bcc6"
    amber = "#ffb000"

    def callout(tx: float, ty: float, lx: float, ly: float, colour: str, label: str, value: str, anchor: str = "start", ring: float = 7) -> str:
        """A ring on the target, a leader to a dot, and the label beside it."""
        sign = 1 if anchor == "start" else -1
        if ty == ly:
            leader = f"M{lx} {ly}H{tx + (ring if lx > tx else -ring)}"
        else:
            leader = f"M{lx} {ly}H{tx}V{ty + (ring if ty < ly else -ring)}"
        return (
            f'<circle cx="{tx}" cy="{ty}" r="{ring}" fill="none" stroke="{colour}" stroke-width="1.5"/>'
            f'<circle cx="{tx}" cy="{ty}" r="2.4" fill="{colour}"/>'
            f'<path d="{leader}" fill="none" stroke="{colour}" stroke-opacity=".75"/>'
            f'<circle cx="{lx}" cy="{ly}" r="2.4" fill="{colour}"/>'
            f'<text x="{lx + sign * 10}" y="{ly - 6}" text-anchor="{anchor}" class="k" fill="{colour}">{label}</text>'
            f'<text x="{lx + sign * 10}" y="{ly + 22}" text-anchor="{anchor}" class="v">{value}</text>'
        )

    marks = "".join(f'<rect x="{x}" y="{ground + 18}" width="26" height="4" fill="{mark}"/>' for x in range(52, 1030, 64))
    rows = [
        (CYAN, "OBSERVE", "12 floats: player, next obstacle, pickup, speed"),
        (LIME, "REWARD", "+0.01 a step · +1 pickup · −1 crash"),
        (MAGENTA, "REPLAY", "same seed + same actions → same state digest"),
    ]
    spec = "".join(
        f'<text x="52" y="{386 + i * 40}" class="k" fill="{colour}">{label}</text>'
        f'<text x="212" y="{386 + i * 40}" class="v">{value}</text>'
        for i, (colour, label, value) in enumerate(rows)
    )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="exepert-runner: a still frame of the Runner game, mid-jump over an obstacle. Callouts: the action is 0 wait or 1 jump; a pickup is +1; a crash is -1 and ends the episode. Below: the agent observes 12 floats; reward is +0.01 a step, +1 a pickup, -1 a crash; the same seed and actions give the same state digest.">
<style>
  text{{font-family:{MONO}}}
  .k{{font-size:17px;font-weight:700;letter-spacing:3px}}
  .v{{font-size:22px;fill:{TEXT}}}
</style>
<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="12" fill="{BG}" stroke="{LIME}" stroke-opacity=".35"/>
<circle cx="26" cy="26" r="6" fill="{MAGENTA}"/><circle cx="46" cy="26" r="6" fill="{amber}"/><circle cx="66" cy="26" r="6" fill="{CYAN}"/>
<text x="{w / 2}" y="31" text-anchor="middle" font-size="15" fill="{DIM}" letter-spacing="2">// exepert-runner · Runner-v1 · 60 Hz</text>
<rect x="28" y="52" width="{w - 56}" height="{ground - 52}" fill="{sky}"/>
<rect x="28" y="{ground}" width="{w - 56}" height="40" fill="{earth}"/>
{marks}
<rect x="28" y="{ground}" width="{w - 56}" height="2" fill="{LIME}"/>
<text x="{w - 44}" y="84" text-anchor="end" font-size="16" fill="{hud}" letter-spacing="2">SCORE 23   TICK 1840</text>
<path d="M220 280Q335 60 480 280" fill="none" stroke="{player}" stroke-opacity=".45" stroke-width="2" stroke-dasharray="6 7"/>
<rect x="325" y="147" width="34" height="46" fill="{player}"/>
<rect x="385" y="222" width="40" height="60" fill="{obstacle}"/>
<rect x="640" y="150" width="22" height="22" fill="{LIME}"/>
{callout(342, 147, 276, 110, player, "ACTION", "0 wait · 1 jump", "end")}
{callout(651, 161, 712, 161, LIME, "PICKUP", "+1", ring=19)}
{callout(425, 252, 520, 252, obstacle, "CRASH", "−1, episode ends")}
{spec}
</svg>
"""


def font(size: int) -> ImageFont.ImageFont:
    for name in ("consola.ttf", "DejaVuSansMono.ttf", "Menlo.ttc"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def framed(shot: Image.Image, label: str, width: int) -> Image.Image:
    shot = shot.convert("RGB")
    scale = width / shot.width
    shot = shot.resize((width, round(shot.height * scale)), Image.LANCZOS)
    pad, bar = 14, 34
    out = Image.new("RGB", (width + pad * 2, shot.height + pad * 2 + bar), BG)
    draw = ImageDraw.Draw(out)
    draw.text((pad + 2, 11), "// " + label, fill=LIME, font=font(15))
    for i, colour in enumerate((MAGENTA, "#febc2e", CYAN)):
        cx = out.width - pad - 8 - i * 18
        draw.ellipse((cx - 5, 12, cx + 5, 22), fill=colour)
    out.paste(shot, (pad, bar + pad))
    # Scanlines over the picture only.
    lines = Image.new("RGBA", shot.size, (0, 0, 0, 0))
    line_draw = ImageDraw.Draw(lines)
    for y in range(0, shot.height, 3):
        line_draw.line((0, y, shot.width, y), fill=(0, 0, 0, 28))
    out.paste(Image.alpha_composite(out.crop((pad, bar + pad, pad + shot.width, bar + pad + shot.height)).convert("RGBA"), lines).convert("RGB"), (pad, bar + pad))
    # Frame and corner brackets.
    draw.rectangle((pad - 1, bar + pad - 1, pad + shot.width, bar + pad + shot.height), outline="#2a3307")
    arm = 26
    for x, y, dx, dy in (
        (pad - 6, bar + pad - 6, 1, 1),
        (pad + shot.width + 5, bar + pad - 6, -1, 1),
        (pad - 6, bar + pad + shot.height + 5, 1, -1),
        (pad + shot.width + 5, bar + pad + shot.height + 5, -1, -1),
    ):
        draw.line((x, y, x + dx * arm, y), fill=LIME, width=2)
        draw.line((x, y, x, y + dy * arm), fill=LIME, width=2)
    return out


def main() -> None:
    if sys.argv[1] == "banners":
        lanes_dir, runner_dir = pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
        (lanes_dir / "banner.svg").write_text(lanes_banner(), encoding="utf-8")
        (runner_dir / "banner.svg").write_text(runner_banner(), encoding="utf-8")
        print(f"wrote {lanes_dir / 'banner.svg'} and {runner_dir / 'banner.svg'}")
        return
    capture = Image.open(sys.argv[1]).convert("RGB")
    brain_obj = pathlib.Path(sys.argv[2])
    (HERE / "banner.svg").write_text(banner_svg(brain_obj), encoding="utf-8")
    (HERE / "crew.svg").write_text(crew_svg(), encoding="utf-8")
    (HERE / "runner-card.svg").write_text(runner_card_svg(), encoding="utf-8")
    hero = capture.crop((378, 22, 1303, 372))
    framed(hero, "EXEPERT.COM", 1200).save(HERE / "lab-home.png", optimize=True)
    demo = capture.crop((378, 395, 1303, 1148))
    framed(demo, "EXEPERT AI LAB  ·  SAMPLE DATA", 1200).save(HERE / "lab-ai.png", optimize=True)
    print("wrote banner.svg, crew.svg, runner-card.svg, lab-home.png, lab-ai.png")


# ---------------------------------------------------------------------------
# Repository banners: the same frame, a scene of their own


def repo_banner(name: str, kicker: str, tagline: str, prompt: str, scene: str, styles: str) -> str:
    w, h = 1280, 320
    horizon = 250
    vx = 960
    grid = []
    for i in range(-16, 17):
        grid.append(f'<line x1="{vx + i * 5}" y1="{horizon}" x2="{vx + i * 110}" y2="{h}"/>')
    y, step = horizon + 4, 4.0
    while y < h:
        grid.append(f'<line x1="0" y1="{y:.1f}" x2="{w}" y2="{y:.1f}"/>')
        step *= 1.35
        y += step
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="{name}: {tagline}">
<defs>
  <radialGradient id="glow" cx="76%" cy="45%" r="50%"><stop offset="0" stop-color="#16220a" stop-opacity="0.9"/><stop offset="1" stop-color="{BG}" stop-opacity="0"/></radialGradient>
  <linearGradient id="sweep" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{LIME}" stop-opacity="0"/><stop offset="0.5" stop-color="{LIME}" stop-opacity="0.06"/><stop offset="1" stop-color="{LIME}" stop-opacity="0"/></linearGradient>
  <pattern id="scan" width="4" height="3" patternUnits="userSpaceOnUse"><rect width="4" height="1" fill="#000" opacity="0.35"/></pattern>
  <clipPath id="frame"><rect width="{w}" height="{h}" rx="14"/></clipPath>
</defs>
<style>
  .t{{font-family:{SANS};font-weight:800;letter-spacing:-1px}}
  .m{{font-family:{MONO}}}
  .s{{font-size:12px;fill:{DIM};letter-spacing:2px}}
  .g line{{stroke:{LIME};stroke-opacity:.12;stroke-width:1}}
  rect.px{{shape-rendering:crispEdges}}
  .ghost{{opacity:.55;animation:glitch 7s steps(1,end) infinite}}
  .ghost.c{{animation-delay:-.15s}}
  @keyframes glitch{{0%,90%,100%{{transform:translate(0,0)}}91%{{transform:translate(3px,-1px)}}93%{{transform:translate(-2px,1px)}}95%{{transform:translate(1px,0)}}}}
  .sweep{{animation:sweep 6s linear infinite}}
  @keyframes sweep{{0%{{transform:translateY(-140px)}}100%{{transform:translateY({h + 40}px)}}}}
  .cursor{{animation:blink 1.1s steps(1,end) infinite}}
  @keyframes blink{{0%,60%{{opacity:1}}61%,100%{{opacity:.15}}}}
  .glowpx{{animation:glowpx 2.4s ease-in-out infinite}}
  @keyframes glowpx{{0%,100%{{opacity:1}}50%{{opacity:.55}}}}
  {styles}
</style>
<g clip-path="url(#frame)">
  <rect width="{w}" height="{h}" fill="{BG}"/>
  <rect width="{w}" height="{h}" fill="url(#glow)"/>
  <g class="g">{''.join(grid)}</g>
  <line x1="0" y1="{horizon}" x2="{w}" y2="{horizon}" stroke="{LIME}" stroke-opacity=".35"/>
  {scene}
  <text x="64" y="78" class="m" font-size="14" fill="{LIME}" letter-spacing="3">{kicker}</text>
  <g>
    <text x="62" y="152" class="t ghost" font-size="72" fill="{MAGENTA}">{name}</text>
    <text x="62" y="152" class="t ghost c" font-size="72" fill="{CYAN}">{name}</text>
    <text x="62" y="152" class="t" font-size="72" fill="#eef2f6">{name}</text>
  </g>
  <text x="64" y="194" font-family="{SANS}" font-size="21" fill="{TEXT}">{tagline}</text>
  <text x="64" y="282" class="m" font-size="15" fill="{DIM}">$ <tspan fill="{TEXT}">{prompt}</tspan><tspan class="cursor" fill="{LIME}"> ▌</tspan></text>
  <rect class="sweep" width="{w}" height="120" fill="url(#sweep)"/>
  <rect width="{w}" height="{h}" fill="url(#scan)"/>
</g>
<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="14" fill="none" stroke="{LIME}" stroke-opacity=".35"/>
</svg>
"""


def sprite_group(grid: str, scale: int, x: float, y: float, cls: str = "") -> str:
    solid, glow = sprite_rects(grid, scale)
    solid = solid.replace("<rect ", '<rect class="px" ')
    glow = glow.replace("<rect ", '<rect class="px" ')
    return f'<g transform="translate({x},{y})"><g class="{cls}">{solid}<g class="glowpx">{glow}</g></g></g>'


def lanes_banner() -> str:
    lanes = [
        ("claude-code", "editing", "#d97757", 3.2, 0.0),
        ("codex", "running", "#10a37f", 4.1, -1.3),
        ("ilmucode", "thinking", "#4f8cf7", 5.0, -2.2),
    ]
    x0, x1 = 860, 1236
    parts = [sprite_group(WATCHER, 6, 744, 88)]
    for index, (agent, state, colour, seconds, delay) in enumerate(lanes):
        y = 92 + index * 46
        parts.append(f'<text x="{x0}" y="{y - 8}" class="m" font-size="12" fill="{colour}">{agent}<tspan fill="{DIM}"> \u00b7 {state}</tspan></text>')
        parts.append(f'<line x1="{x0}" y1="{y}" x2="{x1}" y2="{y}" stroke="{colour}" stroke-opacity=".45" stroke-width="2"/>')
        for k in range(3):
            parts.append(
                f'<rect class="pk" x="{x0}" y="{y - 3}" width="14" height="6" rx="1" fill="{colour}" '
                f'style="animation-duration:{seconds}s;animation-delay:{delay - k * seconds / 3:.2f}s"/>'
            )
    y = 92 + 3 * 46
    parts.append(f'<text x="{x0}" y="{y - 8}" class="m" font-size="12" fill="#d97757">claude-code<tspan fill="{DIM}"> \u00b7 </tspan><tspan fill="#f5b731" class="cursor">\u25c6 needs you</tspan></text>')
    parts.append(f'<line x1="{x0}" y1="{y}" x2="{x1}" y2="{y}" stroke="#f5b731" stroke-opacity=".45" stroke-width="2" stroke-dasharray="6 6"/>')
    parts.append(f'<g fill="none" stroke="{LIME}" stroke-opacity=".6" stroke-width="1.5"><path d="M{x0 - 12} 52h-14v14M{x1 + 12} 52h14v14M{x0 - 12} {y + 18}h-14v-14M{x1 + 12} {y + 18}h14v-14"/></g>')
    parts.append(f'<text x="{x0 - 26}" y="42" class="m s">// LIVE LANES</text>')
    styles = (
        ".pk{animation-name:lane;animation-timing-function:linear;animation-iteration-count:infinite}"
        f"@keyframes lane{{0%{{transform:translateX(0);opacity:0}}8%{{opacity:1}}92%{{opacity:1}}100%{{transform:translateX({x1 - x0 - 14}px);opacity:0}}}}"
    )
    return repo_banner(
        "exepert-lanes",
        "EXEPERT.EXE // AGENT TELEMETRY",
        "See what your coding agents are doing, live.",
        "exepert-lanes top",
        "".join(parts),
        styles,
    )


def runner_banner() -> str:
    ground = 246
    x0, x1 = 700, 1250
    parts = []
    # Ground ticks that scroll left.
    ticks = "".join(f'<rect x="{x}" y="{ground + 10}" width="14" height="2" fill="{FAINT}"/>' for x in range(x0, x1 + 60, 40))
    parts.append(f'<line x1="{x0}" y1="{ground}" x2="{x1}" y2="{ground}" stroke="{LIME}" stroke-width="2"/>')
    parts.append(f'<g class="ticks">{ticks}</g>')
    # Obstacles and pickups, in the game's own colours.
    parts.append(f'<rect class="obstacle" x="{x1}" y="{ground - 44}" width="30" height="44" fill="#ff9e4a"/>')
    parts.append(f'<rect class="pickup" x="{x1}" y="{ground - 118}" width="14" height="14" fill="{LIME}"/>')
    # The runner, jumping as the obstacle reaches it.
    parts.append(f'<g class="jump">{sprite_group(RUNNER, 5, 780, ground - 24 * 5 + 6)}</g>')
    parts.append(f'<text x="{x1 - 6}" y="44" class="m s" text-anchor="end">SCORE 0038 \u00b7 TICK 0115</text>')
    parts.append(f'<text x="{x1 - 6}" y="64" class="m" font-size="12" fill="{LIME}" text-anchor="end">DIGEST fnv1a64:d49ffa2c</text>')
    parts.append(f'<text x="{x0 + 4}" y="44" class="m s">// SEED 42</text>')
    travel = x1 - 790 + 40
    styles = (
        f".obstacle{{animation:obstacle 3.2s linear infinite}}@keyframes obstacle{{0%{{transform:translateX(0)}}100%{{transform:translateX(-{travel + 120}px)}}}}"
        f".pickup{{animation:obstacle 4.8s linear infinite;animation-delay:-1.4s}}"
        ".ticks{animation:ticks .8s linear infinite}@keyframes ticks{0%{transform:translateX(0)}100%{transform:translateX(-40px)}}"
        ".jump{animation:jump 3.2s infinite}"
        "@keyframes jump{0%,62%{transform:translateY(0);animation-timing-function:ease-out}"
        "74%{transform:translateY(-78px);animation-timing-function:ease-in}86%,100%{transform:translateY(0)}}"
    )
    return repo_banner(
        "exepert-runner",
        "EXEPERT.EXE // DETERMINISTIC RL",
        "Same seed, same actions, same state digests.",
        "pip install exepert-runner",
        "".join(parts),
        styles,
    )


if __name__ == "__main__":
    main()
