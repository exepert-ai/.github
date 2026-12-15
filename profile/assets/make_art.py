"""Builds the org profile's pictures in this folder.

    python make_art.py <landing-page capture.png>
    python make_art.py banners <exepert-lanes docs/media> <exepert-runner docs/media>

The capture is a 1440x1500 screenshot of https://www.exepert.com/ taken
logged out (headless Edge, SwiftShader WebGL). From it this script cuts the
hero and the AI Lab demo, frames them, and lifts the particle brain into the
banner. The pixel crew is drawn from the grids below: original characters.

Needs Pillow.
"""

import base64
import io
import pathlib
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


def brain_cutout(capture: Image.Image) -> Image.Image:
    """The particle brain from the demo, on transparency: dark pixels fade out."""
    brain = capture.crop((700, 660, 990, 915)).convert("RGB")
    brain = brain.resize((round(brain.width * 1.6), round(brain.height * 1.6)), Image.LANCZOS)
    rgba = brain.convert("RGBA")
    pixels = rgba.load()
    for y in range(rgba.height):
        for x in range(rgba.width):
            r, g, b, _ = pixels[x, y]
            light = max(r, g, b)
            alpha = max(0, min(255, int((light - 18) * 2.2)))
            pixels[x, y] = (r, g, b, alpha)
    return rgba.quantize(colors=128, method=Image.Quantize.FASTOCTREE).convert("RGBA")


def banner_svg(brain: Image.Image) -> str:
    w, h = 1280, 360
    horizon = 236
    vx = 860
    grid = []
    for i in range(-18, 19):
        x = vx + i * 120
        grid.append(f'<line x1="{vx + i * 6}" y1="{horizon}" x2="{x}" y2="{h}"/>')
    y = horizon + 4
    step = 4
    while y < h:
        grid.append(f'<line x1="0" y1="{y:.1f}" x2="{w}" y2="{y:.1f}"/>')
        step *= 1.32
        y += step
    brain_uri = png_data_uri(brain)
    bw, bh = 430, 378
    bx, by = 758, 0
    readouts = [
        ("NEURONS", "7,241"),
        ("AXONS", "19,693"),
        ("SIGNAL", "LIVE"),
    ]
    readout_svg = "".join(
        f'<text x="{1120}" y="{252 + i * 22}" class="m s">{label}</text>'
        f'<text x="{1252}" y="{252 + i * 22}" class="m v" text-anchor="end">{value}</text>'
        for i, (label, value) in enumerate(readouts)
    )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="EXEPERT AI: a research lab for people and agents">
<defs>
  <radialGradient id="glow" cx="72%" cy="40%" r="55%"><stop offset="0" stop-color="#1b2a07" stop-opacity="0.9"/><stop offset="1" stop-color="{BG}" stop-opacity="0"/></radialGradient>
  <linearGradient id="fade" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{BG}" stop-opacity="1"/><stop offset="0.25" stop-color="{BG}" stop-opacity="0"/></linearGradient>
  <linearGradient id="sweep" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{LIME}" stop-opacity="0"/><stop offset="0.5" stop-color="{LIME}" stop-opacity="0.07"/><stop offset="1" stop-color="{LIME}" stop-opacity="0"/></linearGradient>
  <pattern id="scan" width="4" height="3" patternUnits="userSpaceOnUse"><rect width="4" height="1" fill="#000" opacity="0.35"/></pattern>
  <clipPath id="frame"><rect width="{w}" height="{h}" rx="14"/></clipPath>
</defs>
<style>
  .t{{font-family:{SANS};font-weight:800;letter-spacing:-1px}}
  .m{{font-family:{MONO}}}
  .s{{font-size:12px;fill:{DIM};letter-spacing:2px}}
  .v{{font-size:12px;fill:{LIME}}}
  .g line{{stroke:{LIME};stroke-opacity:.13;stroke-width:1}}
  .ghost{{opacity:.55;animation:glitch 7s steps(1,end) infinite}}
  .ghost.c{{animation-delay:-.15s}}
  @keyframes glitch{{0%,90%,100%{{transform:translate(0,0)}}91%{{transform:translate(3px,-1px)}}93%{{transform:translate(-2px,1px)}}95%{{transform:translate(1px,0)}}}}
  .sweep{{animation:sweep 6s linear infinite}}
  @keyframes sweep{{0%{{transform:translateY(-140px)}}100%{{transform:translateY({h + 40}px)}}}}
  .brain{{animation:breathe 5s ease-in-out infinite;transform-origin:{bx + bw / 2}px {by + bh / 2}px}}
  @keyframes breathe{{0%,100%{{opacity:.82}}50%{{opacity:1}}}}
  .dot{{animation:blink 1.6s steps(1,end) infinite}}
  @keyframes blink{{0%,60%{{opacity:1}}61%,100%{{opacity:.15}}}}
  .cursor{{animation:blink 1.1s steps(1,end) infinite}}
</style>
<g clip-path="url(#frame)">
  <rect width="{w}" height="{h}" fill="{BG}"/>
  <rect width="{w}" height="{h}" fill="url(#glow)"/>
  <g class="g">{''.join(grid)}</g>
  <rect y="{horizon - 40}" width="{w}" height="60" fill="url(#fade)"/>
  <line x1="0" y1="{horizon}" x2="{w}" y2="{horizon}" stroke="{LIME}" stroke-opacity=".35"/>
  <image class="brain" href="{brain_uri}" x="{bx}" y="{by}" width="{bw}" height="{bh}"/>
  <g fill="none" stroke="{LIME}" stroke-opacity=".6" stroke-width="1.5">
    <path d="M760 28h-18v18M1186 28h18v18M760 216h-18v-18M1186 216h18v-18"/>
  </g>
  <text x="742" y="20" class="m s">// CORTICAL RESPONSE</text>
  <circle class="dot" cx="1110" cy="{252 + 44 - 4}" r="3.5" fill="{MAGENTA}"/>
  {readout_svg}
  <text x="64" y="86" class="m" font-size="14" fill="{LIME}" letter-spacing="3">EXEPERT.EXE // RESEARCH LAB</text>
  <g>
    <text x="64" y="168" class="t ghost" font-size="84" fill="{MAGENTA}">EXEPERT AI</text>
    <text x="64" y="168" class="t ghost c" font-size="84" fill="{CYAN}">EXEPERT AI</text>
    <text x="64" y="168" class="t" font-size="84" fill="#eef2f6">EXEPERT AI</text>
  </g>
  <text x="66" y="214" font-family="{SANS}" font-size="22" fill="{TEXT}">Human × agent interfaces, open-sourced.</text>
  <text x="66" y="300" class="m" font-size="15" fill="{DIM}">$ <tspan fill="{TEXT}">cargo install exepert-lanes</tspan><tspan class="cursor" fill="{LIME}"> ▌</tspan></text>
  <rect class="sweep" width="{w}" height="120" fill="url(#sweep)"/>
  <rect width="{w}" height="{h}" fill="url(#scan)"/>
</g>
<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="14" fill="none" stroke="{LIME}" stroke-opacity=".35"/>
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
<defs><pattern id="scan" width="4" height="3" patternUnits="userSpaceOnUse"><rect width="4" height="1" fill="#000" opacity=".3"/></pattern></defs>
<style>
  rect{{shape-rendering:crispEdges}}
  .n{{font-family:{MONO};font-size:15px;font-weight:700;letter-spacing:3px;fill:{LIME}}}
  .l{{font-family:{MONO};font-size:12px;fill:{DIM}}}
  .bob{{animation:bob 1.4s steps(2,end) infinite}}
  @keyframes bob{{0%,100%{{transform:translateY(0)}}50%{{transform:translateY(-6px)}}}}
  .hover{{animation:hover 2.2s ease-in-out infinite}}
  @keyframes hover{{0%,100%{{transform:translateY(0)}}50%{{transform:translateY(-12px)}}}}
  .glow{{animation:glow 2.4s ease-in-out infinite}}
  @keyframes glow{{0%,100%{{opacity:1}}50%{{opacity:.55}}}}
</style>
<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="14" fill="{BG}" stroke="{LIME}" stroke-opacity=".3"/>
<text x="24" y="30" font-family="{MONO}" font-size="12" fill="{DIM}" letter-spacing="2">// CREW.MANIFEST</text>
<line x1="40" y1="{40 + 24 * 8 + 18}" x2="{w - 40}" y2="{40 + 24 * 8 + 18}" stroke="{LIME}" stroke-opacity=".25"/>
{''.join(parts)}
<rect width="{w}" height="{h}" rx="14" fill="url(#scan)"/>
</svg>
"""


# ---------------------------------------------------------------------------
# Framed screenshots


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
    (HERE / "banner.svg").write_text(banner_svg(brain_cutout(capture)), encoding="utf-8")
    (HERE / "crew.svg").write_text(crew_svg(), encoding="utf-8")
    hero = capture.crop((378, 22, 1303, 372))
    framed(hero, "EXEPERT.COM", 1200).save(HERE / "lab-home.png", optimize=True)
    demo = capture.crop((378, 395, 1303, 1148))
    framed(demo, "EXEPERT AI LAB  ·  SAMPLE DATA", 1200).save(HERE / "lab-ai.png", optimize=True)
    print("wrote banner.svg, crew.svg, lab-home.png, lab-ai.png")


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
