"""The X-ray Vitruvian Man for the org profile: a static PNG.

The body is EXEPERT's own Vitruvian Man point cloud (the `leonardo` pose:
both arm and both leg positions, as in Leonardo da Vinci's drawing), which
EXEPERT generates from simple solids, so there is no third-party mesh. The
skeleton is drawn here on the same joints, and the circle and square follow
the generator's proportions. make_art.py calls render(); on its own:

    python vitruvian_xray.py <leonardo.obj> <out.png>
"""
import math
import pathlib
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 640
SS = 2  # supersampling
UNIT = 430  # pixels per figure height
CX, GROUND = W / 2, 594

# Joints and proportions, as in the point cloud's generator, in units of height.
NAVEL = 0.607
CIRCLE_R = NAVEL
SHOULDER = (0.095, 0.83)
ARM_LENGTH = 0.5 - SHOULDER[0]
ELBOW_TO_FINGERTIP = 0.25
HAND_LENGTH = 0.1
HIP = (0.068, 0.5)
KNEE_HEIGHT = 0.27
ANKLE_HEIGHT = 0.045
FOOT_LENGTH = 1 / 7


def norm(v):
    length = math.hypot(*v)
    return (v[0] / length, v[1] / length)


def add(a, b, k=1.0):
    return (a[0] + b[0] * k, a[1] + b[1] * k)


def bisect(low, high, f):
    for _ in range(60):
        mid = (low + high) / 2
        if f(mid) < 0:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def from_centre(p):
    return math.hypot(p[0], p[1] - NAVEL)


def raised_arm():
    slope = bisect(0, 1, lambda rise: from_centre(add(SHOULDER, norm((1, rise)), ARM_LENGTH)) - CIRCLE_R)
    return norm((1, slope))


def spread_sole():
    groin = (0, HIP[1])
    d = (0.5, -math.sqrt(3) / 2)
    reach = bisect(0, 1, lambda r: from_centre(add(groin, d, r)) - CIRCLE_R)
    return add(groin, d, reach)


def px(p):
    return ((CX + p[0] * UNIT) * SS, (GROUND - p[1] * UNIT) * SS)


class Bones:
    """A grayscale mask of the skeleton, drawn in figure units."""

    def __init__(self):
        self.image = Image.new("L", (W * SS, H * SS), 0)
        self.draw = ImageDraw.Draw(self.image)

    def u(self, value):
        return value * UNIT * SS

    def line(self, points, width, value=255):
        pts = [px(p) for p in points]
        self.draw.line(pts, fill=value, width=max(1, round(self.u(width))), joint="curve")
        r = self.u(width) / 2
        for x, y in (pts[0], pts[-1]):
            self.draw.ellipse((x - r, y - r, x + r, y + r), fill=value)

    def ellipse(self, centre, rx, ry, fill=None, outline=None, width=0.0):
        x, y = px(centre)
        box = (x - self.u(rx), y - self.u(ry), x + self.u(rx), y + self.u(ry))
        self.draw.ellipse(box, fill=fill, outline=outline, width=max(1, round(self.u(width))) if outline is not None else 0)

    def polygon(self, points, fill=None, outline=None, width=0.0):
        pts = [px(p) for p in points]
        self.draw.polygon(pts, fill=fill, outline=outline, width=max(1, round(self.u(width))) if outline is not None else 1)

    def bone(self, a, b, width, knob=1.0):
        """A long bone: bright cortex, a darker marrow line, knobbed ends."""
        self.line([a, b], width, 235)
        for end in (a, b):
            self.ellipse(end, width * 0.72 * knob, width * 0.72 * knob, fill=245)
        d = (b[0] - a[0], b[1] - a[1])
        self.line([add(a, d, 0.18), add(a, d, 0.82)], width * 0.38, 120)


def arm(bones, side, direction):
    s = (SHOULDER[0] * side, SHOULDER[1])
    along = (direction[0] * side, direction[1])
    perp = (-along[1], along[0])
    elbow = add(s, along, ARM_LENGTH - ELBOW_TO_FINGERTIP)
    wrist = add(s, along, ARM_LENGTH - HAND_LENGTH)
    bones.ellipse(s, 0.016, 0.016, fill=235)
    bones.bone(s, elbow, 0.013)
    for offset, width in ((0.0058, 0.0072), (-0.0058, 0.0064)):
        bones.bone(add(elbow, perp, offset), add(wrist, perp, offset * 0.8), width, knob=0.9)
    carpus = add(wrist, along, 0.012)
    for i, o in enumerate((-0.008, 0.0, 0.008)):
        bones.ellipse(add(add(carpus, perp, o), along, 0.004 * (i % 2)), 0.0055, 0.0055, fill=215)
    # Four fingers fanned a little, and a thumb set off to the side.
    for k, offset in enumerate((-0.012, -0.004, 0.004, 0.012)):
        spread = offset * 1.6
        base = add(add(wrist, along, 0.022), perp, offset)
        length = (0.072, 0.08, 0.077, 0.066)[k]
        mid = add(add(base, along, length * 0.45), perp, spread * 0.35)
        tip = add(add(base, along, length), perp, spread)
        bones.line([base, mid, tip], 0.0042, 225)
        for joint in (mid, add(add(base, along, length * 0.75), perp, spread * 0.7)):
            bones.ellipse(joint, 0.0032, 0.0032, fill=250)
    thumb_dir = norm(add(along, perp, 0.9 * side if side > 0 else 0.9 * side))
    thumb_base = add(add(wrist, along, 0.012), perp, 0.016 * side)
    bones.line([thumb_base, add(thumb_base, thumb_dir, 0.03), add(thumb_base, thumb_dir, 0.05)], 0.0045, 225)


def leg(bones, side, sole, forward):
    hip = (HIP[0] * side, HIP[1])
    sole = (sole[0] * side, sole[1])
    down = norm((sole[0] - hip[0], sole[1] - hip[1]))
    leg_length = math.hypot(sole[0] - hip[0], sole[1] - hip[1])
    ankle = add(sole, down, -ANKLE_HEIGHT)
    knee = add(hip, down, (HIP[1] - KNEE_HEIGHT) / HIP[1] * leg_length)
    perp = (-down[1], down[0])
    out = side * (1 if perp[0] * side > 0 else -1)
    # Femur: head in the hip socket, the greater trochanter outside it.
    bones.ellipse(hip, 0.017, 0.017, fill=240)
    bones.ellipse(add(add(hip, perp, 0.024 * out), down, 0.012), 0.011, 0.011, fill=225)
    bones.bone(add(hip, perp, 0.012 * out), add(knee, down, -0.01), 0.017)
    for o in (-0.011, 0.011):
        bones.ellipse(add(add(knee, perp, o), down, -0.012), 0.011, 0.01, fill=235)
    bones.ellipse(add(knee, down, -0.004), 0.0095, 0.012, fill=255)  # kneecap
    bones.bone(add(add(knee, down, 0.012), perp, -0.003 * out), ankle, 0.0145)
    bones.bone(add(add(knee, down, 0.02), perp, 0.014 * out), add(ankle, perp, 0.011 * out), 0.0058, knob=0.9)
    # The foot, seen from the front: its length shortens with how far it turns toward us.
    fx, fy, fz = forward
    along3 = (fx * side, fy, fz)
    seen = math.hypot(along3[0], along3[1])
    fdir = (along3[0] / seen, along3[1] / seen) if seen > 1e-6 else (side, 0)
    flen = FOOT_LENGTH * seen
    fperp = (-fdir[1], fdir[0])
    heel = add(ankle, down, 0.022)
    bones.ellipse(heel, 0.015, 0.013, fill=225)
    for o in (-0.008, -0.004, 0.0, 0.004, 0.008):
        base = add(add(heel, fdir, flen * 0.25), fperp, o * 0.6)
        tip = add(add(heel, fdir, flen * (0.92 - abs(o) * 6)), fperp, o * 1.4)
        bones.line([base, tip], 0.0045, 220)


def trunk(bones):
    # Skull: cranium, jaw, eye sockets, nose, teeth.
    bones.ellipse((0, 0.952), 0.041, 0.047, fill=150, outline=250, width=0.004)
    jaw = [(-0.031, 0.93), (-0.027, 0.903), (-0.013, 0.887), (0, 0.885), (0.013, 0.887), (0.027, 0.903), (0.031, 0.93)]
    bones.polygon(jaw, fill=120, outline=235, width=0.0032)
    for x in (-0.0155, 0.0155):
        bones.ellipse((x, 0.94), 0.0105, 0.009, fill=12, outline=210, width=0.0024)
    bones.polygon([(0, 0.931), (-0.0065, 0.913), (0.0065, 0.913)], fill=16)
    bones.line([(-0.015, 0.9), (0.015, 0.9)], 0.0022, 215)
    for i in range(-3, 4):
        bones.line([(i * 0.0045, 0.904), (i * 0.0045, 0.896)], 0.0012, 60)
    # Spine: neck, back and loin, widening downward, then the sacrum.
    for i in range(7):
        y = 0.876 - i * 0.0068
        bones.draw.rounded_rectangle(
            (*px((-0.0075, y + 0.0025)), *px((0.0075, y - 0.0025))), radius=bones.u(0.002), fill=215
        )
    y = 0.828
    for i in range(17):
        half = 0.0075 + 0.0045 * i / 16
        height = 0.0105 + 0.0035 * i / 16
        bones.draw.rounded_rectangle(
            (*px((-half, y)), *px((half, y - height))), radius=bones.u(0.0025), fill=228
        )
        y -= height + 0.0042
    bones.polygon([(-0.025, 0.548), (0.025, 0.548), (0.006, 0.497), (-0.006, 0.497)], fill=150, outline=235, width=0.0035)
    # Shoulder blades, behind the ribs.
    for s in (-1, 1):
        bones.polygon([(0.032 * s, 0.81), (0.088 * s, 0.808), (0.062 * s, 0.722)], fill=55, outline=130, width=0.003)
    # Ribs: twelve pairs, arching out from the spine and back in to the breastbone.
    for i in range(12):
        y0 = 0.806 - i * 0.0128
        reach = 0.088 * math.sqrt(max(0.0, 1 - ((y0 - 0.735) / 0.11) ** 2))
        floating = i >= 10
        steps = 22
        end = 0.55 if floating else 0.92
        for s in (-1, 1):
            pts = []
            for k in range(steps + 1):
                u = end * k / steps
                x = s * (0.011 + (reach - 0.011) * math.sin(math.pi * u))
                y = y0 + 0.01 * math.sin(math.pi * u * 0.5) - 0.068 * u ** 1.5
                pts.append((x, y))
            bones.line(pts, 0.0048, 232)
    bones.draw.rounded_rectangle((*px((-0.0085, 0.806)), *px((0.0085, 0.708))), radius=bones.u(0.004), fill=205)
    for s in (-1, 1):  # collarbones
        bones.line([(0.01 * s, 0.808), (0.05 * s, 0.803), (0.093 * s, 0.82)], 0.0062, 240)
    # Pelvis: the two hip bones, their openings, and the hip sockets.
    for s in (-1, 1):
        hipbone = [(0.018, 0.552), (0.05, 0.579), (0.086, 0.573), (0.099, 0.548), (0.09, 0.521), (0.082, 0.505),
                   (0.07, 0.484), (0.05, 0.461), (0.022, 0.457), (0.006, 0.468), (0.008, 0.49), (0.022, 0.5), (0.027, 0.526)]
        bones.polygon([(x * s, y) for x, y in hipbone], fill=105, outline=238, width=0.0042)
        bones.ellipse((0.042 * s, 0.477), 0.013, 0.0105, fill=14, outline=190, width=0.0026)
        bones.ellipse((HIP[0] * s, HIP[1]), 0.019, 0.019, outline=240, width=0.003)


def box_blur(a, r):
    if r < 1:
        return a
    k = 2 * r + 1
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r + 1, r)
        c = np.cumsum(np.pad(a, pad, mode="edge"), axis=axis)
        if axis == 0:
            a = (c[k:] - c[:-k]) / k
        else:
            a = (c[:, k:] - c[:, :-k]) / k
    return a


def blur(a, sigma):
    """Gaussian blur, approximated by three box blurs."""
    r = max(1, int(round(math.sqrt(12 * sigma * sigma / 3 + 1) / 2)))
    for _ in range(3):
        a = box_blur(a, r)
    return a


def render(obj_path: pathlib.Path) -> Image.Image:
    w, h = W * SS, H * SS
    pts = np.array(
        [[float(v) for v in line.split()[1:3]] for line in obj_path.read_text(encoding="utf-8").splitlines() if line.startswith("v ")]
    )
    xs = (CX + pts[:, 0] * UNIT) * SS
    ys = (GROUND - pts[:, 1] * UNIT) * SS
    dots = np.zeros((h, w))
    np.add.at(dots, (np.clip(ys.astype(int), 0, h - 1), np.clip(xs.astype(int), 0, w - 1)), 1.0)
    shell = blur(dots, 5)
    shell = 1 - np.exp(-shell * 5)
    halo = blur(shell, 24)
    specks = blur(dots, 0.9)

    # Leonardo's construction: the circle on the navel, the square, and a tick each eighth of the height.
    guide = Image.new("L", (w, h), 0)
    g = ImageDraw.Draw(guide)
    cx, cy = px((0, NAVEL))
    r = CIRCLE_R * UNIT * SS
    g.ellipse((cx - r, cy - r, cx + r, cy + r), outline=255, width=2 * SS)
    g.rectangle((*px((-0.5, 1.0)), *px((0.5, 0.0))), outline=255, width=2 * SS)
    for i in range(1, 8):
        y = i / 8
        for x0, x1 in ((-0.5, -0.47), (0.5, 0.47)):
            g.line((*px((x0, y)), *px((x1, y))), fill=255, width=2 * SS)
    guide = np.asarray(guide, dtype=float) / 255
    guide_glow = blur(guide, 7)

    bones = Bones()
    trunk(bones)
    level, raised = (1, 0), raised_arm()
    standing, spread = (HIP[0] * 0.7, 0), spread_sole()
    standing_foot = (0.85, 0, 0.5)
    radial = norm((spread[0], spread[1] - NAVEL))
    spread_foot = (-radial[1], radial[0], 0.45)
    second = Bones()
    for s in (1, -1):
        arm(bones, s, level)
        leg(bones, s, standing, standing_foot)
        arm(second, s, raised)
        leg(second, s, spread, spread_foot)
    mask = np.maximum(np.asarray(bones.image, dtype=float), np.asarray(second.image, dtype=float) * 0.72) / 255
    glow_near = blur(mask, 5)
    glow_far = blur(mask, 22)

    yy, xx = np.mgrid[0:h, 0:w]
    r2 = ((xx - CX * SS) / (w * 0.42)) ** 2 + ((yy - (GROUND - NAVEL * UNIT) * SS) / (h * 0.62)) ** 2
    backdrop = np.exp(-r2 * 1.6)

    def colour(rgb):
        return np.array(rgb, dtype=float).reshape(1, 1, 3)

    img = colour((0.027, 0.031, 0.039)) + backdrop[..., None] * colour((0.02, 0.055, 0.11))
    img = img + guide[..., None] * colour((0.18, 0.89, 0.9)) * 0.34
    img = img + guide_glow[..., None] * colour((0.18, 0.89, 0.9)) * 0.22
    heart = np.zeros((h, w))
    hx, hy = px((-0.014, 0.738))
    heart[int(hy), int(hx)] = 1.0
    heart = blur(heart, 16)
    heart = heart / heart.max()
    img = img + halo[..., None] * colour((0.05, 0.22, 0.6)) * 1.5
    img = img + shell[..., None] * colour((0.12, 0.48, 1.0)) * 0.95
    img = img + heart[..., None] * colour((1.0, 0.12, 0.18)) * 0.55
    img = img + np.clip(specks, 0, 1.5)[..., None] * colour((0.45, 0.82, 1.0)) * 0.7
    img = img + glow_far[..., None] * colour((0.95, 0.26, 0.08)) * 0.7
    img = img + glow_near[..., None] * colour((1.0, 0.52, 0.18)) * 0.55
    img = img + mask[..., None] * colour((1.0, 0.86, 0.62)) * 0.72
    img = 1 - np.exp(-img * 1.15)
    out = Image.fromarray(np.clip(img * 255, 0, 255).astype(np.uint8), "RGB")
    return finish(out.resize((W, H), Image.LANCZOS))


LIME, CYAN_TEXT, TEXT, DIM = (200, 240, 0), (45, 226, 230), (212, 215, 221), (110, 116, 126)


def fpx(p):
    return (CX + p[0] * UNIT, GROUND - p[1] * UNIT)


def mono(size, bold=False):
    for name in (("consolab.ttf", "DejaVuSansMono-Bold.ttf") if bold else ("consola.ttf", "DejaVuSansMono.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def finish(image: Image.Image) -> Image.Image:
    """Callouts for Vitruvius's proportions, the corner labels, the frame and its rounded corners."""
    image = image.convert("RGBA")
    over = Image.new("RGBA", image.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    name_font, value_font = mono(13, bold=True), mono(13)
    lime = LIME + (235,)
    line = LIME + (175,)

    def callout(label, value, slot, target, elbow=False):
        lx, ly = fpx(slot)
        tx, ty = fpx(target)
        right = lx > tx
        ring = 7
        if elbow:
            end_y = ty - ring if ly < ty else ty + ring
            d.line([(lx, ly), (tx, ly), (tx, end_y)], fill=line, width=1)
        else:
            d.line([(lx, ly), (tx + (ring if right else -ring), ly)], fill=line, width=1)
        d.ellipse((tx - ring, ty - ring, tx + ring, ty + ring), outline=lime, width=1)
        d.ellipse((tx - 2.2, ty - 2.2, tx + 2.2, ty + 2.2), fill=lime)
        d.ellipse((lx - 2.2, ly - 2.2, lx + 2.2, ly + 2.2), fill=lime)
        anchor_x = lx + 9 if right else lx - 9
        d.text((anchor_x, ly - 4), label, font=name_font, fill=lime, anchor="ls" if right else "rs")
        d.text((anchor_x, ly + 15), value, font=value_font, fill=TEXT + (235,), anchor="ls" if right else "rs")

    sole = spread_sole()
    callout("HEAD", "one eighth of the height", (-0.74, 1.075), (0, 1.0), elbow=True)
    callout("NAVEL", "centre of the circle", (-0.74, NAVEL), (0, NAVEL))
    callout("ARM SPAN", "equal to the height", (0.74, 0.83), (0.5, 0.83))
    callout("STANCE", "feet on the circle", (0.74, 0.2), (sole[0] + 0.03, sole[1] + 0.012), elbow=True)

    d.text((24, 30), "// VITRUVIAN.XRAY", font=mono(13), fill=lime, anchor="ls")
    d.text((W - 24, H - 20), "PROPORTIONS AFTER LEONARDO DA VINCI, C. 1490 · ILLUSTRATIVE", font=mono(11), fill=DIM + (255,), anchor="rs")
    d.rounded_rectangle((0, 0, W - 1, H - 1), radius=14, outline=LIME + (90,), width=1)
    image = Image.alpha_composite(image, over)
    corners = Image.new("L", image.size, 0)
    ImageDraw.Draw(corners).rounded_rectangle((0, 0, W - 1, H - 1), radius=14, fill=255)
    image.putalpha(corners)
    return image


def main():
    image = render(pathlib.Path(sys.argv[1]))
    image.save(sys.argv[2], optimize=True)
    print("wrote", sys.argv[2], image.size)


if __name__ == "__main__":
    main()
