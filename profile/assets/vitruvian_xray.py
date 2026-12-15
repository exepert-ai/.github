"""The X-ray Vitruvian Man for the org profile: a static PNG.

The body and skeleton are brianj.seely's anatomy series (CC BY 4.0; see
CREDITS.md) as EXEPERT samples it into labelled point clouds: every point
carries the bone it moves with. This script re-poses them into Leonardo da
Vinci's figure: each arm swung about its shoulder to level and again until
the fingertips meet the circle, each leg swung about its hip until the sole
meets it, the circle centred on the navel. Then the skin is drawn as a
translucent shell and the bones as a glowing X-ray.

The inputs are the light atlas's skin and skeleton layers, sampled denser than
the landing page uses them (70,000 and 140,000 points), from the same build.
make_art.py calls render(); on its own:

    python vitruvian_xray.py <skin.obj> <skeleton.obj> <out.png>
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
NAVEL = 0.6  # the circle's centre, as a fraction of height: its radius reaches the ground

JOINTS = (
    "Hips", "Spine", "Spine1", "Spine2", "Neck", "Head",
    "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
    "RightShoulder", "RightArm", "RightForeArm", "RightHand",
    "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase",
    "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase",
)
# The rig's rest positions of the shoulder and hip joints (x, y), in units of height.
PIVOTS = {"LeftArm": (0.1057, 0.7739), "RightArm": (-0.1069, 0.7743), "LeftUpLeg": (0.0477, 0.49), "RightUpLeg": (-0.0481, 0.49)}
ARM = {"Left": ("LeftArm", "LeftForeArm", "LeftHand"), "Right": ("RightArm", "RightForeArm", "RightHand")}
LEG = {"Left": ("LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase"), "Right": ("RightUpLeg", "RightLeg", "RightFoot", "RightToeBase")}


def load(path: pathlib.Path):
    """A labelled point cloud: an (n, 2) array of x, y and each point's bone."""
    points, labels, group = [], [], "Hips"
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("g "):
            group = line[2:].strip()
        elif line.startswith("v "):
            x, y, _ = line.split()[1:4]
            points.append((float(x), float(y)))
            labels.append(group)
    return np.array(points), np.array(labels)


def rotate(points, pivot, angle):
    c, s = math.cos(angle), math.sin(angle)
    p = points - pivot
    return np.stack([p[:, 0] * c - p[:, 1] * s, p[:, 0] * s + p[:, 1] * c], axis=1) + pivot


def bisect(low, high, f):
    for _ in range(50):
        mid = (low + high) / 2
        if f(mid) < 0:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def from_centre(points):
    return np.hypot(points[:, 0], points[:, 1] - NAVEL)


class Pose:
    """The angles that put the limbs in Leonardo's two positions, found once from the skin.

    A real body's arm span falls a little short of its height, so its fingertips can't reach a
    circle on the navel the way Leonardo's ideal ones do. The raised arms therefore go up until
    the hands are level with the crown, as in the drawing; the spread legs open to 30 degrees from
    vertical (the equilateral gap Vitruvius describes), and the circle is drawn through their soles.
    """

    def __init__(self, skin, labels):
        self.level, self.raised, self.spread = {}, {}, {}
        crown = skin[labels == "Head"][:, 1].max()
        reach = 0.0
        for side, sign in (("Left", 1), ("Right", -1)):
            pivot = np.array(PIVOTS[f"{side}Arm"])
            arm = skin[np.isin(labels, ARM[side])]
            hand = skin[labels == f"{side}Hand"].mean(axis=0) - pivot
            level = (0.0 if sign > 0 else math.pi) - math.atan2(hand[1], hand[0])
            self.level[side] = level
            up = lambda extra: rotate(arm, pivot, level + sign * extra)[:, 1].max() - crown
            self.raised[side] = level + sign * bisect(0.0, 1.4, up)
            hip = np.array(PIVOTS[f"{side}UpLeg"])
            leg = skin[np.isin(labels, LEG[side])]
            ankle = skin[labels == f"{side}Foot"].mean(axis=0) - hip
            out = math.atan2(ankle[0] * sign, -ankle[1])  # how far the leg already leans out
            self.spread[side] = sign * (math.radians(30) - out)
            reach = max(reach, from_centre(rotate(leg, hip, self.spread[side])).max())
        self.radius = reach

    def apply(self, points, labels, which):
        """`which` is "first" (level arms, standing legs) or "second" (raised arms, spread legs).
        The trunk belongs to the first; the second holds only its limbs."""
        out = []
        trunk = np.ones(len(points), bool)
        for side in ("Left", "Right"):
            arm = np.isin(labels, ARM[side])
            leg = np.isin(labels, LEG[side])
            trunk &= ~arm & ~leg
            arm_angle = self.level[side] if which == "first" else self.raised[side]
            out.append(rotate(points[arm], np.array(PIVOTS[f"{side}Arm"]), arm_angle))
            if which == "second":
                out.append(rotate(points[leg], np.array(PIVOTS[f"{side}UpLeg"]), self.spread[side]))
            else:
                out.append(points[leg])
        if which == "first":
            out.append(points[trunk])
        return np.concatenate(out)


def splat(points, w, h):
    grid = np.zeros((h, w))
    xs = ((CX + points[:, 0] * UNIT) * SS).astype(int)
    ys = ((GROUND - points[:, 1] * UNIT) * SS).astype(int)
    keep = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    np.add.at(grid, (ys[keep], xs[keep]), 1.0)
    return grid


def box_blur(a, r):
    k = 2 * r + 1
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r + 1, r)
        c = np.cumsum(np.pad(a, pad, mode="edge"), axis=axis)
        a = (c[k:] - c[:-k]) / k if axis == 0 else (c[:, k:] - c[:, :-k]) / k
    return a


def blur(a, sigma):
    """Gaussian blur, approximated by three box blurs."""
    r = max(1, int(round(math.sqrt(4 * sigma * sigma + 1) / 2)))
    for _ in range(3):
        a = box_blur(a, r)
    return a


def px(p):
    return ((CX + p[0] * UNIT) * SS, (GROUND - p[1] * UNIT) * SS)


def render(skin_path: pathlib.Path, skeleton_path: pathlib.Path, look: dict | None = None) -> Image.Image:
    look = {**LOOK, **(look or {})}
    w, h = W * SS, H * SS
    skin, skin_labels = load(skin_path)
    bones, bone_labels = load(skeleton_path)
    pose = Pose(skin, skin_labels)
    layers = {}
    for which, weight in (("first", 1.0), ("second", look["second"])):
        s = splat(pose.apply(skin, skin_labels, which), w, h)
        b = splat(pose.apply(bones, bone_labels, which), w, h)
        layers[which] = (s * weight, b * weight)
    skin_density = layers["first"][0] + layers["second"][0]
    bone_density = np.maximum(layers["first"][1], layers["second"][1])

    # Skin: a translucent shell, brightest where the surface turns away (the X-ray rim).
    shell = 1 - np.exp(-blur(skin_density, look["skin_blur"]) * look["skin_gain"])
    halo = blur(shell, 22)
    # Bones: dense where the surface is seen edge-on, so the cortex reads brighter than the marrow.
    core = 1 - np.exp(-blur(bone_density, look["bone_blur"]) * look["bone_gain"])
    near, far = blur(core, 5), blur(core, 20)

    guide = Image.new("L", (w, h), 0)
    g = ImageDraw.Draw(guide)
    cx, cy = px((0, NAVEL))
    r = pose.radius * UNIT * SS
    g.ellipse((cx - r, cy - r, cx + r, cy + r), outline=255, width=2 * SS)
    g.rectangle((*px((-0.5, 1.0)), *px((0.5, 0.0))), outline=255, width=2 * SS)
    for i in range(1, 8):
        for x0, x1 in ((-0.5, -0.47), (0.5, 0.47)):
            g.line((*px((x0, i / 8)), *px((x1, i / 8))), fill=255, width=2 * SS)
    guide = np.asarray(guide, dtype=float) / 255
    guide_glow = blur(guide, 7)

    yy, xx = np.mgrid[0:h, 0:w]
    r2 = ((xx - CX * SS) / (w * 0.42)) ** 2 + ((yy - (GROUND - NAVEL * UNIT) * SS) / (h * 0.62)) ** 2
    backdrop = np.exp(-r2 * 1.6)

    def c(rgb):
        return np.array(rgb, dtype=float).reshape(1, 1, 3)

    img = c((0.027, 0.031, 0.039)) + backdrop[..., None] * c((0.02, 0.055, 0.11))
    img = img + guide[..., None] * c((0.18, 0.89, 0.9)) * 0.3 + guide_glow[..., None] * c((0.18, 0.89, 0.9)) * 0.2
    img = img + halo[..., None] * c((0.05, 0.22, 0.6)) * look["halo"]
    img = img + shell[..., None] * c((0.14, 0.5, 1.0)) * look["shell"]
    img = img + far[..., None] * c((0.95, 0.26, 0.08)) * look["far"]
    img = img + near[..., None] * c((1.0, 0.52, 0.18)) * look["near"]
    img = img + core[..., None] * c((1.0, 0.87, 0.66)) * look["core"]
    img = 1 - np.exp(-img * look["exposure"])
    out = Image.fromarray(np.clip(img * 255, 0, 255).astype(np.uint8), "RGB").resize((W, H), Image.LANCZOS)
    return finish(out, pose, skin, skin_labels)


LOOK = {"second": 0.72, "skin_blur": 2.2, "skin_gain": 0.9, "bone_blur": 1.0, "bone_gain": 0.22,
        "halo": 1.3, "shell": 0.85, "far": 0.55, "near": 0.48, "core": 0.8, "exposure": 1.1}

LIME, TEXT, DIM = (200, 240, 0), (212, 215, 221), (110, 116, 126)


def fpx(p):
    return (CX + p[0] * UNIT, GROUND - p[1] * UNIT)


def mono(size, bold=False):
    for name in (("consolab.ttf", "DejaVuSansMono-Bold.ttf") if bold else ("consola.ttf", "DejaVuSansMono.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def finish(image: Image.Image, pose: Pose, skin, labels) -> Image.Image:
    """Callouts for the proportions, the corner labels, the frame and its rounded corners."""
    image = image.convert("RGBA")
    over = Image.new("RGBA", image.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    name_font, value_font = mono(13, bold=True), mono(13)
    lime, line = LIME + (235,), LIME + (175,)

    def callout(label, value, slot, target, elbow=False):
        lx, ly = fpx(slot)
        tx, ty = fpx(target)
        right, ring = lx > tx, 7
        if elbow:
            d.line([(lx, ly), (tx, ly), (tx, ty - ring if ly < ty else ty + ring)], fill=line, width=1)
        else:
            d.line([(lx, ly), (tx + (ring if right else -ring), ly)], fill=line, width=1)
        d.ellipse((tx - ring, ty - ring, tx + ring, ty + ring), outline=lime, width=1)
        d.ellipse((tx - 2.2, ty - 2.2, tx + 2.2, ty + 2.2), fill=lime)
        d.ellipse((lx - 2.2, ly - 2.2, lx + 2.2, ly + 2.2), fill=lime)
        ax = lx + 9 if right else lx - 9
        d.text((ax, ly - 4), label, font=name_font, fill=lime, anchor="ls" if right else "rs")
        d.text((ax, ly + 15), value, font=value_font, fill=TEXT + (235,), anchor="ls" if right else "rs")

    level = pose.apply(skin, labels, "first")
    second = pose.apply(skin, labels, "second")
    crown = level[np.argmax(level[:, 1])]
    tip = level[np.argmax(level[:, 0])]  # the figure's left hand, on the viewer's right
    right_side = second[second[:, 0] > 0.05]
    sole = right_side[np.argmin(right_side[:, 1] + 0.0 * right_side[:, 0])]
    callout("HEAD", "one eighth of the height", (-0.74, 1.075), (crown[0], crown[1]), elbow=True)
    callout("NAVEL", "centre of the circle", (-0.74, NAVEL), (0, NAVEL))
    callout("ARM SPAN", "close to the height", (0.74, tip[1]), (tip[0], tip[1]))
    callout("STANCE", "feet on the circle", (0.74, 0.2), (sole[0], sole[1] + 0.012), elbow=True)

    d.text((24, 30), "// VITRUVIAN.XRAY", font=mono(13), fill=lime, anchor="ls")
    d.text((W - 24, H - 34), "PROPORTIONS AFTER LEONARDO DA VINCI, C. 1490 · ILLUSTRATIVE", font=mono(11), fill=DIM + (255,), anchor="rs")
    d.text((W - 24, H - 18), "BODY: BRIANJ.SEELY'S ANATOMY SERIES, CC BY 4.0, RE-POSED", font=mono(11), fill=DIM + (255,), anchor="rs")
    d.rounded_rectangle((0, 0, W - 1, H - 1), radius=14, outline=LIME + (90,), width=1)
    image = Image.alpha_composite(image, over)
    corners = Image.new("L", image.size, 0)
    ImageDraw.Draw(corners).rounded_rectangle((0, 0, W - 1, H - 1), radius=14, fill=255)
    image.putalpha(corners)
    return image


def main():
    image = render(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]))
    image.save(sys.argv[3], optimize=True)
    print("wrote", sys.argv[3], image.size)


if __name__ == "__main__":
    main()
