"""The X-ray Vitruvian Man for the org profile: a static PNG.

The body and skeleton are brianj.seely's anatomy series (CC BY 4.0; see
CREDITS.md) as EXEPERT samples it into labelled point clouds: every point
carries the bone it moves with, on the 22-joint rig EXEPERT fits to it.
The figure takes Leonardo da Vinci's two poses at once:
- the shoulder girdle lifts (the collarbones turn up), as it does whenever
  the arms rise;
- the arms swing about the shoulder joints to level, and again until the
  hands are level with the crown (a real arm span falls short of the
  height, so the fingertips can't reach a circle on the navel);
- the legs stay together, and again open to 30 degrees from vertical, the
  equilateral gap Vitruvius describes; the circle passes through the soles.

Three steps build it (make_art.py runs the last):
1. `python vitruvian_xray.py pose <skin.obj> <pose.json>` works out the pose
   from the labelled skin and writes every bone's transform.
2. vitruvian_body.py, in Blender, poses the body shell mesh with those
   transforms and merges both poses into one seamless surface:
   skin-posed.obj.
3. render() draws that surface as a translucent shell and the skeleton,
   posed by the same transforms, as a glowing X-ray.

The skin and skeleton are the light atlas's layers sampled denser than the
landing page uses them (70,000 and 140,000 points), from the same build.
"""
import json
import math
import pathlib
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 640
SS = 2  # supersampling
UNIT = 430  # pixels per figure height
CX, GROUND = W / 2, 594
NAVEL = 0.6  # the circle's centre, as a fraction of height
GIRDLE_LIFT = 15.0  # degrees the collarbones turn up

# The rig's rest joints for the light atlas (EXEPERT's hero rig, "light-atlas/standing"),
# in units of height: x the figure's left, y up, z toward the viewer.
RIG = {
    "Hips": (-0.0002, 0.5254, 0.0006), "Spine": (0.0028, 0.6078, 0.0141),
    "Spine1": (-0.004, 0.6614, 0.0056), "Spine2": (-0.0012, 0.7433, 0.0013),
    "Neck": (-0.0009, 0.8345, -0.0121), "Head": (-0.0003, 0.92, -0.0063),
    "LeftShoulder": (0.0257, 0.8042, -0.0168), "LeftArm": (0.1057, 0.7739, -0.0214),
    "LeftForeArm": (0.1542, 0.607, -0.0201), "LeftHand": (0.1774, 0.5076, 0.024),
    "RightShoulder": (-0.0274, 0.8044, -0.016), "RightArm": (-0.1069, 0.7743, -0.0198),
    "RightForeArm": (-0.1576, 0.6059, -0.0181), "RightHand": (-0.1762, 0.5055, 0.0244),
    "LeftUpLeg": (0.0477, 0.49, 0.0016), "LeftLeg": (0.0446, 0.2651, -0.0104),
    "LeftFoot": (0.0418, 0.0448, -0.0259), "LeftToeBase": (0.0457, 0.0153, 0.0361),
    "RightUpLeg": (-0.0481, 0.49, -0.0004), "RightLeg": (-0.0448, 0.2651, -0.0104),
    "RightFoot": (-0.0426, 0.0443, -0.023), "RightToeBase": (-0.0471, 0.0148, 0.0371),
}
PARENT = {
    "Hips": None, "Spine": "Hips", "Spine1": "Spine", "Spine2": "Spine1", "Neck": "Spine2", "Head": "Neck",
    "LeftShoulder": "Spine2", "LeftArm": "LeftShoulder", "LeftForeArm": "LeftArm", "LeftHand": "LeftForeArm",
    "RightShoulder": "Spine2", "RightArm": "RightShoulder", "RightForeArm": "RightArm", "RightHand": "RightForeArm",
    "LeftUpLeg": "Hips", "LeftLeg": "LeftUpLeg", "LeftFoot": "LeftLeg", "LeftToeBase": "LeftFoot",
    "RightUpLeg": "Hips", "RightLeg": "RightUpLeg", "RightFoot": "RightLeg", "RightToeBase": "RightFoot",
}
SIDES = (("Left", 1), ("Right", -1))
ARM = {s: (f"{s}Arm", f"{s}ForeArm", f"{s}Hand") for s, _ in SIDES}
LEG = {s: (f"{s}UpLeg", f"{s}Leg", f"{s}Foot", f"{s}ToeBase") for s, _ in SIDES}


def load(path: pathlib.Path):
    """A point cloud: an (n, 3) array, and each point's bone (its `g` group)."""
    points, labels, group = [], [], ""
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("g "):
            group = line[2:].strip()
        elif line.startswith("v "):
            points.append([float(v) for v in line.split()[1:4]])
            labels.append(group)
    return np.array(points), np.array(labels)


# Poses are turns in the picture's plane (about the z axis), as 2 x 3 affine maps of (x, y).
def turn(pivot, angle):
    c, s = math.cos(angle), math.sin(angle)
    px_, py_ = pivot[0], pivot[1]
    return np.array([[c, -s, px_ - c * px_ + s * py_], [s, c, py_ - s * px_ - c * py_]])


def then(outer, inner):
    """outer after inner."""
    a = np.vstack([outer, [0, 0, 1]])
    b = np.vstack([inner, [0, 0, 1]])
    return (a @ b)[:2]


IDENTITY = np.array([[1.0, 0, 0], [0, 1.0, 0]])


def move(points, m):
    out = points.copy()
    out[:, :2] = points[:, :2] @ m[:, :2].T + m[:, 2]
    return out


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


def make_pose(skin, labels, lift_degrees=GIRDLE_LIFT):
    """Every bone's transform for both of Leonardo's poses, worked out from the labelled skin."""
    crown = skin[labels == "Head"][:, 1].max()
    first, second = {b: IDENTITY for b in RIG}, {b: IDENTITY for b in RIG}
    radius, targets = 0.0, {}
    for side, sign in SIDES:
        girdle = turn(RIG[f"{side}Shoulder"], sign * math.radians(lift_degrees))
        shoulder = girdle[:, :2] @ np.array(RIG[f"{side}Arm"][:2]) + girdle[:, 2]
        arm = move(skin[np.isin(labels, ARM[side])], girdle)
        hand = move(skin[labels == f"{side}Hand"], girdle)[:, :2].mean(axis=0) - shoulder
        level = (0.0 if sign > 0 else math.pi) - math.atan2(hand[1], hand[0])
        up = lambda extra: move(arm, turn(shoulder, level + sign * extra))[:, 1].max() - crown
        raised = level + sign * bisect(0.0, 1.4, up)
        hip = RIG[f"{side}UpLeg"]
        foot = skin[labels == f"{side}Foot"][:, :2].mean(axis=0) - np.array(hip[:2])
        spread = sign * (math.radians(30) - math.atan2(foot[0] * sign, -foot[1]))
        first[f"{side}Shoulder"] = second[f"{side}Shoulder"] = girdle
        for bone in ARM[side]:
            first[bone] = then(turn(shoulder, level), girdle)
            second[bone] = then(turn(shoulder, raised), girdle)
        for bone in LEG[side]:
            second[bone] = turn(hip, spread)
        leg = move(skin[np.isin(labels, LEG[side])], second[f"{side}UpLeg"])
        radius = max(radius, from_centre(leg).max())
        if sign > 0:  # callout targets on the figure's left, the viewer's right
            reach = move(skin[np.isin(labels, ARM[side])], first[f"{side}Arm"])
            targets["fingertip"] = reach[np.argmax(reach[:, 0]), :2].tolist()
            targets["sole"] = leg[np.argmin(leg[:, 1]), :2].tolist()
    targets["crown"] = [0.0, float(crown)]
    return {
        "lift_degrees": lift_degrees,
        "radius": float(radius),
        "targets": targets,
        "rig": RIG,
        "parent": PARENT,
        "first": {b: m.tolist() for b, m in first.items()},
        "second": {b: m.tolist() for b, m in second.items()},
    }


def pose_points(points, labels, transforms, bones=None):
    """Points moved by their bone's transform; with `bones`, only those bones' points."""
    keep = np.ones(len(points), bool) if bones is None else np.isin(labels, bones)
    out = []
    for bone in np.unique(labels[keep]):
        out.append(move(points[keep & (labels == bone)], np.array(transforms[bone])))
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


LOOK = {"second": 0.72, "skin_blur": 2.2, "skin_gain": 0.9, "bone_blur": 1.0, "bone_gain": 0.22,
        "halo": 1.3, "shell": 0.85, "far": 0.55, "near": 0.48, "core": 0.8, "exposure": 1.1}


def render(skin_path: pathlib.Path, skeleton_path: pathlib.Path, pose_path: pathlib.Path, look: dict | None = None) -> Image.Image:
    """The picture, from the merged posed skin, the labelled skeleton and the pose."""
    look = {**LOOK, **(look or {})}
    w, h = W * SS, H * SS
    pose = json.loads(pose_path.read_text(encoding="utf-8"))
    skin, _ = load(skin_path)
    bones, bone_labels = load(skeleton_path)
    limbs = [b for s, _ in SIDES for b in ARM[s] + LEG[s]]
    bone_density = np.maximum(
        splat(pose_points(bones, bone_labels, pose["first"]), w, h),
        splat(pose_points(bones, bone_labels, pose["second"], limbs), w, h) * look["second"],
    )
    # Skin: one surface for both poses, brightest where it turns away (the X-ray rim).
    shell = 1 - np.exp(-blur(splat(skin, w, h), look["skin_blur"]) * look["skin_gain"])
    halo = blur(shell, 22)
    # Bones: dense where seen edge-on, so the cortex reads brighter than the marrow.
    core = 1 - np.exp(-blur(bone_density, look["bone_blur"]) * look["bone_gain"])
    near, far = blur(core, 5), blur(core, 20)

    guide = Image.new("L", (w, h), 0)
    g = ImageDraw.Draw(guide)
    cx, cy = px((0, NAVEL))
    r = pose["radius"] * UNIT * SS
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
    return finish(out, pose["targets"])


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


def finish(image: Image.Image, targets: dict) -> Image.Image:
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

    tip, sole, crown = targets["fingertip"], targets["sole"], targets["crown"]
    callout("HEAD", "one eighth of the height", (-0.74, 1.075), crown, elbow=True)
    callout("NAVEL", "centre of the circle", (-0.74, NAVEL), (0, NAVEL))
    callout("ARM SPAN", "close to the height", (0.74, tip[1]), tip)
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
    if len(sys.argv) >= 4 and sys.argv[1] == "pose":
        skin, labels = load(pathlib.Path(sys.argv[2]))
        lift = float(sys.argv[4]) if len(sys.argv) > 4 else GIRDLE_LIFT
        pathlib.Path(sys.argv[3]).write_text(json.dumps(make_pose(skin, labels, lift), indent=1), encoding="utf-8")
        print("wrote", sys.argv[3])
    elif len(sys.argv) == 6 and sys.argv[1] == "render":
        image = render(*(pathlib.Path(a) for a in sys.argv[2:5]))
        image.save(sys.argv[5], optimize=True)
        print("wrote", sys.argv[5], image.size)
    else:
        raise SystemExit(
            "usage: vitruvian_xray.py pose <skin.obj> <pose.json> [lift degrees]\n"
            "       vitruvian_xray.py render <skin-posed.obj> <skeleton.obj> <pose.json> <out.png>"
        )


if __name__ == "__main__":
    main()
