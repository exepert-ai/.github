"""The X-ray Vitruvian Man's body, posed in Blender (headless).

    blender -b --factory-startup --python vitruvian_body.py -- \\
        <shell.bin> <skin.obj> <pose.json> <skin-posed.obj> [points]

- shell.bin: the light atlas's body shell (brianj.seely's series, CC BY 4.0;
  see CREDITS.md) as float32 triangle corners, already in the hero frame
  (height 1, feet on y = 0, facing +z), as EXEPERT's point build normalises it.
- skin.obj and pose.json: from `vitruvian_xray.py pose`. The skin's labelled
  points give each vertex its bone; pose.json holds the fitted joints and
  every bone's transform for both poses.

The shell is cut into closed pieces. Each arm, with the deltoid over its
humeral head, is cut off and capped: the sculpt fuses the inner arm to the
torso from mid-chest to the armpit, and any skinning would stretch that strip
into a web as the arm rises. The rest of the body is capped where the arms
were. Each arm turns rigidly about its humeral head (after the shoulder
girdle's lift); the body bends with smoothed skin weights at the shoulder
girdle and the hips. The body with level arms and standing legs, plus the
raised arms and the spread legs (cut where they stop following the legs and
capped inside the body), are merged by a voxel remesh into one watertight
surface, so every limb grows out of one trunk with no seams. Points sampled
uniformly over it are written to skin-posed.obj.
"""
import json
import sys
import time

import bmesh
import bpy
import numpy as np
from mathutils.kdtree import KDTree

SUBDIVISIONS = 2  # each splits every triangle in four
SMOOTH_LEGS = 80  # weight smoothing passes along the surface at the hips
SMOOTH_REST = 25  # and at the shoulder girdle
DELTOID = 0.045  # girdle skin this close to a humeral head, outside its centre, goes with the arm
VOXEL = 0.0025  # remesh voxel, in units of height
SEED = 1490
SIDES = (("Left", 1), ("Right", -1))
ARM = {s: (f"{s}Arm", f"{s}ForeArm", f"{s}Hand") for s, _ in SIDES}
LEGS = {f"{s}{p}" for s, _ in SIDES for p in ("UpLeg", "Leg", "Foot", "ToeBase")}


def log(*parts):
    print("[vitruvian]", *parts, flush=True)


def read_labelled(path):
    points, labels, group = [], [], ""
    with open(path, encoding="utf-8") as file:
        for line in file:
            if line.startswith("g "):
                group = line[2:].strip()
            elif line.startswith("v "):
                points.append([float(v) for v in line.split()[1:4]])
                labels.append(group)
    return np.array(points), np.array(labels)


def tree_of(points):
    tree = KDTree(len(points))
    for i, p in enumerate(points):
        tree.insert(p, i)
    tree.balance()
    return tree


def nearest(tree, labels, coords):
    return np.array([labels[tree.find(c)[1]] for c in coords])


def weld(corners):
    key = np.round(corners / 1e-5).astype(np.int64)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return corners[first].astype(float), inverse.ravel().reshape(-1, 3)


def rim_loops(bm):
    """The boundary as ordered loops of vertices."""
    rims = {e for e in bm.edges if e.is_boundary}
    loops = []
    while rims:
        edge = rims.pop()
        start, here = edge.verts
        loop = [start, here]
        while here is not start:
            nxt = next((e for e in here.link_edges if e in rims), None)
            if nxt is None:
                break
            rims.discard(nxt)
            here = nxt.other_vert(here)
            loop.append(here)
        loops.append(loop[:-1] if loop[-1] is start else loop)
    return loops


def cap(bm):
    """Every hole closed by a fan to its centre; returns how many rim edges were capped."""
    capped = 0
    for loop in rim_loops(bm):
        if len(loop) < 3:
            continue
        centre = bm.verts.new(tuple(sum((v.co for v in loop), loop[0].co * 0) / len(loop)))
        for a, b in zip(loop, loop[1:] + loop[:1]):
            try:
                bm.faces.new((a, b, centre))
                capped += 1
            except ValueError:
                pass
    return capped


def closed(verts, tris, name, subdivide=True):
    """The faces as one bmesh with every hole capped, optionally subdivided; as arrays."""
    used, local = np.unique(tris, return_inverse=True)
    bm = bmesh.new()
    vs = [bm.verts.new(tuple(verts[i])) for i in used]
    for a, b, c in local.reshape(-1, 3):
        try:
            bm.faces.new((vs[a], vs[b], vs[c]))
        except ValueError:
            pass
    rims = cap(bm)
    for _ in range(SUBDIVISIONS if subdivide else 0):
        bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=1, use_grid_fill=True)
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    open_edges = sum(1 for e in bm.edges if not e.is_manifold)
    bm.verts.index_update()
    out_v = np.array([v.co[:] for v in bm.verts])
    out_t = np.array([[v.index for v in f.verts] for f in bm.faces])
    bm.free()
    log(f"{name}: {rims} rim edges capped, {len(out_v)} vertices, {open_edges} non-manifold edges")
    return out_v, out_t


def cut_pieces(verts, tris, labels, rig):
    """Each arm (and the deltoid over its head) and the rest of the body, as separate face sets."""
    piece = np.full(len(verts), "body", dtype=object)
    for side, sign in SIDES:
        head = np.array(rig[f"{side}Arm"])
        arm = np.isin(labels, ARM[side])
        deltoid = (labels == f"{side}Shoulder") & (np.linalg.norm(verts - head, axis=1) < DELTOID) & (verts[:, 0] * sign > head[0] * sign - 0.01)
        piece[arm | deltoid] = side
    # Each face goes to the piece that owns most of its corners, so the cut runs along edges and
    # every rim is one clean loop.
    face_piece = piece[tris]
    owner = np.where((face_piece == "body").sum(axis=1) >= 2, "body",
                     np.where((face_piece == "Left").sum(axis=1) >= 2, "Left", "Right"))
    out = {name: tris[owner == name] for name in ("body", "Left", "Right")}
    log("cut: " + ", ".join(f"{name} {len(t)} faces" for name, t in out.items()))
    return out


def edges_of(tris):
    e = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    return np.unique(e, axis=0)


def body_weights(verts, tris, labels, names):
    """One-hot bones from the labels, smoothed along the surface (long at the hips, short above)."""
    index = {n: i for i, n in enumerate(names)}
    w = np.zeros((len(verts), len(names)))
    w[np.arange(len(verts)), [index[l] for l in labels]] = 1.0
    edges = edges_of(tris)
    degree = np.bincount(edges.ravel(), minlength=len(verts)).astype(float)[:, None]
    legs = np.array([n == "Hips" or n in LEGS for n in names])
    for step in range(max(SMOOTH_LEGS, SMOOTH_REST)):
        active = np.where(legs, step < SMOOTH_LEGS, step < SMOOTH_REST)
        total = np.zeros_like(w)
        np.add.at(total, edges[:, 0], w[edges[:, 1]])
        np.add.at(total, edges[:, 1], w[edges[:, 0]])
        smoothed = 0.5 * w + 0.5 * total / np.maximum(degree, 1)
        w[:, active] = smoothed[:, active]
    return w / w.sum(axis=1, keepdims=True)


def skin(verts, weights, names, transforms):
    """Linear blend skinning with the poses' turns in the picture's plane."""
    m = np.zeros((len(verts), 2, 3))
    for b, name in enumerate(names):
        m += weights[:, b, None, None] * np.array(transforms[name])[None]
    out = verts.copy()
    out[:, :2] = np.einsum("vij,vj->vi", m[:, :, :2], verts[:, :2]) + m[:, :, 2]
    return out


def turned(verts, transform):
    m = np.array(transform)
    out = verts.copy()
    out[:, :2] = verts[:, :2] @ m[:, :2].T + m[:, 2]
    return out


def merge(parts):
    verts, faces, offset = [], [], 0
    for v, t in parts:
        verts.append(v)
        faces.append(t + offset)
        offset += len(v)
    mesh = bpy.data.meshes.new("both")
    mesh.from_pydata(np.concatenate(verts).tolist(), [], np.concatenate(faces).tolist())
    obj = bpy.data.objects.new("both", mesh)
    bpy.context.collection.objects.link(obj)
    remesh = obj.modifiers.new("remesh", "REMESH")
    remesh.mode = "VOXEL"
    remesh.voxel_size = VOXEL
    remesh.adaptivity = 0.0
    return bpy.data.meshes.new_from_object(obj.evaluated_get(bpy.context.evaluated_depsgraph_get()))


def sample(mesh, count, out_path):
    co = np.empty(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    mesh.calc_loop_triangles()
    tris = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int64)
    mesh.loop_triangles.foreach_get("vertices", tris)
    tris = tris.reshape(-1, 3)
    a, b, c = co[tris[:, 0]], co[tris[:, 1]], co[tris[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    rng = np.random.default_rng(SEED)
    pick = rng.choice(len(tris), size=count, p=areas / areas.sum())
    r1, r2 = rng.random(count), rng.random(count)
    s = np.sqrt(r1)
    points = (1 - s)[:, None] * a[pick] + (s * (1 - r2))[:, None] * b[pick] + (s * r2)[:, None] * c[pick]
    lines = ["# X-ray Vitruvian Man: the light atlas body shell (brianj.seely, CC BY 4.0), posed and merged", "g skin"]
    lines += [f"v {x:.4f} {y:.4f} {z:.4f}" for x, y, z in points]
    with open(out_path, "w", encoding="utf-8", newline="\n") as file:
        file.write("\n".join(lines) + "\n")
    log(f"sampled {count} points over {len(tris)} triangles, {len(mesh.vertices)} vertices")


def main():
    args = sys.argv[sys.argv.index("--") + 1:]
    shell_path, skin_path, pose_path, out_path = args[:4]
    count = int(args[4]) if len(args) > 4 else 80_000
    start = time.time()
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    pose = json.loads(open(pose_path, encoding="utf-8").read())
    rig, names = pose["rig"], list(pose["rig"])
    points, labels = read_labelled(skin_path)
    tree = tree_of(points)
    verts, tris = weld(np.fromfile(shell_path, dtype=np.float32).reshape(-1, 3))
    log(f"shell: {len(tris)} triangles, {len(verts)} vertices")
    pieces = cut_pieces(verts, tris, nearest(tree, labels, verts), rig)

    body_v, body_t = closed(verts, pieces["body"], "body")
    body_points = ~np.isin(labels, [b for s, _ in SIDES for b in ARM[s]])
    body_tree = tree_of(points[body_points])
    w = body_weights(body_v, body_t, nearest(body_tree, labels[body_points], body_v), names)
    arms = {side: closed(verts, pieces[side], f"{side.lower()} arm") for side, _ in SIDES}

    parts = [(skin(body_v, w, names, pose["first"]), body_t)]
    for side, _ in SIDES:
        arm_v, arm_t = arms[side]
        parts.append((turned(arm_v, pose["first"][f"{side}Arm"]), arm_t))
        parts.append((turned(arm_v, pose["second"][f"{side}Arm"]), arm_t))
    # The spread legs: the body posed again, only where it follows the legs, capped.
    spread_v = skin(body_v, w, names, pose["second"])
    legs = w[:, [i for i, n in enumerate(names) if n in LEGS]].sum(axis=1) >= 0.5
    parts.append(closed(spread_v, body_t[legs[body_t].all(axis=1)], "spread legs", subdivide=False))
    log(f"posed in {time.time() - start:.1f}s")
    union = merge(parts)
    log(f"remeshed: {len(union.polygons)} faces, {time.time() - start:.1f}s")
    sample(union, count, out_path)
    log(f"done in {time.time() - start:.1f}s")


main()
