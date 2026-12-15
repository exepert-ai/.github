"""The X-ray Vitruvian Man's body, posed in Blender (headless).

    blender -b --factory-startup --python vitruvian_body.py -- \\
        <shell.bin> <skin.obj> <pose.json> <skin-posed.obj> [points]

- shell.bin: the light atlas's body shell (brianj.seely's series, CC BY 4.0;
  see CREDITS.md) as float32 triangle corners, already in the hero frame
  (height 1, feet on y = 0, facing +z), as EXEPERT's point build normalises it.
- skin.obj: the same shell's labelled points: each `g` group is the bone its
  points move with. They give the mesh its skin weights.
- pose.json: every bone's transform for both poses, from
  `vitruvian_xray.py pose`.

The mesh is welded and subdivided, then rigged on the 22 joints. Each vertex
takes the bone of its nearest labelled point, and the weights are smoothed
along the surface, so shoulders and hips bend instead of breaking. The body
is posed with arms level and legs together; then, posed again with arms
raised and legs spread, only its limbs are kept, cut where they stop
following the arms and legs and capped inside the first body. A voxel remesh
merges the two into one watertight surface: the four arms and four legs grow
out of one trunk with no seams. Points sampled uniformly over that surface
are written to skin-posed.obj.
"""
import json
import sys
import time

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.kdtree import KDTree

SUBDIVISIONS = 2  # each splits every triangle in four
# Weight smoothing passes along the surface: long at the hips, where the spread legs must flow out
# of the pelvis, short at the shoulders, where a long blend would drag the torso's side up with the arm.
SMOOTH_LEGS = 80
SMOOTH_ARMS = 25
# The hanging arms touch the torso; below the shoulder joints the torso's side keeps no arm weight,
# so the armpit folds instead of the torso being dragged out with the arm.
ARMPIT_Y = 0.77
PRESERVE_VOLUME = False  # dual quaternion skinning
VOXEL = 0.0025  # remesh voxel, in units of height
SEED = 1490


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
    return np.array(points), labels


def build_shell(path):
    corners = np.fromfile(path, dtype=np.float32).reshape(-1, 3)
    bm = bmesh.new()
    verts = [bm.verts.new(tuple(map(float, c))) for c in corners]
    for index in range(0, len(verts), 3):
        bm.faces.new(verts[index:index + 3])
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    open_edges = sum(1 for e in bm.edges if len(e.link_faces) != 2)
    log(f"shell: {len(corners) // 3} triangles, {len(bm.verts)} vertices welded, {open_edges} non-manifold edges")
    for _ in range(SUBDIVISIONS):
        bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=1, use_grid_fill=True)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    mesh = bpy.data.meshes.new("body")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("body", mesh)
    bpy.context.collection.objects.link(obj)
    log(f"subdivided: {len(mesh.vertices)} vertices, {len(mesh.polygons)} faces")
    return obj


def build_rig(rig, parent):
    data = bpy.data.armatures.new("rig")
    obj = bpy.data.objects.new("rig", data)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    main_child = {"Hips": "Spine", "Spine2": "Neck"}
    for name, head in rig.items():
        bone = data.edit_bones.new(name)
        bone.head = Vector(head)
        children = [c for c, p in parent.items() if p == name]
        child = main_child.get(name) or (children[0] if children else None)
        if child:
            tail = Vector(rig[child])
        elif name == "Head":
            tail = Vector(head) + Vector((0, 0.07, 0))
        elif name.endswith("Hand"):
            tail = Vector(head) + (Vector(head) - Vector(rig[parent[name]])).normalized() * 0.06
        else:  # toes
            tail = Vector(head) + Vector((0, 0, 0.03))
        bone.tail = tail
    for name, p in parent.items():
        if p:
            data.edit_bones[name].parent = data.edit_bones[p]
    bpy.ops.object.mode_set(mode="OBJECT")
    return obj


def weight_from_labels(body, rig, skin_path):
    """Nearest labelled point's bone, then smoothed along the surface."""
    points, labels = read_labelled(skin_path)
    names = list(rig)
    index = {n: i for i, n in enumerate(names)}
    tree = KDTree(len(points))
    for i, p in enumerate(points):
        tree.insert(p, i)
    tree.balance()
    mesh = body.data
    n = len(mesh.vertices)
    co = np.empty(n * 3)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    weights = np.zeros((n, len(names)))
    for v in range(n):
        _, nearest, _ = tree.find(co[v])
        weights[v, index[labels[nearest]]] = 1.0
    edges = np.empty(len(mesh.edges) * 2, dtype=np.int64)
    mesh.edges.foreach_get("vertices", edges)
    edges = edges.reshape(-1, 2)
    degree = np.bincount(edges.ravel(), minlength=n).astype(float)[:, None]
    legs = np.array([name == "Hips" or "Leg" in name or "Foot" in name or "Toe" in name for name in names])
    arm_cols = [index[n] for n in names if n.endswith(("Arm", "ForeArm", "Hand"))]
    trunk = np.isin(weights.argmax(axis=1), [index[n] for n in ("Hips", "Spine", "Spine1", "Spine2")])
    blocked = np.nonzero(trunk & (co[:, 1] < ARMPIT_Y))[0]
    for step in range(max(SMOOTH_LEGS, SMOOTH_ARMS)):
        active = np.where(legs, step < SMOOTH_LEGS, step < SMOOTH_ARMS)
        total = np.zeros_like(weights)
        np.add.at(total, edges[:, 0], weights[edges[:, 1]])
        np.add.at(total, edges[:, 1], weights[edges[:, 0]])
        smoothed = 0.5 * weights + 0.5 * total / np.maximum(degree, 1)
        weights[:, active] = smoothed[:, active]
        weights[np.ix_(blocked, arm_cols)] = 0.0
    weights /= weights.sum(axis=1, keepdims=True)
    groups = {name: body.vertex_groups.new(name=name) for name in names}
    q = np.round(weights * 100).astype(int)  # assign in batches of equal weight
    for b, name in enumerate(names):
        for level in np.unique(q[:, b]):
            if level == 0:
                continue
            groups[name].add(np.nonzero(q[:, b] == level)[0].tolist(), level / 100, "REPLACE")
    unweighted = int((q.sum(axis=1) == 0).sum())
    log(f"weights: {len(points)} labelled points, {unweighted} vertices without weight")
    return weights, names


def affine(m):
    (a, b, tx), (c, d, ty) = m
    return Matrix(((a, b, 0, tx), (c, d, 0, ty), (0, 0, 1, 0), (0, 0, 0, 1)))


def posed_copy(body, rig_obj, transforms, order):
    for name in order:
        rig_obj.pose.bones[name].matrix = affine(transforms[name]) @ rig_obj.data.bones[name].matrix_local
        bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    mesh = bpy.data.meshes.new_from_object(body.evaluated_get(depsgraph))
    for bone in rig_obj.pose.bones:
        bone.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()
    return mesh


LIMBS = {f"{side}{part}" for side in ("Left", "Right") for part in ("Arm", "ForeArm", "Hand", "UpLeg", "Leg", "Foot", "ToeBase")}


def limbs_only(mesh, weights, names, threshold=0.5):
    """The posed limbs alone: every face whose corners follow the arms and legs at least `threshold`,
    with the cuts at the shoulders and hips capped. The caps lie inside the first pose's body."""
    columns = [i for i, name in enumerate(names) if name in LIMBS]
    keep = weights[:, columns].sum(axis=1) >= threshold
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.verts.ensure_lookup_table()
    drop = [f for f in bm.faces if not all(keep[v.index] for v in f.verts)]
    bmesh.ops.delete(bm, geom=drop, context="FACES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    rims = [e for e in bm.edges if e.is_boundary]
    bmesh.ops.holes_fill(bm, edges=rims, sides=0)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    out = bpy.data.meshes.new("limbs")
    bm.to_mesh(out)
    open_edges = sum(1 for e in bm.edges if e.is_boundary)
    bm.free()
    log(f"limbs: {len(out.vertices)} vertices, {len(rims)} rim edges capped, {open_edges} still open")
    return out


def mesh_arrays(mesh):
    co = np.empty(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    mesh.calc_loop_triangles()
    tris = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int64)
    mesh.loop_triangles.foreach_get("vertices", tris)
    return co.reshape(-1, 3), tris.reshape(-1, 3)


def merged(meshes):
    verts, faces, offset = [], [], 0
    for mesh in meshes:
        co, tris = mesh_arrays(mesh)
        verts.append(co)
        faces.append(tris + offset)
        offset += len(co)
    mesh = bpy.data.meshes.new("both")
    mesh.from_pydata(np.concatenate(verts).tolist(), [], np.concatenate(faces).tolist())
    obj = bpy.data.objects.new("both", mesh)
    bpy.context.collection.objects.link(obj)
    remesh = obj.modifiers.new("remesh", "REMESH")
    remesh.mode = "VOXEL"
    remesh.voxel_size = VOXEL
    remesh.adaptivity = 0.0
    depsgraph = bpy.context.evaluated_depsgraph_get()
    return bpy.data.meshes.new_from_object(obj.evaluated_get(depsgraph))


def sample(mesh, count, out_path):
    co, tris = mesh_arrays(mesh)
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
    log(f"sampled {count} points over {len(tris)} triangles, area {areas.sum():.3f}")


def main():
    args = sys.argv[sys.argv.index("--") + 1:]
    shell_path, skin_path, pose_path, out_path = args[:4]
    count = int(args[4]) if len(args) > 4 else 80_000
    start = time.time()
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    pose = json.loads(open(pose_path, encoding="utf-8").read())
    body = build_shell(shell_path)
    rig_obj = build_rig(pose["rig"], pose["parent"])
    weights, names = weight_from_labels(body, pose["rig"], skin_path)
    modifier = body.modifiers.new("rig", "ARMATURE")
    modifier.object = rig_obj
    modifier.use_deform_preserve_volume = PRESERVE_VOLUME
    order = list(pose["rig"])  # parents come before their children
    first = posed_copy(body, rig_obj, pose["first"], order)
    second = limbs_only(posed_copy(body, rig_obj, pose["second"], order), weights, names)
    log(f"posed both in {time.time() - start:.1f}s")
    union = merged([first, second])
    log(f"remeshed: {len(union.vertices)} vertices, {len(union.polygons)} faces, {time.time() - start:.1f}s")
    sample(union, count, out_path)
    log(f"done in {time.time() - start:.1f}s")


main()
