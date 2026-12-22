"""Generate wide KLP Lame keycaps (MX stem + MX size) for a Keychron K3 by
stretching the original 1U STL along X.

Method: take the stem out, cut the 1U shell at x = 0 (the deepest line of the
dish), move the halves apart and bridge the seam with straight walls, so the
top is one uniform trough with the original rounded ends. Then the original
stem and cross hole go back in unchanged. Optionally union MX-cross
stabilizer stems at +/- STAB_OFFSET.

Usage: python generate.py <repo_stl_dir> <out_dir>
"""
import sys
from pathlib import Path

import numpy as np
import trimesh
import manifold3d as mf

UNIT = 18.0          # repo convention: 1U = 18.0 mm, 1.5U = 27.0 mm
STAB_OFFSET = 12.0   # matches Keychron_Stab_Adapter 2.25U post spacing
CLEARANCE = 0.2      # extra width for cross holes (0.1 mm per side), print tolerance
# Spacebar stabilizer posts, taken from Keychron_Stab_Adapter_v19.stl
# (https://www.thingiverse.com/thing:6347516): plus-shaped pegs with a cross
# hole, 2.8 mm long from the cap ceiling, at x = +-50 mm, 1.0 mm off center.
SPACE_POST_X, SPACE_POST_Y = 50.025, 1.0
POST_ARM_W, POST_ARM_L = 2.7, 5.7      # outer plus
POST_HOLE_W, POST_HOLE_L = 1.15, 4.15  # inner cross (before clearance)
POST_LEN, POST_HOLE_DEPTH = 2.8, 2.05
STEM_R = 2.75
CROSS_L, CROSS_W = 4.1, 1.3  # measured from repo stem
CROSS_DEPTH = 3.3

JOBS = [
    # (output name, source 1U file, width in U, stab stems?)
    ("K3_CapsLock_1.75U_Normal", "MX_Stem_MX_Size_Normal.stl", 1.75, False),
    ("K3_Enter_2.25U_Normal", "MX_Stem_MX_Size_Normal.stl", 2.25, False),
    ("K3_Enter_2.25U_Normal_STAB", "MX_Stem_MX_Size_Normal.stl", 2.25, True),
    ("K3_LShift_2.25U_Normal_Tilted", "MX_Stem_MX_Size_Normal_Tilted.stl", 2.25, False),
    ("K3_LShift_2.25U_Normal_Tilted_STAB", "MX_Stem_MX_Size_Normal_Tilted.stl", 2.25, True),
    ("K3_RShift_1.75U_Normal_Tilted", "MX_Stem_MX_Size_Normal_Tilted.stl", 1.75, False),
    ("K3_Backspace_2U_Normal_Tilted", "MX_Stem_MX_Size_Normal_Tilted.stl", 2.0, False),
    ("K3_Space_6.25U_Normal_StabPosts", "MX_Stem_MX_Size_Normal.stl", 6.25, "space"),
]

TILTED_HEIGHT = 9.34  # Normal/Saddle Tilted: stem bottom to highest point
HIGH_JOBS = [
    # (output name, source 1U file): flat caps raised to the tilted caps' height
    ("K3_Normal_High_1U", "MX_Stem_MX_Size_Normal.stl"),
    ("K3_Saddle_OneSide_High_1U", "MX_Stem_MX_Size_Thumb.stl"),  # cut on front only
]


def boundary_edges(m):
    idx = trimesh.grouping.group_rows(m.edges_sorted, require_count=1)
    return m.edges[idx]  # oriented as in face winding


def to_mf(m):
    return mf.Manifold(mf.Mesh(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32)))


def from_mf(m):
    o = m.to_mesh()
    return trimesh.Trimesh(o.vert_properties[:, :3], o.tri_verts)


def cyl(r, z0, z1, x=0.0):
    return mf.Manifold.cylinder(z1 - z0, r, r, 128).translate([x, 0, z0])


def stretch(mesh, axis, c, extra):
    """Cut at plane <axis> = c, move the upper/right part by `extra`, and
    close the gap with straight walls (extrudes the section at the cut)."""
    n = np.zeros(3); n[axis] = 1.0
    o = np.zeros(3); o[axis] = c
    lo = trimesh.intersections.slice_mesh_plane(mesh, -n, o, cap=False)
    hi = trimesh.intersections.slice_mesh_plane(mesh, n, o, cap=False)
    hi.apply_translation(n * extra)
    verts = [lo.vertices, hi.vertices]
    faces = [lo.faces, hi.faces + len(lo.vertices)]
    off = len(lo.vertices) + len(hi.vertices)
    e = boundary_edges(lo)
    v = lo.vertices
    on = np.all(np.abs(v[e][:, :, axis] - c) < 1e-5, axis=1)
    for u, w in e[on]:
        pu, pw = v[u], v[w]
        verts.append(np.array([pu, pw, pu + n * extra, pw + n * extra]))
        faces.append(np.array([[1, 0, 2], [1, 2, 3]]) + off)
        off += 4
    out = trimesh.Trimesh(np.vstack(verts), np.vstack(faces), process=False)
    out.merge_vertices(digits_vertex=5)
    out.remove_unreferenced_vertices()
    out.update_faces(out.nondegenerate_faces())
    trimesh.repair.fix_normals(out)
    return out


def stretch_center(mesh, extra):
    """Cut near x=0 (deepest line of the dish) and pull the halves apart.
    Tiny offset: booleans leave vertices exactly on x=0."""
    m = mesh.copy()
    m.apply_translation([-extra / 2, 0, 0])
    return stretch(m, 0, 0.0137 - extra / 2, extra)


def raise_top(base, extra, cut=2.2):
    """Make a cap taller: cut the side walls (and stem tube) at `cut` mm above
    the stem bottom, between the bottom rim and the ceiling, and move
    everything above up by `extra`. Rim and stem bottom stay put."""
    zmin = base.bounds[0, 2]
    return stretch(base, 2, zmin + cut, extra)


def widen(base, width):
    """Remove the stem, stretch the shell from the center, put the original
    stem (and its cross hole) back unchanged."""
    zmin = base.bounds[0, 2]
    hits, _, _ = base.ray.intersects_location([[6, 0, zmin - 5]], [[0, 0, 1]], multiple_hits=True)
    ceil = min(z for z in hits[:, 2] if z > zmin + 0.5)   # interior ceiling
    A = to_mf(base)
    shell = (A - cyl(2.9, zmin - 1, ceil)) + cyl(2.9, ceil - 0.01, ceil + 0.4)
    stem = A ^ cyl(2.9, zmin - 1, ceil + 0.4)              # stem + a bit of ceiling
    void = cyl(2.3, zmin - 1, ceil + 0.6) - A               # cross hole (+ air below)
    shell = stretch_center(from_mf(shell), width - base.extents[0])
    return from_mf((to_mf(shell) + stem) - void)


def add_stab_stems(mesh):
    zmin = mesh.bounds[0, 2]
    # interior ceiling above each stab position
    starts = [[x, 0, zmin - 5] for x in (-STAB_OFFSET, STAB_OFFSET)]
    hits, ri, _ = mesh.ray.intersects_location(starts, [[0, 0, 1]] * 2, multiple_hits=True)
    ceil = []
    for i in range(2):
        zs = sorted(hits[ri == i][:, 2])
        zs = [z for z in zs if z > zmin + 0.5]
        ceil.append(zs[0])
    top = max(ceil) + 0.6
    m = mf.Manifold(mf.Mesh(np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.uint32)))
    for x in (-STAB_OFFSET, STAB_OFFSET):
        tube = mf.Manifold.cylinder(top - zmin, STEM_R, STEM_R, 96).translate([x, 0, zmin])
        bar1 = mf.Manifold.cube([CROSS_L, CROSS_W, CROSS_DEPTH + 1], True)
        bar2 = mf.Manifold.cube([CROSS_W, CROSS_L, CROSS_DEPTH + 1], True)
        cross = (bar1 + bar2).translate([x, 0, zmin + (CROSS_DEPTH + 1) / 2 - 1])
        m = m + (tube - cross)
    o = m.to_mesh()
    return trimesh.Trimesh(o.vert_properties[:, :3], o.tri_verts)


def plus(w, l, z0, z1, x=0.0, y=0.0):
    a = mf.Manifold.cube([l, w, z1 - z0], True)
    b = mf.Manifold.cube([w, l, z1 - z0], True)
    return (a + b).translate([x, y, (z0 + z1) / 2])


def ceiling_at(mesh, x, y):
    zmin = mesh.bounds[0, 2]
    hits, _, _ = mesh.ray.intersects_location([[x, y, zmin - 5]], [[0, 0, 1]], multiple_hits=True)
    return min(z for z in hits[:, 2] if z > zmin + 0.5)


def widen_stem_cross(mesh, extra=CLEARANCE):
    """Grow the main stem's cross hole by `extra` (offset of its own outline)."""
    from shapely.geometry import Polygon
    from shapely.geometry.polygon import orient
    zmin = mesh.bounds[0, 2]
    sec = mesh.section(plane_origin=[0, 0, zmin + 0.6], plane_normal=[0, 0, 1])
    loop = min(sec.discrete, key=lambda e: np.ptp(e[:, 0]) + abs(e[:, 0].mean()) + abs(e[:, 1].mean()))
    poly = orient(Polygon(loop[:, :2]).buffer(extra / 2, join_style=2), 1.0)  # CCW = solid
    roof = ceiling_at(mesh, 0.0, 0.0)  # top of the cross hole
    cs = mf.CrossSection([np.asarray(poly.exterior.coords[:-1], np.float64)])
    cut = cs.extrude(roof - zmin + 1).translate([0, 0, zmin - 1])
    return from_mf(to_mf(mesh) - cut)


def add_space_posts(mesh):
    """Integrate the spacebar adapter's posts into the cap."""
    m = to_mf(mesh)
    for x in (-SPACE_POST_X, SPACE_POST_X):
        c = ceiling_at(mesh, x, SPACE_POST_Y)
        tip = c - POST_LEN
        post = plus(POST_ARM_W, POST_ARM_L, tip, c + 0.3, x, SPACE_POST_Y)
        hole = plus(POST_HOLE_W + CLEARANCE, POST_HOLE_L + CLEARANCE,
                    tip - 1, tip + POST_HOLE_DEPTH, x, SPACE_POST_Y)
        m = m + (post - hole)
    return from_mf(m)


def main(src, dst):
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for name, f, u, stab in JOBS:
        base = trimesh.load(src / f)
        width = u * UNIT
        m = widen(base, width)
        if stab == "space":
            m = widen_stem_cross(add_space_posts(m))
        elif stab:
            m = add_stab_stems(m)
        ok = m.is_watertight and m.is_winding_consistent and m.volume > 0
        m.export(dst / f"{name}.stl")
        print(f"{name}: {np.round(m.extents, 2).tolist()} watertight={m.is_watertight} "
              f"winding={m.is_winding_consistent} vol={m.volume:.1f} {'OK' if ok else 'CHECK'}")
    for name, f in HIGH_JOBS:
        base = trimesh.load(src / f)
        m = raise_top(base, TILTED_HEIGHT - base.extents[2])
        ok = m.is_watertight and m.is_winding_consistent and m.volume > 0
        m.export(dst / f"{name}.stl")
        print(f"{name}: {np.round(m.extents, 2).tolist()} watertight={m.is_watertight} "
              f"winding={m.is_winding_consistent} vol={m.volume:.1f} {'OK' if ok else 'CHECK'}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
