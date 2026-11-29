"""Colour a Hunyuan shape from the picture itself - runs anywhere (Mac, PC, CPU), no Paint model needed.

Hunyuan Paint needs an NVIDIA card. This is the cross-platform stand-in:
1. Find the picture's camera for the model (convert2.fit_camera, the same fit the block stage uses).
2. Faces the picture shows (facing the camera and not hidden behind other faces) take the picture's colour
   under them.
3. Hidden faces (back walls, far roof slope, undersides) copy the visible faces most like them: same height
   on the building and the same kind of surface (wall / roof slope / underside). Builders use the same
   material on opposite walls and both roof slopes, so this is usually right.

Output: a textured .glb in the same form Paint writes (one colour per face in a small texture), so
build_from_model.py reads it unchanged.
usage: python scripts/project_paint.py <shape.glb> <picture> <out.glb>
"""
import sys
import time
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert import project  # noqa: E402
from convert2 import fit_camera  # noqa: E402
from matte import matte  # noqa: E402


def visible_faces(mesh, R, fit, shape):
    """Faces the camera sees: facing it, and nearest to the camera at their pixel (a small z-buffer)."""
    h, w = shape
    view = np.array([0, 0, 1.0])  # camera looks down -Z in camera space: faces with +Z normals face it
    n_cam = mesh.face_normals @ R.T
    facing = n_cam[:, 2] > 0.05
    c = mesh.triangles_center
    uv, depth = project(c, R, fit)
    px = np.clip(np.round(uv).astype(int), 0, [w - 1, h - 1])
    # z-buffer at quarter resolution using every triangle's corners + centre (cheap, good enough)
    zb = np.full((h // 2 + 1, w // 2 + 1), -np.inf)
    pts = np.concatenate([mesh.triangles.reshape(-1, 3), c])
    puv, pd = project(pts, R, fit)
    q = np.clip(np.round(puv / 2).astype(int), 0, [zb.shape[1] - 1, zb.shape[0] - 1])
    np.maximum.at(zb, (q[:, 1], q[:, 0]), pd)
    qc = np.clip(np.round(uv / 2).astype(int), 0, [zb.shape[1] - 1, zb.shape[0] - 1])
    scale = np.linalg.norm(mesh.bounds[1] - mesh.bounds[0])
    front = depth >= zb[qc[:, 1], qc[:, 0]] - 0.02 * scale
    return facing & front, px


def main(shape, picture, out):
    t = time.time()
    mesh = trimesh.load(shape, force="mesh")
    pic = np.asarray(matte(picture, pad_ratio=1.0)).astype(np.float64)
    rgb, mask = pic[..., :3], pic[..., 3] > 127
    iou, elev, yaw, R, fit = fit_camera(mesh, mask)
    vis, px = visible_faces(mesh, R, fit, mask.shape)
    vis &= mask[px[:, 1], px[:, 0]]
    # picture colour per visible face: median of a 3x3 patch (less noise from texture detail)
    h, w = mask.shape
    cols = np.zeros((len(mesh.faces), 3))
    offs = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
    patch = np.stack([rgb[np.clip(px[:, 1] + dy, 0, h - 1), np.clip(px[:, 0] + dx, 0, w - 1)] for dx, dy in offs])
    cols[vis] = np.median(patch[:, vis], 0)
    # hidden faces: copy the most similar visible faces (height on the building + kind of surface)
    lo, hi = mesh.bounds
    y = (mesh.triangles_center[:, 1] - lo[1]) / max(hi[1] - lo[1], 1e-9)
    ny = mesh.face_normals[:, 1]
    feat = np.stack([y, ny * 1.5], 1)  # surface kind matters more than height: wall vs roof vs underside
    if vis.sum() >= 10:
        tree = cKDTree(feat[vis])
        _, nn = tree.query(feat[~vis], k=min(8, int(vis.sum())))
        nn = np.atleast_2d(nn)
        cols[~vis] = np.median(cols[vis][nn], 1)
    # bake: one texel per face
    n = len(mesh.faces)
    side = int(np.ceil(np.sqrt(n)))
    tex = np.zeros((side, side, 3), np.uint8)
    tex.reshape(-1, 3)[:n] = np.clip(cols, 0, 255).astype(np.uint8)
    i = np.arange(n)
    fuv = np.stack([(i % side + 0.5) / side, 1 - (i // side + 0.5) / side], 1)
    # unshare vertices so every face can have its own uv
    V = mesh.vertices[mesh.faces].reshape(-1, 3)
    F = np.arange(len(V)).reshape(-1, 3)
    UV = np.repeat(fuv, 3, axis=0)
    material = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(tex))
    painted = trimesh.Trimesh(V, F, visual=trimesh.visual.TextureVisuals(uv=UV, material=material), process=False)
    painted.export(out)
    print(f"projected the picture onto {vis.sum()} of {n} faces ({vis.mean():.0%} visible, camera fit "
          f"{iou:.2f}); hidden faces copied from similar visible ones; {time.time() - t:.1f}s -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
