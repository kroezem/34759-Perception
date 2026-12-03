"""Execute every ```python block in reference/cookbook.md against synthetic files.

Each `/path/to/<name>` is redirected to a generated file of that name, and the blocks run in order
in one namespace (later blocks reuse variables such as pts1/pts2). Run from Handbook/:

    python tools/check_cookbook.py
"""
import os
import re
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

root = Path(__file__).resolve().parents[1]
blocks = re.findall(r"```python\n(.*?)```", (root / "reference" / "cookbook.md").read_text(), re.S)
rng = np.random.default_rng(0)


def texture(h, w):
    t = cv2.GaussianBlur(rng.integers(0, 256, (h, w)).astype(np.uint8), (5, 5), 0)
    return cv2.normalize(t, None, 0, 255, cv2.NORM_MINMAX)


def make(d):
    d = Path(d)
    img = np.full((240, 320, 3), 255, np.uint8)
    for c in [(60, 60), (160, 80), (250, 170)]:
        cv2.circle(img, c, 25, (0, 0, 220), -1)
    cv2.rectangle(img, (40, 150), (120, 220), (30, 160, 30), -1)
    cv2.imwrite(str(d / "image.png"), img)
    obj = texture(160, 160)
    cv2.imwrite(str(d / "object.png"), obj)
    Hm = np.array([[0.9, 0.05, 40], [-0.04, 0.95, 30], [1e-4, 0, 1]])
    cv2.imwrite(str(d / "scene.png"), cv2.warpPerspective(obj, Hm, (320, 260)))
    tex = texture(240, 320)
    cv2.imwrite(str(d / "frame1.png"), tex)
    cv2.imwrite(str(d / "frame2.png"), np.roll(tex, (2, 3), axis=(0, 1)))
    cv2.imwrite(str(d / "patch.png"), tex[50:80, 100:140])
    cv2.imwrite(str(d / "left.png"), tex)
    cv2.imwrite(str(d / "right.png"), np.roll(tex, -12, axis=1))
    # Checkerboard 8x7 squares -> 7x6 inner corners, several perspective views.
    (d / "calib").mkdir()
    board = np.kron((np.indices((7, 8)).sum(0) % 2) * 255, np.ones((40, 40))).astype(np.uint8)
    board = cv2.copyMakeBorder(board, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)
    h, w = board.shape
    for i, (dx, dy) in enumerate([(0, 0), (30, -20), (-25, 15), (15, 25), (-20, -30)]):
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = src + np.float32([[dx, dy], [-dy, dx], [dx // 2, -dy], [-dx, dy // 2]]) + 30
        view = cv2.warpPerspective(board, cv2.getPerspectiveTransform(src, dst), (w + 80, h + 80),
                                   borderValue=255)
        cv2.imwrite(str(d / "calib" / f"v{i}.png"), view)
    np.savetxt(d / "data.csv", rng.normal(size=(10, 3)), delimiter=",")
    np.savetxt(d / "lr_x.txt", rng.normal(size=20))
    np.save(d / "array.npy", np.arange(6).reshape(2, 3))
    X = np.vstack([rng.normal(c, 0.3, (40, 2)) for c in ([0, 0], [3, 3], [0, 4])])
    np.savetxt(d / "clusters.txt", X)
    import open3d as o3d
    pts = np.vstack([np.c_[rng.uniform(-1, 1, (1500, 2)), np.zeros(1500)],
                     rng.normal([0.3, 0.2, 0.4], 0.1, (800, 3))])
    a = 0.2
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    for name, p in (("source.ply", pts), ("target.ply", pts @ R.T + [0.05, 0.02, 0])):
        o3d.io.write_point_cloud(str(d / name), o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p)))
    cv2.imwrite(str(d / "color.jpg"), cv2.resize(img, (640, 480)))
    cv2.imwrite(str(d / "depth.png"), np.full((480, 640), 1500, np.uint16))


with tempfile.TemporaryDirectory() as tmp:
    make(tmp)
    ns = {}
    cwd = os.getcwd()
    os.chdir(root)  # snippets use paths relative to Handbook/
    try:
        for i, code in enumerate(blocks, 1):
            code = code.replace("/path/to/", tmp + "/")
            try:
                exec(compile(code, f"cookbook block {i}", "exec"), ns)
            except Exception as e:  # report which block failed, then stop
                print(f"FAILED block {i}:\n{code[:400]}\n-> {type(e).__name__}: {e}")
                sys.exit(1)
            print(f"block {i:2d} ok")
    finally:
        os.chdir(cwd)
print(f"All {len(blocks)} cookbook blocks executed.")
