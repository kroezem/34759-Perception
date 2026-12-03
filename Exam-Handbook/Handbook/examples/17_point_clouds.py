"""Point-cloud files on exam day: load, inspect, cluster, fit planes, register.

Run with no arguments for a synthetic self-test. With files (from the Handbook/ folder):

  python examples/17_point_clouds.py info   cloud.ply
  python examples/17_point_clouds.py dbscan cloud.pcd --eps 0.05 --min-samples 10
  python examples/17_point_clouds.py kmeans cloud.xyz --k 4 [--features xyz|xyzrgb|normals|xyzn]
  python examples/17_point_clouds.py plane  cloud.ply --dist 0.01
  python examples/17_point_clouds.py normal cloud.ply --index 123 --knn 30
  python examples/17_point_clouds.py register source.pcd target.pcd --voxel 0.05 [--icp plane|point]
  python examples/17_point_clouds.py evaluate source.pcd target.pcd --threshold 0.02

Supported inputs: .ply/.pcd (Open3D, or a NumPy fallback for ASCII files), .xyz/.txt/.csv
(whitespace or comma, columns x y z [r g b]), .npy (N x 3 or N x 6).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

try:
    import open3d as o3d
except ImportError:  # The NumPy paths below still work without Open3D.
    o3d = None


# ---------------------------------------------------------------- loading
def _ascii_ply(path):
    lines = Path(path).read_text(errors="replace").splitlines()
    if not lines or lines[0].strip() != "ply":
        raise ValueError("not a PLY file")
    if "ascii" not in lines[1]:
        raise ValueError("binary PLY needs Open3D (installed in the exam .venv)")
    n, props, i = 0, [], 2
    in_vertex = False
    while lines[i].strip() != "end_header":
        parts = lines[i].split()
        if parts[0] == "element":
            in_vertex = parts[1] == "vertex"
            if in_vertex:
                n = int(parts[2])
        elif parts[0] == "property" and in_vertex:
            props.append(parts[-1])
        i += 1
    data = np.loadtxt(lines[i + 1:i + 1 + n], ndmin=2)
    xyz = data[:, [props.index(c) for c in "xyz"]]
    rgb = None
    if all(c in props for c in ("red", "green", "blue")):
        rgb = data[:, [props.index(c) for c in ("red", "green", "blue")]]
        rgb = rgb / 255.0 if rgb.max() > 1 else rgb
    return xyz, rgb


def _ascii_pcd(path):
    lines = Path(path).read_text(errors="replace").splitlines()
    fields, start = [], 0
    for i, line in enumerate(lines):
        if line.startswith("FIELDS"):
            fields = line.split()[1:]
        if line.startswith("DATA"):
            if "ascii" not in line:
                raise ValueError("binary PCD needs Open3D (installed in the exam .venv)")
            start = i + 1
            break
    data = np.loadtxt(lines[start:], ndmin=2)
    return data[:, [fields.index(c) for c in "xyz"]], None


def load_points(path):
    """Return (xyz Nx3 float array, rgb Nx3 in [0,1] or None)."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext in (".ply", ".pcd") and o3d is not None:
        pc = o3d.io.read_point_cloud(str(path))
        xyz = np.asarray(pc.points)
        if len(xyz) == 0:
            raise ValueError(f"Open3D read 0 points from {path}; check the path/format")
        return xyz, (np.asarray(pc.colors) if pc.has_colors() else None)
    if ext == ".ply":
        return _ascii_ply(path)
    if ext == ".pcd":
        return _ascii_pcd(path)
    if ext == ".npy":
        data = np.load(path)
    else:  # .xyz .txt .csv .asc ...
        text = path.read_text(errors="replace")
        data = np.loadtxt(text.replace(",", " ").splitlines(), ndmin=2)
    xyz = data[:, :3].astype(float)
    rgb = data[:, 3:6].astype(float) if data.shape[1] >= 6 else None
    if rgb is not None and rgb.max() > 1:
        rgb = rgb / 255.0
    return xyz, rgb


def to_o3d(xyz, rgb=None):
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
    if rgb is not None:
        pc.colors = o3d.utility.Vector3dVector(rgb)
    return pc


# ---------------------------------------------------------------- geometry
def pca_normal(neigh):
    """Normal = eigenvector of the SMALLEST covariance eigenvalue. Returns normal, eigenvalues
    sorted descending (l1>=l2>=l3) and the shape features from the Week 8 slides."""
    c = neigh - neigh.mean(0)
    w, v = np.linalg.eigh(c.T @ c / len(neigh))  # ascending
    l3, l2, l1 = w
    feats = {"linearity": (l1 - l2) / l1, "planarity": (l2 - l3) / l1,
             "scattering": l3 / l1, "curvature": l3 / w.sum()}
    return v[:, 0], w[::-1], feats


def knn_normals(xyz, k=30):
    from scipy.spatial import cKDTree
    _, idx = cKDTree(xyz).query(xyz, k=min(k, len(xyz)))
    return np.array([pca_normal(xyz[i])[0] for i in idx])


def plane_ransac(xyz, dist, trials=1000, seed=0):
    """Plane a*x+b*y+c*z+d=0 with unit normal; returns (model, inlier mask)."""
    rng = np.random.default_rng(seed)
    best, best_mask = None, np.zeros(len(xyz), bool)
    for _ in range(trials):
        p = xyz[rng.choice(len(xyz), 3, replace=False)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        if np.linalg.norm(n) < 1e-12:
            continue  # collinear sample
        n /= np.linalg.norm(n)
        mask = np.abs(xyz @ n - n @ p[0]) < dist
        if mask.sum() > best_mask.sum():
            best, best_mask = np.r_[n, -n @ p[0]], mask
    # Refit on inliers (total least squares) for the final model.
    q = xyz[best_mask]
    n = pca_normal(q)[0]
    return np.r_[n, -n @ q.mean(0)], best_mask


def kabsch(src, dst):
    """T (4x4) minimising sum ||R src_i + t - dst_i||^2 for PAIRED rows (correct form:
    H = sum (p-cp)(q-cq)^T = U S V^T  ->  R = V U^T, fix det=-1)."""
    a, b = src.mean(0), dst.mean(0)
    u, _, vt = np.linalg.svd((src - a).T @ (dst - b))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1, 1, d]) @ u.T
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = r, b - r @ a
    return T


# ---------------------------------------------------------------- Open3D registration
def preprocess(pc, voxel):
    """Exactly the Week 5 instructor recipe: normals at 2*voxel, FPFH at 5*voxel."""
    down = pc.voxel_down_sample(voxel)
    down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=2 * voxel, max_nn=30))
    fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        down, o3d.geometry.KDTreeSearchParamHybrid(radius=5 * voxel, max_nn=100))
    return down, fpfh


def register(src, dst, voxel, icp="plane", seed=0):
    reg = o3d.pipelines.registration
    o3d.utility.random.seed(seed)
    s, sf = preprocess(src, voxel)
    t, tf = preprocess(dst, voxel)
    thr = 1.5 * voxel
    glob = reg.registration_ransac_based_on_feature_matching(
        s, t, sf, tf, True, thr, reg.TransformationEstimationPointToPoint(False), 3,
        [reg.CorrespondenceCheckerBasedOnEdgeLength(0.9), reg.CorrespondenceCheckerBasedOnDistance(thr)],
        reg.RANSACConvergenceCriteria(100000, 0.999))
    est = reg.TransformationEstimationPointToPlane() if icp == "plane" else reg.TransformationEstimationPointToPoint()
    loc = reg.registration_icp(s, t, thr, glob.transformation, est)  # start from global result
    return glob, loc


# ---------------------------------------------------------------- CLI
def _features(xyz, rgb, kind, k=30):
    if kind == "xyz":
        return xyz
    if kind == "xyzrgb":
        if rgb is None:
            raise SystemExit("file has no colors")
        return np.hstack([xyz, rgb])
    n = knn_normals(xyz, k)
    return n if kind == "normals" else np.hstack([xyz, n])


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("info"); p.add_argument("file")
    p = sub.add_parser("dbscan"); p.add_argument("file"); p.add_argument("--eps", type=float, required=True)
    p.add_argument("--min-samples", type=int, default=10)
    p = sub.add_parser("kmeans"); p.add_argument("file"); p.add_argument("--k", type=int, required=True)
    p.add_argument("--features", default="xyz", choices=["xyz", "xyzrgb", "normals", "xyzn"]); p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("plane"); p.add_argument("file"); p.add_argument("--dist", type=float, required=True)
    p = sub.add_parser("normal"); p.add_argument("file"); p.add_argument("--index", type=int, required=True)
    p.add_argument("--knn", type=int, default=30)
    p = sub.add_parser("register"); p.add_argument("source"); p.add_argument("target")
    p.add_argument("--voxel", type=float, default=0.05); p.add_argument("--icp", default="plane", choices=["plane", "point"])
    p = sub.add_parser("evaluate"); p.add_argument("source"); p.add_argument("target")
    p.add_argument("--threshold", type=float, required=True)
    a = ap.parse_args(argv)

    if a.cmd == "info":
        xyz, rgb = load_points(a.file)
        print(f"{len(xyz)} points, colors: {rgb is not None}")
        print("min", xyz.min(0), "\nmax", xyz.max(0), "\ncentroid", xyz.mean(0))
        print("eigenvalues of covariance (desc):", np.linalg.eigvalsh(np.cov(xyz.T))[::-1])
    elif a.cmd == "dbscan":
        from sklearn.cluster import DBSCAN
        xyz, _ = load_points(a.file)
        lab = DBSCAN(eps=a.eps, min_samples=a.min_samples).fit_predict(xyz)
        ids, counts = np.unique(lab[lab >= 0], return_counts=True)
        print(f"clusters (excluding noise): {len(ids)}, noise points (-1): {(lab < 0).sum()}")
        print("sizes, largest first:", sorted(counts.tolist(), reverse=True)[:20])
    elif a.cmd == "kmeans":
        from sklearn.cluster import KMeans
        xyz, rgb = load_points(a.file)
        X = _features(xyz, rgb, a.features)
        km = KMeans(n_clusters=a.k, n_init=10, random_state=a.seed).fit(X)
        print("inertia", km.inertia_, "sizes", np.bincount(km.labels_).tolist())
        print("centers\n", km.cluster_centers_)
    elif a.cmd == "plane":
        xyz, _ = load_points(a.file)
        model, mask = plane_ransac(xyz, a.dist)
        print("plane [a b c d] (unit normal):", model.round(5), "inliers", mask.sum(), "of", len(xyz))
    elif a.cmd == "normal":
        from scipy.spatial import cKDTree
        xyz, _ = load_points(a.file)
        _, idx = cKDTree(xyz).query(xyz[a.index], k=a.knn)
        n, lam, feats = pca_normal(xyz[idx])
        print("normal (sign ambiguous)", n.round(5), "eigenvalues desc", lam, feats)
    elif a.cmd in ("register", "evaluate"):
        if o3d is None:
            raise SystemExit("needs Open3D: install it in the exam .venv")
        src, dst = (to_o3d(*load_points(f)) for f in (a.source, a.target))
        if a.cmd == "evaluate":
            ev = o3d.pipelines.registration.evaluate_registration(src, dst, a.threshold, np.eye(4))
            print(f"fitness {ev.fitness:.4f}  inlier_rmse {ev.inlier_rmse:.5f}")
        else:
            g, l = register(src, dst, a.voxel, a.icp)
            print(f"global RANSAC: fitness {g.fitness:.4f} rmse {g.inlier_rmse:.5f}\n{g.transformation.round(4)}")
            print(f"ICP ({a.icp}): fitness {l.fitness:.4f} rmse {l.inlier_rmse:.5f}\n{l.transformation.round(4)}")


def selftest():
    rng = np.random.default_rng(0)
    # Plane z=0.5 plus an off-plane blob.
    plane = np.c_[rng.uniform(-1, 1, (400, 2)), 0.5 + rng.normal(0, .002, 400)]
    blob = rng.normal([0, 0, 1.2], .05, (100, 3))
    xyz = np.vstack([plane, blob])
    model, mask = plane_ransac(xyz, 0.01)
    assert abs(abs(model[2]) - 1) < 1e-3 and mask.sum() >= 395
    print("Plane RANSAC normal", model[:3].round(3), "inliers", mask.sum())
    n, lam, f = pca_normal(plane[:50])
    assert abs(abs(n[2]) - 1) < 1e-2 and f["planarity"] > .5
    print("PCA normal", n.round(3), "planarity", round(f["planarity"], 3))
    # ASCII PLY round trip through the NumPy fallback.
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        ply = Path(d) / "t.ply"
        ply.write_text("ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\n"
                       "property float z\nend_header\n0 0 0\n1 0 0\n0 1 0\n")
        assert _ascii_ply(ply)[0].shape == (3, 3)
        assert load_points(ply)[0].shape == (3, 3)
    print("PLY loading OK (open3d available: %s)" % (o3d is not None))
    # Kabsch recovers a known rigid motion.
    ang = .4
    R = np.array([[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1]])
    dst = xyz @ R.T + [0.3, -0.2, 0.1]
    T = kabsch(xyz, dst)
    assert np.allclose(T[:3, :3], R, atol=1e-6)
    print("Kabsch recovered rotation angle", round(np.degrees(np.arccos(T[0, 0])), 3), "deg")
    if o3d is not None:
        src = to_o3d(xyz)
        g, l = register(src, to_o3d(dst), voxel=0.05)
        err = np.abs(l.transformation[:3, :3] - R).max()
        print(f"Open3D FPFH+RANSAC+ICP fitness {l.fitness:.3f}, max rotation error {err:.4f}")
        assert err < 0.05


if __name__ == "__main__":
    main(sys.argv[1:]) if len(sys.argv) > 1 else selftest()
