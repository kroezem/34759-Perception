"""Rigid 3D correspondence fit, nearest-neighbor ICP and RANSAC."""
import numpy as np
from scipy.spatial import cKDTree


def apply(points, t):
    # Points are rows, so transpose R for row-vector multiplication. Translation broadcasts to
    # every point.
    return points @ t[:3,:3].T + t[:3,3]


def rigid(src, dst):
    a, b = src.mean(0), dst.mean(0)
    # Kabsch estimates rotation from centered paired points. Translation is determined only
    # after rotation by matching the centroids.
    u, _, vt = np.linalg.svd((src-a).T @ (dst-b))
    r = vt.T @ u.T
    # Reject the reflected solution: flip one singular-vector direction to force det(R)=+1.
    if np.linalg.det(r) < 0:
        vt[-1] *= -1
        r = vt.T @ u.T
    T = np.eye(4)
    T[:3,:3], T[:3,3] = r, b-r@a
    return T


def ransac(src, dst, tolerance, trials=160, seed=2):
    rng = np.random.default_rng(seed)
    best = None
    # Three noncollinear pairs constrain a rigid transform; reject line-like samples before
    # fitting and count consensus in distance units.
    for _ in range(trials):
        sample = rng.choice(len(src),3,replace=False)
        if np.linalg.matrix_rank(src[sample]-src[sample[0]]) < 2:
            continue
        model = rigid(src[sample],dst[sample])
        mask = np.linalg.norm(apply(src,model)-dst,axis=1) < tolerance
        if best is None or mask.sum() > best.sum():
            best = mask
    if best is None or best.sum() < 3:
        raise ValueError("Insufficient consensus.")
    # Refit on the best inlier set to improve upon the minimal three-pair seed.
    return rigid(src[best],dst[best]),best


def icp(src,dst,init=None,max_dist=.25,iterations=40):
    T=np.eye(4) if init is None else init.copy()
    # Build the target tree once. Each ICP step updates source positions, reassigns nearest
    # neighbors, and gates implausibly distant pairs.
    tree=cKDTree(dst)
    for _ in range(iterations):
        moved=apply(src,T)
        dist,idx=tree.query(moved)
        ok=dist <= max_dist
        if ok.sum()<3:
            raise ValueError("Fewer than three in-range pairs; adjust initialization or threshold.")
        du=rigid(moved[ok],dst[idx[ok]])
        # The incremental correction acts in the current target frame: compose on the left.
        # A good initializer matters because nearest-neighbor ICP is local.
        T=du@T
        if np.linalg.norm(du-np.eye(4))<1e-8:
            break
    dist,_=tree.query(apply(src,T))
    ok=dist<=max_dist
    # Fitness is the fraction passing the distance gate; RMSE is computed only on those inliers.
    # Read both, since low error on a tiny overlap is misleading.
    return T, ok.mean(), np.sqrt(np.mean(dist[ok]**2)) if ok.any() else np.nan


if __name__=="__main__":
    rng=np.random.default_rng(42)
    a=rng.uniform(-1,1,(170,3))
    c,s=np.cos(.19),np.sin(.19)
    T=np.eye(4);T[:3,:3]=[[c,-s,0],[s,c,0],[0,0,1]];T[:3,3]=[.12,-.08,.05]
    b=apply(a,T)
    wrong=b.copy();wrong[:60]=wrong[rng.permutation(len(b))[:60]]
    init,inliers=ransac(a,wrong,.03)
    fit,fitness,rmse=icp(a,b[np.random.default_rng(3).permutation(len(b))],init)
    print(f"RANSAC inliers {inliers.sum()}; ICP fitness {fitness:.3f}; RMSE {rmse:.3g}")
    np.testing.assert_allclose(T,fit,atol=1e-8)
