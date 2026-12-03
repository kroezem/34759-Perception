"""Exam calculators for hand-computation questions. No arguments = self-test that reproduces the
numbers printed on the lecture slides. Matrices/lists are Python literals, e.g. "[[1,1],[0,1]]".

From the Handbook/ folder:
  python examples/18_calculators.py ransac --p 0.99 --w 0.5 --s 4            # trials N
  python examples/18_calculators.py ransac-w --p 0.99 --s 4 --n 72           # inlier ratio needed
  python examples/18_calculators.py depth --f 720 --B 0.12 --d 18 [--raw16]   # Z = fB/d
  python examples/18_calculators.py fuse --mu 10 --var 8 --z 13 --r 2        # Gaussian x Gaussian
  python examples/18_calculators.py predict --mu 8 --var 4 --u 10 --q 6      # add displacement
  python examples/18_calculators.py kf1d --mu 0 --var 10000 --z "[5,6,7,9,10]" --u "[1,1,2,1,1]" --R 4 --Q 2
  python examples/18_calculators.py kf --x "[[0],[0]]" --P "[[1000,0],[0,1000]]" --F "[[1,1],[0,1]]" \
        --H "[[1,0]]" --R "[[1]]" --z "[1,2.1,None,2.9]" [--Q ...] [--u ...] [--order update-first]   # None = missed detection
  python examples/18_calculators.py hist --prior "[.2,.2,.2,.2,.2]" --like "[.2,.6,.6,.2,.2]"
  python examples/18_calculators.py hist-move --p "[0,1,0,0,0]" --shift 2 --kernel "[.1,.8,.1]"
  python examples/18_calculators.py wls --A "[[1,0],[-1,1]]" --b "[-3,5]" [--w "[1,1]"]
  python examples/18_calculators.py iou --a "[0,0,10,10]" --b "[5,5,15,15]"   # (x1,y1,x2,y2)
  python examples/18_calculators.py nms --boxes "[[0,0,10,10],[1,1,11,11]]" --scores "[.9,.8]" --thr .5
  python examples/18_calculators.py project --K "[[800,0,320],[0,800,240],[0,0,1]]" --X "[0.5,0.1,4]" [--R ...] [--t ...]
  python examples/18_calculators.py epiline --F "[[...]]" --x "[u,v]" [--convention hz|slides]
  python examples/18_calculators.py silhouette --a 1.2 --b 3.0
  python examples/18_calculators.py dof
"""
import argparse
import ast
import math
import sys

import numpy as np


def J(s):
    return np.array(ast.literal_eval(s), dtype=float)


# --------------------------------------------------------------------------- formulas
def ransac_trials(p, w, s):
    """N = log(1-p) / log(1 - w^s), rounded up."""
    if w >= 1:
        return 1
    if w <= 0:
        return math.inf
    return math.ceil(math.log(1 - p) / math.log(1 - w ** s))


def fuse(mu, var, z, r):
    """Product of Gaussians (prior mu,var; measurement z,r). Slides: mu'=(r*mu+var*z)/(var+r)."""
    return (r * mu + var * z) / (var + r), var * r / (var + r)


def kf_step(x, P, F, H, R, z, Q=None, u=None):
    """One PREDICT then UPDATE step (returns predicted and corrected)."""
    Q = np.zeros_like(P) if Q is None else Q
    u = np.zeros_like(x) if u is None else u
    xp, Pp = F @ x + u, F @ P @ F.T + Q
    if z is None:
        return (xp, Pp), (xp, Pp)
    y = z - H @ xp
    S = H @ Pp @ H.T + R
    K = Pp @ H.T @ np.linalg.inv(S)
    xc = xp + K @ y
    Pc = (np.eye(len(P)) - K @ H) @ Pp
    return (xp, Pp), (xc, Pc)


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def nms(boxes, scores, thr):
    order, keep = list(np.argsort(scores)[::-1]), []
    while order:
        i = order.pop(0)
        keep.append(int(i))
        order = [j for j in order if iou(boxes[i], boxes[j]) <= thr]
    return keep


def wls(A, b, w=None):
    """x = (A^T W A)^-1 A^T W b. W diagonal = weights (1/variance)."""
    W = np.diag(np.ones(len(b)) if w is None else w)
    return np.linalg.solve(A.T @ W @ A, A.T @ W @ b)


DOF = """Entity                         DoF   Min. correspondences   Notes
Projection matrix P (3x4)      11    6 (3D-2D) points       12 entries - scale; 2 eqs/point (DLT)
Homography H (3x3)             8     4 point pairs          9 entries - scale; 2 eqs/pair
Fundamental F (3x3)            7     8 (linear 8-point)     9 - scale - det(F)=0 (rank 2); 7-point exists
Essential E (3x3)              5     5 (5-point algorithm)  3 rotation + 3 translation - scale
Rigid 3D pose (R,t) SE(3)      6     3 non-collinear 3D-3D  RANSAC sample size for point-cloud alignment
PnP pose                       6     3 (P3P, up to 4 sols)  +1 point to disambiguate; EPnP n>=4
Intrinsics K                   5     -                      fx, fy, cx, cy, skew
Line in 2D                     2     2 points               Hough (rho, theta)
Circle in 2D                   3     3 points               Hough accumulator is 3D (a, b, r)
Plane in 3D                    3     3 points
Rotation                       3     -                      matrix 9 numbers, quaternion 4 (unit), axis-angle 3"""


# --------------------------------------------------------------------------- CLI
def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ransac"); [p.add_argument(f"--{k}", type=float, required=True) for k in "pws"]
    p = sub.add_parser("ransac-w"); [p.add_argument(f"--{k}", type=float, required=True) for k in "psn"]
    p = sub.add_parser("depth"); [p.add_argument(f"--{k}", type=float, required=True) for k in "fBd"]
    p.add_argument("--raw16", action="store_true", help="d is a raw StereoBM/SGBM value (divide by 16)")
    p = sub.add_parser("fuse"); [p.add_argument(f"--{k}", type=float, required=True) for k in ("mu", "var", "z", "r")]
    p = sub.add_parser("predict"); [p.add_argument(f"--{k}", type=float, required=True) for k in ("mu", "var", "u", "q")]
    p = sub.add_parser("kf1d")
    for k in ("mu", "var", "R", "Q"):
        p.add_argument(f"--{k}", type=float, required=True)
    p.add_argument("--z", required=True); p.add_argument("--u", required=True)
    p = sub.add_parser("kf")
    for k in ("x", "P", "F", "H", "R", "z"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--Q"); p.add_argument("--u")
    p.add_argument("--order", default="predict-first", choices=["predict-first", "update-first"])
    p = sub.add_parser("hist"); p.add_argument("--prior", required=True); p.add_argument("--like", required=True)
    p = sub.add_parser("hist-move"); p.add_argument("--p", required=True); p.add_argument("--shift", type=int, required=True)
    p.add_argument("--kernel", default="[1]", help="probabilities for [shift-1, shift, shift+1] (odd length, centred)")
    p.add_argument("--walls", action="store_true", help="non-cyclic world (mass piles at the ends)")
    p = sub.add_parser("wls"); p.add_argument("--A", required=True); p.add_argument("--b", required=True); p.add_argument("--w")
    p = sub.add_parser("iou"); p.add_argument("--a", required=True); p.add_argument("--b", required=True)
    p = sub.add_parser("nms"); p.add_argument("--boxes", required=True); p.add_argument("--scores", required=True)
    p.add_argument("--thr", type=float, default=0.5)
    p = sub.add_parser("project"); p.add_argument("--K", required=True); p.add_argument("--X", required=True)
    p.add_argument("--R"); p.add_argument("--t")
    p = sub.add_parser("epiline"); p.add_argument("--F", required=True); p.add_argument("--x", required=True)
    p.add_argument("--convention", default="hz", choices=["hz", "slides"])
    p = sub.add_parser("silhouette"); p.add_argument("--a", type=float, required=True); p.add_argument("--b", type=float, required=True)
    sub.add_parser("dof")
    a = ap.parse_args(argv)

    if a.cmd == "ransac":
        print(f"N = ceil(log(1-{a.p})/log(1-{a.w}^{a.s:g})) = {ransac_trials(a.p, a.w, int(a.s))}")
    elif a.cmd == "ransac-w":
        w = (1 - (1 - a.p) ** (1 / a.n)) ** (1 / a.s)
        print(f"With N={a.n:g} trials the inlier ratio must be at least w = {w:.4f}")
    elif a.cmd == "depth":
        d = a.d / 16 if a.raw16 else a.d
        print(f"d = {d:g} px -> Z = f*B/d = {a.f}*{a.B}/{d:g} = {a.f * a.B / d:.6g} (units of B)")
        print(f"1 px disparity error -> dZ ~ fB/d^2 = {a.f * a.B / d ** 2:.4g}")
    elif a.cmd == "fuse":
        m, v = fuse(a.mu, a.var, a.z, a.r)
        print(f"posterior mean {m:.6g}, variance {v:.6g} (std {math.sqrt(v):.4g}); gain K = {a.var / (a.var + a.r):.4g}")
    elif a.cmd == "predict":
        print(f"predicted mean {a.mu + a.u:g}, variance {a.var + a.q:g}")
    elif a.cmd == "kf1d":
        mu, var = a.mu, a.var
        for i, (z, u) in enumerate(zip(ast.literal_eval(a.z), ast.literal_eval(a.u))):
            mu, var = fuse(mu, var, z, a.R)
            print(f"t{i}: update z={z:<6g} -> mean {mu:.4f} var {var:.4f}", end=" | ")
            mu, var = mu + u, var + a.Q
            print(f"predict u={u:<4g} -> mean {mu:.4f} var {var:.4f}")
    elif a.cmd == "kf":
        x, P, F, H, R = J(a.x), J(a.P), J(a.F), J(a.H), J(a.R)
        Q = J(a.Q) if a.Q else None
        u = J(a.u) if a.u else None
        zs = ast.literal_eval(a.z)
        np.set_printoptions(precision=4, suppress=True)
        for i, z in enumerate(zs):
            zv = None if z is None else np.array(z, float).reshape(-1, 1)
            if a.order == "update-first":  # instructor Week 7 notebook order: update, then predict
                if zv is not None:
                    _, (x, P) = kf_step(x, P, np.eye(len(P)), H, R, zv)
                print(f"t{i} after update z={z}: x={x.ravel()}\nP=\n{P}")
                (x, P), _ = kf_step(x, P, F, H, R, None, Q, u)
                print(f"   after predict: x={x.ravel()}")
            else:
                (xp, Pp), (x, P) = kf_step(x, P, F, H, R, zv, Q, u)
                print(f"t{i} predicted x={xp.ravel()}  corrected x={x.ravel()}\nP=\n{P}")
    elif a.cmd == "hist":
        q = J(a.prior) * J(a.like)
        print(f"unnormalised {q}, sum (evidence p(z)) = {q.sum():.6g}\nposterior {q / q.sum()}")
    elif a.cmd == "hist-move":
        p, k = J(a.p), J(a.kernel)
        half = len(k) // 2
        out = np.zeros_like(p)
        for j, prob in enumerate(k):
            s = a.shift + j - half
            if a.walls:
                for i, m in enumerate(p):
                    out[min(max(i + s, 0), len(p) - 1)] += prob * m
            else:
                out += prob * np.roll(p, s)
        print("predicted", out, "sum", out.sum())
    elif a.cmd == "wls":
        x = wls(J(a.A), J(a.b), J(a.w) if a.w else None)
        print("x =", np.round(x, 4))
    elif a.cmd == "iou":
        print(f"IoU = {iou(J(a.a), J(a.b)):.4f}")
    elif a.cmd == "nms":
        print("kept indices (highest score first):", nms(J(a.boxes), J(a.scores), a.thr))
    elif a.cmd == "project":
        K, X = J(a.K), J(a.X)
        R = J(a.R) if a.R else np.eye(3)
        t = J(a.t) if a.t else np.zeros(3)
        Xc = R @ X + t
        uvw = K @ Xc
        print(f"camera coords {Xc}, pixel (u,v) = {uvw[:2] / uvw[2]}, depth {Xc[2]:g}")
        print(f"camera centre in world = -R^T t = {-R.T @ t}")
    elif a.cmd == "epiline":
        F, x = J(a.F), np.r_[J(a.x), 1.0]
        # hz (OpenCV, Hartley-Zisserman, mock exam): x2^T F x1 = 0 -> line in image 2 = F x1, line in image 1 = F^T x2
        # slides (Week 4 epipolar deck): x^T F x' = 0 -> l = F x' (line in image 1), l' = F^T x (line in image 2)
        for name, l in (("F @ x", F @ x), ("F.T @ x", F.T @ x)):
            l = l / np.hypot(l[0], l[1])
            print(f"{name:8s}: a,b,c = {l.round(6)}  (normalised so a^2+b^2=1)")
        print("hz/OpenCV: x in image 1 -> its line in image 2 is F @ x." if a.convention == "hz"
              else "slides: x' in image 2 -> its line in image 1 is F @ x'; x in image 1 -> line in image 2 is F.T @ x.")
    elif a.cmd == "silhouette":
        print(f"s = (b-a)/max(a,b) = {(a.b - a.a) / max(a.a, a.b):.4f}")
    elif a.cmd == "dof":
        print(DOF)


def selftest():
    assert ransac_trials(.99, .5, 2) == 17 and ransac_trials(.99, .5, 4) == 72
    print("RANSAC p=.99 w=.5: s=2 ->", ransac_trials(.99, .5, 2), " s=4 ->", ransac_trials(.99, .5, 4),
          " s=8 ->", ransac_trials(.99, .5, 8))
    # Week 7 slides: Gaussian fusion and prediction examples.
    assert fuse(10, 4, 12, 4) == (11, 2) and np.allclose(fuse(10, 8, 13, 2), (12.4, 1.6))
    print("Fusion (10,4)+(12,4) ->", fuse(10, 4, 12, 4), "; (10,8)+(13,2) ->", tuple(round(v, 3) for v in fuse(10, 8, 13, 2)),
          "; predict (8,4)+(10,6) -> (18, 10)")
    # Week 7 histogram slide: P(red|red)=0.6, P(red|green)=0.2, world g r r g g, uniform prior.
    q = np.full(5, .2) * np.array([.2, .6, .6, .2, .2])
    assert abs(q.sum() - .36) < 1e-12
    print("Histogram evidence", round(q.sum(), 4), "posterior", (q / q.sum()).round(4))
    # Week 10 slides: 1D SLAM cases 2-4.
    A = J("[[1,0,0,0],[-1,1,0,0],[0,-1,1,0],[1,0,0,-1],[0,1,0,-1],[0,0,1,-1]]")
    c2 = wls(A, J("[-3,5,3,-10,-5,-2]"))
    c3 = wls(A, J("[-3,5,3,-10,-5,-1]"))
    c4 = wls(A, J("[-3,5,3,-10,-5,-1]"), [1, 1, 1, 1, 1, 5])
    assert np.allclose(c2, [-3, 2, 5, 7]) and np.allclose(c3, [-3, 2.125, 5.5, 6.875])
    assert np.allclose(c4.round(2), [-3, 2.18, 5.71, 6.82])
    print("1D SLAM case2", c2.round(3), "case3", c3.round(3), "case4 (W=diag(1,1,1,1,1,5))", c4.round(2))
    # IoU / NMS.
    assert abs(iou([0, 0, 10, 10], [5, 5, 15, 15]) - 25 / 175) < 1e-12
    assert nms([[0, 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30]], [.9, .8, .7], .5) == [0, 2]
    print("IoU of two 10x10 boxes offset by (5,5):", round(25 / 175, 4))
    # Instructor 1D Kalman (update-then-predict, Q=0).
    x, P = J("[[0],[0]]"), np.eye(2) * 1000
    F, H, R = J("[[1,1],[0,1]]"), J("[[1,0]]"), J("[[1]]")
    for z in [1, 2.1, 2.9, 4.1, 5.0, 5.9, 7.1, 8.1]:
        _, (x, P) = kf_step(x, P, np.eye(2), H, R, np.array([[z]]))
        (x, P), _ = kf_step(x, P, F, H, R, None)
    print("Instructor 1D Kalman final prediction", x.ravel().round(4))
    assert np.allclose(x.ravel(), [9.0573, 1.0072], atol=1e-3)


if __name__ == "__main__":
    main(sys.argv[1:]) if len(sys.argv) > 1 else selftest()
