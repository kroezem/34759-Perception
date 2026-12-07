"""Diagrams for the point-cloud registration page. Run: ../.venv/bin/python diagrams/registration.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = Path(__file__).resolve().parents[1] / "images" / "diagrams"
OUT.mkdir(parents=True, exist_ok=True)
SRC, TGT, GOOD, BAD, INK, MUTED = "#e8833a", "#2f6db5", "#2e9e5b", "#d23b2f", "#1d1f23", "#6b7280"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 130, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})


def rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def shape(n=40, seed=0):
    """An asymmetric 2D 'bunny-ish' curve so alignment is unique."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r = 1 + 0.35 * np.cos(2 * t) + 0.25 * np.sin(3 * t)
    pts = np.c_[r * np.cos(t) * 1.4, r * np.sin(t)]
    return pts + np.random.default_rng(seed).normal(0, 0.01, pts.shape)


def kabsch(P, Q):
    cp, cq = P.mean(0), Q.mean(0)
    H = (P - cp).T @ (Q - cq)
    U, S, Vt = np.linalg.svd(H)
    D = np.eye(len(cp)); D[-1, -1] = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ D @ U.T
    return R, cq - R @ cp


def nn(A, B):
    d = np.linalg.norm(A[:, None] - B[None], axis=2)
    j = d.argmin(1)
    return j, d[np.arange(len(A)), j]


def clean(ax, title=None):
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
    if title: ax.set_title(title, fontsize=12.5, loc="left", color=INK)


def save(fig, name):
    fig.savefig(OUT / name, facecolor="white"); plt.close(fig); print("wrote", name)


# 1. rigid transform --------------------------------------------------------------------------
def rigid():
    Q = shape()
    R, t = rot(np.deg2rad(35)), np.array([-3.2, -1.3])
    P = (Q - t) @ R  # so that Q = R P + t
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.scatter(*P.T, s=18, c=SRC, label="source points $p_i$ (model 1)")
    ax.scatter(*Q.T, s=18, c=TGT, label="target points $q_i$ (model 2)")
    for i in [0, 10, 22]:
        ax.add_patch(FancyArrowPatch(P[i], Q[i], arrowstyle="-|>", mutation_scale=12, color=MUTED, lw=1, ls="--"))
    ax.annotate("$q_i = R\\,p_i + t$\nrotate by $R$ (3×3, here 35°)\nthen shift by $t$ (3-vector)", xy=(-1.6, 1.75),
                fontsize=12.5, ha="center", color=INK)
    ax.legend(loc="lower right", frameon=False)
    clean(ax, "A rigid transform (a 'pose'): the same shape, rotated and shifted. No stretching, no mirroring.")
    save(fig, "reg_rigid_transform.png")


# 2. ICP iterations ------------------------------------------------------------------------------
def icp_iters():
    Q = shape(48)
    P = (Q @ rot(np.deg2rad(22)).T) + np.array([0.55, 0.35])
    P = P[::2] + np.random.default_rng(1).normal(0, 0.01, P[::2].shape)
    fig, axs = plt.subplots(2, 2, figsize=(12, 8.4))
    cur = P.copy()
    for k, ax in enumerate(axs.flat):
        j, d = nn(cur, Q)
        ax.scatter(*Q.T, s=14, c=TGT)
        ax.scatter(*cur.T, s=14, c=SRC)
        for a, b in zip(cur, Q[j]):
            ax.plot([a[0], b[0]], [a[1], b[1]], c=MUTED, lw=.8)
        rmse = np.sqrt((d ** 2).mean())
        clean(ax, f"iteration {k}:  RMSE of pairs = {rmse:.3f}")
        R, t = kabsch(cur, Q[j])
        cur = cur @ R.T + t
    fig.suptitle("ICP: grey lines = 'closest point' pairs used in that iteration. Pairs are wrong at first, "
                 "get better every iteration.", y=1.0, fontsize=13)
    save(fig, "reg_icp_iterations.png")


# 3. ICP local minimum --------------------------------------------------------------------------
def icp_local_min():
    Q = shape(48)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, ang, ttl in [(axs[0], 20, "start rotated 20° → ICP converges to the right answer"),
                         (axs[1], 150, "start rotated 150° → ICP converges to a WRONG answer")]:
        P0 = Q[::2] @ rot(np.deg2rad(ang)).T + np.array([0.3, 0.2])
        cur = P0.copy()
        for _ in range(60):
            j, d = nn(cur, Q); R, t = kabsch(cur, Q[j]); cur = cur @ R.T + t
        ax.scatter(*Q.T, s=14, c=TGT, label="target")
        ax.scatter(*P0.T, s=10, c=SRC, alpha=.35, label="source at start")
        ax.scatter(*cur.T, s=16, c=SRC, edgecolor="k", lw=.4, label="source after ICP")
        _, d = nn(cur, Q)
        clean(ax, ttl + f"\nfinal pair RMSE = {np.sqrt((d**2).mean()):.3f}")
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.02), ncol=3, frameon=False, fontsize=10)
    save(fig, "reg_icp_local_minimum.png")


# 4. Kabsch steps ----------------------------------------------------------------------------------
def kabsch_steps():
    rng = np.random.default_rng(3)
    P = rng.uniform(-1, 1, (6, 2)) * [1.4, 0.8]
    R, t = rot(np.deg2rad(50)), np.array([3.2, 1.2])
    Q = P @ R.T + t + rng.normal(0, .02, P.shape)
    cp, cq = P.mean(0), Q.mean(0)
    Re, te = kabsch(P, Q)
    fig, axs = plt.subplots(2, 2, figsize=(13, 9.5), sharex=True, sharey=True)
    axs = axs.flat
    lim = dict(xlim=(-2.2, 5), ylim=(-1.8, 3.2))

    def pairs(ax, A, B):
        for a, b in zip(A, B): ax.plot([a[0], b[0]], [a[1], b[1]], c=MUTED, lw=.8, ls=":")
    ax = axs[0]; ax.scatter(*P.T, c=SRC, s=40); ax.scatter(*Q.T, c=TGT, s=40); pairs(ax, P, Q)
    for i, (a, b) in enumerate(zip(P, Q)):
        ax.annotate(f"p{i+1}", a, xytext=(4, 4), textcoords="offset points", fontsize=9, color=SRC)
        ax.annotate(f"q{i+1}", b, xytext=(4, 4), textcoords="offset points", fontsize=9, color=TGT)
    clean(ax, "0. Known pairs (p_i ↔ q_i)"); ax.set(**lim)
    ax = axs[1]; ax.scatter(*P.T, c=SRC, s=40, alpha=.3); ax.scatter(*Q.T, c=TGT, s=40, alpha=.3)
    ax.scatter(*cp, marker="X", s=180, c=SRC, edgecolor="k"); ax.scatter(*cq, marker="X", s=180, c=TGT, edgecolor="k")
    ax.annotate("$c_p$ = mean of p", cp, xytext=(-10, -26), textcoords="offset points", color=SRC)
    ax.annotate("$c_q$ = mean of q", cq, xytext=(-10, 14), textcoords="offset points", color=TGT)
    clean(ax, "1. Centroids $c_p$, $c_q$ (the average point)"); ax.set(**lim)
    ax = axs[2]; Pc, Qc = P - cp, Q - cq
    ax.scatter(*Pc.T, c=SRC, s=40); ax.scatter(*Qc.T, c=TGT, s=40); pairs(ax, Pc, Qc)
    ax.axhline(0, c="#ccc", lw=.8); ax.axvline(0, c="#ccc", lw=.8)
    clean(ax, "2. Centre both: $p'=p-c_p$, $q'=q-c_q$\nnow only a rotation separates them"); ax.set(**lim)
    ax = axs[3]; Pr = Pc @ Re.T
    ax.scatter(*Qc.T, c=TGT, s=70, alpha=.5); ax.scatter(*Pr.T, c=SRC, s=22)
    ax.axhline(0, c="#ccc", lw=.8); ax.axvline(0, c="#ccc", lw=.8)
    ang = np.degrees(np.arctan2(Re[1, 0], Re[0, 0]))
    clean(ax, f"3. SVD gives R (here {ang:.1f}°): $R\\,p'$ lands on $q'$\n4. then $t = c_q - R\\,c_p$"); ax.set(**lim)
    save(fig, "reg_kabsch_steps.png")


# 5. reflection --------------------------------------------------------------------------------------
def reflection():
    P = np.array([[0, 0], [2, 0], [2, 1], [0.6, 1.6]])
    F = P * [-1, 1] + [5, 0]
    Rr = rot(np.deg2rad(160)); Pr = P @ Rr.T + [9.5, 1]
    fig, ax = plt.subplots(figsize=(11, 3.6))
    for A, c, lab in [(P, SRC, "original"), (F, BAD, "mirror image  (det R = −1)"), (Pr, GOOD, "rotated  (det R = +1)")]:
        ax.fill(*A.T, alpha=.25, c=c); ax.plot(*np.r_[A, A[:1]].T, c=c, lw=2)
        ax.scatter(*A[3], c=c, s=60, zorder=3)
        ax.text(A[:, 0].mean(), -0.75, lab, ha="center", color=c, fontsize=12)
    clean(ax, "A reflection is NOT a rotation: no amount of turning makes the red shape from the orange one. "
              "Kabsch must force det R = +1.")
    ax.set_ylim(-1.1, 2.8)
    save(fig, "reg_reflection.png")


# 6. fitness vs RMSE -----------------------------------------------------------------------------------
def fitness_rmse():
    rng = np.random.default_rng(7)
    Q = shape(60)
    thr = 0.12
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.4))
    # A: wrong alignment, a small part overlaps very well
    PA = Q @ rot(np.deg2rad(150)).T + np.array([0.6, 0.1])
    # make 5 points land almost exactly on target points
    idx = [3, 4, 5, 6, 7]
    j0, _ = nn(PA[idx], Q); PA[idx] = Q[j0] + rng.normal(0, .01, (5, 2))
    # B: correct alignment, everything a little noisy
    PB = Q + rng.normal(0, 0.045, Q.shape)
    for ax, P, name in [(axs[0], PA, "Result A"), (axs[1], PB, "Result B")]:
        j, d = nn(P, Q)
        ok = d < thr
        fit, rmse = ok.mean(), np.sqrt((d[ok] ** 2).mean())
        ax.scatter(*Q.T, s=12, c=TGT, label="target")
        ax.scatter(*P[~ok].T, s=18, facecolor="none", edgecolor=BAD, label="source point with NO target within threshold")
        ax.scatter(*P[ok].T, s=18, c=GOOD, label="source point with a target within threshold (inlier)")
        for p in P[ok][:4]:
            ax.add_patch(Circle(p, thr, fill=False, ec=GOOD, lw=.6, ls="--"))
        clean(ax, f"{name}:  fitness = {ok.sum()}/{len(P)} = {fit:.2f}     inlier RMSE = {rmse:.3f}")
        ax.legend(loc="lower center", bbox_to_anchor=(.5, -.28), frameon=False, fontsize=9.5)
    fig.suptitle(f"Same distance threshold ({thr}) for both. A has the LOWER RMSE but is obviously the wrong alignment: "
                 "its RMSE is computed on only a handful of points.", fontsize=12.5, y=1.02)
    save(fig, "reg_fitness_rmse.png")


# 7. RANSAC on correspondences ----------------------------------------------------------------------
def ransac_pairs():
    rng = np.random.default_rng(11)
    P = rng.uniform(-1, 1, (18, 2)) * [1.3, 1]
    R, t = rot(np.deg2rad(-30)), np.array([4, .6])
    Q = P @ R.T + t + rng.normal(0, .02, P.shape)
    bad = [2, 7, 11, 15]
    Q[bad] = rng.uniform([2.6, -1], [5.6, 2], (len(bad), 2))
    fig, axs = plt.subplots(1, 3, figsize=(20, 5.2), sharex=True, sharey=True, gridspec_kw={"wspace": .25})
    for ax in axs:
        ax.scatter(*P.T, c=SRC, s=26); ax.scatter(*Q.T, c=TGT, s=26)
    ax = axs[0]
    for i in range(len(P)):
        ax.plot(*np.c_[P[i], Q[i]], c=MUTED, lw=.8)
    clean(ax, "1. Matched pairs (from FPFH, or given in a CSV).\nSome are wrong; we don't know which.")
    ax = axs[1]
    s = [0, 7, 12]  # a sample that includes an outlier
    for i in range(len(P)):
        ax.plot(*np.c_[P[i], Q[i]], c="#ddd", lw=.8)
    for i in s:
        ax.plot(*np.c_[P[i], Q[i]], c=BAD if i in bad else INK, lw=2.4)
    Rs, ts = kabsch(P[s], Q[s]); res = np.linalg.norm(P @ Rs.T + ts - Q, axis=1)
    clean(ax, f"2. Random sample of 3 pairs, one is wrong\n→ its pose explains only {(res < .1).sum()}/{len(P)} pairs. Reject.")
    ax = axs[2]
    s = [0, 5, 12]
    Rs, ts = kabsch(P[s], Q[s]); res = np.linalg.norm(P @ Rs.T + ts - Q, axis=1)
    for i in range(len(P)):
        ax.plot(*np.c_[P[i], Q[i]], c=GOOD if res[i] < .1 else BAD, lw=1.4 if res[i] < .1 else 1)
    clean(ax, f"3. Good sample of 3 → explains {(res < .1).sum()}/{len(P)} pairs (green = inliers).\n"
              "Keep best; refit Kabsch on all green pairs.")
    save(fig, "reg_ransac_pairs.png")


# 8. point-to-point vs point-to-plane --------------------------------------------------------------
def p2plane():
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    x = np.linspace(-2, 2, 9); ax.plot(x, 0 * x, c=TGT, lw=3); ax.scatter(x, 0 * x, c=TGT, s=30, zorder=3)
    p, q = np.array([0.35, 0.8]), np.array([0.5, 0])
    ax.scatter(*p, c=SRC, s=80, zorder=4); ax.annotate("source point $p$", p, xytext=(8, 6), textcoords="offset points", color=SRC)
    ax.annotate("closest target $q$", q, xytext=(8, -18), textcoords="offset points", color=TGT)
    ax.add_patch(FancyArrowPatch(q, p, arrowstyle="-|>", mutation_scale=14, color=INK, lw=1.6))
    ax.text(0.47, .45, "point-to-point error\n$\\|p-q\\|$", fontsize=11, ha="left")
    ax.add_patch(FancyArrowPatch((-1.0, 0), (-1.0, 0.8), arrowstyle="-|>", mutation_scale=14, color=GOOD, lw=2))
    ax.plot([-1.0, 0.35], [0.8, 0.8], ls=":", c=GOOD)
    ax.text(-1.9, .38, "point-to-plane error\n$(p-q)\\cdot n_q$\n(only the part\nalong the normal)", color=GOOD, fontsize=11)
    ax.add_patch(FancyArrowPatch((1.6, 0), (1.6, .55), arrowstyle="-|>", mutation_scale=14, color=TGT))
    ax.text(1.66, .3, "normal $n_q$", color=TGT)
    ax.set_xlim(-2.2, 2.4); ax.set_ylim(-.4, 1.2)
    clean(ax, "Point-to-point vs point-to-plane ICP. Sliding along the surface costs nothing in point-to-plane.")
    save(fig, "reg_point_to_plane.png")


# 9. voxel downsampling ------------------------------------------------------------------------------
def voxel():
    rng = np.random.default_rng(5)
    pts = np.r_[shape(400) * 1.0 + rng.normal(0, .03, (400, 2))]
    v = 0.35
    keys = np.floor(pts / v).astype(int)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.ravel()
    down = np.array([pts[inv == k].mean(0) for k in range(len(uniq))])
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), sharex=True, sharey=True)
    for ax, title in [(axs[0], f"Raw: {len(pts)} points, grid of voxels with side = voxel_size"),
                      (axs[1], f"voxel_down_sample: one point per occupied voxel → {len(down)} points")]:
        for k in uniq:
            ax.add_patch(Rectangle(k * v, v, v, fill=False, ec="#cfcfcf", lw=.6))
        clean(ax, title)
    axs[0].scatter(*pts.T, s=4, c=SRC)
    axs[1].scatter(*down.T, s=22, c=SRC)
    save(fig, "reg_voxel.png")


# 10. pipeline -----------------------------------------------------------------------------------------
def pipeline():
    fig, ax = plt.subplots(figsize=(15, 3.2)); ax.axis("off")
    boxes = [("Read clouds\nread_point_cloud", "#eee"), ("Voxel downsample\nvoxel_down_sample(v)", "#eee"),
             ("Normals\nradius = 2v", "#eee"), ("FPFH descriptors\nradius = 5v", "#fde7d6"),
             ("Match + RANSAC\n(3 pairs per try)\nthreshold = 1.5v", "#fde7d6"), ("ICP refine\nstart = RANSAC result", "#dbe8f8"),
             ("Check\nfitness + inlier RMSE\n+ look at it", "#e2f3e8")]
    w, gap = 1.9, .28
    for i, (txt, col) in enumerate(boxes):
        x = i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 0), w, 1.2, boxstyle="round,pad=0.04,rounding_size=0.12", fc=col, ec="#999"))
        ax.text(x + w / 2, .6, txt, ha="center", va="center", fontsize=10.5)
        if i:
            ax.add_patch(FancyArrowPatch((x - gap + .02, .6), (x - .02, .6), arrowstyle="-|>", mutation_scale=12, color=INK))
    ax.text(3 * (w + gap) + w + gap / 2, 1.55, "GLOBAL alignment (rough, works from any start)", ha="center", color="#b5541a", fontsize=11.5)
    ax.text(5 * (w + gap) + w / 2, 1.55, "LOCAL (precise)", ha="center", color=TGT, fontsize=11.5)
    ax.set_xlim(-.1, 7 * (w + gap)); ax.set_ylim(-.2, 1.8)
    save(fig, "reg_pipeline.png")


# 11. transform composition / inverse ------------------------------------------------------------------
def frames():
    fig, ax = plt.subplots(figsize=(11, 3.4)); ax.axis("off")
    pos = {"A": (0, 0), "B": (4.5, 0), "C": (9, 0)}
    for n, (x, y) in pos.items():
        ax.add_patch(Circle((x, y), .55, fc="#f4f2ed", ec=INK)); ax.text(x, y, f"frame\n{n}", ha="center", va="center", fontsize=11)
    def arr(a, b, lab, y, c):
        ax.add_patch(FancyArrowPatch((pos[a][0] + .6, y), (pos[b][0] - .6, y), arrowstyle="-|>", mutation_scale=14, color=c, lw=1.6,
                                     connectionstyle="arc3,rad=0"))
        ax.text((pos[a][0] + pos[b][0]) / 2, y + .12, lab, ha="center", color=c, fontsize=11.5)
    arr("A", "B", "$T_{BA}$: point in A → same point in B", .25, SRC)
    arr("B", "C", "$T_{CB}$", .25, TGT)
    ax.add_patch(FancyArrowPatch((0, -.6), (9, -.6), arrowstyle="-|>", mutation_scale=14, color=GOOD, lw=1.6, connectionstyle="arc3,rad=.18"))
    ax.text(4.5, -1.55, "$T_{CA} = T_{CB}\\,T_{BA}$   (read right-to-left: first A→B, then B→C)", ha="center", color=GOOD, fontsize=12.5)
    ax.set_xlim(-1, 10); ax.set_ylim(-1.9, 1)
    save(fig, "reg_frames.png")


if __name__ == "__main__":
    for f in [rigid, icp_iters, icp_local_min, kabsch_steps, reflection, fitness_rmse, ransac_pairs, p2plane, voxel, pipeline, frames]:
        f()
