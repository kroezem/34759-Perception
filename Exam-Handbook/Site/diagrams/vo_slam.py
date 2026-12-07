"""Diagrams for the VO / SLAM page. Run: ../.venv/bin/python diagrams/vo_slam.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyArrowPatch, Polygon

OUT = Path(__file__).resolve().parents[1] / "images" / "diagrams"
OUT.mkdir(parents=True, exist_ok=True)
BLUE, RED, GREEN, ORANGE, INK, MUTED, PURPLE = "#2f6db5", "#d23b2f", "#2e9e5b", "#e8833a", "#1d1f23", "#6b7280", "#7a4cc2"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 130, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})


def save(fig, name):
    fig.savefig(OUT / name, facecolor="white"); plt.close(fig); print("wrote", name)


def arrow(ax, a, b, c=INK, lw=1.8, ms=14, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=ms, color=c, lw=lw, ls=ls))


def frame(ax, origin, R, label, c, L=1.0):
    o = np.array(origin)
    arrow(ax, o, o + L * R[:, 0], c=c); arrow(ax, o, o + L * R[:, 1], c=c)
    ax.text(*(o + L * 1.12 * R[:, 0]), "x", color=c, fontsize=10); ax.text(*(o + L * 1.12 * R[:, 1]), "z", color=c, fontsize=10)
    ax.text(o[0] - .25, o[1] - .45, label, color=c, fontsize=11.5, ha="center")


def rot2(a):
    c, s = np.cos(a), np.sin(a); return np.array([[c, -s], [s, c]])


# 1. camera centre vs t -------------------------------------------------------------------------------
def camera_center():
    th = np.deg2rad(35)                   # camera is turned 35° to the left in the world (top view, x right, z forward)
    Rwc = rot2(th)                        # camera axes expressed in world coords
    Rcw = Rwc.T                           # world -> camera rotation  (what solvePnP returns as R)
    C = np.array([4.0, 1.5])              # true camera centre in world coordinates
    t = -Rcw @ C                          # x_cam = R X + t
    fig, axs = plt.subplots(1, 2, figsize=(16, 6.4), gridspec_kw={"wspace": .15})
    ax = axs[0]
    frame(ax, (0, 0), np.eye(2), "world origin O", INK)
    ax.add_patch(Polygon([C, C + Rwc @ [1.4, 2.2], C + Rwc @ [-1.4, 2.2]], closed=True, fc=BLUE, alpha=.08, ec="none"))
    frame(ax, C, Rwc, "camera", BLUE, L=.8)
    arrow(ax, (0, 0), C, c=GREEN, lw=2.6)
    ax.text(2.3, -.2, f"C = −Rᵀt = ({C[0]:.1f}, {C[1]:.1f})", color=GREEN, fontsize=12.5, rotation=20)
    ax.set_title("WORLD view: where is the camera?\nAnswer: the camera centre C, in world coordinates", loc="left")
    ax.set_aspect("equal"); ax.set_xlim(-1.5, 7); ax.set_ylim(-1.5, 5.5); ax.axis("off")
    ax = axs[1]
    frame(ax, (0, 0), np.eye(2), "camera origin", BLUE)
    ax.add_patch(Polygon([(0, 0), (1.6, 2.6), (-1.6, 2.6)], closed=True, fc=BLUE, alpha=.08, ec="none"))
    frame(ax, t, Rcw, "world origin O", INK, L=.8)
    arrow(ax, (0, 0), t, c=RED, lw=2.4, ls="--")
    ax.text(t[0] / 2, t[1] / 2 - .75, f"t = ({t[0]:.2f}, {t[1]:.2f})", color=RED, fontsize=12.5, ha="center")
    ax.set_title("CAMERA view: where is the world origin?\nAnswer: t (what solvePnP returns). NOT the camera position", loc="left")
    ax.set_aspect("equal"); ax.set_xlim(-5.5, 2.5); ax.set_ylim(-3.5, 3.5); ax.axis("off")
    fig.suptitle("x_cam = R·X_world + t.   Camera position in the world:  C = −Rᵀ t   (|C| = |t|, but the direction differs).", y=1.02, fontsize=13)
    save(fig, "vo_camera_center.png")


# 2. scale ambiguity -------------------------------------------------------------------------------------
def scale_ambiguity():
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.2), sharey=True)
    for ax, s, title in [(axs[0], 1, "small scene, small motion"), (axs[1], 2.5, "same scene × 2.5, motion × 2.5")]:
        cams = [np.array([0, 0]), np.array([1.0 * s, 0])]
        pts = np.array([[0.3, 2.0], [1.2, 2.6], [0.6, 3.2]]) * s
        for c, col in zip(cams, [BLUE, PURPLE]):
            ax.add_patch(Polygon([c, c + [-.35, .45], c + [.35, .45]], fc=col, alpha=.6))
            for p in pts:
                ax.plot(*np.c_[c, p], c=col, lw=.8, alpha=.7)
        ax.scatter(*pts.T, c=ORANGE, s=60, zorder=3)
        arrow(ax, cams[0] + [0, -.35], cams[1] + [0, -.35], c=GREEN)
        ax.text(*(cams[1] / 2 + [0, -.75]), f"baseline t = {s:g}", ha="center", color=GREEN)
        ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title, loc="left")
    fig.suptitle("Both produce IDENTICAL images (ray directions are equal): project(p) = project(s·p). "
                 "From images alone, |t| is unknowable → 'up to scale'.", fontsize=12.5, y=1.0)
    save(fig, "vo_scale_ambiguity.png")


# 3. drift + loop closure ---------------------------------------------------------------------------------
def drift_loop():
    rng = np.random.default_rng(3)
    n = 40
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    true = np.c_[5 * np.cos(ang), 3 * np.sin(ang)]
    steps = np.diff(np.r_[true, true[:1]], axis=0)
    est = [true[0]]
    heading_err = 0
    for s in steps:
        heading_err += rng.normal(0.012, 0.01)
        est.append(est[-1] + rot2(heading_err) @ s * (1 + rng.normal(0, .02)))
    est = np.array(est)
    # loop closure: distribute the end error linearly (what a pose graph does for a chain + 1 loop)
    err = est[-1] - true[0]
    corr = est - np.linspace(0, 1, len(est))[:, None] * err
    fig, axs = plt.subplots(1, 2, figsize=(16, 6), sharex=True, sharey=True, gridspec_kw={"wspace": .1})
    for ax in axs:
        ax.plot(*np.r_[true, true[:1]].T, c="#bbb", lw=3, label="true path")
    axs[0].plot(*est.T, c=RED, lw=2, label="VO: C_n = C_{n-1} T_n (errors accumulate)")
    axs[0].scatter(*est[-1], c=RED, s=60); axs[0].scatter(*true[0], c=INK, s=60)
    axs[0].annotate("drift: back at the start,\nbut the estimate is here", est[-1], xytext=(30, 10), textcoords="offset points", color=RED)
    axs[0].set_title("Visual odometry: every relative pose has a\nsmall error, and they add up → DRIFT", loc="left")
    axs[1].plot(*est.T, c=RED, lw=1, alpha=.35, label="before")
    axs[1].plot(*corr.T, c=GREEN, lw=2.2, label="after loop closure + pose-graph optimisation")
    arrow(axs[1], est[-1], true[0], c=PURPLE, ls="--")
    axs[1].text(*(est[-1] + [.3, .4]), "loop closure: 'I am back\nat the start' = one more\nconstraint", color=PURPLE)
    axs[1].set_title("SLAM: recognising a revisited place adds a constraint\nthat pulls the whole trajectory back", loc="left")
    for ax in axs: ax.set_aspect("equal"); ax.legend(frameon=False, loc="lower center", fontsize=10); ax.axis("off")
    save(fig, "vo_drift_loop.png")


# 4. 1D SLAM springs ---------------------------------------------------------------------------------------
def slam_1d():
    fig, ax = plt.subplots(figsize=(14, 4.2)); ax.axis("off")
    X = {"X0": -3, "X1": 2.125, "X2": 5.5, "L0": 6.875}
    for k, v in X.items():
        if k == "L0":
            ax.scatter(v, 0, marker="*", s=600, c=INK, zorder=3)
        else:
            ax.add_patch(Polygon([[v - .35, -.25], [v - .35, .25], [v + .35, 0]], fc=BLUE, zorder=3))
        ax.text(v, -.65, f"{k}\n= {v:g}", ha="center", fontsize=11.5)
    def spring(a, b, y, label, c):
        xs = np.linspace(a, b, 120); ys = y + .08 * np.sin(np.linspace(0, 26 * np.pi, 120))
        ax.plot(xs, ys, c=c, lw=1.3); ax.text((a + b) / 2, y + .16, label, ha="center", color=c, fontsize=10.5)
    spring(X["X0"], X["X1"], .55, "odometry: X1 − X0 = 5", ORANGE)
    spring(X["X1"], X["X2"], .55, "X2 − X1 = 3", ORANGE)
    spring(X["X0"], X["L0"], 1.15, "X0 sees L0 at 10", GREEN)
    spring(X["X1"], X["L0"], 1.6, "X1 sees L0 at 5", GREEN)
    spring(X["X2"], X["L0"], 2.05, "X2 sees L0 at 1  (should be ~2: wrong!)", RED)
    ax.text(-3, 2.6, "Each measurement is a spring. Least squares finds the positions where the total spring energy "
                     "(sum of squared errors) is lowest.\nNo spring is fully satisfied; the error of the bad measurement "
                     "is shared among all of them (slide case 3).", fontsize=11.5)
    ax.set_xlim(-4.2, 8); ax.set_ylim(-1.2, 3.2)
    save(fig, "slam_1d_springs.png")


# 5. reprojection error ---------------------------------------------------------------------------------
def reprojection():
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.add_patch(Polygon([[0, 0], [6, 0], [6, 4], [0, 4]], fc="#f4f2ed", ec=INK))
    rng = np.random.default_rng(1)
    obs = rng.uniform([0.6, 0.6], [5.4, 3.4], (7, 2))
    proj = obs + rng.normal(0, .18, obs.shape); proj[5] = obs[5] + [0.9, -0.7]
    ax.scatter(*obs.T, c=BLUE, s=55, label="observed pixel  p_i (detected feature)", zorder=3)
    ax.scatter(*proj.T, c=ORANGE, marker="x", s=70, label="reprojected  π(K[R|t] X_i)  with the current pose", zorder=3)
    for a, b in zip(obs, proj): ax.plot(*np.c_[a, b], c=RED, lw=1.4)
    ax.annotate("large error → outlier\n(RANSAC rejects it if > reprojectionError px)", proj[5], xytext=(20, -40), textcoords="offset points", color=RED, fontsize=10.5)
    ax.set_title("Reprojection error = pixel distance between where a feature WAS seen\nand where the 3D point lands when projected with the estimated pose", loc="left")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.02)); ax.set_aspect("equal"); ax.axis("off")
    save(fig, "vo_reprojection.png")


# 6. GN vs GD vs LM ----------------------------------------------------------------------------------------
def optimizers():
    # Rosenbrock-like residuals r = [10(y - x^2), 1 - x]
    def r(p): x, y = p; return np.array([10 * (y - x * x), 1 - x])
    def J(p): x, y = p; return np.array([[-20 * x, 10], [-1, 0]])
    def cost(p): return 0.5 * np.sum(r(p) ** 2)
    start = np.array([-1.2, 1.0])
    paths = {}
    p = start.copy(); P = [p.copy()]
    for _ in range(8):
        Jm, f = J(p), r(p); p = p + np.linalg.solve(Jm.T @ Jm, -Jm.T @ f); P.append(p.copy())
    paths["Gauss-Newton"] = np.array(P)
    p = start.copy(); P = [p.copy()]
    for _ in range(400):
        g = J(p).T @ r(p); lam = 0.0015; p = p - lam * g; P.append(p.copy())
    paths["Gradient descent"] = np.array(P)
    p = start.copy(); P = [p.copy()]; lam = 1.0
    for _ in range(60):
        Jm, f = J(p), r(p); A = Jm.T @ Jm
        step = np.linalg.solve(A + lam * np.diag(np.diag(A)), -Jm.T @ f)
        if cost(p + step) < cost(p): p = p + step; lam *= .3
        else: lam *= 4
        P.append(p.copy())
    paths["Levenberg-Marquardt"] = np.array(P)
    xs, ys = np.meshgrid(np.linspace(-1.6, 1.6, 300), np.linspace(-0.6, 2.2, 300))
    Z = 0.5 * ((10 * (ys - xs ** 2)) ** 2 + (1 - xs) ** 2)
    fig, axs = plt.subplots(1, 3, figsize=(18, 5.4), sharey=True)
    notes = {"Gauss-Newton": "big confident jumps (quadratic model):\nfast near the minimum, can overshoot far away",
             "Gradient descent": "always goes downhill, but zig-zags\nand crawls along the valley: SLOW",
             "Levenberg-Marquardt": "damped: gradient-descent-like when far,\nGauss-Newton-like when close: ROBUST"}
    for ax, (name, P) in zip(axs, paths.items()):
        ax.contour(xs, ys, np.log1p(Z), levels=25, cmap="Greys", linewidths=.6)
        ax.plot(*P.T, "-o", c=RED, ms=3, lw=1.4); ax.scatter(1, 1, marker="*", s=250, c=GREEN, zorder=4)
        ax.set_title(f"{name}  ({len(P) - 1} steps)\n{notes[name]}", loc="left", fontsize=11.5)
        ax.set_xlim(-1.6, 1.6); ax.set_ylim(-0.6, 2.2)
    save(fig, "opt_gn_gd_lm.png")


# 7. uncertainty growth -----------------------------------------------------------------------------------
def cov_growth():
    fig, ax = plt.subplots(figsize=(12, 4))
    P = np.diag([.01, .01]); pos = np.array([0., 0])
    for k in range(9):
        vals, vecs = np.linalg.eigh(P); a = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
        ax.add_patch(Ellipse(pos, 2 * 2 * np.sqrt(vals[1]), 2 * 2 * np.sqrt(vals[0]), angle=a, fc=BLUE, alpha=.12, ec=BLUE))
        ax.scatter(*pos, c=BLUE, s=20)
        Jc = np.array([[1, 0], [0, 1.]]); Jt = np.eye(2); Sigma_T = np.diag([.01, .04])
        P = Jc @ P @ Jc.T + Jt @ Sigma_T @ Jt.T
        if k < 8: arrow(ax, pos, pos + [1, .15], c=MUTED, lw=1, ms=10)
        pos = pos + [1, .15]
    ax.text(0, 1.1, "Σ_k = J_C Σ_{k−1} J_Cᵀ + J_T Σ_T J_Tᵀ : every concatenated transform ADDS its uncertainty (slide 40)",
            fontsize=11.5)
    ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-.8, 9.5); ax.set_ylim(-1, 1.4)
    save(fig, "vo_cov_growth.png")


# 8. gimbal lock ------------------------------------------------------------------------------------------
def gimbal():
    from scipy.spatial.transform import Rotation as Rot
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2))
    for ax, pitch, title in [(axs[0], 30, "pitch = 30°: yaw and roll do DIFFERENT things"),
                             (axs[1], 90, "pitch = 90°: yaw and roll do the SAME thing\n→ one degree of freedom lost = GIMBAL LOCK")]:
        rows = []
        for yaw, roll in [(0, 0), (20, 0), (0, 20)]:
            R = Rot.from_euler("ZYX", [yaw, pitch, roll], degrees=True).as_matrix()
            rows.append((yaw, roll, R @ np.array([1, 0, 0]), R @ np.array([0, 1, 0])))
        ax.axis("off"); ax.set_title(title, loc="left", fontsize=11.5)
        txt = "yaw  roll | where the body x-axis points | where the body y-axis points\n"
        for yaw, roll, bx, by in rows:
            txt += f"{yaw:3d}° {roll:4d}° | ({bx[0]:+.2f}, {bx[1]:+.2f}, {bx[2]:+.2f})        | ({by[0]:+.2f}, {by[1]:+.2f}, {by[2]:+.2f})\n"
        ax.text(0, .5, txt, family="DejaVu Sans Mono", fontsize=10.5, va="center")
    save(fig, "vo_gimbal_lock.png")


if __name__ == "__main__":
    for f in [camera_center, scale_ambiguity, drift_loop, slam_1d, reprojection, optimizers, cov_growth]:
        f()
