"""Diagrams for the stereo page (ch04) and epipolar geometry. Run: ../.venv/bin/python diagrams/stereo.py"""
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

OUT = Path(__file__).resolve().parents[1] / "images" / "diagrams"
OUT.mkdir(parents=True, exist_ok=True)
A1, A2, GOOD, BAD, INK, MUTED, WARN = "#e8833a", "#2f6db5", "#2e9e5b", "#d23b2f", "#1d1f23", "#6b7280", "#d9a400"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 130, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})


def save(fig, name):
    fig.savefig(OUT / name, facecolor="white"); plt.close(fig); print("wrote", name)


# 1. epipolar geometry (2D schematic) ------------------------------------------------------------
def epipolar():
    O1, O2, X = np.array([0, 0.]), np.array([6, 0.]), np.array([3.2, 5.0])
    q1 = np.array([(0.9, -0.8), (1.7, -0.4), (1.7, 3.0), (0.9, 2.6)])
    q2 = np.array([(4.3, -0.4), (5.1, -0.8), (5.1, 2.6), (4.3, 3.0)])
    xe1, xe2 = 1.3, 4.7
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.fill(*np.r_[[O1], [O2], [X]].T, color=WARN, alpha=0.12)
    for q in (q1, q2): ax.fill(*q.T, color=A2, alpha=0.16, ec=A2, lw=1.5)
    ax.plot([-0.8, 6.8], [0, 0], color=MUTED, ls=":", lw=1)
    ax.plot(*np.c_[O1, O2], color=BAD, lw=3)
    ax.plot(*np.c_[O1, X], color=INK, lw=1.6); ax.plot(*np.c_[O2, X], color=INK, lw=1.6)
    # other candidate 3D points on the same viewing ray of p
    for t in (0.62, 0.82):
        Xc = O1 + t * (X - O1)
        ax.plot(*Xc, "o", color=MUTED, ms=8); ax.plot(*np.c_[O2, Xc], color=MUTED, lw=1, ls="--")
        tt = (6 - xe2) / (6 - Xc[0]); ax.plot(xe2, tt * Xc[1], "o", color=MUTED, ms=6)
    ax.plot(*np.c_[O1, O1 + 1.12 * (X - O1)], color=INK, lw=1, ls=":")
    ax.plot([xe1, xe1], [-0.6, 2.8], color=GOOD, lw=3); ax.plot([xe2, xe2], [-0.6, 2.8], color=GOOD, lw=3)
    p1 = (xe1, xe1 / X[0] * X[1]); p2 = (xe2, (6 - xe2) / (6 - X[0]) * X[1])
    ax.plot(*p1, "o", color=INK, ms=9); ax.plot(*p2, "o", color=INK, ms=9)
    ax.plot(xe1, 0, "o", color=BAD, ms=10); ax.plot(xe2, 0, "o", color=BAD, ms=10)
    for O in (O1, O2): ax.plot(*O, "s", color=INK, ms=9)
    ax.plot(*X, "o", color=INK, ms=11)
    ax.text(X[0] + 0.15, X[1] + 0.1, "X (3D point)", fontsize=13)
    ax.text(p1[0] - 0.55, p1[1] + 0.1, "p", fontsize=14, weight="bold"); ax.text(p2[0] + 0.12, p2[1] + 0.1, "p'", fontsize=14, weight="bold")
    ax.text(-0.3, -0.55, "O\n(centre 1)", fontsize=11, ha="center", va="top"); ax.text(6.3, -0.55, "O'\n(centre 2)", fontsize=11, ha="center", va="top")
    ax.text(3, -0.45, "baseline", color=BAD, fontsize=13, weight="bold", ha="center")
    ax.text(xe1 + 0.08, -0.35, "e", color=BAD, fontsize=13, weight="bold"); ax.text(xe2 - 0.28, -0.35, "e'", color=BAD, fontsize=13, weight="bold")
    ax.text(0.95, 3.15, "image plane 1", color=A2); ax.text(4.25, 3.15, "image plane 2", color=A2)
    ax.text(3.0, 2.0, "epipolar\nplane", color="#9a7400", fontsize=12, ha="center")
    ax.annotate("epipolar line in image 2:\nevery 3D point on the ray O→p\nprojects onto this line", xy=(xe2, 1.4), xytext=(6.4, 3.3),
                fontsize=11, color=GOOD, arrowprops=dict(arrowstyle="->", color=GOOD))
    ax.annotate("epipoles e, e': where the baseline\npierces each image plane", xy=(xe2, 0), xytext=(6.5, 1.2),
                fontsize=11, color=BAD, arrowprops=dict(arrowstyle="->", color=BAD))
    ax.set_xlim(-1, 10); ax.set_ylim(-1.5, 7.0); ax.set_aspect("equal"); ax.axis("off")
    save(fig, "st_epipolar.png")


# 2. rectified stereo top view -------------------------------------------------------------------
def rectified_top():
    f, B, Xp, Z = 1.0, 3.0, 1.0, 6.0
    fig, ax = plt.subplots(figsize=(11, 7))
    OL, OR = np.array([0, 0.]), np.array([B, 0.])
    P = np.array([Xp, Z])
    ax.plot([-1.5, 1.5], [f, f], color=A2, lw=3); ax.plot([B - 1.5, B + 1.5], [f, f], color=A2, lw=3)
    ax.text(-1.5, f - 0.35, "left image plane", color=A2); ax.text(B + 0.2, f - 0.35, "right image plane", color=A2)
    for O in (OL, OR):
        ax.plot(*O, "o", color=INK, ms=8); ax.plot([O[0], O[0]], [0, Z + 0.3], color=MUTED, ls=":", lw=1)
        ax.plot(*np.c_[O, P], color=INK, lw=1.4)
    ax.plot(*P, "o", color=BAD, ms=11); ax.text(P[0] + 0.15, P[1], "scene point (X, Z)", color=BAD)
    xl = Xp * f / Z; xr = (Xp - B) * f / Z
    ax.plot([xl], [f], "o", color=GOOD, ms=9); ax.plot([B + xr], [f], "o", color=GOOD, ms=9)
    ax.annotate("", xy=(xl, f + 0.55), xytext=(0, f + 0.55), arrowprops=dict(arrowstyle="<->", color=GOOD))
    ax.text(xl / 2 - 0.1, f + 0.7, "x_L", color=GOOD, fontsize=13, ha="center")
    ax.annotate("", xy=(B + xr, f + 0.55), xytext=(B, f + 0.55), arrowprops=dict(arrowstyle="<->", color=GOOD))
    ax.text(B + xr / 2, f + 0.7, "x_R (negative)", color=GOOD, fontsize=13, ha="center")
    ax.annotate("", xy=(B, -0.45), xytext=(0, -0.45), arrowprops=dict(arrowstyle="<->", color=BAD, lw=2))
    ax.text(B / 2 - 0.4, -0.85, "baseline B", color=BAD, fontsize=13, weight="bold")
    ax.annotate("", xy=(-1.9, f), xytext=(-1.9, 0), arrowprops=dict(arrowstyle="<->", color=A1, lw=2))
    ax.text(-2.4, f / 2, "f", color=A1, fontsize=14, weight="bold")
    ax.annotate("", xy=(-2.6, Z), xytext=(-2.6, 0), arrowprops=dict(arrowstyle="<->", color=INK))
    ax.text(-3.1, Z / 2, "Z", fontsize=14, weight="bold")
    ax.text(0, -0.15, "O_L ", fontsize=11, ha="right", va="top"); ax.text(B, -0.15, " O_R", fontsize=11, ha="left", va="top")
    ax.text(3.9, 3.6, "Similar triangles:\n(B − x_L + x_R) / (Z − f) = B / Z\n\n⇒  Z = f · B / (x_L − x_R) = f · B / d\n\nd = x_L − x_R = disparity",
            fontsize=13, bbox=dict(boxstyle="round", fc="#f3f4f6", ec=MUTED))
    ax.set_xlim(-3.4, 8.8); ax.set_ylim(-1.9, Z + 0.6); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("Rectified stereo seen from above (both cameras look up the page)", loc="left")
    save(fig, "st_rectified_top.png")


# 3. depth vs disparity ---------------------------------------------------------------------------
def depth_curve():
    fB = 720 * 0.12
    d = np.linspace(2, 90, 300)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.4))
    ax = axs[0]
    ax.plot(d, fB / d, color=A2, lw=2.5)
    for dd in (4, 18, 72):
        ax.plot([dd], [fB / dd], "o", color=BAD); ax.text(dd + 2, fB / dd + 0.6, f"d = {dd} px → Z = {fB / dd:.1f} m", fontsize=10.5)
    ax.set_xlabel("disparity d (pixels)"); ax.set_ylabel("depth Z (m)")
    ax.set_title("Z = f·B / d   (f = 720 px, B = 0.12 m)\nlarge disparity = close; small disparity = far", loc="left", fontsize=11.5)
    ax.set_ylim(0, 25)
    ax = axs[1]
    Z = np.linspace(0.5, 20, 300)
    ax.plot(Z, Z ** 2 / fB, color=BAD, lw=2.5)
    ax.set_xlabel("depth Z (m)"); ax.set_ylabel("depth error ΔZ for 1 px (m)")
    ax.set_title("ΔZ ≈ Z² / (f·B) · Δd\ndepth error grows with the SQUARE of the distance", loc="left", fontsize=11.5)
    save(fig, "st_depth_disparity.png")


# 4. SSD cost curves -------------------------------------------------------------------------------
def ssd_curves():
    rng = np.random.default_rng(3)
    n = 120; true_d = 12; half = 4; x0 = 70
    cases = [("textured region: one clear minimum", rng.random(n) * 100, GOOD),
             ("textureless region: flat cost, any d fits", np.full(n, 50.0), BAD),
             ("repetitive pattern: several minima", 50 + 40 * np.sin(np.arange(n) * 2 * np.pi / 8), WARN)]
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.9), sharey=False)
    for ax, (t, signal, c) in zip(axs, cases):
        left = signal + rng.normal(0, 2.0, n)                     # each camera adds its own noise
        right = np.roll(signal, -true_d) + rng.normal(0, 2.0, n)
        ds = np.arange(0, 30)
        wl = left[x0 - half:x0 + half + 1]
        cost = [np.sum((wl - right[x0 - d - half:x0 - d + half + 1]) ** 2) for d in ds]
        ax.plot(ds, cost, "o-", color=c, ms=4)
        ax.axvline(true_d, color=MUTED, ls=":"); ax.text(true_d + 0.5, max(cost) * 0.92, "true d", color=MUTED)
        ax.set_xlabel("candidate disparity d"); ax.set_ylabel("SSD"); ax.set_title(t, fontsize=11.5, loc="left")
    save(fig, "st_ssd_curves.png")


# 5. window size effect ----------------------------------------------------------------------------
def window_size():
    rng = np.random.default_rng(5)
    H, W = 120, 160
    left = (rng.random((H, W)) * 255).astype(np.float32)
    disp_true = np.full((H, W), 8.0); disp_true[35:85, 55:105] = 20.0
    right = np.zeros_like(left)
    for y in range(H):
        for x in range(W):
            xs = int(x + disp_true[y, x])
            if xs < W: right[y, x] = left[y, xs]
    right = right + rng.normal(0, 25, right.shape).astype(np.float32)    # noise makes small windows unreliable
    # note: right(x) = left(x + d)  <=>  left(x) = right(x - d)
    maxd = 28
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.9))
    axs[0].imshow(disp_true, cmap="viridis", vmin=0, vmax=maxd); axs[0].set_title("true disparity\n(near square on a far background)", loc="left", fontsize=11.5)
    for ax, win in zip(axs[1:], (3, 21)):
        costs = np.full((maxd, H, W), np.inf, np.float32)
        for d in range(maxd):
            diff = np.full((H, W), 255.0 ** 2, np.float32)
            diff[:, d:] = (left[:, d:] - right[:, :W - d]) ** 2
            costs[d] = cv2.boxFilter(diff, -1, (win, win), normalize=False)
        est = costs.argmin(0)
        ax.imshow(est, cmap="viridis", vmin=0, vmax=maxd)
        ax.set_title(f"SSD with W = {win}: " + ("detailed but NOISY" if win == 3 else "smooth but edges FATTENED"), loc="left", fontsize=11.5)
    for a in axs: a.set_xticks([]); a.set_yticks([])
    save(fig, "st_window_size.png")


if __name__ == "__main__":
    epipolar(); rectified_top(); depth_curve(); ssd_curves(); window_size()
