"""Diagrams for camera projection, calibration and epipolar geometry (ch05).
Run: ../.venv/bin/python diagrams/calibration.py"""
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "images" / "diagrams"
OUT.mkdir(parents=True, exist_ok=True)
A1, A2, GOOD, BAD, INK, MUTED, WARN = "#e8833a", "#2f6db5", "#2e9e5b", "#d23b2f", "#1d1f23", "#6b7280", "#d9a400"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 130, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})


def save(fig, name):
    fig.savefig(OUT / name, facecolor="white"); plt.close(fig); print("wrote", name)


# 1. projection pipeline -------------------------------------------------------------------------
def pipeline():
    fig, ax = plt.subplots(figsize=(15, 4.2)); ax.axis("off"); ax.set_xlim(0, 15); ax.set_ylim(0, 4.2)
    boxes = [(0.1, "WORLD point", "X_w = (X, Y, Z)\nmetres, world frame", "(0.5, 0.2, 1.0)", INK),
             (3.85, "CAMERA coords", "X_c = R X_w + t\n(extrinsics: 6 DoF)", "(0.766, 0, 2.898)", A2),
             (7.6, "NORMALISED image", "x = X_c / Z_c,  y = Y_c / Z_c\n(perspective division)", "(0.264, 0)", A1),
             (11.35, "PIXELS", "u = f_x x + s y + c_x\nv = f_y y + c_y   (K: 5 DoF)", "(531.5, 240)", GOOD)]
    for x0, title, body, ex, c in boxes:
        ax.add_patch(FancyBboxPatch((x0, 0.9), 3.4, 2.9, boxstyle="round,pad=0.05", fc="white", ec=c, lw=2))
        ax.text(x0 + 1.7, 3.45, title, ha="center", fontsize=12.5, weight="bold", color=c)
        ax.text(x0 + 1.7, 2.55, body, ha="center", va="center", fontsize=11)
        ax.text(x0 + 1.7, 1.25, "example: " + ex, ha="center", fontsize=10.5, color=MUTED)
    for x0 in (3.55, 7.3, 11.05):
        ax.annotate("", xy=(x0 + 0.28, 2.35), xytext=(x0 - 0.05, 2.35), arrowprops=dict(arrowstyle="-|>", color=INK, lw=2))
    ax.text(7.5, 0.35, "All in one matrix:  λ [u, v, 1]ᵀ = K [R | t] [X, Y, Z, 1]ᵀ = P X̃     (P is 3×4, 11 DoF, λ = Z_c)",
            ha="center", fontsize=12.5, weight="bold")
    save(fig, "cal_pipeline.png")


# 2. radial distortion ---------------------------------------------------------------------------
def distortion():
    g = np.linspace(-1, 1, 11)
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.6))
    for ax, (k1, t) in zip(axs, [(0, "no distortion (k₁ = 0)"), (-0.25, "BARREL (k₁ < 0)\nlines bow outward, typical wide-angle"),
                                  (0.25, "PINCUSHION (k₁ > 0)\nlines bow inward, typical telephoto")]):
        for v in g:
            for horiz in (True, False):
                s = np.linspace(-1, 1, 100)
                x, y = (s, np.full_like(s, v)) if horiz else (np.full_like(s, v), s)
                r2 = x ** 2 + y ** 2
                ax.plot(x * (1 + k1 * r2), y * (1 + k1 * r2), color=A2 if k1 == 0 else (BAD if k1 < 0 else A1), lw=1)
        ax.set_aspect("equal"); ax.axis("off"); ax.set_title(t, loc="left", fontsize=11.5)
    fig.text(0.01, -0.03, "x_d = x (1 + k₁ r² + k₂ r⁴),  y_d = y (1 + k₁ r² + k₂ r⁴),  r² = x² + y² (normalised coordinates, centre = principal point)",
             fontsize=11, color=MUTED)
    save(fig, "cal_distortion.png")


# 3. epipolar line patterns for three camera motions ----------------------------------------------
def epi_cases():
    K = np.array([[500, 0, 320], [0, 500, 240], [0, 0, 1.0]])
    rng = np.random.default_rng(2)
    X = np.c_[rng.uniform(-2, 2, 14), rng.uniform(-1.4, 1.4, 14), rng.uniform(5, 9, 14)]

    def skew(v):
        return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])

    cases = [("converging cameras: lines meet at the\nepipole, here OUTSIDE the image", cv2.Rodrigues(np.array([0, 0.35, 0]))[0], np.array([-1.0, 0, 1.2])),
             ("rectified / sideways motion: parallel\nhorizontal lines, epipole at INFINITY", np.eye(3), np.array([-1.0, 0, 0])),
             ("forward motion: lines radiate from the\nepipole = focus of expansion (centre)", np.eye(3), np.array([0, 0, -1.0]))]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, (t_, R, tt) in zip(axs, cases):
        F = np.linalg.inv(K).T @ skew(tt) @ R @ np.linalg.inv(K)   # x2^T F x1 = 0 with x2 = R x1 + t
        x2 = (K @ (X @ R.T + tt).T).T; x2 = x2[:, :2] / x2[:, 2:]
        x1 = (K @ X.T).T; x1 = x1[:, :2] / x1[:, 2:]
        ax.add_patch(plt.Rectangle((0, 0), 640, 480, fill=False, ec=INK, lw=2))
        cols = plt.cm.tab10(np.linspace(0, 1, len(X)))
        u = np.linspace(-200, 840, 2)
        for p1, p2, c in zip(x1, x2, cols):
            a, b, cc = F @ np.r_[p1, 1]
            if abs(b) > 1e-9:
                ax.plot(u, -(a * u + cc) / b, color=c, lw=1.1)
            else:
                ax.axvline(-cc / a, color=c, lw=1.1)
            ax.plot(*p2, "o", color=c, ms=5)
        e = K @ tt
        if abs(e[2]) > 1e-9:
            e = e[:2] / e[2]; ax.plot(*e, "*", color=BAD, ms=18, mec=INK)
            ax.text(e[0] - 60, e[1] + 120, "epipole", color=BAD, weight="bold", bbox=dict(fc="white", ec="none", alpha=0.8))
        ax.set_xlim(-200, 840); ax.set_ylim(560, -80); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(t_, loc="left", fontsize=11.5)
    fig.text(0.01, -0.02, "Black frame = image 2. Each coloured line is the epipolar line of one point from image 1; its match (dot) lies on it.",
             fontsize=10.5, color=MUTED)
    save(fig, "epi_cases.png")


if __name__ == "__main__":
    pipeline(); distortion(); epi_cases()
