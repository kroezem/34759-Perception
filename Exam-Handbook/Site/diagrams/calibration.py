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


# 4. intrinsics vs extrinsics: same cube, change one thing at a time ------------------------------
def intr_extr():
    cube = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)], float)
    edges = [(a, b) for a in range(8) for b in range(a + 1, 8) if np.sum(np.abs(cube[a] - cube[b])) == 1]
    K0 = np.array([[400, 0, 320], [0, 400, 240], [0, 0, 1.]])
    def rot_y(d):
        r = np.deg2rad(d); return np.array([[np.cos(r), 0, np.sin(r)], [0, 1, 0], [-np.sin(r), 0, np.cos(r)]])
    R0, t0 = rot_y(25) @ np.array([[1, 0, 0], [0, np.cos(.35), -np.sin(.35)], [0, np.sin(.35), np.cos(.35)]]), np.array([0, 0, 4.])
    cases = [("Reference\nK, R, t", K0, R0, t0, INK),
             ("EXTRINSICS changed: camera moved\n(t: 0.8 m sideways, R: turned 15°). K the same",
              K0, rot_y(15) @ R0, t0 + np.array([.8, 0, 0]), A2),
             ("INTRINSICS changed: zoom (f 400 → 600 px)\nR, t the same: camera did not move", 
              np.array([[600, 0, 320], [0, 600, 240], [0, 0, 1.]]), R0, t0, A1),
             ("INTRINSICS changed: principal point\n(c_x 320 → 220, e.g. a crop). R, t the same",
              np.array([[400, 0, 220], [0, 400, 240], [0, 0, 1.]]), R0, t0, A1)]
    fig, axs = plt.subplots(2, 2, figsize=(12, 9.4))
    for ax, (title, K, R, t, c) in zip(axs.ravel(), cases):
        Xc = cube @ R.T + t; uv = (Xc @ K.T); uv = uv[:, :2] / uv[:, 2:]
        ref = cube @ R0.T + t0; ruv = ref @ K0.T; ruv = ruv[:, :2] / ruv[:, 2:]
        for a, b in edges:
            ax.plot(*ruv[[a, b]].T, color="#cfcfcf", lw=1.5)
            ax.plot(*uv[[a, b]].T, color=c, lw=2.2)
        ax.plot(K[0, 2], K[1, 2], "+", color=BAD, ms=14, mew=2)
        ax.add_patch(plt.Rectangle((0, 0), 640, 480, fill=False, ec=INK, lw=1.5))
        ax.set_xlim(-20, 660); ax.set_ylim(500, -20); ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(title, fontsize=12, color=c, loc="left", weight="bold")
    fig.text(0.02, 0.0, "Grey = the reference image of the same cube. Red + = principal point (c_x, c_y).\n"
             "Extrinsics = WHERE the camera is and where it points: the view itself changes (perspective, what hides what).\n"
             "Intrinsics = WHAT the camera is (lens + sensor): the same view, only magnified or shifted in pixels.",
             fontsize=11, color=MUTED)
    save(fig, "cal_intr_extr.png")


# 5. E vs F: which coordinates each one eats -------------------------------------------------------
def ef_flow():
    fig, ax = plt.subplots(figsize=(15, 5.6)); ax.axis("off"); ax.set_xlim(0, 15); ax.set_ylim(0, 5.6)
    def box(x, y, w, h, title, body, c):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc="white", ec=c, lw=2))
        ax.text(x + w / 2, y + h - 0.35, title, ha="center", fontsize=12, weight="bold", color=c)
        ax.text(x + w / 2, y + (h - 0.5) / 2, body, ha="center", va="center", fontsize=10.5)
    def arrow(x0, y0, x1, y1, label, c=INK, dy=0.2):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=c, lw=2))
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, label, ha="center", fontsize=10.5, color=c, weight="bold")
    box(0.1, 3.2, 3.2, 2.1, "PIXEL in image 2", "x′ = (u′, v′, 1)\ne.g. (320, 365, 1)\nunits: pixels", INK)
    box(5.6, 3.2, 3.6, 2.1, "NORMALISED point", "x̂′ = K′⁻¹ x′ = (0, 0.25, 1)\nunits: none (a ray direction)\nneeds K′", A1)
    box(11.4, 3.2, 3.5, 2.1, "EPIPOLAR LINE in image 1", "l̂ = E x̂′  (normalised coords)\nmatch x̂ satisfies x̂ᵀ E x̂′ = 0", A2)
    box(11.4, 0.2, 3.5, 2.1, "EPIPOLAR LINE in image 1", "l = F x′  (pixel coords)\nmatch x satisfies xᵀ F x′ = 0", GOOD)
    arrow(3.35, 4.25, 5.55, 4.25, "× K′⁻¹", A1)
    ax.text(4.45, 3.75, "remove\nintrinsics", ha="center", fontsize=10, color=A1)
    arrow(9.25, 4.25, 11.35, 4.25, "× E  (only R, t)", A2)
    ax.annotate("", xy=(11.35, 1.25), xytext=(1.7, 3.15), arrowprops=dict(arrowstyle="-|>", color=GOOD, lw=2, connectionstyle="angle,angleA=-90,angleB=180"))
    ax.text(6.5, 1.55, "× F  in one step:  F = K⁻ᵀ E K′⁻¹\n(K, K′, R, t all folded in: K need not be known)", ha="center", fontsize=11, color=GOOD, weight="bold")
    ax.text(0.1, 0.25, "E: 5 DoF (R 3 + t 3 − scale)\nF: 7 DoF (9 − scale − det F = 0)\nBoth rank 2. Both give a LINE, never the matching point.",
            fontsize=10.5, color=MUTED)
    save(fig, "ef_flow.png")


if __name__ == "__main__":
    pipeline(); distortion(); epi_cases(); intr_extr(); ef_flow()
