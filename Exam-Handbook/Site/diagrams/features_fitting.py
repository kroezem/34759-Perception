"""Diagrams for the edges/features (ch02) and robust fitting (ch03) pages.
Run: ../.venv/bin/python diagrams/features_fitting.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

OUT = Path(__file__).resolve().parents[1] / "images" / "diagrams"
OUT.mkdir(parents=True, exist_ok=True)
A1, A2, GOOD, BAD, INK, MUTED, WARN = "#e8833a", "#2f6db5", "#2e9e5b", "#d23b2f", "#1d1f23", "#6b7280", "#d9a400"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 130, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})


def save(fig, name):
    fig.savefig(OUT / name, facecolor="white"); plt.close(fig); print("wrote", name)


def gauss(sig, n=None):
    n = n or int(4 * sig)
    x = np.arange(-n, n + 1)
    g = np.exp(-x ** 2 / (2 * sig ** 2))
    return x, g / g.sum()


# 1. edge profile: noise, smoothing, derivative, LoG ----------------------------------------
def edge_profile():
    rng = np.random.default_rng(0)
    x = np.arange(400)
    f = np.where(x < 200, 20.0, 80.0) + rng.normal(0, 3, x.size)
    _, g = gauss(12)
    fs = np.convolve(f, g, "same")
    d_raw = np.gradient(f)
    d_s = np.gradient(fs)
    log = np.gradient(d_s)
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.4))
    data = [(f, "1. noisy step  f(x)", INK), (d_raw, "2. derivative of the RAW signal:\n   noise everywhere, edge invisible", BAD),
            (d_s, "3. smooth first, then derivative:\n   one clean peak = the edge", GOOD),
            (log, "4. second derivative (LoG):\n   edge = ZERO CROSSING", A2)]
    for ax, (y, t, c) in zip(axs, data):
        ax.plot(x[15:-15], y[15:-15], color=c, lw=1.4)
        ax.axvline(200, color=MUTED, ls=":", lw=1)
        ax.set_title(t, fontsize=11, loc="left"); ax.set_xticks([]); ax.set_yticks([])
    axs[3].axhline(0, color=MUTED, lw=0.8)
    axs[3].plot([200], [0], "o", ms=9, mfc="none", mec=BAD, mew=2)
    save(fig, "ef_edge_profile.png")


# 2. gradient vs edge direction ---------------------------------------------------------------
def gradient_edge():
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
    n = 200
    yy, xx = np.mgrid[0:n, 0:n]
    imgs = [(1 / (1 + np.exp(-(xx - 100) / 6)), (1, 0), "vertical edge: intensity changes along x\n∇f = [∂f/∂x, 0] → θ = 0°"),
            (1 / (1 + np.exp(-((xx - 100) + (yy - 100)) / 8)), (1, 1), "diagonal edge: changes along x and y\n∇f = [∂f/∂x, ∂f/∂y] → θ = 45°")]
    for ax, (im, d, t) in zip(axs, imgs):
        ax.imshow(im, cmap="gray", origin="upper")
        d = np.array(d, float); d /= np.linalg.norm(d)
        c = np.array([100, 100])
        ax.annotate("", xy=c + 60 * np.array([d[0], d[1]]), xytext=c, arrowprops=dict(arrowstyle="-|>", color=BAD, lw=3, mutation_scale=22))
        e = np.array([-d[1], d[0]])
        ax.plot([c[0] - 80 * e[0], c[0] + 80 * e[0]], [c[1] - 80 * e[1], c[1] + 80 * e[1]], color=WARN, lw=2.5, ls="--")
        ax.text(c[0] + 62 * d[0] + 4, c[1] + 62 * d[1] - 8, "gradient\n(across edge,\ndark → bright)", color=BAD, fontsize=10.5, weight="bold")
        ax.text(c[0] - 80 * e[0] - 70 * (d[1] > 0), c[1] - 80 * e[1] + 4, "edge direction\n(along edge)", color=WARN, fontsize=10.5, weight="bold")
        ax.set_title(t, fontsize=11.5, loc="left"); ax.set_xticks([]); ax.set_yticks([])
    fig.text(0.01, -0.03, "Image coordinates: x to the right, y DOWN. A positive gy means 'brighter further down'.", color=MUTED, fontsize=10.5)
    save(fig, "ef_gradient_edge.png")


# 3. Canny hysteresis -------------------------------------------------------------------------
def canny_hysteresis():
    x = np.arange(60)
    m = np.r_[np.linspace(20, 95, 12), np.linspace(95, 55, 8), np.full(10, 52), np.linspace(52, 30, 5),
              np.full(5, 25), np.linspace(25, 60, 5), np.full(5, 58), np.linspace(58, 15, 10)]
    lo, hi = 40, 80
    strong = m >= hi
    weak = (m >= lo) & ~strong
    lab = np.zeros(len(m), int); cur = 0
    for i in range(len(m)):
        if m[i] >= lo:
            if i == 0 or m[i - 1] < lo: cur += 1
            lab[i] = cur
    keep = np.zeros(len(m), bool)
    for l in set(lab[lab > 0]):
        seg = lab == l
        if strong[seg].any(): keep |= seg
    fig, ax = plt.subplots(figsize=(12, 4.3))
    ax.bar(x[strong], m[strong], color=GOOD, label="≥ high: STRONG edge (seed)")
    ax.bar(x[weak & keep], m[weak & keep], color="#8fd3a9", label="between, connected to strong: KEPT")
    ax.bar(x[weak & ~keep], m[weak & ~keep], color=WARN, label="between, NOT connected: removed")
    ax.bar(x[m < lo], m[m < lo], color="#d1d5db", label="< low: never an edge")
    ax.axhline(hi, color=BAD, ls="--"); ax.axhline(lo, color=A2, ls="--")
    ax.text(60.5, hi, " high threshold", color=BAD, va="center"); ax.text(60.5, lo, " low threshold", color=A2, va="center")
    ax.set_xlabel("pixels along a contour (after non-maximum suppression)"); ax.set_ylabel("gradient magnitude")
    ax.legend(loc="upper left", bbox_to_anchor=(1.12, 1), fontsize=9.5, frameon=False)
    ax.set_title("Canny double threshold + hysteresis", loc="left")
    save(fig, "ef_canny_hysteresis.png")


# 4. Harris eigenvalue regions --------------------------------------------------------------
def harris_regions():
    l1, l2 = np.meshgrid(np.linspace(0, 10, 300), np.linspace(0, 10, 300))
    R = l1 * l2 - 0.05 * (l1 + l2) ** 2
    fig, ax = plt.subplots(figsize=(6.6, 6))
    ax.contourf(l1, l2, R, levels=[-100, -0.3, 0.3, 100], colors=["#fde2e1", "#f3f4f6", "#d7f0df"])
    ax.contour(l1, l2, R, levels=[0], colors=[MUTED], linewidths=1)
    ax.text(0.5, 0.6, "FLAT\nboth λ small\nR ≈ 0", fontsize=11, color=INK)
    ax.text(6.3, 0.5, "EDGE\nλ₁ >> λ₂\nR < 0", fontsize=11, color=BAD)
    ax.text(0.3, 7.2, "EDGE\nλ₂ >> λ₁\nR < 0", fontsize=11, color=BAD)
    ax.text(5.5, 6.5, "CORNER\nboth λ large\nR > 0", fontsize=13, color=GOOD, weight="bold")
    ax.set_xlabel("λ₁  (eigenvalue of M)"); ax.set_ylabel("λ₂")
    ax.set_title("Harris: R = det M − k (trace M)² = λ₁λ₂ − k(λ₁+λ₂)²", fontsize=11.5, loc="left")
    save(fig, "ef_harris_regions.png")


# 5. Hough duality ----------------------------------------------------------------------------
def hough_duality():
    pts = np.array([[1, 4], [3, 3], [5, 2], [7, 1]], float)  # on x + 2y = 9
    stray = np.array([2, 1.0])
    th = np.linspace(0, np.pi, 400)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axs[0]
    xs = np.linspace(0, 8.5, 10)
    ax.plot(xs, (9 - xs) / 2, color=GOOD, lw=2)
    cols = [A1, A2, "#8b5cf6", "#0ea5a4"]
    for p, c in zip(pts, cols): ax.plot(*p, "o", color=c, ms=10)
    ax.plot(*stray, "o", color=MUTED, ms=10)
    t0 = np.arctan2(2, 1); r0 = 9 / np.sqrt(5)
    foot = r0 * np.array([np.cos(t0), np.sin(t0)])
    ax.annotate("", xy=foot, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=BAD, lw=2))
    ax.text(*(foot / 2 + [-0.45, 0.25]), "ρ", color=BAD, fontsize=14, weight="bold")
    ax.text(0.55, 0.12, "θ", color=BAD, fontsize=13)
    ax.set_xlim(0, 8.5); ax.set_ylim(0, 5.2); ax.set_aspect("equal")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_title("IMAGE space: 4 points on one line (+1 stray)\nline: x cos θ + y sin θ = ρ", loc="left", fontsize=11.5)
    ax = axs[1]
    for p, c in zip(pts, cols):
        ax.plot(np.degrees(th), p[0] * np.cos(th) + p[1] * np.sin(th), color=c, lw=2)
    ax.plot(np.degrees(th), stray[0] * np.cos(th) + stray[1] * np.sin(th), color=MUTED, lw=1.5, ls="--")
    ax.plot(np.degrees(t0), r0, "o", ms=16, mfc="none", mec=BAD, mew=2.5)
    ax.annotate(f"4 curves cross here:\nθ = {np.degrees(t0):.1f}°, ρ = {r0:.2f}\n= 4 votes in this bin", xy=(np.degrees(t0), r0),
                xytext=(100, 5.2), fontsize=10.5, color=BAD, arrowprops=dict(arrowstyle="->", color=BAD))
    ax.set_xlabel("θ (degrees)"); ax.set_ylabel("ρ")
    ax.set_title("HOUGH (parameter) space: each point → one sinusoid\nρ(θ) = x cos θ + y sin θ", loc="left", fontsize=11.5)
    save(fig, "ef_hough_duality.png")


# 6. RANSAC line ------------------------------------------------------------------------------
def ransac_line():
    rng = np.random.default_rng(2)
    xi = rng.uniform(0, 10, 25); yi = 0.5 * xi + 1 + rng.normal(0, 0.15, 25)
    xo = rng.uniform(0, 10, 10); yo = rng.uniform(0, 7, 10)
    X = np.r_[xi, xo]; Y = np.r_[yi, yo]
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    hyps = [((xo[1], yo[1]), (xi[3], yi[3]), "a bad hypothesis (sample contains an outlier)"),
            ((xi[0], yi[0]), (xi[7], yi[7]), "the best hypothesis (both samples are inliers)")]
    delta = 0.4
    for ax, (p, q, t) in zip(axs, hyps):
        p, q = np.array(p), np.array(q)
        d = q - p; nrm = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        dist = np.abs((np.c_[X, Y] - p) @ nrm)
        inl = dist < delta
        xs = np.linspace(-0.5, 10.5, 50)
        sl = d[1] / d[0]
        yl = p[1] + sl * (xs - p[0])
        off = delta / abs(nrm[1])
        ax.fill_between(xs, yl - off, yl + off, color=GOOD, alpha=0.13, label=f"inlier band ±δ (δ = {delta})")
        ax.plot(xs, yl, color=GOOD, lw=2)
        ax.plot(X[inl], Y[inl], "o", color=GOOD, ms=7, label=f"inliers: {inl.sum()}")
        ax.plot(X[~inl], Y[~inl], "o", color=BAD, ms=7, alpha=0.75, label=f"outliers: {(~inl).sum()}")
        ax.plot(*np.c_[p, q], "s", ms=13, mfc="none", mec=INK, mew=2, label="the 2 sampled points")
        ax.set_title(t, loc="left", fontsize=11.5); ax.legend(fontsize=9.5, loc="upper left", frameon=False)
        ax.set_xlim(-0.5, 10.5); ax.set_ylim(-0.5, 8)
    save(fig, "ef_ransac_line.png")


# 7. RANSAC iterations curve ------------------------------------------------------------------
def ransac_iterations():
    w = np.linspace(0.3, 0.95, 200)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for s, c in [(2, GOOD), (3, A2), (4, A1), (8, BAD)]:
        ax.plot(w * 100, np.ceil(np.log(0.01) / np.log(1 - w ** s)), color=c, lw=2.2, label=f"s = {s}")
    ax.set_yscale("log")
    ax.set_xlabel("inlier fraction w (%)"); ax.set_ylabel("iterations N (log scale)")
    ax.set_title("N = log(1 − p) / log(1 − wˢ),   p = 0.99", loc="left")
    ax.plot([50], [17], "o", color=GOOD); ax.annotate("w = 50%, s = 2 → N = 17", xy=(50, 17), xytext=(57, 60), arrowprops=dict(arrowstyle="->"))
    ax.plot([50], [72], "o", color=A1); ax.annotate("w = 50%, s = 4 → N = 72", xy=(50, 72), xytext=(57, 300), arrowprops=dict(arrowstyle="->"))
    ax.legend(title="sample size", frameon=False); ax.grid(alpha=0.3, which="both")
    save(fig, "ef_ransac_iterations.png")


# 8. ratio test -------------------------------------------------------------------------------
def ratio_test():
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.4), sharex=True)
    cases = [((0.20, 0.80), "distinctive feature", GOOD, "0.20 / 0.80 = 0.25 < 0.75 → KEEP"),
             ((0.50, 0.55), "repeated pattern (ambiguous)", BAD, "0.50 / 0.55 = 0.91 ≥ 0.75 → REJECT")]
    for ax, ((d1, d2), t, c, verdict) in zip(axs, cases):
        ax.barh([1, 0], [d1, d2], color=[c, "#cbd5e1"])
        ax.set_yticks([1, 0]); ax.set_yticklabels(["best match d₁", "2nd best d₂"])
        ax.set_xlim(0, 1); ax.set_xlabel("descriptor distance")
        ax.set_title(f"{t}\n{verdict}", loc="left", fontsize=11.5, color=c)
    save(fig, "ef_ratio_test.png")


# 9. aperture problem ---------------------------------------------------------------------------
def aperture():
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, corner in zip(axs, [False, True]):
        ax.set_xlim(0, 12.5); ax.set_ylim(0, 10); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        if corner:
            ax.add_patch(Rectangle((2, 2), 4, 4, color="#9ca3af"))
            ax.add_patch(Rectangle((3.2, 3.0), 4, 4, fill=False, ec=A2, lw=2, ls="--"))
            ax.add_patch(Circle((6, 6), 1.8, fill=False, ec=INK, lw=2.5))
            ax.annotate("", xy=(7.2, 7.0), xytext=(6, 6), arrowprops=dict(arrowstyle="-|>", color=GOOD, lw=3, mutation_scale=20))
            ax.set_title("CORNER in the window:\nthe motion (u, v) is fully determined", loc="left", fontsize=11.5, color=GOOD)
        else:
            ax.add_patch(Rectangle((0, 0), 5, 10, color="#9ca3af"))
            ax.add_patch(Circle((5, 5), 1.8, fill=False, ec=INK, lw=2.5))
            for dy, c in [(1.5, MUTED), (0, MUTED), (-1.5, MUTED)]:
                ax.annotate("", xy=(6.2, 5 + dy), xytext=(5, 5), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.8, mutation_scale=16))
            ax.annotate("", xy=(6.2, 5), xytext=(5, 5), arrowprops=dict(arrowstyle="-|>", color=BAD, lw=3.2, mutation_scale=20))
            ax.text(7.1, 6.9, "all these motions look\nidentical through the window", fontsize=10.5, color=MUTED)
            ax.text(7.1, 3.6, "only the component ACROSS\nthe edge is measurable", fontsize=10.5, color=BAD)
            ax.set_title("EDGE in the window (aperture problem):\nmotion along the edge is invisible", loc="left", fontsize=11.5, color=BAD)
    save(fig, "ef_aperture.png")


# 10. least squares vs TLS + outlier ---------------------------------------------------------
def ls_vs_tls():
    x = np.array([1, 2, 3, 4, 5, 6.0]); y = 0.8 * x + 0.5 + np.array([0.2, -0.25, 0.15, -0.1, 0.2, -0.15])
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
    b1, b0 = np.polyfit(x, y, 1)
    ax = axs[0]
    ax.plot(x, y, "o", color=A2, ms=8); xs = np.linspace(0, 7, 10); ax.plot(xs, b0 + b1 * xs, color=GOOD, lw=2)
    for xi, yi in zip(x, y): ax.plot([xi, xi], [yi, b0 + b1 * xi], color=BAD, lw=1.6)
    ax.set_title("ordinary least squares:\nminimise VERTICAL residuals  Σ(yᵢ − ŷᵢ)²", loc="left", fontsize=11.5)
    ax = axs[1]
    P = np.c_[x, y]; c = P.mean(0); n = np.linalg.svd(P - c)[2][-1]
    d = np.array([n[1], -n[0]])
    ax.plot(x, y, "o", color=A2, ms=8); ax.plot(*(c + np.outer(np.linspace(-5, 5, 2), d)).T, color=GOOD, lw=2)
    for p in P:
        foot = p - ((p - c) @ n) * n; ax.plot([p[0], foot[0]], [p[1], foot[1]], color=BAD, lw=1.6)
    ax.set_title("total least squares:\nminimise PERPENDICULAR distances", loc="left", fontsize=11.5)
    ax = axs[2]
    xo = np.r_[x, 5.5]; yo = np.r_[y, 0.3]
    b1o, b0o = np.polyfit(xo, yo, 1)
    ax.plot(x, y, "o", color=A2, ms=8); ax.plot([5.5], [0.3], "o", color=BAD, ms=10)
    ax.plot(xs, b0 + b1 * xs, color=GOOD, lw=2, label="fit without the outlier")
    ax.plot(xs, b0o + b1o * xs, color=BAD, lw=2, ls="--", label="fit WITH one outlier")
    ax.legend(fontsize=9.5, frameon=False, loc="upper left")
    ax.set_title("one outlier drags the LS line\n(squared residual → big influence)", loc="left", fontsize=11.5)
    for a in axs: a.set_xlim(0, 7); a.set_ylim(0, 6.5); a.set_aspect("equal")
    save(fig, "ef_ls_tls_outlier.png")


if __name__ == "__main__":
    edge_profile(); gradient_edge(); canny_hysteresis(); harris_regions(); hough_duality()
    ransac_line(); ransac_iterations(); ratio_test(); aperture(); ls_vs_tls()
