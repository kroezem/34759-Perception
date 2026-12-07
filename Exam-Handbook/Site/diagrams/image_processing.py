"""Diagrams for the image processing page (ch01). Run: ../.venv/bin/python diagrams/image_processing.py"""
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import hsv_to_rgb

OUT = Path(__file__).resolve().parents[1] / "images" / "diagrams"
OUT.mkdir(parents=True, exist_ok=True)
A1, A2, GOOD, BAD, INK, MUTED, WARN = "#e8833a", "#2f6db5", "#2e9e5b", "#d23b2f", "#1d1f23", "#6b7280", "#d9a400"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 130, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})


def save(fig, name):
    fig.savefig(OUT / name, facecolor="white"); plt.close(fig); print("wrote", name)


def grid(ax, M, title, hl=None, fmt="{:g}", cmap="Blues", vmax=None, color=None):
    M = np.asarray(M, float)
    ax.imshow(np.zeros_like(M) if color else M, cmap=cmap, vmin=0, vmax=vmax or max(M.max(), 1) * 1.6)
    for (r, c), v in np.ndenumerate(M):
        ax.text(c, r, fmt.format(v), ha="center", va="center", fontsize=12, color=INK)
    ax.set_xticks(np.arange(-.5, M.shape[1]), minor=True); ax.set_yticks(np.arange(-.5, M.shape[0]), minor=True)
    ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="both", length=0)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
    if hl is not None:
        r0, c0, h, w = hl
        ax.add_patch(plt.Rectangle((c0 - .5, r0 - .5), w, h, fill=False, ec=BAD, lw=3))
    ax.set_title(title, fontsize=11.5, loc="left")


# 1. correlation vs convolution ------------------------------------------------------------------
def corr_conv():
    w = np.arange(1, 10).reshape(3, 3)
    f = np.array([[11, 6, 8], [22, 4, 5], [9, 14, 6]])
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.9))
    grid(axs[0], f, "image patch f\n(centred on the output pixel)", cmap="Greys")
    grid(axs[1], w, "kernel w as written", cmap="Oranges")
    grid(axs[2], np.flip(w), "w rotated 180°\n(flip rows AND columns)", cmap="Purples")
    axs[3].axis("off")
    axs[3].text(0, 0.78, "Correlation:  Σ w ⊙ f\n= 1·11 + 2·6 + 3·8 + 4·22 + 5·4\n  + 6·5 + 7·9 + 8·14 + 9·6 = 414", fontsize=11.5, color=A1, va="top")
    axs[3].text(0, 0.30, "Convolution:  Σ flip(w) ⊙ f\n= 9·11 + 8·6 + 7·8 + 6·22 + 5·4\n  + 4·5 + 3·9 + 2·14 + 1·6 = 436", fontsize=11.5, color="#7c3aed", va="top")
    fig.text(0.01, -0.04, "Symmetric kernels (mean, Gaussian): flipping changes nothing, so correlation = convolution.", fontsize=11, color=MUTED)
    save(fig, "ip_corr_conv.png")


# 2. mean vs median ------------------------------------------------------------------------------
def mean_median():
    x = np.arange(30)
    f = np.where(x < 15, 20.0, 80.0); f[6] = 255; f[22] = 0
    mean = np.convolve(np.pad(f, 2, mode="edge"), np.ones(5) / 5, "valid")
    med = np.array([np.median(np.pad(f, 2, mode="edge")[i:i + 5]) for i in range(len(f))])
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.6), sharey=True)
    for ax, y, t, c in [(axs[0], f, "signal: a step edge + two 'salt/pepper' outliers", INK),
                        (axs[1], mean, "MEAN filter (width 5): spikes smeared out,\nedge blurred into a ramp", BAD),
                        (axs[2], med, "MEDIAN filter (width 5): spikes removed,\nedge stays sharp", GOOD)]:
        ax.step(x, y, where="mid", color=c, lw=2); ax.set_title(t, fontsize=11.5, loc="left"); ax.set_xticks([])
    save(fig, "ip_mean_median.png")


# 3. sharpening ----------------------------------------------------------------------------------
def sharpen():
    x = np.arange(60)
    f = np.where(x < 30, 40.0, 160.0)
    blur = np.convolve(np.pad(f, 6, mode="edge"), np.ones(13) / 13, "valid")
    detail = f - blur
    sharp = f + 1.0 * detail
    fig, axs = plt.subplots(1, 4, figsize=(16, 3.4))
    for ax, y, t, c in [(axs[0], f, "f (original)", INK), (axs[1], blur, "f_blur (mean filter)", A2),
                        (axs[2], detail, "detail = f − f_blur\n(what blurring removed)", WARN),
                        (axs[3], sharp, "f + α·detail (α = 1)\novershoot on both sides = crisper edge", GOOD)]:
        ax.plot(x, y, color=c, lw=2.2); ax.set_title(t, fontsize=11.5, loc="left"); ax.set_xticks([])
    axs[2].axhline(0, color=MUTED, lw=0.8)
    save(fig, "ip_sharpen.png")


# 4. morphology ----------------------------------------------------------------------------------
def morphology():
    m = np.zeros((24, 30), np.uint8)
    m[4:20, 4:16] = 1; m[10:12, 8:11] = 0           # a block with a small hole
    m[6:18, 18:26] = 1; m[11, 16:18] = 1            # second block joined by a thin bridge
    m[2, 27] = 1; m[21, 2] = 1                      # specks
    k = np.ones((3, 3), np.uint8)
    ops = [("original", m), ("erosion: shrink\n(specks + thin bridge gone)", cv2.erode(m, k)),
           ("dilation: grow\n(hole filled, blobs fatter)", cv2.dilate(m, k)),
           ("OPENING = erode → dilate\nspecks removed, size kept", cv2.morphologyEx(m, cv2.MORPH_OPEN, k)),
           ("CLOSING = dilate → erode\nhole filled, size kept", cv2.morphologyEx(m, cv2.MORPH_CLOSE, k))]
    fig, axs = plt.subplots(1, 5, figsize=(17, 3.9))
    for ax, (t, im) in zip(axs, ops):
        show = np.dstack([np.where(im, 0.15, 0.95)] * 3)
        diff_on = (im == 1) & (m == 0); diff_off = (im == 0) & (m == 1)
        show[diff_on] = [0.18, 0.62, 0.36]; show[diff_off] = [0.95, 0.6, 0.55]
        ax.imshow(show, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(t, fontsize=11, loc="left")
    fig.text(0.01, -0.03, "dark = object (white in a real mask), green = pixels added, pink = pixels removed, compared with the original. "
             "Structuring element: 3×3 square.", fontsize=10.5, color=MUTED)
    save(fig, "ip_morphology.png")


# 5. connectivity -------------------------------------------------------------------------------
def connectivity():
    m = np.array([[1, 1, 0, 0, 0], [1, 1, 0, 0, 0], [0, 0, 1, 1, 0], [0, 0, 1, 1, 0], [0, 0, 0, 0, 1]], np.uint8)
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.9))
    for ax, conn in zip(axs[:2], (4, 8)):
        n, lab = cv2.connectedComponents(m, connectivity=conn)
        cols = np.array([[0.96, 0.96, 0.96], [0.18, 0.43, 0.71], [0.91, 0.51, 0.23], [0.18, 0.62, 0.36], [0.82, 0.23, 0.18]])
        ax.imshow(cols[lab], interpolation="nearest")
        for (r, c), v in np.ndenumerate(lab):
            if v: ax.text(c, r, str(v), ha="center", va="center", color="white", fontsize=13, weight="bold")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{conn}-connectivity → {n - 1} component{'s' if n > 2 else ''}", fontsize=12, loc="left")
    for ax, conn in zip(axs[2:], (4, 8)):
        ax.set_xlim(-1.6, 1.6); ax.set_ylim(-1.6, 1.6); ax.set_aspect("equal"); ax.axis("off")
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nb = (dr == 0) != (dc == 0) if conn == 4 else (dr or dc)
                col = BAD if (dr, dc) == (0, 0) else (A2 if nb else "#e5e7eb")
                ax.add_patch(plt.Rectangle((dc - .45, -dr - .45), .9, .9, color=col))
        ax.set_title(f"{conn} neighbours of the red pixel", fontsize=12, loc="left")
    save(fig, "ip_connectivity.png")


# 6. Otsu ------------------------------------------------------------------------------------------
def otsu():
    rng = np.random.default_rng(0)
    data = np.r_[rng.normal(70, 15, 6000), rng.normal(170, 20, 4000)].clip(0, 255).astype(int)
    hist = np.bincount(data, minlength=256).astype(float); p = hist / hist.sum(); v = np.arange(256)
    within = []
    for t in range(1, 255):
        w0, w1 = p[:t + 1].sum(), p[t + 1:].sum()
        if w0 == 0 or w1 == 0: within.append(np.nan); continue
        m0 = (p[:t + 1] * v[:t + 1]).sum() / w0; m1 = (p[t + 1:] * v[t + 1:]).sum() / w1
        s0 = (p[:t + 1] * (v[:t + 1] - m0) ** 2).sum() / w0; s1 = (p[t + 1:] * (v[t + 1:] - m1) ** 2).sum() / w1
        within.append(w0 * s0 + w1 * s1)
    within = np.array(within); t_best = int(np.nanargmin(within)) + 1
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.bar(v, hist, color=np.where(v <= t_best, A2, A1), width=1)
    ax.axvline(t_best, color=BAD, lw=2); ax.text(t_best + 3, hist.max() * 0.92, f"Otsu threshold t = {t_best}", color=BAD)
    ax.set_xlabel("grey level"); ax.set_ylabel("number of pixels")
    ax2 = ax.twinx(); ax2.plot(np.arange(1, 255), within, color=INK, lw=1.8); ax2.set_ylabel("within-class variance")
    ax2.spines["top"].set_visible(False)
    ax.set_title("Otsu: try every t, keep the one with the smallest weighted sum of the two class variances", fontsize=11.5, loc="left")
    save(fig, "ip_otsu.png")


# 7. OpenCV hue scale ---------------------------------------------------------------------------
def hue_scale():
    h = np.linspace(0, 1, 360)
    bar = hsv_to_rgb(np.dstack([np.tile(h, (30, 1)), np.ones((30, 360)), np.ones((30, 360))]))
    fig, ax = plt.subplots(figsize=(13, 2.2))
    ax.imshow(bar, extent=[0, 180, 0, 6], aspect="auto")
    for val, name in [(0, "red"), (15, "orange"), (30, "yellow"), (60, "green"), (90, "cyan"), (120, "blue"), (150, "magenta"), (179, "red")]:
        ax.text(val, -0.6, f"{val}\n{name}", ha="center", va="top", fontsize=10)
    ax.set_yticks([]); ax.set_xticks([])
    ax.set_title("OpenCV 8-bit hue H = degrees / 2 → range 0…179. Red sits at BOTH ends: mask 0–10 and 170–179 and OR them.",
                 fontsize=11.5, loc="left")
    for s in ax.spines.values(): s.set_visible(False)
    save(fig, "ip_hue_scale.png")


if __name__ == "__main__":
    corr_conv(); mean_median(); sharpen(); morphology(); connectivity(); otsu(); hue_scale()
