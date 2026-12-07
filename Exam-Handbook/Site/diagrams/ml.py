"""Diagrams for clustering & regression (ch07) and classification, PCA & detection (ch09).
Run: ../.venv/bin/python diagrams/ml.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_moons
from sklearn.metrics import silhouette_score
from sklearn.svm import SVC

OUT = Path(__file__).resolve().parents[1] / "images" / "diagrams"
OUT.mkdir(parents=True, exist_ok=True)
A1, A2, GOOD, BAD, INK, MUTED, WARN = "#e8833a", "#2f6db5", "#2e9e5b", "#d23b2f", "#1d1f23", "#6b7280", "#d9a400"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 130, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})


def save(fig, name):
    fig.savefig(OUT / name, facecolor="white"); plt.close(fig); print("wrote", name)


def taxonomy():
    fig, ax = plt.subplots(figsize=(13, 4.6)); ax.axis("off"); ax.set_xlim(0, 13); ax.set_ylim(0, 4.6)

    def box(x, y, w, t, sub, c):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - 0.45), w, 0.9, boxstyle="round,pad=0.04", fc="white", ec=c, lw=2))
        ax.text(x, y + 0.1, t, ha="center", va="center", weight="bold", color=c, fontsize=12.5)
        ax.text(x, y - 0.22, sub, ha="center", va="center", fontsize=9.5, color=MUTED)

    box(6.5, 4.0, 3, "Machine learning", "", INK)
    tops = [(2.3, "Supervised", "targets KNOWN (labels)", A2), (6.5, "Unsupervised", "targets UNKNOWN", A1), (10.7, "Reinforcement", "act, get reward", MUTED)]
    for x, t, s, c in tops:
        box(x, 2.6, 3.2, t, s, c); ax.plot([6.5, x], [3.55, 3.05], color=INK, lw=1.2)
    leaves = [(1.0, "Regression", "target is a NUMBER\nline / plane fit, depth", A2, 2.3), (3.6, "Classification", "target is a CLASS\nk-NN, SVM (ch 09)", A2, 2.3),
              (6.5, "Clustering", "group similar points\nk-means, mean shift, DBSCAN", A1, 6.5)]
    for x, t, s, c, px in leaves:
        ax.add_patch(FancyBboxPatch((x - 1.25, 0.35), 2.5, 1.2, boxstyle="round,pad=0.04", fc="white", ec=c, lw=2))
        ax.text(x, 1.25, t, ha="center", weight="bold", color=c); ax.text(x, 0.6, s, ha="center", fontsize=9.5, color=MUTED)
        ax.plot([px, x], [2.15, 1.6], color=INK, lw=1.2)
    save(fig, "ml_taxonomy.png")


def regression():
    x = np.array([0.0, 1, 2, 3]); y = np.array([1.0, 3, 4, 6]); b, c = 1.6, 1.1
    rng = np.random.default_rng(0); xs = np.linspace(-3, 3, 18); ys = 0.5 * xs ** 2 - xs + 1 + rng.normal(0, 0.5, xs.size)
    fig, axs = plt.subplots(1, 4, figsize=(18, 4.4)); fig.subplots_adjust(wspace=0.35)
    ax = axs[0]; ax.plot(x, y, "o", color=INK, ms=8, zorder=3); xx = np.linspace(-0.3, 3.3, 2); ax.plot(xx, b * xx + c, color=A2, lw=2.5)
    for xi, yi in zip(x, y):
        ax.plot([xi, xi], [yi, b * xi + c], color=BAD, lw=2); ax.text(xi + 0.07, (yi + b * xi + c) / 2, f"{yi - b * xi - c:+.1f}", color=BAD, fontsize=10)
    ax.set_title("LINEAR: y = 1.6x + 1.1\nred = residuals t − y\nMSE = mean(red²) = 0.05", loc="left", fontsize=11)
    xf = np.linspace(-3.2, 3.2, 300)
    for ax, deg, t, col in [(axs[1], 1, "degree 1: UNDERFIT\n(a line cannot bend)", BAD), (axs[2], 2, "degree 2: GOOD\n(lowest cross-validated MSE)", GOOD),
                            (axs[3], 12, "degree 12: OVERFIT\n(tiny training error, wild between points)", BAD)]:
        ax.plot(xs, ys, "o", color=INK, ms=5)
        V = np.vander(xs, deg + 1); coef = np.linalg.lstsq(V, ys, rcond=None)[0]
        ax.plot(xf, np.vander(xf, deg + 1) @ coef, color=col, lw=2.2); ax.set_ylim(-1.5, 9); ax.set_title(t, loc="left", fontsize=11)
    for ax in axs:
        ax.set_xticks([]); ax.set_yticks([])
    fig.text(0.01, -0.03, "Polynomial regression = linear regression on the extra columns [x, x², …, xⁿ]; choose n by cross-validation (slide 15).", fontsize=11, color=MUTED)
    save(fig, "ml_regression.png")


def kmeans_steps():
    X = np.array([[1.0, 1.0], [1.5, 2.0], [3.0, 4.5], [5.0, 7.0], [3.5, 5.0], [4.5, 5.0], [3.5, 4.5]])
    C0 = np.array([[1.0, 1.0], [5.0, 7.0]]); cols = [A2, A1]
    lab = np.linalg.norm(X[:, None] - C0[None], axis=2).argmin(1)
    C1 = np.array([X[lab == k].mean(0) for k in range(2)])
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, t in zip(axs, ["Step 1: k = 2 initial centres (★)", "Step 2: assign each point to the NEAREST centre",
                           "Step 3: move each centre to the MEAN of its points\n(then repeat 2–3 until nothing changes)"]):
        ax.set_xlim(0, 6); ax.set_ylim(0, 8); ax.set_aspect("equal"); ax.set_title(t, loc="left", fontsize=11)
    axs[0].plot(X[:, 0], X[:, 1], "o", color=MUTED, ms=9)
    for k in range(2):
        axs[0].plot(*C0[k], "*", ms=22, color=cols[k], mec=INK)
    for i, p in enumerate(X):
        axs[1].plot(*p, "o", ms=9, color=cols[lab[i]]); axs[1].plot([p[0], C0[lab[i], 0]], [p[1], C0[lab[i], 1]], color=cols[lab[i]], lw=0.8, alpha=0.6)
        axs[2].plot(*p, "o", ms=9, color=cols[lab[i]])
    for k in range(2):
        axs[1].plot(*C0[k], "*", ms=22, color=cols[k], mec=INK)
        axs[2].plot(*C0[k], "*", ms=16, color="white", mec=cols[k]); axs[2].plot(*C1[k], "*", ms=22, color=cols[k], mec=INK)
        axs[2].annotate("", xy=C1[k], xytext=C0[k], arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.5))
        axs[2].text(C1[k][0] + 0.2, C1[k][1] - 0.6, f"({C1[k][0]:.2f}, {C1[k][1]:.2f})", fontsize=10)
    save(fig, "ml_kmeans_steps.png")


def elbow():
    rng = np.random.default_rng(1)
    blobs = np.vstack([rng.normal(m, 0.5, (40, 2)) for m in ([0, 0], [4, 0], [2, 4])])
    ks = range(1, 8); J = []; S = []
    for k in ks:
        m = KMeans(n_clusters=k, n_init=10, random_state=0).fit(blobs); J.append(m.inertia_)
        S.append(silhouette_score(blobs, m.labels_) if k > 1 else np.nan)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    axs[0].scatter(*blobs.T, s=12, color=INK); axs[0].set_title("data (3 blobs)", loc="left"); axs[0].set_aspect("equal")
    axs[1].plot(list(ks), J, "o-", color=A2, lw=2); axs[1].plot(3, J[2], "o", ms=16, mfc="none", mec=BAD, mew=2.5)
    axs[1].annotate("ELBOW: after k = 3 the\ndistortion stops falling fast", (3, J[2]), (4, J[0] * 0.6), arrowprops=dict(arrowstyle="->"), fontsize=10.5)
    axs[1].set_xlabel("k"); axs[1].set_ylabel("distortion J (inertia_)"); axs[1].set_title("Elbow method", loc="left")
    axs[2].bar(list(ks), S, color=[GOOD if k == 3 else MUTED for k in ks]); axs[2].set_xlabel("k"); axs[2].set_ylabel("mean silhouette")
    axs[2].set_title("Silhouette: pick the HIGHEST", loc="left"); axs[2].set_ylim(0, 1)
    save(fig, "ml_elbow_silhouette.png")


def nonconvex():
    X, _ = make_moons(300, noise=0.06, random_state=0)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    km = KMeans(2, n_init=10, random_state=0).fit_predict(X); db = DBSCAN(eps=0.2, min_samples=5).fit_predict(X)
    axs[0].scatter(*X.T, c=[A2 if l == 0 else A1 for l in km], s=14); axs[0].set_title("k-means (k = 2): cuts straight across;\nclusters are CONVEX (Voronoi cells)", loc="left", fontsize=11)
    axs[1].scatter(*X.T, c=[MUTED if l < 0 else (A2 if l == 0 else A1) for l in db], s=14); axs[1].set_title("DBSCAN: follows the density;\nany shape, no k needed", loc="left", fontsize=11)
    for ax in axs:
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    save(fig, "ml_kmeans_vs_dbscan.png")


def meanshift():
    X = np.array([1.0, 2.0, 2.5, 3.0, 8.0, 8.5, 9.0, 9.5]); h = 2.0
    xs = np.linspace(-2, 13, 400)
    f = np.array([np.sum(np.exp(-((x - X) / h) ** 2 / 2)) for x in xs]) / (len(X) * h * np.sqrt(2 * np.pi))
    fig, ax = plt.subplots(figsize=(13, 4.3))
    ax.plot(xs, f, color=A2, lw=2.5, label="kernel density estimate f_h(x)")
    ax.plot(X, np.zeros_like(X), "|", ms=25, mew=3, color=INK, label="data points")
    m = 1.0; path = [m]
    for _ in range(12):
        w = np.exp(-((m - X) ** 2) / (2 * h ** 2)); m = np.sum(w * X) / np.sum(w); path.append(m)
    fy = lambda x: np.sum(np.exp(-((x - X) / h) ** 2 / 2)) / (len(X) * h * np.sqrt(2 * np.pi))
    for a, b in zip(path[:3], path[1:4]):
        ax.annotate("", xy=(b, fy(b)), xytext=(a, fy(a)), arrowprops=dict(arrowstyle="-|>", color=BAD, lw=2))
    ax.plot(path[0], fy(path[0]), "o", color=BAD, ms=9); ax.text(path[0] - 0.4, fy(path[0]) + 0.006, "start", color=BAD)
    for mode in [2.2, 8.75]:
        ax.axvline(mode, color=GOOD, ls="--"); ax.text(mode + 0.15, f.max() * 1.02, "mode", color=GOOD, weight="bold")
    ax.axvspan(-2, 5.4, color=A2, alpha=0.06); ax.axvspan(5.4, 13, color=A1, alpha=0.06)
    ax.text(0.2, f.max() * 0.45, "attraction basin 1\n→ cluster 1", fontsize=10.5, color=A2); ax.text(10.4, f.max() * 0.45, "attraction basin 2\n→ cluster 2", fontsize=10.5, color=A1)
    ax.set_yticks([]); ax.legend(loc=(0.36, 0.55), fontsize=10); ax.set_title("Mean shift = hill climbing on the density: each window moves to the mean of the points it covers", loc="left", fontsize=11.5)
    save(fig, "ml_meanshift.png")


def dbscan_types():
    pts = {"A": (2.0, 2.0), "B": (1.2, 2.3), "p1": (2.5, 2.6), "p2": (2.2, 1.3), "p3": (2.7, 1.6), "p4": (0.4, 2.7), "C": (4.3, 4.0)}
    names = list(pts); P = np.array([pts[n] for n in names]); eps, mp = 1.0, 4
    D = np.linalg.norm(P[:, None] - P[None], axis=2); cnt = (D <= eps).sum(1); core = cnt >= mp
    border = ~core & ((D <= eps) & core[None]).any(1)
    fig, ax = plt.subplots(figsize=(12, 5.6)); ax.set_aspect("equal")
    for n, c, ls in [("A", GOOD, "-"), ("B", WARN, "-"), ("C", BAD, "--")]:
        ax.add_patch(Circle(pts[n], eps, fill=False, ec=c, lw=2, ls=ls))
    for i, n in enumerate(names):
        col = GOOD if core[i] else (WARN if border[i] else BAD)
        ax.plot(*P[i], "o", ms=13, color=col, mec=INK)
        ax.text(P[i][0] + 0.12, P[i][1] + 0.12, f"{n} ({cnt[i]})", weight="bold" if n in "ABC" else "normal", fontsize=10.5)
    txt = ("Number in brackets = points within ε of it, INCLUDING itself.\n\n"
           "A: 5 ≥ MinPts → CORE (green)\n\n"
           "B: 3 < MinPts, but B is inside the circle of\n    core point A → BORDER (yellow)\n"
           "p1, p2, p3: same, border points of A\n\n"
           "p4: 2 points; its only neighbour B is not core\n    → NOISE (red)\n"
           "C: only itself, no core point nearby → NOISE\n\n"
           "Result: 1 cluster {A, B, p1, p2, p3}, 2 noise points")
    ax.text(5.6, 4.6, txt, va="top", fontsize=10.5, bbox=dict(fc="#f6f7f9", ec=MUTED))
    ax.set_xlim(-0.8, 10.5); ax.set_ylim(0.0, 5.2); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"DBSCAN with ε = {eps:g}, MinPts = {mp}: circles have radius ε", loc="left")
    save(fig, "ml_dbscan_types.png")


def pca_axes():
    rng = np.random.default_rng(3)
    X = rng.multivariate_normal([3, 2], [[3, 1.6], [1.6, 1.3]], 120)
    mu = X.mean(0); vals, vecs = np.linalg.eigh(np.cov(X.T)); vals, vecs = vals[::-1], vecs[:, ::-1]
    vecs = vecs * np.sign(vecs[0])  # make both arrows point to +x for readability (the sign of an eigenvector is arbitrary)
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    ax = axs[0]; ax.scatter(*X.T, s=12, color=MUTED); ax.set_aspect("equal")
    for i, (c, n) in enumerate([(BAD, "PC1"), (A2, "PC2")]):
        v = vecs[:, i] * 2 * np.sqrt(vals[i]); ax.annotate("", xy=mu + v, xytext=mu, arrowprops=dict(arrowstyle="-|>", color=c, lw=3))
        ax.text(*(mu + v * 1.15 + np.array([-3.2, 0.5] if i == 0 else [0.1, -1.0])), f"{n}: λ = {vals[i]:.2f}\n({vals[i] / vals.sum():.0%} of variance)", color=c, weight="bold", fontsize=10.5,
                bbox=dict(fc="white", ec=c, alpha=0.9))
    ax.plot(*mu, "k+", ms=14, mew=2); ax.set_title("eigenvectors of the covariance = new axes;\neigenvalue = variance along that axis", loc="left", fontsize=11)
    Y = (X - mu) @ vecs
    axs[1].scatter(Y[:, 0], np.zeros(len(Y)), s=14, color=BAD); axs[1].scatter(Y[:, 0], Y[:, 1] - 3, s=8, color=MUTED)
    axs[1].text(Y[:, 0].min(), 0.4, "projected onto PC1 only: 1 number per sample", color=BAD, fontsize=10.5)
    axs[1].text(Y[:, 0].min(), -1.4, "same data in PC coordinates (rotated, centred)", color=MUTED, fontsize=10.5)
    axs[1].set_yticks([]); axs[1].set_ylim(-5.5, 1.5); axs[1].set_title("dimensionality reduction 2 → 1: drop PC2\n(loses only the small variance)", loc="left", fontsize=11)
    save(fig, "ml_pca_axes.png")


def knn():
    rng = np.random.default_rng(5)
    R = rng.normal([2, 2], 0.9, (12, 2)); B = rng.normal([4.5, 4], 0.9, (12, 2)); q = np.array([3.3, 3.0])
    X = np.vstack([R, B]); y = np.r_[np.zeros(12), np.ones(12)]
    d = np.linalg.norm(X - q, axis=1); o = np.argsort(d)
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    for ax, k in zip(axs, [3, 7]):
        ax.scatter(*R.T, color=BAD, s=40); ax.scatter(*B.T, color=A2, s=40)
        ax.add_patch(Circle(q, d[o[k - 1]] + 0.03, fill=False, ls="--", ec=INK))
        for i in o[:k]:
            ax.plot([q[0], X[i, 0]], [q[1], X[i, 1]], color=INK, lw=0.8)
        nr = int(np.sum(y[o[:k]] == 0)); nb = k - nr
        ax.plot(*q, "o", ms=12, color="black")
        ax.set_title(f"k = {k}: {nr} red, {nb} blue → {'RED' if nr > nb else 'BLUE'}\np(red) = {nr}/{k}, p(blue) = {nb}/{k}", loc="left", fontsize=11)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    save(fig, "ml_knn.png")


def svm_margin():
    X = np.array([[1, 1], [2, 1], [1, 2], [3, 3], [4, 3], [3, 4], [0.5, 0.3], [4.2, 4.4]], float)
    y = np.array([-1, -1, -1, 1, 1, 1, -1, 1])
    s = SVC(kernel="linear", C=1e6).fit(X, y); w = s.coef_[0]; b = s.intercept_[0]
    fig, ax = plt.subplots(figsize=(8, 6.2)); xx = np.linspace(-0.5, 5, 2)
    for off, ls, lab in [(0, "-", "h(x) = wᵀx + b = 0  (decision boundary)"), (1, "--", "wᵀx + b = +1"), (-1, "--", "wᵀx + b = −1")]:
        ax.plot(xx, (off - b - w[0] * xx) / w[1], ls, color=INK, lw=2 if off == 0 else 1.2, label=lab)
    ax.scatter(*X[y < 0].T, color=BAD, s=60, label="class −1"); ax.scatter(*X[y > 0].T, color=A2, s=60, label="class +1")
    ax.scatter(*s.support_vectors_.T, s=260, facecolors="none", edgecolors=GOOD, linewidths=2.5, label="support vectors")
    nw = np.linalg.norm(w); x0 = np.array([2.6, 1.6])                                  # near the boundary
    x0 = x0 - (w @ x0 + b) * w / nw ** 2
    ax.annotate("", xy=x0 + w / nw ** 2, xytext=x0 - w / nw ** 2, arrowprops=dict(arrowstyle="<->", color=GOOD, lw=2.5))
    ax.text(3.35, 1.45, f"margin\n= 2/‖w‖ = {2 / nw:.2f}", color=GOOD, weight="bold")
    xw = x0 + np.array([-1.6, 1.6]); xw = xw - (w @ xw + b) * w / nw ** 2
    ax.annotate("", xy=xw + w / nw * 0.8, xytext=xw, arrowprops=dict(arrowstyle="-|>", color=A1, lw=2.5))
    ax.text(*(xw + w / nw * 0.85 + np.array([0.05, 0.05])), "w (perpendicular\nto the boundary)", color=A1, weight="bold")
    ax.set_xlim(-0.5, 5); ax.set_ylim(-0.5, 5); ax.set_aspect("equal"); ax.legend(fontsize=9, loc="upper left", bbox_to_anchor=(1.02, 1))
    ax.set_title("SVM: the widest street between the classes;\nonly the circled points (support vectors) decide it", loc="left", fontsize=11)
    save(fig, "ml_svm_margin.png")


def kernel_trick():
    x = np.array([-3, -2.5, -2, 2, 2.5, 3, -0.8, -0.3, 0.2, 0.7, 1.0]); y = np.array([1] * 6 + [0] * 5)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    axs[0].scatter(x, np.zeros_like(x), c=[A2 if t else BAD for t in y], s=70); axs[0].set_yticks([])
    axs[0].set_title("1D: no single threshold separates red from blue", loc="left", fontsize=11)
    axs[1].scatter(x, x ** 2, c=[A2 if t else BAD for t in y], s=70); axs[1].axhline(2.5, color=INK, ls="--")
    axs[1].set_xlabel("x"); axs[1].set_ylabel("x²"); axs[1].set_title("map x → (x, x²): now a straight line separates them\n(a kernel does this implicitly: polynomial, RBF)", loc="left", fontsize=11)
    save(fig, "ml_kernel_trick.png")


def iou_nms():
    fig, axs = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [1, 1.6]})
    ax = axs[0]; ax.add_patch(Rectangle((0, 0), 4, 4, fc=A2, alpha=0.35, ec=A2, lw=2)); ax.add_patch(Rectangle((2, 2), 4, 4, fc=A1, alpha=0.35, ec=A1, lw=2))
    ax.add_patch(Rectangle((2, 2), 2, 2, fc="none", ec=INK, lw=2.5, hatch="//"))
    ax.text(0.3, 0.4, "A (4×4 = 16)", color=A2, weight="bold"); ax.text(3.6, 5.4, "B (4×4 = 16)", color=A1, weight="bold"); ax.text(2.2, 3.0, "A∩B\n= 4", weight="bold")
    ax.set_xlim(-0.5, 6.5); ax.set_ylim(-0.5, 6.5); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("IoU = area(A∩B) / area(A∪B) = 4 / (16 + 16 − 4) = 0.14", loc="left", fontsize=11)
    ax = axs[1]; ax.set_xlim(0, 175); ax.set_ylim(110, 0); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    boxes = [((10, 10, 50, 50), 0.9, True), ((12, 14, 50, 50), 0.75, False), ((15, 8, 50, 52), 0.6, False), ((60, 60, 40, 40), 0.8, True), ((62, 58, 40, 40), 0.5, False)]
    notes = {0.9: "0.90 highest → KEEP", 0.8: "0.80 no big overlap with 0.90 → KEEP", 0.75: "0.75 IoU 0.79 with 0.90 → drop",
             0.6: "0.60 IoU 0.79 with 0.90 → drop", 0.5: "0.50 IoU 0.82 with 0.80 → drop"}
    for k, ((x, y, w, h), sc, keep) in enumerate(sorted(boxes, key=lambda b: -b[1])):
        c = GOOD if keep else BAD
        ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=c, lw=3 if keep else 1.3, ls="-" if keep else "--"))
        ty = 8 + k * 20
        ax.text(112, ty, notes[sc], color=c, fontsize=9.5, weight="bold" if keep else "normal", va="center")
        ax.plot([x + w, 111], [y + 3, ty], color=c, lw=0.6)
    ax.set_title("NMS (IoU threshold 0.5): keep the best box (green),\ndrop the overlapping weaker ones (red dashed), repeat", loc="left", fontsize=11)
    save(fig, "ml_iou_nms.png")


def shape_features():
    fig, ax = plt.subplots(figsize=(11, 3.6))
    cats = [("LINEAR\npole, wire, trunk", [1, 0.02, 0.01], BAD), ("PLANAR\nroad, facade, roof", [1, 0.9, 0.02], A2), ("SCATTERED\nvegetation, noise", [1, 0.9, 0.8], GOOD)]
    for i, (t, v, c) in enumerate(cats):
        ax.bar(np.arange(3) + i * 4, v, color=c); ax.text(i * 4 + 1, 1.12, t, ha="center", color=c, weight="bold", fontsize=11)
    ax.set_xticks([j + i * 4 for i in range(3) for j in range(3)]); ax.set_xticklabels(["λ1", "λ2", "λ3"] * 3); ax.set_ylim(0, 1.45); ax.set_yticks([])
    ax.set_title("Eigenvalues of a neighbourhood's covariance (largest = 1): one big → line, two big → plane, three similar → blob", loc="left", fontsize=11)
    save(fig, "ml_shape_features.png")


if __name__ == "__main__":
    taxonomy(); regression(); kmeans_steps(); elbow(); nonconvex(); meanshift(); dbscan_types()
    pca_axes(); knn(); svm_margin(); kernel_trick(); iou_nms(); shape_features()
