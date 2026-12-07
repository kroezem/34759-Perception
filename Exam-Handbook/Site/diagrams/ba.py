"""Bundle adjustment Jacobian sparsity pattern (ch10). Run: ../.venv/bin/python diagrams/ba.py"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "images" / "diagrams"
A2, A1, INK, MUTED = "#2f6db5", "#e8833a", "#1d1f23", "#6b7280"
plt.rcParams.update({"font.size": 12, "figure.dpi": 130, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})

C, P = 3, 4
J = np.zeros((2 * C * P, 6 * C + 3 * P))
rows = []
for c in range(C):
    for p in range(P):
        r = 2 * (c * P + p); rows.append((r, c, p))
        J[r:r + 2, 6 * c:6 * c + 6] = 1
        J[r:r + 2, 6 * C + 3 * p:6 * C + 3 * p + 3] = 2
fig, ax = plt.subplots(figsize=(10, 7.5))
cmap = matplotlib.colors.ListedColormap(["white", A2, A1])
ax.imshow(J, cmap=cmap, aspect="auto", interpolation="nearest")
for x in np.arange(-0.5, J.shape[1], 1):
    ax.axvline(x, color="#e5e7eb", lw=0.4)
for y in np.arange(-0.5, J.shape[0], 1):
    ax.axhline(y, color="#e5e7eb", lw=0.4)
for c in range(1, C):
    ax.axvline(6 * c - 0.5, color=INK, lw=1)
ax.axvline(6 * C - 0.5, color=INK, lw=2.5)
for p in range(1, P):
    ax.axvline(6 * C + 3 * p - 0.5, color=INK, lw=1)
ax.set_xticks([6 * c + 2.5 for c in range(C)] + [6 * C + 3 * p + 1 for p in range(P)])
ax.set_xticklabels([f"pose {c + 1}\n(6)" for c in range(C)] + [f"pt {p + 1}\n(3)" for p in range(P)], fontsize=10)
ax.set_yticks([r + 0.5 for r, _, _ in rows]); ax.set_yticklabels([f"cam {c + 1} sees pt {p + 1}" for _, c, p in rows], fontsize=8.5)
ax.set_title("Bundle adjustment Jacobian: 3 cameras × 4 points. Blue = ∂residual/∂pose, orange = ∂residual/∂point,\n"
             f"white = 0. Each observation touches ONE pose block and ONE point block: {int((J > 0).sum())} of {J.size} entries are non-zero.",
             loc="left", fontsize=11)
fig.savefig(OUT / "ba_sparsity.png", facecolor="white"); print("wrote ba_sparsity.png")
