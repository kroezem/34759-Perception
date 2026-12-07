# RECIPE: mean shift. Kernel density estimate, one mean-shift step BY HAND (flat and Gaussian kernel),
#         following a point to its mode, and sklearn MeanShift with a bandwidth
# Use when: "where does the window move after one step", "which mode does this point converge to", "how many clusters
#           does mean shift find with bandwidth h", "what does increasing the bandwidth do".
import numpy as np
from sklearn.cluster import MeanShift, estimate_bandwidth
np.set_printoptions(suppress=True, precision=4)

# ============ INPUT ===================================================================
X = np.array([1.0, 2.0, 2.5, 3.0, 8.0, 8.5, 9.0, 9.5])    # 1D data (works the same for rows of an (N, d) array)
start = 1.0                                               # where the window starts
h = 2.0                                                   # bandwidth (window radius / kernel width)
# =====================================================================================

def kde(x, X, h):       # f_h(x) = 1/(n h) sum K((x - x_i)/h), Gaussian K(u) = exp(-u^2/2)/sqrt(2 pi)   (slide 29)
    u = (x - X) / h
    return np.sum(np.exp(-u ** 2 / 2) / np.sqrt(2 * np.pi)) / (len(X) * h)

print("density at 2.5 and at 5.5:", round(kde(2.5, X, h), 4), round(kde(5.5, X, h), 4), " (modes are the peaks)")

# ---- 1. ONE step, flat kernel: new centre = mean of the points inside the window ------------
inside = X[np.abs(X - start) <= h]
print(f"flat kernel: points within {h} of {start}: {inside} -> new centre = mean = {inside.mean():.4f}, "
      f"mean-shift vector = {inside.mean() - start:+.4f}")

# ---- 2. ONE step, Gaussian kernel: weighted mean, weight exp(-(x - x_i)^2 / (2 h^2)) ---------
w = np.exp(-((start - X) ** 2) / (2 * h ** 2))
print(f"gaussian kernel: weights {w}\n  -> new centre = sum(w x)/sum(w) = {np.sum(w * X) / np.sum(w):.4f}")

# ---- 3. Repeat until it stops moving: that point is a MODE ----------------------------------
for name, flat in [("flat", True), ("gaussian", False)]:
    m = start
    for it in range(200):
        w = (np.abs(X - m) <= h).astype(float) if flat else np.exp(-((m - X) ** 2) / (2 * h ** 2))
        m_new = np.sum(w * X) / np.sum(w)
        if abs(m_new - m) < 1e-6:
            break
        m = m_new
    print(f"{name}: starting at {start}, converged to mode {m:.4f} after {it} steps")

# ---- 4. sklearn MeanShift: FLAT kernel, bandwidth = radius; number of clusters comes out ------
for bw in [0.6, 2.0, 6.0]:
    ms = MeanShift(bandwidth=bw).fit(X.reshape(-1, 1))
    print(f"bandwidth {bw}: {len(ms.cluster_centers_)} clusters, centres {ms.cluster_centers_.ravel()}, labels {ms.labels_}")
print("-> small bandwidth = many clusters, large bandwidth = few (one big window covers everything)")
print("estimate_bandwidth suggests:", round(estimate_bandwidth(X.reshape(-1, 1), quantile=0.3), 4))
