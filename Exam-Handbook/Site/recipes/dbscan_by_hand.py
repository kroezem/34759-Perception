# RECIPE: DBSCAN. Label every point core / border / noise BY HAND (count neighbours within eps, INCLUDING itself),
#         then sklearn DBSCAN (label -1 = noise) and Open3D cluster_dbscan
# Use when: "with eps = ... and MinPts = ..., which points are core / border / noise", "how many clusters",
#           "how many noise points", "what happens if eps grows / MinPts grows".
import numpy as np
from sklearn.cluster import DBSCAN
np.set_printoptions(suppress=True, precision=3)

# ============ INPUT ===================================================================
X = np.array([[0, 0], [0.5, 0], [0, 0.5], [0.5, 0.5], [1.3, 0.5],    # a dense blob + one point at its edge
              [4, 4], [4.4, 4], [4, 4.4], [4.4, 4.4],                 # a second blob
              [2.5, 2.5]], dtype=float)                               # a lonely point
eps, min_pts = 0.9, 4
# =====================================================================================

D = np.linalg.norm(X[:, None] - X[None], axis=2)
nbr = D <= eps                                   # neighbourhood INCLUDES the point itself (distance 0)
count = nbr.sum(axis=1)
core = count >= min_pts
border = ~core & (nbr & core[None, :]).any(axis=1)       # not core, but within eps of some core point
noise = ~core & ~border
for i, p in enumerate(X):
    kind = "CORE" if core[i] else ("border" if border[i] else "noise")
    print(f"point {i} {p}: {count[i]} points within eps (incl. itself) -> {kind}")

# clusters = connected groups of core points (core within eps of core), then attach border points
lab = -np.ones(len(X), int); c = 0
for i in np.where(core)[0]:
    if lab[i] >= 0:
        continue
    stack = [i]; lab[i] = c
    while stack:
        j = stack.pop()
        for k in np.where(nbr[j] & core)[0]:
            if lab[k] < 0:
                lab[k] = c; stack.append(k)
    c += 1
for i in np.where(border)[0]:
    cores = np.where(nbr[i] & core)[0]
    lab[i] = lab[cores[np.argmin(D[i, cores])]]           # closest core point's cluster
print("by hand labels:", lab, f"-> {c} clusters, {noise.sum()} noise points")

# ---- sklearn: min_samples counts the point itself, exactly like the slide's MinPts ---------
db = DBSCAN(eps=eps, min_samples=min_pts).fit(X)
print("sklearn labels:", db.labels_, " core indices:", db.core_sample_indices_)
print(f"clusters = {len(set(db.labels_)) - (1 if -1 in db.labels_ else 0)}, noise = {np.sum(db.labels_ == -1)}")

# ---- Open3D (the Week 6 exercise): labels -1 = noise as well --------------------------------
# labels = np.array(pcd.cluster_dbscan(eps=0.02, min_points=10))
# print(labels.max() + 1, "clusters,", np.sum(labels < 0), "noise points")
