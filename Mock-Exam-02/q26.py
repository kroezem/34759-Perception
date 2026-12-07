import numpy as np
from sklearn.cluster import DBSCAN

rng = np.random.default_rng(20260226)
x = rng.permutation([0.0, 0.3, 0.6, 0.9, 1.8, 5.0])
X = np.column_stack((x, np.zeros_like(x)))


eps, min_pts = 0.95, 4

D = np.linalg.norm(X[:, None] - X[None], axis=2)
nbr = D <= eps                                   # neighbourhood INCLUDES the point itself (distance 0)
count = nbr.sum(axis=1)
core = count >= min_pts
border = ~core & (nbr & core[None, :]).any(axis=1)       # not core, but within eps of some core point
noise = ~core & ~border
for i, p in enumerate(X):
    kind = "CORE" if core[i] else ("border" if border[i] else "noise")
    print(f"point {i} {p}: {count[i]} points within eps (incl. itself) -> {kind}")

print(np.sum(core),np.sum(border),np.sum(noise))
