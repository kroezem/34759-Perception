# RECIPE: k-means. One iteration BY HAND (assign -> recompute centroids), the full loop, distortion J,
#         sklearn KMeans (inertia_), choosing k with the elbow method and silhouette scores
# Use when: "after one iteration, where are the centres", "which cluster is point p assigned to", "distortion / SSE",
#           "how many clusters (elbow / silhouette)", "cluster a point cloud on xyz / xyz + normals / xyz + colour".
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples
np.set_printoptions(suppress=True, precision=4)

# ============ INPUT ===================================================================
X = np.array([[1.0, 1.0], [1.5, 2.0], [3.0, 4.5], [5.0, 7.0], [3.5, 5.0], [4.5, 5.0], [3.5, 4.5]])
centres = np.array([[1.0, 1.0], [5.0, 7.0]])    # initial centres (given in the question, or random points)
# =====================================================================================

def assign(X, C):
    d = np.linalg.norm(X[:, None, :] - C[None, :, :], axis=2)    # distance of every point to every centre
    return d, d.argmin(axis=1)

# ---- 1. ONE iteration by hand -----------------------------------------------------------
d, lab = assign(X, centres)
print("distances (row = point, column = centre):\n", d)
print("step 2 assignment:", lab)
new = np.array([X[lab == k].mean(axis=0) for k in range(len(centres))])   # step 3: centroid of each cluster
print("step 3 new centres:\n", new)

# ---- 2. Loop until the assignment stops changing ------------------------------------------
C = centres.copy()
for it in range(100):
    _, lab = assign(X, C)
    C_new = np.array([X[lab == k].mean(axis=0) for k in range(len(C))])
    if np.allclose(C_new, C):
        break
    C = C_new
J = sum(np.sum((X[lab == k] - C[k]) ** 2) for k in range(len(C)))      # distortion = sum of SQUARED distances
print(f"converged after {it} updates: labels {lab}, centres\n{C}\ndistortion J = {J:.4f}")

# ---- 3. sklearn: same thing. init can be an array of starting centres (n_init=1 then) -------
km = KMeans(n_clusters=2, init=centres, n_init=1).fit(X)
print("sklearn labels", km.labels_, " centres\n", km.cluster_centers_, f"\ninertia_ (= distortion J) = {km.inertia_:.4f}")
print("predict a new point (4, 4) ->", km.predict([[4.0, 4.0]]))

# ---- 4. Choosing k: elbow (distortion vs k) and silhouette --------------------------------
rng = np.random.default_rng(1)
blobs = np.vstack([rng.normal(m, 0.5, (40, 2)) for m in ([0, 0], [4, 0], [2, 4])])   # 3 true clusters
for k in range(2, 7):
    m = KMeans(n_clusters=k, n_init=10, random_state=0).fit(blobs)
    s = silhouette_samples(blobs, m.labels_)
    print(f"k={k}: distortion {m.inertia_:8.2f}   mean silhouette {silhouette_score(blobs, m.labels_):.3f}   "
          f"points with negative silhouette {np.sum(s < 0)}")
print("-> elbow: where the distortion stops dropping fast. silhouette: pick the HIGHEST mean score (here k = 3)")
print("   silhouette s = (b - a) / max(a, b); a = mean distance to own cluster, b = mean distance to nearest other cluster")

# ---- 5. Feature space for a point cloud: stack columns, scale them so they matter equally ----
# xyz = np.asarray(pcd.points); normals = np.asarray(pcd.normals); rgb = np.asarray(pcd.colors)
# features = np.hstack([xyz, w * normals])     # w weights the normals against the positions (exercise used w = 5)
# labels = KMeans(n_clusters=6, n_init=10, random_state=0).fit_predict(features)
