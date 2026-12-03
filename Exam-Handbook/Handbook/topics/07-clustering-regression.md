# 07 · Regression and clustering for point clouds

[Start](../README.md) · [Day index](../reference/day-index.md) · [Runnable clustering](../examples/12_clustering_classification.py) · [Regression from a dataset](../examples/08_official_sample_numerical.py)

**Source:** Day 11 3D Point Cloud Processing (Clustering and Regression) PDF pp. 10–16 and 18–50; regression sample exam notebook.

## Regression vs. clustering vs. classification

Regression predicts a continuous response (supervised), classification a discrete label from labeled training examples (supervised), and clustering groups unlabeled observations. For `y=ax+b`, design matrix `[x, ones]`. With polynomial regression, add columns `x**2,` etc.; the parameters still enter linearly. Center or scale predictors if the numeric range is awkward, and compare held-out performance as degree increases. Ordinary least squares on `z=f(x,y)` cannot represent a vertical surface; for a plane with noisy xyz, use the smallest PCA eigenvector as the unit normal, or use plane RANSAC before fitting if outliers dominate.

## Pick a clusterer

| Method | Set | What it optimizes or follows | Trap |
| --- | --- | --- | --- |
| K-means | k, initialization, feature scaling | Alternating nearest-center labels and centroid updates; minimizes within-cluster squared distance (inertia). | Assumes compact groups in the chosen metric, sensitive to scale/seeds/outliers; inertia always tends to fall with higher k. |
| Mean shift | kernel/bandwidth; initialization | Move each window center toward the local weighted mean, follow density modes, group attraction basins. | Small bandwidth fragments; large bandwidth merges; a noise point may become its own mode. |
| DBSCAN | eps, min_samples, metric | Starts from core points with sufficiently dense neighborhoods, expands density-connected groups. | Same density criterion struggles when densities vary; noise label -1; an in-range border point does not itself expand the cluster. |

**DBSCAN keywords:**

- **Core** = at least `min_samples` points in its ε-neighbourhood, **including itself** (sklearn). The slide words it "has more than MinPts within ε, including itself"; if a question hinges on exactly MinPts, use the definition the question states.
- **Border** = within ε of a core point but without enough neighbours to be core. It joins that cluster but does not expand it.
- **Noise** = neither (sklearn label `-1`).
- Two core groups merge through a chain of core points. A border point shared by two clusters is not proof that they merged.
- **Slide quiz (ε=1, MinPts=4):** **A = core** (5 points in its ball incl. itself), **B = border** (3 points, but inside A's ball), **C = noise** (2 points, no core nearby).

**Choose k:** use an elbow/held-out reasoning or silhouette when meaningful. For silhouette, `a` is mean distance within cluster, `b` smallest mean distance to a different cluster; `s=(b-a)/max(a,b)`. Near +1 means well separated; negative suggests another cluster is closer. Compare stable runs and plot by meaningful attributes.

**3D segmentation:** decide whether features are xyz, color, normals, or a weighted mix. Choosing scale in mixed feature space changes the metric. Points on the same object can be far apart in xyz and close in color (or vice versa). Select desired classes by geometry or other checks after clustering; integer cluster IDs do not identify semantic categories.

## Theory checklist

Formulas: [formula sheet §9](../reference/formulas.md#9-regression-and-clustering). Code: [cookbook, clustering](../reference/cookbook.md#clustering) and [regression](../reference/cookbook.md#regression-and-ransac).

- **ML taxonomy:** supervised (targets known): **regression** (numeric target), **classification** (nominal target). Unsupervised (targets unknown): **clustering** (group similar instances). Reinforcement learning: interact with a dynamic environment to reach a goal.
- **Why ML for perception:** create initial object hypotheses (e.g. input to pose estimation), abstract the scene representation.
- **Regression** assigns weights to the input variables so their weighted linear combination predicts the output. 1 input + 1 output → a line; n−1 inputs → an (n−1)-dimensional hyperplane in n-D space. Models: **linear regression** (f linear in the inputs) and **locally weighted regression** (many linear models fitted on small neighbourhoods). Evaluated with **MSE**. **Polynomial regression** adds dimensions `x², …, xⁿ`; choose the degree by **cross-validation**. On point clouds: line fitting, plane fitting, non-linear surfaces. With outliers use RANSAC (Week 6 Ex. 3 fits two walls of a laser scan with `RANSACRegressor`, the second on the first fit's outliers).
- **k-means:** partitions into k clusters minimising the **sum of squared Euclidean distances (distortion)** to the assigned centres. Requires k. Steps: random init → assign to nearest centre → recompute centroids → check convergence.
  - **Choosing k:** **elbow** (plot distortion vs k, pick where it stops decreasing rapidly) or **silhouette analysis** (+1 far from others, 0 on the boundary, −1 closer to another cluster). Avoid k with clusters scoring below the average, individual scores < 0, or big differences in cluster size (silhouette "thickness").
  - **Issues:** need to define k; result depends on initialisation (runs differ; may miss the global optimum); **only convex cluster shapes**; expensive as points and dimensions grow.
  - **Which feature space?** XYZ (3D), XYZRGB, XYZ+LUV, XYZ+HSV (6D), or more (gradients, texture…). Week 6 instructor code clusters a cube by xyz, by normals (faces separate cleanly), and by xyz+normals.
- **Mean shift** (Comaniciu & Meer 2002): finds the **modes** of a density from samples, a density hill-climbing algorithm. Kernel density estimate (Gaussian kernel typical) with bandwidth h. Algorithm: choose kernel and bandwidth → for each point: centre a window → compute the mean of the data in the window → move the window to the mean → repeat to convergence → points whose trajectories end at the same mode form one cluster (**attraction basin**). **No need to set the number of clusters**, but you must choose bandwidth (and kernel). Image segmentation: features per pixel (colour, gradients, texture) with feature kernel Kf and spatial kernel Ks; merge windows within Kf and Ks.
- **DBSCAN** (Ester 1996): density-based, so clusters are maximal sets of **density-connected** points and can have **arbitrary shape**. Dense region = ε-ball holds ≥ MinPts. Density edge between two core points within ε; density-connected = joined by a path of such edges. Algorithm: label core/border/noise → eliminate noise → each unassigned core point starts a cluster with all points density-connected to it → assign border points to the closest core point's cluster. **Pros:** non-convex shapes, no k needed, resistant to noise (noise points left unassigned, which is not necessarily bad). **Cons:** must set ε and MinPts; **struggles with varying densities**.
- **Application (slide):** pothole detection on road point clouds.
