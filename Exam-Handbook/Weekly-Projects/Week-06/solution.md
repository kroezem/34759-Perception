# Week 6 · Worked solution

[Brief](README.md) · [All weeks](../README.md) · [Instructor exercise solutions](Instructor-Solutions/README.md)

This guide is a worked adaptation for practice. It is not labeled as an instructor solution.

Scale or choose features intentionally before using a distance metric. Compare how k, bandwidth, and eps control which clusters merge. Record the count of DBSCAN noise points instead of treating -1 as another object. Fit regression with a design matrix; use a geometrically meaningful residual for point-to-plane problems. Validate with a controlled synthetic example before trying clouds where the true number of objects is unknown.

From `Handbook/`, run `python examples/12_clustering_classification.py` and `python examples/08_official_sample_numerical.py --question regression`.

[Clustering notes](../../Handbook/topics/07-clustering-regression.md)

**Use the project implementation, not the handbook's library baseline:** [manual_kmeans.py](manual_kmeans.py) implements k-means++ seeding, restarts, centroid updates, and silhouette-based selection using NumPy. Run `python manual_kmeans.py --bandwidth .6` for the controlled data; it selects three clusters. Supply `--points file.npy` or comma-separated rows for your own figures. If silhouette prefers the wrong split for your goal, inspect group shape and scale rather than picking k from inertia alone.

**Instructor code (searchable):** [Instructor-Solutions/code/](Instructor-Solutions/code/). These are plain `.py` copies of the exercise notebooks; the theory is in the [Handbook topics](../../Handbook/README.md#by-lecture-week).
