"""Lloyd k-means from scratch, k selection by silhouette, optional mean shift."""
import argparse
from pathlib import Path
import numpy as np


def dist2(X,C):
    # Broadcast N samples against K centers and sum over feature dimensions to get one squared
    # distance per sample–center pair.
    return ((X[:,None]-C[None])**2).sum(-1)


def kmeans(X,k,seed=0,steps=80):
    rng=np.random.default_rng(seed)
    centers=[X[rng.integers(len(X))]]
    # K-means++ samples proportional to squared distance from the closest seed, spreading the
    # initial centers. Identical remaining coordinates offer no new distinct seed.
    while len(centers)<k:
        d=dist2(X,np.asarray(centers)).min(1)
        if not d.sum(): raise ValueError("Too many clusters for unique points")
        centers.append(X[rng.choice(len(X),p=d/d.sum())])
    centers=np.asarray(centers)
    for _ in range(steps):
        ds=dist2(X,centers)
        # Alternate assignment and centroid updates. A cluster with no assigned points is
        # moved to the currently worst represented sample.
        labels=ds.argmin(1)
        update=np.array([X[labels==j].mean(0) if np.any(labels==j) else X[ds.min(1).argmax()] for j in range(k)])
        if np.allclose(update,centers): break
        centers=update
    # After the loop recalculate labels and SSE against the final centers rather than a stale
    # assignment.
    ds=dist2(X,centers)
    return centers, ds.argmin(1), float(ds.min(1).sum())


def silhouette(D, labels):
    result=[]
    tags=np.unique(labels)
    # Silhouette compares average within-group distance a to the closest other group's mean
    # distance b. Singletons receive zero.
    for i,c in enumerate(labels):
        own=np.flatnonzero(labels==c)
        if len(own)==1 or len(tags)<2:
            result.append(0.);continue
        a=D[i,own].sum()/(len(own)-1)
        b=min(D[i,labels==j].mean() for j in tags if j!=c)
        result.append((b-a)/max(a,b) if max(a,b)>0 else 0.)
    return float(np.mean(result))


def mean_shift(X,bandwidth,steps=70):
    moved=X.copy()
    for _ in range(steps):
        # A uniform kernel takes all neighbors inside bandwidth and moves each candidate to
        # their mean; nearby final centers indicate the same density mode.
        groups=dist2(moved,X)<=bandwidth**2
        updated=(groups@X)/groups.sum(1,keepdims=True)
        if np.linalg.norm(updated-moved,axis=1).max()<1e-5: break
        moved=updated
    modes=[]
    for p in moved:
        if not any(np.linalg.norm(p-q)<bandwidth/2 for q in modes): modes.append(p)
    return np.asarray(modes)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--points",type=Path,help="Local .npy or comma-separated numeric matrix.")
    p.add_argument("--max-k",type=int,default=6)
    p.add_argument("--bandwidth",type=float,help="Also run the mean-shift challenge.")
    a=p.parse_args()
    rng=np.random.default_rng(42)
    X=(np.load(a.points) if a.points.suffix==".npy" else np.loadtxt(a.points,delimiter=",")) if a.points else np.vstack(
        [rng.normal(c,.14,(80,2)) for c in [(-2,0),(2,0),(0,3)]])
    if X.ndim!=2 or len(X)<3 or not np.isfinite(X).all(): p.error("Expected finite 2D array, one point per row.")
    # Cap the sample because the pairwise distance matrix is quadratic. Use the same seeded
    # sample to compare different candidate k values.
    idx=rng.choice(len(X),min(700,len(X)),replace=False)
    sample=X[idx]
    D=np.sqrt(dist2(sample,sample))
    candidates=[]
    for k in range(2,min(a.max_k+1,len(sample))):
        # Compare six initializations at each k by SSE, then use silhouette across k because
        # raw SSE systematically rewards extra centers.
        centers,labels,j=min((kmeans(sample,k,seed) for seed in range(6)),key=lambda t:t[2])
        score=silhouette(D,labels)
        candidates.append((score,k))
        print(f"k={k}: SSE={j:.4g} silhouette={score:.4f}")
    if not candidates: p.error("Set --max-k to at least 2.")
    k=max(candidates)[1]
    print("Selected k:",k)
    if a.points is None: assert k==3
    if a.bandwidth:
        if a.bandwidth<=0: p.error("Bandwidth must be positive.")
        print("Mean-shift modes:",len(mean_shift(sample,a.bandwidth)))
