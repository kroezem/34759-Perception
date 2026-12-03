"""Standardize, cluster, classify, run PCA and compute a surface normal."""
import numpy as np
from sklearn.cluster import DBSCAN, KMeans, MeanShift
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def pca_normal(neighborhood):
    # After centering, the least-variance principal direction is perpendicular to a planar
    # neighborhood. The sign of its eigenvector is not uniquely determined.
    centered=neighborhood-neighborhood.mean(axis=0)
    eig,U=np.linalg.eigh(centered.T@centered/(len(centered)-1))
    return U[:,0],eig  # eigh sorts ascending; normal sign is ambiguous


def iou_xyxy(a,b):
    ax,ay,az,aw=a;bx,by,bz,bw=b
    # Intersect the x/y intervals and clamp each overlap length at zero. Subtract the
    # intersection once when calculating union.
    area_inter=max(0,min(az,bz)-max(ax,bx))*max(0,min(aw,bw)-max(ay,by))
    union=(az-ax)*(aw-ay)+(bz-bx)*(bw-by)-area_inter
    return area_inter/union if union>0 else 0.


def run():
    rng=np.random.default_rng(2026)
    pts=np.vstack([rng.normal((-2,0),.14,(60,2)),rng.normal((2,0),.14,(60,2)), [[0,3.8]]])
    # Compare fixed-k centroid assignment, DBSCAN’s density and noise label (-1), and smooth-
    # density modes estimated by mean shift.
    k=KMeans(n_clusters=2,n_init=10,random_state=0).fit(pts)
    labels=DBSCAN(eps=.38,min_samples=5).fit_predict(pts)
    mean=MeanShift(bandwidth=.65,bin_seeding=False).fit(pts)
    print(f"K-means inertia {k.inertia_:.2f}, silhouette {silhouette_score(pts,k.labels_):.2f}; DBSCAN labels {np.unique(labels).tolist()}; mean-shift modes {len(mean.cluster_centers_)}")
    assert set(labels)=={-1,0,1} and labels[-1]==-1

    X,y=load_iris(return_X_y=True)
    # Stratify to preserve class proportions, and reserve the test split before any
    # preprocessing to avoid leakage.
    Xa,Xb,ya,yb=train_test_split(X,y,test_size=.25,stratify=y,random_state=41)
    for name,est in [("kNN",KNeighborsClassifier(5)),("linear SVM",SVC(kernel="linear",C=1)),
                     ("RBF SVM",SVC(kernel="rbf",C=2,gamma="scale"))]:
        # A training-only pipeline standardizes feature scales, compresses with PCA, then
        # fits the classifier. Its predict step reuses the fitted preprocessing.
        model=make_pipeline(StandardScaler(),PCA(n_components=3),est)
        score=accuracy_score(yb,model.fit(Xa,ya).predict(Xb))
        print(f"{name}, held-out accuracy {score:.3f}")
        assert score > .8

    # A horizontal plane has essentially no z variation, so the recovered normal is ±z; IoU also
    # has a known numeric check.
    plane=np.c_[rng.uniform(-1,1,(60,2)),np.full(60,.7)]
    n,eig=pca_normal(plane)
    print(f"Plane normal {n.round(3)} (sign ambiguous), eigenvalues {eig.round(4)}")
    assert abs(n[2])>.999 and np.isclose(iou_xyxy([0,0,4,4],[2,2,6,6]),1/7)


if __name__=="__main__":
    run()
