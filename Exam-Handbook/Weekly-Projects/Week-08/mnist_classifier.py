"""Classify actual MNIST from a local NPZ; default uses offline smoke-test digits."""
import argparse
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def load(path):
    # Use the provided MNIST split and numeric arrays only. The bundled 8×8 digits fallback is a
    # smoke test, not an MNIST performance claim.
    if path:
        with np.load(path,allow_pickle=False) as d:
            xa,ya,xb,yb=(d[k] for k in ("x_train","y_train","x_test","y_test"))
    else:
        xa,xb,ya,yb=train_test_split(*load_digits(return_X_y=True),test_size=.25,
                                     random_state=17,stratify=load_digits().target)
    # Flatten each image into one feature row, and flatten labels into one target per sample.
    return xa.reshape(len(xa),-1),ya.ravel(),xb.reshape(len(xb),-1),yb.ravel()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mnist",type=Path,help="Local MNIST .npz with x_train/y_train/x_test/y_test.")
    p.add_argument("--train-limit",type=int,default=12000,help="Speed cap. Set 0 for all examples.")
    a=p.parse_args()
    X,Y,U,V=load(a.mnist)
    # Subsample only the training data for speed, preserving class mix and leaving held-out
    # examples untouched.
    if 0<a.train_limit<len(X):
        X,_,Y,_=train_test_split(X,Y,train_size=a.train_limit,stratify=Y,random_state=17)
    # Fit scaler, PCA, and SVM together on training data to prevent leakage. Cap PCA by
    # available features and sample rank.
    m=make_pipeline(StandardScaler(),PCA(n_components=min(40,X.shape[1],len(X)-1),random_state=17),
                    SVC(C=5,gamma="scale"))
    m.fit(X,Y)
    # Use the test labels only to score predictions. Do not tune against this score and still
    # interpret it as independent performance.
    score=accuracy_score(V,m.predict(U))
    print("MNIST" if a.mnist else "Local 8x8 digits smoke test (not MNIST)",
          f"held-out accuracy {score:.1%}; n_train={len(X)}, n_test={len(U)}.")
    if not a.mnist: assert score>=.8
