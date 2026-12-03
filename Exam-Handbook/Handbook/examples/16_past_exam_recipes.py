"""Past-exam-style calculations that report computed values, never hard-coded answers."""
import argparse
from pathlib import Path
import cv2 as cv
import numpy as np


def gray(path):
    img=cv.imread(str(path),cv.IMREAD_COLOR)
    if img is None: raise ValueError(f"Cannot read image: {path}")
    return cv.cvtColor(img,cv.COLOR_BGR2GRAY)


def hough(gray_img,theta=.0017,votes=200,low=100,high=200):
    # The rho bin is one pixel and theta is in radians. A None result means no peaks survived,
    # not one detection.
    lines=cv.HoughLines(cv.Canny(gray_img,low,high),1,theta,votes)
    return 0 if lines is None else len(lines)


def harris(gray_img,threshold=.01,block=2,aperture=3,k=.04):
    # Keep the question's image dtype and count response pixels, not merged corners.
    # Block size is the integration neighborhood, aperture is the Sobel kernel, and k penalizes
    # edge-like responses.
    response=cv.cornerHarris(gray_img,block,aperture,k)
    return int(np.count_nonzero(response>threshold)),float(response.max())


def lk_max(a,b,max_corners=100,quality=.3,min_distance=7):
    points=cv.goodFeaturesToTrack(a,maxCorners=max_corners,qualityLevel=quality,minDistance=min_distance)
    if points is None: raise ValueError("No trackable points.")
    new,status,_=cv.calcOpticalFlowPyrLK(a,b,points,None)
    # Discard tracks the estimator marked invalid. Report both maximum signed x motion and
    # maximum absolute x displacement, since the wording can differ.
    ok=status.ravel()==1
    dx=new[ok,0,0]-points[ok,0,0]
    if not dx.size: raise ValueError("No valid tracks.")
    return len(dx),float(dx.max()),float(np.abs(dx).max())


def epi(a,b,top=2000):
    sift=cv.SIFT_create()
    kp1,d1=sift.detectAndCompute(a,None);kp2,d2=sift.detectAndCompute(b,None)
    if d1 is None or d2 is None: raise ValueError("No keypoint descriptors.")
    # Best by descriptor distance. Add ratio/cross-check only if requested.
    matches=sorted(cv.BFMatcher(cv.NORM_L2).match(d1,d2),key=lambda m:m.distance)[:top]
    if len(matches)<8: raise ValueError("Not enough matches.")
    # queryIdx indexes the first image, trainIdx the second. The fundamental matrix defines a
    # line in the opposite image, not the matching pixel itself.
    p1=np.float32([kp1[m.queryIdx].pt for m in matches])
    p2=np.float32([kp2[m.trainIdx].pt for m in matches])
    F,keep=cv.findFundamentalMat(p1,p2,cv.FM_RANSAC,1.0,.999)
    if F is None or F.shape!=(3,3) or keep is None: raise ValueError("Fundamental matrix not verified.")
    # Keep geometric inliers for each reported epiline family. computeCorrespondEpilines takes a
    # 1-based source-image number.
    ok=keep.ravel()!=0
    return F,cv.computeCorrespondEpilines(p2[ok],2,F).reshape(-1,3),cv.computeCorrespondEpilines(p1[ok],1,F).reshape(-1,3)


def pca_cluster(X,k,variance=.95):
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    # Calculate original-space elbow values separately from the PCA-space fit. Inertia changes
    # when the coordinate space changes.
    models=[KMeans(n_clusters=n,n_init=10,random_state=42).fit(X) for n in range(1,min(9,len(X))+1)]
    # A fraction retains enough components to meet the explained-variance target. Fit k-means on
    # these transformed rows to report PCA-space inertia.
    pca=PCA(n_components=variance,svd_solver="full")
    projected=pca.fit_transform(X)
    after=KMeans(n_clusters=k,n_init=10,random_state=42).fit(projected)
    return [m.inertia_ for m in models],pca.n_components_,after.inertia_


def svm_files(xfile,yfile,test_size,seed,kernel,scale,stratify):
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    X=np.loadtxt(xfile,ndmin=2)
    y=np.loadtxt(yfile,ndmin=1).ravel()
    if len(X)!=len(y): raise ValueError("Feature rows and labels differ.")
    # Build the train/test split before fitting any estimator. The requested seed, kernel,
    # stratification, and scaling determine which recipe is replicated.
    X0,X1,y0,y1=train_test_split(X,y,test_size=test_size,random_state=seed,
                                  stratify=y if stratify else None)
    model=SVC(kernel=kernel)
    if scale: model=make_pipeline(StandardScaler(),model)
    return len(X0),len(X1),accuracy_score(y1,model.fit(X0,y0).predict(X1))

def prediction():
    # interleaved state: [x, vx, y, vy], not the 6D project ordering
    x=np.array([3,.5,2,.33])
    # Repeat the 2×2 constant-velocity map for x and y; the off-diagonal covariance terms carry
    # position/velocity correlation into prediction.
    F=np.kron(np.eye(2),np.array([[1.,1.],[0.,1.]]))
    P=np.kron(np.eye(2),np.array([[5.,1.],[1.,2.]]))
    return F@x,F@P@F.T


def demo():
    # Use a simple rectangle and known translation to validate thresholds and coordinate
    # conventions without needing the original exam images.
    img=np.zeros((140,180),np.uint8)
    cv.rectangle(img,(25,25),(150,105),255,-1)
    warped=cv.warpAffine(img,np.float32([[1,0,5],[0,1,-2]]),img.shape[::-1])
    n,max_signed,max_abs=lk_max(img,warped,quality=.02)
    assert n>=4 and abs(max_abs-5)<.2 and hough(img,np.pi/180,40)>0
    hc,peak=harris(img,threshold=.01)
    assert hc>0 and peak>.01

    x,p=prediction()
    np.testing.assert_allclose(x,[3.5,.5,2.33,.33])
    np.testing.assert_allclose(p[:2,:2],[[9,3],[3,2]])
    print(f"Rectangle: {hc} Harris response pixels >.01; max abs(dx)={max_abs:.2f} px.")
    print("Predicted state:",x,"covariance:\n",p)

    rng=np.random.default_rng(42)
    X=np.vstack([rng.normal(c,.12,(50,3)) for c in [(-2,0,0),(2,0,0),(0,2,0)]])
    _,n_components,inertia=pca_cluster(X,3)
    print(f"Example PCA: {n_components} components at 95%; PCA-space inertia {inertia:.3f}.")
    assert n_components==2 and inertia>0


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    s=p.add_subparsers(dest="task")
    for mode in ("hough","harris","lk","epilines"):
        q=s.add_parser(mode);q.add_argument("first",type=Path)
        if mode in ("lk","epilines"):q.add_argument("second",type=Path)
        if mode=="hough":
            q.add_argument("--theta",type=float,default=.0017)
            q.add_argument("--votes",type=int,default=200)
            q.add_argument("--canny",nargs=2,type=float,default=(100,200))
        elif mode=="harris":q.add_argument("--threshold",type=float,default=.01)
        elif mode=="epilines":q.add_argument("--top",type=int,default=2000)
    q=s.add_parser("pca-kmeans");q.add_argument("matrix",type=Path);q.add_argument("--k",type=int,required=True)
    q.add_argument("--delimiter",default=None)
    q=s.add_parser("svm");q.add_argument("features",type=Path);q.add_argument("labels",type=Path)
    q.add_argument("--test-size",type=float,default=.3);q.add_argument("--seed",type=int,default=1337)
    q.add_argument("--kernel",default="linear",choices=["linear","rbf","poly"])
    q.add_argument("--scale",action="store_true");q.add_argument("--stratify",action="store_true")
    a=p.parse_args()
    try:
        if a.task is None:demo()
        elif a.task=="hough":print("Hough line count:",hough(gray(a.first),a.theta,a.votes,*a.canny))
        elif a.task=="harris":print("Harris pixels above threshold, peak:",harris(gray(a.first),a.threshold))
        elif a.task=="lk":print("Valid tracks, max signed dx, max absolute dx:",lk_max(gray(a.first),gray(a.second)))
        elif a.task=="epilines":
            F,one,two=epi(gray(a.first),gray(a.second),a.top)
            print("F:\n",F,"\nInliers:",len(one),"\nMean image 1 line:",one.mean(0),"\nMean image 2 line:",two.mean(0))
        elif a.task=="pca-kmeans":
            scores,n,inertia=pca_cluster(np.loadtxt(a.matrix,delimiter=a.delimiter),a.k)
            print("Inertia by k=1…:",np.round(scores,3),"\nComponents at 95%:",n,"\nPCA-space inertia:",inertia)
        elif a.task=="svm":
            train,test,acc=svm_files(a.features,a.labels,a.test_size,a.seed,a.kernel,a.scale,a.stratify)
            print(f"Train={train} ({train/(train+test):.1%}); test={test}; test accuracy={acc:.4f}")
    except (ValueError,cv.error) as error:p.exit(2,f"{error}\n")
