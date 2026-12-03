"""Compare 3D→2D PnP, 2D→2D essential geometry and pose chaining."""
import cv2 as cv
import numpy as np


def transform(R,t):
    T=np.eye(4);T[:3,:3]=R;T[:3,3]=np.asarray(t).ravel()
    return T


def run():
    rng=np.random.default_rng(16)
    # Draw 3D points in front of camera zero and project them to both cameras with known
    # intrinsics and relative pose.
    X=rng.uniform([-1,-.8,3],[1,.8,8],(160,3)).astype(np.float64)
    K=np.array([[720.,0,320],[0,720,240],[0,0,1]])
    true_r=np.array([.017,.06,-.023])
    true_t=np.array([-.65,.04,.05])
    uv0=cv.projectPoints(X,np.zeros(3),np.zeros(3),K,None)[0].reshape(-1,2)
    uv1=cv.projectPoints(X,true_r,true_t,K,None)[0].reshape(-1,2)
    # Simulate small localization errors and mismatched pairs. RANSAC filters reprojection
    # outliers; known 3D coordinates make PnP translation metric.
    noisy=uv1+rng.normal(0,.15,uv1.shape)
    noisy[:14]=noisy[rng.permutation(len(noisy))[:14]]
    ok,r,t,idx=cv.solvePnPRansac(X,noisy,K,None,reprojectionError=1.5,iterationsCount=250)
    assert ok and len(idx)>125
    R,_=cv.Rodrigues(r)
    T=transform(R,t)  # maps reference 3D points into camera 1
    print("PnP translation in metric units:",t.ravel().round(3),"inliers",len(idx))
    assert np.linalg.norm(t.ravel()-true_t)<.015

    # An essential matrix from calibrated 2D–2D correspondences gives relative rotation and
    # translation direction, not distance scale.
    E,mask=cv.findEssentialMat(uv0,noisy,K,method=cv.RANSAC,prob=.999,threshold=.7)
    assert E.shape==(3,3)
    # recoverPose chooses a cheirality-consistent candidate and refines the mask; compare unit
    # translation direction to ground truth.
    count,Rrel,trel,okmask=cv.recoverPose(E,uv0,noisy,K,mask=mask)
    dir_cos=trel.ravel()@true_t/np.linalg.norm(true_t)
    print(f"Essential inliers {count}; unit translation {trel.ravel().round(3)}, cos error {dir_cos:.4f}")
    assert count>120 and dir_cos>.97 and np.isclose(np.linalg.norm(trel),1)

    Rtrue,_=cv.Rodrigues(true_r)
    P0=K@np.eye(3,4)
    P1=K@np.c_[Rtrue,true_t]
    # Triangulation returns homogeneous 3D points (4 × N); divide XYZ by W. Here noiseless
    # pixels and known poses isolate triangulation math.
    Xh=cv.triangulatePoints(P0,P1,uv0.T,uv1.T)
    estimate=(Xh[:3]/Xh[3]).T
    assert np.max(np.abs(estimate-X))<1e-8
    # Greedy pose composition. T20 maps frame 0 into frame 2.
    T21=transform(np.eye(3),[-.2,0,0])
    # First map frame 0 into frame 1, then into frame 2, so the second transform multiplies on
    # the left. Camera center is -R.T @ t, not t.
    T20=T21@T
    C2=-T20[:3,:3].T@T20[:3,3]
    assert np.allclose((T20@np.r_[C2,1])[:3],0)
    print("Composed frame-2 camera center in frame 0:",C2.round(3))


if __name__=="__main__":
    run()
