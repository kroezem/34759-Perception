"""3D–2D stereo visual odometry for local rectified KITTI grayscale images."""
import argparse
from pathlib import Path
import cv2 as cv
import numpy as np


def gray(path):
    image=cv.imread(str(path),cv.IMREAD_GRAYSCALE)
    if image is None: raise ValueError(f"Cannot read {path}")
    return image


# KITTI calibration records each rectified projection as 12 numbers; restore the 3×4 matrix with
# pixel intrinsics and stereo translation.
def projection(path,label):
    for line in path.read_text().splitlines():
        if line.startswith(label+":"):
            return np.fromstring(line.split(":",1)[1],sep=" ").reshape(3,4)
    raise ValueError(f"{label} missing from {path}")


def estimate(left,right,next_left,K,baseline):
    # All thresholds are in pixels/meters when calibrated KITTI inputs are used.
    # SGBM searches by horizontal shift. Work with float pixel disparities, not OpenCV's fixed-
    # point values that are scaled ×16.
    num_disp=96
    match=cv.StereoSGBM_create(numDisparities=num_disp,blockSize=5,P1=8*25,P2=32*25,uniquenessRatio=10)
    d=match.compute(left,right).astype(np.float32)/16
    # Track corners from previous left to next left, while using same-time left/right stereo to
    # attach 3D depth to the old points.
    p0=cv.goodFeaturesToTrack(left,1600,.008,7)
    if p0 is None: raise ValueError("No trackable points.")
    p1,status,_=cv.calcOpticalFlowPyrLK(left,next_left,p0,None,maxLevel=3,winSize=(21,21))
    a,b=p0[status.ravel()==1,0],p1[status.ravel()==1,0]
    # Disparity is indexed [y,x]. Reject small or invalid disparities before back-projecting;
    # tiny denominators imply poorly conditioned depth.
    xi,yi=np.rint(a).astype(int).T
    disp=d[yi.clip(0,d.shape[0]-1),xi.clip(0,d.shape[1]-1)]
    ok=disp>1.
    a,b,disp=a[ok],b[ok],disp[ok]
    # Back-project through rectified intrinsics. With a metric baseline, 3D points and PnP
    # translation are in meters.
    z=K[0,0]*baseline/disp
    P=np.c_[(a[:,0]-K[0,2])*z/K[0,0],(a[:,1]-K[1,2])*z/K[1,1],z]
    if len(P)<6: raise ValueError("Too few valid metric points.")
    # PnP RANSAC fits old-frame 3D to next-frame pixels with a pixel reprojection gate.
    # Insufficient support is safer to stop on than to chain a fabricated pose.
    good,rv,t,inliers=cv.solvePnPRansac(P,b,K,None,iterationsCount=200,reprojectionError=2.)
    if not good or len(inliers)<6: raise ValueError("PnP did not produce enough inliers.")
    T=np.eye(4);T[:3,:3]=cv.Rodrigues(rv)[0];T[:3,3]=t.ravel()
    return T,len(inliers)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("sequence",type=Path,help="KITTI sequence directory with image_0, image_1, calib.txt")
    p.add_argument("--frames",type=int,default=12);p.add_argument("--out",type=Path,default=Path("trajectory.csv"))
    a=p.parse_args()
    P0=projection(a.sequence/"calib.txt","P0");P1=projection(a.sequence/"calib.txt","P1")
    # The horizontal projection offset normalized by focal length represents translation; its
    # difference recovers the positive stereo baseline for this order.
    K=P0[:,:3].copy();baseline=P0[0,3]/P0[0,0]-P1[0,3]/P1[0,0]
    if baseline<=0: p.error("Expected rectified camera order P0/P1 with positive baseline.")
    # Time order comes from zero-padded KITTI filenames; use the same filename for the
    # corresponding right frame.
    files=sorted((a.sequence/"image_0").glob("*.png"))[:a.frames]
    if len(files)<2: p.error("At least two frames are required.")
    T=np.eye(4);trajectory=[np.zeros(3)]
    for i in range(len(files)-1):
        first=files[i]
        try:
            step,n=estimate(gray(first),gray(a.sequence/"image_1"/first.name),gray(files[i+1]),K,baseline)
        except (ValueError,cv.error) as error:
            p.exit(2,f"Frame {first.name}: {error}\n")
        # Compose old-to-next with reference-to-old. Invert the accumulated transform's
        # translation via -R.T @ t to get the camera center in reference coordinates.
        T=step@T
        trajectory.append(-T[:3,:3].T@T[:3,3])
        print(files[i+1].name,n,"inliers",trajectory[-1].round(3))
    np.savetxt(a.out,trajectory,delimiter=",",header="x,y,z",comments="")
