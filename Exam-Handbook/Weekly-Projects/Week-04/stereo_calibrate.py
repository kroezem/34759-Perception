"""Calibrate paired checkerboard views; save maps/calibration and one rectified pair."""
import argparse
from importlib import import_module
from pathlib import Path
import sys
import cv2 as cv
import numpy as np
# Reuse the handbook's calibrated geometry functions with a path relative to the project script.
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"Handbook/examples"))
c=import_module("10_calibration")


def images(folder):
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg",".jpeg",".png",".bmp"})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("left",type=Path);p.add_argument("right",type=Path)
    p.add_argument("--pattern",nargs=2,type=int,required=True,metavar=("COLS","ROWS"))
    p.add_argument("--square",type=float,default=.0336)
    p.add_argument("--out",type=Path,default=Path("stereo-output"))
    a=p.parse_args()
    # Sorted lists are paired by rank, so left and right filenames must sort in the same capture
    # order; equal lengths alone do not prove synchronization.
    L,R=images(a.left),images(a.right)
    if len(L)!=len(R) or len(L)<4: p.error("Need equal-length folders with paired views in sorted order.")
    # Use inner-corner counts and physical square size. Object coordinates are identical for
    # each accepted view; the observed pixel coordinates differ.
    q=c.board(*a.pattern,a.square);obj=[];uv1=[];uv2=[];size=None;last=None
    # Refine corners until a 0.001 px update or 40 iterations. Retain the pair only when both
    # cameras detected the same checkerboard.
    criteria=(cv.TERM_CRITERIA_EPS|cv.TERM_CRITERIA_COUNT,40,.001)
    for l,r in zip(L,R):
        both=[cv.imread(str(f),cv.IMREAD_GRAYSCALE) for f in (l,r)]
        if any(im is None for im in both) or both[0].shape!=both[1].shape: p.error(f"Invalid pair: {l.name} {r.name}")
        # OpenCV calibration expects (width,height), opposite the image array shape; mixing
        # resolutions would invalidate the common intrinsics.
        hw=both[0].shape[::-1]
        if size is not None and size!=hw: p.error("Calibration image sizes differ.")
        size=hw
        corners=[cv.findChessboardCorners(im,tuple(a.pattern)) for im in both]
        if not all(ok for ok,_ in corners): continue
        x,y=[cv.cornerSubPix(im,pts,(11,11),(-1,-1),criteria) for im,(_,pts) in zip(both,corners)]
        obj.append(q.copy());uv1.append(x);uv2.append(y);last=both
    if len(obj)<4: p.error("Fewer than four paired detections; check inner-corner dimensions.")
    # Estimate each camera's intrinsics before fixing them for stereo calibration, which then
    # optimizes the relative extrinsics.
    _,k1,d1,_,_=cv.calibrateCamera(obj,uv1,size,None,None)
    _,k2,d2,_,_=cv.calibrateCamera(obj,uv2,size,None,None)
    rms,k1,d1,k2,d2,r,t,_,_=cv.stereoCalibrate(obj,uv1,uv2,k1,d1,k2,d2,size,flags=cv.CALIB_FIX_INTRINSIC)
    r1,r2,p1,p2,Q=c.rectify(k1,d1,k2,d2,size,r,t)
    # For horizontal rectification, paired checkerboard points should share a row. Measure
    # |y_left-y_right| in pixels across all matched views.
    pairs=[]
    for x,y in zip(uv1,uv2):
        u=cv.undistortPoints(x,k1,d1,R=r1,P=p1)
        v=cv.undistortPoints(y,k2,d2,R=r2,P=p2)
        pairs.extend(abs(u[:,0,1]-v[:,0,1]))
    a.out.mkdir(exist_ok=True,parents=True)
    # Save original and rectified geometry together so matching and depth reconstruction use the
    # same calibration and size.
    np.savez(a.out/"calibration.npz",K1=k1,K2=k2,D1=d1,D2=d2,R=r,T=t,R1=r1,R2=r2,P1=p1,P2=p2,Q=Q,size=size)
    for name,args in [("left",(last[0],k1,d1,r1,p1)),("right",(last[1],k2,d2,r2,p2))]:
        cv.imwrite(str(a.out/f"{name}_rectified.png"),c.rectify_image(*args))
    print(f"{len(obj)} matched views; stereo RMS {rms:.4f} px; median rectified vertical disparity {np.median(pairs):.4f} px.")
