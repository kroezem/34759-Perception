"""Save sparse LK or dense Farneback motion overlays from a local video."""
import argparse
from pathlib import Path
import cv2 as cv
import numpy as np


def gray(bgr):
    return cv.cvtColor(bgr,cv.COLOR_BGR2GRAY)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("video",type=Path);p.add_argument("--method",choices=["lk","dense"],default="lk")
    p.add_argument("--min-motion",type=float,default=2.);p.add_argument("--out",type=Path,default=Path("motion.mp4"))
    a=p.parse_args()
    # Read the first frame separately: flow needs a preceding frame. Keep the input size and
    # frame rate so the output plays at the original rate.
    src=cv.VideoCapture(str(a.video));ok,prev=src.read()
    if not ok: p.exit(2,"Could not read the input video.\n")
    h,w=prev.shape[:2];fps=src.get(cv.CAP_PROP_FPS) or 25.
    out=cv.VideoWriter(str(a.out),cv.VideoWriter_fourcc(*"mp4v"),fps,(w,h))
    if not out.isOpened(): p.exit(2,"Could not open output video.\n")
    # Estimate only between consecutive grayscale frames. The BGR frame is kept separately for
    # drawing/writing.
    old=gray(prev)
    try:
        while True:
            ok,frame=src.read()
            if not ok: break
            now=gray(frame)
            if a.method=="lk":
                # Detect well-conditioned corners in the old frame; LK uses the
                # pyramid to tolerate larger displacements.
                pt=cv.goodFeaturesToTrack(old,450,.015,8)
                if pt is not None:
                    tracked,status,_=cv.calcOpticalFlowPyrLK(old,now,pt,None,maxLevel=3)
                    # Discard failed tracks and draw only motions above the
                    # pixel threshold. Round coordinates for OpenCV’s vector
                    # drawing.
                    start,end=pt[status.ravel()==1,0],tracked[status.ravel()==1,0]
                    use=np.linalg.norm(end-start,axis=1)>=a.min_motion
                    for x,y in zip(np.rint(start[use]).astype(int),np.rint(end[use]).astype(int)):
                        cv.arrowedLine(frame,tuple(x),tuple(y),(10,240,255),1,tipLength=.3)
            else:
                # Farneback supplies per-pixel (dx,dy). Encode angle as hue and
                # speed as value: OpenCV uint8 hue uses 0–179 for a full turn.
                flow=cv.calcOpticalFlowFarneback(old,now,None,.5,3,21,3,5,1.2,0)
                mag,ang=cv.cartToPolar(flow[...,0],flow[...,1])
                hsv=np.zeros_like(frame);hsv[...,0]=np.nan_to_num(ang)*90/np.pi
                hsv[...,1]=255;hsv[...,2]=np.where(mag>=a.min_motion,np.clip(mag*20,0,255),0)
                frame=cv.cvtColor(hsv,cv.COLOR_HSV2BGR)
            # Advance the reference only after writing the current visualization, so
            # overlays describe the intended frame pair.
            out.write(frame);old=now
    # Release both handles even on failure; closing the writer also finalizes the video
    # container.
    finally:
        out.release();src.release()
    print(a.out)
