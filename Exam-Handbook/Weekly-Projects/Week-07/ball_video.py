"""Run a NumPy Kalman tracker with tunable circle detection on a local video."""
import argparse
from importlib import import_module
from pathlib import Path
import sys
import cv2 as cv
import numpy as np
# Reuse the tested state order and matrices from the handbook instead of maintaining a second Kalman
# implementation.
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"Handbook/examples"))
kf=import_module("13_state_estimation")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("video",type=Path); p.add_argument("--out",type=Path,default=Path("ball-track.mp4"))
    p.add_argument("--min-radius",type=int,default=12);p.add_argument("--max-radius",type=int,default=48)
    p.add_argument("--votes",type=float,default=28.);p.add_argument("--gate",type=float,default=60.)
    p.add_argument("--measurement-sigma",type=float,default=4.);p.add_argument("--jerk",type=float,default=60.)
    a=p.parse_args()
    src=cv.VideoCapture(str(a.video));ok,frame=src.read()
    if not ok:p.exit(2,"Could not open the video.\n")
    # Use actual frame dimensions and frame rate for writing; the frame rate also sets the
    # process-model time step.
    h,w=frame.shape[:2];fps=src.get(cv.CAP_PROP_FPS) or 25.
    out=cv.VideoWriter(str(a.out),cv.VideoWriter_fourcc(*"mp4v"),fps,(w,h))
    if not out.isOpened():p.exit(2,"Could not initialize the output video.\n")
    # The state holds (position, velocity, acceleration) for x and y. R expects pixel variance,
    # so square the measurement standard deviation.
    F,Q,H=kf.matrices(1/fps,a.jerk);R=np.eye(2)*a.measurement_sigma**2
    # Initially velocity and acceleration are less certain than position. Wait for a circle
    # before initializing the state mean.
    P=np.diag([20.,20.,300.,300.,300.,300.]);x=None;frame_idx=0
    try:
        while ok:
            # Blur noise before gradient-based Hough circle detection. Radius bounds and
            # votes encode prior image-scale knowledge about the ball.
            gray=cv.GaussianBlur(cv.cvtColor(frame,cv.COLOR_BGR2GRAY),(7,7),1.4)
            found=cv.HoughCircles(gray,cv.HOUGH_GRADIENT,1,25,param1=75,param2=a.votes,
                                  minRadius=a.min_radius,maxRadius=a.max_radius)
            options=np.empty((0,2)) if found is None else found[0,:,:2]
            if x is None and len(options):x=np.r_[options[0],0.,0.,0.,0.]
            if x is not None:
                if frame_idx: x,P=kf.predict(x,P,F,Q)
                # Save the prediction before correcting so the overlay can show how
                # far the measurement moved the estimate.
                pred=x[:2].copy()
                used=False
                if len(options):
                    # Select the candidate nearest the prediction and require it
                    # within the pixel gate. If none pass, leave the state
                    # prediction-only.
                    distance=np.linalg.norm(options-pred,axis=1);idx=distance.argmin()
                    if distance[idx]<a.gate:
                        x,P=kf.correct(x,P,options[idx],H,R);used=True
                # Use different colors for predicted and corrected positions, then
                # log the full state so the effect of missed detections is visible.
                for pos,col in [(pred,(20,190,255)),(x[:2],(0,255,40))]:
                    cv.circle(frame,tuple(np.rint(pos).astype(int)),7,col,2)
                print(frame_idx,"measured" if used else "prediction only",*x.round(2))
            out.write(frame);ok,frame=src.read();frame_idx+=1
    # Always release reader and writer to flush the output video even if a frame fails.
    finally:
        src.release();out.release()
