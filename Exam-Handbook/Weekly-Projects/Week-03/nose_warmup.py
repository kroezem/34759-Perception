"""Exact Week 3 warm-up with bundled course images; reads images, computes SAD in NumPy."""
from pathlib import Path
import cv2 as cv
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

# Resolve the bundled input directory relative to this script so it also works outside the Week 3
# folder.
base=Path(__file__).resolve().with_name("data")

def gray(n):
    x=cv.imread(str(base/(n+".png")),cv.IMREAD_GRAYSCALE)
    if x is None: raise ValueError(f"Missing {n}")
    # Convert before subtracting because unsigned grayscale arithmetic wraps on negative
    # differences.
    return x.astype(np.int32)

def sad(a,b):
    if a.shape!=b.shape: raise ValueError("SAD requires equal shapes")
    return int(np.abs(a-b).sum())

if __name__=="__main__":
    template=gray("nose_left")
    print("SAD vs. nose_right:",sad(template,gray("nose_right")))
    # SAD compares equal-size templates; smaller values indicate closer pixel agreement, not
    # necessarily a correct match in a repeated pattern.
    distances={n:sad(template,gray(n)) for n in ("nose1","nose2","nose3")}
    print("Candidates:",distances,"best:",min(distances,key=distances.get))
    span=gray("nose_span")
    # Expose all horizontal windows across the span in one view. The first index selects the
    # only valid vertical position; sum over patch axes for one score per x.
    candidates=sliding_window_view(span,template.shape)[0]
    scores=np.abs(candidates-template).sum((1,2))
    print("Best horizontal template start in span:",int(scores.argmin()),"min SAD:",int(scores.min()))
