"""Use the Week 3 NumPy matcher on rectified grayscale files."""
import argparse
from importlib import import_module
from pathlib import Path
import sys
import cv2 as cv
import numpy as np
# Locate the handbook implementation relative to this script. Importlib can load the numbered
# example, whose name is not a valid import statement identifier.
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"Handbook/examples"))
m=import_module("09_manual_stereo")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("left",type=Path);p.add_argument("right",type=Path)
    p.add_argument("--max-disparity",type=int,default=31);p.add_argument("--block",type=int,default=7)
    p.add_argument("--output",type=Path,default=Path("disparity.npy"))
    a=p.parse_args()
    # Read only local rectified images of the same size. This CLI does not estimate calibration
    # or rectify the pair.
    images=[cv.imread(str(path),cv.IMREAD_GRAYSCALE) for path in (a.left,a.right)]
    if any(im is None for im in images): p.error("Could not read one of the stereo images.")
    # The matcher returns horizontal disparity in whole pixels, with NaN for invalid/border
    # results. Save .npy to preserve both scale and NaNs.
    d=m.disparity_sad(*images,max_disp=a.max_disparity,block=a.block)
    np.save(a.output,d);print(f"Finite: {np.isfinite(d).sum()}/{d.size}; median {np.nanmedian(d):.2f} px.")
