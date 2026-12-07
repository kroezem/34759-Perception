# RECIPE: optical flow. Lucas-Kanade BY HAND for one window, then sparse LK and dense Farneback in OpenCV
# Use when: "Ix, Iy, It given, find (u, v)", "Lucas-Kanade", "calcOpticalFlowPyrLK", "Farneback",
#           "how many points moved more than d pixels", "mean flow".
import numpy as np
import cv2
np.set_printoptions(suppress=True, precision=3)


first = cv2.imread("Exam-Reference/Interactive/assets/2020/08-first.jpg",cv2.IMREAD_GRAYSCALE)
second = cv2.imread("Exam-Reference/Interactive/assets/2020/09-second.jpg",cv2.IMREAD_GRAYSCALE)



# Sparse: corners in frame 1 -> track them into frame 2 (as in the Week 2 / Week 9 exercises)
p0 = cv2.goodFeaturesToTrack(first, maxCorners=100, qualityLevel=0.03, minDistance=7)
p1, status, err = cv2.calcOpticalFlowPyrLK(first, second, p0, None)

dispx = (p1-p0)[:,:,0]

print(dispx.shape)
print(np.max(dispx))

ok = status.ravel() == 1                            # 0 = point lost: DROP it
d = (p1 - p0).reshape(-1, 2)[ok]                    # displacement = NEW - OLD, per point (dx, dy)
print(f"sparse LK: {ok.sum()}/{len(ok)} tracked, median flow {np.median(d, 0)}")
print("points moving more than 3 px:", int(np.sum(np.linalg.norm(d, axis=1) > 3)))


# ok = status.ravel() == 1                            # 0 = point lost: DROP it
# d = (p1 - p0).reshape(-1, 2)[ok]                    # displacement = NEW - OLD, per point (dx, dy)
# print(f"sparse LK: {ok.sum()}/{len(ok)} tracked, median flow {np.median(d, 0)}")
# print("points moving more than 3 px:", int(np.sum(np.linalg.norm(d, axis=1) > 3)))

# # Dense: one (dx, dy) per pixel. Arguments: pyr_scale, levels, winsize, iterations, poly_n, poly_sigma, flags
# flow = cv2.calcOpticalFlowFarneback(f1, f2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
# mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1], angleInDegrees=True)
# inner = (slice(20, -20), slice(20, -20))            # ignore borders (warp fills them with black)
# print("dense Farneback: flow shape", flow.shape, " mean (dx, dy) inside:", flow[inner].reshape(-1, 2).mean(0),
#       " mean magnitude:", mag[inner].mean().round(3))
