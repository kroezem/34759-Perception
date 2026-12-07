import cv2
import numpy as np

rng = np.random.default_rng(20260233) 
boxes = np.array([ [0, 0, 4, 4], [1, 0, 5, 4], [2, 0, 6, 4], [8, 0, 12, 4], [9, 0, 13, 4], ], dtype=float) 
boxes += np.tile(rng.integers(10, 40, size=2), 2) 
scores = np.array([0.95, 0.90, 0.85, 0.80, 0.75])


iou_thr = 0.5

def iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax2, bx2) - max(a[0], b[0]))          # overlap width (0 if they do not overlap)
    ih = max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter            # area A + area B - intersection
    return inter / union


# ---- NMS by hand: sort by score, keep the best, drop everything overlapping it > threshold, repeat ----
order = list(np.argsort(scores)[::-1])
print(order)
keep = []
while order:
    i = int(order.pop(0))
    keep.append(i)
    for j in order[:]:
        o = iou(boxes[i], boxes[j])
        print(scores[j], o)
        if o > iou_thr:
            print(f"  box {j} (score {scores[j]}) removed: IoU {o:.3f} with kept box {i}")
            order.remove(j)
print("kept by hand:", keep)

kept_cv = cv2.dnn.NMSBoxes(boxes, scores, score_threshold=0.0, nms_threshold=iou_thr)
print("cv2.dnn.NMSBoxes kept:", np.array(kept_cv).ravel())

# ---- Sliding window count: positions x scales -------------------------------------------
W, H, win, stride, scale, levels = 640, 480, 64, 8, 1.25, 5
total = 0
for lvl in range(levels):
    w_, h_ = int(W / scale ** lvl), int(H / scale ** lvl)
    if w_ < win or h_ < win:
        break
    n = ((w_ - win) // stride + 1) * ((h_ - win) // stride + 1)
    print(f"pyramid level {lvl}: image {w_}x{h_} -> {n} windows")
    total += n
print("total windows to classify:", total)