# RECIPE: object detection boxes. IoU of two boxes BY HAND, non-maximum suppression BY HAND, and OpenCV NMSBoxes;
#         also how many windows a sliding-window detector evaluates.
#         FIRST set BOX_FORMAT to match the question: corners [x_min, y_min, x_max, y_max] or [x, y, w, h].
# Use when: "IoU of box A and B", "which boxes survive NMS with threshold 0.5", "how many windows per image",
#           "is this detection a true positive (IoU >= 0.5 with the ground truth)".
import numpy as np
import cv2

# ============ INPUT ===================================================================
BOX_FORMAT = "xywh"      # "xywh" = [x, y, width, height]   or   "corners" = [x_min, y_min, x_max, y_max]
A = (0, 0, 4, 4)
B = (2, 2, 4, 4)
boxes = [(10, 10, 50, 50), (12, 14, 50, 50), (60, 60, 40, 40), (15, 8, 50, 52), (62, 58, 40, 40)]
scores = [0.9, 0.75, 0.8, 0.6, 0.5]
iou_thr = 0.5            # suppress when IoU > iou_thr
# =====================================================================================

def to_xywh(b):          # everything below works in (x, y, w, h)
    b = [float(v) for v in b]
    return (b[0], b[1], b[2] - b[0], b[3] - b[1]) if BOX_FORMAT == "corners" else tuple(b)

A, B = to_xywh(A), to_xywh(B)
boxes = [to_xywh(b) for b in boxes]
print(f"BOX_FORMAT = {BOX_FORMAT!r}; boxes as (x, y, w, h):", [tuple(round(v, 2) for v in b) for b in boxes])

def iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax2, bx2) - max(a[0], b[0]))          # overlap width (0 if they do not overlap)
    ih = max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter            # area A + area B - intersection
    return inter / union

print(f"IoU(A, B) = intersection / union = {iou(A, B):.4f}")

# ---- NMS by hand: sort by score, keep the best, drop everything overlapping it > threshold, repeat ----
order = list(np.argsort(scores)[::-1])
keep = []
while order:
    i = int(order.pop(0))
    keep.append(i)
    for j in order[:]:
        o = iou(boxes[i], boxes[j])
        if o > iou_thr:
            print(f"  box index {j} (ID {j + 1}, score {scores[j]}) removed: IoU {o:.3f} with kept index {i} (ID {i + 1})")
            order.remove(j)
print("kept by hand (0-based Python indices):", keep, "  = 1-based IDs:", [k + 1 for k in keep])

kept_cv = cv2.dnn.NMSBoxes(boxes, scores, score_threshold=0.0, nms_threshold=iou_thr)
print("cv2.dnn.NMSBoxes kept (0-based):", np.array(kept_cv).ravel(), " (NMSBoxes needs (x, y, w, h), which is why boxes were converted)")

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
