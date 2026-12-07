# RECIPE: image basics on a real image: shape, (x, y) vs [row, col], BGR vs RGB, pixel values, channel statistics,
#         crop, resize, rotate, flip, grey and HSV conversion, uint8 overflow, filters (mean / Gaussian / median).
# Use when: "width/height/channels", "value of pixel (x, y)", "mean of the red channel", "crop / resize / rotate",
#           "grey value", "hue", "apply a 5x5 mean / Gaussian / median filter and report pixel (x, y)".
import numpy as np
import cv2

# ============ INPUT ===================================================================
# Exam gives a FILE -> set the path.  Exam gives CODE that builds the image -> paste it here and call it img.
DATA = "/Users/makro/Projects/DTU/Perception/Exam-Handbook/Weekly-Projects/Week-03/data"
img = cv2.imread(f"{DATA}/tsukuba_left.png")          # BGR uint8, or None if the path is wrong!
X, Y = 150, 100                                       # pixel coordinate (x = column, y = row)
# =====================================================================================

assert img is not None, "imread returned None: wrong path"
h, w = img.shape[:2]; c = 1 if img.ndim == 2 else img.shape[2]
print(f"width={w}, height={h}, channels={c}, dtype={img.dtype}, shape={img.shape} (rows, cols, channels)")
B, G, R = img[Y, X]                                   # index [row = y, col = x]; OpenCV order is B, G, R
print(f"pixel (x={X}, y={Y}): B={B}, G={G}, R={R}")
print("channel means B, G, R:", img.reshape(-1, 3).mean(0).round(3), " (RGB order: reverse it)")
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)          # Y = 0.299 R + 0.587 G + 0.114 B
print(f"grey at pixel: {gray[Y, X]} (by hand {0.299 * R + 0.587 * G + 0.114 * B:.2f}); grey mean {gray.mean():.3f}")
g2 = cv2.imread(f"{DATA}/tsukuba_left.png", cv2.IMREAD_GRAYSCALE)
print(f"IMREAD_GRAYSCALE differs from cvtColor at {int(np.sum(g2 != gray))} pixels (different grey conversion/rounding: use what the question says)")
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)            # 8-bit: H 0..179 (= degrees / 2), S, V 0..255
print("HSV at pixel:", hsv[Y, X], "-> hue in degrees:", 2 * int(hsv[Y, X][0]))

roi = img[50:100, 100:200]                            # crop rows y 50..99, cols x 100..199 (end excluded)
print("crop shape:", roi.shape)
small = cv2.resize(img, (w // 2, h // 2))             # resize takes (WIDTH, HEIGHT): opposite order to .shape
print("resized to half:", small.shape, "| interpolation default INTER_LINEAR; INTER_NEAREST keeps exact values")
M = cv2.getRotationMatrix2D((w / 2, h / 2), 45, 1.0)  # +angle = counter-clockwise on screen
rot = cv2.warpAffine(img, M, (w, h))
print("rotated 45 deg (same size, corners cut):", rot.shape, "| exact 90 deg: cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)")
flip = cv2.flip(img, 1)                               # 1 = left-right, 0 = up-down, -1 = both

# Filters on the grey image, reported at the pixel
for name, out in [("mean 5x5 (cv2.blur)", cv2.blur(gray, (5, 5))),
                  ("Gaussian 5x5 sigma 0", cv2.GaussianBlur(gray, (5, 5), 0)),
                  ("median 5", cv2.medianBlur(gray, 5)),
                  ("filter2D custom kernel", cv2.filter2D(gray, cv2.CV_64F, np.ones((3, 3)) / 9))]:
    print(f"{name:25s} at pixel: {out[Y, X]}")
# filter2D does CORRELATION (no kernel flip). Border default: BORDER_REFLECT_101.

# uint8 arithmetic WRAPS: 200 + 100 = 44. Use cv2.add (saturates at 255) or convert to int / float first.
a = np.array([[200]], np.uint8); b = np.array([[100]], np.uint8)
print("uint8: numpy 200+100 =", (a + b)[0, 0], "| cv2.add =", cv2.add(a, b)[0, 0], "| int =", int(a[0, 0]) + int(b[0, 0]))
