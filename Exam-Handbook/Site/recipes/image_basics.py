# RECIPE: image basics. Shape, (x, y) vs [row, col], BGR vs RGB, crop, resize, rotate, uint8 overflow, grey and HSV
# Use when: "pixel value at (x, y)", "width/height/channels", "crop", "resize to width W", "rotate", "grey value".
import numpy as np
import cv2

# ============ INPUT ===================================================================
img = np.zeros((200, 300, 3), np.uint8)               # H=200 rows, W=300 columns, 3 channels (BGR in OpenCV!)
img[50:100, 100:200] = (255, 0, 0)                    # a BLUE rectangle (B=255) because OpenCV order is B, G, R
img[120, 40] = (10, 200, 30)
# img = cv2.imread("image.png")                       # returns BGR uint8, or None if the path is wrong!
X, Y = 40, 120                                        # pixel coordinate (x = column, y = row)
# =====================================================================================

h, w, c = img.shape                                   # shape is (rows=height, cols=width, channels)
print(f"width={w}, height={h}, channels={c}, dtype={img.dtype}")
B, G, R = img[Y, X]                                   # index as [row=y, col=x]!  Returns B, G, R in OpenCV
print(f"pixel at (x={X}, y={Y}): B={B}, G={G}, R={R}")
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)            # convert once for matplotlib / RGB questions

roi = img[50:100, 100:200]                            # crop: rows y0:y1, cols x0:x1 (end excluded) -> 50x100
print("crop shape:", roi.shape)
new_w = 150
resized = cv2.resize(img, (new_w, int(h * new_w / w)))   # cv2.resize takes (WIDTH, HEIGHT): opposite of .shape
print("resized shape:", resized.shape)
M = cv2.getRotationMatrix2D((w // 2, h // 2), 45, 1.0)   # +angle = counter-clockwise on screen
rotated = cv2.warpAffine(img, M, (w, h))                  # corners get cut off at the original size

# uint8 arithmetic WRAPS around: 200 + 100 = 44, 10 - 20 = 246. Convert to int/float first.
a = np.array([[200]], np.uint8); b = np.array([[100]], np.uint8)
print("uint8 200+100 with numpy =", (a + b)[0, 0], "(wrapped: 300-256)",
      "| cv2.add saturates =", cv2.add(a, b)[0, 0], "| as int =", int(a[0, 0]) + int(b[0, 0]))
print("uint8 10-20 with numpy =", (np.array([10], np.uint8) - np.array([20], np.uint8))[0], "(wrapped: -10+256)")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)          # Y = 0.299 R + 0.587 G + 0.114 B
print("grey at pixel:", gray[Y, X], " by hand:", round(0.299 * R + 0.587 * G + 0.114 * B))
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)            # OpenCV 8-bit: H in 0..179 (degrees/2), S and V in 0..255
print("HSV at pixel:", hsv[Y, X], "-> hue in degrees:", 2 * int(hsv[Y, X][0]))
