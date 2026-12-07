import cv2
import numpy as np

rng = np.random.default_rng(806)
img = np.full((34, 42), 135, dtype=np.int16)
img[:, 16:] -= 50
img[19:, :] += 27
img += rng.integers(-3, 4, size=img.shape, dtype=np.int16)
img = img.astype(np.uint8)




gx = cv2.Sobel(img, dx=1, dy=0, ddepth=cv2.CV_32F, ksize=3, scale=1, delta=0)
gy = cv2.Sobel(img, dx=0, dy=1, ddepth=cv2.CV_32F, ksize=3, scale=1, delta=0)

print(np.median(gx[4:14, 15]))
print(np.median(gy[18, 22:32]))