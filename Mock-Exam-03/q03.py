import cv2
import numpy as np
from matplotlib import pyplot as plt


rng = np.random.default_rng(413)
img = np.full((28, 36), 35, dtype=np.int16)
img[6:23, 8:28] = 170
img += rng.integers(-7, 8, size=img.shape, dtype=np.int16)
idx = rng.choice(img.size, size=85, replace=False)
img.flat[idx[:50]] = 255
img.flat[idx[50:]] = 0
img = img.astype(np.uint8)

_, mask = cv2.threshold(img, 135, 255, cv2.THRESH_BINARY)

masked = img * mask

print(np.count_nonzero(masked))


blur = cv2.medianBlur(img, 3)
_, mask = cv2.threshold(blur, 135, 255, cv2.THRESH_BINARY)
masked = blur * mask

print(np.count_nonzero(masked))
