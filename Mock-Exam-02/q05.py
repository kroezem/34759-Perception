import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage

rng = np.random.default_rng(20260205) 
img = np.full((7, 7), 12.0) 
img[1:4, 3:6] += rng.permutation([0, 0, 0, 0, 0, 0, 9, 18, 27]).reshape(3, 3) 
blur = cv2.blur(img, (3, 3))
print(blur[2,4])

w = np.ones((3,3))/9

conv = ndimage.correlate(img, w, mode="constant")

print(conv[2,4])

plt.imshow(img)