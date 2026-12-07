

import cv2
import numpy as np

img = cv2.imread("/Users/makro/Projects/DTU/Perception/Exam-Reference/Interactive/assets/2020/06-input.jpg",cv2.IMREAD_GRAYSCALE)

print(img.shape)

corners = cv2.cornerHarris(img, blockSize=2, ksize=3, k=0.04)

mask = corners > 0.01 

print(np.count_nonzero(corners[mask]))