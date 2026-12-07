from matplotlib import pyplot as plt
import numpy as np
import cv2

rs = np.random.RandomState(2026)
img = np.full((100, 100), 60.0)
img[20:60, 30:80] = 170
img = np.clip(img + rs.normal(0, 25, img.shape), 0, 255).astype(np.uint8)

otsu_T, otsu = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)


# cv2.imwrite("otsu_T.jpg", otsu_T)
# cv2.imwrite("otsu_T.jpg", otsu)
# # plt.imshow(out)

# print(otsu_T.shape)
print(otsu.shape)

mask = otsu

k = np.ones((3, 3), np.uint8)
out = cv2.morphologyEx(mask ,cv2.MORPH_OPEN, k) 

print(np.count_nonzero(out))

plt.imshow(out)
plt.show()