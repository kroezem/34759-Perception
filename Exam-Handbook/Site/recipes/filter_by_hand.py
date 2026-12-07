# RECIPE: linear and non-linear filters on a small grid: mean, weighted kernel, correlation vs convolution,
#         median, sharpening, thresholding, ReLU. Compare by-hand numbers with OpenCV/SciPy.
# Use when: "output value at pixel (m, n)", "apply this kernel", "convolution vs correlation", "median filter".
import numpy as np
import cv2
from scipy import ndimage
np.set_printoptions(suppress=True, precision=3)

# ============ INPUT ===================================================================
f = np.array([[0, 10, 5, 7, 0],
              [5, 11, 6, 8, 3],
              [9, 22, 4, 5, 1],
              [2, 9, 14, 6, 7],
              [3, 10, 15, 12, 9]], dtype=float)          # slide 30's local image data
w = np.array([[1, 2, 3],
              [4, 5, 6],
              [7, 8, 9]], dtype=float)                   # any kernel (here NOT symmetric, so corr != conv)
M, N = 2, 2                                              # output pixel (row m, col n)
# =====================================================================================

k = w.shape[0] // 2                                     # kernel size 2k+1
patch = f[M - k:M + k + 1, N - k:N + k + 1]
corr = np.sum(w * patch)                                 # cross-correlation: S(m,n) = Σ w(i,j) f(m+i, n+j)
conv = np.sum(np.flip(w) * patch)                        # convolution: kernel rotated 180°: Σ w(i,j) f(m-i, n-j)
mean = patch.mean()                                      # mean filter: all weights 1/(2k+1)^2
print("patch:\n", patch)
print(f"correlation = {corr},  convolution = {conv},  3x3 mean = {mean:.3f},  median = {np.median(patch)}")

# Whole-image versions. OpenCV filter2D does CORRELATION; scipy.ndimage.convolve does CONVOLUTION.
print("cv2.filter2D (corr) at pixel:", cv2.filter2D(f, -1, w, borderType=cv2.BORDER_CONSTANT)[M, N])
print("ndimage.correlate     :", ndimage.correlate(f, w, mode="constant")[M, N])
print("ndimage.convolve      :", ndimage.convolve(f, w, mode="constant")[M, N])
print("cv2.blur 3x3 (mean)   :", cv2.blur(f, (3, 3))[M, N])
print("cv2.medianBlur 3x3    :", cv2.medianBlur(f.astype(np.uint8), 3)[M, N])
# Borders: OpenCV's default border is REFLECT_101 (dcb|abcd|cba), not zeros. Say which one you use.

# Sharpening (slides 39-43): f_sharp = f + α (f - blur(f)) = ((1+α) identity - α box) * f
alpha = 1.0
ident = np.zeros((3, 3)); ident[1, 1] = 1
sharp_kernel = (1 + alpha) * ident - alpha * np.ones((3, 3)) / 9     # = [[0,0,0],[0,2,0],[0,0,0]] - box/9 for α=1
print("sharpening kernel (α=1):\n", sharp_kernel, "\nsharpened pixel:", np.sum(sharp_kernel * patch))

# Thresholding (slide 45): g = 255 if f > A else 0.   Rectification (slide 47): g = max(f, 0)
A = 8
print("threshold A=8:\n", np.where(f > A, 255, 0))
print("ReLU of [-3, 0, 2]:", np.maximum(np.array([-3, 0, 2]), 0))
