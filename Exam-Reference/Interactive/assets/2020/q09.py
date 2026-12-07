
import cv2

img = cv2.imread("/Users/makro/Projects/DTU/Perception/Exam-Reference/Interactive/assets/2020/06-input.jpg",cv2.IMREAD_GRAYSCALE)

canny = cv2.Canny(img, threshold1=100, threshold2 = 200)

hough = cv2.HoughLines(canny, rho=1, theta=0.0017, threshold=200)

print(len(hough))
