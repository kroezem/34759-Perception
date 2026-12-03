"""Image I/O, kernels, masks, connected components, and recoloring."""
from pathlib import Path
import cv2 as cv
import numpy as np


# Build a repeatable scene with a known component count; NumPy indexes [row, column], while OpenCV
# drawings take (x, y).
def synthetic():
    image = np.full((150, 260, 3), (55, 125, 45), np.uint8)  # BGR: green
    for center, radius in [((54, 68), 23), ((131, 88), 19), ((209, 58), 26)]:
        cv.circle(image, center, radius, (30, 30, 225), -1)
    image[16, 16] = (20, 20, 255)  # stray bright red pixel
    return image


def red_mask(bgr):
    hsv = cv.cvtColor(bgr, cv.COLOR_BGR2HSV)
    # OpenCV encodes uint8 hue in [0, 179]. Red crosses the hue seam, so union the low and high
    # ranges; saturation/value floors remove gray and dark pixels.
    lo = cv.inRange(hsv, (0, 100, 60), (10, 255, 255))
    hi = cv.inRange(hsv, (170, 100, 60), (179, 255, 255))
    return cv.bitwise_or(lo, hi)


def separate_objects(mask, min_area=30):
    # An opening (erosion then dilation) suppresses islands smaller than the structuring element
    # while retaining the larger disks.
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
    clean = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel)
    count, labels, stats, centers = cv.connectedComponentsWithStats(clean, connectivity=8)
    # Label 0 is background. CC_STAT_AREA counts pixels, and 8-connectivity considers diagonal
    # contacts connected.
    kept = [k for k in range(1, count) if stats[k, cv.CC_STAT_AREA] >= min_area]
    # External contours follow the cleaned mask's outlines. Unlike kept labels, they are not
    # filtered by min_area here.
    contours, _ = cv.findContours(clean, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    return clean, labels, kept, centers, contours


def rotate_full_canvas(image, angle):
    h, w = image.shape[:2]
    center = (w / 2, h / 2)
    transform = cv.getRotationMatrix2D(center, angle, 1)
    # Project both image axes onto the rotated axes to find a bounding canvas, then shift the
    # old center to the new center before warping.
    a, b = np.abs(transform[0, :2])
    new_w, new_h = int(np.ceil(w*a + h*b)), int(np.ceil(w*b + h*a))
    transform[:, 2] += np.array([new_w / 2, new_h / 2]) - center
    return cv.warpAffine(image, transform, (new_w, new_h))


def run():
    image = synthetic()
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    # Slices use half-open [y0:y1, x0:x1] intervals; resize instead takes (width, height).
    # INTER_AREA is suitable for shrinking.
    roi = image[45:102, 30:80]
    small = cv.resize(image, (130, 75), interpolation=cv.INTER_AREA)
    # Compare uniform smoothing, Gaussian weighting, and a median that resists impulse noise.
    # For thresholding, Otsu picks one global split; adaptive uses a local window. Keep Sobel in
    # float so negative gradients survive.
    kernels = {
        "mean": cv.blur(gray, (5, 5)),
        "gaussian": cv.GaussianBlur(gray, (5, 5), sigmaX=1.2),
        "median": cv.medianBlur(gray, 5),
        "otsu": cv.threshold(gray, 0, 255, cv.THRESH_BINARY_INV | cv.THRESH_OTSU)[1],
        "adaptive": cv.adaptiveThreshold(gray, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, 31, 5),
        "sobel_x": cv.Sobel(gray, cv.CV_32F, 1, 0, ksize=3),
    }
    clean, labels, kept, centers, contours = separate_objects(red_mask(image))
    recolored = image.copy()
    recolored[labels == kept[0]] = (255, 100, 20)
    hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)
    green = cv.inRange(hsv, (35, 40, 35), (95, 255, 255)) != 0
    # Append a singleton channel axis so each boolean selects a whole BGR triplet, rather than
    # one color channel at a time.
    composite = np.where(green[..., None], np.array([35, 25, 80], np.uint8), image)
    rot = rotate_full_canvas(image, 30)
    assert len(kept) == len(contours) == 3 and roi.shape[:2] == (57, 50)
    assert small.shape[:2] == (75, 130) and kernels["sobel_x"].min() < 0
    print("Three red components, centers (x,y):", np.round(centers[kept], 1))
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    for name, result in {"source": image, "red_mask": clean, "recolored": recolored,
                         "composite": composite, "rotated": rot}.items():
        if not cv.imwrite(str(out / f"01_{name}.png"), result):
            raise OSError(f"Could not write {name}")
    print("See outputs/01_*.png in VS Code.")


if __name__ == "__main__":
    run()
