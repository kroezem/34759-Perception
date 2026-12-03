"""Check exam-style kernel arithmetic and threshold boundary cases."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def kernel_response(image, kernel, *, operation="correlation", padding="valid"):
    """Stride 1; valid output, zero border, or edge-replicated border."""
    # Signed float avoids integer wraparound and keeps fractional coefficients. Correlation uses
    # the kernel as given; convolution flips both axes.
    image = np.asarray(image, dtype=float)
    kernel = np.asarray(kernel, dtype=float)
    if operation == "convolution":
        kernel = kernel[::-1, ::-1]
    elif operation != "correlation":
        raise ValueError("Choose correlation or convolution.")
    # An odd kernel has a unique center. Symmetric padding preserves shape; valid mode outputs
    # only positions with complete support.
    if padding != "valid":
        if any(n % 2 == 0 for n in kernel.shape):
            raise ValueError("Choose an anchor for an even-sized kernel.")
        sizes = tuple((n // 2, n // 2) for n in kernel.shape)
        image = np.pad(image, sizes, mode=padding)
    # The window view supplies axes [out_y, out_x, kernel_y, kernel_x]. Sum products over only
    # the last two axes.
    return np.einsum("xyij,ij->xy", sliding_window_view(image, kernel.shape), kernel)


def run():
    image = np.array([[10, 4, 8], [2, 4, 9], [1, 6, 3]])
    mean_kernel = np.ones((3, 3)) / 9
    # An antisymmetric derivative shows the sign change on flipping. A symmetric mean kernel
    # would hide the convolution/correlation distinction.
    dx = np.array([[-1, 0, 1]])
    xcorr = kernel_response(image, dx)
    conv = kernel_response(image, dx, operation="convolution")
    mean = kernel_response(image, mean_kernel)
    vals = np.array([224, 225, 226])
    # This inverted binary rule includes values exactly equal to the threshold; adjacent samples
    # test the boundary.
    invert = np.where(vals <= 225, 255, 0)
    print("Center derivative, correlation/convolution:", xcorr[1, 0], conv[1, 0])
    print("Mean filter center:", mean.item())
    print("Inverted binary threshold for [224,225,226]:", invert.tolist())
    print("Mean, zero padded:\n", np.round(kernel_response(image, mean_kernel, padding="constant"), 2))
    print("Mean, replicated border:\n", np.round(kernel_response(image, mean_kernel, padding="edge"), 2))
    assert xcorr[1, 0] == 7 and conv[1, 0] == -7
    assert np.isclose(mean.item(), 47/9) and invert.tolist() == [255, 255, 0]


if __name__ == "__main__":
    run()
