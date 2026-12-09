import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import data
img = data.page()
print(f"Image Shape: {img.shape} | Data Type: {img.dtype} | Pixel Range: [{img.min()}, {img.max()}]")
np.random.seed(42)
noisy = img.copy()
total_pixels = noisy.size
num_noisy = int(0.05 * total_pixels)
random_indices = np.random.choice(total_pixels, num_noisy, replace=False)
half = num_noisy // 2
noisy.flat[random_indices[:half]] = 0
noisy.flat[random_indices[half:]] = 255
mean_blur = cv2.blur(noisy, (5, 5))
gauss_blur = cv2.GaussianBlur(noisy, (5, 5), sigmaX=1.5)
median_blur = cv2.medianBlur(noisy, 5)
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
denoising_results = [
    ("Noisy (5% S&P)", noisy),
    ("Mean 5x5", mean_blur),
    ("Gaussian 5x5", gauss_blur),
    ("Median 5x5", median_blur)
]
for ax, (title, im) in zip(axes, denoising_results):
    ax.imshow(im, cmap="gray")
    ax.set_title(title)
    ax.axis("off")
plt.tight_layout()
plt.show()
psnr_mean = cv2.PSNR(img, mean_blur)
psnr_gauss = cv2.PSNR(img, gauss_blur)
psnr_median = cv2.PSNR(img, median_blur)
print(f"PSNR (Clean vs Mean 5x5):     {psnr_mean:.2f} dB")
print(f"PSNR (Clean vs Gaussian 5x5): {psnr_gauss:.2f} dB")
print(f"PSNR (Clean vs Median 5x5):   {psnr_median:.2f} dB")
sharpen_k = np.array([
    [ 0, -1,  0],[-1,  5, -1],[ 0, -1,  0]], dtype=np.float32)
sharpened = cv2.filter2D(median_blur, -1, sharpen_k)
sobel_x = cv2.Sobel(sharpened, cv2.CV_64F, 1, 0, ksize=3)
sobel_y = cv2.Sobel(sharpened, cv2.CV_64F, 0, 1, ksize=3)
sobel = cv2.convertScaleAbs(np.hypot(sobel_x, sobel_y))
canny_pair1 = cv2.Canny(sharpened, 50, 150)
canny_pair2 = cv2.Canny(sharpened, 100, 200)
diag_k = np.array([
    [2,  1,  0],[1,  0, -1],[0, -1, -2]], dtype=np.float32)
diag_edges = cv2.filter2D(sharpened, -1, diag_k)
fig, axes = plt.subplots(1, 5, figsize=(18, 4))
edge_results = [
    ("Sharpened (Median)", sharpened),
    ("Sobel Magnitude", sobel),
    ("Canny (50, 150)", canny_pair1),
    ("Canny (100, 200)", canny_pair2),
    ("Custom Diagonal 3x3", diag_edges)]
for ax, (title, im) in zip(axes, edge_results):
    ax.imshow(im, cmap="gray")
    ax.set_title(title)
    ax.axis("off")
plt.tight_layout()
plt.show()
def my_conv2d(image, kernel):
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(image.astype(np.float32), ((ph, ph), (pw, pw)), mode="constant")
    out = np.zeros_like(image, dtype=np.float32)
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            out[i, j] = np.sum(padded[i:i+kh, j:j+kw] * kernel)
    return out
patch = sharpened[:32, :32]
manual_out = my_conv2d(patch, sharpen_k)
opencv_out = cv2.filter2D(patch.astype(np.float32), -1, sharpen_k, borderType=cv2.BORDER_CONSTANT)
print("Max abs difference (my_conv2d vs cv2.filter2D):", np.abs(manual_out - opencv_out).max())
