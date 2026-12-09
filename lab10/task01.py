import cv2
import numpy as np
import matplotlib.pyplot as plt
image_paths = ["/content/animal.jfif", "/content/building.jpg", "/content/car.jfif"]
def edge_filters(gray):
    canny = cv2.Canny(gray, 100, 200)
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel = cv2.convertScaleAbs(cv2.magnitude(sobel_x, sobel_y))
    laplacian = cv2.convertScaleAbs(cv2.Laplacian(gray, cv2.CV_64F))
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    log = cv2.convertScaleAbs(cv2.Laplacian(blurred, cv2.CV_64F))
    return canny, sobel, laplacian, log
for i, path in enumerate(image_paths, start=1):
    img = cv2.imread(path)
    if img is None:
        print("Could not read", path)
        continue
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    canny, sobel, laplacian, log = edge_filters(gray)
    titles = ["Original", "Canny (100,200)", "Sobel", "Laplacian", "LoG"]
    images = [cv2.cvtColor(img, cv2.COLOR_BGR2RGB), canny, sobel, laplacian, log]
    plt.figure(figsize=(20, 4))
    for j in range(5):
        plt.subplot(1, 5, j + 1)
        plt.imshow(images[j], cmap=None if j == 0 else "gray")
        plt.title(titles[j])
        plt.axis("off")
    plt.suptitle(f"Image {i}: Edge Detection Comparison")
    plt.tight_layout()
    plt.savefig(f"result_image{i}.png")
    plt.show()
    canny_low = cv2.Canny(gray, 50, 150)
    canny_orig = cv2.Canny(gray, 100, 200)
    canny_high = cv2.Canny(gray, 150, 250)
    titles = ["Original", "Canny (50,150)", "Canny (100,200)", "Canny (150,250)"]
    images = [cv2.cvtColor(img, cv2.COLOR_BGR2RGB), canny_low, canny_orig, canny_high]
    plt.figure(figsize=(16, 4))
    for j in range(4):
        plt.subplot(1, 4, j + 1)
        plt.imshow(images[j], cmap=None if j == 0 else "gray")
        plt.title(titles[j])
        plt.axis("off")
    plt.suptitle(f"Image {i}: Canny Threshold Comparison")
    plt.tight_layout()
    plt.savefig(f"canny_thresholds_image{i}.png")
    plt.show()
