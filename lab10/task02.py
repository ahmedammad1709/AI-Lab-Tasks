import os
import sys
import glob
import zipfile
import subprocess
import matplotlib.pyplot as plt
if not os.path.exists("yolov5"):
    subprocess.run(["git", "clone", "https://github.com/ultralytics/yolov5"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-r", "yolov5/requirements.txt"], check=True)
import torch
os.makedirs("test_images", exist_ok=True)
with zipfile.ZipFile("/content/ZipFile.zip") as z:
    z.extractall("test_images")
image_paths = []
for root, dirs, files in os.walk("test_images"):
    for f in files:
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".jfif")):
            image_paths.append(os.path.join(root, f))
image_paths = sorted(image_paths)[:5]
print(image_paths)
model = torch.hub.load("yolov5", "yolov5s", source="local", pretrained=True)
results = model(image_paths)
results.print()
results.save()
detections = results.pandas().xyxy
for path, det in zip(image_paths, detections):
    print(os.path.basename(path), "->", list(det["name"]))
results.render()
for path, img in zip(image_paths, results.ims):
    plt.figure(figsize=(8, 6))
    plt.imshow(img)
    plt.title(os.path.basename(path))
    plt.axis("off")
    plt.show()
