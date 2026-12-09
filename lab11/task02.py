import os
import sys
import time
import subprocess
if not os.path.exists("yolov5"):
    subprocess.run(["git", "clone", "https://github.com/ultralytics/yolov5"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-r", "yolov5/requirements.txt"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "opencv-python"], check=True)
import cv2
import torch
import matplotlib.pyplot as plt
from IPython.display import clear_output
model = torch.hub.load("yolov5", "yolov5s", source="local", pretrained=True)
videos = [f for f in os.listdir("input-videos") if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv", ".webm"))]
video_path = os.path.join("input-videos", videos[0])
print("Video:", video_path)
cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS)
max_frames = int(fps * 5)
frame_count = 0
total_time = 0
detected_classes = set()
while cap.isOpened() and frame_count < max_frames:
    ret, frame = cap.read()
    if not ret:
        break
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    start = time.time()
    results = model(rgb)
    total_time += time.time() - start
    detected_classes.update(results.pandas().xyxy[0]["name"])
    results.render()
    annotated = results.ims[0]
    clear_output(wait=True)
    plt.figure(figsize=(8, 6))
    plt.imshow(annotated)
    plt.title(f"Frame {frame_count + 1}")
    plt.axis("off")
    plt.show()
    frame_count += 1
cap.release()
print("Frames processed:", frame_count)
print("Classes detected:", sorted(detected_classes))
print("Average time per frame: %.1f ms" % (total_time / frame_count * 1000))
print("Detection speed: %.1f FPS" % (frame_count / total_time))
