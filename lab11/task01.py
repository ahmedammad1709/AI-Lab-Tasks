import torch
import cv2
import os
import matplotlib.pyplot as plt
model = torch.hub.load('.', 'yolov5s', source='local', pretrained=True)
image_folder = '/content/test_images1'
if os.path.exists(image_folder):
    for root, dirs, files in os.walk(image_folder):
        for image_name in files:
            if image_name.lower().endswith(('.jpg', '.jpeg', '.png', '.jfif')) or image_name in ['CAT', 'Laptop']:
                image_path = os.path.join(root, image_name)
                results = model(image_path)
                results.print()
                plt.figure(figsize=(10, 8))
                plt.imshow(results.ims[0])
                plt.axis('off')
                plt.title(image_name)
                plt.show()
else:
    print(f"Directory '{image_folder}' not found. Please verify its location relative to the current directory.")
