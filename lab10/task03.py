import torch
import torchvision.models as models
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from PIL import Image
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.eval()
conv_features = []
layer1_features = []
def conv_hook(module, input, output):
    conv_features.append(output.detach())
def layer1_hook(module, input, output):
    layer1_features.append(output.detach())
model.conv1.register_forward_hook(conv_hook)
model.layer1.register_forward_hook(layer1_hook)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]   )])
image_paths = ['/content/test_images1/CAT', '/content/test_images1/Laptop']
for image_path in image_paths:
    image = Image.open(image_path).convert('RGB')
    input_tensor = transform(image).unsqueeze(0)
    conv_features.clear()
    layer1_features.clear()
    with torch.no_grad():
        model(input_tensor)
    conv_maps = conv_features[0][0]
    layer1_maps = layer1_features[0][0]
    fig, axes = plt.subplots(3, 8, figsize=(16, 8))
    axes[0, 0].imshow(image.resize((224, 224)))
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')
    for i in range(1, 8):
        axes[0, i].axis('off')
    for i in range(8):
        axes[1, i].imshow(conv_maps[i].cpu(), cmap='viridis')
        axes[1, i].set_title(f'Conv1 Map {i+1}')
        axes[1, i].axis('off')
        axes[2, i].imshow(layer1_maps[i].cpu(), cmap='viridis')
        axes[2, i].set_title(f'Layer1 Map {i+1}')
        axes[2, i].axis('off')
    axes[1, 0].set_ylabel('Initial Conv Layer')
    axes[2, 0].set_ylabel('Layer1')
    plt.suptitle(f'ResNet18 Feature Maps: {image_path}')
    plt.tight_layout()
    plt.show()
