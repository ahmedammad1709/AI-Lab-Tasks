import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.transforms as transforms

from torchvision.datasets import CIFAR10
from torch.utils.data import DataLoader, TensorDataset

import matplotlib.pyplot as plt
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor()
])

train_set = CIFAR10(root="./data", train=True, download=True, transform=transform)
test_set = CIFAR10(root="./data", train=False, download=True, transform=transform)

def collect(dataset):
    return torch.cat([imgs for imgs, _ in DataLoader(dataset, batch_size=1000)])

train_gray = collect(train_set)
test_gray = collect(test_set)
print("Train grayscale:", train_gray.shape)
print("Test  grayscale:", test_gray.shape)

sobel_x = torch.tensor([[-1., 0., 1.],
                        [-2., 0., 2.],
                        [-1., 0., 1.]]).view(1, 1, 3, 3)
sobel_y = torch.tensor([[-1., -2., -1.],
                        [0., 0., 0.],
                        [1., 2., 1.]]).view(1, 1, 3, 3)

def make_edge_maps(gray):
    padded = F.pad(gray, (1, 1, 1, 1), mode="replicate")
    gx = F.conv2d(padded, sobel_x)
    gy = F.conv2d(padded, sobel_y)
    edges = torch.sqrt(gx ** 2 + gy ** 2)
    max_value = edges.amax(dim=(1, 2, 3), keepdim=True)
    return edges / (max_value + 1e-8)

train_edges = make_edge_maps(train_gray)
test_edges = make_edge_maps(test_gray)

train_gray = (train_gray - 0.5) / 0.5
test_gray = (test_gray - 0.5) / 0.5
train_edges = (train_edges - 0.5) / 0.5
test_edges = (test_edges - 0.5) / 0.5

print("Grayscale range:", train_gray.min().item(), "to", train_gray.max().item())
print("Edge map range :", train_edges.min().item(), "to", train_edges.max().item())

fig, axes = plt.subplots(2, 6, figsize=(14, 5))
for i in range(6):
    axes[0, i].imshow((train_gray[i, 0] + 1) / 2, cmap="gray")
    axes[0, i].set_title("Grayscale")
    axes[0, i].axis("off")
    axes[1, i].imshow((train_edges[i, 0] + 1) / 2, cmap="gray")
    axes[1, i].set_title("Sobel edge map")
    axes[1, i].axis("off")
plt.tight_layout()
plt.show()

batch_size = 128
train_loader = DataLoader(TensorDataset(train_gray, train_edges), batch_size=batch_size, shuffle=True)

class Generator(nn.Module):

    def __init__(self):
        super(Generator, self).__init__()

        self.model = nn.Sequential(
            nn.Conv2d(1, 64, 3, 1, 1),
            nn.LeakyReLU(0.2),

            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),

            nn.Conv2d(128, 128, 3, 1, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),

            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),

            nn.Conv2d(64, 1, 3, 1, 1),
            nn.Tanh()
        )

    def forward(self, gray):
        return self.model(gray)

class Discriminator(nn.Module):

    def __init__(self):
        super(Discriminator, self).__init__()

        self.model = nn.Sequential(
            nn.Conv2d(2, 64, 4, 2, 1),
            nn.LeakyReLU(0.2),

            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),

            nn.Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),

            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 1),
            nn.Sigmoid()
        )

    def forward(self, gray, edge):
        pair = torch.cat([gray, edge], dim=1)
        return self.model(pair)

generator = Generator().to(device)
discriminator = Discriminator().to(device)

criterion = nn.BCELoss()
optimizer_G = optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
optimizer_D = optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))

print(generator)
print(discriminator)

epochs = 20

G_losses = []
D_losses = []

for epoch in range(epochs):

    total_G_loss = 0
    total_D_loss = 0

    for gray, real_edge in train_loader:

        gray = gray.to(device)
        real_edge = real_edge.to(device)
        current_batch = gray.size(0)

        real_labels = torch.ones(current_batch, 1, device=device)
        fake_labels = torch.zeros(current_batch, 1, device=device)

        optimizer_D.zero_grad()

        real_output = discriminator(gray, real_edge)
        real_loss = criterion(real_output, real_labels)

        fake_edge = generator(gray)
        fake_output = discriminator(gray, fake_edge.detach())
        fake_loss = criterion(fake_output, fake_labels)

        D_loss = real_loss + fake_loss
        D_loss.backward()
        optimizer_D.step()

        optimizer_G.zero_grad()

        output = discriminator(gray, fake_edge)
        G_loss = criterion(output, real_labels)

        G_loss.backward()
        optimizer_G.step()

        total_D_loss += D_loss.item()
        total_G_loss += G_loss.item()

    avg_D_loss = total_D_loss / len(train_loader)
    avg_G_loss = total_G_loss / len(train_loader)
    D_losses.append(avg_D_loss)
    G_losses.append(avg_G_loss)

    print(f"Epoch [{epoch+1}/{epochs}]  D Loss: {avg_D_loss:.4f}  G Loss: {avg_G_loss:.4f}")

plt.figure(figsize=(10, 5))
plt.plot(G_losses, label="Generator Loss")
plt.plot(D_losses, label="Discriminator Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("cGAN Training Loss")
plt.legend()
plt.grid(True)
plt.show()

generator.eval()

with torch.no_grad():
    sample_gray = test_gray[:8].to(device)
    sample_fake = generator(sample_gray).cpu()
sample_gray = sample_gray.cpu()
sample_real = test_edges[:8]

fig, axes = plt.subplots(3, 8, figsize=(18, 7))
for i in range(8):
    mse_i = F.mse_loss((sample_fake[i] + 1) / 2, (sample_real[i] + 1) / 2).item()

    axes[0, i].imshow((sample_gray[i, 0] + 1) / 2, cmap="gray")
    axes[0, i].set_title("Input (gray)")
    axes[1, i].imshow((sample_real[i, 0] + 1) / 2, cmap="gray")
    axes[1, i].set_title("Ground truth")
    axes[2, i].imshow((sample_fake[i, 0] + 1) / 2, cmap="gray")
    axes[2, i].set_title(f"Generated\nMSE={mse_i:.4f}")
    for r in range(3):
        axes[r, i].axis("off")
plt.tight_layout()
plt.show()

generator.eval()
all_fake = []

with torch.no_grad():
    for i in range(0, len(test_gray), 500):
        batch = test_gray[i:i + 500].to(device)
        all_fake.append(generator(batch).cpu())
all_fake = torch.cat(all_fake)

fake_01 = (all_fake + 1) / 2
real_01 = (test_edges + 1) / 2

mse_gan = F.mse_loss(fake_01, real_01).item()
mse_blank = F.mse_loss(torch.zeros_like(real_01), real_01).item()
per_image_mse = ((fake_01 - real_01) ** 2).mean(dim=(1, 2, 3))

print("=" * 50)
print("cGAN EVALUATION (CIFAR-10 test set, 10,000 images)")
print("=" * 50)
print(f"Epochs trained             : {epochs}")
print(f"MSE of generated edge maps : {mse_gan:.5f}")
print(f"MSE of blank (all black)   : {mse_blank:.5f}   <- baseline")
print(f"Best image MSE             : {per_image_mse.min().item():.5f}")
print(f"Worst image MSE            : {per_image_mse.max().item():.5f}")
print("=" * 50)

order = per_image_mse.argsort()
picks = list(order[:4]) + list(order[-4:])
fig, axes = plt.subplots(3, 8, figsize=(18, 7))
for col, idx in enumerate(picks):
    idx = int(idx)
    axes[0, col].imshow((test_gray[idx, 0] + 1) / 2, cmap="gray")
    axes[0, col].set_title("Best" if col < 4 else "Worst")
    axes[1, col].imshow(real_01[idx, 0], cmap="gray")
    axes[1, col].set_title("Ground truth")
    axes[2, col].imshow(fake_01[idx, 0], cmap="gray")
    axes[2, col].set_title(f"Generated\nMSE={per_image_mse[idx]:.4f}")
    for r in range(3):
        axes[r, col].axis("off")
plt.tight_layout()
plt.show()
