import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms

from torchvision.datasets import FashionMNIST
from torchvision.utils import save_image, make_grid
from torch.utils.data import DataLoader

import matplotlib.pyplot as plt
import numpy as np

from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.inception import InceptionScore

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_dataset = FashionMNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

batch_size = 128
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

print("Total training images:", len(train_dataset))
print("Classes:", train_dataset.classes)

images, labels = next(iter(train_loader))

fig, axes = plt.subplots(2, 5, figsize=(10, 5))
for i, ax in enumerate(axes.flat):
    image = (images[i].squeeze().numpy() + 1) / 2
    ax.imshow(image, cmap="gray")
    ax.set_title(train_dataset.classes[labels[i].item()])
    ax.axis("off")
plt.tight_layout()
plt.show()

class Generator(nn.Module):

    def __init__(self, noise_dim=100):
        super(Generator, self).__init__()

        self.model = nn.Sequential(
            nn.Linear(noise_dim, 256),
            nn.ReLU(True),

            nn.Linear(256, 512),
            nn.ReLU(True),

            nn.Linear(512, 1024),
            nn.ReLU(True),

            nn.Linear(1024, 784),
            nn.Tanh()
        )

    def forward(self, z):
        image = self.model(z)
        return image.view(-1, 1, 28, 28)

class Discriminator(nn.Module):

    def __init__(self):
        super(Discriminator, self).__init__()

        self.model = nn.Sequential(
            nn.Flatten(),

            nn.Linear(784, 512),
            nn.LeakyReLU(0.2),

            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),

            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, image):
        return self.model(image)

noise_dim = 100

generator = Generator(noise_dim).to(device)
discriminator = Discriminator().to(device)

criterion = nn.BCELoss()

optimizer_G = optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
optimizer_D = optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))

print(generator)
print(discriminator)

def show_grid(images, title):
    grid = make_grid(images, nrow=8, normalize=True, value_range=(-1, 1))
    plt.figure(figsize=(7, 7))
    plt.imshow(grid.permute(1, 2, 0).cpu())
    plt.axis("off")
    plt.title(title)
    plt.show()

epochs = 15

G_losses = []
D_losses = []

fixed_noise = torch.randn(64, noise_dim, device=device)

for epoch in range(epochs):

    total_G_loss = 0
    total_D_loss = 0

    for real_images, _ in train_loader:

        real_images = real_images.to(device)
        current_batch = real_images.size(0)

        real_labels = torch.ones(current_batch, 1, device=device)
        fake_labels = torch.zeros(current_batch, 1, device=device)

        optimizer_D.zero_grad()

        real_output = discriminator(real_images)
        real_loss = criterion(real_output, real_labels)

        noise = torch.randn(current_batch, noise_dim, device=device)
        fake_images = generator(noise)

        fake_output = discriminator(fake_images.detach())
        fake_loss = criterion(fake_output, fake_labels)

        D_loss = real_loss + fake_loss
        D_loss.backward()
        optimizer_D.step()

        optimizer_G.zero_grad()

        noise = torch.randn(current_batch, noise_dim, device=device)
        generated_images = generator(noise)

        output = discriminator(generated_images)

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

    if epoch == 0 or (epoch + 1) % 5 == 0:
        generator.eval()
        with torch.no_grad():
            sample_images = generator(fixed_noise)
        save_image(sample_images, f"generated_epoch_{epoch+1}.png",
                   nrow=8, normalize=True, value_range=(-1, 1))
        show_grid(sample_images, f"Generated images after epoch {epoch+1}")
        generator.train()

plt.figure(figsize=(10, 5))
plt.plot(G_losses, label="Generator Loss")
plt.plot(D_losses, label="Discriminator Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("GAN Training Loss")
plt.legend()
plt.grid(True)
plt.show()

generator.eval()

with torch.no_grad():
    noise = torch.randn(64, noise_dim, device=device)
    generated_images = generator(noise)

save_image(generated_images, "generated_final.png", nrow=8, normalize=True, value_range=(-1, 1))
show_grid(generated_images, "Generated Fashion-MNIST images")

def to_uint8_rgb(images):
    images = ((images + 1) / 2 * 255).clamp(0, 255).to(torch.uint8)
    return images.repeat(1, 3, 1, 1)

num_images = 10000

fid = FrechetInceptionDistance(feature=2048, normalize=False).to(device)

real_count = 0
for real_images, _ in train_loader:
    real_images = real_images[: num_images - real_count].to(device)
    fid.update(to_uint8_rgb(real_images), real=True)
    real_count += real_images.size(0)
    if real_count >= num_images:
        break

generator.eval()
generated_count = 0
with torch.no_grad():
    while generated_count < num_images:
        current_batch = min(128, num_images - generated_count)
        noise = torch.randn(current_batch, noise_dim, device=device)
        fid.update(to_uint8_rgb(generator(noise)), real=False)
        generated_count += current_batch

fid_score = fid.compute()
print("FID Score:", fid_score.item())

inception_score = InceptionScore(normalize=False, splits=10).to(device)

generator.eval()
generated_count = 0
with torch.no_grad():
    while generated_count < num_images:
        current_batch = min(128, num_images - generated_count)
        noise = torch.randn(current_batch, noise_dim, device=device)
        inception_score.update(to_uint8_rgb(generator(noise)))
        generated_count += current_batch

is_mean, is_std = inception_score.compute()
print("Inception Score:", is_mean.item())
print("Standard Deviation:", is_std.item())

print("=" * 45)
print("GAN PERFORMANCE EVALUATION")
print("=" * 45)
print(f"Dataset          : Fashion-MNIST")
print(f"Training Epochs  : {epochs}")
print(f"Noise Dimension  : {noise_dim}")
print(f"Learning Rate    : 0.0002")
print(f"Batch Size       : 128")
print("-" * 45)
print(f"FID Score        : {fid_score.item():.4f}   (lower is better)")
print(f"Inception Score  : {is_mean.item():.4f}   (higher is better)")
print(f"IS Std Deviation : {is_std.item():.4f}")
print("=" * 45)
