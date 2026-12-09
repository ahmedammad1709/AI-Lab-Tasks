import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

df = df[["Survived", "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]].copy()
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

numeric_cols = ["Age", "SibSp", "Parch", "Fare"]
categorical_cols = ["Pclass", "Sex", "Embarked"]

df = pd.get_dummies(df, columns=categorical_cols, dtype=float)

X = df.drop(columns=["Survived"])
y = df["Survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
X_train = X_train.copy()
X_test = X_test.copy()

scaler = MinMaxScaler()
X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])
X_test = X_test.clip(0, 1)

print("Training samples:", len(X_train))
print("Testing samples :", len(X_test))
print("Number of features:", X_train.shape[1])
X_train.head()

real_table = pd.concat([X_train, y_train], axis=1)
columns = list(real_table.columns)

real_data = torch.tensor(real_table.values.astype("float32"))
num_features = real_data.shape[1]

batch_size = 64
train_loader = DataLoader(TensorDataset(real_data), batch_size=batch_size, shuffle=True)

print("Values per sample (features + label):", num_features)

class Generator(nn.Module):

    def __init__(self, noise_dim, out_dim):
        super(Generator, self).__init__()

        self.model = nn.Sequential(
            nn.Linear(noise_dim, 128),
            nn.ReLU(True),

            nn.Linear(128, 256),
            nn.ReLU(True),

            nn.Linear(256, out_dim),
            nn.Sigmoid()
        )

    def forward(self, z):
        return self.model(z)

class Discriminator(nn.Module):

    def __init__(self, in_dim):
        super(Discriminator, self).__init__()

        self.model = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LeakyReLU(0.2),

            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),

            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x)

noise_dim = 100

generator = Generator(noise_dim, num_features).to(device)
discriminator = Discriminator(num_features).to(device)

criterion = nn.BCELoss()
optimizer_G = optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
optimizer_D = optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))

print(generator)
print(discriminator)

epochs = 300

G_losses = []
D_losses = []

for epoch in range(epochs):

    total_G_loss = 0
    total_D_loss = 0

    for (real_batch,) in train_loader:

        real_batch = real_batch.to(device)
        current_batch = real_batch.size(0)

        real_labels = torch.ones(current_batch, 1, device=device)
        fake_labels = torch.zeros(current_batch, 1, device=device)

        optimizer_D.zero_grad()

        real_output = discriminator(real_batch)
        real_loss = criterion(real_output, real_labels)

        noise = torch.randn(current_batch, noise_dim, device=device)
        fake_batch = generator(noise)

        fake_output = discriminator(fake_batch.detach())
        fake_loss = criterion(fake_output, fake_labels)

        D_loss = real_loss + fake_loss
        D_loss.backward()
        optimizer_D.step()

        optimizer_G.zero_grad()

        output = discriminator(fake_batch)
        G_loss = criterion(output, real_labels)
        G_loss.backward()
        optimizer_G.step()

        total_D_loss += D_loss.item()
        total_G_loss += G_loss.item()

    avg_D_loss = total_D_loss / len(train_loader)
    avg_G_loss = total_G_loss / len(train_loader)
    D_losses.append(avg_D_loss)
    G_losses.append(avg_G_loss)

    if (epoch + 1) % 25 == 0 or epoch == 0:
        print(f"Epoch [{epoch+1}/{epochs}]  D Loss: {avg_D_loss:.4f}  G Loss: {avg_G_loss:.4f}")

plt.figure(figsize=(10, 5))
plt.plot(G_losses, label="Generator Loss")
plt.plot(D_losses, label="Discriminator Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Tabular GAN Training Loss")
plt.legend()
plt.grid(True)
plt.show()

generator.eval()

with torch.no_grad():
    noise = torch.randn(len(real_data), noise_dim, device=device)
    synthetic = generator(noise).cpu().numpy()

synthetic_df = pd.DataFrame(synthetic, columns=columns)

print("Synthetic samples generated:", len(synthetic_df))
synthetic_df.head()

y_syn = (synthetic_df["Survived"] > 0.5).astype(int)
X_syn = synthetic_df.drop(columns=["Survived"])

clf_real = RandomForestClassifier(n_estimators=100, random_state=42)
clf_real.fit(X_train, y_train)

acc_real_on_real = accuracy_score(y_test, clf_real.predict(X_test))
acc_real_on_syn = accuracy_score(y_syn, clf_real.predict(X_syn))

clf_syn = RandomForestClassifier(n_estimators=100, random_state=42)
clf_syn.fit(X_syn, y_syn)

acc_syn_on_real = accuracy_score(y_test, clf_syn.predict(X_test))

print("=" * 55)
print("CLASSIFIER EVALUATION")
print("=" * 55)
print(f"Train on REAL      -> Test on REAL      : {acc_real_on_real:.4f}")
print(f"Train on REAL      -> Test on SYNTHETIC : {acc_real_on_syn:.4f}")
print(f"Train on SYNTHETIC -> Test on REAL      : {acc_syn_on_real:.4f}")
print("=" * 55)

stats = pd.DataFrame({
    "real_mean": real_table.mean(),
    "synthetic_mean": synthetic_df.mean(),
    "real_variance": real_table.var(),
    "synthetic_variance": synthetic_df.var()
}).round(4)

print(stats)

n_cols = 4
n_rows = int(np.ceil(len(columns) / n_cols))

fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 3.2 * n_rows))

for ax, col in zip(axes.flat, columns):
    ax.hist(real_table[col], bins=20, alpha=0.6, label="Real")
    ax.hist(synthetic_df[col], bins=20, alpha=0.6, label="Synthetic")
    ax.set_title(col)
    ax.legend()

for ax in list(axes.flat)[len(columns):]:
    ax.axis("off")

plt.suptitle("Feature distributions: Real vs Synthetic", y=1.02)
plt.tight_layout()
plt.show()
