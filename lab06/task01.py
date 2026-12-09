import os
import urllib.request
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.models import Sequential

# _file_ is not defined in notebooks (Google Colab / Jupyter), so fall back to the current folder
BASE_DIR = os.path.dirname(os.path.abspath(_file)) if "file_" in globals() else os.getcwd()
DATA_DIR = os.path.join(BASE_DIR, "data", "beans")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
DATASET_URL = "https://huggingface.co/datasets/AI-Lab-Makerere/beans/resolve/main/data/{split}.zip"
SPLITS = ["train", "validation", "test"]

IMG_SIZE = (128, 128)  # Images are resized from 500x500 to keep training fast
BATCH_SIZE = 32
EPOCHS = 20
SEED = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)
tf.random.set_seed(SEED)


# --- 1. Acquire the dataset ---
def download_dataset():
    os.makedirs(DATA_DIR, exist_ok=True)
    for split in SPLITS:
        if os.path.isdir(os.path.join(DATA_DIR, split)):
            continue
        zip_path = os.path.join(DATA_DIR, f"{split}.zip")
        print(f"Downloading {split} split...")
        urllib.request.urlretrieve(DATASET_URL.format(split=split), zip_path)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(DATA_DIR)
        os.remove(zip_path)


download_dataset()


def load_split(split, shuffle):
    # Reads images from <split>/<class_name>/*.jpg; labels are one-hot ("categorical")
    return tf.keras.utils.image_dataset_from_directory(
        os.path.join(DATA_DIR, split),
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        shuffle=shuffle,
        seed=SEED,
    )


train_ds = load_split("train", shuffle=True)
val_ds = load_split("validation", shuffle=False)
test_ds = load_split("test", shuffle=False)

class_names = train_ds.class_names
num_classes = len(class_names)

# --- 2. Dataset information ---
print("\nClasses:", class_names)
print("Number of classes:", num_classes)
for split in SPLITS:
    counts = {c: len(os.listdir(os.path.join(DATA_DIR, split, c))) for c in class_names}
    print(f"{split:10s} images: {sum(counts.values()):5d}  {counts}")

images, labels = next(iter(train_ds))
print("Batch image shape:", images.shape)  # (batch_size, height, width, channels)
print("Batch label shape:", labels.shape)
print("Pixel range before normalization:", float(tf.reduce_min(images)), "to", float(tf.reduce_max(images)))

# Show some sample training images
plt.figure(figsize=(12, 6))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(images[i].numpy().astype("uint8"))
    plt.title(class_names[np.argmax(labels[i])])
    plt.axis("off")
plt.suptitle("Sample training images")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "task1_sample_images.png"))
plt.show()

# Cache and prefetch so the GPU/CPU is never waiting on disk
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().prefetch(AUTOTUNE)
val_ds = val_ds.cache().prefetch(AUTOTUNE)
test_ds = test_ds.cache().prefetch(AUTOTUNE)

# --- 3. Preprocessing layers ---
# Augmentation creates slightly different versions of each training leaf (flipped,
# rotated, zoomed, brightness-shifted) so the model does not just memorize the photos.
# These layers are only active during training.
data_augmentation = Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.2),
    layers.RandomContrast(0.2),
], name="data_augmentation")

# --- 4. Design the CNN ---
model = Sequential([
    layers.Input(shape=IMG_SIZE + (3,)),  # RGB images -> 3 channels
    data_augmentation,
    layers.Rescaling(1.0 / 255),  # Normalize pixel values from [0, 255] to [0, 1]

    # Block 1: detects simple features such as edges and colour changes -> (63, 63, 32)
    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    # Block 2: combines edges into spots and textures -> (30, 30, 64)
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    # Block 3: detects larger disease patterns such as rust pustules / lesions -> (14, 14, 128)
    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    # Block 4 -> (6, 6, 128)
    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),  # 6 * 6 * 128 = 4608 values
    layers.Dropout(0.5),  # Randomly drop neurons to reduce overfitting
    layers.Dense(128, activation="relu"),
    layers.Dense(num_classes, activation="softmax"),  # One probability per class
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)
model.summary()

# --- 5. Train ---
# Stop early if validation loss stops improving and keep the best weights
early_stop = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[early_stop],
)

# Training curves
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Training")
plt.plot(history.history["val_accuracy"], label="Validation")
plt.title("Accuracy")
plt.xlabel("Epoch")
plt.legend()
plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Training")
plt.plot(history.history["val_loss"], label="Validation")
plt.title("Loss")
plt.xlabel("Epoch")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "task1_training_curves.png"))
plt.show()

# --- 6. Evaluate ---
test_loss, test_acc = model.evaluate(test_ds, verbose=0)
print(f"\nTest Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_acc:.4f}")

y_true = np.concatenate([np.argmax(y, axis=1) for _, y in test_ds])
y_prob = model.predict(test_ds, verbose=0)
y_pred = np.argmax(y_prob, axis=1)

confusion = np.zeros((num_classes, num_classes), dtype=int)
for t, p in zip(y_true, y_pred):
    confusion[t, p] += 1

print("\nConfusion matrix (rows = actual, columns = predicted):")
print(" " * 20 + "".join(f"{c[:15]:>17s}" for c in class_names))
for i, c in enumerate(class_names):
    print(f"{c:20s}" + "".join(f"{v:17d}" for v in confusion[i]))

print("\nPer-class results:")
for i, c in enumerate(class_names):
    precision = confusion[i, i] / max(confusion[:, i].sum(), 1)
    recall = confusion[i, i] / max(confusion[i].sum(), 1)
    print(f"  {c:20s} precision = {precision:.2f}  recall = {recall:.2f}")

# Show predictions on some test leaves
test_images = np.concatenate([x.numpy() for x, _ in test_ds])
sample_idx = np.random.default_rng(SEED).choice(len(test_images), size=10, replace=False)

plt.figure(figsize=(15, 7))
for i, idx in enumerate(sample_idx):
    correct = y_pred[idx] == y_true[idx]
    plt.subplot(2, 5, i + 1)
    plt.imshow(test_images[idx].astype("uint8"))
    plt.title(
        f"Actual: {class_names[y_true[idx]]}\n"
        f"Predicted: {class_names[y_pred[idx]]} ({y_prob[idx][y_pred[idx]]:.0%})",
        color="green" if correct else "red",
        fontsize=9,
    )
    plt.axis("off")
plt.suptitle("Test predictions (green = correct, red = wrong)")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "task1_predictions.png"))
plt.show()

model.save(os.path.join(OUTPUT_DIR, "plant_disease_cnn.keras"))
print("\nModel saved to", os.path.join(OUTPUT_DIR, "plant_disease_cnn.keras"))
