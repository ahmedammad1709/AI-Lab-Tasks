import os

import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.datasets import fashion_mnist  # Import the Fashion-MNIST dataset
from tensorflow.keras.layers import Conv2D, Dense, Flatten, MaxPooling2D  # Core CNN layers
from tensorflow.keras.models import Sequential  # For building models layer by layer
from tensorflow.keras.utils import to_categorical  # For one-hot encoding labels

# _file_ is not defined in notebooks (Google Colab / Jupyter), so fall back to the current folder
BASE_DIR = os.path.dirname(os.path.abspath(_file)) if "file_" in globals() else os.getcwd()
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]

# Explanations for category pairs that commonly get confused.
CONFUSION_REASONS = {
    frozenset({"Shirt", "T-shirt/top"}): "both are upper-body garments with nearly the same outline; "
    "at 28x28 the collar and buttons that separate a shirt are only a few pixels.",
    frozenset({"Shirt", "Pullover"}): "both have long sleeves and a similar silhouette; "
    "the texture/button details that differ are lost at low resolution.",
    frozenset({"Shirt", "Coat"}): "coats and long-sleeved shirts share the same shape; "
    "a front opening or zip is a thin, faint line in grayscale.",
    frozenset({"Pullover", "Coat"}): "both are long-sleeved tops of similar size; "
    "the only cue is a faint opening down the front.",
    frozenset({"T-shirt/top", "Pullover"}): "short vs. long sleeves is the main cue, "
    "and sleeves folded or at the image border are easy to miss.",
    frozenset({"T-shirt/top", "Dress"}): "a long top and a short dress have the same "
    "outline; length is the only difference.",
    frozenset({"Coat", "Dress"}): "long coats and dresses are both tall shapes that "
    "widen at the bottom.",
    frozenset({"Sneaker", "Sandal"}): "both are low shoes with the same side profile; "
    "sandal straps/holes are tiny dark gaps that a single 3x3 conv layer can miss.",
    frozenset({"Sneaker", "Ankle boot"}): "high-top sneakers look like short boots in "
    "a side view.",
    frozenset({"Sandal", "Ankle boot"}): "strappy, high sandals have a boot-like outline.",
    frozenset({"Bag", "T-shirt/top"}): "some bags with handles look like a top with sleeves.",
}


def explain_confusion(actual, predicted):
    reason = CONFUSION_REASONS.get(frozenset({actual, predicted}))
    if reason is None:
        reason = ("the image has an unusual pose, pattern or low contrast, so the few "
                  "features a single Conv2D layer learns were not distinctive enough.")
    return f"'{actual}' predicted as '{predicted}': {reason}"


# --- 1. Load the dataset ---
(train_X, train_y), (test_X, test_y) = fashion_mnist.load_data()

# --- 2. Display dataset information ---
num_classes = len(np.unique(train_y))
print("Training data shape:", train_X.shape)
print("Training labels shape:", train_y.shape)
print("Testing data shape:", test_X.shape)
print("Testing labels shape:", test_y.shape)
print("Number of classes:", num_classes)
print("Classes:", CLASS_NAMES)
print("Pixel range:", train_X.min(), "to", train_X.max())

# --- 3. Display 10 sample training images with their labels ---
plt.figure(figsize=(12, 5))
for i in range(10):
    # Pick the first image of each class so every category is shown once
    idx = np.where(train_y == i)[0][0]
    plt.subplot(2, 5, i + 1)
    plt.imshow(train_X[idx], cmap="gray")
    plt.title(f"{train_y[idx]}: {CLASS_NAMES[train_y[idx]]}")
    plt.axis("off")
plt.suptitle("Fashion-MNIST: 10 sample training images")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "task2_sample_images.png"))
plt.show()

# --- 4. Preprocess: add channel dimension and normalize 0-255 -> 0-1 ---
train_X = train_X.reshape(-1, 28, 28, 1) / 255.0
test_X = test_X.reshape(-1, 28, 28, 1) / 255.0
print("After normalization - min:", train_X.min(), "max:", train_X.max())
print("Reshaped training data:", train_X.shape)

# One-hot encode labels, e.g. 3 -> [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]
train_y_cat = to_categorical(train_y, num_classes)
test_y_cat = to_categorical(test_y, num_classes)

# --- 5. Build the simple CNN ---
model = Sequential([
    # Conv2D: 32 filters of 3x3 -> output (26, 26, 32)
    Conv2D(32, (3, 3), activation="relu", input_shape=(28, 28, 1)),
    # MaxPooling2D: 2x2 pooling -> output (13, 13, 32)
    MaxPooling2D((2, 2)),
    # Flatten: 13 * 13 * 32 = 5408 values
    Flatten(),
    # Hidden fully connected layer
    Dense(128, activation="relu"),
    # Output layer: one neuron per clothing class
    Dense(num_classes, activation="softmax"),
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)
model.summary()

# --- 6. Train for 5 epochs ---
history = model.fit(
    train_X, train_y_cat,
    epochs=5,
    batch_size=64,
    validation_split=0.1,  # Use 10% of training data for validation
)

# --- 7. Evaluate on the test set ---
test_loss, test_acc = model.evaluate(test_X, test_y_cat, verbose=0)
print(f"\nTest Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_acc:.4f}")

# --- 8. Predict 10 test images ---
rng = np.random.default_rng(42)
sample_idx = rng.choice(len(test_X), size=10, replace=False)
probs = model.predict(test_X[sample_idx], verbose=0)
pred_labels = np.argmax(probs, axis=1)
actual_labels = test_y[sample_idx]

# --- 9. Display the images with actual and predicted classes ---
plt.figure(figsize=(14, 6))
for i, idx in enumerate(sample_idx):
    correct = pred_labels[i] == actual_labels[i]
    plt.subplot(2, 5, i + 1)
    plt.imshow(test_X[idx].reshape(28, 28), cmap="gray")
    plt.title(
        f"Actual: {CLASS_NAMES[actual_labels[i]]}\n"
        f"Predicted: {CLASS_NAMES[pred_labels[i]]}",
        color="green" if correct else "red",
        fontsize=9,
    )
    plt.axis("off")
plt.suptitle("Test predictions (green = correct, red = wrong)")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "task2_predictions.png"))
plt.show()

print("\nPredictions on 10 test images:")
for i, idx in enumerate(sample_idx):
    status = "correct" if pred_labels[i] == actual_labels[i] else "WRONG"
    print(f"  Test image {idx:5d}: Actual = {CLASS_NAMES[actual_labels[i]]:12s} "
          f"Predicted = {CLASS_NAMES[pred_labels[i]]:12s} "
          f"(confidence {probs[i][pred_labels[i]]:.2f}) -> {status}")

# --- 10. Identify and discuss misclassified images ---
wrong = [i for i in range(10) if pred_labels[i] != actual_labels[i]]
print(f"\nIncorrectly classified among the 10 samples: {len(wrong)}")
for i in wrong:
    print("  - Image", sample_idx[i], "->",
          explain_confusion(CLASS_NAMES[actual_labels[i]], CLASS_NAMES[pred_labels[i]]))

# Look at the whole test set to see which categories the CNN confuses most
all_preds = np.argmax(model.predict(test_X, verbose=0), axis=1)
confusion = np.zeros((num_classes, num_classes), dtype=int)
for actual, pred in zip(test_y, all_preds):
    confusion[actual, pred] += 1

off_diagonal = confusion.copy()
np.fill_diagonal(off_diagonal, 0)
top_pairs = np.dstack(np.unravel_index(np.argsort(off_diagonal.ravel())[::-1], off_diagonal.shape))[0][:5]

print("\nMost common confusions on the full test set:")
for actual, pred in top_pairs:
    print(f"  {confusion[actual, pred]:4d} x "
          + explain_confusion(CLASS_NAMES[actual], CLASS_NAMES[pred]))

print("\nPer-class test accuracy:")
for c in range(num_classes):
    print(f"  {CLASS_NAMES[c]:12s}: {confusion[c, c] / confusion[c].sum():.2%}")

print("\nDiscussion:")
print("  The CNN is weakest on the upper-body garments (Shirt, T-shirt/top, Pullover, Coat)")
print("  because they share almost the same silhouette; the features that separate them")
print("  (collars, buttons, zips, sleeve length) are only a few pixels in a 28x28 grayscale")
print("  image. Footwear (Sneaker / Sandal / Ankle boot) is confused for the same reason.")
print("  A single Conv2D + MaxPooling block only learns low-level edges; adding more")
print("  convolution layers, more epochs, or data augmentation would help it learn the finer")
print("  details that separate these similar categories.")