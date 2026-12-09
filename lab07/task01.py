# 1. Import libraries
import tensorflow as tf
import tensorflow_datasets as tfds
import matplotlib.pyplot as plt
import numpy as np

from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model

# 2. Load the Oxford-IIIT Pet dataset
(train_ds, test_ds), info = tfds.load("oxford_iiit_pet", split=["train", "test"], as_supervised=True, with_info=True)

num_classes = info.features["label"].num_classes

print("Number of classes:", num_classes)
print("Training examples:", info.splits["train"].num_examples)
print("Testing examples:", info.splits["test"].num_examples)

# 3. Preprocess the images
IMG_SIZE = 224
BATCH_SIZE = 32

def preprocess_image(image, label):
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = preprocess_input(image)
    return image, label

train_ds = train_ds.map(preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)

test_ds = test_ds.map(preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)

# Shuffle only the training data
train_ds = train_ds.shuffle(1000).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

test_ds = test_ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

# 4. Display sample images
plt.figure(figsize=(10, 8))

for images, labels in train_ds.take(1):
    # Reverse ResNet preprocessing approximately for display
    display_images = images.numpy().copy()
    display_images = display_images[..., ::-1] + [103.939, 116.779, 123.68]
    display_images = np.clip(display_images[..., ::-1], 0, 255).astype("uint8")

    for i in range(min(9, len(images))):
        plt.subplot(3, 3, i + 1)
        plt.imshow(display_images[i])
        plt.title(f"Class ID: {labels[i].numpy()}")
        plt.axis("off")

plt.tight_layout()
plt.show()


# 5. Load pretrained ResNet-50
base_model = ResNet50(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))

# Freeze pretrained layers
base_model.trainable = False

# 6. Add custom classification layers
x = GlobalAveragePooling2D()(base_model.output)
x = Dense(128, activation="relu")(x)
output = Dense(num_classes, activation="softmax")(x)

# Create the complete model
model = Model(inputs=base_model.input, outputs=output)

# 7. Compile the model
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

# Display model architecture
model.summary()

# 8. Train the model
history = model.fit(train_ds, epochs=5, validation_data=test_ds)

# 9. Evaluate the model on the test set
test_loss, test_accuracy = model.evaluate(test_ds)

print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

# 10. Visualize training and validation accuracy
plt.figure(figsize=(8, 5))
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("ResNet-50: Training vs Validation Accuracy")
plt.legend()
plt.grid(True)
plt.show()

# 11. Visualize training and validation loss
plt.figure(figsize=(8, 5))
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("ResNet-50: Training vs Validation Loss")
plt.legend()
plt.grid(True)
plt.show()
