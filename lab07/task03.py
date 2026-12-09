import tensorflow as tf
import tensorflow_datasets as tfds
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.applications import InceptionV3
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

# 1. Import libraries and check environment
print("TensorFlow Version:", tf.__version__)
print("Available GPUs:", tf.config.list_physical_devices("GPU"))

# 2. Load and split the dataset
(train_raw, val_raw, test_raw), info = tfds.load(
    "tf_flowers",
    split=[
        "train[:80%]",
        "train[80%:90%]",
        "train[90%:]"
    ],
    as_supervised=True,
    with_info=True
)
class_names = info.features["label"].names
num_classes = info.features["label"].num_classes

print("\nClass Names:", class_names)
print("Number of Classes:", num_classes)

# 3. Preprocess images
IMG_SIZE = 299
BATCH_SIZE = 32
def preprocess_image(image, label):
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = tf.cast(image, tf.float32) / 255.0
    label = tf.one_hot(label, depth=num_classes)
    return image, label

train_ds = train_raw.map(
    preprocess_image,
    num_parallel_calls=tf.data.AUTOTUNE
)
val_ds = val_raw.map(
    preprocess_image,
    num_parallel_calls=tf.data.AUTOTUNE
)
test_ds = test_raw.map(
    preprocess_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

train_ds = train_ds.shuffle(1000).batch(BATCH_SIZE).prefetch(
    tf.data.AUTOTUNE
)
val_ds = val_ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
test_ds = test_ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

print("\nDataset preprocessing completed.")

# 4. Display sample images
plt.figure(figsize=(10, 8))

for images, labels in train_ds.take(1):
    for i in range(min(9, len(images))):
        plt.subplot(3, 3, i + 1)
        plt.imshow(images[i].numpy())
        plt.title(class_names[np.argmax(labels[i].numpy())])
        plt.axis("off")

plt.tight_layout()
plt.show()

# 5. Load pretrained InceptionV3
base_model = InceptionV3(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

print("\nInceptionV3 loaded successfully.")

# 6. Freeze all layers except the last four convolutional (Conv2D) layers
base_model.trainable = True

for layer in base_model.layers:
    layer.trainable = False
conv_layers = [
    layer for layer in base_model.layers
    if isinstance(layer, tf.keras.layers.Conv2D)
]

for layer in conv_layers[-4:]:
    layer.trainable = True
    print("Trainable layer:", layer.name)

print("Total Conv2D layers:", len(conv_layers))
print("Unfrozen Conv2D layers:", sum(
    layer.trainable for layer in conv_layers
))

# 7. Add custom classification layers
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(512, activation="relu")(x)
x = Dropout(0.5)(x)

output = Dense(num_classes, activation="softmax")(x)
model = Model(
    inputs=base_model.input,
    outputs=output
)

model.summary()

# 8. Compile the model
model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nModel compiled successfully.")

# 9. Fine-tune the model for 20 epochs
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=20
)
# 10. Evaluate the model on the test set
test_loss, test_accuracy = model.evaluate(test_ds)

print("\nFinal Test Results")
print("------------------")
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

# 11. Plot training and validation accuracy/loss
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("InceptionV3 - Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("InceptionV3 - Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.show()

# 12. Display sample predictions
for images, labels in test_ds.take(1):
    predictions = model.predict(images, verbose=0)

    for i in range(min(3, len(images))):
        predicted_index = np.argmax(predictions[i])
        actual_index = np.argmax(labels[i].numpy())

        plt.figure(figsize=(4, 4))
        plt.imshow(images[i].numpy())
        plt.title(
            f"Predicted: {class_names[predicted_index]}\n"
            f"Actual: {class_names[actual_index]}"
        )
        plt.axis("off")
        plt.show()

        print("Predicted class:", class_names[predicted_index])
        print("Actual class:", class_names[actual_index])
        print(
            f"Confidence: {np.max(predictions[i]) * 100:.2f}%"
        )
        print()
