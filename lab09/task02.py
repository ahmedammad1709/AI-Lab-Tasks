import numpy as np, time, matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import fashion_mnist
(train_X, train_y), (test_X, test_y) = fashion_mnist.load_data()
train_X = train_X.astype("float32") / 255.0
test_X  = test_X.astype("float32") / 255.0
print("Train X:", train_X.shape, "| Train y:", train_y.shape)
print("Test  X:", test_X.shape,  "| Test  y:", test_y.shape)
print("Number of classes:", len(np.unique(train_y)))
train_Xc = train_X[..., None]
test_Xc  = test_X[..., None]
class_names = ["T-shirt/top","Trouser","Pullover","Dress", "Coat","Sandal","Shirt","Sneaker","Bag","Ankle boot"]
class TimeHistory(tf.keras.callbacks.Callback):
    def on_train_begin(self, logs=None): self.times = []
    def on_epoch_begin(self, epoch, logs=None): self.t0 = time.time()
    def on_epoch_end(self, epoch, logs=None): self.times.append(time.time() - self.t0)
cnn = models.Sequential([
    layers.Input((28, 28, 1)),
    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dense(10, activation="softmax"),
])
cnn.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
cnn.summary()
cnn_time = TimeHistory()
cnn.fit(train_Xc, train_y, epochs=5, batch_size=64, validation_split=0.1, callbacks=[cnn_time])
cnn_loss, cnn_acc = cnn.evaluate(test_Xc, test_y, verbose=0)
print(f"\nCNN  Test loss: {cnn_loss:.4f} | Test accuracy: {cnn_acc:.4f}")
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
base = ResNet50(weights="imagenet", include_top=False, input_shape=(64, 64, 3))
def to_resnet_input(x):
    x = tf.expand_dims(x, -1)
    x = tf.repeat(x, 3, axis=-1)
    x = tf.image.resize(x, (64, 64))
    return preprocess_input(x * 255.0)
N_TRAIN = 10000
tr_X, tr_y = train_X[:N_TRAIN], train_y[:N_TRAIN]
train_ds = (tf.data.Dataset.from_tensor_slices((tr_X, tr_y)).map(lambda x, y: (to_resnet_input(x), y), num_parallel_calls=tf.data.AUTOTUNE) .shuffle(2000).batch(64).prefetch(tf.data.AUTOTUNE))
test_ds  = (tf.data.Dataset.from_tensor_slices((test_X, test_y)).map(lambda x, y: (to_resnet_input(x), y), num_parallel_calls=tf.data.AUTOTUNE)
            .batch(64).prefetch(tf.data.AUTOTUNE))
for xb, yb in train_ds.take(1):
    print("ResNet input batch:", xb.shape)
    base.trainable = False
resnet_model = models.Sequential([
    base,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation="relu"),
    layers.Dense(10, activation="softmax"),])
resnet_model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
res_time = TimeHistory()
resnet_model.fit(train_ds, epochs=3, callbacks=[res_time])
res_loss, res_acc = resnet_model.evaluate(test_ds, verbose=0)
print(f"\nResNet-50 (frozen) Test loss: {res_loss:.4f} | Test accuracy: {res_acc:.4f}")
w, b = base.get_layer("conv1_conv").get_weights()
print("conv1 filter shape:", w.shape)
w_show = (w - w.min()) / (w.max() - w.min())
fig, axes = plt.subplots(8, 8, figsize=(8, 8))
for i, ax in enumerate(axes.ravel()):
    ax.imshow(w_show[:, :, :, i]); ax.axis("off")
plt.suptitle("ResNet-50 conv1 filters (64)");
plt.show()
img_idx = 0
sample = to_resnet_input(test_X[img_idx])[None, ...]
fm_layers = ["conv1_relu", "conv3_block4_out"]
extractor = tf.keras.Model(base.input, [base.get_layer(n).output for n in fm_layers])
maps = extractor.predict(sample, verbose=0)
plt.figure(figsize=(3, 3)); plt.imshow(test_X[img_idx], cmap="gray")
plt.title(class_names[test_y[img_idx]]); plt.axis("off");
plt.show()
fig, axes = plt.subplots(2, 8, figsize=(16, 4.5))
for r, (name, fm) in enumerate(zip(fm_layers, maps)):
    print(name, fm.shape)
    for c in range(8):
        axes[r, c].imshow(fm[0, :, :, c], cmap="viridis"); axes[r, c].axis("off")
    axes[r, 0].set_title(name, fontsize=9, loc="left")
plt.tight_layout(); plt.show()
import pandas as pd
def trainable_params(m):
    return int(np.sum([np.prod(v.shape) for v in m.trainable_weights]))
table = pd.DataFrame({
    "Model": ["CNN from scratch", "ResNet-50 (frozen base + head)"],
    "Trainable parameters": [trainable_params(cnn), trainable_params(resnet_model)],
    "Training time / epoch (s)": [round(np.mean(cnn_time.times), 1), round(np.mean(res_time.times), 1)],
    "Epochs": [5, 3],
    "Training images": [60000, 10000],
    "Test accuracy": [round(cnn_acc, 4), round(res_acc, 4)],
    "Test loss": [round(cnn_loss, 4), round(res_loss, 4)],
})
