import numpy as np, cv2, matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input, decode_predictions
from tensorflow.keras.models import Model
model = ResNet50(weights="imagenet")
print("Number of layers :", len(model.layers))
print("Total parameters :", f"{model.count_params():,}")
from skimage import data
USE_UPLOAD = False
if USE_UPLOAD:
    from google.colab import files
    up = files.upload()
    names = list(up.keys())[:2]
    raw_imgs = [cv2.cvtColor(cv2.imread(n), cv2.COLOR_BGR2RGB) for n in names]
    titles = names
else:
    raw_imgs = [data.chelsea(), data.rocket()]
    titles = ["Cat (chelsea)", "Rocket"]
imgs224 = [cv2.resize(im, (224, 224)) for im in raw_imgs]
xs = [preprocess_input(np.expand_dims(im.astype("float32"), 0)) for im in imgs224]
fig, axes = plt.subplots(1, 2, figsize=(8, 4))
for ax, im, t in zip(axes, imgs224, titles):
    ax.imshow(im); ax.set_title(t); ax.axis("off")
plt.show()
for t, x in zip(titles, xs):
    preds = model.predict(x, verbose=0)
    print(f"\nTop-3 for {t}:")
    for _, name, prob in decode_predictions(preds, top=3)[0]:
        print(f"   {name:25s} {prob:.3f}")
        w, b = model.get_layer("conv1_conv").get_weights()
print("conv1 filter shape:", w.shape)
w_show = (w - w.min()) / (w.max() - w.min())
fig, axes = plt.subplots(8, 8, figsize=(10, 10))
for i, ax in enumerate(axes.ravel()):
    ax.imshow(w_show[:, :, :, i]); ax.set_title(str(i), fontsize=7); ax.axis("off")
plt.suptitle("ResNet-50 conv1 filters (index shown above each filter)"); plt.tight_layout(); plt.show()
layer_names = ["conv1_relu", "conv3_block4_out", "conv5_block3_out"]
extractor = Model(model.input, [model.get_layer(n).output for n in layer_names])
all_maps = []
for t, x in zip(titles, xs):
    maps = extractor.predict(x, verbose=0)
    all_maps.append(maps)
    print(f"\n{t}")
    for n, fm in zip(layer_names, maps):
        print(f"   {n:20s} output shape: {fm.shape}")
    fig, axes = plt.subplots(3, 8, figsize=(16, 6.5))
    for r, (n, fm) in enumerate(zip(layer_names, maps)):
        for c in range(8):
            axes[r, c].imshow(fm[0, :, :, c], cmap="viridis"); axes[r, c].axis("off")
        axes[r, 0].set_title(f"{n} {fm.shape[1:]}", fontsize=9, loc="left")
    plt.suptitle(t); plt.tight_layout(); plt.show()
for t, im, maps in zip(titles, imgs224, all_maps):
    gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.hypot(sx, sy)
    fm = maps[0][0]
    mag_s = cv2.resize(mag, (112, 112))
    corr = [np.corrcoef(mag_s.ravel(), fm[:, :, k].ravel())[0, 1] if fm[:, :, k].std() > 0 else 0
            for k in range(64)]
    top2 = np.argsort(np.nan_to_num(corr))[::-1][:2]
    print(f"{t}: conv1 maps most similar to Sobel magnitude -> {top2.tolist()}, "
          f"correlation = {[round(float(corr[k]), 2) for k in top2]}")
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    axes[0].imshow(gray, cmap="gray"); axes[0].set_title("Grayscale")
    axes[1].imshow(np.abs(sx), cmap="gray"); axes[1].set_title("Sobel-X")
    axes[2].imshow(np.abs(sy), cmap="gray"); axes[2].set_title("Sobel-Y")
    axes[3].imshow(fm[:, :, top2[0]], cmap="gray"); axes[3].set_title(f"conv1 map {top2[0]}")
    axes[4].imshow(fm[:, :, top2[1]], cmap="gray"); axes[4].set_title(f"conv1 map {top2[1]}")
    for a in axes: a.axis("off")
    plt.suptitle(t); plt.tight_layout(); plt.show()
