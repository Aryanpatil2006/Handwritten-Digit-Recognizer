"""
MNIST Digit Predictor
======================
Load the trained model and predict digits from your own images
or randomly chosen test-set images.

Usage:
    # Predict on random test images:
    python predict.py

    # Predict on your own image file:
    python predict.py --image path/to/your/digit.png
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import os
import sys

MODEL_PATH = "mnist_model.keras"


def load_model():
    if not os.path.exists(MODEL_PATH):
        print(f"Model not found at '{MODEL_PATH}'.")
        print("Please run  python train.py  first to train and save the model.")
        sys.exit(1)
    print(f"Loading model from {MODEL_PATH}…")
    return keras.models.load_model(MODEL_PATH)


def preprocess_image(img_path):
    """
    Load any image file and convert it to a 28x28 grayscale array
    that the model expects.
    """
    img = Image.open(img_path).convert("L")   # grayscale
    img = img.resize((28, 28), Image.LANCZOS) # resize to 28×28

    arr = np.array(img, dtype="float32")

    # MNIST digits are white on black.
    # If your image has a white background, invert it.
    if arr.mean() > 128:
        arr = 255.0 - arr

    arr = arr / 255.0                         # normalise
    arr = arr.reshape(1, 28, 28, 1)           # add batch & channel dims
    return arr


def predict_from_file(model, img_path):
    arr  = preprocess_image(img_path)
    probs = model.predict(arr, verbose=0)[0]
    digit = int(np.argmax(probs))
    conf  = float(probs[digit]) * 100

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.imshow(arr.squeeze(), cmap="gray")
    ax1.set_title(f"Input image", fontsize=12)
    ax1.axis("off")

    colors = ["#e0e0e0"] * 10
    colors[digit] = "#4285F4"
    ax2.bar(range(10), probs * 100, color=colors, edgecolor="white")
    ax2.set_xticks(range(10))
    ax2.set_xlabel("Digit")
    ax2.set_ylabel("Confidence (%)")
    ax2.set_title(f"Prediction: {digit}  ({conf:.1f}% confident)", fontsize=12)
    ax2.set_ylim(0, 105)
    ax2.grid(axis="y", alpha=0.3)

    plt.suptitle("MNIST Digit Prediction", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("prediction_result.png", dpi=120)
    plt.show()

    print(f"\nPredicted digit : {digit}")
    print(f"Confidence      : {conf:.1f}%")
    print(f"All probs       : { {i: f'{p*100:.1f}%' for i, p in enumerate(probs)} }")
    print("Saved → prediction_result.png")


def predict_random_test_samples(model, n=10):
    """Show predictions on n random images from the MNIST test set."""
    print("Loading MNIST test set for demo predictions…")
    (_, _), (x_test, y_test) = keras.datasets.mnist.load_data()

    x_test = x_test.astype("float32") / 255.0
    x_test = np.expand_dims(x_test, -1)

    idx    = np.random.choice(len(x_test), size=n, replace=False)
    imgs   = x_test[idx]
    labels = y_test[idx]
    preds  = np.argmax(model.predict(imgs, verbose=0), axis=1)

    fig, axes = plt.subplots(2, 5, figsize=(13, 6))
    fig.suptitle("Random test-set predictions", fontsize=14)

    for i, ax in enumerate(axes.flat):
        ax.imshow(imgs[i].squeeze(), cmap="gray")
        correct = preds[i] == labels[i]
        color   = "green" if correct else "red"
        ax.set_title(
            f"True: {labels[i]}  |  Pred: {preds[i]}", 
            fontsize=10,
            color=color,
        )
        ax.axis("off")

    plt.tight_layout()
    plt.savefig("random_predictions.png", dpi=120)
    plt.show()
    print("Saved → random_predictions.png")

    acc = (preds == labels).mean() * 100
    print(f"Accuracy on this sample: {acc:.0f}%")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict handwritten digits.")
    parser.add_argument("--image", type=str, default=None,
                        help="Path to a custom image file (PNG/JPG).")
    args = parser.parse_args()

    model = load_model()

    if args.image:
        predict_from_file(model, args.image)
    else:
        predict_random_test_samples(model)
