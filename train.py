import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import os

# ── Config ──────────────────────────────────────────────────────────────────
MODEL_PATH = "mnist_model.keras"
EPOCHS     = 10
BATCH_SIZE = 64


# ── 1. Load & Preprocess Data ────────────────────────────────────────────────
print("Loading MNIST dataset...")
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# Normalize pixel values from [0, 255] → [0.0, 1.0]
x_train = x_train.astype("float32") / 255.0
x_test  = x_test.astype("float32")  / 255.0

# Add channel dimension: (samples, 28, 28) → (samples, 28, 28, 1)
x_train = np.expand_dims(x_train, -1)
x_test  = np.expand_dims(x_test,  -1)

print(f"Training samples : {len(x_train)}")
print(f"Test samples     : {len(x_test)}")
print(f"Input shape      : {x_train.shape[1:]}")


# ── 2. Visualise a Sample of Training Images ─────────────────────────────────
def plot_samples(images, labels, n=10):
    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    fig.suptitle("Sample MNIST training images", fontsize=14)
    for i, ax in enumerate(axes.flat):
        ax.imshow(images[i].squeeze(), cmap="gray")
        ax.set_title(f"Label: {labels[i]}", fontsize=12)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig("sample_images.png", dpi=120)
    plt.show()
    print("Saved → sample_images.png")

plot_samples(x_train, y_train)


# ── 3. Build the CNN Model ────────────────────────────────────────────────────
def build_model(input_shape=(28, 28, 1), num_classes=10):
    model = keras.Sequential([
        keras.Input(shape=input_shape),

        # Block 1
        layers.Conv2D(32, kernel_size=3, activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.Conv2D(32, kernel_size=3, activation="relu", padding="same"),
        layers.MaxPooling2D(pool_size=2),
        layers.Dropout(0.25),

        # Block 2
        layers.Conv2D(64, kernel_size=3, activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.Conv2D(64, kernel_size=3, activation="relu", padding="same"),
        layers.MaxPooling2D(pool_size=2),
        layers.Dropout(0.25),

        # Classifier head
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax"),
    ], name="mnist_cnn")
    return model

model = build_model()
model.summary()


# ── 4. Compile ────────────────────────────────────────────────────────────────
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)


# ── 5. Train ──────────────────────────────────────────────────────────────────
print(f"\nTraining for {EPOCHS} epochs…")

callbacks = [
    keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=2, verbose=1),
]

history = model.fit(
    x_train, y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.1,
    callbacks=callbacks,
    verbose=1,
)


# ── 6. Evaluate ───────────────────────────────────────────────────────────────
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\nTest accuracy : {test_acc * 100:.2f}%")
print(f"Test loss     : {test_loss:.4f}")


# ── 7. Plot Training Curves ───────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle("Training history", fontsize=14)

ax1.plot(history.history["accuracy"],     label="Train accuracy")
ax1.plot(history.history["val_accuracy"], label="Val accuracy")
ax1.set_title("Accuracy")
ax1.set_xlabel("Epoch")
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(history.history["loss"],     label="Train loss")
ax2.plot(history.history["val_loss"], label="Val loss")
ax2.set_title("Loss")
ax2.set_xlabel("Epoch")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("training_curves.png", dpi=120)
plt.show()
print("Saved → training_curves.png")


# ── 8. Confusion Matrix ───────────────────────────────────────────────────────
from sklearn.metrics import confusion_matrix
import seaborn as sns

y_pred = np.argmax(model.predict(x_test, verbose=0), axis=1)
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(9, 7))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=range(10), yticklabels=range(10))
plt.title("Confusion matrix — test set")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=120)
plt.show()
print("Saved → confusion_matrix.png")


# ── 9. Save Model ─────────────────────────────────────────────────────────────
model.save(MODEL_PATH)
print(f"\nModel saved → {MODEL_PATH}")
print("Run predict.py to test on your own images!")
