# MNIST Handwritten Digit Recognizer

A beginner-friendly deep learning project that trains a CNN to recognize
handwritten digits (0–9) using the MNIST dataset. Includes an interactive
drawing app so you can test it with your own handwriting!

---

## Project Structure

```
mnist_project/
├── train.py              # Train the CNN model
├── predict.py            # Predict on test images or your own files
├── draw_and_predict.py   # Interactive drawing app (GUI)
├── requirements.txt      # Python dependencies
└── README.md             # This file
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model
```bash
python train.py
```
This will:
- Download MNIST automatically (~11 MB)
- Train a CNN for up to 10 epochs (~5 min on CPU, ~1 min on GPU)
- Save the model as `mnist_model.keras`
- Generate charts: `sample_images.png`, `training_curves.png`, `confusion_matrix.png`

Expected accuracy: **~99%** on the test set.

### 3. Predict on test images
```bash
python predict.py
```
Shows predictions on 10 random MNIST test images.

### 4. Predict on your own image
```bash
python predict.py --image your_digit.png
```
Your image will be auto-resized and preprocessed.
- Tip: Draw a digit on white paper, take a photo, crop it square.

### 5. Interactive drawing app
```bash
python draw_and_predict.py
```
Draw a digit with your mouse and see real-time predictions with confidence bars!

---

## Model Architecture

```
Input (28×28×1)
    │
    ▼
Conv2D(32) → BatchNorm → Conv2D(32) → MaxPool → Dropout(0.25)
    │
    ▼
Conv2D(64) → BatchNorm → Conv2D(64) → MaxPool → Dropout(0.25)
    │
    ▼
Flatten → Dense(256) → BatchNorm → Dropout(0.5)
    │
    ▼
Dense(10, softmax)  →  Predicted digit
```

**Why CNN?**
- Convolutional layers detect edges, curves, and shapes
- Pooling reduces spatial size while keeping important features
- Dropout prevents overfitting
- BatchNorm makes training faster and more stable

---

## What You'll Learn

| Concept | Where it's used |
|---|---|
| Image preprocessing (normalizing) | `train.py` lines 20–27 |
| CNN architecture | `build_model()` in train.py |
| Training loop & callbacks | `model.fit()` in train.py |
| Evaluation & confusion matrix | End of train.py |
| Loading & using a saved model | `predict.py` |
| PIL image processing | `preprocess_image()` in predict.py |
| Tkinter GUI | `draw_and_predict.py` |

---

## Troubleshooting

**"No module named tensorflow"**
```bash
pip install tensorflow
```

**Slow training?**
Reduce epochs in train.py: `EPOCHS = 5`

**Drawing app not opening?**
Tkinter is included with Python on most systems.
On Linux: `sudo apt-get install python3-tk`

---

## Next Steps to Explore

- Try different optimizers (SGD, RMSProp)
- Add data augmentation (rotation, zoom) for better accuracy
- Deploy it as a web app using Flask or Streamlit
- Try it on Fashion-MNIST (same format, harder problem)
- Export to TensorFlow Lite for mobile deployment
