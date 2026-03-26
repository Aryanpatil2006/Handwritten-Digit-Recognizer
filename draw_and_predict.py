"""
Interactive Digit Drawing App
==============================
Draw a digit with your mouse and the model predicts it in real time.

Requirements (extra):
    pip install tensorflow numpy matplotlib pillow tkinter

Run:
    python draw_and_predict.py
"""

import tkinter as tk
from tkinter import ttk
import numpy as np
from PIL import Image, ImageDraw
import tensorflow as tf
from tensorflow import keras
import os
import sys

MODEL_PATH = "mnist_model.keras"
CANVAS_SIZE = 280   # display canvas size (pixels)
IMG_SIZE    = 28    # model input size


class DrawApp:
    def __init__(self, root):
        self.root  = root
        self.model = self._load_model()

        root.title("MNIST Digit Recognizer — Draw & Predict")
        root.resizable(False, False)

        # PIL image used as drawing buffer
        self.pil_img  = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        self.draw     = ImageDraw.Draw(self.pil_img)
        self.last_pos = None

        self._build_ui()

    # ── Model ──────────────────────────────────────────────────────────────
    def _load_model(self):
        if not os.path.exists(MODEL_PATH):
            print(f"Model not found! Run 'python train.py' first.")
            sys.exit(1)
        return keras.models.load_model(MODEL_PATH)

    # ── UI ─────────────────────────────────────────────────────────────────
    def _build_ui(self):
        # Title
        title = tk.Label(self.root, text="Draw a digit (0–9)",
                         font=("Helvetica", 16, "bold"))
        title.pack(pady=(16, 4))

        subtitle = tk.Label(self.root,
                            text="Use your mouse to draw, then click Predict",
                            font=("Helvetica", 10), fg="#666")
        subtitle.pack(pady=(0, 12))

        # Drawing canvas
        self.canvas = tk.Canvas(self.root, width=CANVAS_SIZE, height=CANVAS_SIZE,
                                bg="black", cursor="pencil",
                                highlightthickness=2, highlightbackground="#333")
        self.canvas.pack(padx=20)
        self.canvas.bind("<B1-Motion>",       self._on_draw)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)

        # Buttons
        btn_frame = tk.Frame(self.root)
        btn_frame.pack(pady=12)

        predict_btn = tk.Button(btn_frame, text="Predict  ▶",
                                command=self._predict,
                                font=("Helvetica", 13, "bold"),
                                bg="#4285F4", fg="white",
                                padx=20, pady=6,
                                relief="flat", cursor="hand2")
        predict_btn.grid(row=0, column=0, padx=6)

        clear_btn = tk.Button(btn_frame, text="Clear",
                              command=self._clear,
                              font=("Helvetica", 12),
                              padx=16, pady=6,
                              relief="flat", cursor="hand2")
        clear_btn.grid(row=0, column=1, padx=6)

        # Result area
        self.result_var = tk.StringVar(value="—")
        result_label = tk.Label(self.root, textvariable=self.result_var,
                                font=("Helvetica", 52, "bold"), fg="#4285F4")
        result_label.pack()

        self.conf_var = tk.StringVar(value="Draw a digit and click Predict")
        conf_label = tk.Label(self.root, textvariable=self.conf_var,
                              font=("Helvetica", 11), fg="#555")
        conf_label.pack(pady=(0, 8))

        # Probability bars
        bar_frame = tk.LabelFrame(self.root, text="Confidence per digit",
                                  font=("Helvetica", 10))
        bar_frame.pack(padx=20, pady=(0, 16), fill="x")

        self.bars = {}
        self.bar_labels = {}
        for i in range(10):
            row = i % 5
            col = i // 5

            row_frame = tk.Frame(bar_frame)
            row_frame.grid(row=row, column=col, padx=6, pady=2)

            lbl = tk.Label(row_frame, text=str(i), width=2,
                        font=("Helvetica", 9, "bold"))
            lbl.pack(side="left")

            bar = ttk.Progressbar(row_frame, length=100, maximum=100)
            bar.pack(side="left", padx=4)

            pct = tk.Label(row_frame, text="0.0%", width=5,
                        font=("Helvetica", 9))
            pct.pack(side="left")

            self.bars[i] = bar
            self.bar_labels[i] = pct

    # ── Drawing ────────────────────────────────────────────────────────────
    def _on_draw(self, event):
        x, y = event.x, event.y
        r = 12   # brush radius
        if self.last_pos:
            lx, ly = self.last_pos
            # Draw on Tkinter canvas
            self.canvas.create_line(lx, ly, x, y,
                                    fill="white", width=r*2,
                                    capstyle=tk.ROUND, smooth=True)
            # Draw on PIL buffer
            self.draw.line([lx, ly, x, y], fill=255, width=r*2)
        self.last_pos = (x, y)

    def _on_release(self, _event):
        self.last_pos = None

    def _clear(self):
        self.canvas.delete("all")
        self.pil_img = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        self.draw    = ImageDraw.Draw(self.pil_img)
        self.result_var.set("—")
        self.conf_var.set("Draw a digit and click Predict")
        for i in range(10):
            self.bars[i]["value"] = 0
            self.bar_labels[i].config(text="0.0%", fg="#555")

    # ── Prediction ─────────────────────────────────────────────────────────
    def _predict(self):
        # Resize to 28×28 and normalise
        small = self.pil_img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
        arr   = np.array(small, dtype="float32") / 255.0
        arr   = arr.reshape(1, IMG_SIZE, IMG_SIZE, 1)

        probs  = self.model.predict(arr, verbose=0)[0]
        digit  = int(np.argmax(probs))
        conf   = float(probs[digit]) * 100

        self.result_var.set(str(digit))
        self.conf_var.set(f"Confidence: {conf:.1f}%")

        # Update bars
        for i in range(10):
            pct = float(probs[i]) * 100
            self.bars[i]["value"] = pct
            self.bar_labels[i].config(
                text=f"{pct:.1f}%",
                fg="#4285F4" if i == digit else "#555",
            )


if __name__ == "__main__":
    root = tk.Tk()
    app  = DrawApp(root)
    root.mainloop()
