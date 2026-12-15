"""Run the exported TFLite model on a single image (reference for the Android app).

Usage:
    python predict.py path/to/photo.jpg [--model model_out/avocado_ripeness.tflite]

Preprocessing is identical to the app: square center-crop -> 224x224 bilinear ->
RGB floats 0..255 (the model contains Rescaling(1/255)).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

CLASS_NAMES = ["unripe", "ripe", "overripe"]
INPUT_SIZE = 224


def preprocess(path: Path) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    side = min(image.size)
    left = (image.width - side) // 2
    top = (image.height - side) // 2
    image = image.crop((left, top, left + side, top + side)).resize(
        (INPUT_SIZE, INPUT_SIZE), Image.BILINEAR
    )
    return np.asarray(image, dtype=np.float32)[None, ...]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument(
        "--model", type=Path,
        default=Path(__file__).resolve().parent / "model_out" / "avocado_ripeness.tflite",
    )
    args = parser.parse_args()

    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path=str(args.model))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]
    interpreter.set_tensor(input_details["index"], preprocess(args.image))
    interpreter.invoke()
    probabilities = interpreter.get_tensor(output_details["index"])[0]
    best = int(np.argmax(probabilities))
    print(json.dumps({
        "label": CLASS_NAMES[best],
        "probability": float(probabilities[best]),
        "probabilities": {name: float(p) for name, p in zip(CLASS_NAMES, probabilities)},
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
