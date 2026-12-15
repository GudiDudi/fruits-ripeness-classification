"""Evaluate the exported TFLite model on the official Fruits-360 test split.

Uses exactly the same preprocessing as the Android app: square center-crop ->
224x224 bilinear -> RGB floats 0..255 (normalization lives inside the model).

Usage:
    python evaluate_tflite.py --data C:/TEMP/opencode/data/fruits-360 \
        --model model_out/avocado_ripeness.tflite
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

CLASS_MAP = {
    "Avocado Green 1": "unripe",
    "Avocado 1": "ripe",
    "Avocado 2": "ripe",
    "Avocado Black 1": "overripe",
    "Avocado Black 2": "overripe",
}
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
    parser.add_argument("--data", default=r"C:\TEMP\opencode\data\fruits-360")
    parser.add_argument(
        "--model", default=str(Path(__file__).resolve().parent / "model_out" / "avocado_ripeness.tflite")
    )
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path=args.model)
    interpreter.allocate_tensors()
    input_index = interpreter.get_input_details()[0]["index"]
    output_index = interpreter.get_output_details()[0]["index"]

    data = Path(args.data) / "Test"
    true, pred, files = [], [], []
    for class_name, label in CLASS_MAP.items():
        for path in sorted((data / class_name).glob("*.jpg")):
            interpreter.set_tensor(input_index, preprocess(path))
            interpreter.invoke()
            probabilities = interpreter.get_tensor(output_index)[0]
            true.append(CLASS_NAMES.index(label))
            pred.append(int(np.argmax(probabilities)))
            files.append(str(path.relative_to(data)))

    true_arr, pred_arr = np.asarray(true), np.asarray(pred)
    report = {
        "model": str(args.model),
        "images": int(len(true_arr)),
        "accuracy": float(accuracy_score(true_arr, pred_arr)),
        "macro_f1": float(f1_score(true_arr, pred_arr, average="macro")),
        "confusion_matrix": confusion_matrix(true_arr, pred_arr, labels=[0, 1, 2]).tolist(),
        "labels": CLASS_NAMES,
        "classification_report": classification_report(
            true_arr, pred_arr, target_names=CLASS_NAMES, output_dict=True, zero_division=0
        ),
    }
    print(classification_report(true_arr, pred_arr, target_names=CLASS_NAMES, zero_division=0))
    print(json.dumps({k: report[k] for k in ("images", "accuracy", "macro_f1", "confusion_matrix")}, indent=2))

    out_path = Path(args.out) if args.out else Path(args.model).with_name("tflite_test_metrics.json")
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("saved", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
