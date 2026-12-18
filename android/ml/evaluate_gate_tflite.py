"""Evaluate the exported TFLite gate (float16) — the model that actually ships in the app.

Reproduces the same splits as train_gate.py and writes gate_metrics.json with the
metrics of the deployed model at the chosen threshold. The Keras-based metrics from
train_gate.py are kept in gate_metrics_keras.json.

  python evaluate_gate_tflite.py --data C:/TEMP/opencode/data --out C:/TEMP/opencode/model_out
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
from PIL import Image

from train_gate import (
    IMG_SIZE, build_synthetic, imagenette_records, other_fruit_records,
    pick_threshold, summarize,
)
from train_model import SEED, collect, split_records


def prep(path: str) -> np.ndarray:
    """Same preprocessing as the app: centre crop to a square, bilinear resize, RGB 0..255."""
    img = Image.open(path).convert("RGB")
    side = min(img.size)
    left, top = (img.width - side) // 2, (img.height - side) // 2
    img = img.crop((left, top, left + side, top + side))
    img = img.resize(IMG_SIZE, Image.BILINEAR)
    return np.asarray(img, dtype=np.float32)


class Gate:
    def __init__(self, path: Path, threads: int = 4):
        import tensorflow as tf

        self.interp = tf.lite.Interpreter(model_path=str(path), num_threads=threads)
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]
        self.out = self.interp.get_output_details()[0]

    def probs(self, paths: list[str]) -> np.ndarray:
        res = []
        for p in paths:
            self.interp.set_tensor(self.inp["index"], prep(p)[None, ...])
            self.interp.invoke()
            res.append(float(self.interp.get_tensor(self.out["index"])[0][0]))
        return np.array(res, dtype=np.float32)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=r"C:\TEMP\opencode\data")
    parser.add_argument("--out", default=r"C:\TEMP\opencode\model_out")
    parser.add_argument("--threshold", type=float, default=None,
                        help="deployed threshold; default: picked on validation by the TFLite model itself")
    args = parser.parse_args()
    data, out_dir = Path(args.data), Path(args.out)

    gm_path = out_dir / "gate_metrics.json"

    # keep the Keras-based metrics (written by train_gate.py) next to the TFLite ones;
    # if gate_metrics.json already holds TFLite results, do not overwrite the Keras backup
    keras_metrics = json.loads(gm_path.read_text(encoding="utf-8"))
    keras_tail = keras_metrics[-1]
    if "evaluated_with" not in keras_tail:
        (out_dir / "gate_metrics_keras.json").write_text(
            json.dumps(keras_metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    gate = Gate(out_dir / "avocado_gate.tflite")

    avocado_train, avocado_val, avocado_test = split_records(collect(data / "fruits-360"))
    other = data / "fruits-360-other"
    other_train, other_val, other_test = other_fruit_records(other)
    imagenet_train, imagenet_val = imagenette_records(data / "imagenette2-160")
    synthetic = build_synthetic(data / "synthetic-negatives", 200)
    synthetic_test = synthetic[:100]
    imagenet_val_part, imagenet_test_part = imagenet_val[:200], imagenet_val[200:]

    pos_val = [r["path"] for r in avocado_val]
    neg_val = list(other_val) + list(imagenet_val_part) + list(synthetic_test)
    pos_test = [r["path"] for r in avocado_test]
    neg_other = list(other_test)
    neg_imnet = list(imagenet_test_part)
    neg_syn = list(synthetic_test)
    neg_all = neg_other + neg_imnet + neg_syn

    val_pos, val_neg = gate.probs(pos_val), gate.probs(neg_val)
    test_pos = gate.probs(pos_test)
    other_p = gate.probs(neg_other)
    imnet_p = gate.probs(neg_imnet)
    syn_p = gate.probs(neg_syn)
    all_p = np.concatenate([other_p, imnet_p, syn_p])

    # pick the threshold on validation using the TFLite outputs themselves: float16
    # rounding shifts low probabilities by up to ~0.005, so the Keras threshold (0.305)
    # is not guaranteed to keep recall >= 0.99 for the shipped model
    tflite_t = pick_threshold(val_pos, val_neg, min_recall=0.99)
    thr = float(args.threshold) if args.threshold is not None else float(tflite_t)
    print("threshold:", thr)
    results = [
        summarize("validation", val_pos, val_neg, thr),
        summarize("avocado test vs Fruits-360 other test", test_pos, other_p, thr),
        summarize("avocado test vs ImageNette val", test_pos, imnet_p, thr),
        summarize("avocado test vs synthetic patterns", test_pos, syn_p, thr),
        summarize("avocado test vs all negatives", test_pos, all_p, thr),
        {
            "chosen_threshold": thr,
            "threshold_picked_by_tflite_on_validation": tflite_t,
            "evaluated_with": "TFLite float16, 4 threads (the model shipped in the app)",
            "tflite_max_abs_diff_vs_keras": keras_tail.get("tflite_max_abs_diff_vs_keras"),
            "tflite_agreement": keras_tail.get("tflite_agreement"),
        },
    ]
    gm_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez(out_dir / "gate_scores.npz", avocado=test_pos, other=other_p, imagenette=imnet_p)
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
