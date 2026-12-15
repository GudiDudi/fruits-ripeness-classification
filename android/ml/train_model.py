"""Train the avocado ripeness classifier (MobileNetV2 transfer learning) and export TFLite.

Reproduces the pipeline from GudiDudi/fruits-ripeness-classification:
  * classes: unripe (Avocado Green 1), ripe (Avocado 1, Avocado 2),
    overripe (Avocado Black 1, Avocado Black 2)
  * 224x224 input, Rescaling(1/255) inside the model
  * train/validation split = official Training folder split 85/15, seed 42, stratified
  * baseline: frozen MobileNetV2 + GAP + Dropout(0.2) + Dense(3, softmax)
  * H1: fine-tune the top 30 layers of the base with lr=1e-5

Outputs (into --out, default ./model_out):
  avocado_ripeness.keras          trained Keras model
  avocado_ripeness.tflite         float16 quantized model for Android
  avocado_ripeness_f32.tflite     float32 model (reference)
  labels.txt                      class order
  metrics.json / report.txt       evaluation results
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf

CLASS_MAP = {
    "Avocado Green 1": "unripe",
    "Avocado 1": "ripe",
    "Avocado 2": "ripe",
    "Avocado Black 1": "overripe",
    "Avocado Black 2": "overripe",
}
CLASS_NAMES = ["unripe", "ripe", "overripe"]
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42
AUTOTUNE = tf.data.AUTOTUNE


def collect(data_dir: Path) -> list[dict]:
    records = []
    for part in ("Training", "Test"):
        for class_name, label in CLASS_MAP.items():
            for path in sorted((data_dir / part / class_name).glob("*.jpg")):
                records.append(
                    {
                        "path": str(path),
                        "label": label,
                        "class_name": class_name,
                        "part": part,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    }
                )
    return records


def split_records(records: list[dict]):
    from sklearn.model_selection import train_test_split

    seen: set[str] = set()
    unique = []
    for rec in records:
        if rec["sha256"] in seen:
            continue
        seen.add(rec["sha256"])
        unique.append(rec)

    train_part = [r for r in unique if r["part"] == "Training"]
    test = [r for r in unique if r["part"] == "Test"]
    train, val = train_test_split(
        train_part, test_size=0.15, random_state=SEED, stratify=[r["label"] for r in train_part]
    )
    return train, val, test


def make_dataset(records: list[dict], training: bool) -> tf.data.Dataset:
    lookup = tf.keras.layers.StringLookup(vocabulary=CLASS_NAMES, num_oov_indices=0, output_mode="int")
    paths = [r["path"] for r in records]
    labels = np.asarray([lookup(r["label"]).numpy() for r in records], dtype=np.int32)

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(min(len(paths), 4000), seed=SEED, reshuffle_each_iteration=True)

    def load(path, label):
        image = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
        image = tf.image.resize(image, IMG_SIZE)
        return image, label

    ds = ds.map(load, num_parallel_calls=AUTOTUNE).batch(BATCH_SIZE).prefetch(AUTOTUNE)
    return ds


def build_model() -> tf.keras.Model:
    augment = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.1),
            tf.keras.layers.RandomZoom(0.1),
        ],
        name="augmentation",
    )
    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3), name="image")
    x = augment(inputs)
    x = tf.keras.layers.Rescaling(1.0 / 255, name="rescaling")(x)
    base = tf.keras.applications.MobileNetV2(
        include_top=False, weights="imagenet", input_shape=(*IMG_SIZE, 3)
    )
    base.trainable = False
    x = base(x)
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dropout(0.2, name="dropout")(x)
    outputs = tf.keras.layers.Dense(3, activation="softmax", name="classifier")(x)
    return tf.keras.Model(inputs, outputs, name="avocado_ripeness")


def find_base(model: tf.keras.Model) -> tf.keras.Model:
    return next(layer for layer in model.layers if layer.name.startswith("mobilenetv2"))


def build_inference_model(trained: tf.keras.Model) -> tf.keras.Model:
    """Same graph without the training-time augmentation layers."""
    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3), name="image")
    x = tf.keras.layers.Rescaling(1.0 / 255, name="rescaling")(inputs)
    base = tf.keras.applications.MobileNetV2(
        include_top=False, weights=None, input_shape=(*IMG_SIZE, 3)
    )
    x = base(x)
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dropout(0.2, name="dropout")(x)
    outputs = tf.keras.layers.Dense(3, activation="softmax", name="classifier")(x)
    model = tf.keras.Model(inputs, outputs, name="avocado_ripeness_inference")

    model.get_layer("rescaling").set_weights(trained.get_layer("rescaling").get_weights())
    model.get_layer("classifier").set_weights(trained.get_layer("classifier").get_weights())
    find_base(model).set_weights(find_base(trained).get_weights())
    return model


def evaluate(model: tf.keras.Model, ds: tf.data.Dataset, records: list[dict], name: str) -> dict:
    from sklearn.metrics import accuracy_score, f1_score

    probs = model.predict(ds, verbose=0)
    pred = probs.argmax(axis=1)
    true = np.array([CLASS_NAMES.index(r["label"]) for r in records])
    acc = float(accuracy_score(true, pred))
    f1_macro = float(f1_score(true, pred, average="macro"))
    cm = np.zeros((3, 3), dtype=int)
    for t, p in zip(true, pred):
        cm[t, p] += 1
    return {"split": name, "n": int(len(true)), "accuracy": acc, "macro_f1": f1_macro,
            "confusion_matrix": cm.tolist()}


def convert(model: tf.keras.Model, out_dir: Path) -> None:
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    (out_dir / "avocado_ripeness.tflite").write_bytes(converter.convert())

    plain = tf.lite.TFLiteConverter.from_keras_model(model)
    (out_dir / "avocado_ripeness_f32.tflite").write_bytes(plain.convert())


def verify_tflite(model: tf.keras.Model, tflite_path: Path, ds: tf.data.Dataset) -> float:
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    inputs, _ = next(iter(ds))
    batch = inputs.numpy()
    matches = 0
    for image in batch:
        interpreter.set_tensor(inp["index"], image[None].astype(inp["dtype"]))
        interpreter.invoke()
        tflite_probs = interpreter.get_tensor(out["index"])[0]
        keras_probs = model.predict(image[None], verbose=0)[0]
        matches += int(np.argmax(tflite_probs) == np.argmax(keras_probs))
    return matches / len(batch)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=r"C:\TEMP\opencode\data\fruits-360")
    parser.add_argument("--out", default=r"C:\TEMP\opencode\model_out")
    parser.add_argument("--head-epochs", type=int, default=8)
    parser.add_argument("--finetune-epochs", type=int, default=5)
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(SEED)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = collect(Path(args.data))
    train, val, test = split_records(records)
    print(f"train={len(train)} val={len(val)} test={len(test)}")

    train_ds = make_dataset(train, training=True)
    val_ds = make_dataset(val, training=False)
    test_ds = make_dataset(test, training=False)

    model = build_model()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    ckpt = out_dir / "best.keras"
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=3, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_accuracy", save_best_only=True),
    ]
    history = model.fit(
        train_ds, validation_data=val_ds, epochs=args.head_epochs, callbacks=callbacks, verbose=2
    )
    results = [evaluate(model, val_ds, val, "validation (frozen base)")]

    # H1: fine-tune the top 30 layers of MobileNetV2 with a small learning rate.
    base = find_base(model)
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.finetune_epochs,
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=2,
                                                   restore_best_weights=True)],
        verbose=2,
    )
    results.append(evaluate(model, val_ds, val, "validation (fine-tuned)"))
    results.append(evaluate(model, test_ds, test, "test"))

    inference = build_inference_model(model)
    # sanity check: inference graph must reproduce the training graph on clean inputs
    sample, _ = next(iter(val_ds))
    clean = sample[:8]
    diff = np.abs(inference.predict(clean, verbose=0) - model.predict(clean, verbose=0)).max()
    print(f"max |inference - training| = {diff:.2e}")

    inference.save(out_dir / "avocado_ripeness.keras")
    convert(inference, out_dir)
    (out_dir / "labels.txt").write_text("\n".join(CLASS_NAMES) + "\n", encoding="utf-8")

    tflite_acc = verify_tflite(inference, out_dir / "avocado_ripeness.tflite", val_ds)
    results.append({"tflite_agreement_with_keras": tflite_acc})
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))

    hist = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    (out_dir / "history_head.json").write_text(json.dumps(hist, indent=2), encoding="utf-8")
    print("saved to", out_dir, sorted(p.name for p in out_dir.iterdir()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
