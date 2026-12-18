"""Train the "avocado or not" gate and export it to TFLite.

The ripeness model always answers unripe/ripe/overripe, so a photo of an apple or a
chair still gets a stage. This script trains a binary gate:

    avocado (0)  vs  other (1)

Training data:
  * positives: the same avocado train split as train_model.py (no leakage with test)
    plus ~1200 composites: the avocado cut out of the studio photo and pasted onto a
    random real-world background, so the gate does not learn "white background = avocado";
  * negatives: other Fruits-360 classes (studio), composites of those fruits,
    ImageNette2-160 real photos (train split only) and synthetic patterns
    (solid colours, gradients, noise) that a phone camera easily produces.

Evaluation is done on splits that are never used for training:
  * avocado test split (1017 images),
  * Fruits-360 other classes, official Test folder,
  * ImageNette val split,
  * synthetic patterns.

Outputs (into --out, default ./model_out):
  avocado_gate.keras / avocado_gate.tflite / gate_labels.txt / gate_metrics.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw, ImageFilter

from train_model import SEED, collect, split_records

IMG_SIZE = (160, 160)
BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE
GATE_LABELS = ["avocado", "other"]
CANVAS = 224


# --------------------------------------------------------------------------- data
def list_images(folder: Path, suffixes=(".jpg", ".jpeg", ".png")) -> list[str]:
    if not folder.exists():
        return []
    return [str(p) for p in sorted(folder.rglob("*")) if p.suffix.lower() in suffixes]


def other_fruit_records(root: Path) -> tuple[list[str], list[str], list[str]]:
    """Fruits-360 non-avocado classes: Training -> stratified train/val, Test -> test."""
    from sklearn.model_selection import train_test_split

    train_part = list_images(root / "Training")
    test = list_images(root / "Test")
    classes = [Path(p).parent.name for p in train_part]
    train, val = train_test_split(
        train_part, test_size=0.15, random_state=SEED, stratify=classes
    )
    return train, val, test


def imagenette_records(root: Path, train_limit: int = 2400, val_limit: int = 400):
    train = list_images(root / "train", (".jpeg",))
    val = list_images(root / "val", (".jpeg",))
    rng = random.Random(SEED)
    rng.shuffle(train)
    rng.shuffle(val)
    return train[:train_limit], val[:val_limit]


def build_composites(
    sources: list[str], backgrounds: list[str], out_dir: Path, count: int, tag: str
) -> list[str]:
    """Cut the object out of a white-background studio photo and paste it on a photo."""
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("*.jpg"))
    if len(existing) >= count:
        return [str(p) for p in existing[:count]]

    rng = random.Random(SEED + (1 if tag == "avocado" else 2))
    made = 0
    for i in range(count * 3):
        if made >= count:
            break
        src = Image.open(sources[rng.randrange(len(sources))]).convert("RGB")
        arr = np.asarray(src).astype(np.int16)
        mask = (255 - arr.min(axis=2)) > 28  # distance from the white backdrop
        if mask.sum() < 400:
            continue
        ys, xs = np.where(mask)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        if y1 - y0 < 20 or x1 - x0 < 20:
            continue
        crop = src.crop((x0, y0, x1, y1))
        alpha = Image.fromarray((mask[y0:y1, x0:x1] * 255).astype(np.uint8))
        alpha = alpha.filter(ImageFilter.GaussianBlur(1.2))

        bg = Image.open(backgrounds[rng.randrange(len(backgrounds))]).convert("RGB")
        bw, bh = bg.size
        side = min(bw, bh)
        left = rng.randrange(0, bw - side + 1)
        top = rng.randrange(0, bh - side + 1)
        canvas = bg.crop((left, top, left + side, top + side)).resize((CANVAS, CANVAS), Image.BILINEAR)

        scale = rng.uniform(0.45, 0.9) * CANVAS / max(crop.size)
        size = (max(16, int(crop.width * scale)), max(16, int(crop.height * scale)))
        crop_r = crop.resize(size, Image.BILINEAR)
        alpha_r = alpha.resize(size, Image.BILINEAR)
        angle = rng.uniform(-25, 25)
        crop_r = crop_r.rotate(angle, expand=True, resample=Image.BICUBIC)
        alpha_r = alpha_r.rotate(angle, expand=True, resample=Image.BICUBIC)
        if crop_r.width >= CANVAS or crop_r.height >= CANVAS:
            continue
        px = rng.randrange(0, CANVAS - crop_r.width + 1)
        py = rng.randrange(0, CANVAS - crop_r.height + 1)
        canvas.paste(crop_r, (px, py), alpha_r)

        arr = np.asarray(canvas).astype(np.float32)
        arr *= rng.uniform(0.8, 1.15)
        arr += rng.uniform(-18, 18)
        canvas = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        canvas.save(out_dir / f"{tag}_{made:05d}.jpg", quality=88)
        made += 1
    print(f"[composites:{tag}] {made} images -> {out_dir}")
    return [str(p) for p in sorted(out_dir.glob("*.jpg"))]


def build_synthetic(out_dir: Path, count: int = 200) -> list[str]:
    """Blank walls, gradients, noise and simple patterns: the usual accidental photos."""
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("*.jpg"))
    if len(existing) >= count:
        return [str(p) for p in existing[:count]]

    rng = random.Random(SEED + 3)
    for i in range(count):
        img = Image.new("RGB", (CANVAS, CANVAS))
        kind = i % 5
        if kind == 0:  # flat colour
            img.paste(Image.new("RGB", (CANVAS, CANVAS), tuple(rng.randrange(256) for _ in range(3))))
        elif kind == 1:  # vertical gradient
            top = np.array([rng.randrange(256) for _ in range(3)], dtype=np.float32)
            bottom = np.array([rng.randrange(256) for _ in range(3)], dtype=np.float32)
            rows = np.linspace(0, 1, CANVAS, dtype=np.float32)[:, None]
            grad = top[None, :] * (1 - rows) + bottom[None, :] * rows
            img = Image.fromarray(np.repeat(grad[:, None, :], CANVAS, axis=1).astype(np.uint8))
        elif kind == 2:  # uniform noise
            img = Image.fromarray(
                np.random.default_rng(i).integers(0, 256, (CANVAS, CANVAS, 3), dtype=np.uint8)
            )
        elif kind == 3:  # blurred noise, looks like an out-of-focus shot
            noise = Image.fromarray(
                np.random.default_rng(i).integers(0, 256, (CANVAS, CANVAS, 3), dtype=np.uint8)
            )
            img = noise.filter(ImageFilter.GaussianBlur(rng.uniform(2, 8)))
        else:  # simple geometric pattern
            draw = ImageDraw.Draw(img)
            img.paste(Image.new("RGB", (CANVAS, CANVAS), tuple(rng.randrange(256) for _ in range(3))))
            for _ in range(rng.randrange(3, 9)):
                x0, y0 = rng.randrange(CANVAS), rng.randrange(CANVAS)
                x1, y1 = rng.randrange(CANVAS), rng.randrange(CANVAS)
                draw.rectangle(
                    (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)),
                    fill=tuple(rng.randrange(256) for _ in range(3)),
                )
        img.save(out_dir / f"synthetic_{i:04d}.jpg", quality=90)
    print(f"[synthetic] {count} images -> {out_dir}")
    return [str(p) for p in sorted(out_dir.glob("*.jpg"))]


def make_dataset(paths: list[str], labels: list[int], training: bool) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices((paths, np.asarray(labels, dtype=np.int32)))
    if training:
        ds = ds.shuffle(min(len(paths), 8000), seed=SEED, reshuffle_each_iteration=True)

    def load(path, label):
        image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        image = tf.image.resize(image, IMG_SIZE)
        return image, label

    return ds.map(load, num_parallel_calls=AUTOTUNE).batch(BATCH_SIZE).prefetch(AUTOTUNE)


# -------------------------------------------------------------------------- model
def build_model() -> tf.keras.Model:
    augment = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.08),
            tf.keras.layers.RandomZoom(0.12),
            tf.keras.layers.RandomBrightness(0.12),
            tf.keras.layers.RandomContrast(0.12),
        ],
        name="augmentation",
    )
    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3), name="image")
    x = tf.keras.layers.Rescaling(1.0 / 255, name="rescaling")(inputs)
    x = augment(x)
    base = tf.keras.applications.MobileNetV2(
        include_top=False, weights="imagenet", input_shape=(*IMG_SIZE, 3)
    )
    base.trainable = False
    x = base(x)
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dropout(0.2, name="dropout")(x)
    outputs = tf.keras.layers.Dense(2, activation="softmax", name="classifier")(x)
    return tf.keras.Model(inputs, outputs, name="avocado_gate")


def find_base(model: tf.keras.Model) -> tf.keras.Model:
    return next(layer for layer in model.layers if layer.name.startswith("mobilenetv2"))


def build_inference_model(trained: tf.keras.Model) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3), name="image")
    x = tf.keras.layers.Rescaling(1.0 / 255, name="rescaling")(inputs)
    base = tf.keras.applications.MobileNetV2(
        include_top=False, weights=None, input_shape=(*IMG_SIZE, 3)
    )
    x = base(x)
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dropout(0.2, name="dropout")(x)
    outputs = tf.keras.layers.Dense(2, activation="softmax", name="classifier")(x)
    model = tf.keras.Model(inputs, outputs, name="avocado_gate_inference")
    model.get_layer("rescaling").set_weights(trained.get_layer("rescaling").get_weights())
    model.get_layer("classifier").set_weights(trained.get_layer("classifier").get_weights())
    find_base(model).set_weights(find_base(trained).get_weights())
    return model


def avocado_probs(model: tf.keras.Model, ds: tf.data.Dataset) -> np.ndarray:
    return model.predict(ds, verbose=0)[:, 0]


def pick_threshold(pos: np.ndarray, neg: np.ndarray, min_recall: float = 0.99) -> float:
    """Highest threshold that still keeps avocado recall >= min_recall on validation."""
    candidates = np.linspace(0.01, 0.99, 197)
    best = 0.5
    for t in candidates:
        recall = float((pos >= t).mean())
        if recall >= min_recall:
            best = float(t)
        else:
            break
    return best


def summarize(name: str, pos: np.ndarray, neg: np.ndarray, threshold: float) -> dict:
    recall = float((pos >= threshold).mean())
    false_accept = float((neg >= threshold).mean())
    return {
        "split": name,
        "avocado_images": int(len(pos)),
        "other_images": int(len(neg)),
        "threshold": threshold,
        "avocado_recall": recall,
        "false_accept_rate": false_accept,
        "balanced_accuracy": (recall + (1 - false_accept)) / 2,
        "mean_p_avocado_on_avocado": float(pos.mean()),
        "mean_p_avocado_on_other": float(neg.mean()) if len(neg) else None,
        "p_avocado_other_percentiles": [float(np.percentile(neg, q)) for q in (50, 90, 99)] if len(neg) else None,
    }


def convert(model: tf.keras.Model, out_dir: Path) -> None:
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    (out_dir / "avocado_gate.tflite").write_bytes(converter.convert())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=r"C:\TEMP\opencode\data")
    parser.add_argument("--out", default=r"C:\TEMP\opencode\model_out")
    parser.add_argument("--head-epochs", type=int, default=4)
    parser.add_argument("--finetune-epochs", type=int, default=3)
    parser.add_argument("--unfreeze", type=int, default=40,
                        help="how many top MobileNetV2 layers to unfreeze for fine-tuning")
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(SEED)
    data = Path(args.data)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- positives
    avocado_train, avocado_val, avocado_test = split_records(collect(data / "fruits-360"))
    other = data / "fruits-360-other"
    other_train, other_val, other_test = other_fruit_records(other)
    imagenet_train, imagenet_val = imagenette_records(data / "imagenette2-160")
    synthetic = build_synthetic(data / "synthetic-negatives", 200)
    synthetic_test = synthetic[:100]
    synthetic_train = synthetic[100:]

    avocado_composites = build_composites(
        [r["path"] for r in avocado_train], imagenet_train,
        data / "composites" / "avocado", 1200, "avocado",
    )
    other_composites = build_composites(
        other_train, imagenet_train, data / "composites" / "other", 1200, "other",
    )

    imagenet_train_s = imagenet_train[:2400]
    rng = random.Random(SEED)
    other_train_s = other_train

    pos_train = [r["path"] for r in avocado_train] + avocado_composites
    neg_train = (
        other_train_s + other_composites + imagenet_train_s + synthetic_train
    )
    pos_val = [r["path"] for r in avocado_val]
    imagenet_val_part, imagenet_test_part = imagenet_val[:200], imagenet_val[200:]
    neg_val = other_val + imagenet_val_part + synthetic_test
    pos_test = [r["path"] for r in avocado_test]
    neg_test = other_test + imagenet_test_part + synthetic_test

    print(
        f"train: avocado={len(pos_train)} other={len(neg_train)} "
        f"(fruits={len(other_train_s)}, composites={len(other_composites)}, "
        f"imagenette={len(imagenet_train_s)}, synthetic={len(synthetic_train)}) | "
        f"val: {len(pos_val)}/{len(neg_val)} (fruits={len(other_val)}) | "
        f"test: {len(pos_test)}/{len(neg_test)}"
    )

    train_ds = make_dataset(pos_train + neg_train, [0] * len(pos_train) + [1] * len(neg_train), True)
    val_ds = make_dataset(pos_val + neg_val, [0] * len(pos_val) + [1] * len(neg_val), False)
    # negatives outnumber positives after adding all other-fruit classes: rebalance the loss
    neg_weight = 1.0
    pos_weight = len(neg_train) / len(pos_train)
    class_weight = {0: pos_weight, 1: neg_weight}
    print(f"class_weight: {class_weight}")
    avocado_test_ds = make_dataset(pos_test, [0] * len(pos_test), False)
    other_test_ds = make_dataset(neg_test, [1] * len(neg_test), False)
    # keep the sources separated for the report
    other_only_ds = make_dataset(other_test, [1] * len(other_test), False)
    imagenet_val_ds = make_dataset(imagenet_test_part, [1] * len(imagenet_test_part), False)
    synthetic_ds = make_dataset(synthetic_test, [1] * len(synthetic_test), False)

    model = build_model()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    best_weights = out_dir / "best_gate.weights.h5"
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2,
                                         min_delta=1e-3, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(
            str(best_weights), monitor="val_loss", save_best_only=True, save_weights_only=True
        ),
    ]
    history_head = model.fit(
        train_ds, validation_data=val_ds, epochs=args.head_epochs, callbacks=callbacks,
        class_weight=class_weight, verbose=2,
    )

    base = find_base(model)
    base.trainable = True
    for layer in base.layers[:-args.unfreeze]:
        layer.trainable = False
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    history_ft = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.finetune_epochs,
        callbacks=callbacks,
        class_weight=class_weight,
        verbose=2,
    )
    # keep the best checkpoint across both phases (the head phase may beat fine-tuning)
    model.load_weights(str(best_weights))

    history = {
        "head": {k: [float(v) for v in vals] for k, vals in history_head.history.items()},
        "finetune": {k: [float(v) for v in vals] for k, vals in history_ft.history.items()},
    }
    (out_dir / "history_gate.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    inference = build_inference_model(model)
    inference.save(out_dir / "avocado_gate.keras")
    convert(inference, out_dir)
    (out_dir / "gate_labels.txt").write_text("\n".join(GATE_LABELS) + "\n", encoding="utf-8")

    val_pos = avocado_probs(inference, make_dataset(pos_val, [0] * len(pos_val), False))
    val_neg = avocado_probs(inference, make_dataset(neg_val, [1] * len(neg_val), False))
    threshold = pick_threshold(val_pos, val_neg, min_recall=0.99)

    test_pos = avocado_probs(inference, avocado_test_ds)
    results = [
        summarize("validation", val_pos, val_neg, threshold),
        summarize("avocado test vs Fruits-360 other test", test_pos,
                  avocado_probs(inference, other_only_ds), threshold),
        summarize("avocado test vs ImageNette val", test_pos,
                  avocado_probs(inference, imagenet_val_ds), threshold),
        summarize("avocado test vs synthetic patterns", test_pos,
                  avocado_probs(inference, synthetic_ds), threshold),
        summarize("avocado test vs all negatives", test_pos,
                  avocado_probs(inference, other_test_ds), threshold),
    ]

    # TFLite sanity check
    interp = tf.lite.Interpreter(model_path=str(out_dir / "avocado_gate.tflite"))
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    sample, _ = next(iter(avocado_test_ds))
    batch = sample[:16].numpy()
    tfl = []
    for image in batch:
        interp.set_tensor(inp["index"], image[None].astype(inp["dtype"]))
        interp.invoke()
        tfl.append(interp.get_tensor(out["index"])[0])
    keras = inference.predict(batch, verbose=0)
    diff = float(np.abs(np.array(tfl) - keras).max())
    results.append({
        "chosen_threshold": threshold,
        "tflite_max_abs_diff_vs_keras": diff,
        "tflite_agreement": float((np.argmax(np.array(tfl), 1) == keras.argmax(1)).mean()),
    })
    (out_dir / "gate_metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
