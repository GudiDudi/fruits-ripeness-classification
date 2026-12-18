"""Дообучение модели на внешних фото (Wikimedia Commons) и честная оценка.

64 однозначно размеченных снимка (разметка Артура). Стратифицированная
5-кратная кросс-валидация: на каждом фолде модель дообучается только на
48 снимках и оценивается на оставшихся 16 (до и после).
"""
import json
import os
import sys
import collections

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import tensorflow as tf
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix

ROOT = os.path.dirname(os.path.abspath(__file__))
PHOTOS = os.path.join(ROOT, "field_test", "commons_photos")
LABELS = os.path.join(ROOT, "field_test", "reviewed_labels.json")
MODEL = os.path.join(ROOT, "kaggle_output_04", "experiment_results", "final_model.keras")
CLASS_NAMES = ["unripe", "ripe", "overripe"]
IMG_SIZE = (224, 224)

lab = json.load(open(LABELS, encoding="utf-8"))
items = sorted([(k, v) for k, v in lab.items() if v != "unclear"])
files = [k for k, _ in items]
labels = np.array([CLASS_NAMES.index(v) for _, v in items], dtype=np.int32)
print("unambiguous:", len(items), collections.Counter(labels.tolist()))


def load_ds(file_list, label_list, batch=16, shuffle=False):
    paths = [os.path.join(PHOTOS, f) for f in file_list]
    def decode(path, y):
        img = tf.io.read_file(path)
        img = tf.image.decode_jpeg(img, channels=3)
        img = tf.image.resize(img, IMG_SIZE)
        return img, y
    ds = tf.data.Dataset.from_tensor_slices((paths, label_list))
    if shuffle:
        ds = ds.shuffle(1000, seed=42)
    ds = ds.map(decode, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch)


def fresh_model():
    m = tf.keras.models.load_model(MODEL, compile=False)
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
    return m


def unfreeze_top(model, n=30):
    # Сохранённая модель плоская (161 слой): Conv1 ... out_relu — база MobileNetV2.
    names = [l.name for l in model.layers]
    start = names.index("Conv1")
    end = names.index("out_relu")
    base = model.layers[start:end + 1]
    head = model.layers[end + 1:]
    for layer in model.layers:
        layer.trainable = False
    for layer in base[-n:] + head:
        layer.trainable = True
    for layer in base[-n:]:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False


def evaluate(model, ds):
    probs = model.predict(ds, verbose=0)
    pred = probs.argmax(axis=1)
    return probs, pred


skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
all_before = np.zeros(len(items), dtype=np.int32)
all_after = np.zeros(len(items), dtype=np.int32)
fold_metrics = []

for fold, (tr, va) in enumerate(skf.split(files, labels)):
    train_ds = load_ds([files[i] for i in tr], labels[tr], shuffle=True)
    val_ds = load_ds([files[i] for i in va], labels[va])

    model = fresh_model()
    _, before = evaluate(model, val_ds)

    cw = collections.Counter(labels[tr])
    weights = {i: len(tr) / (len(cw) * cw[i]) for i in range(3)}
    unfreeze_top(model, 30)
    early = tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy", patience=3, restore_best_weights=True)
    model.fit(train_ds, validation_data=val_ds, epochs=15,
              callbacks=[early], class_weight=weights, verbose=2)

    _, after = evaluate(model, val_ds)
    all_before[va] = before
    all_after[va] = after
    fm = {
        "fold": fold,
        "val_n": int(len(va)),
        "acc_before": round(float(accuracy_score(labels[va], before)), 4),
        "acc_after": round(float(accuracy_score(labels[va], after)), 4),
    }
    fold_metrics.append(fm)
    print("FOLD", fold, fm)


def summarize(pred, name):
    acc = float(accuracy_score(labels, pred))
    mf1 = float(f1_score(labels, pred, average="macro"))
    cm = confusion_matrix(labels, pred, labels=[0, 1, 2])
    per_class = {}
    for i, c in enumerate(CLASS_NAMES):
        mask = labels == i
        per_class[c] = {
            "n": int(mask.sum()),
            "recall": round(float((pred[mask] == i).mean()), 4),
            "precision": round(float(((pred == i) & mask).sum() / max(1, (pred == i).sum())), 4),
        }
    return {
        "name": name,
        "n": int(len(labels)),
        "accuracy": round(acc, 4),
        "macro_f1": round(mf1, 4),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
    }


res = {
    "split": "5-fold stratified CV over 64 unambiguous external photos",
    "train_per_fold": 48,
    "val_per_fold": 16,
    "epochs": 15,
    "early_stopping_patience": 3,
    "learning_rate": 1e-5,
    "unfrozen_layers": 30,
    "class_weights": True,
    "before": summarize(all_before, "before"),
    "after": summarize(all_after, "after"),
    "folds": fold_metrics,
    "predictions_before": {files[i]: CLASS_NAMES[p] for i, p in enumerate(all_before)},
    "predictions_after": {files[i]: CLASS_NAMES[p] for i, p in enumerate(all_after)},
}

out = os.path.join(ROOT, "results", "05", "finetune_cv.json")
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("SAVED", out)
print("BEFORE", json.dumps(res["before"], ensure_ascii=False))
print("AFTER", json.dumps(res["after"], ensure_ascii=False))
