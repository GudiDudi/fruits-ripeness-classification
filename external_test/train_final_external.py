"""Финальное дообучение на всех 64 внешних фото и сохранение модели."""
import json
import os
import collections

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import tensorflow as tf

ROOT = os.path.dirname(os.path.abspath(__file__))
PHOTOS = os.path.join(ROOT, "field_test", "commons_photos")
LABELS = os.path.join(ROOT, "field_test", "reviewed_labels.json")
MODEL = os.path.join(ROOT, "kaggle_output_04", "experiment_results", "final_model.keras")
OUT = os.path.join(ROOT, "results", "05")
CLASS_NAMES = ["unripe", "ripe", "overripe"]
IMG_SIZE = (224, 224)

lab = json.load(open(LABELS, encoding="utf-8"))
items = sorted([(k, v) for k, v in lab.items() if v != "unclear"])
files = [k for k, _ in items]
labels = np.array([CLASS_NAMES.index(v) for _, v in items], dtype=np.int32)

paths = [os.path.join(PHOTOS, f) for f in files]
ds = tf.data.Dataset.from_tensor_slices((paths, labels))


def decode(path, y):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, IMG_SIZE)
    return img, y


eval_ds = ds.map(decode, num_parallel_calls=tf.data.AUTOTUNE).batch(16)
ds = ds.shuffle(500, seed=42).map(decode, num_parallel_calls=tf.data.AUTOTUNE).batch(16)

model = tf.keras.models.load_model(MODEL, compile=False)
names = [l.name for l in model.layers]
start = names.index("Conv1")
end = names.index("out_relu")
base = model.layers[start:end + 1]
head = model.layers[end + 1:]
for layer in model.layers:
    layer.trainable = False
for layer in base[-30:] + head:
    layer.trainable = True
for layer in base[-30:]:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

# Финальная модель: без class_weight. С весами (как в CV) сеть смещается в
# сторону редкого overripe: на 64 фото accuracy падала до 0.36.
early = tf.keras.callbacks.EarlyStopping(
    monitor="loss", patience=2, restore_best_weights=True)
hist = model.fit(ds, epochs=10, callbacks=[early], verbose=2)

probs = model.predict(eval_ds, verbose=0)
pred = probs.argmax(axis=1)
acc = float((pred == labels).mean())
from sklearn.metrics import f1_score
mf1 = float(f1_score(labels, pred, average="macro"))
cm = tf.math.confusion_matrix(labels, pred, num_classes=3).numpy().tolist()

out_model = os.path.join(OUT, "finetuned_external_model.keras")
model.save(out_model)
summary = {
    "trained_on": "all 64 unambiguous external photos (reviewed_labels.json)",
    "epochs_run": len(hist.epoch),
    "train_accuracy": round(acc, 4),
    "train_macro_f1": round(mf1, 4),
    "confusion_matrix": cm,
    "class_counts": dict(collections.Counter(labels.tolist())),
    "note": "оценка на обучающих фото, не на отложенных; честная оценка — в finetune_cv.json (5-fold CV 0.500 -> 0.609)",
}
json.dump(summary, open(os.path.join(OUT, "finetuned_external_summary.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print("SAVED", out_model.replace(ROOT, "."))
print(json.dumps(summary, ensure_ascii=False))
