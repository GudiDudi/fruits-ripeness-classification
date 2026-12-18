"""Final verification of the two-model pipeline (gate + ripeness) via TFLite.

Everything is evaluated with exactly the same preprocessing as the Android app:
center-crop to a square -> bilinear resize -> float32 RGB in 0..255.

Sections written to --out JSON (and printed):
  1. ripeness model on the official avocado test split (1017 images);
  2. gate on held-out avocado test, other Fruits-360 classes (Test folder),
     ImageNette val (real photos) and freshly generated synthetic patterns;
  3. end-to-end pipeline metrics (gate -> ripeness);
  4. robustness: avocado test images under typical phone-photo distortions;
  5. timing on this PC (TFLite 4 threads + XNNPACK, same options as in the app);
  6. weird inputs: grayscale, tiny, RGBA, CMYK, huge (handled/resized before the model).

Usage:
  python verify_final.py --data C:/TEMP/opencode/data --out C:/TEMP/opencode/model_out
"""
from __future__ import annotations

import argparse
import io
import json
import os
import platform
import random
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

import tensorflow as tf

from train_model import CLASS_NAMES, collect, split_records

GATE_LABELS = ["avocado", "other"]
SEED = 42


# ------------------------------------------------------------------ preprocessing
def load_rgb(path_or_image, size: int) -> np.ndarray:
    img = path_or_image
    if not isinstance(img, Image.Image):
        img = Image.open(path_or_image)
    if img.mode != "RGB":
        img = img.convert("RGB")
    side = min(img.width, img.height)
    left = (img.width - side) // 2
    top = (img.height - side) // 2
    img = img.crop((left, top, left + side, top + side))
    if side != size:
        img = img.resize((size, size), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32)


def model_input(path_or_image, size: int) -> np.ndarray:
    return load_rgb(path_or_image, size)[None, ...]


class TFLiteModel:
    def __init__(self, path: Path, size: int, threads: int = 4):
        self.size = size
        self.interp = tf.lite.Interpreter(model_path=str(path), num_threads=threads)
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]
        self.out = self.interp.get_output_details()[0]

    def predict_array(self, arr: np.ndarray) -> np.ndarray:
        self.interp.set_tensor(self.inp["index"], arr.astype(self.inp["dtype"]))
        self.interp.invoke()
        return self.interp.get_tensor(self.out["index"])[0].copy()

    def predict(self, path_or_image) -> np.ndarray:
        return self.predict_array(model_input(path_or_image, self.size))


# ------------------------------------------------------------------------- helpers
def f1_and_cm(true: np.ndarray, pred: np.ndarray, n_classes: int):
    from sklearn.metrics import f1_score

    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(true, pred):
        cm[t, p] += 1
    return float(f1_score(true, pred, average="macro")), cm.tolist()


def fresh_synthetic(count: int = 200, seed: int = 2026) -> list[Image.Image]:
    """Same generator as in train_gate.py but with an unused seed -> unseen negatives."""
    rng = random.Random(seed)
    canv = 224
    out = []
    for i in range(count):
        kind = i % 5
        if kind == 0:
            img = Image.new("RGB", (canv, canv), tuple(rng.randrange(256) for _ in range(3)))
        elif kind == 1:
            top = np.array([rng.randrange(256) for _ in range(3)], dtype=np.float32)
            bottom = np.array([rng.randrange(256) for _ in range(3)], dtype=np.float32)
            rows = np.linspace(0, 1, canv, dtype=np.float32)[:, None]
            grad = top[None, :] * (1 - rows) + bottom[None, :] * rows
            img = Image.fromarray(np.repeat(grad[:, None, :], canv, axis=1).astype(np.uint8))
        elif kind == 2:
            img = Image.fromarray(
                np.random.default_rng(5000 + i).integers(0, 256, (canv, canv, 3), dtype=np.uint8)
            )
        elif kind == 3:
            noise = Image.fromarray(
                np.random.default_rng(5000 + i).integers(0, 256, (canv, canv, 3), dtype=np.uint8)
            )
            img = noise.filter(ImageFilter.GaussianBlur(rng.uniform(2, 8)))
        else:
            img = Image.new("RGB", (canv, canv), tuple(rng.randrange(256) for _ in range(3)))
            draw = ImageDraw.Draw(img)
            for _ in range(rng.randrange(3, 9)):
                x0, y0 = rng.randrange(canv), rng.randrange(canv)
                x1, y1 = rng.randrange(canv), rng.randrange(canv)
                draw.rectangle(
                    (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)),
                    fill=tuple(rng.randrange(256) for _ in range(3)),
                )
        out.append(img)
    return out


def distort(img: Image.Image, kind: str) -> Image.Image:
    """Phone-photo style distortions applied to the already preprocessed square image."""
    base = img.convert("RGB").resize((224, 224), Image.BILINEAR)
    if kind == "rotate_15":
        return base.rotate(15, resample=Image.BICUBIC)
    if kind == "rotate_-15":
        return base.rotate(-15, resample=Image.BICUBIC)
    if kind == "blur":
        return base.filter(ImageFilter.GaussianBlur(2.5))
    if kind == "dark":
        return ImageEnhance.Brightness(base).enhance(0.55)
    if kind == "bright":
        return ImageEnhance.Brightness(base).enhance(1.45)
    if kind == "low_contrast":
        return ImageEnhance.Contrast(base).enhance(0.5)
    if kind == "jpeg_q20":
        buf = io.BytesIO()
        base.save(buf, "JPEG", quality=20)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    if kind == "low_res_48":
        return base.resize((48, 48), Image.BILINEAR).resize((224, 224), Image.BILINEAR)
    if kind == "grayscale":
        return base.convert("L").convert("RGB")
    if kind == "crop_70":
        w, h = base.size
        dx, dy = int(w * 0.15), int(h * 0.15)
        return base.crop((dx, dy, w - dx, h - dy)).resize((224, 224), Image.BILINEAR)
    raise ValueError(kind)


def fresh_composites(sources: list[str], backgrounds: list[str], count: int, seed: int,
                     labels: list[str] | None = None):
    """Unseen phone-like photos: a studio fruit cut out of its white backdrop and pasted
    onto a real-world background. Same recipe as the training composites, but with a
    fresh seed and backgrounds/sources never seen by the gate.

    Returns (images, labels): labels[i] is the stage of the source fruit (or None)."""
    rng = random.Random(seed)
    canv = 224
    out: list[Image.Image] = []
    out_labels: list[str | None] = []
    tries = 0
    while len(out) < count and tries < count * 6:
        tries += 1
        src_idx = rng.randrange(len(sources))
        src = Image.open(sources[src_idx]).convert("RGB")
        arr = np.asarray(src).astype(np.int16)
        mask = (255 - arr.min(axis=2)) > 28
        if mask.sum() < 400:
            continue
        ys, xs = np.where(mask)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        if y1 - y0 < 20 or x1 - x0 < 20:
            continue
        crop = src.crop((x0, y0, x1, y1))
        alpha = Image.fromarray((mask[y0:y1, x0:x1] * 255).astype(np.uint8)).filter(
            ImageFilter.GaussianBlur(1.2)
        )
        bg = Image.open(backgrounds[rng.randrange(len(backgrounds))]).convert("RGB")
        bw, bh = bg.size
        side = min(bw, bh)
        left = rng.randrange(0, bw - side + 1)
        top = rng.randrange(0, bh - side + 1)
        canvas = bg.crop((left, top, left + side, top + side)).resize((canv, canv), Image.BILINEAR)
        scale = rng.uniform(0.45, 0.9) * canv / max(crop.size)
        size = (max(16, int(crop.width * scale)), max(16, int(crop.height * scale)))
        crop_r = crop.resize(size, Image.BILINEAR)
        alpha_r = alpha.resize(size, Image.BILINEAR)
        angle = rng.uniform(-25, 25)
        crop_r = crop_r.rotate(angle, expand=True, resample=Image.BICUBIC)
        alpha_r = alpha_r.rotate(angle, expand=True, resample=Image.BICUBIC)
        if crop_r.width >= canv or crop_r.height >= canv:
            continue
        px = rng.randrange(0, canv - crop_r.width + 1)
        py = rng.randrange(0, canv - crop_r.height + 1)
        canvas.paste(crop_r, (px, py), alpha_r)
        arr = np.asarray(canvas).astype(np.float32) * rng.uniform(0.8, 1.15) + rng.uniform(-18, 18)
        out.append(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)))
        out_labels.append(labels[src_idx] if labels is not None else None)
    return out, out_labels


# ------------------------------------------------------------------------ pipeline
class Pipeline:
    def __init__(self, gate: TFLiteModel, ripeness: TFLiteModel, threshold: float):
        self.gate = gate
        self.ripeness = ripeness
        self.threshold = threshold

    def run(self, img: Image.Image) -> dict:
        p_av = float(self.gate.predict_array(model_input(img, self.gate.size))[0])
        if p_av < self.threshold:
            return {"avocado": False, "p_avocado": p_av, "stage": None, "p_stage": None}
        probs = self.ripeness.predict_array(model_input(img, self.ripeness.size))
        idx = int(np.argmax(probs))
        return {
            "avocado": True,
            "p_avocado": p_av,
            "stage": CLASS_NAMES[idx],
            "p_stage": float(probs[idx]),
            "probs": probs.tolist(),
        }


def timing_ms(fn, images: list[Image.Image], repeat: int = 1) -> dict:
    for img in images[:5]:  # warm-up
        fn(img)
    times = []
    for _ in range(repeat):
        for img in images:
            t0 = time.perf_counter()
            fn(img)
            times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    return {
        "n": len(times),
        "mean_ms": round(statistics.mean(times), 2),
        "median_ms": round(statistics.median(times), 2),
        "p95_ms": round(times[int(len(times) * 0.95) - 1], 2),
        "min_ms": round(times[0], 2),
        "max_ms": round(times[-1], 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=r"C:\TEMP\opencode\data")
    parser.add_argument("--out", default=r"C:\TEMP\opencode\model_out")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--robust-n", type=int, default=400)
    args = parser.parse_args()

    data = Path(args.data)
    out_dir = Path(args.out)
    tf.keras.utils.set_random_seed(SEED)

    threshold = args.threshold
    gate_metrics_path = out_dir / "gate_metrics.json"
    if threshold is None and gate_metrics_path.exists():
        gm = json.loads(gate_metrics_path.read_text(encoding="utf-8"))
        threshold = float(gm[-1]["chosen_threshold"])
    if threshold is None:
        threshold = 0.5
    print("gate threshold:", threshold)

    gate = TFLiteModel(out_dir / "avocado_gate.tflite", 160)
    ripeness = TFLiteModel(out_dir / "avocado_ripeness.tflite", 224)
    pipe = Pipeline(gate, ripeness, threshold)

    report: dict = {"threshold": threshold, "models": {
        "gate": "avocado_gate.tflite", "ripeness": "avocado_ripeness.tflite"}}

    # ---- data
    _, _, avocado_test = split_records(collect(data / "fruits-360"))
    avocado_test_sorted = sorted(avocado_test, key=lambda r: (r["label"], r["path"]))
    print(f"avocado test: {len(avocado_test_sorted)}")

    other_test = sorted(str(p) for p in (data / "fruits-360-other" / "Test").rglob("*.jpg"))
    imagenet_val = sorted(str(p) for p in (data / "imagenette2-160" / "val").rglob("*.JPEG"))
    print(f"other fruits test: {len(other_test)}, imagenette val: {len(imagenet_val)}")
    synthetic = fresh_synthetic(200)

    # ---- 1. ripeness model alone (same preprocessing as the app)
    t0 = time.time()
    true = np.array([CLASS_NAMES.index(r["label"]) for r in avocado_test_sorted])
    ripe_probs = np.array([ripeness.predict(r["path"]) for r in avocado_test_sorted])
    pred = ripe_probs.argmax(axis=1)
    acc = float((pred == true).mean())
    macro_f1, cm = f1_and_cm(true, pred, 3)
    print(f"[1] ripeness test accuracy={acc:.4f} macro_f1={macro_f1:.4f} ({time.time()-t0:.0f}s)")
    report["ripeness_test"] = {
        "n": int(len(true)), "accuracy": acc, "macro_f1": macro_f1, "confusion_matrix": cm,
        "classes": CLASS_NAMES, "mean_confidence": float(ripe_probs.max(axis=1).mean()),
    }

    # ---- 2. gate on every group
    t0 = time.time()
    p_av_test = np.array([float(gate.predict(r["path"])[0]) for r in avocado_test_sorted])
    print(f"  gate on avocado test done ({time.time()-t0:.0f}s)")
    groups = {
        "avocado_test": p_av_test,
        "other_fruits_test": np.array([float(gate.predict(p)[0]) for p in other_test]),
        "imagenette_val": np.array([float(gate.predict(p)[0]) for p in imagenet_val]),
        "synthetic_unseen": np.array([float(gate.predict(img)[0]) for img in synthetic]),
    }
    print(f"  gate on negatives done ({time.time()-t0:.0f}s)")

    gate_report = {}
    for name, probs in groups.items():
        pass_rate = float((probs >= threshold).mean())
        gate_report[name] = {
            "n": int(len(probs)),
            "mean_p_avocado": float(probs.mean()),
            "median_p_avocado": float(np.median(probs)),
            "share_p_avocado_ge_threshold": pass_rate,
            "percentiles_p_avocado": {str(q): float(np.percentile(probs, q)) for q in (1, 5, 50, 95, 99)},
        }
        if name == "avocado_test":
            gate_report[name]["recall"] = pass_rate
        else:
            gate_report[name]["rejected_share"] = 1 - pass_rate
            gate_report[name]["false_accept_rate"] = pass_rate
    report["gate"] = gate_report
    print("[2] gate:", json.dumps(gate_report, indent=1)[:1200])

    # ---- 3. end-to-end pipeline on avocado test
    passed_pos = p_av_test >= threshold
    correct_pos = passed_pos & (pred == true)
    report["pipeline_on_avocado_test"] = {
        "n": int(len(true)),
        "gate_passed": int(passed_pos.sum()),
        "gate_rejected_as_not_avocado": int((~passed_pos).sum()),
        "gate_pass_rate": float(passed_pos.mean()),
        "correct_stage_given_passed": float((pred[passed_pos] == true[passed_pos]).mean()) if passed_pos.any() else None,
        "end_to_end_correct_rate": float(correct_pos.mean()),
    }

    neg_sets = {
        "other_fruits_test": groups["other_fruits_test"],
        "imagenette_val": groups["imagenette_val"],
        "synthetic_unseen": groups["synthetic_unseen"],
    }
    neg_all = np.concatenate(list(neg_sets.values()))
    false_accepts = neg_all >= threshold
    neg_stage = []
    if false_accepts.any():
        # what stage would a false-accepted negative get?
        idxs = np.where(groups["imagenette_val"] >= threshold)[0][:50]
        for i in idxs:
            p = ripeness.predict(imagenet_val[i])
            neg_stage.append(CLASS_NAMES[int(np.argmax(p))])
    report["pipeline_on_negatives"] = {
        "n": int(len(neg_all)),
        "rejected_as_not_avocado": int((~false_accepts).sum()),
        "rejection_rate": float((~false_accepts).mean()),
        "false_accepts": int(false_accepts.sum()),
        "false_accept_rate": float(false_accepts.mean()),
        "false_accepts_by_group": {k: int((v >= threshold).sum()) for k, v in neg_sets.items()},
        "false_accepted_stage_examples": neg_stage,
    }
    total_n = len(true) + len(neg_all)
    total_correct = int(correct_pos.sum() + (~false_accepts).sum())
    report["pipeline_combined"] = {
        "n": int(total_n),
        "correct": total_correct,
        "accuracy": total_correct / total_n,
    }
    print("[3] pipeline:", json.dumps({
        k: report[k] for k in ("pipeline_on_avocado_test", "pipeline_on_negatives", "pipeline_combined")
    }, indent=1))

    # ---- 4. robustness on distorted avocado test images
    rng = random.Random(SEED)
    rob_subset = rng.sample(avocado_test_sorted, min(args.robust_n, len(avocado_test_sorted)))
    dist_kinds = [
        "rotate_15", "rotate_-15", "blur", "dark", "bright",
        "low_contrast", "jpeg_q20", "low_res_48", "grayscale", "crop_70",
    ]
    robust = {}
    for kind in dist_kinds:
        passed = 0
        correct = 0
        for r in rob_subset:
            img = distort(Image.open(r["path"]), kind)
            res = pipe.run(img)
            if res["avocado"]:
                passed += 1
                if res["stage"] == r["label"]:
                    correct += 1
        robust[kind] = {
            "n": len(rob_subset),
            "gate_pass_rate": passed / len(rob_subset),
            "ripeness_accuracy_given_passed": correct / passed if passed else None,
            "end_to_end_correct_rate": correct / len(rob_subset),
        }
        print(f"[4] {kind}: pass={passed}/{len(rob_subset)} correct={correct}")
    report["robustness"] = robust

    # ---- 4b. brand-new examples: composites on unseen backgrounds (ImageNette val)
    av_composites, av_stage_true = fresh_composites(
        [r["path"] for r in avocado_test_sorted], imagenet_val, 200, seed=777,
        labels=[r["label"] for r in avocado_test_sorted],
    )
    other_composites, _ = fresh_composites(
        sorted(str(p) for p in (data / "fruits-360-other" / "Test").rglob("*.jpg")),
        imagenet_val, 200, seed=778,
    )
    # each composite keeps the stage of the avocado it was cut from
    av_res = [pipe.run(im) for im in av_composites]
    av_pass = [r["avocado"] for r in av_res]
    av_stage_ok = [r["avocado"] and r["stage"] == t for r, t in zip(av_res, av_stage_true)]
    oth_res = [pipe.run(im) for im in other_composites]
    oth_rejected = [not r["avocado"] for r in oth_res]
    report["new_examples_unseen_composites"] = {
        "avocado_composites": {
            "n": len(av_res),
            "gate_pass_rate": float(np.mean(av_pass)),
            "stage_accuracy_given_passed": float(np.sum(av_stage_ok) / max(1, sum(av_pass))),
            "end_to_end_correct_rate": float(np.mean(av_stage_ok)),
            "mean_p_avocado": float(np.mean([r["p_avocado"] for r in av_res])),
        },
        "other_fruit_composites": {
            "n": len(oth_res),
            "rejected_share": float(np.mean(oth_rejected)),
            "mean_p_avocado": float(np.mean([r["p_avocado"] for r in oth_res])),
        },
        "note": "cutouts of Test images pasted on ImageNette val photos (backgrounds never used in training)",
    }
    print("[4b] new composites:", json.dumps(report["new_examples_unseen_composites"], indent=1))

    # ---- 5. timing on this PC
    timing_imgs = [Image.open(r["path"]) for r in avocado_test_sorted[:150]]
    t_gate = timing_ms(lambda im: gate.predict_array(model_input(im, gate.size)), timing_imgs)
    t_ripe = timing_ms(lambda im: ripeness.predict_array(model_input(im, ripeness.size)), timing_imgs)
    t_pipe = timing_ms(lambda im: pipe.run(im), timing_imgs[:120])
    t_pre_gate = timing_ms(lambda im: model_input(im, gate.size), timing_imgs[:120], repeat=2)
    t_pre_ripe = timing_ms(lambda im: model_input(im, ripeness.size), timing_imgs[:120], repeat=2)
    report["timing_pc_ms"] = {
        "gate_inference": t_gate,
        "ripeness_inference": t_ripe,
        "full_pipeline_avocado_image": t_pipe,
        "preprocess_gate": t_pre_gate,
        "preprocess_ripeness": t_pre_ripe,
        "note": "TFLite Python interpreter, 4 threads, XNNPACK — same options as the app. "
                "PC timings, not a phone.",
    }
    print("[5] timing:", json.dumps(report["timing_pc_ms"], indent=1))

    # ---- 6. weird inputs: preprocessing must survive them
    weird = {}
    src = Image.open(avocado_test_sorted[0]["path"])
    cases = {
        "grayscale_L": src.convert("L"),
        "rgba_png": src.convert("RGBA"),
        "cmyk_jpeg": src.convert("CMYK"),
        "tiny_16x16": src.resize((16, 16)),
        "wide_1200x300": src.resize((1200, 300)),
        "huge_6000x4000": src.resize((6000, 4000)),
    }
    for name, img in cases.items():
        res = pipe.run(img)
        weird[name] = {"ok": True, "avocado": res["avocado"], "stage": res["stage"], "p_avocado": round(res["p_avocado"], 4)}
    # corrupt inputs must raise in the loader (the app shows a friendly error)
    garbage = [
        ("text_file", b"this is definitely not a jpeg"),
        ("empty_file", b""),
        ("truncated_jpeg", (lambda b: (src.save(b, "JPEG"), b.getvalue()[:40])[1])(io.BytesIO())),
    ]
    for name, payload in garbage:
        try:
            Image.open(io.BytesIO(payload)).convert("RGB").load()
            weird[name] = {"ok": False, "error": "decoded unexpectedly"}
        except Exception as exc:  # noqa: BLE001
            weird[name] = {"ok": True, "error_type": type(exc).__name__}
    report["weird_inputs"] = weird

    # ---- machine info
    report["machine"] = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": sys.version.split()[0],
        "tensorflow": tf.__version__,
    }
    machine_json = out_dir / "machine_info.json"
    if machine_json.exists():
        report["machine"].update(json.loads(machine_json.read_text(encoding="utf-8")))

    (out_dir / "final_verification.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("saved", out_dir / "final_verification.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
