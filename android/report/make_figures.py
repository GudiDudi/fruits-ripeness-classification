"""Build all figures for the report and the presentation.

Run from the repo root:
  python report/make_figures.py --data C:/TEMP/opencode/data --model-out C:/TEMP/opencode/model_out
Figures are written to report/figures/.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))
from train_model import CLASS_MAP, CLASS_NAMES, collect, split_records  # noqa: E402

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
})

LEAF = "#2F5D3A"
LEAF_LIGHT = "#9CCC65"
COLORS = {"unripe": "#8CB93B", "ripe": "#2E7D32", "overripe": "#4E342E"}
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def fig_examples(data: Path) -> None:
    rng = random.Random(7)
    parts = []
    for cls in ("Avocado Green 1", "Avocado 1", "Avocado 2", "Avocado Black 1"):
        files = sorted((data / "fruits-360" / "Training" / cls).glob("*.jpg"))
        picks = rng.sample(files, 3)
        parts.append((cls, picks))
    fig, axes = plt.subplots(len(parts), 3, figsize=(6.4, 7.4))
    titles = {
        "Avocado Green 1": "Avocado Green 1 → unripe",
        "Avocado 1": "Avocado 1 → ripe",
        "Avocado 2": "Avocado 2 → ripe",
        "Avocado Black 1": "Avocado Black 1 → overripe",
    }
    for r, (cls, picks) in enumerate(parts):
        for c, p in enumerate(picks):
            ax = axes[r][c]
            ax.imshow(Image.open(p))
            ax.axis("off")
            if c == 0:
                ax.set_title(titles[cls], loc="left", fontsize=10, pad=6)
    fig.suptitle("Fruits-360: классы авокадо (100×100, студийный белый фон)", y=1.005, fontsize=12)
    fig.tight_layout(h_pad=0.8)
    fig.savefig(FIG / "fig_dataset_examples.png")
    plt.close(fig)

    # non-avocado negatives: other fruits + imagenette
    other = []
    for cls in ("Apple Red 1", "Banana 1", "Blueberry 1"):
        files = sorted((data / "fruits-360-other" / "Training" / cls).glob("*.jpg"))
        if files:
            other.append(("Другой фрукт: " + cls, Image.open(rng.choice(files))))
    im_root = data / "imagenette2-160" / "val"
    if im_root.exists():
        syn = {"n01440764": "tench", "n02102040": "English springer", "n03028079": "church", "n04147183": "golf ball"}
        for d, name in syn.items():
            files = sorted((im_root / d).glob("*.JPEG"))
            if files:
                other.append(("ImageNette: " + name, Image.open(rng.choice(files))))
    fig, axes = plt.subplots(2, 4 if len(other) > 3 else len(other), figsize=(11, 5.6))
    axes = np.atleast_2d(axes)
    for i, (title, img) in enumerate(other[:8]):
        ax = axes.flat[i]
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(title, fontsize=9)
    for j in range(len(other), axes.size):
        axes.flat[j].axis("off")
    fig.suptitle("Негативы для гейта: другие фрукты Fruits-360 и реальные фото ImageNette", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG / "fig_negatives_examples.png")
    plt.close(fig)


def fig_distribution(data: Path) -> None:
    _, _, test = split_records(collect(data / "fruits-360"))
    records = collect(data / "fruits-360")
    train, val, test = split_records(records)
    counts = {n: {"train": 0, "val": 0, "test": 0} for n in CLASS_NAMES}
    for split, name in ((train, "train"), (val, "val"), (test, "test")):
        for r in split:
            counts[r["label"]][name] += 1
    x = np.arange(len(CLASS_NAMES))
    w = 0.26
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for i, (split, color) in enumerate((("train", "#A5D6A7"), ("val", "#66BB6A"), ("test", LEAF))):
        vals = [counts[n][split] for n in CLASS_NAMES]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=f"{split} ({sum(vals)})", color=color)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 4, str(v), ha="center", fontsize=8)
    ax.set_xticks(x, CLASS_NAMES)
    ax.set_ylabel("изображений")
    ax.set_title("Разбиение датасета авокадо Fruits-360")
    ax.legend(frameon=False, fontsize=9)
    ax.set_ylim(0, max(v["train"] for v in counts.values()) * 1.18)
    fig.savefig(FIG / "fig_class_distribution.png")
    plt.close(fig)
    return counts


def _bar_text(ax, bars, fmt="{:.3f}"):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005, fmt.format(b.get_height()),
                ha="center", fontsize=8)


def fig_training_ripeness(model_out: Path) -> None:
    hist_path = model_out / "history_head.json"
    if not hist_path.exists():
        return
    h = json.loads(hist_path.read_text(encoding="utf-8"))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.4, 3.6))
    epochs = range(1, len(h["accuracy"]) + 1)
    a1.plot(epochs, h["accuracy"], "-o", color=LEAF, label="train")
    a1.plot(epochs, h["val_accuracy"], "-s", color="#F9A825", label="validation")
    a1.set_title("Голова (база заморожена): accuracy")
    a1.set_xlabel("эпоха")
    a1.set_ylabel("accuracy")
    a1.legend(frameon=False)
    a1.set_ylim(0.8, 1.01)
    a1.grid(alpha=0.25)

    a2.plot(epochs, h["loss"], "-o", color=LEAF, label="train")
    a2.plot(epochs, h["val_loss"], "-s", color="#F9A825", label="validation")
    a2.set_title("Голова (база заморожена): loss")
    a2.set_xlabel("эпоха")
    a2.set_ylabel("loss")
    a2.legend(frameon=False)
    a2.grid(alpha=0.25)
    fig.suptitle("Обучение классификатора зрелости: 8 эпох головы; после fine-tune (H1) val accuracy 1.000", y=1.04)
    fig.tight_layout()
    fig.savefig(FIG / "fig_training_ripeness.png")
    plt.close(fig)


def fig_training_gate(model_out: Path) -> None:
    hist_path = model_out / "history_gate.json"
    if not hist_path.exists():
        return
    h = json.loads(hist_path.read_text(encoding="utf-8"))
    series = {}
    for phase in ("head", "finetune"):
        for k, v in h.get(phase, {}).items():
            series.setdefault(k, []).extend(v)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.4, 3.6))
    epochs = range(1, len(series["accuracy"]) + 1)
    n_head = len(h.get("head", {}).get("accuracy", []))
    for ax, tr, va, title in ((a1, "accuracy", "val_accuracy", "accuracy"), (a2, "loss", "val_loss", "loss")):
        ax.plot(epochs, series[tr], "-o", color=LEAF, label="train")
        ax.plot(epochs, series[va], "-s", color="#F9A825", label="validation")
        ax.axvline(n_head + 0.5, color="#B26A00", ls="--", lw=1)
        ax.text(n_head + 0.55, ax.get_ylim()[1], "fine-tune", color="#B26A00", fontsize=9, va="top",
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0))
        ax.set_title(f"Гейт «авокадо / не авокадо»: {title}")
        ax.set_xlabel("эпоха")
        ax.legend(frameon=False, loc="center left")
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "fig_training_gate.png")
    plt.close(fig)


def fig_confusion_ripeness(model_out: Path) -> None:
    metrics = json.loads((model_out / "metrics.json").read_text(encoding="utf-8"))
    test = next(m for m in metrics if m.get("split") == "test")
    cm = np.array(test["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    im = ax.imshow(cm, cmap="Greens", vmin=0, vmax=cm.max() * 1.05)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() * 0.55 else "#1B1F17", fontsize=13)
    ax.set_xticks(range(3), CLASS_NAMES)
    ax.set_yticks(range(3), CLASS_NAMES)
    ax.set_xlabel("предсказание")
    ax.set_ylabel("истинный класс")
    ax.set_title(f"Матрица ошибок, Test n={test['n']}\naccuracy {test['accuracy']:.3f}, macro-F1 {test['macro_f1']:.3f}")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.savefig(FIG / "fig_confusion_ripeness.png")
    plt.close(fig)


def _gate_probs(model_out: Path, data: Path) -> dict:
    """Recompute P(avocado) for the histogram using TFLite (fast, deterministic)."""
    cache = model_out / "gate_scores.npz"
    if cache.exists():
        return dict(np.load(cache))
    import os
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow as tf
    from PIL import Image as PILImage

    from train_gate import imagenette_records

    interp = tf.lite.Interpreter(model_path=str(model_out / "avocado_gate.tflite"), num_threads=4)
    interp.allocate_tensors()
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]

    def score(path):
        img = PILImage.open(path).convert("RGB")
        side = min(img.size)
        img = img.crop(((img.width - side) // 2, (img.height - side) // 2,
                        (img.width - side) // 2 + side, (img.height - side) // 2 + side))
        img = img.resize((160, 160), PILImage.BILINEAR)
        arr = np.asarray(img, dtype=np.float32)[None, ...]
        interp.set_tensor(inp["index"], arr)
        interp.invoke()
        return float(interp.get_tensor(out["index"])[0][0])

    _, _, avocado_test = split_records(collect(data / "fruits-360"))
    av = np.array([score(r["path"]) for r in avocado_test])
    other = sorted(str(p) for p in (data / "fruits-360-other" / "Test").rglob("*.jpg"))
    ot = np.array([score(p) for p in other])
    # same held-out 200 ImageNette val photos as in the gate metrics table
    _, imnet_val = imagenette_records(data / "imagenette2-160")
    im = np.array([score(p) for p in imnet_val[200:]])
    np.savez(cache, avocado=av, other=ot, imagenette=im)
    return {"avocado": av, "other": ot, "imagenette": im}


def fig_gate_scores(model_out: Path, data: Path) -> None:
    probs = _gate_probs(model_out, data)
    gm = json.loads((model_out / "gate_metrics.json").read_text(encoding="utf-8"))
    thr = float(gm[-1]["chosen_threshold"])
    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    bins = np.linspace(0, 1, 51)
    ax.hist(probs["avocado"], bins=bins, color=LEAF, alpha=0.85, label=f"авокадо, Test (n={len(probs['avocado'])})")
    ax.hist(probs["other"], bins=bins, color="#E57373", alpha=0.85, label=f"другие фрукты, Test (n={len(probs['other'])})")
    ax.hist(probs["imagenette"], bins=bins, color="#F9A825", alpha=0.75, label=f"ImageNette val (n={len(probs['imagenette'])})")
    ax.axvline(thr, color="#333", ls="--", lw=1.4)
    ax.text(thr + 0.01, ax.get_ylim()[1] * 0.93, f"порог = {thr:.2f}", fontsize=9)
    ax.set_yscale("log")
    ax.set_xlabel("P(авокадо) — выход гейта")
    ax.set_ylabel("число изображений (лог. шкала)")
    ax.set_title("Гейт «авокадо / не авокадо»: распределение вероятностей на отложенных данных")
    ax.legend(frameon=False, fontsize=9)
    fig.savefig(FIG / "fig_gate_scores.png")
    plt.close(fig)


def fig_robustness(model_out: Path) -> None:
    path = model_out / "final_verification.json"
    if not path.exists():
        return
    v = json.loads(path.read_text(encoding="utf-8"))
    rob = v["robustness"]
    names = list(rob.keys())
    labels = {
        "rotate_15": "поворот +15°", "rotate_-15": "поворот −15°", "blur": "размытие",
        "dark": "темнее (×0.55)", "bright": "светлее (×1.45)", "low_contrast": "контраст ×0.5",
        "jpeg_q20": "JPEG q=20", "low_res_48": "48 px → 224", "grayscale": "ч/б",
        "crop_70": "кроп 70 %",
    }
    end2end = [rob[n]["end_to_end_correct_rate"] for n in names]
    gate_pass = [rob[n]["gate_pass_rate"] for n in names]
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.barh(y - 0.2, end2end, 0.4, color=LEAF, label="итог верный (гейт + стадия)")
    ax.barh(y + 0.2, gate_pass, 0.4, color="#A5D6A7", label="гейт пропустил фото")
    for i, (e, g) in enumerate(zip(end2end, gate_pass)):
        ax.text(e + 0.005, i - 0.2, f"{e:.2f}".replace(".", ","), va="center", fontsize=8)
        ax.text(g + 0.005, i + 0.2, f"{g:.2f}".replace(".", ","), va="center", fontsize=8)
    ax.set_yticks(y, [labels.get(n, n) for n in names])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",")))
    ax.set_xlabel("доля от n = 400 изображений Test")
    ax.set_title("Устойчивость пайплайна к искажениям фото (авокадо, Test)")
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    fig.savefig(FIG / "fig_robustness.png")
    plt.close(fig)


def fig_timing(model_out: Path) -> None:
    path = model_out / "final_verification.json"
    if not path.exists():
        return
    v = json.loads(path.read_text(encoding="utf-8"))
    t = v["timing_pc_ms"]
    items = [
        ("гейт 160×160", t["gate_inference"]["mean_ms"]),
        ("стадия 224×224", t["ripeness_inference"]["mean_ms"]),
        ("пайплайн целиком", t["full_pipeline_avocado_image"]["mean_ms"]),
    ]
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    bars = ax.barh([i[0] for i in items], [i[1] for i in items], color=[LEAF_LIGHT, LEAF, "#F9A825"])
    for b, (_, val) in zip(bars, items):
        ax.text(b.get_width() + 0.3, b.get_y() + b.get_height() / 2, f"{val:.1f} мс", va="center", fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("среднее время, мс (ПК, TFLite, 4 потока)")
    ax.set_title("Время инференса на компьютере разработчика")
    ax.set_xlim(0, max(i[1] for i in items) * 1.3)
    fig.savefig(FIG / "fig_timing.png")
    plt.close(fig)


def fig_pipeline(thr: float = 0.5) -> None:
    fig, ax = plt.subplots(figsize=(11.8, 4.5))
    ax.set_xlim(0, 104)
    ax.set_ylim(0, 42)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#E8F5E9", ec=LEAF, fs=9.2, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.6",
                                    fc=fc, ec=ec, lw=1.4))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", linespacing=1.25)

    def arrow(x1, y1, x2, y2, text=None, tx=None, ty=None, ha="center"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14,
                                     color="#37474F", lw=1.4))
        if text:
            ax.text(tx if tx is not None else (x1 + x2) / 2,
                    ty if ty is not None else (y1 + y2) / 2 + 1.6,
                    text, ha=ha, fontsize=8.5, color="#37474F")

    box(0.5, 25, 13.5, 10, "Фото\n(камера CameraX\nили галерея)", fc="#FFF8E1", ec="#F9A825")
    box(18, 25, 16.5, 10, "BitmapLoader\nEXIF-поворот,\nдаунскейл ≤1600 px", fc="#F1F8E9", fs=8.8)
    box(38.5, 25, 16, 10, "Гейт MobileNetV2\n160×160, TFLite\nP(авокадо)", fc="#E3F2FD", ec="#1565C0")
    box(76.5, 28, 25, 10, f"Ошибка\n«Похоже, это не авокадо»\n(P < {thr:.2f})", fc="#FFEBEE", ec="#C62828", fs=8.8)
    box(58.5, 8, 21.5, 12, "Классификатор стадии\nMobileNetV2 224×224\nunripe / ripe / overripe", fc="#E8F5E9")
    box(84.5, 8, 18, 12, "Экран результата:\nстадия, вероятности,\nсовет", fc="#FFF8E1", ec="#F9A825", fs=8.4)

    arrow(14.7, 30, 17.3, 30)
    arrow(35.2, 30, 37.8, 30)
    arrow(54.7, 31.5, 75.9, 32.3, f"P < {thr:.2f}", tx=65.0, ty=34.6)
    arrow(52.0, 24.6, 62.0, 20.7, f"P ≥ {thr:.2f}", tx=52.8, ty=23.0, ha="right")
    arrow(80.7, 14, 83.9, 14)
    ax.text(52, 3.2, "Всё выполняется офлайн на устройстве: две TFLite-модели в assets, интерпретаторы прогреваются заранее",
            ha="center", fontsize=9.5, color="#37474F")
    ax.set_title("Пайплайн приложения: сначала проверка «это авокадо?», затем стадия зрелости", fontsize=12.5)
    fig.savefig(FIG / "fig_pipeline.png")
    plt.close(fig)


def fig_gate_by_source(model_out: Path, data: Path) -> None:
    probs = _gate_probs(model_out, data)
    gm = json.loads((model_out / "gate_metrics.json").read_text(encoding="utf-8"))
    thr = float(gm[-1]["chosen_threshold"])
    groups = [
        ("авокадо Test", probs["avocado"], True),
        ("другие фрукты Test", probs["other"], False),
        ("ImageNette val", probs["imagenette"], False),
    ]
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    for i, (name, arr, _) in enumerate(groups):
        passed = float((arr >= thr).mean())
        ax.barh(i, passed, color=LEAF if i == 0 else "#E57373")
        ax.text(passed + 0.01, i, f"{passed*100:.1f}%  (n={len(arr)})", va="center", fontsize=9)
    ax.set_yticks(range(len(groups)), [g[0] for g in groups])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.25)
    ax.axvline(thr, color="#888", ls=":")
    ax.set_xlabel(f"доля с P(авокадо) ≥ {thr:.2f}")
    ax.set_title("Доля «принятых» изображений по источникам")
    fig.savefig(FIG / "fig_gate_by_source.png")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=r"C:\TEMP\opencode\data")
    parser.add_argument("--model-out", default=r"C:\TEMP\opencode\model_out")
    args = parser.parse_args()
    data, model_out = Path(args.data), Path(args.model_out)

    fig_examples(data)
    counts = fig_distribution(data)
    print("class counts:", counts)
    fig_training_ripeness(model_out)
    fig_training_gate(model_out)
    fig_confusion_ripeness(model_out)
    fig_gate_scores(model_out, data)
    fig_gate_by_source(model_out, data)
    fig_robustness(model_out)
    fig_timing(model_out)
    gm_path = model_out / "gate_metrics.json"
    thr = float(json.loads(gm_path.read_text(encoding="utf-8"))[-1]["chosen_threshold"]) if gm_path.exists() else 0.5
    fig_pipeline(thr)
    print("figures:", sorted(p.name for p in FIG.glob("*.png")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
