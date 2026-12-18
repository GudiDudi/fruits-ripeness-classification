"""Build the project presentation (PPTX, Russian) from the same JSON metrics and figures.

Run from the repo root:
  python report/build_presentation.py
Writes: report/avocado-ripeness-presentation.pptx
"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image as PILImage
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
ML = ROOT / "ml"
FIG = ROOT / "report" / "figures"
OUT = ROOT / "report" / "avocado-ripeness-presentation.pptx"

REPO = "https://github.com/GudiDudi/fruits-ripeness-classification"
RELEASE = "https://github.com/GudiDudi/fruits-ripeness-classification/releases/tag/v1.2"


def load(name: str):
    return json.loads((ML / name).read_text(encoding="utf-8"))


METRICS = load("metrics.json")
TFLITE_TEST = load("tflite_test_metrics.json")
GATE = load("gate_metrics.json")
GATE_SUM = {g["split"]: g for g in GATE if "split" in g}
GATE_TAIL = GATE[-1]
FINAL = load("final_verification.json")
MACHINE = load("machine_info.json")
THR = float(GATE_TAIL["chosen_threshold"])
g_other = GATE_SUM["avocado test vs Fruits-360 other test"]
g_imnet = GATE_SUM["avocado test vs ImageNette val"]
g_syn = GATE_SUM["avocado test vs synthetic patterns"]
g_all = GATE_SUM["avocado test vs all negatives"]
g_val = GATE_SUM["validation"]
pipe_av = FINAL["pipeline_on_avocado_test"]
pipe_neg = FINAL["pipeline_on_negatives"]
pipe_all = FINAL["pipeline_combined"]
newex = FINAL["new_examples_unseen_composites"]
t = FINAL["timing_pc_ms"]
rob = FINAL["robustness"]

LEAF = RGBColor(0x2F, 0x5D, 0x3A)
LEAF_LIGHT = RGBColor(0xE8, 0xF1, 0xE4)
LEAF_MID = RGBColor(0x9C, 0xCC, 0x65)
CREAM = RGBColor(0xF7, 0xF6, 0xEF)
DARK = RGBColor(0x1B, 0x1F, 0x17)
MUTED = RGBColor(0x5F, 0x66, 0x57)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
AMBER = RGBColor(0xF9, 0xA8, 0x25)
RED = RGBColor(0xB3, 0x26, 0x1E)
FONT = "Segoe UI"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
SW, SH = 13.333, 7.5
BLANK = prs.slide_layouts[6]


def pct(x, d=1):
    return f"{x * 100:.{d}f}%".replace(".", ",")


def num(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


def add_slide(bg=WHITE):
    s = prs.slides.add_slide(BLANK)
    fill = s.background.fill
    fill.solid()
    fill.fore_color.rgb = bg
    return s


def rect(s, x, y, w, h, color, shape=MSO_SHAPE.RECTANGLE, line=None):
    sh = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = color
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line
        sh.line.width = Pt(1.25)
    sh.shadow.inherit = False
    return sh


def tb(s, x, y, w, h, text="", size=18, color=DARK, bold=False, align=PP_ALIGN.LEFT,
       anchor=MSO_ANCHOR.TOP, italic=False):
    box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.03)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = color
    return box


def bullets(s, x, y, w, h, items, size=17, color=DARK, space_after=7, bullet_color=LEAF):
    box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.03)
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        if isinstance(item, tuple):
            head, rest = item
        else:
            head, rest = "", item
        rb = p.add_run()
        rb.text = "●  "
        rb.font.name = FONT
        rb.font.size = Pt(size * 0.62)
        rb.font.color.rgb = bullet_color
        if head:
            rh = p.add_run()
            rh.text = head
            rh.font.name = FONT
            rh.font.size = Pt(size)
            rh.font.bold = True
            rh.font.color.rgb = color
        rr = p.add_run()
        rr.text = rest
        rr.font.name = FONT
        rr.font.size = Pt(size)
        rr.font.color.rgb = color
    return box


def header(s, title, kicker=None):
    rect(s, 0, 0, SW, 0.12, LEAF)
    if kicker:
        tb(s, 0.6, 0.32, 10, 0.35, kicker.upper(), size=11, color=LEAF_MID, bold=True)
        tb(s, 0.6, 0.6, 12.1, 0.7, title, size=28, color=LEAF, bold=True)
    else:
        tb(s, 0.6, 0.42, 12.1, 0.8, title, size=28, color=LEAF, bold=True)
    rect(s, 0.6, 1.32, 1.1, 0.05, AMBER)


def footer(s, n):
    tb(s, 0.6, SH - 0.42, 8.5, 0.3, "Спелость авокадо · Android-приложение 1.2 · GudiDudi/fruits-ripeness-classification",
       size=9, color=MUTED)
    tb(s, SW - 1.3, SH - 0.42, 0.7, 0.3, str(n), size=10, color=MUTED, align=PP_ALIGN.RIGHT)


def picture(s, name, x, y, w, h, caption=None):
    path = FIG / name
    if not path.exists():
        tb(s, x, y, w, h, f"[нет рисунка {name}]", size=12, color=MUTED)
        return
    with PILImage.open(path) as im:
        iw, ih = im.size
    cap_h = 0.32 if caption else 0
    avail_h = h - cap_h
    scale = min(w / iw, avail_h / ih)
    pw, ph = iw * scale, ih * scale
    px = x + (w - pw) / 2
    py = y + (avail_h - ph) / 2
    s.shapes.add_picture(str(path), Inches(px), Inches(py), Inches(pw), Inches(ph))
    if caption:
        tb(s, x, y + avail_h + 0.02, w, cap_h, caption, size=10.5, color=MUTED, align=PP_ALIGN.CENTER)


def table(s, x, y, w, rows, col_w=None, size=12.5, row_h=0.42, header_fill=LEAF, highlight_col0=True):
    nrows, ncols = len(rows), len(rows[0])
    shape = s.shapes.add_table(nrows, ncols, Inches(x), Inches(y), Inches(w), Inches(row_h * nrows))
    tbl = shape.table
    if col_w:
        total = sum(col_w)
        for i, cw in enumerate(col_w):
            tbl.columns[i].width = Emu(int(Inches(w) * cw / total))
    for r in range(nrows):
        tbl.rows[r].height = Inches(row_h)
        for c in range(ncols):
            cell = tbl.cell(r, c)
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            run = p.add_run()
            run.text = str(rows[r][c])
            run.font.name = FONT
            run.font.size = Pt(size)
            if r == 0:
                run.font.bold = True
                run.font.color.rgb = WHITE
                cell.fill.solid()
                cell.fill.fore_color.rgb = header_fill
            else:
                run.font.color.rgb = DARK
                run.font.bold = (c == 0 and highlight_col0)
                cell.fill.solid()
                cell.fill.fore_color.rgb = WHITE if r % 2 else RGBColor(0xF5, 0xF8, 0xF2)
    return tbl


def stat(s, x, y, w, h, value, caption, fill=LEAF_LIGHT, vcolor=LEAF, vsize=30, csize=11.5,
         ccolor=MUTED):
    rect(s, x, y, w, h, fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    tb(s, x + 0.12, y + 0.1, w - 0.24, 0.62, value, size=vsize, color=vcolor, bold=True, align=PP_ALIGN.CENTER)
    tb(s, x + 0.1, y + 0.1 + 0.58, w - 0.2, h - 0.68, caption, size=csize, color=ccolor, align=PP_ALIGN.CENTER)


slide_no = 0


def new(title, kicker=None, bg=WHITE):
    global slide_no
    slide_no += 1
    sl = add_slide(bg)
    if title:
        header(sl, title, kicker)
        footer(sl, slide_no)
    return sl


# ===================================================================  1 title
s = add_slide(CREAM)
rect(s, 0, 0, SW, 0.22, LEAF)
rect(s, 0, SH - 0.45, SW, 0.45, LEAF_LIGHT)
tb(s, 1.0, 1.7, 11.3, 1.3, "Спелость авокадо", size=60, color=LEAF, bold=True, align=PP_ALIGN.CENTER)
tb(s, 1.2, 3.05, 10.9, 1.2,
   "Android-приложение: стадия зрелости по фото, проверка «на фото авокадо?»\nи справочник пищевой ценности",
   size=22, color=MUTED, align=PP_ALIGN.CENTER)
rect(s, 5.2, 4.45, 2.9, 0.06, AMBER)
tb(s, 1.0, 4.8, 11.3, 0.5, "Итоговый отчёт по проекту · версия 1.2 · декабрь 2026", size=17, color=DARK,
   bold=True, align=PP_ALIGN.CENTER)
tb(s, 1.0, 5.45, 11.3, 0.9,
   f"Репозиторий: {REPO}\nРелиз: {RELEASE}",
   size=12.5, color=MUTED, align=PP_ALIGN.CENTER)

slide_no = 1

# ===================================================================  2 problem
s = new("Проблема и актуальность", "зачем это нужно")
bullets(s, 0.6, 1.65, 6.6, 4.6, [
    ("Авокадо дозревает дома. ", "Покупают твёрдым, а спелость зависит от сорта: «зелёные» остаются зелёными, тёмные темнеют задолго до готовности."),
    ("Ошибка стоит дорого. ", "Незрелый плод — безвкусная твёрдая мякоть, передержанный — испорченный продукт."),
    ("Ручная проверка субъективна. ", "Нажатие, плодоножка и аромат требуют опыта, советы из интернета противоречивы."),
    ("Готовые приложения не решают задачу. ", "Определители растений не оценивают стадию плода; визуальные поисковики требуют интернет и не дают вероятностей."),
    ("Наше решение: ", "офлайн-приложение, которое по одному фото называет стадию, показывает уверенность и честно отказывается работать, если в кадре не авокадо."),
], size=15.5)
stat(s, 7.7, 1.75, 2.25, 1.55, "3", "стадии зрелости:\nнезрелое · спелое · перезрелое")
stat(s, 10.15, 1.75, 2.25, 1.55, "0", "запросов в сеть:\nполностью офлайн")
stat(s, 7.7, 3.5, 2.25, 1.55, "2", "лёгкие TFLite-модели\nпо ≈ 4,3 МБ")
stat(s, 10.15, 3.5, 2.25, 1.55, "160", "ккал на 100 г +\n8 полезных фактов")
stat(s, 7.7, 5.25, 4.7, 1.15, "1017 фото в Test", "точность модели зрелости 100 % (Fruits-360, студийные кадры)", fill=LEAF, vcolor=WHITE, vsize=24, csize=11, ccolor=RGBColor(0xD9, 0xE8, 0xDA))

# ===================================================================  3 scope
s = new("Постановка задачи и что нового в 1.2", "версия 1.2")
rect(s, 0.6, 1.65, 5.9, 5.0, RGBColor(0xF5, 0xF8, 0xF2), shape=MSO_SHAPE.ROUNDED_RECTANGLE)
tb(s, 0.9, 1.82, 5.4, 0.5, "Было в версии 1.1", size=19, color=MUTED, bold=True)
bullets(s, 0.9, 2.4, 5.4, 4.0, [
    "Съёмка камерой (CameraX) или выбор из галереи",
    "Модель MobileNetV2 224×224 → unripe / ripe / overripe",
    "Вероятности всех стадий, предупреждение при уверенности < 60 %",
    "Практический совет по стадии",
    "Ошибки загрузки и декодирования — с понятными сообщениями",
    "Слабое место: на любом фото (яблоко, собака) модель всё равно выбирала стадию",
], size=14.5, color=MUTED, bullet_color=MUTED)
rect(s, 6.8, 1.65, 5.9, 5.0, LEAF_LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
tb(s, 7.1, 1.82, 5.4, 0.5, "Добавлено в версии 1.2", size=19, color=LEAF, bold=True)
bullets(s, 7.1, 2.4, 5.4, 4.0, [
    "Гейт «авокадо / не авокадо» (MobileNetV2 160×160) перед стадией",
    "Экран ошибки «Похоже, это не авокадо»: иконка, уверенность и порог, подсказки по съёмке",
    "Карточка «Пищевая ценность»: 160 ккал/100 г, 150–200 г, ≈ 170–220 ккал в плоде",
    "8 полезных фактов о плоде",
    "Футер «Это авокадо: N% · анализ X,XX с»",
    "Финальная проверка: метрики, новые примеры, искажения, время, ошибки ввода",
], size=14.5, color=DARK)

# ===================================================================  4 data
s = new("Данные: авокадо из Fruits-360", "данные")
table(s, 0.6, 1.7, 6.1, [
    ["Стадия", "Train", "Val", "Test"],
    ["unripe (Avocado Green 1)", "597", "105", "231"],
    ["ripe (Avocado 1 + 2)", "779", "138", "309"],
    ["overripe (Avocado Black 1 + 2)", "1224", "216", "477"],
    ["Итого", "2600", "459", "1017"],
], col_w=[3.2, 1, 1, 1], size=13, row_h=0.45)
bullets(s, 0.6, 4.25, 6.1, 2.6, [
    "Fruits-360 (100×100): студийные кадры на белом фоне, 5 классов авокадо → 3 стадии.",
    "Точные дубликаты удалены по sha256; Training поделён 85/15 стратифицированно (seed 42).",
    "Официальный Test (1017) не участвовал в обучении и подборе порога.",
    "Тест — серийная съёмка тех же плодов: метрики оптимистичны, это учтено в ограничениях.",
], size=13.5)
picture(s, "fig_class_distribution.png", 6.95, 1.75, 5.85, 4.6, "Распределение изображений по стадиям и сплитам")

# ===================================================================  5 negatives
s = new("Негативы для гейта: «не авокадо»", "данные")
bullets(s, 0.6, 1.65, 6.2, 5.0, [
    ("Другие классы Fruits-360 — 20 классов (8 266 в Training, 2 753 в Test). ", "яблоки 8 сортов, банан 2, абрикос, свёкла, капуста красная/белая, ежевика, голубика, кактус, стручок фасоли, миндаль, кешью."),
    ("ImageNette2-160 — реальные фото, 10 классов ImageNet. ", "train 2400 → в обучение, val 200 → в валидацию, val 200 → в тест."),
    ("Синтетика — 200 шаблонов. ", "заливки, градиенты, белый шум, размытый шум, прямоугольники (100 train / 100 test)."),
    ("Композиты — 2×1200 в обучение. ", "плод вырезается со студийного фона и вставляется на случайный фон ImageNette (поворот ±25°, масштаб 0,45–0,9, яркость). На тесте — только свежие композиты."),
    ("Зачем композиты? ", "чтобы гейт не выучил «белый фон = авокадо»."),
], size=14, space_after=8)
picture(s, "fig_negatives_examples.png", 6.95, 1.8, 5.85, 4.8, "Другие фрукты Fruits-360 и реальные фото ImageNette")

# ===================================================================  6 pipeline
s = new("Каскад из двух моделей", "архитектура")
picture(s, "fig_pipeline.png", 0.6, 1.55, 12.1, 4.25, None)
bullets(s, 0.6, 5.95, 12.1, 1.1, [
    "Почему не 4-й класс «другое»: смешиваются две задачи, страдает разделение стадий, нельзя отдельно настроить порог отказа и калибровку.",
    "Каскад: гейт P(авокадо) → при P < порога экран ошибки (стадия не вычисляется) → иначе классификатор стадии.",
], size=13.5, space_after=3)

# ===================================================================  7 ripeness
s = new("Модель зрелости: 100 % на Test", "модель 1 · стадия")
bullets(s, 0.6, 1.65, 6.4, 5.1, [
    ("База: ", "MobileNetV2 (ImageNet, заморожена) + GAP + Dropout(0.2) + Dense(3, softmax)."),
    ("Вход: ", "224×224 RGB 0…255, Rescaling(1/255) внутри графа; в приложении — центральный кроп и билинейный ресайз."),
    ("Обучение: ", "8 эпох головы, затем H1 — fine-tune верхних 30 слоёв (lr 1e-5, 4 эпохи)."),
    ("Результат: ", "val accuracy 0,998 → 1,000; Test 1017/1017 = 1,000, macro-F1 = 1,000 (Keras и TFLite)."),
    ("Экспорт: ", "float16 TFLite, 4,34 МБ; совпадение с Keras 100 %."),
], size=14.5, space_after=8)
table(s, 0.6, 5.35, 6.4, [
    ["Проверка", "N", "Accuracy", "Macro-F1"],
    ["Validation, замороженная база", "459", num(next(m for m in METRICS if "frozen" in m["split"])["accuracy"]), num(next(m for m in METRICS if "frozen" in m["split"])["macro_f1"])],
    ["Validation, fine-tune", "459", num(next(m for m in METRICS if "fine-tuned" in m["split"])["accuracy"]), num(next(m for m in METRICS if "fine-tuned" in m["split"])["macro_f1"])],
    ["Test (Keras → TFLite)", "1017", num(TFLITE_TEST["accuracy"]), num(TFLITE_TEST["macro_f1"])],
], col_w=[3.3, 0.8, 1.15, 1.15], size=11.5, row_h=0.36)
picture(s, "fig_confusion_ripeness.png", 7.3, 1.8, 5.5, 4.9, "Матрица ошибок на официальном Test")

# ===================================================================  8 gate
s = new("Гейт «авокадо / не авокадо»", "модель 2 · гейт")
bullets(s, 0.6, 1.65, 6.4, 5.2, [
    ("База: ", "MobileNetV2 160×160 + GAP + Dropout(0.2) + Dense(2, softmax): [P(авокадо), P(другое)]."),
    ("Данные: ", "3800 позитивов (2600 train + 1200 композитов) и 10 726 негативов (другие фрукты Training 7026, композиты 1200, ImageNette 2400, синтетика 100); class_weight ×2,82 (позитивы)."),
    ("Обучение: ", "4 эпохи головы (Adam 1e-3) + 3 эпохи fine-tune верхних 40 слоёв (Adam 1e-5); EarlyStopping, лучшая точка обеих фаз."),
    ("Порог: ", f"максимальный порог при recall авокадо ≥ 0,99 на валидации → t = {num(THR, 2)}."),
    ("Экспорт: ", "float16 TFLite, 4,33 МБ; TFLite vs Keras agreement 100 %."),
], size=14, space_after=8)
picture(s, "fig_training_gate.png", 7.25, 1.85, 5.6, 4.8, "Кривые обучения гейта: голова (эпохи 1–4) и fine-tune (5–7)")

# ===================================================================  9 gate metrics
s = new("Метрики гейта на отложенных данных", "проверка · TFLite float16, t = " + num(THR, 2))
table(s, 0.6, 1.65, 12.1, [
    ["Выборка", "Авок. / прочих", "Recall авокадо", "False accept rate", "Balanced accuracy"],
    ["Validation (стратиф. по 20 классам)", f"{g_val['avocado_images']} / {g_val['other_images']}", pct(g_val["avocado_recall"]), pct(g_val["false_accept_rate"]), num(g_val["balanced_accuracy"])],
    ["Avocado Test vs другие фрукты Test", f"{g_other['avocado_images']} / {g_other['other_images']}", pct(g_other["avocado_recall"]), pct(g_other["false_accept_rate"]), num(g_other["balanced_accuracy"])],
    ["Avocado Test vs ImageNette val", f"{g_imnet['avocado_images']} / {g_imnet['other_images']}", pct(g_imnet["avocado_recall"]), pct(g_imnet["false_accept_rate"]), num(g_imnet["balanced_accuracy"])],
    ["Avocado Test vs синтетика", f"{g_syn['avocado_images']} / {g_syn['other_images']}", pct(g_syn["avocado_recall"]), pct(g_syn["false_accept_rate"]), num(g_syn["balanced_accuracy"])],
    ["Avocado Test vs все негативы", f"{g_all['avocado_images']} / {g_all['other_images']}", pct(g_all["avocado_recall"]), pct(g_all["false_accept_rate"]), num(g_all["balanced_accuracy"])],
], col_w=[3.7, 1.5, 1.6, 1.9, 1.7], size=12.5, row_h=0.42)
picture(s, "fig_gate_scores.png", 0.6, 4.3, 7.3, 2.75, "P(авокадо) по источникам (TFLite): 1017 / 2753 / 200 изображений")
picture(s, "fig_gate_by_source.png", 8.1, 4.3, 4.7, 2.75, "Доля пропущенных гейтом (TFLite)")

# ===================================================================  10 pipeline & new
s = new("Каскад целиком и новые примеры", "проверка")
table(s, 0.6, 1.7, 6.2, [
    ["Показатель", "Значение"],
    ["Avocado Test: гейт пропустил", f"{pipe_av['gate_passed']} / {pipe_av['n']} ({pct(pipe_av['gate_pass_rate'])})"],
    ["Avocado Test: стадия верна", pct(pipe_av["correct_stage_given_passed"])],
    ["Avocado Test: сквозная верная доля", pct(pipe_av["end_to_end_correct_rate"])],
    ["Негативы: отвергнуто", f"{pipe_neg['rejected_as_not_avocado']} / {pipe_neg['n']} ({pct(pipe_neg['rejection_rate'])})"],
    ["Негативы: ложных принятий", str(pipe_neg["false_accepts"])],
    ["Объединённая выборка", f"{pipe_all['correct']} / {pipe_all['n']} = {pct(pipe_all['accuracy'])}"],
], col_w=[3.3, 2.9], size=12.5, row_h=0.44)
tb(s, 7.1, 1.7, 5.6, 0.45, "Новые примеры: свежие композиты", size=18, color=LEAF, bold=True)
tb(s, 7.1, 2.15, 5.6, 0.6, "Вырезанные плоды Test на фонах ImageNette val — фон, которого модель не видела при обучении.",
   size=12.5, color=MUTED)
stat(s, 7.1, 2.9, 2.7, 1.6, pct(newex["avocado_composites"]["gate_pass_rate"]),
     f"авокадо пропущено гейтом\n(n={newex['avocado_composites']['n']}); стадия верна {pct(newex['avocado_composites']['stage_accuracy_given_passed'])}")
stat(s, 10.0, 2.9, 2.7, 1.6, pct(newex["other_fruit_composites"]["rejected_share"]),
     f"других фруктов отвергнуто\n(n={newex['other_fruit_composites']['n']}); среднее P(авокадо) {num(newex['other_fruit_composites']['mean_p_avocado'], 2)}")
bullets(s, 7.1, 4.75, 5.6, 2.0, [
    "Гейт опирается на сам плод, а не на белый фон.",
    "Типичные ложные принятия — тёмные округлые объекты и отдельные фрукты, близкие по цвету/форме.",
    "Ложные отказы — нетипичные ракурсы и фон; цена низкого порога.",
], size=13)
picture(s, "fig_pipeline.png", 0.6, 5.55, 6.2, 1.3, None)

# ===================================================================  11 robustness
s = new("Устойчивость к искажениям фото", "проверка")
rob_names = {
    "rotate_15": "поворот +15°", "rotate_-15": "поворот −15°", "blur": "размытие (Gaussian 2,5)",
    "dark": "темнее (×0,55)", "bright": "светлее (×1,45)", "low_contrast": "контраст ×0,5",
    "jpeg_q20": "JPEG q=20", "low_res_48": "низкое разрешение 48×48", "grayscale": "чёрно-белое",
    "crop_70": "кроп 70 %",
}
worst = min(rob.items(), key=lambda kv: kv[1]["end_to_end_correct_rate"])
best = max(rob.items(), key=lambda kv: kv[1]["end_to_end_correct_rate"])
picture(s, "fig_robustness.png", 0.6, 1.6, 8.3, 4.9, "400 фото авокадо Test под 10 видами искажений; тёмно-зелёный — сквозная верная доля, светло-зелёный — гейт пропустил")
bullets(s, 9.15, 1.75, 3.6, 4.7, [
    ("Лучше всего: ", f"{rob_names.get(best[0], best[0])} — верных {pct(best[1]['end_to_end_correct_rate'])}."),
    ("Хуже всего: ", f"{rob_names.get(worst[0], worst[0])} — {pct(worst[1]['end_to_end_correct_rate'])} верных (гейт пропустил {pct(worst[1]['gate_pass_rate'])})."),
    ("Сильнее всего мешают: ", "низкое разрешение и размытие — страдает модель стадии; умеренно — кроп 70 % и низкий контраст."),
    ("JPEG q=20 и ч/б почти не влияют: ", f"{pct(rob['jpeg_q20']['end_to_end_correct_rate'])} и {pct(rob['grayscale']['end_to_end_correct_rate'])} верных."),
], size=13, space_after=10)

# ===================================================================  12 timing
s = new("Время обработки и оборудование", "проверка")
picture(s, "fig_timing.png", 0.6, 1.65, 6.4, 3.95, "Среднее время на ПК: TFLite, 4 потока, XNNPACK")
table(s, 0.6, 5.62, 6.4, [
    ["Замер", "Среднее", "Медиана", "P95"],
    ["Гейт 160×160", f"{num(t['gate_inference']['mean_ms'], 1)} мс", f"{num(t['gate_inference']['median_ms'], 1)} мс", f"{num(t['gate_inference']['p95_ms'], 1)} мс"],
    ["Стадия 224×224", f"{num(t['ripeness_inference']['mean_ms'], 1)} мс", f"{num(t['ripeness_inference']['median_ms'], 1)} мс", f"{num(t['ripeness_inference']['p95_ms'], 1)} мс"],
    ["Каскад целиком", f"{num(t['full_pipeline_avocado_image']['mean_ms'], 1)} мс", f"{num(t['full_pipeline_avocado_image']['median_ms'], 1)} мс", f"{num(t['full_pipeline_avocado_image']['p95_ms'], 1)} мс"],
], col_w=[1.7, 1.1, 1.1, 1.1], size=11, row_h=0.32)
table(s, 7.35, 1.75, 5.5, [
    ["Компьютер разработчика", "Значение"],
    ["CPU", MACHINE["cpu"]],
    ["RAM", f"{MACHINE['ram_gb']} ГБ"],
    ["GPU", "NVIDIA GeForce GTX 1050 (обучение шло на CPU)"],
    ["ОС", MACHINE["os"]],
    ["Python / TF", "3.14 / 2.22 (CPU)"],
], col_w=[1.7, 3.8], size=11.5, row_h=0.5)
rect(s, 7.35, 5.0, 5.5, 1.9, RGBColor(0xFF, 0xF3, 0xD6), shape=MSO_SHAPE.ROUNDED_RECTANGLE)
tb(s, 7.55, 5.1, 5.1, 0.4, "Честная оговорка", size=15, color=RGBColor(0xB2, 0x6A, 0x00), bold=True)
tb(s, 7.55, 5.5, 5.1, 1.3,
   "Это замеры на ПК (Python-интерпретатор TFLite с теми же опциями), а не на телефоне. Устройство и аппаратный эмулятор в среде недоступны (Hyper-V/WHPX отключены, VT-x нет). В приложении время измеряется и показывается пользователю.",
   size=11.5, color=RGBColor(0x6B, 0x4F, 0x16))

# ===================================================================  13 UI main/result
s = new("Интерфейс приложения 1.2", "приложение · макеты по вёрстке Compose")
picture(s, "fig_ui_home_result.png", 0.6, 1.5, 12.1, 5.45,
        "Макеты (не скриншоты с устройства): главный экран с пищевой ценностью и фактами; результаты «Спелое» и «Перезрелое»")

# ===================================================================  14 UI not-avocado
s = new("Когда на фото не авокадо", "приложение · экран ошибки")
picture(s, "fig_ui_not_avocado.png", 0.6, 1.5, 12.1, 5.45,
        "Макеты: «Похоже, это не авокадо» для яблока и собаки (ImageNette); для сравнения — корректный результат")

# ===================================================================  15 H4 lesson
s = new("Эксперимент: цена неполных негативов", "гипотеза H4")
rect(s, 0.6, 1.65, 5.9, 4.95, RGBColor(0xFF, 0xEB, 0xEE), shape=MSO_SHAPE.ROUNDED_RECTANGLE)
tb(s, 0.9, 1.8, 5.4, 0.5, "Первая версия гейта", size=19, color=RED, bold=True)
bullets(s, 0.9, 2.4, 5.4, 3.9, [
    "Список файлов брался через GitHub Tree API — он отдаёт усечённое дерево (первые ~78 тыс. файлов).",
    "В Training оказались только 7 из 20 классов других фруктов (3225 файлов); банан, голубика, миндаль, свёкла были только в Test.",
    "Валидация брала первые 200 файлов — фактически один класс.",
    "Итог: FPR 17,5 % на других фруктах Test; миндаль 0,90, бананы 0,70–0,90, голубика 0,82.",
], size=13.5, space_after=8, bullet_color=RED)
rect(s, 6.8, 1.65, 5.9, 4.95, LEAF_LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
tb(s, 7.1, 1.8, 5.4, 0.5, "После исправления", size=19, color=LEAF, bold=True)
bullets(s, 7.1, 2.4, 5.4, 3.9, [
    "download_negatives.py скачивает архив ветки и извлекает все 20 классов: 8 266 Training + 2 753 Test.",
    "В обучение идут все Training-негативы (×2,4 к прежнему) и 2400 фото ImageNette; class_weight ×2,82 (позитивы).",
    "Валидация — стратифицированная по всем классам; fine-tune верхних 40 слоёв.",
    f"Итог: FPR {pct(g_other['false_accept_rate'])} на других фруктах Test, recall авокадо {pct(g_other['avocado_recall'])}, порог {num(THR, 2)}.",
], size=13.5, space_after=8, bullet_color=LEAF)
tb(s, 0.6, 6.72, 12.1, 0.45, "Вывод: честная валидация и полнота негативов важнее лишней эпохи обучения.", size=15, color=LEAF, bold=True, align=PP_ALIGN.CENTER)

# ===================================================================  16 limitations
s = new("Ограничения", "честно о слабых местах")
bullets(s, 0.6, 1.65, 6.0, 5.2, [
    ("Домен: ", "обучение и оценка — студийные фото Fruits-360 (белый фон, один плод). Реальных бытовых фото авокадо в данных нет; 100 % на Test оптимистичны."),
    ("Среда: ", "нет устройства и аппаратного эмулятора (Hyper-V/WHPX отключены, VT-x недоступен) → макеты вместо скриншотов, замеры времени на ПК."),
    ("Порог: ", f"t = {num(THR, 2)} выбран под recall ≥ 0,99; при приоритете меньше ложных принятий его надо поднять."),
    ("Нет локализации плода: ", "используется центральный кроп; мелкий плод на пёстром фоне может не распознаваться."),
], size=14, space_after=10)
bullets(s, 6.85, 1.65, 5.85, 5.2, [
    ("Остаточные ошибки гейта: ", f"{pct(g_other['false_accept_rate'])} на других фруктах, {pct(g_imnet['false_accept_rate'])} на ImageNette; ошибочно принятое фото получит одну из стадий."),
    ("Искажения: ", "низкое разрешение (50,0 % верных), размытие (62,3 %), кроп 70 % (85,2 %) и низкий контраст (92,8 %); ч/б и JPEG q20 почти не влияют."),
    ("Справочник статичен: ", "160 ккал/100 г, 150–200 г, ≈ 170–220 ккал — средние значения USDA, без учёта сорта и размера."),
    ("Дистрибуция: ", "debug-подпись, нет Google Play, только ARM (armeabi-v7a, arm64-v8a), float16 без int8."),
], size=14, space_after=10)

# ===================================================================  17 conclusions
s = new("Выводы и направления развития", "итоги")
rect(s, 0.6, 1.65, 6.1, 5.0, LEAF_LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
tb(s, 0.9, 1.8, 5.6, 0.5, "Выводы", size=20, color=LEAF, bold=True)
bullets(s, 0.9, 2.4, 5.6, 4.1, [
    "Приложение 1.2: гейт + стадия, экран ошибки, пищевая ценность и факты, футер с уверенностью и временем; APK, README, релиз.",
    f"Стадия: Test 1017/1017 = 1,000, macro-F1 1,000 (Keras и TFLite).",
    f"Гейт (t = {num(THR, 2)}): recall {pct(g_other['avocado_recall'])}, FPR {pct(g_other['false_accept_rate'])} (фрукты Test), {pct(g_imnet['false_accept_rate'])} (ImageNette), {pct(g_syn['false_accept_rate'])} (синтетика).",
    f"Каскад: {pct(pipe_all['accuracy'])} верных на {pipe_all['n']} изображениях; новые композиты: {pct(newex['avocado_composites']['gate_pass_rate'])} авокадо пропущено, {pct(newex['other_fruit_composites']['rejected_share'])} других фруктов отвергнуто.",
    f"Время на ПК: гейт ≈ {num(t['gate_inference']['mean_ms'], 0)} мс, стадия ≈ {num(t['ripeness_inference']['mean_ms'], 0)} мс, каскад ≈ {num(t['full_pipeline_avocado_image']['mean_ms'], 0)} мс.",
], size=12.8, space_after=7)
rect(s, 7.0, 1.65, 5.7, 5.0, RGBColor(0xF5, 0xF8, 0xF2), shape=MSO_SHAPE.ROUNDED_RECTANGLE)
tb(s, 7.3, 1.8, 5.2, 0.5, "Куда двигаться дальше", size=20, color=MUTED, bold=True)
bullets(s, 7.3, 2.4, 5.2, 4.1, [
    "Собрать бытовые фото авокадо и честно измерить точность на них.",
    "Детектор/сегментация плода вместо центрального кропа.",
    "int8-квантизация и бенчмарки на реальных смартфонах.",
    "Калибровка вероятностей гейта и выбор порога под стоимость ошибок.",
    "Другие фрукты, несколько ракурсов, подсказки в реальном времени.",
    "Публикация в RuStore/Google Play с собственным ключом.",
], size=13.5, space_after=8, bullet_color=MUTED)

# ===================================================================  18 links
s = add_slide(LEAF)
tb(s, 0.8, 1.5, 11.7, 1.0, "Спасибо за внимание!", size=48, color=WHITE, bold=True, align=PP_ALIGN.CENTER)
rect(s, 5.5, 2.75, 2.3, 0.06, AMBER)
tb(s, 0.8, 3.15, 11.7, 0.6, "Репозиторий и материалы", size=24, color=LEAF_MID, bold=True, align=PP_ALIGN.CENTER)
tb(s, 0.8, 3.95, 11.7, 1.1, f"{REPO}\n{RELEASE}", size=19, color=WHITE, align=PP_ALIGN.CENTER)
tb(s, 0.8, 5.35, 11.7, 1.2,
   "В релизе: avocado-ripeness-1.2.apk (и debug) · отчёт PDF · презентация PPTX · DEMO.md · INSTALL.txt\n"
   "В репозитории: android/ (приложение, ml/ — обучение и проверка, report/ — отчёт и презентация)",
   size=14, color=LEAF_LIGHT, align=PP_ALIGN.CENTER)
tb(s, 0.8, 6.75, 11.7, 0.4,
   "Fruits-360 · ImageNette2-160 · MobileNetV2 (Sandler et al., 2018) · TensorFlow Lite · CameraX · USDA FoodData Central",
   size=11, color=LEAF_LIGHT, align=PP_ALIGN.CENTER)

prs.save(str(OUT))
print("presentation:", OUT, OUT.stat().st_size, "bytes,", len(prs.slides.__iter__.__self__._sldIdLst), "slides")
