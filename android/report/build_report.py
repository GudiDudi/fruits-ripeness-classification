"""Build the final PDF report (Russian) from the JSON metrics and figures.

Run from the repo root:
  python report/build_report.py
Reads:  ml/metrics.json, ml/tflite_test_metrics.json, ml/gate_metrics.json,
        ml/history_gate.json, ml/history_head.json, ml/final_verification.json,
        ml/machine_info.json, report/figures/*.png
Writes: report/avocado-ripeness-report.pdf
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate, Frame, Image, KeepTogether, NextPageTemplate, PageBreak,
    PageTemplate, Paragraph, Spacer, Table, TableStyle,
)

ROOT = Path(__file__).resolve().parent.parent
ML = ROOT / "ml"
FIG = ROOT / "report" / "figures"
OUT = ROOT / "report" / "avocado-ripeness-report.pdf"

REPO = "https://github.com/GudiDudi/fruits-ripeness-classification"
RELEASE = "https://github.com/GudiDudi/fruits-ripeness-classification/releases/tag/v1.2"

FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("DejaVu", str(FONT_DIR / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(FONT_DIR / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Oblique", str(FONT_DIR / "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFont(TTFont("DejaVuMono", str(FONT_DIR / "DejaVuSansMono.ttf")))
pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold",
                              italic="DejaVu-Oblique", boldItalic="DejaVu-Bold")

LEAF = colors.HexColor("#2F5D3A")
LEAF_LIGHT = colors.HexColor("#E8F1E4")
CREAM = colors.HexColor("#F7F6EF")
GRID = colors.HexColor("#C9D3C4")
MUTED = colors.HexColor("#5F6657")
WARN = colors.HexColor("#B26A00")
ERR = colors.HexColor("#B3261E")


def load(name: str):
    return json.loads((ML / name).read_text(encoding="utf-8"))


METRICS = load("metrics.json")
TFLITE_TEST = load("tflite_test_metrics.json")
GATE = load("gate_metrics.json")
GATE_SUM = {g["split"]: g for g in GATE if "split" in g}
GATE_TAIL = GATE[-1]
HIST_GATE = load("history_gate.json")
HIST_HEAD = load("history_head.json")
FINAL = load("final_verification.json")
MACHINE = load("machine_info.json")

TEST_RIPENESS = next(m for m in METRICS if m["split"] == "test")
VAL_FROZEN = next(m for m in METRICS if "frozen" in m["split"])
VAL_FT = next(m for m in METRICS if "fine-tuned" in m["split"])
THR = float(GATE_TAIL["chosen_threshold"])

ss = getSampleStyleSheet()


def st(name, **kw):
    base = kw.pop("parent", ss["Normal"])
    kw.setdefault("fontName", "DejaVu")
    return ParagraphStyle(name, parent=base, **kw)


S_TITLE = st("Title", fontName="DejaVu-Bold", fontSize=26, leading=32, alignment=TA_CENTER,
             textColor=LEAF, spaceAfter=10)
S_SUBTITLE = st("Subtitle", fontSize=13.5, leading=19, alignment=TA_CENTER, textColor=MUTED)
S_H1 = st("H1", fontName="DejaVu-Bold", fontSize=17, leading=22, textColor=LEAF,
          spaceBefore=16, spaceAfter=8)
S_H2 = st("H2", fontName="DejaVu-Bold", fontSize=12.5, leading=16, textColor=colors.HexColor("#1B1F17"),
          spaceBefore=10, spaceAfter=5)
S_BODY = st("Body", fontSize=10, leading=14.2, alignment=TA_JUSTIFY, spaceAfter=5)
S_SMALL = st("Small", fontSize=8.3, leading=11.4, textColor=MUTED, spaceAfter=3)
S_BULLET = st("Bullet", fontSize=10, leading=14, leftIndent=14, bulletIndent=3, spaceAfter=3,
              alignment=TA_JUSTIFY)
S_BULLET_LEFT = st("BulletLeft", parent=S_BULLET, alignment=TA_LEFT)
S_CAP = st("Cap", fontSize=8.5, leading=11, alignment=TA_CENTER, textColor=MUTED, spaceAfter=8)
S_CELL = st("Cell", fontSize=8.5, leading=11.2)
S_CELL_B = st("CellB", fontName="DejaVu-Bold", fontSize=8.5, leading=11.2)
S_TH = st("TH", fontName="DejaVu-Bold", fontSize=8.5, leading=11.2, textColor=colors.white)
S_CODE = st("Code", fontName="DejaVuMono", fontSize=8.2, leading=11.5, backColor=colors.HexColor("#F2F3ED"),
            borderPadding=4, spaceBefore=2, spaceAfter=6)

story: list = []


def P(text: str, style=S_BODY):
    if style is S_CODE:
        text = text.replace("\n", "<br/>")
    story.append(Paragraph(text, style))


def bullets(items: list[str], style=S_BULLET):
    for it in items:
        story.append(Paragraph(it, style, bulletText="•"))


def H1(text: str):
    story.append(Paragraph(text, S_H1))


def H2(text: str):
    story.append(Paragraph(text, S_H2))


def SP(h=4):
    story.append(Spacer(1, h))


def fig(name: str, caption: str, width_cm: float = 16.5):
    path = FIG / name
    if not path.exists():
        story.append(Paragraph(f"[нет рисунка {name}]", S_SMALL))
        return
    from PIL import Image as PILImage

    with PILImage.open(path) as im:
        w, h = im.size
    width = width_cm * cm
    height = width * h / w
    max_h = 20.5 * cm
    if height > max_h:
        height = max_h
        width = height * w / h
    story.append(KeepTogether([
        Image(str(path), width=width, height=height),
        Paragraph(caption, S_CAP),
    ]))


def table(rows: list[list[str]], col_widths: list[float] | None = None, header: bool = True,
          align: str = "LEFT", font_size: float | None = None, highlight=None):
    data = []
    for r, row in enumerate(rows):
        cells = []
        for c, cell in enumerate(row):
            if header and r == 0:
                style = S_TH
            elif isinstance(cell, str) and cell.startswith("**") and cell.endswith("**"):
                style = S_CELL_B
                cell = cell[2:-2]
            else:
                style = S_CELL
            if font_size:
                style = ParagraphStyle(style.name + "_f", parent=style, fontSize=font_size,
                                       leading=font_size * 1.32)
            if align == "CENTER" and not (header and r == 0):
                style = ParagraphStyle(style.name + "_c", parent=style, alignment=TA_CENTER)
            cells.append(Paragraph(str(cell), style))
        data.append(cells)
    tbl = Table(data, colWidths=[w * cm for w in col_widths] if col_widths else None, repeatRows=1 if header else 0)
    cmds = [
        ("BACKGROUND", (0, 0), (-1, 0 if header else -1), LEAF),
        ("ROWBACKGROUNDS", (0, 1 if header else 0), (-1, -1), [colors.white, colors.HexColor("#F5F8F2")]),
        ("GRID", (0, 0), (-1, -1), 0.4, GRID),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]
    if highlight:
        for (r, c, color) in highlight:
            cmds.append(("TEXTCOLOR", (c, r + 1), (c, r + 1), color))
    tbl.setStyle(TableStyle(cmds))
    story.append(tbl)
    SP(6)


def pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f}%".replace(".", ",")


def num(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


# =====================================================================   pages
def on_cover(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(colors.HexColor("#F1F6E7"))
    canvas.rect(0, 0, A4[0], A4[1], fill=1, stroke=0)
    canvas.setFillColor(LEAF)
    canvas.rect(0, A4[1] - 1.6 * cm, A4[0], 1.6 * cm, fill=1, stroke=0)
    canvas.setFillColor(LEAF_LIGHT)
    canvas.rect(0, 0, A4[0], 1.0 * cm, fill=1, stroke=0)
    canvas.restoreState()


def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("DejaVu", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(2.0 * cm, A4[1] - 1.15 * cm, "Спелость авокадо · итоговый отчёт · версия 1.2")
    canvas.drawRightString(A4[0] - 2.0 * cm, A4[1] - 1.15 * cm, "GudiDudi/fruits-ripeness-classification")
    canvas.setStrokeColor(GRID)
    canvas.setLineWidth(0.5)
    canvas.line(2.0 * cm, A4[1] - 1.3 * cm, A4[0] - 2.0 * cm, A4[1] - 1.3 * cm)
    canvas.drawCentredString(A4[0] / 2, 1.15 * cm, f"— {doc.page} —")
    canvas.restoreState()


doc = BaseDocTemplate(str(OUT), pagesize=A4, leftMargin=2.0 * cm, rightMargin=2.0 * cm,
                      topMargin=1.9 * cm, bottomMargin=1.7 * cm,
                      title="Спелость авокадо — итоговый отчёт (v1.2)",
                      author="Проект «Спелость авокадо»")
frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="normal")
cover_frame = Frame(2.2 * cm, 2.2 * cm, A4[0] - 4.4 * cm, A4[1] - 4.6 * cm, id="cover")
doc.addPageTemplates([
    PageTemplate(id="cover", frames=[cover_frame], onPage=on_cover),
    PageTemplate(id="normal", frames=[frame], onPage=on_page),
])

# =====================================================================  cover
story.append(Spacer(1, 4.2 * cm))
P("Спелость авокадо", S_TITLE)
P("Мобильное Android-приложение для определения стадии зрелости по фотографии<br/>"
  "и проверки, что на фото именно авокадо", S_SUBTITLE)
SP(26)
P("ИТОГОВЫЙ ОТЧЁТ ПО ПРОЕКТУ", st("t", fontName="DejaVu-Bold", fontSize=12, leading=16,
                                   alignment=TA_CENTER, textColor=MUTED))
P("Версия приложения 1.2 · декабрь 2026", st("t2", fontSize=11, leading=16, alignment=TA_CENTER,
                                              textColor=MUTED))
SP(40)
table([
    ["Репозиторий", f"{REPO}"],
    ["Релиз v1.2", f"{RELEASE}"],
    ["Артефакты", "avocado-ripeness-1.2.apk · отчёт PDF · презентация PPTX · макеты экранов"],
    ["Развитие проекта", "НИР GudiDudi/fruits-ripeness-classification, этап 05 «Локальное приложение»"],
], col_widths=[4.0, 11.0], header=False, font_size=9)
SP(30)
P("Отчёт подготовлен по результатам обучения моделей, сборки приложения и финальной проверки. "
  "В среде выполнения не было физического устройства и аппаратного эмулятора Android, поэтому "
  "изображения экранов — макеты, отрисованные по фактической вёрстке Compose, а замеры времени "
  "выполнены на компьютере разработчика через TFLite-интерпретатор с теми же опциями, что и в приложении.",
  st("note", fontSize=8.8, leading=12.5, alignment=TA_CENTER, textColor=MUTED))

story.append(NextPageTemplate("normal"))
story.append(PageBreak())

# =====================================================================  1
H1("1. Постановка задачи")
P("Авокадо — плод, который покупают твёрдым и дозревает он уже после покупки. По внешнему виду "
  "понять стадию сложно: сорта различаются цветом кожуры, а один и тот же плод за несколько дней "
  "проходит путь от «светло-зелёного и каменного» до «тёмного и мягкого». Ошибка оборачивается "
  "испорченным блюдом или выброшенными деньгами. Цель проекта — карманный офлайн-инструмент, "
  "который по одной фотографии подсказывает стадию зрелости и честно отказывается работать, "
  "если в кадре не авокадо.")
H2("Цель")
P("Развить Android-приложение «Спелость авокадо» версии 1.1 до версии 1.2: добавить проверку "
  "«на фото авокадо?» с понятной ошибкой для остальных изображений, справочный блок пищевой "
  "ценности и полезных фактов, а также провести финальную проверку проекта и подготовить "
  "отчётность и материалы демонстрации.")
H2("Задачи итерации")
bullets([
    "<b>Гейт «авокадо / не авокадо».</b> Отдельная бинарная модель, которая первой смотрит на фото "
    "и при уверенности ниже порога показывает экран ошибки вместо стадии зрелости.",
    "<b>Негативы для гейта.</b> Собрать корпус «не-авокадо»: другие фрукты и овощи Fruits-360, "
    "реальные фотографии ImageNette2-160, синтетические шаблоны (заливки, градиенты, шум, блюр) "
    "и композиты — вырезанный со студийного фона плод, вставленный на случайный реальный фон.",
    "<b>Пищевая ценность.</b> Карточка «Пищевая ценность» на главном экране: калорийность на 100 г, "
    "средний вес плода, калорийность одного плода и список полезных фактов.",
    "<b>Финальная проверка.</b> Метрики обеих моделей и каскада на отложенных данных, проверка на "
    "новых примерах (незнакомые композиты, искажённые фото), замер времени обработки и "
    "характеристики компьютера, сценарии некорректного ввода, ограничения, запуск по инструкции.",
    "<b>Отчётность.</b> Отчёт PDF, презентация, ссылка на открытый репозиторий, материалы "
    "демонстрации, обновление README и релиз v1.2.",
])
H2("Функциональные требования к приложению 1.2")
table([
    ["Код", "Требование", "Как реализовано"],
    ["F1", "Съёмка авокадо камерой или выбор фото из галереи", "CameraX 1.4.1 (CameraScreen), Android Photo Picker (галерея)"],
    ["F2", "Полностью офлайн-анализ на устройстве", "Две TFLite-модели в assets, интерпретаторы TensorFlow Lite 2.16.1"],
    ["F3", "Определение стадии: незрелое, спелое, перезрелое", "Модель зрелости MobileNetV2 224×224, softmax по 3 классам"],
    ["F4", "Показ вероятностей всех стадий и предупреждение при низкой уверенности", "ResultScreen: полосы вероятностей, предупреждение при уверенности &lt; 60 %"],
    ["F5", "Если на фото не авокадо — ошибка с объяснением, стадия не показывается", "Гейт MobileNetV2 160×160; P(авокадо) &lt; порога → экран NotAvocadoContent"],
    ["F6", "Справочный блок: калорийность на 100 г, средний вес, полезные факты", "Главный экран, объект Nutrition: 160 ккал/100 г, 150–200 г, ≈ 170–220 ккал в плоде, 8 фактов"],
    ["F7", "Практический совет по выбранной стадии", "Блок «Что делать» на экране результата"],
    ["F8", "Понятные сообщения об ошибках ввода", "BitmapLoader и AnalysisState.Failure: не изображение, пустой или обрезанный файл и т. п."],
    ["F9", "Время анализа и уверенность гейта в интерфейсе", f"Футер «Это авокадо: N% · анализ X,XX с»; на экране ошибки — «Уверенность… (порог {round(THR * 100)} %)»"],
], col_widths=[1.1, 5.6, 8.8])
H2("Нефункциональные требования")
bullets([
    "Приватность: фотография не покидает устройство, сетевых запросов нет.",
    "Совместимость: Android 8.0 (API 26) и новее, ABI armeabi-v7a и arm64-v8a.",
    "Малый вес: каждая модель ≈ 4,3 МБ (float16), APK 1.2 — около 26,3 МБ.",
    "Отзывчивость: анализ в фоновой корутине, интерпретаторы прогреваются заранее при старте.",
    "Русскоязычный интерфейс, воспроизводимые скрипты обучения и проверки в репозитории.",
])

# =====================================================================  2
H1("2. Актуальность")
P("Авокадо прочно вошло в повседневный рацион: оно богато полезными мононенасыщенными жирами, "
  "клетчаткой и калием и всё чаще встречается на полках обычных магазинов. При этом плод "
  "продаётся незрелым и дозревает дома, а разные сорта выглядят по-разному: «зелёные» сорта "
  "остаются зелёными даже спелыми, а тёмные темнеют задолго до готовности. Покупатель оказывается "
  "перед выбором: резать сейчас и получить безвкусную твёрдую мякоть, ждать «до потемнения» и "
  "передержать, или каждый день мять плод пальцами.")
P("Существующие способы проверки — нажатие, плодоножка, аромат — требуют опыта, а советы из "
  "интернета противоречивы. Готовые приложения-определители растений ориентированы на вид растения "
  "и не оценивают стадию зрелости плода; универсальные визуальные поисковики требуют подключения к "
  "интернету и не дают вероятностной оценки. Лёгкое офлайн-приложение, которое по одному снимку "
  "называет стадию зрелости, показывает уверенность и при этом не пытается «назначить» стадию "
  "яблоку или собаке, закрывает реальную бытовую потребность и одновременно демонстрирует полный "
  "цикл разработки ML-продукта: данные → модель → мобильный клиент → проверка.")
P("Проект продолжает НИР по классификации зрелости фруктов (репозиторий "
  "<font color='#2F5D3A'>GudiDudi/fruits-ripeness-classification</font>) и переводит её результат "
  "из исследовательского ноутбука в устанавливаемое приложение. Версия 1.2 закрывает главный "
  "практический недостаток версии 1.1: раньше на любой фотографии модель честно выбирала одну из "
  "трёх стадий, даже если это был не авокадо.")

# =====================================================================  3
H1("3. Анализ предметной области и существующих решений")
H2("3.1. Стадии зрелости авокадо")
P("В исходном наборе Fruits-360 плоды авокадо разложены по пяти классам съёмки. Для задачи "
  "достаточно трёх стадий, поэтому классы объединены попарно там, где они описывают одно состояние:")
table([
    ["Стадия (класс модели)", "Классы Fruits-360", "Внешний признак", "Фото в Test, шт."],
    ["unripe (незрелое)", "Avocado Green 1", "светло-зелёная кожура, твёрдый плод", "231"],
    ["ripe (спелое)", "Avocado 1, Avocado 2", "тёмно-зелёная кожура, мякоть слегка пружинит", "309 (143 + 166)"],
    ["overripe (перезрелое)", "Avocado Black 1, Avocado Black 2", "почти чёрная кожура, мягкая мякоть", "477 (231 + 246)"],
], col_widths=[3.0, 3.4, 6.3, 2.8])
P("Порядок классов <font name='DejaVuMono' size='8.5'>unripe, ripe, overripe</font> закреплён в "
  "<font name='DejaVuMono' size='8.5'>labels.txt</font> и совпадает с порядком выходов модели.")
H2("3.2. Обзор существующих решений")
table([
    ["Решение", "Что делает", "Ограничения для нашей задачи"],
    ["Google Lens, Яндекс Картинки, поиск по фото", "Распознаёт объект, находит похожие товары и статьи", "Нужен интернет; не оценивает стадию зрелости и не даёт вероятностей"],
    ["PictureThis, PlantNet и определители растений", "Определяют вид растения по фото", "Не предназначены для оценки зрелости плода"],
    ["Приложения-сканеры фруктов (Fruit Scanner и аналоги)", "Обычно один фрукт, платная подписка, облачный анализ", "Зависимость от сервера, реклама, закрытая модель, нет отказа «не тот фрукт»"],
    ["Ручная проверка (нажатие, плодоножка, аромат)", "Работает без техники", "Субъективно, требует опыта, загрязняет плод"],
    ["Наше приложение 1.2", "Офлайн: гейт «авокадо / не авокадо» → стадия зрелости, вероятности, советы, пищевая ценность", "Обучено на студийных фото Fruits-360; на бытовых снимках возможны ошибки (см. раздел 9.6)"],
], col_widths=[4.2, 5.4, 6.0])
P("Вывод: для карманного сценария нужна компактная модель, работающая на самом телефоне без "
  "интернета. Из семейства лёгких сетей выбрана MobileNetV2 (1,3–2,2 млн параметров при входе "
  "224×224 и 160×160), обученная на ImageNet и хорошо переносящаяся на новые домены после "
  "дообучения головы. Инференс — через TensorFlow Lite с float16-квантованием.")

# =====================================================================  4
H1("4. Данные и их исследование")
H2("4.1. Датасет авокадо (Fruits-360)")
P("Fruits-360 — набор студийных фотографий фруктов и овощей на белом фоне, снятых с разных ракурсов "
  "и при разном освещении. Использовалась 100×100-версия зеркала проекта. Для авокадо доступны "
  "5 классов (4077 файлов). Точные дубликаты удалены по sha256 (один файл), официальный Training "
  "поделён на train/validation 85/15 стратифицированно (random_state=42), официальный Test не "
  "использовался ни при обучении, ни при подборе порога:")
table([
    ["Стадия", "Train", "Validation", "Test", "Всего"],
    ["unripe (Avocado Green 1)", "597", "105", "231", "933"],
    ["ripe (Avocado 1 + Avocado 2)", "779", "138", "309", "1226"],
    ["overripe (Avocado Black 1 + Avocado Black 2)", "1224", "216", "477", "1917"],
    ["**Итого**", "**2600**", "**459**", "**1017**", "**4076**"],
], col_widths=[6.4, 2.2, 2.2, 2.2, 2.2], align="CENTER")
fig("fig_dataset_examples.png", "Рис. 1. Примеры классов авокадо Fruits-360: студийный белый фон, один плод в кадре.",
    width_cm=9.2)
H2("4.2. Негативы для гейта «не авокадо»")
P("Чтобы гейт отличал авокадо от всего остального, нужны разнообразные отрицательные примеры. "
  "Одних лишь студийных фото других плодов недостаточно: гейт быстро выучил бы признак «белый фон = "
  "авокадо» и путал бы авокадо на реальном фоне. Поэтому корпус негативов собран из четырёх "
  "источников:")
table([
    ["Источник", "Содержимое", "Как используется", "Кол-во"],
    ["Другие классы Fruits-360 (20 классов)", "яблоки (8 сортов), банан (2), абрикос, свёкла, капуста красная и белая, ежевика, голубика, кактус, стручок фасоли, миндаль, кешью", "Training 8 266 → train 7 026 и стратифицированная validation 1 240; официальный Test 2 753 → только оценка", "11 019"],
    ["ImageNette2-160", "10 классов реальных фотографий: tench, English springer, cassette player, chain saw, church, French horn, garbage truck, gas pump, golf ball, parachute", "всего 13 394; используется 2 800: train 2 400 → train, val 200 → validation, val 200 → тест (фоны композитов — из train)", "13 394 (исп. 2 800)"],
    ["Синтетика", "однотонные заливки, градиенты, белый шум, размытый шум, прямоугольники", "100 → train, 100 (другие) → тест и validation", "200"],
    ["Композиты", "вырезанный со студийного фона плод (авокадо или другой фрукт) вставляется на случайный фон ImageNette с поворотом ±25°, масштабом 0,45–0,9 и изменением яркости", "1200 авокадо → train; 1200 других фруктов → train; на тесте — свежие, не виданные моделью", "2 400 + тест"],
], col_widths=[3.5, 5.2, 5.1, 1.7], font_size=8)
fig("fig_negatives_examples.png", "Рис. 2. Отрицательные примеры: другие фрукты Fruits-360 и реальные фотографии ImageNette.",
    width_cm=16.0)
P("<b>Найденная проблема данных.</b> При первой попытке собрать негативы список файлов получался "
  "через GitHub Tree API, который для этого репозитория отдаёт усечённое дерево (только первые "
  "~78 тыс. файлов). В результате в Training оказались лишь 7 из 20 классов других фруктов (3225 "
  "файлов), а банан, голубика, миндаль, свёкла и другие классы присутствовали только в Test. "
  "Гейт, обученный на таком корпусе, на невиданных при обучении классах ошибался часто: доля "
  "ложных пропусков на других фруктах Test составляла 17,5 % (миндаль 0,90, бананы 0,70–0,90, "
  "голубика 0,82). После этого загрузчик <font name='DejaVuMono' size='8.5'>download_negatives.py</font> "
  "переписан на скачивание архива ветки целиком с извлечением нужных классов, а валидация — на "
  "стратифицированную по всем 20 классам. Эксперимент и его результат описаны в разделах 8 и 9.")

# =====================================================================  5
H1("5. Предобработка данных и признаки")
H2("5.1. Препроцессинг в приложении")
P("Все изображения — и при обучении, и при инференсе на телефоне — проходят одинаковую цепочку. "
  "В приложении её реализуют <font name='DejaVuMono' size='8.5'>BitmapLoader</font> (декодирование) "
  "и <font name='DejaVuMono' size='8.5'>Preprocessor</font> (приведение к квадрату и тензору):")
table([
    ["Шаг", "Что делает", "Где"],
    ["1. Декодирование", "BitmapFactory с учётом EXIF-ориентации; при ошибке — понятное сообщение на русском", "BitmapLoader.kt"],
    ["2. Даунскейл", "Уменьшение длинной стороны до 1600 px (inSampleSize) — экономия памяти, EXIF-поворот", "BitmapLoader.kt"],
    ["3. Центральный кроп", "Обрезка до квадрата по меньшей стороне (камера и галерея дают разные пропорции)", "Preprocessor.kt"],
    ["4. Масштабирование", "Билинейно до 160×160 (гейт) или 224×224 (стадия)", "Preprocessor.kt"],
    ["5. Тензор", "float32 RGB, значения 0…255, буфер ByteBuffer; нормализация 1/255 — внутри графа (слой Rescaling)", "Preprocessor.kt / модель"],
], col_widths=[2.9, 9.4, 3.3])
P("Нормализация внутри модели — сознательное решение: вход TFLite остаётся обычным изображением "
  "0…255, и препроцессинг на телефоне совпадает с препроцессингом в скриптах проверки "
  "(<font name='DejaVuMono' size='8.5'>verify_final.py</font>) один в один. Аугментации "
  "(горизонтальный флип, поворот ±, зум, яркость, контраст) входят в граф обучения, но "
  "исключаются из инференс-графа, который сохраняется в <font name='DejaVuMono' size='8.5'>.keras</font> "
  "и <font name='DejaVuMono' size='8.5'>.tflite</font>.")
H2("5.2. Признаки")
P("Отдельного ручного конструирования признаков нет: свёрточная база MobileNetV2, предобученная на "
  "ImageNet, извлекает иерархию признаков (цвет кожуры, пятна, форма, блики), затем "
  "GlobalAveragePooling сжимает карту активаций в вектор из 1280 чисел, Dropout(0,2) снижает "
  "переобучение, а линейный классификатор с softmax выдаёт вероятности. Для гейта тот же принцип "
  "применён к входу 160×160 и двум классам. Замороженная база на старте играет роль "
  "универсального экстрактора; fine-tune верхних слоёв адаптирует признаки к студийным фото и "
  "композитам.")
H2("5.3. Подготовка композитов и синтетики")
P("Композит строится так: у студийного фото вычисляется маска объекта как расстояние от белого "
  "фона (порог 28 по минимуму RGB), маска сглаживается гауссовым размытием; вырезанный объект "
  "масштабируется, поворачивается на случайный угол, вставляется в случайное место случайного "
  "квадратного кропа фонового фото ImageNette; итоговое изображение умножается на случайный "
  "коэффициент яркости и сдвигается по яркости. Композиты для авокадо строятся из train-сплита, "
  "для других фруктов — из их train-сплита; фоны берутся только из train-части ImageNette, поэтому "
  "валидационные и тестовые фоны остаются незнакомыми.")

# =====================================================================  6
H1("6. Базовый подход и итоговая модель")
H2("6.1. Почему две модели, а не четыре класса")
P("Наивное решение — добавить в модель зрелости четвёртый класс «другое» — смешивает две разные "
  "задачи. Классов стадий всего три, и модель зрелости обучена на сбалансированных студийных "
  "кадрах авокадо; добавление разнородного класса «всё остальное» потребовало бы переобучать её "
  "на негативах и ухудшило бы разделение соседних стадий. Кроме того, для пользователя важны "
  "разные сообщения: «это не авокадо» и «авокадо, но стадия неясна» — а порог отказа хочется "
  "настраивать отдельно от классификации стадии. Поэтому итоговая архитектура — каскад из двух "
  "независимо обученных моделей:")
fig("fig_pipeline.png", "Рис. 3. Схема обработки фотографии в приложении 1.2: гейт → стадия либо экран ошибки.",
    width_cm=16.5)
H2("6.2. Модель зрелости (этап 1.0–1.1, без изменений в 1.2)")
table([
    ["Параметр", "Значение"],
    ["База", "MobileNetV2, веса ImageNet, include_top = False"],
    ["Голова", "GlobalAveragePooling2D → Dropout(0.2) → Dense(3, softmax)"],
    ["Вход", "224×224×3, RGB, 0…255; Rescaling(1/255) первым слоем"],
    ["Аугментации (только обучение)", "RandomFlip(horizontal), RandomRotation(0.08), RandomZoom(0.12)"],
    ["Обучение", "8 эпох головы (Adam 1e-3, ReduceLROnPlateau) + H1: fine-tune верхних 30 слоёв, Adam 1e-5, 4 эпохи"],
    ["Экспорт", "avocado_ripeness.tflite — float16, 4,34 МБ; avocado_ripeness.keras — 9,19 МБ"],
], col_widths=[4.6, 11.0])
H2("6.3. Гейт «авокадо / не авокадо» (новое в 1.2)")
table([
    ["Параметр", "Значение"],
    ["Классы", "0 — avocado (positives), 1 — other (negatives); softmax, выход [P(avocado), P(other)]"],
    ["База", "MobileNetV2, веса ImageNet, вход 160×160×3"],
    ["Голова", "GlobalAveragePooling2D → Dropout(0.2) → Dense(2, softmax)"],
    ["Аугментации", "RandomFlip, RandomRotation(0.08), RandomZoom(0.12), RandomBrightness(0.12), RandomContrast(0.12)"],
    ["Обучающие данные", "3800 позитивов (2600 train + 1200 композитов) и 10 726 негативов (7026 фото других фруктов Training, 1200 композитов, 2400 ImageNette train, 100 синтетики); всего 14 526 примеров"],
    ["Дисбаланс классов", "class_weight: позитивы ×2,82, негативы ×1,0 (вес обратно пропорционален числу примеров)"],
    ["Обучение", "4 эпохи головы (Adam 1e-3, замороженная база) + fine-tune верхних 40 слоёв 3 эпохи (Adam 1e-5); EarlyStopping по val_loss, сохраняется лучшая точка обеих фаз"],
    ["Выбор порога", "На валидации по выходам TFLite: максимальный порог t, при котором recall авокадо ≥ 0,99; итог t = " + num(THR, 2) + f" (в UI показывается «порог {round(THR * 100)} %»)"],
    ["Экспорт", "avocado_gate.tflite — float16, " + num(4541016 / 1048576, 2) + " МБ; avocado_gate.keras — 9,19 МБ"],
    ["Согласованность", f"TFLite vs Keras на батче Test: agreement {pct(GATE_TAIL['tflite_agreement'])}; max |ΔP| = {num(GATE_TAIL['tflite_max_abs_diff_vs_keras'], 4)}"],
], col_widths=[4.4, 11.2])
P("Важная деталь: выбранный на валидации порог (" + num(THR, 2) + ") заметно ниже 0,5. Это цена "
  "требования «не отвергать авокадо»: распределение P(авокадо) у неуверенных авокадо растянуто к "
  "низким значениям. При пороге 0,5 гейт отверг бы 1,5 % фото авокадо Test (15 из 1017) вместо "
  "0,2 % (2 из 1017); ложные принятия среди других фруктов упали бы с 6,4 % до 1,9 %, но recall "
  "на валидации опустился бы ниже требуемых 0,99. В интерфейсе пользователь видит округлённое "
  f"значение порога ({round(THR * 100)} %) и фактическую уверенность гейта.")

# =====================================================================  7
H1("7. Архитектура приложения")
H2("7.1. Технологический стек")
table([
    ["Компонент", "Версия / библиотека", "Назначение"],
    ["Язык, UI", "Kotlin 2.0.21, Jetpack Compose (BOM 2024.12.01), Material 3, Navigation Compose", "Декларативный интерфейс, тема бренда, навигация"],
    ["Сборка", "Gradle 8.9, Android Gradle Plugin 8.7.3, JDK 17 (проверено на JDK 21)", "compileSdk/targetSdk 35, minSdk 26, versionName 1.2 (versionCode 3)"],
    ["Камера", "CameraX 1.4.1 (core, camera2, lifecycle, view), ExifInterface 1.3.7", "Превью, рамка наведения, съёмка, учёт EXIF-поворота"],
    ["Инференс", "org.tensorflow:tensorflow-lite 2.16.1, TFLite-модели float16 в assets (noCompress)", "Два интерпретатора: гейт 160×160 и стадия 224×224"],
    ["Модели данных", "Kotlin data classes / sealed interface", "Ripeness, Prediction, AnalysisResult (RipenessResult | NotAvocado), Nutrition"],
    ["Изображения", "Coil 2.7.0, BitmapLoader", "Показ фото, декодирование и даунскейл"],
], col_widths=[2.7, 6.0, 6.9])
H2("7.2. Структура кода")
table([
    ["Файл", "Ответственность"],
    ["MainActivity.kt", "Точка входа, edge-to-edge, инициализация ViewModel"],
    ["ui/AvocadoApp.kt", "Навигация: главный экран → камера → результат; обработка состояний Idle / Loading / Success / Failure"],
    ["ui/HomeScreen.kt", "Заголовок, hero-блок, три стадии, кнопки «Сделать фото» и «Выбрать из галереи», карточка «Пищевая ценность» (StatTile × 3 и список фактов), сноска"],
    ["ui/CameraScreen.kt", "CameraX PreviewView, рамка наведения, кнопка съёмки, запрос разрешения камеры"],
    ["ui/ResultScreen.kt", "when (result): RipenessResult → PredictionContent; NotAvocado → NotAvocadoContent. Вероятности, совет, футер «Это авокадо: N% · анализ X,XX с»"],
    ["ui/MainViewModel.kt", "Состояние анализа, загрузка Bitmap, замер времени SystemClock.elapsedRealtime(), вызов classifier.analyze(bitmap) в корутине"],
    ["ml/BitmapLoader.kt", "Безопасное декодирование: проверка файла, inSampleSize до 1600 px, EXIF, русские сообщения об ошибках"],
    ["ml/Preprocessor.kt", "Центральный кроп до квадрата, билинейный ресайз, ByteBuffer float32 RGB 0…255"],
    ["ml/AvocadoGate.kt", "Интерпретатор гейта (160×160), avocadoProbability(bitmap) ∈ [0, 1]"],
    ["ml/RipenessClassifier.kt", "Интерпретатор модели стадии (224×224), classify(bitmap) → Prediction"],
    ["ml/AvocadoClassifier.kt", "Оркестратор: analyze(bitmap): AnalysisResult — сначала гейт; при p < порога → NotAvocado, иначе → RipenessResult; warmUp() обоих интерпретаторов"],
    ["model/AnalysisResult.kt, model/Nutrition.kt, model/Prediction.kt, model/Ripeness.kt", "Доменные модели: результат анализа, справочные данные (160 ккал/100 г, 150–200 г, 8 фактов), стадии и вероятности"],
    ["ui/components/Components.kt, ui/theme/Theme.kt", "Bullets, StatTile, SoftCard, ConfidenceBar, StageDot, AvocadoIllustration; палитра Leaf / Cream / Muted"],
    ["app/src/main/assets/", "avocado_gate.tflite, avocado_ripeness.tflite, labels.txt, gate_labels.txt"],
], col_widths=[5.2, 10.4], font_size=8)
H2("7.3. Поток обработки одного фото")
bullets([
    "Пользователь делает снимок (CameraX) или выбирает файл (Photo Picker). ViewModel получает Uri.",
    "Корутина на <font name='DejaVuMono' size='8.5'>Dispatchers.Default</font> запускает замер "
    "<font name='DejaVuMono' size='8.5'>SystemClock.elapsedRealtime()</font>, декодирует Bitmap через "
    "BitmapLoader и вызывает <font name='DejaVuMono' size='8.5'>AvocadoClassifier.analyze(bitmap)</font>.",
    "Гейт: Bitmap → 160×160 → P(авокадо). Если P &lt; порога — результат "
    "<font name='DejaVuMono' size='8.5'>AnalysisResult.NotAvocado(p)</font>, интерпретатор стадии не "
    "запускается (экономия времени).",
    "Иначе: Bitmap → 224×224 → вероятности трёх стадий → "
    "<font name='DejaVuMono' size='8.5'>AnalysisResult.RipenessResult(prediction, p)</font>.",
    "Останавливается таймер, состояние <font name='DejaVuMono' size='8.5'>AnalysisState.Success(image, "
    "result, elapsedMs)</font>; ResultScreen выбирает соответствующую вёрстку.",
    "Если декодирование или анализ упали, состояние <font name='DejaVuMono' size='8.5'>Failure</font>: "
    "«Не получилось обработать изображение» с пояснением.",
])
H2("7.4. Новые элементы интерфейса версии 1.2")
bullets([
    "<b>Карточка «Пищевая ценность» на главном экране.</b> Три плитки (StatTile): «160 ккал на 100 г», "
    "«150–200 г средний вес плода», «≈ 200 ккал в одном плоде»; ниже — карточка «Полезные факты» "
    "со списком из 8 пунктов (калий, жиры, клетчатка, витамины, углеводы, биология плода, хранение, "
    "съедобность) и сноской об источнике данных (USDA FoodData Central).",
    "<b>Футер экрана результата:</b> «Это авокадо: N% · анализ X,XX с» — уверенность гейта и время "
    "обработки от загрузки до ответа модели.",
    "<b>Экран ошибки NotAvocadoContent:</b> иконка Icons.Rounded.SearchOff в красной подложке, "
    "заголовок «Похоже, это не авокадо», жёлтый блок-предупреждение «Уверенность, что на фото "
    f"авокадо, — всего N% (порог {round(THR * 100)} %). Стадия зрелости не определяется», список из четырёх подсказок, "
    "как переснять фото, и футер «На фото не авокадо · анализ X,XX с».",
    "<b>Обновлённый текст под кнопками:</b> «Работает офлайн: фото не покидает устройство. Сначала "
    "нейросеть проверяет, что на фото именно авокадо, затем определяет стадию зрелости. Точность на "
    "тестовой выборке Fruits-360 — 100 % (1017 фото)».",
])

# =====================================================================  8
H1("8. Гипотезы и эксперименты")
P("В ходе работы проверялись следующие гипотезы:")
table([
    ["Гипотеза", "Эксперимент", "Результат"],
    ["H1. Fine-tune верхних слоёв MobileNetV2 улучшает разделение стадий зрелости по сравнению с замороженной базой",
     "Модель зрелости: 8 эпох головы, затем разморозка верхних 30 слоёв на 4 эпохи (lr 1e-5); сравнение на validation",
     f"Accuracy {num(VAL_FROZEN['accuracy'])} → {num(VAL_FT['accuracy'])}; ошибка unripe→overripe исчезла. Гипотеза подтверждена"],
    ["H2. Отдельный бинарный гейт точнее и честнее, чем четвёртый класс в модели зрелости",
     "Сравнение постановок: гейт обучается на полноценных негативах (другие фрукты, ImageNette, синтетика, композиты) и не трогает классы стадий; порог отказа подбирается отдельно",
     "Каскад даёт контролируемую долю отказов и не ухудшает метрики стадий; выбран как итоговая архитектура"],
    ["H3. Композиты «объект на случайном фоне» не дают гейту выучить признак «белый фон = авокадо»",
     "Гейт обучается с 1200 композитами авокадо и 1200 композитами других фруктов на фонах ImageNette; на тесте — свежие композиты на незнакомых фонах",
     f"На невиданных композитах авокадо гейт пропускает {pct(FINAL['new_examples_unseen_composites']['avocado_composites']['gate_pass_rate'])} фото, "
     f"композиты других фруктов отвергаются в {pct(FINAL['new_examples_unseen_composites']['other_fruit_composites']['rejected_share'])} случаев"],
    ["H4. Неполный корпус негативов и нестратифицированная валидация искажают оценку гейта",
     "Первая версия гейта: 7 из 20 классов других фруктов из-за усечённого GitHub Tree API, val из первых 200 файлов. После обнаружения: полный архив, 20 классов, стратифицированная val, все Train-негативы",
     "доля ложных принятий на других фруктах Test снизилась с 17,5 % (первая версия) до " + pct(GATE_SUM['avocado test vs Fruits-360 other test']['false_accept_rate']) +
     f"; recall авокадо на test — {pct(GATE_SUM['avocado test vs Fruits-360 other test']['avocado_recall'])} при пороге {num(THR, 2)}"],
    ["H5. Каскад устойчив к типичным искажениям телефонного фото (поворот, размытие, темнота, JPEG, ч/б)",
     "400 случайных изображений авокадо Test под 10 видами искажений, полный каскад",
     f"Худший случай — {min(FINAL['robustness'].items(), key=lambda kv: kv[1]['end_to_end_correct_rate'])[0]}: "
     f"{pct(min(v['end_to_end_correct_rate'] for v in FINAL['robustness'].values()))} верных; детали в таблице 9.3"],
    ["H6. Отдельный экран ошибки и справочный блок повышают пользу приложения",
     "Реализованы NotAvocadoContent, карточка «Пищевая ценность», футер с уверенностью и временем; проверка сборки и логики препроцессинга",
     "Собраны debug- и release-APK 1.2; сценарии ошибок покрыты сообщениями на русском (см. 9.5)"],
], col_widths=[3.7, 5.4, 6.5], font_size=7.8)
fig("fig_training_ripeness.png", "Рис. 4. Обучение модели зрелости: 8 эпох головы при замороженной базе; после fine-tune val accuracy = 1,000.",
    width_cm=16.5)
fig("fig_training_gate.png", "Рис. 5. Обучение гейта: 4 эпохи головы и 3 эпохи fine-tune верхних 40 слоёв (пунктир — граница фаз).",
    width_cm=16.5)

# =====================================================================  9
H1("9. Итоговые метрики, анализ ошибок и ограничения")
H2("9.1. Модель зрелости на отложенных данных")
g_other = GATE_SUM["avocado test vs Fruits-360 other test"]
g_imnet = GATE_SUM["avocado test vs ImageNette val"]
g_syn = GATE_SUM["avocado test vs synthetic patterns"]
g_all = GATE_SUM["avocado test vs all negatives"]
g_val = GATE_SUM["validation"]
pipe_av = FINAL["pipeline_on_avocado_test"]
pipe_neg = FINAL["pipeline_on_negatives"]
pipe_all = FINAL["pipeline_combined"]
table([
    ["Проверка", "Изображений", "Accuracy", "Macro-F1", "Комментарий"],
    ["Validation, замороженная база", str(VAL_FROZEN["n"]), num(VAL_FROZEN["accuracy"]), num(VAL_FROZEN["macro_f1"]), "1 ошибка unripe → overripe"],
    ["Validation, после fine-tune (H1)", str(VAL_FT["n"]), "**" + num(VAL_FT["accuracy"]) + "**", "**" + num(VAL_FT["macro_f1"]) + "**", "ошибок нет"],
    ["Официальный Test (Keras)", str(TEST_RIPENESS["n"]), "**" + num(TEST_RIPENESS["accuracy"]) + "**", "**" + num(TEST_RIPENESS["macro_f1"]) + "**", "231 / 309 / 477 верно"],
    ["Test через TFLite (препроцессинг как в приложении)", str(TFLITE_TEST["images"]), "**" + num(TFLITE_TEST["accuracy"]) + "**", "**" + num(TFLITE_TEST["macro_f1"]) + "**",
     "precision = recall = F1 = 1,000 по каждому классу"],
], col_widths=[5.4, 2.1, 1.9, 1.7, 4.5])
fig("fig_confusion_ripeness.png", "Рис. 6. Матрица ошибок модели зрелости на официальном Test (n = 1017): диагональ заполнена полностью.",
    width_cm=9.6)
H2("9.2. Гейт «авокадо / не авокадо»")
table([
    ["Выборка", "Изображений (авок. / проч.)", "Recall авокадо", "False accept rate (прочие)", "Balanced accuracy"],
    ["Validation (стратиф. по классам)", f"{g_val['avocado_images']} / {g_val['other_images']}", pct(g_val["avocado_recall"]), pct(g_val["false_accept_rate"]), num(g_val["balanced_accuracy"])],
    ["Avocado Test vs другие фрукты Fruits-360 Test", f"{g_other['avocado_images']} / {g_other['other_images']}", pct(g_other["avocado_recall"]), pct(g_other["false_accept_rate"]), num(g_other["balanced_accuracy"])],
    ["Avocado Test vs ImageNette val (реальные фото)", f"{g_imnet['avocado_images']} / {g_imnet['other_images']}", pct(g_imnet["avocado_recall"]), pct(g_imnet["false_accept_rate"]), num(g_imnet["balanced_accuracy"])],
    ["Avocado Test vs синтетические шаблоны", f"{g_syn['avocado_images']} / {g_syn['other_images']}", pct(g_syn["avocado_recall"]), pct(g_syn["false_accept_rate"]), num(g_syn["balanced_accuracy"])],
    ["Avocado Test vs все негативы", f"{g_all['avocado_images']} / {g_all['other_images']}", pct(g_all["avocado_recall"]), pct(g_all["false_accept_rate"]), num(g_all["balanced_accuracy"])],
], col_widths=[5.2, 3.0, 2.3, 2.9, 2.2])
P("Порог выбран на валидации по выходам TFLite-модели (float16 — той, что стоит в приложении): "
  "<b>t = " + num(THR, 2) + "</b> — максимальный порог, при котором recall авокадо на validation "
  "не ниже 0,99 (получено " + pct(g_val["avocado_recall"]) + "). Средние значения P(авокадо): на авокадо Test — "
  + num(g_other["mean_p_avocado_on_avocado"]) + ", на другие фрукты Test — " +
  num(g_other["mean_p_avocado_on_other"]) + ", на ImageNette val — " + num(g_imnet["mean_p_avocado_on_other"]) +
  ", на синтетику — " + num(g_syn["mean_p_avocado_on_other"]) + ".")
P("Числа в таблице 9.2 получены прогоном TFLite-модели через препроцессинг приложения "
  "(<font name='DejaVuMono' size='8.5'>ml/evaluate_gate_tflite.py</font>, "
  "<font name='DejaVuMono' size='8.5'>ml/verify_final.py</font>). Keras-версия после обучения "
  "(<font name='DejaVuMono' size='8.5'>ml/gate_metrics_keras.json</font>) при пороге 0,305 даёт: "
  "recall на validation 99,1 % и FAR 5,5 %; на других фруктах Test — recall 99,5 % и FAR 4,9 %; "
  "ImageNette val — 11,0 %; синтетика — 4,0 %. Расхождение TFLite и Keras по вероятности не "
  "превышает 0,005 (float16), поэтому порог для TFLite подобран заново — 0,27; в приложении "
  "используется именно он.", S_SMALL)
fig("fig_gate_scores.png", "Рис. 7. Распределение P(авокадо) гейта на отложенных данных (логарифмическая шкала по оси Y), пунктир — выбранный порог.",
    width_cm=16.0)
fig("fig_gate_by_source.png", "Рис. 8. Доля изображений, которые гейт пропустил (P ≥ порога), по источникам.",
    width_cm=13.5)
H2("9.3. Каскад целиком и проверка на новых примерах")
table([
    ["Показатель", "Значение"],
    ["Avocado Test: гейт пропустил", f"{pipe_av['gate_passed']} из {pipe_av['n']} ({pct(pipe_av['gate_pass_rate'])})"],
    ["Avocado Test: стадия верна среди пропущенных", pct(pipe_av["correct_stage_given_passed"]) if pipe_av.get("correct_stage_given_passed") is not None else "—"],
    ["Avocado Test: сквозная правильная доля (гейт + стадия)", pct(pipe_av["end_to_end_correct_rate"])],
    ["Негативы (все: фрукты Test, ImageNette val, синтетика): отвергнуто", f"{pipe_neg['rejected_as_not_avocado']} из {pipe_neg['n']} ({pct(pipe_neg['rejection_rate'])})"],
    ["Негативы: ложных принятий (по группам)", f"{pipe_neg['false_accepts']} — " + ", ".join(f"{k}: {v}" for k, v in pipe_neg["false_accepts_by_group"].items())],
    ["Объединённая выборка (авокадо Test + все негативы)", f"{pipe_all['correct']} из {pipe_all['n']} верных ({pct(pipe_all['accuracy'])})"],
], col_widths=[8.8, 6.8])
newex = FINAL["new_examples_unseen_composites"]
table([
    ["Новые примеры (композиты на невиданных фонах ImageNette val)", "Результат"],
    [f"Авокадо: {newex['avocado_composites']['n']} свежих композитов из фото Test", f"гейт пропустил {pct(newex['avocado_composites']['gate_pass_rate'])}, стадия верна {pct(newex['avocado_composites']['stage_accuracy_given_passed'])}, сквозная доля {pct(newex['avocado_composites']['end_to_end_correct_rate'])}"],
    [f"Другие фрукты: {newex['other_fruit_composites']['n']} свежих композитов", f"отвергнуто {pct(newex['other_fruit_composites']['rejected_share'])}, среднее P(авокадо) = {num(newex['other_fruit_composites']['mean_p_avocado'])}"],
], col_widths=[7.6, 8.0])
P("<b>Устойчивость к искажениям.</b> 400 случайных изображений авокадо Test были искажены десятью "
  "типичными для телефонной съёмки способами; для каждого искажения заново прогонялся весь каскад "
  "(гейт + стадия):")
rob = FINAL["robustness"]
rob_names = {
    "rotate_15": "поворот +15°", "rotate_-15": "поворот −15°", "blur": "размытие (Gaussian 2,5)",
    "dark": "темнее (×0,55)", "bright": "светлее (×1,45)", "low_contrast": "контраст ×0,5",
    "jpeg_q20": "JPEG качество 20", "low_res_48": "48×48 → 224×224", "grayscale": "чёрно-белое",
    "crop_70": "кроп 70 % и обратный ресайз",
}
rows = [["Искажение", "Гейт пропустил", "Стадия верна из пропущенных", "Сквозная верная доля"]]
for k, v in rob.items():
    rows.append([rob_names.get(k, k), pct(v["gate_pass_rate"]),
                 pct(v["ripeness_accuracy_given_passed"]) if v["ripeness_accuracy_given_passed"] is not None else "—",
                 pct(v["end_to_end_correct_rate"])])
table(rows, col_widths=[4.6, 3.2, 4.2, 3.6])
fig("fig_robustness.png", "Рис. 9. Устойчивость каскада к искажениям фото авокадо.",
    width_cm=15.5)
H2("9.4. Время обработки и характеристики компьютера")
t = FINAL["timing_pc_ms"]
table([
    ["Замер (TFLite-интерпретатор, 4 потока, XNNPACK)", "Среднее, мс", "Медиана, мс", "P95, мс", "N замеров"],
    ["Инференс гейта 160×160", num(t["gate_inference"]["mean_ms"], 2), num(t["gate_inference"]["median_ms"], 2), num(t["gate_inference"]["p95_ms"], 2), str(t["gate_inference"]["n"])],
    ["Инференс стадии 224×224", num(t["ripeness_inference"]["mean_ms"], 2), num(t["ripeness_inference"]["median_ms"], 2), num(t["ripeness_inference"]["p95_ms"], 2), str(t["ripeness_inference"]["n"])],
    ["Каскад целиком на фото авокадо (гейт + стадия + препроцессинг)", num(t["full_pipeline_avocado_image"]["mean_ms"], 2), num(t["full_pipeline_avocado_image"]["median_ms"], 2), num(t["full_pipeline_avocado_image"]["p95_ms"], 2), str(t["full_pipeline_avocado_image"]["n"])],
    ["Только препроцессинг под гейт (кроп + ресайз)", num(t["preprocess_gate"]["mean_ms"], 2), num(t["preprocess_gate"]["median_ms"], 2), num(t["preprocess_gate"]["p95_ms"], 2), str(t["preprocess_gate"]["n"])],
    ["Только препроцессинг под стадию", num(t["preprocess_ripeness"]["mean_ms"], 2), num(t["preprocess_ripeness"]["median_ms"], 2), num(t["preprocess_ripeness"]["p95_ms"], 2), str(t["preprocess_ripeness"]["n"])],
], col_widths=[6.6, 2.4, 2.2, 2.2, 2.2])
table([
    ["Характеристика", "Значение"],
    ["Процессор", MACHINE["cpu"]],
    ["Оперативная память", f"{MACHINE['ram_gb']} ГБ"],
    ["Видеокарта", MACHINE["gpu"]],
    ["Операционная система", MACHINE["os"]],
    ["Python / TensorFlow", f"{FINAL['machine'].get('python', '—')} / {FINAL['machine'].get('tensorflow', '—')}"],
], col_widths=[4.2, 11.4])
fig("fig_timing.png", "Рис. 10. Среднее время инференса на компьютере разработчика.",
    width_cm=12.5)
P("Оговорка: это замеры на ПК (Python-интерпретатор TFLite с теми же опциями, что в приложении), "
  "а не на телефоне. На смартфоне время будет другим и зависит от SoC; порядок величины — десятки "
  "миллисекунд на гейт и сотни миллисекунд на стадию. В приложении время от загрузки файла до "
  "ответа модели измеряется и показывается пользователю.", S_SMALL)
H2("9.5. Некорректный ввод и обработка ошибок")
weird = FINAL["weird_inputs"]
rows = [["Сценарий", "Поведение", "Результат"]]
scen = {
    "grayscale_L": "Чёрно-белое изображение (JPEG в оттенках серого)",
    "rgba_png": "PNG с альфа-каналом",
    "cmyk_jpeg": "CMYK-изображение",
    "tiny_16x16": "Очень маленькое изображение 16×16",
    "wide_1200x300": "Широкое изображение 1200×300",
    "huge_6000x4000": "Огромное изображение 6000×4000",
    "text_file": "Текстовый файл вместо изображения",
    "empty_file": "Пустой файл",
    "truncated_jpeg": "Обрезанный JPEG",
}
for k, label in scen.items():
    if k not in weird:
        continue
    v = weird[k]
    if k in ("text_file", "empty_file", "truncated_jpeg"):
        behavior = "Декодер выбрасывает исключение → BitmapLoader показывает понятное сообщение, приложение не падает"
        result = "Ошибка ввода обработана"
    else:
        behavior = f"Препроцессинг приводит к RGB 224×224 → гейт: «авокадо»={v.get('avocado')}, стадия={v.get('stage') or '—'}"
        result = "Обработано без падения"
    rows.append([label, behavior, result])
table(rows, col_widths=[4.0, 8.4, 3.2], font_size=8)
P("В приложении сообщения об ошибках сформулированы по-русски: «Не удалось открыть файл "
  "изображения», «Файл не похож на изображение или формат не поддерживается», «Не удалось "
  "декодировать изображение»; при любом сбое показывается экран «Не получилось обработать "
  "изображение» с предложением выбрать другое фото. Отдельный сценарий — фото не авокадо: это "
  "не ошибка программы, а штатный результат работы гейта.", S_SMALL)
H2("9.6. Анализ ошибок")
bullets([
    "<b>Ложные принятия (гейт пропустил не-авокадо).</b> Основной остаточный источник ошибок: "
    "гейт отвергает " + pct(pipe_neg["rejection_rate"]) + " всех негативов (" + str(pipe_neg["rejected_as_not_avocado"]) +
    " из " + str(pipe_neg["n"]) + "). Среди других фруктов Fruits-360 он ошибается на "
    + pct(g_other["false_accept_rate"]) + " изображений; среди реальных фото ImageNette — на "
    + pct(g_imnet["false_accept_rate"]) + ", среди синтетических шаблонов — на " + pct(g_syn["false_accept_rate"]) + ". "
    "Как правило, это плоды, близкие по цвету и форме к авокадо (тёмно-зелёные/тёмные округлые "
    "объекты), либо кадры, где объект занимает малую часть кадра. Свежие композиты других фруктов "
    "отвергаются в " + pct(newex["other_fruit_composites"]["rejected_share"]) + " случаев.",
    "<b>Ложные отказы (гейт не пропустил авокадо).</b> "
    + pct(1 - g_other["avocado_recall"]) + " фото авокадо Test получают отказ ("
    + f"{pipe_av['gate_rejected_as_not_avocado']} из {pipe_av['n']}" + "); это нетипичные ракурсы и "
    "фон, из-за которых P(авокадо) падает ниже " + num(THR, 2) + ". При пороге 0,5 отказов было бы "
    "15 из 1017 (1,5 %) — именно поэтому порог выбран низким.",
    "<b>Ошибки стадии.</b> На официальном Test модели зрелости ошибок нет; после fine-tune "
    "исчезла единственная ошибка валидации (unripe → overripe). Однако устойчивость к сильным "
    "искажениям ниже (таблица 9.3, рис. 9): сильнее всего деградируют низкое разрешение "
    "(48×48 → 224×224: сквозная верная доля 50,0 %) и размытие (62,3 %), умеренно — кроп 70 % "
    "(" + pct(rob["crop_70"]["end_to_end_correct_rate"]) + ") и низкий контраст (92,8 %); чёрно-белое фото, JPEG качества 20 и поворот ±15° "
    "почти не влияют (98,8–99,8 %). На низком разрешении и при размытии гейт пропускает "
    "99,5–100 % авокадо, так что основной вклад вносит модель стадии.",
    "<b>Доменный сдвиг.</b> Fruits-360 — студийные кадры; метрики 1,000 на Test не означают "
    "100 % на бытовых фото. Ожидается, что на реальных снимках с пёстрым фоном точность будет "
    "ниже, а решающую роль сыграет экран ошибки гейта и предупреждение о низкой уверенности.",
])
H2("9.7. Ограничения")
bullets([
    "Обучение и оценка — на студийных фото Fruits-360 (белый фон, один плод); реальные бытовые "
    "фото авокадо в данных отсутствуют. Публичные метрики 1,000 оптимистичны.",
    "Нет физического устройства и аппаратного эмулятора в среде разработки (HypervisorPlatform и "
    "Hyper-V отключены, VT-x недоступен): реальные скриншоты и замеры на телефоне не получены, "
    "изображения экранов — макеты, время — на ПК.",
    "Порог гейта " + num(THR, 2) + " оптимизирован под recall авокадо ≥ 0,99 на валидации; "
    "при другом приоритете (меньше ложных принятий) его следует поднять, пожертвовав частью recall.",
    "Модель не локализует плод: используется центральный кроп, поэтому мелкий плод на пёстром фоне "
    "может не распознаваться. Детектор объекта не используется.",
    "Гейт может принимать за авокадо тёмные округлые предметы и некоторые другие фрукты; "
    "ошибочно принятое изображение всё равно получит одну из трёх стадий.",
    "Справочные данные о пищевой ценности статичны (USDA FoodData Central, средний плод 150–200 г, "
    "≈ 170–220 ккал съедобной части) и не зависят от сорта и размера конкретного плода.",
    "Приложение подписано debug-ключом (демонстрационная сборка) и не публиковалось в Google Play; "
    "поддерживается только Android 8.0+ на ARM.",
    "Модели не квантованы в int8 (только float16): на очень слабых устройствах время инференса "
    "может быть заметным.",
])

# =====================================================================  10
H1("10. Графика: примеры, схемы, графики, экраны")
P("Кроме рисунков 1–10 в раздел «Демонстрация» включены макеты экранов приложения. Так как "
  "устройство и эмулятор в среде недоступны, макеты отрисованы скриптом "
  "<font name='DejaVuMono' size='8.5'>report/make_mockups.py</font> по фактической вёрстке "
  "Compose (HomeScreen.kt, ResultScreen.kt): те же цвета, порядок блоков, тексты и реальные "
  "тестовые фотографии Fruits-360 в качестве изображения результата. Это именно макеты, а не "
  "скриншоты с устройства.")
fig("fig_ui_home_result.png", "Рис. 11. Макеты экранов: главный экран с карточкой «Пищевая ценность» и экраны результата (спелое, перезрелое).",
    width_cm=16.8)
fig("fig_ui_not_avocado.png", "Рис. 12. Макеты: экран ошибки «Похоже, это не авокадо» для яблока и для фото собаки (ImageNette), для сравнения — корректный результат.",
    width_cm=16.8)
H2("Сценарий короткой демонстрации")
bullets([
    "Запустить приложение, показать главный экран: три стадии, кнопки, карточка «Пищевая ценность» "
    "с калорийностью, весом и фактами.",
    "Нажать «Сделать фото» и показать превью камеры с рамкой, либо «Выбрать из галереи» и выбрать "
    "фото яблока — получить экран «Похоже, это не авокадо» с уверенностью гейта и подсказками.",
    "Выбрать фото незрелого авокадо — получить стадию «Незрелое» с вероятностями и советом; "
    "обратить внимание на футер «Это авокадо: N% · анализ X,XX с».",
    "Выбрать фото спелого и перезрелого авокадо — сравнить вероятности и советы.",
    "Выбрать текстовый файл или битый файл — показать понятное сообщение об ошибке вместо падения.",
    "Показать на слайдах: схему каскада, матрицы ошибок, распределение гейта и график устойчивости.",
])

# =====================================================================  11
H1("11. Требования к оборудованию и ПО и инструкция запуска")
H2("11.1. Для пользователя")
table([
    ["Параметр", "Требование"],
    ["Устройство", "Смартфон или планшет Android 8.0 (API 26) и новее"],
    ["Процессор", "ARM, ABI armeabi-v7a или arm64-v8a (x86 не поддерживается)"],
    ["Память", "Свободно ~100 МБ (APK ≈ 26,3 МБ + распаковка + кэш)"],
    ["Доступ к сети", "Не требуется: анализ полностью офлайн"],
    ["Разрешения", "Камера (для съёмки), доступ к выбранному файлу (Photo Picker, без общего доступа к галерее)"],
], col_widths=[3.4, 12.2])
P("Установка: скачать <font name='DejaVuMono' size='8.5'>dist/avocado-ripeness-1.2.apk</font> из "
  "репозитория или релиза v1.2, разрешить установку из неизвестных источников и открыть файл; "
  "либо по кабелю:", S_BODY)
P("adb install -r dist/avocado-ripeness-1.2.apk", S_CODE)
H2("11.2. Для сборки из исходников")
P("Требуется JDK 17 или новее (проверено на JDK 21), Android SDK с платформой android-35 и "
  "build-tools, интернет для загрузки Gradle-зависимостей; переменные JAVA_HOME и ANDROID_HOME "
  "(или local.properties с sdk.dir). В репозитории есть Gradle wrapper 8.9. Команды из папки "
  "<font name='DejaVuMono' size='8.5'>android/</font>:", S_BODY)
P("./gradlew assembleDebug          # debug-APK: app/build/outputs/apk/debug/app-debug.apk\n"
  "./gradlew assembleRelease        # release-APK (подпись demo debug-ключом): app/build/outputs/apk/release/app-release.apk",
  S_CODE)
P("В оболочке PowerShell на Windows аналог — <font name='DejaVuMono' size='8.5'>.\\gradlew.bat "
  "assembleDebug</font>. Чистый запуск по инструкции выполнен: клон репозитория, сборка "
  "wrapper-скриптом, установочный APK получен и проверен (размеры ниже).", S_BODY)
table([
    ["Артефакт", "Размер", "Примечание"],
    ["dist/avocado-ripeness-1.2.apk", "26,3 МБ (27 619 032 байт)", "release-сборка, armeabi-v7a + arm64-v8a, debug-подпись (демо)"],
    ["dist/avocado-ripeness-1.2-debug.apk", "32,7 МБ (34 240 909 байт)", "debug-сборка"],
    ["app/src/main/assets/avocado_gate.tflite", "4,33 МБ (4 541 016 байт)", "гейт, float16"],
    ["app/src/main/assets/avocado_ripeness.tflite", "4,34 МБ (4 548 512 байт)", "стадия, float16"],
], col_widths=[5.6, 4.0, 6.0])
H2("11.3. Для воспроизведения моделей и проверки")
P("Python 3.11+ (проверено на виртуальном окружении Python 3.14), пакеты: tensorflow 2.22, "
  "numpy, pillow, scikit-learn, matplotlib, reportlab, python-pptx. Скрипты — в папках "
  "<font name='DejaVuMono' size='8.5'>ml/</font> и <font name='DejaVuMono' size='8.5'>report/</font>:", S_BODY)
P("pip install tensorflow pillow scikit-learn numpy matplotlib reportlab python-pptx\n"
  "python ml/download_dataset.py        # 5 классов авокадо Fruits-360 (~18 МБ)\n"
  "python ml/download_negatives.py      # другие классы Fruits-360 (архив целиком) + ImageNette2-160\n"
  "python ml/train_model.py             # модель зрелости → avocado_ripeness.tflite, metrics.json\n"
  "python ml/train_gate.py --head-epochs 4 --finetune-epochs 3 --unfreeze 40   # гейт\n"
  "python ml/evaluate_gate_tflite.py    # TFLite-метрики гейта и порог для приложения (t = 0,27)\n"
  "python ml/verify_final.py            # метрики каскада, устойчивость, новые примеры, время\n"
  "python report/make_figures.py && python report/make_mockups.py\n"
  "python report/build_report.py && python report/build_presentation.py", S_CODE)
P("Скрипты обучения были запущены на компьютере из раздела 9.4: модель зрелости — около 25 минут "
  "на CPU, гейт (4 + 3 эпохи по ~1,5–2 минуты) — около 20 минут вместе с оценкой. Все метрики в "
  "отчёте получены из JSON-файлов, лежащих в <font name='DejaVuMono' size='8.5'>ml/</font>.", S_BODY)

# =====================================================================  12
H1("12. Выводы и направления развития")
H2("Выводы")
bullets([
    "Приложение «Спелость авокадо» развито до версии 1.2: добавлены гейт «авокадо / не авокадо» "
    "с отдельным экраном ошибки, блок пищевой ценности и полезных фактов, футер с уверенностью "
    "гейта и временем анализа. Собраны debug- и release-APK, обновлены README и релиз.",
    f"Модель зрелости на официальном Test (n = {TEST_RIPENESS['n']}) показывает accuracy 1,000 и "
    "macro-F1 1,000; выход TFLite совпадает с Keras (согласованность 100 %).",
    f"Гейт на отложенных данных при пороге {num(THR, 2)}: recall авокадо "
    f"{pct(g_other['avocado_recall'])}, доля ложных принятий {pct(g_other['false_accept_rate'])} на других "
    f"фруктах Fruits-360, {pct(g_imnet['false_accept_rate'])} на реальных фото ImageNette и "
    f"{pct(g_syn['false_accept_rate'])} на синтетических шаблонах; гейт отвергает "
    f"{pct(pipe_neg['rejection_rate'])} всех негативов. Каскад целиком верен в "
    f"{pct(pipe_all['accuracy'])} случаев на объединённой выборке из {pipe_all['n']} изображений.",
    f"На свежих, не виданных моделью композитах (вырезанный плод на незнакомом фоне) гейт пропускает "
    f"{pct(newex['avocado_composites']['gate_pass_rate'])} авокадо и отвергает "
    f"{pct(newex['other_fruit_composites']['rejected_share'])} других фруктов — гейт действительно "
    "опирается на плод, а не на белый фон.",
    f"Время обработки на ПК (TFLite, 4 потока): гейт ≈ {num(t['gate_inference']['mean_ms'], 1)} мс, "
    f"стадия ≈ {num(t['ripeness_inference']['mean_ms'], 1)} мс, каскад целиком ≈ "
    f"{num(t['full_pipeline_avocado_image']['mean_ms'], 1)} мс на фото авокадо.",
    "Обнаруженная и исправленная проблема неполного корпуса негативов (усечённый GitHub Tree API) "
    "показывает ценность честной валидации: без стратификации по всем классам и полного Training "
    "оценка гейта была бы смещена.",
])
H2("Направления развития")
bullets([
    "Собрать небольшой датасет реальных бытовых фото авокадо (разные сорта, фоны, освещение) и "
    "провести честную оценку/дообучение; добавить в валидацию бытовые снимки.",
    "Добавить детектор/сегментацию плода (лёгкая модель) вместо центрального кропа — это поможет "
    "с мелким плодом на пёстром фоне.",
    "Квантизация int8 и бенчмарк на реальных устройствах; замер времени и энергии на разных SoC.",
    "Калибровка вероятностей гейта (temperature scaling) и выбор порога под заданную стоимость "
    "ошибок; показывать пользователю порог в понятном виде.",
    "Расширение на другие фрукты (своя голова на каждый вид или многоклассовый гейт) и на "
    "стадию спелости других плодов.",
    "Съёмка нескольких ракурсов и подсказки в реальном времени (CameraX ImageAnalysis).",
    "Публикация в RuStore/Google Play с собственным keystore и политикой конфиденциальности.",
])

# =====================================================================  13
H1("13. Ссылки и источники")
bullets([
    f"Репозиторий проекта: {REPO}",
    f"Релиз v1.2 (APK, отчёт, презентация): {RELEASE}",
    "Fruits-360 (H. Muresan, M. Oltean): https://www.kaggle.com/datasets/moltean/fruits ; зеркало 100×100: https://github.com/fruits-360/fruits-360-100x100",
    "ImageNette2-160 (fast.ai / Jeremy Howard): https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz",
    "MobileNetV2: M. Sandler et al., «MobileNetV2: Inverted Residuals and Linear Bottlenecks», CVPR 2018",
    "TensorFlow Lite / LiteRT: https://ai.google.dev/edge/litert",
    "CameraX: https://developer.android.com/media/camera/camerax",
    "USDA FoodData Central (пищевая ценность авокадо): https://fdc.nal.usda.gov",
    "Android Photo Picker: https://developer.android.com/training/data-storage/shared/photopicker",
], style=S_BULLET_LEFT)
SP(8)
P("Приложение к отчёту: исходный код — папка android/ репозитория; скрипты и метрики — android/ml/ и "
  "android/report/; макеты экранов — android/report/figures/; материалы для демонстрации — "
  "android/report/figures/ и сценарий демонстрации в разделе 10.", S_SMALL)

doc.build(story)
print("report:", OUT, OUT.stat().st_size, "bytes")
