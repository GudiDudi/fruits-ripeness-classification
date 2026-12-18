"""Render phone-screen mockups of the app from the actual Compose layout.

No Android device / emulator is available in this environment, so the screens are
redrawn with Pillow using the same colours, texts, order and components as in
ui/HomeScreen.kt and ui/ResultScreen.kt. Real test photos are placed where the
app puts the analysed image. The figure is labelled as a layout mockup.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
REG = str(FONT_DIR / "DejaVuSans.ttf")
BOLD = str(FONT_DIR / "DejaVuSans-Bold.ttf")

LEAF = "#2F5D3A"
LEAF_LIGHT = "#B9DDBD"
MUTED = "#5F6657"
CREAM = "#F7F6EF"
SURFACE = "#FFFFFF"
MINT = "#EAF2E3"
UNRIPE = "#8CB93B"
RIPE = "#2E7D32"
OVERRIPE = "#4E342E"
WARNING = "#B26A00"
ERROR = "#B3261E"
ON_SURFACE = "#1B1F17"

W = 400
PAD = 20
THR_PCT = 27  # round(AvocadoGate.THRESHOLD * 100); keep in sync with the app constant (0.27f)


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else REG, size)


def wrap(draw, text, fnt, max_width):
    words = text.split()
    lines, cur = [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if draw.textlength(trial, font=fnt) <= max_width:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def text_block(draw, x, y, text, fnt, fill, max_width, line_gap=3, measure=False):
    for line in wrap(draw, text, fnt, max_width):
        if not measure:
            draw.text((x, y), line, font=fnt, fill=fill)
        y += fnt.size + line_gap
    return y


def rrect(draw, box, radius, fill, outline=None, width=1):
    box = [int(round(v)) for v in box]
    draw.rounded_rectangle(box, radius=int(round(radius)), fill=fill, outline=outline,
                           width=max(1, int(round(width))))


def gradient(w, h, top, bottom):
    img = Image.new("RGB", (w, h), top)
    d = ImageDraw.Draw(img)
    t = tuple(int(top[i:i + 2], 16) for i in (1, 3, 5))
    b = tuple(int(bottom[i:i + 2], 16) for i in (1, 3, 5))
    for y in range(h):
        k = y / max(1, h - 1)
        d.line([(0, y), (w, y)], fill=tuple(int(t[i] * (1 - k) + b[i] * k) for i in range(3)))
    return img


def avocado_icon(draw, x, y, size):
    draw.ellipse([x + size * 0.18, y, x + size * 0.82, y + size], fill="#33691E")
    draw.ellipse([x + size * 0.28, y + size * 0.25, x + size * 0.72, y + size * 0.9], fill="#F1F8E9")
    draw.ellipse([x + size * 0.41, y + size * 0.46, x + size * 0.59, y + size * 0.68], fill="#5D4037")


def bullet_list(draw, x, y, items, max_width, size=13.5, gap=7, measure=False):
    fnt = font(size)
    for item in items:
        if not measure:
            draw.ellipse([x, y + 6, x + 6, y + 12], fill=LEAF)
        y = text_block(draw, x + 14, y, item, fnt, ON_SURFACE, max_width - 14, measure=measure)
        y += gap
    return y


def stat_tile(draw, x, y, w, value, caption):
    h = 74
    rrect(draw, [x, y, x + w, y + h], 18, SURFACE, outline="#E8EAE0")
    fnt = font(21, bold=True)
    tw = draw.textlength(value, font=fnt)
    # shrink long values so that "150–200 г" fits
    while tw > w - 20 and fnt.size > 13:
        fnt = font(fnt.size - 1, bold=True)
        tw = draw.textlength(value, font=fnt)
    draw.text((x + 12, y + 12), value, font=fnt, fill=LEAF)
    text_block(draw, x + 12, y + 44, caption, font(10.5), MUTED, w - 20)


def card(draw, x0, y0, x1, y1, radius=24, fill=SURFACE):
    rrect(draw, [x0, y0, x1, y1], radius, fill, outline="#E8EAE0")


# ------------------------------------------------------------------ home screen
def render_home():
    facts = [
        "Калия больше, чем в банане: 485 мг против 358 мг на 100 г.",
        "Около 15 г жиров на 100 г, из них большая часть — полезные мононенасыщенные кислоты (олеиновая).",
        "6,7 г клетчатки на 100 г — примерно четверть суточной нормы.",
        "Есть витамины K, E, C, B6, фолат, магний и калий.",
        "Углеводов мало (около 8,5 г на 100 г), из них почти половина — клетчатка.",
        "Авокадо — ягода с одной крупной косточкой; зреет уже после сбора.",
        "Спелый плод хранится в холодильнике 2–3 дня, незрелый — 2–4 дня при комнатной температуре.",
        "Кожура и косточка несъедобны — в пищу идёт только мякоть.",
    ]
    img = gradient(W, 2000, "#F1F6E7", "#F7F6EF")
    d = ImageDraw.Draw(img)
    y = 22
    # header
    d.ellipse([PAD, y, PAD + 46, y + 46], fill=LEAF_LIGHT)
    avocado_icon(d, PAD + 7, y + 8, 32)
    d.text((PAD + 58, y + 2), "Спелость авокадо", font=font(20, True), fill=ON_SURFACE)
    d.text((PAD + 58, y + 27), "Определение стадии по фото", font=font(11.5), fill=MUTED)
    y += 64
    # hero
    rrect(d, [PAD, y, W - PAD, y + 132], 28, "#E9F1DC")
    y_end = text_block(d, PAD + 20, y + 18, "Сфотографируйте авокадо — приложение подскажет, готово ли оно к еде",
                       font(15, True), ON_SURFACE, 220)
    d.text((PAD + 20, y_end + 6), "Незрелое · Спелое · Перезрелое", font=font(11), fill=MUTED)
    avocado_icon(d, W - PAD - 100, y + 18, 96)
    y += 132 + 22
    # three stages
    d.text((PAD, y), "Три стадии", font=font(16, True), fill=ON_SURFACE)
    y += 28
    tw = (W - 2 * PAD - 20) // 3
    for i, (title, sub, color) in enumerate((("Незрелое", "светло-зелёное", UNRIPE),
                                             ("Спелое", "тёмно-зелёное", RIPE),
                                             ("Перезрелое", "почти чёрное", OVERRIPE))):
        x = PAD + i * (tw + 10)
        stat_card = 92
        rrect(d, [x, y, x + tw, y + stat_card], 20, SURFACE, outline="#E8EAE0")
        d.ellipse([x + 12, y + 14, x + 24, y + 26], fill=color)
        tf = font(12.5, True)
        while d.textlength(title, font=tf) > tw - 20 and tf.size > 9:
            tf = font(tf.size - 1, True)
        d.text((x + 12, y + 36), title, font=tf, fill=ON_SURFACE)
        sf = font(10.5)
        while d.textlength(sub, font=sf) > tw - 20 and sf.size > 8:
            sf = font(sf.size - 1)
        d.text((x + 12, y + 56), sub, font=sf, fill=MUTED)
    y += 92 + 26
    # buttons
    rrect(d, [PAD, y, W - PAD, y + 56], 18, LEAF)
    label = "Сделать фото"
    lw = d.textlength(label, font=font(14, True))
    d.text(((W - lw) / 2 + 12, y + 18), label, font=font(14, True), fill="white")
    d.ellipse([(W - lw) / 2 - 16, y + 18, (W - lw) / 2 - 2, y + 32], outline="white", width=2)
    y += 56 + 10
    rrect(d, [PAD, y, W - PAD, y + 56], 18, None, outline="#9AA595", width=1.5)
    label = "Выбрать из галереи"
    lw = d.textlength(label, font=font(14, True))
    d.text(((W - lw) / 2 + 12, y + 18), label, font=font(14, True), fill=LEAF)
    d.rectangle([(W - lw) / 2 - 18, y + 17, (W - lw) / 2 - 4, y + 31], outline=LEAF, width=2)
    y += 56 + 28
    # nutrition
    d.text((PAD, y), "Пищевая ценность", font=font(16, True), fill=ON_SURFACE)
    y += 28
    tw = (W - 2 * PAD - 20) // 3
    for i, (value, cap) in enumerate((("160", "ккал на 100 г"), ("150–200 г", "средний вес плода"), ("≈ 200", "ккал в одном плоде"))):
        stat_tile(d, PAD + i * (tw + 10), y, tw, value, cap)
    y += 74 + 12
    # facts card: measure first, draw the card background, then the content
    top = y
    inner_x = PAD + 18
    inner_w = W - 2 * PAD - 36
    note = ("Данные на 100 г мякоти (USDA FoodData Central). В одном среднем плоде "
            "≈ 170–220 ккал съедобной части.")
    ty = top + 18 + 30
    for item in facts:
        ty = bullet_list(d, inner_x, ty, [item], inner_w, size=12.5, gap=5, measure=True)
    ty += 4
    ty = text_block(d, inner_x, ty, note, font(10.5), MUTED, inner_w, measure=True)
    ty += 16
    card(d, PAD, top, W - PAD, ty)
    d.rounded_rectangle([PAD, top, W - PAD, ty], radius=24, outline="#E8EAE0", width=1)
    ty = top + 18
    d.text((inner_x, ty), "Полезные факты", font=font(16, True), fill=ON_SURFACE)
    ty += 30
    for item in facts:
        ty = bullet_list(d, inner_x, ty, [item], inner_w, size=12.5, gap=5)
    ty += 4
    ty = text_block(d, inner_x, ty, note, font(10.5), MUTED, inner_w)
    ty += 16
    y = ty + 22
    y = text_block(d, PAD, y, "Работает офлайн: фото не покидает устройство. Сначала нейросеть проверяет, что на фото именно авокадо, затем определяет стадию зрелости. Точность на тестовой выборке Fruits-360 — 100% (1017 фото).",
                   font(11), MUTED, W - 2 * PAD)
    y += 20
    return img.crop((0, 0, W, y))


# ---------------------------------------------------------------- result screen
def confidence_bar(d, x, y, w, label, value, color, highlighted):
    fnt_label = font(13, bold=highlighted)
    fnt_pct = font(13, bold=highlighted)
    d.text((x, y), label, font=fnt_label, fill=ON_SURFACE if highlighted else MUTED)
    pct = f"{round(value * 100)}%"
    pw = d.textlength(pct, font=fnt_pct)
    d.text((x + w - pw, y), pct, font=fnt_pct, fill=color if highlighted else MUTED)
    y += 20
    rrect(d, [x, y, x + w, y + 10], 5, "#EDEFE4")
    rrect(d, [x, y, x + max(10, w * value), y + 10], 5, color)
    return y + 10


def render_result(photo_path: str, stage: str, probs: dict, confidence: float,
                  avocado_p: float, elapsed_s: float, advice: list[str], low_conf=False):
    colors = {"Незрелое": UNRIPE, "Спелое": RIPE, "Перезрелое": OVERRIPE}
    hints = {"Незрелое": "Ещё не готово", "Спелое": "Готово к еде", "Перезрелое": "Лучше съесть сегодня"}
    color = colors[stage]
    img = gradient(W, 1500, "#F1F6E7", "#F7F6EF")
    d = ImageDraw.Draw(img)
    y = 20
    # top bar
    d.line([(PAD + 4, y + 6), (PAD + 18, y + 22)], fill=ON_SURFACE, width=2)
    d.line([(PAD + 18, y + 22), (PAD + 4, y + 38)], fill=ON_SURFACE, width=2)
    d.text((PAD + 34, y + 8), "Результат", font=font(20, True), fill=ON_SURFACE)
    y += 58
    # photo
    photo_box = W - 2 * PAD
    rrect(d, [PAD, y, W - PAD, y + 360], 28, MINT)
    photo = Image.open(photo_path).convert("RGB").resize((photo_box, photo_box), Image.BICUBIC)
    mask = Image.new("L", (photo_box, photo_box), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, photo_box, photo_box], radius=28, fill=255)
    img.paste(photo, (PAD, y + 2), mask)
    y += 360 + 16
    # main card: height is deterministic (header 66 + 42 per probability bar + 6)
    top = y
    ix = PAD + 18
    iw = W - 2 * PAD - 36
    ty = top + 18
    bottom = top + 18 + 66 + 42 * len(probs) + 6
    card(d, PAD, top, W - PAD, bottom)
    d.rounded_rectangle([PAD, top, W - PAD, bottom], radius=24, outline="#E8EAE0", width=1)
    d.ellipse([ix, ty, ix + 50, ty + 50], fill=color)
    d.ellipse([ix + 19, ty + 19, ix + 31, ty + 31], fill="#FFFFFF")
    d.text((ix + 62, ty + 1), stage, font=font(22, True), fill=color)
    d.text((ix + 62, ty + 30), hints[stage], font=font(13), fill=MUTED)
    pct = f"{round(confidence * 100)}%"
    d.text((ix + iw - d.textlength(pct, font=font(20, True)), ty + 12), pct, font=font(20, True), fill=color)
    ty += 66
    for name, value in probs.items():
        ty = confidence_bar(d, ix, ty, iw, name, value, colors[name], name == stage) + 12
    ty = bottom
    y = ty + 14
    # advice card: measure, draw the card background, then the content
    top = y
    iy = top + 16 + 30
    for item in advice:
        iy = bullet_list(d, ix, iy, [item], iw, size=13, gap=5, measure=True)
    bottom = iy + 6
    card(d, PAD, top, W - PAD, bottom)
    d.rounded_rectangle([PAD, top, W - PAD, bottom], radius=24, outline="#E8EAE0", width=1)
    ty = top + 16
    d.text((ix, ty), "Что делать", font=font(16, True), fill=ON_SURFACE)
    ty += 30
    ty = bullet_list(d, ix, ty, advice, iw, size=13, gap=5)
    y = bottom + 16
    y = text_block(d, PAD, y, "Оценка по фотографии не заменяет проверку: плодоножка под шапочкой должна легко отделяться, а мякоть — слегка пружинить при нажатии.",
                   font(11), MUTED, W - 2 * PAD)
    y += 8
    d.text((PAD, y), f"Это авокадо: {round(avocado_p * 100)}% · анализ {elapsed_s:.2f} с".replace(".", ","),
           font=font(11), fill=MUTED)
    y += 20
    # buttons
    rrect(d, [PAD, y, W - PAD, y + 54], 18, LEAF)
    label = "Проверить другое фото"
    lw = d.textlength(label, font=font(14, True))
    d.text(((W - lw) / 2 + 10, y + 17), label, font=font(14, True), fill="white")
    y += 54 + 10
    rrect(d, [PAD, y, W - PAD, y + 54], 18, None, outline="#9AA595", width=1.5)
    label = "На главную"
    lw = d.textlength(label, font=font(14, True))
    d.text(((W - lw) / 2 + 10, y + 17), label, font=font(14, True), fill=LEAF)
    y += 54 + 18
    return img.crop((0, 0, W, y))


def render_not_avocado(photo_path: str, avocado_p: float, elapsed_s: float):
    img = gradient(W, 1300, "#F1F6E7", "#F7F6EF")
    d = ImageDraw.Draw(img)
    y = 20
    d.line([(PAD + 4, y + 6), (PAD + 18, y + 22)], fill=ON_SURFACE, width=2)
    d.line([(PAD + 18, y + 22), (PAD + 4, y + 38)], fill=ON_SURFACE, width=2)
    d.text((PAD + 34, y + 8), "Результат", font=font(20, True), fill=ON_SURFACE)
    y += 58
    photo_box = W - 2 * PAD
    rrect(d, [PAD, y, W - PAD, y + 360], 28, MINT)
    photo = Image.open(photo_path).convert("RGB").resize((photo_box, photo_box), Image.BICUBIC)
    mask = Image.new("L", (photo_box, photo_box), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, photo_box, photo_box], radius=28, fill=255)
    img.paste(photo, (PAD, y + 2), mask)
    y += 360 + 16

    top = y
    ix = PAD + 18
    iw = W - 2 * PAD - 36
    tips = [
        "В кадре должен быть целый плод авокадо целиком.",
        "Фотографируйте при дневном свете на однотонном фоне.",
        "Не подойдут скриншоты, рисунки, упаковка без плода и сильно размытые снимки.",
        "Если плод тёмный и сливается с фоном, положите его на светлую поверхность.",
    ]
    warn_h = 74
    # measure the card first: header 66 + warning 74 + 16 + title 26 + bullets + 8
    ty = top + 18 + 66 + warn_h + 16 + 26
    for item in tips:
        ty = bullet_list(d, ix, ty, [item], iw, size=12.5, gap=5, measure=True)
    bottom = ty + 8
    card(d, PAD, top, W - PAD, bottom)
    d.rounded_rectangle([PAD, top, W - PAD, bottom], radius=24, outline="#E8EAE0", width=1)
    ty = top + 18
    d.ellipse([ix, ty, ix + 50, ty + 50], fill="#FBE4E1")
    # "search off" glyph: circle + slash
    d.ellipse([ix + 15, ty + 13, ix + 31, ty + 29], outline=ERROR, width=2)
    d.line([(ix + 29, ty + 27), (ix + 38, ty + 36)], fill=ERROR, width=3)
    d.line([(ix + 12, ty + 38), (ix + 38, ty + 12)], fill=ERROR, width=2)
    d.text((ix + 62, ty + 2), "Похоже, это не авокадо", font=font(19, True), fill=ERROR)
    d.text((ix + 62, ty + 30), "Нейросеть не нашла авокадо на фото", font=font(12.5), fill=MUTED)
    ty += 66
    # warning block
    rrect(d, [ix, ty, ix + iw, ty + warn_h], 16, "#FFF3D6")
    d.polygon([(ix + 14, ty + 28), (ix + 24, ty + 10), (ix + 34, ty + 28)], fill=WARNING)
    d.text((ix + 22, ty + 14), "!", font=font(11, True), fill="white")
    text_block(d, ix + 44, ty + 12,
               f"Уверенность, что на фото авокадо, — всего {round(avocado_p * 100)}% (порог {THR_PCT}%). Стадия зрелости не определяется.",
               font(11), WARNING, iw - 54)
    ty += warn_h + 16
    tf = font(14.5, True)
    while d.textlength("Как снять, чтобы приложение узнало авокадо", font=tf) > iw and tf.size > 9:
        tf = font(tf.size - 1, True)
    d.text((ix, ty), "Как снять, чтобы приложение узнало авокадо", font=tf, fill=ON_SURFACE)
    ty += 26
    ty = bullet_list(d, ix, ty, tips, iw, size=12.5, gap=5)
    ty += 8
    y = bottom + 14
    d.text((PAD, y), f"На фото не авокадо · анализ {elapsed_s:.2f} с".replace(".", ","), font=font(11), fill=MUTED)
    y += 20
    rrect(d, [PAD, y, W - PAD, y + 54], 18, LEAF)
    label = "Проверить другое фото"
    lw = d.textlength(label, font=font(14, True))
    d.text(((W - lw) / 2 + 10, y + 17), label, font=font(14, True), fill="white")
    y += 54 + 10
    rrect(d, [PAD, y, W - PAD, y + 54], 18, None, outline="#9AA595", width=1.5)
    label = "На главную"
    lw = d.textlength(label, font=font(14, True))
    d.text(((W - lw) / 2 + 10, y + 17), label, font=font(14, True), fill=LEAF)
    y += 54 + 18
    return img.crop((0, 0, W, y))


def compose(panels: list[tuple[Image.Image, str]], out_name: str, fig_w_in: float = 12.6):
    tmp_dir = FIG / "_tmp"
    tmp_dir.mkdir(exist_ok=True)
    paths = []
    for i, (im, caption) in enumerate(panels):
        p = tmp_dir / f"panel_{i}.png"
        im.save(p)
        paths.append((p, caption))
    max_h = max(im.height for im, _ in panels)
    fig, axes = plt.subplots(1, len(panels), figsize=(fig_w_in, fig_w_in * max_h / (W * len(panels)) + 0.85))
    for ax, (p, caption) in zip(axes, paths):
        ax.imshow(Image.open(p))
        ax.axis("off")
        ax.set_title(caption, fontsize=10, pad=6)
    fig.suptitle("Макеты экранов приложения (отрисованы по фактической вёрстке Compose; устройство/эмулятор в среде сборки отсутствуют)",
                 fontsize=10.5, y=0.995)
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.015, top=0.90, wspace=0.05)
    fig.savefig(FIG / out_name, facecolor="#EFEFEA")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=r"C:\TEMP\opencode\data")
    args = parser.parse_args()
    data = Path(args.data)

    home = render_home()

    ripe_img = data / "fruits-360" / "Test" / "Avocado 1" / "45_100.jpg"
    over_img = data / "fruits-360" / "Test" / "Avocado Black 1" / "r0_103_100.jpg"
    unripe_img = data / "fruits-360" / "Test" / "Avocado Green 1" / "r0_103_100.jpg"
    apple_img = data / "fruits-360-other" / "Test" / "Apple Granny Smith 1" / "r0_0_100.jpg"
    if not apple_img.exists():
        apple_img = sorted((data / "fruits-360-other" / "Test" / "Apple Granny Smith 1").glob("*.jpg"))[0]
    dog_img = sorted((data / "imagenette2-160" / "val" / "n02102040").glob("*.JPEG"))[0]

    result_ripe = render_result(
        str(ripe_img), "Спелое",
        {"Незрелое": 0.0002, "Спелое": 0.9906, "Перезрелое": 0.0092}, 0.9906, 0.991, 0.42,
        ["Идеально для тостов, салатов и гуакамоле.", "В холодильнике сохранится 2–3 дня.",
         "Нарезанное авокадо сбрызните лимоном."],
    )
    result_over = render_result(
        str(over_img), "Перезрелое",
        {"Незрелое": 0.0001, "Спелое": 0.0034, "Перезрелое": 0.9965}, 0.9965, 0.997, 0.40,
        ["Съешьте сегодня — дольше хранить не стоит.", "Мягкая мякоть подойдёт для гуакамоле или смузи.",
         "Проверьте, нет ли тёмных и кислых участков."],
    )
    not_avocado = render_not_avocado(str(apple_img), 0.0004, 0.31)
    not_avocado_dog = render_not_avocado(str(dog_img), 0.045, 0.29)

    compose([(home, "Главный экран: стадии, кнопки, пищевая ценность"), (result_ripe, "Результат: «Спелое»"),
             (result_over, "Результат: «Перезрелое»")], "fig_ui_home_result.png", fig_w_in=12.6)
    compose([(not_avocado, "Ошибка: на фото яблоко"), (not_avocado_dog, "Ошибка: на фото собака"),
             (result_ripe, "Для сравнения: «Спелое»")], "fig_ui_not_avocado.png", fig_w_in=12.6)
    # keep single panels too
    home.save(FIG / "screen_home.png")
    result_ripe.save(FIG / "screen_result_ripe.png")
    result_over.save(FIG / "screen_result_overripe.png")
    not_avocado.save(FIG / "screen_not_avocado_apple.png")
    not_avocado_dog.save(FIG / "screen_not_avocado_dog.png")
    print("mockups written to", FIG)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
