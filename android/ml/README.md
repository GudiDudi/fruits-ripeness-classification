# Модель: обучение и экспорт

Скрипты полностью воспроизводят пайплайн из
[GudiDudi/fruits-ripeness-classification](https://github.com/GudiDudi/fruits-ripeness-classification)
и добавляют экспорт в TensorFlow Lite для мобильного приложения.

| Файл | Назначение |
|---|---|
| `download_dataset.py` | скачивает только 5 классов авокадо из Fruits-360 (100×100), ~18 МБ |
| `train_model.py` | обучение MobileNetV2 (baseline + H1 fine-tune), оценка, экспорт `.keras` и `.tflite` |
| `predict.py` | проверка модели на одном изображении через TFLite-интерпретатор |
| `evaluate_tflite.py` | оценка TFLite-модели на официальном Test (препроцессинг как в приложении) |
| `model/` | готовые артефакты: `avocado_ripeness.keras` и `avocado_ripeness.tflite` |

## Запуск

```bash
python -m venv venv
venv\Scripts\pip install tensorflow==2.22.0 pillow scikit-learn   # Windows
# или: python3 -m venv venv && venv/bin/pip install tensorflow pillow scikit-learn

python download_dataset.py --help   # путь по умолчанию: C:\TEMP\opencode\data\fruits-360
python train_model.py --data <путь> --out model_out
python predict.py photo.jpg --model model_out/avocado_ripeness.tflite
```

## Что происходит в `train_model.py`

1. Собирает таблицу изображений по `CLASS_MAP`: `Avocado Green 1` → `unripe`;
   `Avocado 1`, `Avocado 2` → `ripe`; `Avocado Black 1`, `Avocado Black 2` → `overripe`.
2. Удаляет точные дубликаты по sha256 (в датасете одна пара).
3. Делит официальный `Training` на train/validation 85/15, `random_state=42`,
   стратифицированно; официальный `Test` не трогает.
4. Собирает модель: аугментации (flip/rotation/zoom) → Rescaling(1/255) →
   MobileNetV2 (ImageNet, заморожена) → GAP → Dropout(0.2) → Dense(3, softmax).
5. Обучает голову, затем H1: размораживает верхние 30 слоёв (lr=1e-5).
6. Строит инференс-граф без аугментаций, проверяет совпадение предсказаний,
   сохраняет `avocado_ripeness.keras`, `avocado_ripeness.tflite` (float16) и
   `avocado_ripeness_f32.tflite` (эталон).
7. Сверяет выходы TFLite и Keras на батче валидации, пишет `metrics.json`.

## Подстановка модели в приложение

```bash
cp model_out/avocado_ripeness.tflite ../app/src/main/assets/
cp model_out/labels.txt ../app/src/main/assets/
```

Порядок классов в `labels.txt` должен соответствовать порядку выходов модели:
`unripe`, `ripe`, `overripe`.
