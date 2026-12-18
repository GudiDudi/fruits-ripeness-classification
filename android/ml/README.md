# Модели: обучение, проверка и экспорт

Скрипты полностью воспроизводят пайплайн из
[GudiDudi/fruits-ripeness-classification](https://github.com/GudiDudi/fruits-ripeness-classification)
и добавляют экспорт в TensorFlow Lite, гейт «авокадо / не авокадо» и финальную проверку
для мобильного приложения версии 1.2.

| Файл | Назначение |
|---|---|
| `download_dataset.py` | скачивает только 5 классов авокадо из Fruits-360 (100×100), ~18 МБ |
| `download_negatives.py` | скачивает другие 20 классов Fruits-360 (полный tarball ветки, извлекаются только нужные `Training`/`Test`) и ImageNette2-160 |
| `train_model.py` | модель зрелости: MobileNetV2 224×224 (baseline + H1 fine-tune), оценка, экспорт `.keras` и `.tflite` |
| `train_gate.py` | гейт «авокадо / не авокадо»: MobileNetV2 160×160 на авокадо + композитах против других фруктов, ImageNette, синтетики и композитов; выбор порога на валидации (Keras), экспорт `.keras` и `.tflite` |
| `evaluate_gate_tflite.py` | оценка экспортированного TFLite-гейта (float16) с препроцессингом приложения; выбор порога по выходам TFLite и запись итогового `gate_metrics.json` (Keras-метрики сохраняются в `gate_metrics_keras.json`) |
| `verify_final.py` | финальная проверка: метрики каскада, новые композиты на невиданных фонах, устойчивость к 10 искажениям, время обработки, сценарии некорректного ввода |
| `evaluate_tflite.py` | оценка TFLite-модели стадии на официальном Test (препроцессинг как в приложении) |
| `predict.py` | проверка модели стадии на одном изображении через TFLite-интерпретатор |
| `diagnose_gate.py` | диагностика гейта: распределение `P(авокадо)` по классам негативов (использовалась при разборе проблемы неполных негативов) |
| `model/` | артефакты моделей: `avocado_ripeness.keras|tflite`, `avocado_gate.keras|tflite` |

## Артефакты в `ml/`

| Файл | Что внутри |
|---|---|
| `labels.txt` | порядок классов стадии: `unripe`, `ripe`, `overripe` |
| `gate_labels.txt` | порядок классов гейта: `avocado`, `other` |
| `metrics.json` | метрики модели зрелости (frozen / fine-tuned / test) и матрица ошибок |
| `tflite_test_metrics.json` | метрики TFLite-модели стадии на Test (препроцессинг как в приложении) |
| `history_head.json` | история обучения головы модели зрелости (8 эпох) |
| `gate_metrics.json` | метрики TFLite-гейта (float16, препроцессинг приложения) по выборкам, `chosen_threshold = 0.27`, согласованность TFLite/Keras |
| `gate_metrics_keras.json` | Keras-метрики гейта после обучения (`chosen_threshold = 0.305`) — резервная копия, сохраняется `evaluate_gate_tflite.py` |
| `history_gate.json` | история обучения гейта: `head` (4 эпохи) и `finetune` (3 эпохи) |
| `final_verification.json` | итоги `verify_final.py`: каскад, новые примеры, устойчивость, время, ошибки ввода |
| `machine_info.json` | характеристики компьютера, на котором выполнялись обучение и замеры |
| `model/avocado_ripeness.*` | модель стадии `.keras` / `.tflite` |
| `model/avocado_gate.*` | гейт `.keras` / `.tflite` |

## Запуск

```bash
python -m venv venv
venv\Scripts\pip install tensorflow==2.22.0 pillow scikit-learn numpy matplotlib reportlab python-pptx
# или: python3 -m venv venv && venv/bin/pip install tensorflow pillow scikit-learn numpy matplotlib reportlab python-pptx

python download_dataset.py                      # путь по умолчанию: C:\TEMP\opencode\data\fruits-360
python download_negatives.py                    # → fruits-360-other (~11 тыс. файлов) и imagenette2-160
python train_model.py --data <data> --out model_out
python train_gate.py --data <data> --out model_out --head-epochs 4 --finetune-epochs 3 --unfreeze 40
python evaluate_gate_tflite.py --data <data> --out model_out   # TFLite-метрики гейта и порог для приложения
python verify_final.py --data <data> --out model_out
python predict.py photo.jpg --model model_out/avocado_ripeness.tflite
```

Пути по умолчанию — `C:\TEMP\opencode\data` и `C:\TEMP\opencode\model_out`.

## Что происходит в `train_model.py`

1. Собирает таблицу изображений по `CLASS_MAP`: `Avocado Green 1` → `unripe`;
   `Avocado 1`, `Avocado 2` → `ripe`; `Avocado Black 1`, `Avocado Black 2` → `overripe`.
2. Удаляет точные дубликаты по sha256 (в датасете одна пара).
3. Делит официальный `Training` на train/validation 85/15, `random_state=42`,
   стратифицированно; официальный `Test` не трогает.
4. Собирает модель: аугментации (flip/rotation/zoom) → Rescaling(1/255) →
   MobileNetV2 (ImageNet, заморожена) → GAP → Dropout(0.2) → Dense(3, softmax).
5. Обучает голову (8 эпох), затем H1: размораживает верхние 30 слоёв (lr=1e-5, 4 эпохи).
6. Строит инференс-граф без аугментаций, проверяет совпадение предсказаний,
   сохраняет `avocado_ripeness.keras`, `avocado_ripeness.tflite` (float16) и
   `avocado_ripeness_f32.tflite` (эталон).
7. Сверяет выходы TFLite и Keras на батче валидации, пишет `metrics.json`.

## Что происходит в `train_gate.py`

1. Позитивы: train-фото авокадо (2 600) + 1 200 композитов «вырезанный плод на случайном фоне
   ImageNette train».
2. Негативы: все 20 других классов Fruits-360 (официальный `Training`, стратифицированно
   85/15 → 7 026 train и 1 240 validation), 1 200 композитов других фруктов, 2 400 фото
   ImageNette train, 100 синтетических шаблонов (заливки, градиенты, шум, прямоугольники).
   Официальный `Test` других фруктов (2 753) и 200 фото ImageNette `val` в обучении не участвуют.
3. Композиты строятся один раз и кешируются в `<data>/composites/{avocado,other}`; синтетика — в
   `<data>/synthetic-negatives`. Композиты в тесте/проверке на новых примерах строятся заново из
   тестовых фото на фонах ImageNette `val` (случайные зёрна 777 / 778).
4. Модель: аугментации (flip, rotation, zoom, brightness, contrast) → Rescaling(1/255) →
   MobileNetV2 160×160 (ImageNet) → GAP → Dropout(0.2) → Dense(2, softmax), класс 0 — авокадо.
5. Дисбаланс компенсируется `class_weight` (позитивы ×≈2,82). Голова обучается 4 эпохи с lr 1e-3,
   затем верхние 40 слоёв базы дообучаются 3 эпохи с lr 1e-5. `EarlyStopping` (patience 2) и
   `ModelCheckpoint` по `val_loss` сохраняют лучший чекпоинт обеих фаз; после обучения он загружается.
6. На валидации выбирается порог: максимальный `t`, при котором recall авокадо ≥ 0,99
   (по выходам Keras получается 0,305).
7. Модель экспортируется в `avocado_gate.keras` и `avocado_gate.tflite` (float16), пишутся
   `gate_labels.txt`, `history_gate.json`, `gate_metrics.json` (Keras-метрики).
8. Затем `evaluate_gate_tflite.py` прогоняет экспортированный TFLite-гейт (именно он стоит в
   приложении) через препроцессинг приложения, заново подбирает порог по выходам TFLite
   (float16 сдвигает вероятности до ~0,005, поэтому порог становится 0,27) и перезаписывает
   `gate_metrics.json` итоговыми метриками; Keras-метрики сохраняются в `gate_metrics_keras.json`.
   Этот файл читают `verify_final.py` (порог) и скрипты отчёта.

## Что проверяет `verify_final.py`

- метрики гейта на отложенных выборках (TFLite float16, порог берётся из `gate_metrics.json`);
- каскад целиком: avocado Test (1017) и все негативы (2753 + 200 + 100), объединённая выборка;
- **новые примеры**: 200 свежих композитов авокадо и 200 композитов других фруктов из тестовых
  фото на фонах ImageNette val, которых не было в обучении;
- **устойчивость**: 400 случайных фото авокадо Test под 10 искажениями (поворот ±15°, размытие,
  темнее/светлее, низкий контраст, JPEG q=20, 48×48, ч/б, кроп 70 %);
- **время обработки** на ПК: TFLite-интерпретатор с 4 потоками и XNNPACK (гейт, стадия, каскад,
  препроцессинг), плюс `machine_info.json`;
- **некорректный ввод**: ч/б, RGBA PNG, CMYK JPEG, 16×16, 1200×300, 6000×4000, текстовый файл,
  пустой файл, обрезанный JPEG.

## Подстановка моделей в приложение

```bash
cp model_out/avocado_ripeness.tflite ../app/src/main/assets/
cp model_out/labels.txt ../app/src/main/assets/
cp model_out/avocado_gate.tflite ../app/src/main/assets/
cp model_out/gate_labels.txt ../app/src/main/assets/
```

Порог гейта в приложении: `AvocadoGate.THRESHOLD` должен совпадать с `chosen_threshold` из
`gate_metrics.json` (см. `report/make_mockups.py`, константа `THR_PCT`). Порядок классов в
`labels.txt` — `unripe`, `ripe`, `overripe`; в `gate_labels.txt` — `avocado`, `other`.

## Важный урок по данным

GitHub Tree API для репозитория `fruits-360/fruits-360-100x100` отдаёт **усечённое** дерево
(первые ~78 тыс. файлов). Первая версия `download_negatives.py` из-за этого скачала только
7 из 20 классов других фруктов в `Training` (2 753 файла `Test` пришли полностью). Гейт,
обученный на таком корпусе, давал 17,5 % ложных принятий на других фруктах Test (миндаль 0,90,
бананы 0,70–0,90, голубика 0,82). Скрипт переписан на потоковое скачивание полного tarball
ветки (`codeload.github.com/.../tar.gz/refs/heads/main`) с извлечением только нужных классов;
валидация негативов стала стратифицированной по всем 20 классам.
