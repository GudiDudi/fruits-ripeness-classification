# Классификация степени зрелости фруктов по изображениям

Учебный проект по классификации изображений · соревнование [kmbo-practic](https://www.kaggle.com/competitions/kmbo-practic)

Автор: **Бахтибеков Артур, Макаров Ярослав  КМБО-24-24**

## О проекте

Классификация стадии зрелости авокадо по фотографии — одна из трёх стадий:
**unripe** (незрелое, зелёное), **ripe** (спелое, тёмно-зелёное), **overripe** (перезревшее, почти чёрное).
Подход — transfer learning на MobileNetV2 с 3-классовой головой (softmax).

- **Датасет:** [Fruits-360](https://www.kaggle.com/datasets/moltean/fruits) (ветка `fruits-360_100x100`, версия 2026.11)
- Классы: `Avocado Green 1` → unripe; `Avocado 1`, `Avocado 2` → ripe; `Avocado Black 1`, `Avocado Black 2` → overripe
- Объём после очистки: 4076 изображений (1 пара sha256-дублей удалена)
- Разбиение: train 2600 / validation 459 / test 1017 (стратифицированно, без утечек)
- Классы несбалансированы (23% / 30% / 47%), поэтому основная метрика — **macro-F1**

## Структура репозитория

```
notebooks/
  02-fruits-ripeness-data.ipynb      # 02: исследование и подготовка данных
  03-fruits-ripeness-baseline.ipynb  # 03: baseline (MobileNetV2, 3 класса)
  04-fruits-ripeness-experiments.ipynb # 04: эксперименты H1–H6 и выбор варианта
  05-fruits-ripeness-field-test.ipynb  # 05: проверка модели на внешних фотографиях
android/                             # 05: Android-приложение, модель TFLite, скрипты
external_test/                       # 05: внешние фото, разметка, дообучение, результаты
deliverables/                        # итоговые файлы проекта (01–05, writeup)
```

Ноутбуки содержат результаты выполнения (outputs). Интерактивные версии на Kaggle:
- [02. Исследование данных](https://www.kaggle.com/code/gusidusi/fruits-ripeness-02-data-investigation)
- [03. Baseline](https://www.kaggle.com/code/gusidusi/fruits-ripeness-03-baseline)
- [04. Эксперименты](https://www.kaggle.com/code/gusidusi/fruits-ripeness-04-experiments)
- [05. Внешняя проверка](https://www.kaggle.com/code/gusidusi/fruits-ripeness-05-field-test)

## Результаты baseline (ноутбук 03)

| Метрика | Значение (validation, 459 изображ.) |
|---|---|
| Accuracy | **0.9956** (457/459) |
| Macro-F1 | **0.9953** |
| Ошибок | 2 / 459 (обе — unripe→overripe) |

Модель: MobileNetV2 (ImageNet) + аугментации (flip/rotation/zoom) + Dropout(0.2) + Dense(3, softmax);
sparse categorical crossentropy, обучение головы 8 эпох (EarlyStopping, лучшая val_accuracy 0.9956), вход 224×224, batch 32, Adam(1e-3).

## Эксперименты (ноутбук 04)

Сравнение на единой validation (459 изображений), обучение только по train, правило выбора: максимум macro-F1 → accuracy → более ранний вариант.

| Вариант | Изменение | Accuracy | Macro-F1 | Ошибок |
|---|---|---|---|---|
| baseline (повторное обучение в 04) | — | 0.998 | 0.998 | 1 |
| H1 | fine-tune верхних 30 слоёв (lr 1e-5) | **1.000** | **1.000** | **0** |
| H2 | RandomContrast(0.2) + 15 эпох | 0.996 | 0.995 | 2 |
| H3 | balanced class weights | 1.000 | 1.000 | 0 |
| H4 | H1+H2 | 1.000 | 1.000 | 0 |
| H5 | H1+H3 | 1.000 | 1.000 | 0 |
| H6 | H1+H2+H3 | 1.000 | 1.000 | 0 |

**Выбран H1** (fine-tune верхних 30 слоёв MobileNetV2, lr 1e-5, 5 эпох): исправил единственную ошибку повторно обученной модели baseline в ноутбуке 04. Несколько вариантов получили такой же результат; H1 выбран по указанному выше правилу. Итоговая модель `final_model.keras` + `predict.py` + `experiments.csv` — в outputs ноутбука 04 на Kaggle; предсказания воспроизводятся при повторной загрузке.

## Мобильное приложение (этап 05)

Android-приложение «Спелость авокадо» — в папке [`android/`](android/).
Определяет стадию зрелости по фото, работает офлайн: фото не покидает устройство.

- Kotlin + Jetpack Compose (Material 3), CameraX (съёмка) и Android Photo Picker
  (галерея), инференс — TensorFlow Lite.
- Модель: MobileNetV2 (конфигурация H1, обученная отдельно для приложения), экспорт в TFLite float16;
  вход 224×224 RGB, нормализация 1/255 внутри графа, выход — вероятности
  `unripe/ripe/overripe`.
- Готовые APK: [релиз v1.2](https://github.com/GudiDudi/fruits-ripeness-classification/releases/tag/v1.2)
  (release, ARM) — или файлы в [`android/dist/`](android/dist) для debug-варианта;
  инструкция — [`android/dist/INSTALL.txt`](android/dist/INSTALL.txt).
- Сборка: `cd android && ./gradlew assembleDebug`. Подробности — в
  [`android/README.md`](android/README.md).
- Обучение и экспорт модели воспроизводятся скриптами [`android/ml/`](android/ml/):
  `download_dataset.py`, `train_model.py`, `evaluate_tflite.py`, `predict.py`.

### Результаты классификатора зрелости

| Проверка | Изображений | Accuracy | Macro-F1 |
|---|---|---|---|
| Validation, замороженная база | 459 | 0.998 | 0.998 |
| Validation, после fine-tune (H1) | 459 | 1.000 | 1.000 |
| Официальный Test | 1017 | 1.000 | 1.000 |
| Test через TFLite (препроцессинг как в приложении) | 1017 | 1.000 | 1.000 |

Совпадение предсказаний TFLite и Keras — 100 %. Отчёты: `android/ml/metrics.json`,
`android/ml/tflite_test_metrics.json`. Результат 1017/1017 относится к одному классификатору зрелости.
Полная цепочка v1.2 с предварительным детектором авокадо дала 1015/1017 на том же наборе;
это проверка на ПК, не запуск APK на телефоне. Подробнее: [Android README](android/README.md).

## Проверка на внешних фотографиях

Для полевого теста использовали 72 фотографии авокадо с Wikimedia Commons ([external_test](external_test/)).
Предварительная проверка в ноутбуке 05 дала 38/72 по меткам, полученным из описаний фотографий.
После ручной разметки осталось 64 однозначно оценённых снимка; 8 неоднозначных исключили.
В отдельной проверке модель совпала с ручной разметкой на 31 из 64 снимков (48,4%, macro-F1 0,417).
Это согласие с визуальной разметкой, а не проверка зрелости плода по независимому измерению.

В эксперименте с дообучением использовали 5 стратифицированных разбиений: в каждом 51–52 фото для
обучения и 12–13 для проверки. В этом отдельном прогоне исходная модель дала 32/64, а дообученная —
39/64 (50,0% → 60,9%; macro-F1 0,417 → 0,519). Проверочную часть также использовали для выбора эпохи,
поэтому это не независимый тест. Финальный вариант обучили на всех 64 снимках; 50/64 (78,1%) —
результат на обучающих фото. В опубликованный Android APK этот экспериментальный вариант не включён.

Источники: [код кросс-валидации](external_test/finetune_external.py),
[сохранённые результаты](external_test/results/finetune_cv.json) и
[оценка на обучающих фото](external_test/results/finetuned_external_summary.json).

## Deliverables

Все итоговые файлы проекта лежат в папке [`deliverables/`](deliverables/):

| Файл | Что это |
|---|---|
| `deliverables/01.docx` | Постановка задачи, аналоги, метрики, функции системы |
| `deliverables/02.ipynb` | Исследование данных (с результатами выполнения) |
| `deliverables/03.ipynb` | Baseline MobileNetV2 (с результатами выполнения) |
| `deliverables/04.ipynb` | Эксперименты H1–H6 и выбор итогового варианта (с результатами) |
| `deliverables/05.ipynb` | Проверка модели на внешних фотографиях (полевой тест) |
| `deliverables/writeup_draft.md` | Отчёт по проекту: данные, модель, эксперименты, результаты |

## Как запустить

Ноутбуки выполняются на Kaggle (данные подключаются как `moltean/fruits`).
Локально: Python 3.10+, tensorflow, pandas, matplotlib, Pillow, scikit-learn.

## План

- [x] 01. Постановка задачи и анализ существующих решений
- [x] 02. Исследование и подготовка данных
- [x] 03. Baseline
- [x] 04. Эксперименты и гипотезы
- [x] 05. Локальное приложение — Android-приложение в [`android/`](android/)
- [x] 06. Проверка отдельного классификатора на официальном тесте Fruits-360 — 1017/1017 (accuracy 1.000, macro-F1 1.000)

## Источники

- Fruits-360 dataset: https://www.kaggle.com/datasets/moltean/fruits
- MobileNetV2: Sandler et al., «MobileNetV2: Inverted Residuals and Linear Bottlenecks», 2018
- tf.keras: https://www.tensorflow.org/api_docs
