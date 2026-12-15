# Спелость авокадо — Android-приложение

Мобильное приложение для определения стадии зрелости авокадо по фотографии.
Развитие НИР-проекта [GudiDudi/fruits-ripeness-classification](https://github.com/GudiDudi/fruits-ripeness-classification)
(этап 05 «Локальное приложение»).

<p align="center">
  <b>unripe</b> (незрелое) · <b>ripe</b> (спелое) · <b>overripe</b> (перезрелое)
</p>

## Что умеет

- 📷 Съёмка авокадо камерой устройства или выбор фото из галереи (Android Photo Picker).
- 🧠 Локальный инференс нейросети MobileNetV2 через TensorFlow Lite — фото **не покидает устройство**, интернет не нужен.
- 📊 Показывает вероятности всех трёх стадий, а при уверенности ниже 60 % предупреждает о ненадёжном результате.
- 💡 Даёт практический совет: сколько дозревать, как хранить, что приготовить.
- 🌙 Material 3, русский интерфейс, тёмная тема не ломается (используется светлая схема бренда).

## Модель

| Параметр | Значение |
|---|---|
| Архитектура | MobileNetV2 (ImageNet) + GAP + Dropout(0.2) + Dense(3, softmax) |
| Вход | 224×224×3, RGB, значения 0…255 (нормализация 1/255 внутри модели) |
| Выход | 3 вероятности: `unripe`, `ripe`, `overripe` |
| Формат на устройстве | TFLite, float16-квантование |
| Обучение | Fruits-360 (100×100), 5 классов авокадо → 3 стадии, split как в исходном репозитории |
| Дообучение | H1: fine-tune верхних 30 слоёв, lr=1e-5 |

Метрики и confusion matrix — в [`ml/metrics.json`](ml/metrics.json) и в разделе «Результаты» ниже.

## Структура

```
app/src/main/java/com/kmbo/avocado/
  MainActivity.kt              точка входа, edge-to-edge
  ui/AvocadoApp.kt             навигация между экранами
  ui/HomeScreen.kt             главный экран
  ui/CameraScreen.kt           CameraX: превью, рамка, съёмка, разрешение
  ui/ResultScreen.kt           результат, вероятности, советы
  ui/MainViewModel.kt          состояние анализа, корутины
  ui/components/Components.kt  общие элементы и иллюстрация
  ui/theme/Theme.kt            цвета, типографика, формы
  ml/AvocadoClassifier.kt      TFLite-интерпретатор и препроцессинг
  ml/BitmapLoader.kt           декодирование, EXIF-поворот, даунскейл
  model/Prediction.kt          доменные модели
app/src/main/assets/
  avocado_ripeness.tflite      модель
  labels.txt                   порядок классов
ml/                            скрипты обучения и экспорта модели
```

## Сборка

Требования: JDK 17+, Android SDK 35, интернет для зависимостей.

```bash
./gradlew assembleDebug
# APK: app/build/outputs/apk/debug/app-debug.apk
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

Готовые APK — в [релизе v1.1](https://github.com/GudiDudi/fruits-ripeness-classification/releases/tag/v1.1)
и в папке [`dist/`](dist):

| Файл | Размер | Что внутри |
|---|---|---|
| `avocado-ripeness-1.1.apk` | ~23 МБ | release-сборка (arm64-v8a + armeabi-v7a), подпись debug-ключом |
| `avocado-ripeness-1.1-debug.apk` | ~30 МБ | debug-сборка |

Release-сборка подписана debug-ключом — это демонстрационный вариант,
для публикации в магазине замените `signingConfig` на собственный keystore.

## История изменений

- **1.1** — исправлена загрузка фото: при чтении размеров через
  `BitmapFactory` с `inJustDecodeBounds = true` метод `decodeStream` всегда
  возвращает `null`, и приложение ошибочно сообщало «Не удалось открыть
  изображение» на любой фотографии.
- **1.0** — первый выпуск.

## Как воспроизвести модель

```bash
python download_dataset.py          # только 5 классов авокадо Fruits-360 (~18 МБ)
python train_model.py               # обучение + экспорт TFLite
cp model_out/avocado_ripeness.tflite ../avocado-ripeness-android/app/src/main/assets/
```

Скрипты в папке [`ml/`](ml) — копия того, что использовалось для сборки этой
версии приложения.

## Результаты

Обучение на CPU (12 потоков): 8 эпох головы + 4 эпохи fine-tune, ~25 минут.

| Проверка | Изображений | Accuracy | Macro-F1 |
|---|---|---|---|
| Validation, замороженная база | 459 | 0.998 | 0.998 |
| Validation, после fine-tune (H1) | 459 | **1.000** | **1.000** |
| Официальный Test | 1017 | **1.000** | **1.000** |
| Test через TFLite (препроцессинг как в приложении) | 1017 | **1.000** | **1.000** |

- Совпадение предсказаний TFLite и Keras на батче валидации — 100 %.
- Полные отчёты: [`ml/metrics.json`](ml/metrics.json), [`ml/tflite_test_metrics.json`](ml/tflite_test_metrics.json),
  история обучения — [`ml/history_head.json`](ml/history_head.json).
- Единственная ошибка замороженной базы (unripe → overripe) исчезла после fine-tune,
  как и в исходном исследовании.

> Идеальные метрики объяснимы природой Fruits-360: это студийные кадры серийной
> съёмки одного и того же плода, поэтому тест почти не отличается от train.
> На реальных бытовых фото ожидается заметно более скромная точность — см. «Ограничения».

## Ограничения

- Обучение на студийных фото Fruits-360: белый фон, один плод в кадре. На
  «бытовых» снимках с пёстрым фоном точность может быть ниже — приложение
  предупреждает о низкой уверенности.
- Соседние стадии (тёмно-зелёное незрелое ↔ спелое) частично перекрываются.
- Оценка по фото — подсказка, а не гарантия: проверяйте плодоножку и упругость.

## Источники

- Fruits-360: https://www.kaggle.com/datasets/moltean/fruits (зеркало 100×100: https://github.com/fruits-360/fruits-360-100x100)
- MobileNetV2: Sandler et al., 2018
- TensorFlow Lite: https://ai.google.dev/edge/litert
