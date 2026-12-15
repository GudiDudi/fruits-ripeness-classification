package com.kmbo.avocado.model

/** Стадии зрелости авокадо — порядок совпадает с порядком выходов модели. */
enum class Ripeness(val key: String, val title: String, val shortHint: String) {
    UNRIPE("unripe", "Незрелое", "Ещё не готово"),
    RIPE("ripe", "Спелое", "Готово к еде"),
    OVERRIPE("overripe", "Перезрелое", "Лучше съесть сегодня");

    companion object {
        fun fromKey(key: String): Ripeness =
            entries.firstOrNull { it.key.equals(key, ignoreCase = true) } ?: UNRIPE
    }
}

/** Результат классификации: победивший класс и вероятности всех трёх стадий. */
data class Prediction(
    val best: Ripeness,
    val confidence: Float,
    val probabilities: Map<Ripeness, Float>,
)
