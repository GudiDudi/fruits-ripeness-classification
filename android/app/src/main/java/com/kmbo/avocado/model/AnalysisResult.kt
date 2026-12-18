package com.kmbo.avocado.model

/**
 * Результат анализа фото:
 *  * [RipenessResult] — на фото авокадо, известна стадия зрелости;
 *  * [NotAvocado] — гейт не нашёл авокадо, стадия не определяется.
 */
sealed interface AnalysisResult {
    /** Вероятность того, что на фото авокадо (выход модели-гейта). */
    val avocadoProbability: Float

    data class RipenessResult(
        val prediction: Prediction,
        override val avocadoProbability: Float,
    ) : AnalysisResult

    data class NotAvocado(
        override val avocadoProbability: Float,
    ) : AnalysisResult
}
