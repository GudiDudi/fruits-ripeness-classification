package com.kmbo.avocado.ml

import android.content.Context
import android.graphics.Bitmap
import com.kmbo.avocado.model.AnalysisResult

/**
 * Точка входа для распознавания фото. Два последовательных шага:
 *
 *  1. [AvocadoGate] — «на фото авокадо?» (160×160). Если вероятность ниже
 *     [AvocadoGate.THRESHOLD], возвращается [AnalysisResult.NotAvocado]
 *     и стадия зрелости не вычисляется.
 *  2. [RipenessClassifier] — стадия зрелости unripe / ripe / overripe (224×224).
 *
 * Обе модели работают офлайн, внутри приложения, фото никуда не отправляется.
 */
class AvocadoClassifier(context: Context) {

    private val gate = AvocadoGate(context)
    private val ripeness = RipenessClassifier(context)

    val modelInfo: String
        get() = "MobileNetV2 (гейт 160×160) + MobileNetV2 (${ripeness.modelInfo})"

    /** Прогревает интерпретаторы, чтобы первый реальный кадр обрабатывался без задержки. */
    fun warmUp() {
        gate.warmUp()
        ripeness.warmUp()
    }

    fun analyze(bitmap: Bitmap): AnalysisResult {
        val pAvocado = gate.avocadoProbability(bitmap)
        if (pAvocado < AvocadoGate.THRESHOLD) {
            return AnalysisResult.NotAvocado(pAvocado)
        }
        return AnalysisResult.RipenessResult(ripeness.classify(bitmap), pAvocado)
    }
}
