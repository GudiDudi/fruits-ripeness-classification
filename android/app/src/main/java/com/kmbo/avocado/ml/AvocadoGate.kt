package com.kmbo.avocado.ml

import android.content.Context
import android.graphics.Bitmap
import org.tensorflow.lite.Interpreter
import java.io.File
import java.io.FileInputStream
import java.nio.channels.FileChannel

/**
 * Бинарный «гейт»: есть ли на фото авокадо.
 *
 * Модель MobileNetV2 (160×160, вход RGB 0..255, нормализация внутри графа)
 * обучена на авокадо + композитах на случайных фонах против других фруктов,
 * реальных фото ImageNette и синтетических «пустых» кадров.
 * Выход — softmax из двух классов [avocado, other].
 *
 * Если P(avocado) < [THRESHOLD], приложение не показывает стадию зрелости,
 * а сообщает, что на фото не авокадо.
 */
class AvocadoGate(context: Context) {

    private val appContext = context.applicationContext

    private val interpreter: Interpreter by lazy { createInterpreter() }
    private val lock = Any()

    fun warmUp() {
        interpreter
    }

    /** Вероятность того, что на фото авокадо (0..1). */
    fun avocadoProbability(bitmap: Bitmap): Float {
        val input = Preprocessor.toByteBuffer(bitmap, INPUT_SIZE)
        val output = Array(1) { FloatArray(2) }
        synchronized(lock) {
            interpreter.run(input, output)
        }
        return output[0][0].coerceIn(0f, 1f)
    }

    private fun createInterpreter(): Interpreter {
        val modelFile = File(appContext.cacheDir, MODEL_ASSET)
        val assetSize = appContext.assets.openFd(MODEL_ASSET).use { it.length }
        if (!modelFile.exists() || modelFile.length() != assetSize) {
            appContext.assets.open(MODEL_ASSET).use { input ->
                modelFile.outputStream().use { output -> input.copyTo(output) }
            }
        }
        val model = FileInputStream(modelFile).channel.map(
            FileChannel.MapMode.READ_ONLY,
            0,
            modelFile.length(),
        )
        val options = Interpreter.Options().apply {
            setNumThreads(4)
            setUseXNNPACK(true)
        }
        val interpreter = Interpreter(model, options)

        val inputShape = interpreter.getInputTensor(0).shape()
        require(inputShape.contentEquals(intArrayOf(1, INPUT_SIZE, INPUT_SIZE, 3))) {
            "Неожиданная форма входа модели-гейта: ${inputShape.toList()}"
        }
        return interpreter
    }

    companion object {
        const val INPUT_SIZE = 160

        /**
         * Порог выбран на валидационной выборке по выходам TFLite-модели как
         * максимальный, при котором recall авокадо не ниже 0,99
         * (см. `ml/gate_metrics.json`, `chosen_threshold = 0.27`).
         */
        const val THRESHOLD = 0.27f

        private const val MODEL_ASSET = "avocado_gate.tflite"
    }
}
