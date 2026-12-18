package com.kmbo.avocado.ml

import android.content.Context
import android.graphics.Bitmap
import com.kmbo.avocado.model.Prediction
import com.kmbo.avocado.model.Ripeness
import org.tensorflow.lite.Interpreter
import java.io.File
import java.io.FileInputStream
import java.nio.channels.FileChannel

/**
 * Инференс TFLite-модели стадии зрелости — MobileNetV2 (224×224, RGB, значения 0..255,
 * нормализация 1/255 уже внутри графа модели).
 *
 * Модель держится в memory-mapped файле во внутреннем кеше приложения,
 * интерпретатор создаётся один раз и переиспользуется.
 */
class RipenessClassifier(context: Context) {

    private val appContext = context.applicationContext

    private val labels: List<String> = appContext.assets.open(LABELS_ASSET)
        .bufferedReader()
        .use { reader ->
            reader.readLines().map { it.trim() }.filter { it.isNotEmpty() }
        }

    private val interpreter: Interpreter by lazy { createInterpreter() }
    private val lock = Any()

    val modelInfo: String
        get() = "MobileNetV2 · 224×224 · ${labels.size} класса"

    fun warmUp() {
        interpreter
    }

    fun classify(bitmap: Bitmap): Prediction {
        val input = Preprocessor.toByteBuffer(bitmap, INPUT_SIZE)
        val output = Array(1) { FloatArray(labels.size) }

        synchronized(lock) {
            interpreter.run(input, output)
        }

        val probabilities = LinkedHashMap<Ripeness, Float>()
        labels.forEachIndexed { index, key ->
            probabilities[Ripeness.fromKey(key)] = output[0][index].coerceIn(0f, 1f)
        }
        val best = probabilities.maxByOrNull { it.value } ?: error("Пустой выход модели")
        return Prediction(best.key, best.value, probabilities)
    }

    private fun createInterpreter(): Interpreter {
        val modelFile = File(appContext.cacheDir, MODEL_ASSET)
        if (!modelFile.exists() || modelFile.length() == 0L) {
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
            "Неожиданная форма входа модели: ${inputShape.toList()}"
        }
        return interpreter
    }

    companion object {
        const val INPUT_SIZE = 224
        private const val MODEL_ASSET = "avocado_ripeness.tflite"
        private const val LABELS_ASSET = "labels.txt"
    }
}
