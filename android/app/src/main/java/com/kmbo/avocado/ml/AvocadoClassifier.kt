package com.kmbo.avocado.ml

import android.content.Context
import android.graphics.Bitmap
import com.kmbo.avocado.model.Prediction
import com.kmbo.avocado.model.Ripeness
import org.tensorflow.lite.Interpreter
import java.io.File
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel

/**
 * Инференс TFLite-модели MobileNetV2 (224x224, RGB, значения 0..255 —
 * нормализация 1/255 уже внутри графа модели).
 *
 * Модель держится в memory-mapped файле во внутреннем кеше приложения,
 * интерпретатор создаётся один раз и переиспользуется.
 */
class AvocadoClassifier(context: Context) {

    private val appContext = context.applicationContext

    private val labels: List<String> = appContext.assets.open(LABELS_ASSET).bufferedReader().use { reader ->
        reader.readLines().map { it.trim() }.filter { it.isNotEmpty() }
    }

    private val interpreter: Interpreter by lazy { createInterpreter() }
    private val lock = Any()

    val modelInfo: String
        get() = "MobileNetV2 · 224×224 · ${labels.size} класса"

    /** Прогревает интерпретатор, чтобы первый реальный кадр обрабатывался без задержки. */
    fun warmUp() {
        interpreter
    }

    fun classify(bitmap: Bitmap): Prediction {
        val input = buildInput(bitmap)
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

    private fun buildInput(bitmap: Bitmap): ByteBuffer {
        val side = minOf(bitmap.width, bitmap.height)
        val cropped = Bitmap.createBitmap(
            bitmap,
            (bitmap.width - side) / 2,
            (bitmap.height - side) / 2,
            side,
            side,
        )
        val scaled = Bitmap.createScaledBitmap(cropped, INPUT_SIZE, INPUT_SIZE, true)
        if (cropped !== bitmap && cropped !== scaled) cropped.recycle()

        val pixels = IntArray(INPUT_SIZE * INPUT_SIZE)
        scaled.getPixels(pixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)
        if (scaled !== bitmap) scaled.recycle()

        val buffer = ByteBuffer.allocateDirect(4 * INPUT_SIZE * INPUT_SIZE * 3)
            .order(ByteOrder.nativeOrder())
        for (pixel in pixels) {
            buffer.putFloat(((pixel shr 16) and 0xFF).toFloat())
            buffer.putFloat(((pixel shr 8) and 0xFF).toFloat())
            buffer.putFloat((pixel and 0xFF).toFloat())
        }
        buffer.rewind()
        return buffer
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
