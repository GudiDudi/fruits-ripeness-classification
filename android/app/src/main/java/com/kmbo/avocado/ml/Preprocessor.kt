package com.kmbo.avocado.ml

import android.graphics.Bitmap
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Препроцессинг для обеих TFLite-моделей: center-crop до квадрата,
 * билинейный ресайз до [size]×[size], RGB float32 в диапазоне 0..255
 * (нормализация 1/255 уже внутри графа модели).
 */
internal object Preprocessor {

    fun toByteBuffer(bitmap: Bitmap, size: Int): ByteBuffer {
        val side = minOf(bitmap.width, bitmap.height).coerceAtLeast(1)
        val cropped = Bitmap.createBitmap(
            bitmap,
            (bitmap.width - side) / 2,
            (bitmap.height - side) / 2,
            side,
            side,
        )
        val scaled = if (side == size) {
            cropped
        } else {
            Bitmap.createScaledBitmap(cropped, size, size, true)
        }
        if (cropped !== bitmap && cropped !== scaled) cropped.recycle()

        val pixels = IntArray(size * size)
        scaled.getPixels(pixels, 0, size, 0, 0, size, size)
        if (scaled !== bitmap) scaled.recycle()

        val buffer = ByteBuffer.allocateDirect(4 * size * size * 3).order(ByteOrder.nativeOrder())
        for (pixel in pixels) {
            buffer.putFloat(((pixel shr 16) and 0xFF).toFloat())
            buffer.putFloat(((pixel shr 8) and 0xFF).toFloat())
            buffer.putFloat((pixel and 0xFF).toFloat())
        }
        buffer.rewind()
        return buffer
    }
}
