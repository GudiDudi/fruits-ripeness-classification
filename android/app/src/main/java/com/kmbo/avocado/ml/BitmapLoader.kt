package com.kmbo.avocado.ml

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.net.Uri
import androidx.exifinterface.media.ExifInterface

/**
 * Загружает изображение из [Uri] с учётом EXIF-поворота и ограничением размера,
 * чтобы не держать в памяти 50-мегапиксельные снимки.
 */
object BitmapLoader {

    fun load(context: Context, uri: Uri, maxSide: Int = 1600): Bitmap {
        val resolver = context.contentResolver

        // Первый проход: только габариты. decodeStream с inJustDecodeBounds=true
        // всегда возвращает null — это норма, а не ошибка.
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        val boundsStream = runCatching { resolver.openInputStream(uri) }.getOrNull()
            ?: error("Не удалось открыть файл изображения")
        boundsStream.use { BitmapFactory.decodeStream(it, null, bounds) }
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) {
            error("Файл не похож на изображение или формат не поддерживается")
        }

        var sampleSize = 1
        while (maxOf(bounds.outWidth, bounds.outHeight) / (sampleSize * 2) >= maxSide) {
            sampleSize *= 2
        }

        val options = BitmapFactory.Options().apply {
            inSampleSize = sampleSize
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val decodeStream = runCatching { resolver.openInputStream(uri) }.getOrNull()
            ?: error("Не удалось открыть файл изображения")
        val bitmap = decodeStream.use { BitmapFactory.decodeStream(it, null, options) }
            ?: error("Не удалось декодировать изображение")

        val orientation = runCatching {
            resolver.openInputStream(uri)?.use { stream ->
                ExifInterface(stream).getAttributeInt(
                    ExifInterface.TAG_ORIENTATION,
                    ExifInterface.ORIENTATION_NORMAL,
                )
            }
        }.getOrNull() ?: ExifInterface.ORIENTATION_NORMAL

        return applyOrientation(bitmap, orientation)
    }

    private fun applyOrientation(bitmap: Bitmap, orientation: Int): Bitmap {
        val matrix = Matrix()
        when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> matrix.postRotate(90f)
            ExifInterface.ORIENTATION_ROTATE_180 -> matrix.postRotate(180f)
            ExifInterface.ORIENTATION_ROTATE_270 -> matrix.postRotate(270f)
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.postScale(-1f, 1f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> matrix.postScale(1f, -1f)
            else -> return bitmap
        }
        val transformed = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
        if (transformed != bitmap) bitmap.recycle()
        return transformed
    }
}
