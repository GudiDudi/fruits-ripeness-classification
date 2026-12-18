package com.kmbo.avocado.ui

import android.app.Application
import android.graphics.Bitmap
import android.net.Uri
import android.os.SystemClock
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.kmbo.avocado.ml.AvocadoClassifier
import com.kmbo.avocado.ml.BitmapLoader
import com.kmbo.avocado.model.AnalysisResult
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

sealed interface AnalysisState {
    data object Idle : AnalysisState
    data class Processing(val image: Uri) : AnalysisState
    data class Success(
        val image: Uri,
        val result: AnalysisResult,
        val elapsedMs: Long,
    ) : AnalysisState

    data class Failure(val image: Uri, val message: String) : AnalysisState
}

class MainViewModel(application: Application) : AndroidViewModel(application) {

    private val classifier = AvocadoClassifier(application)

    var state: AnalysisState by mutableStateOf(AnalysisState.Idle)
        private set

    init {
        viewModelScope.launch(Dispatchers.Default) {
            runCatching { classifier.warmUp() }
        }
    }

    fun analyze(uri: Uri) {
        state = AnalysisState.Processing(uri)
        viewModelScope.launch {
            val outcome = runCatching {
                withContext(Dispatchers.Default) {
                    val started = SystemClock.elapsedRealtime()
                    val bitmap: Bitmap = BitmapLoader.load(getApplication(), uri)
                    val result = classifier.analyze(bitmap)
                    bitmap.recycle()
                    AnalysisState.Success(uri, result, SystemClock.elapsedRealtime() - started)
                }
            }
            state = outcome.fold(
                onSuccess = { it },
                onFailure = {
                    AnalysisState.Failure(
                        uri,
                        it.message ?: "Не удалось обработать изображение",
                    )
                },
            )
        }
    }

    fun reset() {
        state = AnalysisState.Idle
    }
}
