package com.kmbo.avocado.ui

import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.Crossfade
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.lifecycle.viewmodel.compose.viewModel
import com.kmbo.avocado.ui.theme.Cream

private enum class AppScreen { HOME, CAMERA, RESULT }

@Composable
fun AvocadoApp(viewModel: MainViewModel = viewModel()) {
    var screen by rememberSaveable { mutableStateOf(AppScreen.HOME) }
    val state = viewModel.state

    val pickImage = rememberLauncherForActivityResult(
        ActivityResultContracts.PickVisualMedia(),
    ) { uri ->
        if (uri != null) {
            screen = AppScreen.RESULT
            viewModel.analyze(uri)
        }
    }

    BackHandler(enabled = screen != AppScreen.HOME) {
        viewModel.reset()
        screen = AppScreen.HOME
    }

    // После перезапуска процесса состояние анализа теряется — не показываем пустой экран.
    val visibleScreen = if (screen == AppScreen.RESULT && state is AnalysisState.Idle) {
        AppScreen.HOME
    } else {
        screen
    }

    Box(
        Modifier
            .fillMaxSize()
            .background(
                Brush.verticalGradient(listOf(Color(0xFFF1F6E7), Cream)),
            ),
    ) {
        Crossfade(targetState = visibleScreen, animationSpec = tween(220), label = "screen") { target ->
            when (target) {
                AppScreen.HOME -> HomeScreen(
                    onCamera = { screen = AppScreen.CAMERA },
                    onGallery = {
                        pickImage.launch(
                            PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly),
                        )
                    },
                )

                AppScreen.CAMERA -> CameraScreen(
                    onCaptured = { uri ->
                        screen = AppScreen.RESULT
                        viewModel.analyze(uri)
                    },
                    onClose = { screen = AppScreen.HOME },
                )

                AppScreen.RESULT -> ResultScreen(
                    state = state,
                    onHome = {
                        viewModel.reset()
                        screen = AppScreen.HOME
                    },
                    onRetry = {
                        viewModel.reset()
                        screen = AppScreen.CAMERA
                    },
                )
            }
        }
    }
}
