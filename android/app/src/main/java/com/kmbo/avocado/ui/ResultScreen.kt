package com.kmbo.avocado.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.systemBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material.icons.rounded.CameraAlt
import androidx.compose.material.icons.rounded.Lightbulb
import androidx.compose.material.icons.rounded.PhotoLibrary
import androidx.compose.material.icons.rounded.WarningAmber
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import coil.compose.AsyncImage
import com.kmbo.avocado.model.Prediction
import com.kmbo.avocado.model.Ripeness
import com.kmbo.avocado.ui.components.ConfidenceBar
import com.kmbo.avocado.ui.components.SoftCard
import com.kmbo.avocado.ui.components.StageDot
import com.kmbo.avocado.ui.components.ripenessColor
import com.kmbo.avocado.ui.theme.Leaf
import com.kmbo.avocado.ui.theme.Muted
import com.kmbo.avocado.ui.theme.UnripeColor
import com.kmbo.avocado.ui.theme.WarningColor
import kotlin.math.roundToInt

private const val LOW_CONFIDENCE = 0.60f

@Composable
fun ResultScreen(
    state: AnalysisState,
    onHome: () -> Unit,
    onRetry: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val image = when (state) {
        is AnalysisState.Idle -> null
        is AnalysisState.Processing -> state.image
        is AnalysisState.Success -> state.image
        is AnalysisState.Failure -> state.image
    }

    Column(
        modifier = modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .systemBarsPadding()
            .padding(horizontal = 20.dp, vertical = 8.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            IconButton(onClick = onHome) {
                Icon(Icons.AutoMirrored.Rounded.ArrowBack, contentDescription = "На главную")
            }
            Text(
                "Результат",
                style = MaterialTheme.typography.titleLarge,
                fontWeight = FontWeight.SemiBold,
            )
        }

        Spacer(Modifier.height(8.dp))

        Surface(
            shape = RoundedCornerShape(28.dp),
            color = MaterialTheme.colorScheme.surfaceVariant,
            modifier = Modifier
                .fillMaxWidth()
                .aspectRatio(1.05f),
        ) {
            if (image != null) {
                AsyncImage(
                    model = image,
                    contentDescription = "Фото авокадо",
                    contentScale = ContentScale.Crop,
                    modifier = Modifier.fillMaxSize(),
                )
            }
        }

        Spacer(Modifier.height(18.dp))

        when (state) {
            is AnalysisState.Processing -> ProcessingCard()
            is AnalysisState.Success -> PredictionContent(state.prediction)
            is AnalysisState.Failure -> FailureCard(state.message)
            AnalysisState.Idle -> Unit
        }

        Spacer(Modifier.height(20.dp))

        Button(
            onClick = onRetry,
            modifier = Modifier
                .fillMaxWidth()
                .height(56.dp),
            shape = RoundedCornerShape(18.dp),
            colors = ButtonDefaults.buttonColors(containerColor = Leaf),
        ) {
            Icon(Icons.Rounded.CameraAlt, contentDescription = null)
            Spacer(Modifier.width(10.dp))
            Text("Проверить другое фото", style = MaterialTheme.typography.labelLarge)
        }
        Spacer(Modifier.height(10.dp))
        OutlinedButton(
            onClick = onHome,
            modifier = Modifier
                .fillMaxWidth()
                .height(56.dp),
            shape = RoundedCornerShape(18.dp),
        ) {
            Icon(Icons.Rounded.PhotoLibrary, contentDescription = null)
            Spacer(Modifier.width(10.dp))
            Text("На главную", style = MaterialTheme.typography.labelLarge)
        }
        Spacer(Modifier.height(16.dp))
    }
}

@Composable
private fun ProcessingCard() {
    SoftCard {
        Row(verticalAlignment = Alignment.CenterVertically) {
            CircularProgressIndicator(
                modifier = Modifier.size(28.dp),
                strokeWidth = 3.dp,
                color = Leaf,
            )
            Spacer(Modifier.width(16.dp))
            Column {
                Text("Анализируем фото", style = MaterialTheme.typography.titleMedium)
                Text(
                    "Нейросеть оценивает цвет и текстуру плода…",
                    style = MaterialTheme.typography.bodySmall,
                    color = Muted,
                )
            }
        }
    }
}

@Composable
private fun FailureCard(message: String) {
    SoftCard {
        Text(
            "Не получилось обработать изображение",
            style = MaterialTheme.typography.titleMedium,
            color = MaterialTheme.colorScheme.error,
        )
        Spacer(Modifier.height(6.dp))
        Text(message, style = MaterialTheme.typography.bodySmall, color = Muted)
    }
}

@Composable
private fun PredictionContent(prediction: Prediction) {
    val color = ripenessColor(prediction.best)
    val percent = (prediction.confidence * 100).roundToInt()

    SoftCard {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Box(
                Modifier
                    .size(52.dp)
                    .clip(CircleShape)
                    .background(color.copy(alpha = 0.16f)),
                contentAlignment = Alignment.Center,
            ) {
                StageDot(ripeness = prediction.best)
            }
            Spacer(Modifier.width(14.dp))
            Column(Modifier.weight(1f)) {
                Text(
                    prediction.best.title,
                    style = MaterialTheme.typography.headlineSmall,
                    color = color,
                )
                Text(
                    prediction.best.shortHint,
                    style = MaterialTheme.typography.bodyMedium,
                    color = Muted,
                )
            }
            Text(
                "$percent%",
                style = MaterialTheme.typography.titleLarge,
                color = color,
            )
        }

        if (prediction.confidence < LOW_CONFIDENCE) {
            Spacer(Modifier.height(14.dp))
            LowConfidenceNote()
        }

        Spacer(Modifier.height(18.dp))

        prediction.probabilities.forEach { (stage, probability) ->
            ConfidenceBar(
                label = stage.title,
                value = probability,
                color = ripenessColor(stage),
                highlighted = stage == prediction.best,
            )
            Spacer(Modifier.height(12.dp))
        }
    }

    Spacer(Modifier.height(14.dp))
    AdviceCard(prediction.best)
    Spacer(Modifier.height(14.dp))
    Text(
        "Оценка по фотографии не заменяет проверку: плодоножка под шапочкой должна " +
            "легко отделяться, а мякоть — слегка пружинить при нажатии.",
        style = MaterialTheme.typography.bodySmall,
        color = Muted,
    )
}

@Composable
private fun LowConfidenceNote() {
    Row(
        Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(16.dp))
            .background(WarningColor.copy(alpha = 0.10f))
            .padding(12.dp),
        verticalAlignment = Alignment.Top,
    ) {
        Icon(
            Icons.Rounded.WarningAmber,
            contentDescription = null,
            tint = WarningColor,
            modifier = Modifier.size(20.dp),
        )
        Spacer(Modifier.width(10.dp))
        Text(
            "Низкая уверенность. Сфотографируйте авокадо целиком при дневном свете " +
                "на однотонном фоне — так результат точнее.",
            style = MaterialTheme.typography.bodySmall,
            color = WarningColor,
        )
    }
}

@Composable
private fun AdviceCard(ripeness: Ripeness) {
    SoftCard {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Icon(
                Icons.Rounded.Lightbulb,
                contentDescription = null,
                tint = UnripeColor,
                modifier = Modifier.size(22.dp),
            )
            Spacer(Modifier.width(10.dp))
            Text(
                "Что делать",
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.SemiBold,
            )
        }
        Spacer(Modifier.height(10.dp))
        when (ripeness) {
            Ripeness.UNRIPE -> Bullets(
                "Оставьте при комнатной температуре на 2–4 дня.",
                "Ускорить созревание поможет банан или яблоко рядом.",
                "До созревания не кладите в холодильник.",
            )
            Ripeness.RIPE -> Bullets(
                "Идеально для тостов, салатов и гуакамоле.",
                "В холодильнике сохранится 2–3 дня.",
                "Нарезанное авокадо сбрызните лимоном.",
            )
            Ripeness.OVERRIPE -> Bullets(
                "Съешьте сегодня — дольше хранить не стоит.",
                "Мягкая мякоть подойдёт для гуакамоле или смузи.",
                "Проверьте, нет ли тёмных и кислых участков.",
            )
        }
    }
}

@Composable
private fun Bullets(vararg items: String) {
    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        items.forEach { item ->
            Row(verticalAlignment = Alignment.Top) {
                Box(
                    Modifier
                        .padding(top = 7.dp)
                        .size(6.dp)
                        .clip(CircleShape)
                        .background(Leaf),
                )
                Spacer(Modifier.width(10.dp))
                Text(item, style = MaterialTheme.typography.bodyMedium)
            }
        }
    }
}
