package com.kmbo.avocado.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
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
import androidx.compose.material.icons.rounded.CameraAlt
import androidx.compose.material.icons.rounded.PhotoLibrary
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Icon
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
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.kmbo.avocado.model.Nutrition
import com.kmbo.avocado.model.Ripeness
import com.kmbo.avocado.ui.components.AvocadoIllustration
import com.kmbo.avocado.ui.components.Bullets
import com.kmbo.avocado.ui.components.SoftCard
import com.kmbo.avocado.ui.components.StatTile
import com.kmbo.avocado.ui.components.StageDot
import com.kmbo.avocado.ui.theme.Leaf
import com.kmbo.avocado.ui.theme.LeafLight
import com.kmbo.avocado.ui.theme.Muted

@Composable
fun HomeScreen(
    onCamera: () -> Unit,
    onGallery: () -> Unit,
    modifier: Modifier = Modifier,
) {
    Column(
        modifier = modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .systemBarsPadding()
            .padding(horizontal = 20.dp, vertical = 12.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Box(
                Modifier
                    .size(46.dp)
                    .clip(CircleShape)
                    .background(LeafLight),
                contentAlignment = Alignment.Center,
            ) {
                AvocadoIllustration(Modifier.size(28.dp))
            }
            Spacer(Modifier.width(12.dp))
            Column {
                Text(
                    "Спелость авокадо",
                    style = MaterialTheme.typography.titleLarge,
                    fontWeight = FontWeight.SemiBold,
                )
                Text(
                    "Определение стадии по фото",
                    style = MaterialTheme.typography.bodySmall,
                    color = Muted,
                )
            }
        }

        Spacer(Modifier.height(20.dp))

        Surface(
            shape = RoundedCornerShape(32.dp),
            color = Color.Transparent,
            modifier = Modifier.fillMaxWidth(),
        ) {
            Row(
                Modifier
                    .background(
                        Brush.linearGradient(
                            listOf(Color(0xFFE3EFD2), Color(0xFFF9F5E4)),
                        ),
                    )
                    .padding(22.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Column(Modifier.weight(1f)) {
                    Text(
                        "Сфотографируйте авокадо — приложение подскажет, готово ли оно к еде",
                        style = MaterialTheme.typography.titleMedium,
                        color = MaterialTheme.colorScheme.onSurface,
                    )
                    Spacer(Modifier.height(10.dp))
                    Text(
                        "Незрелое · Спелое · Перезрелое",
                        style = MaterialTheme.typography.bodySmall,
                        color = Muted,
                    )
                }
                Spacer(Modifier.width(8.dp))
                AvocadoIllustration(Modifier.size(104.dp))
            }
        }

        Spacer(Modifier.height(24.dp))

        Text(
            "Три стадии",
            style = MaterialTheme.typography.titleMedium,
            fontWeight = FontWeight.SemiBold,
        )
        Spacer(Modifier.height(12.dp))
        Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            Ripeness.entries.forEach { stage ->
                StageCard(ripeness = stage, modifier = Modifier.weight(1f))
            }
        }

        Spacer(Modifier.height(28.dp))

        Button(
            onClick = onCamera,
            modifier = Modifier
                .fillMaxWidth()
                .height(58.dp),
            shape = RoundedCornerShape(18.dp),
            colors = ButtonDefaults.buttonColors(containerColor = Leaf),
        ) {
            Icon(Icons.Rounded.CameraAlt, contentDescription = null)
            Spacer(Modifier.width(10.dp))
            Text("Сделать фото", style = MaterialTheme.typography.labelLarge)
        }
        Spacer(Modifier.height(12.dp))
        OutlinedButton(
            onClick = onGallery,
            modifier = Modifier
                .fillMaxWidth()
                .height(58.dp),
            shape = RoundedCornerShape(18.dp),
        ) {
            Icon(Icons.Rounded.PhotoLibrary, contentDescription = null)
            Spacer(Modifier.width(10.dp))
            Text("Выбрать из галереи", style = MaterialTheme.typography.labelLarge)
        }

        Spacer(Modifier.height(28.dp))

        Text(
            "Пищевая ценность",
            style = MaterialTheme.typography.titleMedium,
            fontWeight = FontWeight.SemiBold,
        )
        Spacer(Modifier.height(12.dp))
        Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            StatTile(
                value = Nutrition.KCAL_PER_100G.toString(),
                caption = "ккал на 100 г",
                modifier = Modifier.weight(1f),
            )
            StatTile(
                value = Nutrition.WEIGHT_RANGE,
                caption = "средний вес плода",
                modifier = Modifier.weight(1f),
            )
            StatTile(
                value = "≈ 200",
                caption = "ккал в одном плоде",
                modifier = Modifier.weight(1f),
            )
        }
        Spacer(Modifier.height(12.dp))
        SoftCard(contentPadding = 18) {
            Text(
                "Полезные факты",
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.SemiBold,
            )
            Spacer(Modifier.height(10.dp))
            Bullets(*Nutrition.facts.toTypedArray())
            Spacer(Modifier.height(10.dp))
            Text(
                "Данные на 100 г мякоти (USDA FoodData Central). " +
                    "В одном среднем плоде ${Nutrition.KCAL_PER_FRUIT} съедобной части.",
                style = MaterialTheme.typography.bodySmall,
                color = Muted,
            )
        }

        Spacer(Modifier.height(24.dp))

        Text(
            "Работает офлайн: фото не покидает устройство. Сначала нейросеть проверяет, " +
                "что на фото именно авокадо, затем определяет стадию зрелости. " +
                "Точность на тестовой выборке Fruits-360 — 100% (1017 фото).",
            style = MaterialTheme.typography.bodySmall,
            color = Muted,
        )
        Spacer(Modifier.height(16.dp))
    }
}

@Composable
private fun StageCard(ripeness: Ripeness, modifier: Modifier = Modifier) {
    Surface(
        modifier = modifier,
        shape = RoundedCornerShape(20.dp),
        color = MaterialTheme.colorScheme.surface,
        shadowElevation = 1.dp,
    ) {
        Column(Modifier.padding(horizontal = 12.dp, vertical = 14.dp)) {
            StageDot(ripeness = ripeness)
            Spacer(Modifier.height(10.dp))
            Text(
                ripeness.title,
                style = MaterialTheme.typography.bodyMedium,
                fontWeight = FontWeight.SemiBold,
            )
            Spacer(Modifier.height(2.dp))
            Text(
                when (ripeness) {
                    Ripeness.UNRIPE -> "светло-зелёное"
                    Ripeness.RIPE -> "тёмно-зелёное"
                    Ripeness.OVERRIPE -> "почти чёрное"
                },
                style = MaterialTheme.typography.bodySmall,
                color = Muted,
            )
        }
    }
}
