package com.kmbo.avocado.ui.components

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.kmbo.avocado.model.Ripeness
import com.kmbo.avocado.ui.theme.Leaf
import com.kmbo.avocado.ui.theme.Muted
import com.kmbo.avocado.ui.theme.OverripeColor
import com.kmbo.avocado.ui.theme.RipeColor
import com.kmbo.avocado.ui.theme.UnripeColor
import kotlin.math.roundToInt

fun ripenessColor(ripeness: Ripeness): Color = when (ripeness) {
    Ripeness.UNRIPE -> UnripeColor
    Ripeness.RIPE -> RipeColor
    Ripeness.OVERRIPE -> OverripeColor
}

/** Декоративное авокадо, нарисованное через Canvas — не зависит от эмодзи-шрифта. */
@Composable
fun AvocadoIllustration(modifier: Modifier = Modifier) {
    Canvas(modifier) {
        val w = size.width
        val h = size.height
        val body = Path().apply {
            moveTo(w * 0.5f, h * 0.06f)
            cubicTo(w * 0.79f, h * 0.16f, w * 0.88f, h * 0.5f, w * 0.8f, h * 0.72f)
            cubicTo(w * 0.72f, h * 0.96f, w * 0.28f, h * 0.96f, w * 0.2f, h * 0.72f)
            cubicTo(w * 0.12f, h * 0.5f, w * 0.21f, h * 0.16f, w * 0.5f, h * 0.06f)
            close()
        }
        drawPath(
            path = body,
            brush = Brush.verticalGradient(listOf(Color(0xFF9CCC65), Color(0xFF33691E))),
        )
        drawOval(
            color = Color(0xFFF1F8E9),
            topLeft = Offset(w * 0.29f, h * 0.31f),
            size = Size(w * 0.42f, h * 0.5f),
        )
        drawCircle(
            color = Color(0xFF5D4037),
            radius = w * 0.15f,
            center = Offset(w * 0.5f, h * 0.56f),
        )
        drawCircle(
            color = Color(0x40FFFFFF),
            radius = w * 0.055f,
            center = Offset(w * 0.4f, h * 0.4f),
        )
    }
}

@Composable
fun SoftCard(
    modifier: Modifier = Modifier,
    contentPadding: Int = 20,
    content: @Composable ColumnScope.() -> Unit,
) {
    Surface(
        modifier = modifier.fillMaxWidth(),
        shape = MaterialTheme.shapes.large,
        color = MaterialTheme.colorScheme.surface,
        shadowElevation = 2.dp,
    ) {
        Column(Modifier.padding(contentPadding.dp), content = content)
    }
}

@Composable
fun StageDot(modifier: Modifier = Modifier, ripeness: Ripeness) {
    Box(
        modifier
            .size(12.dp)
            .clip(CircleShape)
            .background(ripenessColor(ripeness)),
    )
}

/** Маркированный список: точка-листик слева, текст справа. */
@Composable
fun Bullets(vararg items: String, modifier: Modifier = Modifier) {
    Column(modifier, verticalArrangement = Arrangement.spacedBy(6.dp)) {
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

/** Небольшая плитка «число + подпись» для справочных блоков. */
@Composable
fun StatTile(
    value: String,
    caption: String,
    modifier: Modifier = Modifier,
) {
    Surface(
        modifier = modifier,
        shape = RoundedCornerShape(18.dp),
        color = MaterialTheme.colorScheme.surface,
        shadowElevation = 1.dp,
    ) {
        Column(Modifier.padding(horizontal = 12.dp, vertical = 12.dp)) {
            Text(
                value,
                style = MaterialTheme.typography.titleLarge,
                color = Leaf,
                fontWeight = FontWeight.SemiBold,
            )
            Spacer(Modifier.height(2.dp))
            Text(caption, style = MaterialTheme.typography.bodySmall, color = Muted)
        }
    }
}

@Composable
fun ConfidenceBar(
    label: String,
    value: Float,
    color: Color,
    highlighted: Boolean,
    modifier: Modifier = Modifier,
) {
    Column(modifier.fillMaxWidth()) {
        Row(
            Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(
                text = label,
                style = MaterialTheme.typography.bodyMedium,
                fontWeight = if (highlighted) FontWeight.SemiBold else FontWeight.Normal,
                color = if (highlighted) MaterialTheme.colorScheme.onSurface else Muted,
            )
            Text(
                text = "${(value * 100).roundToInt()}%",
                style = MaterialTheme.typography.bodyMedium,
                fontWeight = if (highlighted) FontWeight.SemiBold else FontWeight.Normal,
                color = if (highlighted) color else Muted,
            )
        }
        Spacer(Modifier.height(6.dp))
        Box(
            Modifier
                .fillMaxWidth()
                .height(10.dp)
                .clip(CircleShape)
                .background(Color(0xFFEDEFE4)),
        ) {
            Box(
                Modifier
                    .fillMaxWidth(value.coerceIn(0f, 1f))
                    .fillMaxHeight()
                    .clip(CircleShape)
                    .background(color),
            )
        }
    }
}
