package com.kmbo.avocado.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.Typography
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

val Leaf = Color(0xFF2F5D3A)
val LeafDark = Color(0xFF1E3F27)
val LeafLight = Color(0xFFB9DDBD)
val Cream = Color(0xFFF7F6EF)
val Mint = Color(0xFFEAF2E3)
val Muted = Color(0xFF5F6657)
val Outline = Color(0xFFE1E5D6)

val UnripeColor = Color(0xFF8CB93B)
val RipeColor = Color(0xFF2E7D32)
val OverripeColor = Color(0xFF4E342E)
val WarningColor = Color(0xFFB26A00)

private val AvocadoColorScheme = lightColorScheme(
    primary = Leaf,
    onPrimary = Color.White,
    primaryContainer = LeafLight,
    onPrimaryContainer = LeafDark,
    secondary = Color(0xFF5C7A38),
    onSecondary = Color.White,
    secondaryContainer = Color(0xFFDCEAC4),
    onSecondaryContainer = Color(0xFF1B2A0E),
    tertiary = Color(0xFF6D4C41),
    background = Cream,
    onBackground = Color(0xFF1B1F17),
    surface = Color.White,
    onSurface = Color(0xFF1B1F17),
    surfaceVariant = Mint,
    onSurfaceVariant = Muted,
    outline = Outline,
    error = Color(0xFFB3261E),
    onError = Color.White,
)

private val AvocadoTypography = Typography(
    displaySmall = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 30.sp,
        lineHeight = 36.sp,
        letterSpacing = (-0.5).sp,
    ),
    headlineSmall = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 24.sp,
        lineHeight = 30.sp,
    ),
    titleLarge = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 20.sp,
        lineHeight = 26.sp,
    ),
    titleMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Medium,
        fontSize = 16.sp,
        lineHeight = 22.sp,
    ),
    bodyLarge = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 16.sp,
        lineHeight = 24.sp,
    ),
    bodyMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 14.sp,
        lineHeight = 20.sp,
    ),
    bodySmall = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 12.sp,
        lineHeight = 16.sp,
    ),
    labelLarge = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 15.sp,
        lineHeight = 20.sp,
    ),
)

private val AvocadoShapes = Shapes(
    extraSmall = RoundedCornerShape(10.dp),
    small = RoundedCornerShape(14.dp),
    medium = RoundedCornerShape(20.dp),
    large = RoundedCornerShape(26.dp),
    extraLarge = RoundedCornerShape(32.dp),
)

@Composable
fun AvocadoTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = AvocadoColorScheme,
        typography = AvocadoTypography,
        shapes = AvocadoShapes,
        content = content,
    )
}
