package com.kmbo.avocado

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import com.kmbo.avocado.ui.AvocadoApp
import com.kmbo.avocado.ui.theme.AvocadoTheme

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            AvocadoTheme {
                AvocadoApp()
            }
        }
    }
}
