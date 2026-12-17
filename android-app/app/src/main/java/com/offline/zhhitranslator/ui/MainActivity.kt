package com.offline.zhhitranslator.ui

import android.Manifest
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.animation.animateColorAsState
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.DeleteOutline
import androidx.compose.material.icons.rounded.History
import androidx.compose.material.icons.rounded.KeyboardArrowDown
import androidx.compose.material.icons.rounded.Mic
import androidx.compose.material.icons.rounded.PlayArrow
import androidx.compose.material.icons.rounded.Stop
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.offline.zhhitranslator.pipeline.MicOption
import com.offline.zhhitranslator.pipeline.SessionLog
import com.offline.zhhitranslator.pipeline.StageState

// Indian Army Tactical Palette (Olive Green + Matte Black)
private val ArmyBlack = Color(0xFF060906)
private val ArmyPanel = Color(0xFF0E140E)
private val ArmyCard = Color(0xFF141D14)
private val ArmyBorder = Color(0xFF283925)
private val ArmyOlive = Color(0xFF557A2B)
private val ArmyPhosphor = Color(0xFF84CC16)
private val ArmyKhaki = Color(0xFFB5B88A)
private val ArmyText = Color(0xFFEBF2E7)
private val ArmyMuted = Color(0xFF7D9177)
private val ArmyDanger = Color(0xFFB91C1C)

class MainActivity : ComponentActivity() {

    private val viewModel: MainViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            val state by viewModel.uiState.collectAsStateWithLifecycle()
            ArmyTheme {
                SnyptrLandscapeScreen(
                    state = state,
                    onStart = { viewModel.startTranslation() },
                    onStop = { viewModel.stopTranslation() },
                    onDeleteLogs = { viewModel.deleteLogs() },
                    onSelectMic = { viewModel.selectMic(it) },
                    onRefreshMics = { viewModel.refreshMics() }
                )
            }
        }
    }
}

@Composable
private fun ArmyTheme(content: @Composable () -> Unit) {
    val scheme = darkColorScheme(
        primary = ArmyPhosphor,
        onPrimary = ArmyBlack,
        background = ArmyBlack,
        surface = ArmyPanel,
        surfaceVariant = ArmyCard,
        onBackground = ArmyText,
        onSurface = ArmyText,
        onSurfaceVariant = ArmyMuted,
        error = Color(0xFFEF4444)
    )
    MaterialTheme(colorScheme = scheme, content = content)
}

@Composable
private fun SnyptrLandscapeScreen(
    state: UiState,
    onStart: () -> Unit,
    onStop: () -> Unit,
    onDeleteLogs: () -> Unit,
    onSelectMic: (Int?) -> Unit,
    onRefreshMics: () -> Unit
) {
    val context = LocalContext.current
    var pendingStartAfterPerm by remember { mutableStateOf(false) }
    var showLogsDialog by remember { mutableStateOf(false) }
    var showDeleteConfirm by remember { mutableStateOf(false) }

    val permLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { grants ->
        val micGranted = grants[Manifest.permission.RECORD_AUDIO] == true ||
            ContextCompat.checkSelfPermission(
                context,
                Manifest.permission.RECORD_AUDIO
            ) == PackageManager.PERMISSION_GRANTED
        if (micGranted && pendingStartAfterPerm) {
            pendingStartAfterPerm = false
            onStart()
        } else {
            pendingStartAfterPerm = false
        }
    }

    fun handleStartClick() {
        val needed = buildList {
            if (ContextCompat.checkSelfPermission(
                    context,
                    Manifest.permission.RECORD_AUDIO
                ) != PackageManager.PERMISSION_GRANTED
            ) {
                add(Manifest.permission.RECORD_AUDIO)
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
                ContextCompat.checkSelfPermission(
                    context,
                    Manifest.permission.POST_NOTIFICATIONS
                ) != PackageManager.PERMISSION_GRANTED
            ) {
                add(Manifest.permission.POST_NOTIFICATIONS)
            }
        }
        if (needed.isEmpty()) {
            onStart()
        } else {
            pendingStartAfterPerm = true
            permLauncher.launch(needed.toTypedArray())
        }
    }

    val scrollState = rememberScrollState()
    val liveTextTrigger = state.liveInterimTurn?.romanHindi.orEmpty()
    LaunchedEffect(state.sessionTurns.size, liveTextTrigger) {
        scrollState.animateScrollTo(scrollState.maxValue)
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(ArmyBlack)
            .statusBarsPadding()
            .navigationBarsPadding()
            .padding(horizontal = 16.dp, vertical = 10.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        // Minimalist Tactical Top Bar
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                Text(
                    text = "SNYPTR Translator",
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.Bold,
                    color = ArmyText,
                    letterSpacing = 0.8.sp
                )
                if (state.activeSessionTitle != null) {
                    Text(
                        text = state.activeSessionTitle.uppercase(),
                        style = MaterialTheme.typography.labelSmall,
                        fontFamily = FontFamily.Monospace,
                        color = ArmyKhaki,
                        modifier = Modifier
                            .clip(RoundedCornerShape(4.dp))
                            .background(ArmyCard)
                            .border(1.dp, ArmyBorder, RoundedCornerShape(4.dp))
                            .padding(horizontal = 8.dp, vertical = 3.dp)
                    )
                }
                StatusChip(stage = state.stage, detail = state.stageDetail)
            }

            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                OutlinedButton(
                    onClick = { showLogsDialog = true },
                    shape = RoundedCornerShape(8.dp),
                    contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp),
                    border = BorderStroke(1.dp, ArmyBorder)
                ) {
                    Icon(
                        imageVector = Icons.Rounded.History,
                        contentDescription = null,
                        tint = ArmyKhaki,
                        modifier = Modifier.size(16.dp)
                    )
                    Spacer(Modifier.width(6.dp))
                    Text(
                        text = "Logs (${state.savedSessions.size})",
                        style = MaterialTheme.typography.labelMedium,
                        color = ArmyText
                    )
                }

                OutlinedButton(
                    onClick = { showDeleteConfirm = true },
                    shape = RoundedCornerShape(8.dp),
                    contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp),
                    border = BorderStroke(1.dp, ArmyBorder)
                ) {
                    Icon(
                        imageVector = Icons.Rounded.DeleteOutline,
                        contentDescription = null,
                        tint = ArmyMuted,
                        modifier = Modifier.size(16.dp)
                    )
                    Spacer(Modifier.width(6.dp))
                    Text(
                        text = "Delete",
                        style = MaterialTheme.typography.labelMedium,
                        color = ArmyMuted
                    )
                }
            }
        }

        // First-run Model Initialization Progress
        if (state.modelInitLabel != null) {
            LinearProgressIndicator(
                progress = { state.modelInitProgress.coerceIn(0f, 1f) },
                color = ArmyPhosphor,
                trackColor = ArmyCard,
                modifier = Modifier
                    .fillMaxWidth()
                    .height(4.dp)
                    .clip(RoundedCornerShape(2.dp))
            )
        }

        val err = state.errorMessage
        if (err != null) {
            Text(
                text = err,
                style = MaterialTheme.typography.bodySmall,
                color = Color(0xFFFCA5A5),
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(8.dp))
                    .background(Color(0xFF2B1111))
                    .padding(horizontal = 12.dp, vertical = 8.dp)
            )
        }

        // Continuous Real-Time Display (Hero Live Sentence + Flowing Session Conversation)
        Surface(
            color = ArmyPanel,
            shape = RoundedCornerShape(12.dp),
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
                .border(
                    width = 1.dp,
                    color = if (state.isRunning) ArmyOlive else ArmyBorder,
                    shape = RoundedCornerShape(12.dp)
                )
        ) {
            val latest = state.sessionTurns.lastOrNull()
            if (latest == null) {
                Box(
                    modifier = Modifier.fillMaxSize(),
                    contentAlignment = Alignment.Center
                ) {
                    Text(
                        text = if (state.isRunning) "Listening..." else "Press START to begin session",
                        style = MaterialTheme.typography.titleMedium,
                        color = ArmyMuted,
                        fontFamily = FontFamily.Monospace
                    )
                }
            } else {
                Column(
                    modifier = Modifier
                        .fillMaxSize()
                        .padding(horizontal = 20.dp, vertical = 14.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    val primaryText = latest.english.ifBlank { latest.romanHindi }
                    // Prominent Latest Translation Sentence (Proper English Primary)
                    Text(
                        text = primaryText,
                        style = MaterialTheme.typography.headlineMedium.copy(
                            lineHeight = 36.sp,
                            fontWeight = FontWeight.Bold
                        ),
                        color = ArmyPhosphor
                    )
                    Text(
                        text = "[${latest.langTag.removePrefix("<|").removeSuffix("|>").uppercase()}] ${latest.chinese}",
                        style = MaterialTheme.typography.bodySmall,
                        color = ArmyMuted
                    )
                    if (latest.english.isNotBlank() && latest.romanHindi.isNotBlank() && latest.romanHindi != latest.english) {
                        Text(
                            text = "HI: ${latest.romanHindi}",
                            style = MaterialTheme.typography.bodySmall,
                            color = ArmyKhaki
                        )
                    }

                    if (state.sessionTurns.size > 1) {
                        HorizontalDivider(color = ArmyBorder)
                        Box(
                            modifier = Modifier
                                .weight(1f)
                                .fillMaxWidth()
                                .verticalScroll(scrollState)
                        ) {
                            val earlierText = state.sessionTurns
                                .dropLast(1)
                                .joinToString("  ") { it.english.ifBlank { it.romanHindi } }
                            Text(
                                text = earlierText,
                                style = MaterialTheme.typography.bodyLarge.copy(lineHeight = 26.sp),
                                color = ArmyText.copy(alpha = 0.8f)
                            )
                        }
                    }
                }
            }
        }

        // Compact Tactical Bottom Control Bar
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(12.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            MicSelector(
                mics = state.availableMics,
                selectedMicId = state.selectedMicId,
                onSelect = onSelectMic,
                onOpen = onRefreshMics,
                modifier = Modifier.width(240.dp)
            )

            Box(
                modifier = Modifier
                    .weight(1f)
                    .height(6.dp)
                    .clip(RoundedCornerShape(3.dp))
                    .background(ArmyCard)
            ) {
                val level = if (state.isRunning) (state.audioLevel * 6f).coerceIn(0.02f, 1f) else 0f
                Box(
                    modifier = Modifier
                        .fillMaxHeight()
                        .fillMaxWidth(level)
                        .background(ArmyPhosphor)
                )
            }

            StartStopButton(
                isRunning = state.isRunning,
                onStart = ::handleStartClick,
                onStop = onStop
            )
        }
    }

    if (showDeleteConfirm) {
        AlertDialog(
            onDismissRequest = { showDeleteConfirm = false },
            containerColor = ArmyPanel,
            title = { Text("Clear Screen Logs?", color = ArmyText) },
            text = {
                Text(
                    "Clears the current screen. Previous sessions remain saved under Logs.",
                    color = ArmyMuted
                )
            },
            confirmButton = {
                TextButton(
                    onClick = {
                        showDeleteConfirm = false
                        onDeleteLogs()
                    }
                ) {
                    Text("Clear", color = ArmyPhosphor, fontWeight = FontWeight.Bold)
                }
            },
            dismissButton = {
                TextButton(onClick = { showDeleteConfirm = false }) {
                    Text("Cancel", color = ArmyMuted)
                }
            }
        )
    }

    if (showLogsDialog) {
        PreviousLogsDialog(
            sessions = state.savedSessions,
            onDismiss = { showLogsDialog = false }
        )
    }
}

@Composable
private fun PreviousLogsDialog(
    sessions: List<SessionLog>,
    onDismiss: () -> Unit
) {
    var selectedSessionNum by remember(sessions) {
        mutableStateOf(sessions.firstOrNull()?.sessionNumber)
    }
    val selected = sessions.firstOrNull { it.sessionNumber == selectedSessionNum }

    Dialog(
        onDismissRequest = onDismiss,
        properties = DialogProperties(usePlatformDefaultWidth = false)
    ) {
        Surface(
            color = ArmyBlack,
            shape = RoundedCornerShape(14.dp),
            modifier = Modifier
                .fillMaxSize()
                .padding(16.dp)
                .border(1.dp, ArmyBorder, RoundedCornerShape(14.dp))
        ) {
            Column(modifier = Modifier.fillMaxSize().padding(14.dp)) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        text = "SESSION LOGS",
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.Bold,
                        color = ArmyKhaki,
                        fontFamily = FontFamily.Monospace
                    )
                    IconButton(onClick = onDismiss) {
                        Icon(Icons.Rounded.Close, contentDescription = "Close", tint = ArmyText)
                    }
                }
                HorizontalDivider(color = ArmyBorder)
                Spacer(Modifier.height(10.dp))

                if (sessions.isEmpty()) {
                    Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                        Text(
                            "No completed sessions yet. Tap STOP after a session to store it.",
                            color = ArmyMuted
                        )
                    }
                } else {
                    Row(
                        modifier = Modifier.fillMaxSize(),
                        horizontalArrangement = Arrangement.spacedBy(12.dp)
                    ) {
                        LazyColumn(
                            modifier = Modifier
                                .width(220.dp)
                                .fillMaxHeight(),
                            verticalArrangement = Arrangement.spacedBy(6.dp)
                        ) {
                            items(sessions, key = { it.sessionNumber }) { sess ->
                                val active = sess.sessionNumber == selectedSessionNum
                                Column(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .clip(RoundedCornerShape(8.dp))
                                        .background(if (active) ArmyCard else ArmyPanel)
                                        .border(
                                            1.dp,
                                            if (active) ArmyPhosphor else ArmyBorder,
                                            RoundedCornerShape(8.dp)
                                        )
                                        .clickable { selectedSessionNum = sess.sessionNumber }
                                        .padding(10.dp)
                                ) {
                                    Row(
                                        modifier = Modifier.fillMaxWidth(),
                                        horizontalArrangement = Arrangement.SpaceBetween
                                    ) {
                                        Text(
                                            text = sess.title,
                                            style = MaterialTheme.typography.labelLarge,
                                            fontWeight = FontWeight.Bold,
                                            color = if (active) ArmyPhosphor else ArmyText
                                        )
                                        if (sess.deletedFromMain) {
                                            Text(
                                                text = "CLEARED",
                                                style = MaterialTheme.typography.labelSmall,
                                                fontFamily = FontFamily.Monospace,
                                                color = ArmyKhaki
                                            )
                                        }
                                    }
                                    Text(
                                        text = "${sess.turns.size} lines • ${sess.startedAtIso.take(16).replace('T', ' ')}",
                                        style = MaterialTheme.typography.labelSmall,
                                        color = ArmyMuted,
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis
                                    )
                                }
                            }
                        }

                        Surface(
                            color = ArmyPanel,
                            shape = RoundedCornerShape(10.dp),
                            modifier = Modifier
                                .weight(1f)
                                .fillMaxHeight()
                                .border(1.dp, ArmyBorder, RoundedCornerShape(10.dp))
                        ) {
                            if (selected == null || selected.turns.isEmpty()) {
                                Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                                    Text("No lines recorded in this session.", color = ArmyMuted)
                                }
                            } else {
                                LazyColumn(
                                    modifier = Modifier.fillMaxSize().padding(14.dp),
                                    verticalArrangement = Arrangement.spacedBy(8.dp)
                                ) {
                                    item {
                                        Text(
                                            text = selected.turns.joinToString("  ") { it.english.ifBlank { it.romanHindi } },
                                            style = MaterialTheme.typography.bodyLarge,
                                            color = ArmyText,
                                            lineHeight = 26.sp
                                        )
                                        HorizontalDivider(
                                            color = ArmyBorder,
                                            modifier = Modifier.padding(vertical = 10.dp)
                                        )
                                    }
                                    items(selected.turns, key = { "${it.id}-${it.timestampIso}" }) { turn ->
                                        Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                                            Text(
                                                text = turn.english.ifBlank { turn.romanHindi },
                                                style = MaterialTheme.typography.bodyMedium,
                                                color = ArmyText
                                            )
                                            val metaLine = buildString {
                                                append("[")
                                                append(turn.langTag.removePrefix("<|").removeSuffix("|>").uppercase())
                                                append("] ")
                                                append(turn.chinese)
                                                if (turn.english.isNotBlank() && turn.romanHindi.isNotBlank() && turn.romanHindi != turn.english) {
                                                    append("  •  HI: ")
                                                    append(turn.romanHindi)
                                                }
                                            }
                                            Text(
                                                text = metaLine,
                                                style = MaterialTheme.typography.bodySmall,
                                                color = ArmyMuted
                                            )
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun StatusChip(stage: StageState, detail: String) {
    val targetColor = when (stage) {
        StageState.IDLE -> ArmyCard
        StageState.INIT_MODELS -> Color(0xFF1F2B18)
        StageState.LISTENING -> Color(0xFF162814)
        StageState.VAD_SPEECH, StageState.LANG_GATE, StageState.ASR,
        StageState.ZH_GATE, StageState.TRANSLATING, StageState.TRANSLIT -> Color(0xFF223416)
        StageState.ERROR -> Color(0xFF3A1212)
    }
    val dotColor = when (stage) {
        StageState.IDLE -> ArmyMuted
        StageState.INIT_MODELS -> ArmyKhaki
        StageState.LISTENING -> ArmyPhosphor
        StageState.VAD_SPEECH, StageState.LANG_GATE, StageState.ASR,
        StageState.ZH_GATE, StageState.TRANSLATING, StageState.TRANSLIT -> Color(0xFFFACC15)
        StageState.ERROR -> Color(0xFFEF4444)
    }
    val bg by animateColorAsState(targetColor, label = "chipBg")

    Row(
        modifier = Modifier
            .clip(RoundedCornerShape(50))
            .background(bg)
            .border(1.dp, dotColor.copy(alpha = 0.5f), RoundedCornerShape(50))
            .padding(horizontal = 10.dp, vertical = 4.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(6.dp)
    ) {
        Box(
            modifier = Modifier
                .size(7.dp)
                .clip(CircleShape)
                .background(dotColor)
        )
        Text(
            text = detail,
            style = MaterialTheme.typography.labelSmall,
            fontFamily = FontFamily.Monospace,
            fontWeight = FontWeight.Bold,
            color = ArmyText,
            maxLines = 1
        )
    }
}

@Composable
private fun MicSelector(
    mics: List<MicOption>,
    selectedMicId: Int?,
    onSelect: (Int?) -> Unit,
    onOpen: () -> Unit,
    modifier: Modifier = Modifier
) {
    var expanded by remember { mutableStateOf(false) }
    val active = mics.firstOrNull { it.id == selectedMicId } ?: mics.firstOrNull()

    Box(modifier = modifier) {
        OutlinedButton(
            onClick = {
                onOpen()
                expanded = true
            },
            shape = RoundedCornerShape(8.dp),
            border = BorderStroke(1.dp, ArmyBorder),
            contentPadding = PaddingValues(horizontal = 10.dp, vertical = 10.dp),
            modifier = Modifier.fillMaxWidth()
        ) {
            Icon(
                imageVector = Icons.Rounded.Mic,
                contentDescription = null,
                tint = ArmyPhosphor,
                modifier = Modifier.size(16.dp)
            )
            Spacer(Modifier.width(6.dp))
            Text(
                text = active?.name ?: "System Default",
                style = MaterialTheme.typography.labelMedium,
                color = ArmyText,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier.weight(1f)
            )
            Icon(
                imageVector = Icons.Rounded.KeyboardArrowDown,
                contentDescription = null,
                tint = ArmyMuted,
                modifier = Modifier.size(16.dp)
            )
        }

        DropdownMenu(
            expanded = expanded,
            onDismissRequest = { expanded = false },
            containerColor = ArmyPanel
        ) {
            for (mic in mics) {
                DropdownMenuItem(
                    text = {
                        Text(
                            text = mic.name,
                            color = if (mic.id == selectedMicId) ArmyPhosphor else ArmyText,
                            fontWeight = if (mic.id == selectedMicId) FontWeight.Bold else FontWeight.Normal
                        )
                    },
                    onClick = {
                        expanded = false
                        onSelect(mic.id)
                    }
                )
            }
        }
    }
}

@Composable
private fun StartStopButton(
    isRunning: Boolean,
    onStart: () -> Unit,
    onStop: () -> Unit
) {
    Button(
        onClick = if (isRunning) onStop else onStart,
        shape = RoundedCornerShape(8.dp),
        colors = ButtonDefaults.buttonColors(
            containerColor = if (isRunning) ArmyDanger else ArmyOlive,
            contentColor = Color.White
        ),
        contentPadding = PaddingValues(horizontal = 24.dp, vertical = 10.dp)
    ) {
        Icon(
            imageVector = if (isRunning) Icons.Rounded.Stop else Icons.Rounded.PlayArrow,
            contentDescription = null,
            modifier = Modifier.size(18.dp)
        )
        Spacer(Modifier.width(6.dp))
        Text(
            text = if (isRunning) "STOP" else "START",
            fontFamily = FontFamily.Monospace,
            fontWeight = FontWeight.Bold
        )
    }
}
