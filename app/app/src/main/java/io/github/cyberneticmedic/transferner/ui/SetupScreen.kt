package io.github.cyberneticmedic.transferner.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import android.Manifest
import android.content.pm.PackageManager
import android.os.Build
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.material3.OutlinedButton
import androidx.compose.ui.platform.LocalContext
import androidx.core.content.ContextCompat
import io.github.cyberneticmedic.transferner.data.DownloadController
import io.github.cyberneticmedic.transferner.data.Servers
import io.github.cyberneticmedic.transferner.R

@Composable
fun SetupScreen(vm: AppViewModel) {
    val state by vm.bundle.collectAsState()
    val dl by vm.download.collectAsState()
    val device by vm.device.collectAsState()
    val plan by vm.plan.collectAsState()
    val needed by vm.neededVariant.collectAsState()
    val inUse by vm.inUse.collectAsState()
    var server by remember { mutableStateOf(vm.prefs.server) }
    val downloading = dl is DownloadController.State.Running
    val ctx = LocalContext.current
    // Android 13+: the download's progress notification needs this; the download runs (and shows in the Task
    // Manager) whether or not it is granted, so the answer is not checked (D-051)
    val askNotifications = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { }
    Column(
        Modifier.fillMaxSize().background(C.paper).safeDrawingPadding().verticalScroll(rememberScrollState())
            .padding(horizontal = 22.dp, vertical = 24.dp),
        verticalArrangement = Arrangement.spacedBy(20.dp),
    ) {
        Text("Transferner", fontFamily = FontFamily.Serif, fontWeight = FontWeight.SemiBold, fontSize = 36.sp, color = C.green)
        Text("Plant identification for South Carolina, North Carolina, Georgia and Tennessee.", fontSize = 16.sp, color = C.ink2, lineHeight = 22.sp)
        Fact(R.drawable.ic_photo, C.green, "Works offline once set up. Both models run on this phone; photos never leave it.")
        Fact(R.drawable.ic_list, C.green, "%,d regional plants, including mosses and liverworts. No fungi or lichens."
            .format(inUse?.catalog?.species?.size ?: 4531))
        Fact(R.drawable.ic_warning, C.caution, "It never says a plant is safe. It shows matches, cited trait notes and cautions, and the decision stays yours.")
        Column(
            Modifier.fillMaxWidth().background(C.card, RoundedCornerShape(14.dp)).border(1.dp, C.line, RoundedCornerShape(14.dp)).padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text("Model bundle", fontSize = 16.sp, fontWeight = FontWeight.SemiBold, modifier = Modifier.weight(1f))
                Text("0.5 to 0.8 GB", fontSize = 13.sp, color = C.muted)
            }
            OutlinedTextField(
                value = server, onValueChange = { server = it }, singleLine = true, enabled = !downloading,
                label = { Text("Bundle server (home network or tailnet)") },
                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Uri), modifier = Modifier.fillMaxWidth(),
            )
            Text("Use Wi-Fi. Every file is checked against the bundle's SHA-256 manifest before it is used." +
                (if (Servers.tailnet.isNotEmpty()) " Away from home the app reaches the server over Tailscale." else ""),
                fontSize = 12.5.sp, color = C.muted, lineHeight = 18.sp)
            device?.let { Text("This phone: ${it.label}", fontSize = 12.5.sp, color = C.ink2, lineHeight = 18.sp) }
            Text(
                plan?.let { "Species model for this phone: ${variantName(it.speciesVariant)} on the ${it.speciesRuntime.name} (${it.reason})." }
                    ?: "The app picks the species-model variant that fits this phone: GPU on flagships, CPU (INT8 or INT4) elsewhere.",
                fontSize = 12.5.sp, color = C.ink2, lineHeight = 18.sp)
            needed?.let {
                Text("This phone needs the ${variantName(it)} species model instead of the one installed. Download it to continue (the shared files are kept).",
                    fontSize = 13.sp, color = C.caution, lineHeight = 18.sp)
            }
            when (val d = dl) {
                is DownloadController.State.Running -> {
                    val p = d.p
                    if (p == null || p.totalBytes == 0L) LinearProgressIndicator(Modifier.fillMaxWidth(), color = C.green)
                    else LinearProgressIndicator(progress = { p.doneBytes.toFloat() / p.totalBytes }, modifier = Modifier.fillMaxWidth(), color = C.green)
                    Text(p?.let { "%.0f / %.0f MB · %s · variant %s".format(it.doneBytes / 1048576.0, it.totalBytes / 1048576.0, it.file, it.variant) }
                        ?: if (d.server == null) "Finding the bundle server…" else "Connecting to ${Servers.label(d.server)}…",
                        fontSize = 12.5.sp, color = C.muted)
                    Text("You can leave the app: the download keeps going, with a notification to follow or cancel it. " +
                        "Files already fetched are kept if it stops.", fontSize = 12.5.sp, color = C.muted, lineHeight = 18.sp)
                }
                is DownloadController.State.Failed ->
                    if (d.cancelled) Text("Download cancelled. Tap Download to resume; the files already fetched are kept.", fontSize = 13.sp, color = C.muted)
                    else Text("Download failed: ${d.message}", fontSize = 13.sp, color = C.caution)
                else -> (state as? BundleState.Failed)?.let { Text("Download failed: ${it.message}", fontSize = 13.sp, color = C.caution) }
            }
        }
        Spacer(Modifier.height(4.dp))
        Button(
            onClick = {
                // the foreground service starts inside this tap, while the app is visible (Android 12+ requires it)
                if (vm.download(server) && Build.VERSION.SDK_INT >= 33 &&
                    ContextCompat.checkSelfPermission(ctx, Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED)
                    askNotifications.launch(Manifest.permission.POST_NOTIFICATIONS)
            },
            enabled = !downloading && server.isNotBlank(),
            colors = ButtonDefaults.buttonColors(containerColor = C.green), shape = RoundedCornerShape(12.dp),
            modifier = Modifier.fillMaxWidth().height(52.dp),
        ) { Text(if (downloading) "Downloading…" else "Download and continue", fontSize = 15.sp, fontWeight = FontWeight.SemiBold) }
        if (downloading) OutlinedButton(
            onClick = { vm.cancelDownload() }, shape = RoundedCornerShape(12.dp), modifier = Modifier.fillMaxWidth(),
        ) { Text("Cancel download", color = C.caution) }
        Text("The camera permission is asked next", fontSize = 12.sp, color = C.muted, modifier = Modifier.align(Alignment.CenterHorizontally))
    }
}

@Composable
private fun Fact(icon: Int, tint: androidx.compose.ui.graphics.Color, text: String) {
    Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
        Glyph(icon, null, tint)
        Text(text, fontSize = 14.5.sp, color = C.ink, lineHeight = 20.sp)
    }
}

fun variantName(id: String) = when (id) {
    "gpu" -> "GPU (INT8 weights)"
    "cpu" -> "CPU (dynamic INT8)"
    "cpu-small" -> "CPU low-memory (INT4)"
    else -> id
}
