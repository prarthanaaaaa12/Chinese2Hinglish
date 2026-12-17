package com.offline.zhhitranslator.service

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.database.ContentObserver
import android.net.ConnectivityManager
import android.net.Network
import android.net.NetworkCapabilities
import android.os.Handler
import android.os.Looper
import android.provider.Settings
import com.offline.zhhitranslator.pipeline.RadioStatus
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

/**
 * Monitors device radio state (Airplane mode, Wi-Fi, Cellular, Bluetooth transports)
 * and verifies that the app holds no INTERNET permission.
 * Warns via RadioStatus without blocking offline pipeline operation.
 */
class RadioGuard(private val context: Context) {

    private val connectivityManager =
        context.getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager

    private val _status = MutableStateFlow(computeCurrentStatus())
    val status: StateFlow<RadioStatus> = _status.asStateFlow()

    private val mainHandler = Handler(Looper.getMainLooper())

    private val airplaneObserver = object : ContentObserver(mainHandler) {
        override fun onChange(selfChange: Boolean) {
            refresh()
        }
    }

    private val networkCallback = object : ConnectivityManager.NetworkCallback() {
        override fun onAvailable(network: Network) = refresh()
        override fun onLost(network: Network) = refresh()
        override fun onCapabilitiesChanged(network: Network, caps: NetworkCapabilities) = refresh()
    }

    private var started = false

    fun start() {
        if (started) return
        started = true
        context.contentResolver.registerContentObserver(
            Settings.Global.getUriFor(Settings.Global.AIRPLANE_MODE_ON),
            false,
            airplaneObserver
        )
        runCatching {
            connectivityManager?.registerDefaultNetworkCallback(networkCallback)
        }
        refresh()
    }

    fun stop() {
        if (!started) return
        started = false
        runCatching { context.contentResolver.unregisterContentObserver(airplaneObserver) }
        runCatching { connectivityManager?.unregisterNetworkCallback(networkCallback) }
    }

    fun refresh() {
        _status.value = computeCurrentStatus()
    }

    private fun computeCurrentStatus(): RadioStatus {
        val internetPermAbsent = context.packageManager.checkPermission(
            Manifest.permission.INTERNET,
            context.packageName
        ) != PackageManager.PERMISSION_GRANTED

        val airplane = Settings.Global.getInt(
            context.contentResolver,
            Settings.Global.AIRPLANE_MODE_ON,
            0
        ) == 1

        var wifi = false
        var cell = false
        var bt = false

        runCatching {
            @Suppress("DEPRECATION")
            val networks = connectivityManager?.allNetworks.orEmpty()
            for (net in networks) {
                val caps = connectivityManager?.getNetworkCapabilities(net) ?: continue
                if (caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI)) wifi = true
                if (caps.hasTransport(NetworkCapabilities.TRANSPORT_CELLULAR)) cell = true
                if (caps.hasTransport(NetworkCapabilities.TRANSPORT_BLUETOOTH)) bt = true
            }
        }

        return RadioStatus(
            isInternetPermAbsent = internetPermAbsent,
            airplaneMode = airplane,
            wifiActive = wifi,
            cellularActive = cell,
            bluetoothActive = bt
        )
    }
}
