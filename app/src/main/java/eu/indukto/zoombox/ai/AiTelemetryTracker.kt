package eu.indukto.zoombox.ai

/**
 * Zero-network, rolling local latency tracker for TerasFrame modules (v5.4).
 * Exposed only inside hidden diagnostics in Settings for on-device tuning.
 */
object AiTelemetryTracker {
    private const val ALPHA = 0.2f
    private val emaMs = LinkedHashMap<String, Float>()

    @Synchronized
    fun record(moduleName: String, durationMs: Float) {
        val safe = durationMs.coerceAtLeast(0f)
        val prev = emaMs[moduleName]
        emaMs[moduleName] = if (prev == null) safe else prev * (1f - ALPHA) + safe * ALPHA
    }

    @Synchronized
    fun snapshot(): Map<String, Float> = LinkedHashMap(emaMs)

    @Synchronized
    fun clear() {
        emaMs.clear()
    }
}
