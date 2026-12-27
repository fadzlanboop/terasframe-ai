package eu.indukto.zoombox.ai

import android.graphics.Bitmap
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Reusable buffer & small bitmap pool for CameraX -> LiteRT preprocessing (v5.2).
 * Cuts per-frame heap allocations and GC pauses to keep preview silky at 60 FPS.
 */
class BitmapFramePool(
    private val width: Int,
    private val height: Int,
    private val inputFloatCount: Int
) {
    private var reusableBitmap: Bitmap? = null
    private var reusablePixels: IntArray? = null
    private var reusableFloatBuffer: ByteBuffer? = null

    @Synchronized
    fun acquireBitmap(): Bitmap {
        val existing = reusableBitmap
        if (existing != null && !existing.isRecycled && existing.width == width && existing.height == height) {
            return existing
        }
        val created = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        reusableBitmap = created
        return created
    }

    @Synchronized
    fun acquirePixels(): IntArray {
        val size = width * height
        val existing = reusablePixels
        if (existing != null && existing.size == size) return existing
        return IntArray(size).also { reusablePixels = it }
    }

    @Synchronized
    fun acquireFloatBuffer(): ByteBuffer {
        val bytes = inputFloatCount * 4
        val existing = reusableFloatBuffer
        if (existing != null && existing.capacity() == bytes) {
            existing.rewind()
            return existing
        }
        return ByteBuffer.allocateDirect(bytes)
            .order(ByteOrder.nativeOrder())
            .also { reusableFloatBuffer = it }
    }

    @Synchronized
    fun release() {
        reusableBitmap?.let {
            if (!it.isRecycled) runCatching { it.recycle() }
        }
        reusableBitmap = null
        reusablePixels = null
        reusableFloatBuffer = null
    }
}
