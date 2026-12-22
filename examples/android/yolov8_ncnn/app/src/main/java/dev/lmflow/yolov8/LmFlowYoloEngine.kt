package dev.lmflow.yolov8

import android.graphics.PixelFormat
import androidx.camera.core.ImageProxy
import org.json.JSONObject
import java.io.Closeable
import java.nio.ByteBuffer
import java.util.concurrent.locks.ReentrantReadWriteLock
import kotlin.concurrent.read
import kotlin.concurrent.write

data class DetectionBox(
    val classId: Int,
    val label: String,
    val score: Float,
    val x0: Float,
    val y0: Float,
    val x1: Float,
    val y1: Float,
)

data class YoloFrameResult(
    val backend: String,
    val inferMs: Double,
    val modelLoads: Long,
    val imgWidth: Int,
    val imgHeight: Int,
    val padWidth: Int,
    val padHeight: Int,
    val preUs: Long,
    val postUs: Long,
    val detections: List<DetectionBox>,
)

data class YoloTelemetry(
    val hasResult: Boolean,
    val session: Long,
    val submitted: Long,
    val processed: Long,
    val ingressDrops: Long,
    val pollerDrops: Long,
    val queued: Long,
    val activeLeases: Long,
    val preprocessAvgUs: Double,
    val inferAvgUs: Double,
    val inferMaxUs: Long,
    val postprocessAvgUs: Double,
    val result: YoloFrameResult?,
)

class LmFlowYoloEngine private constructor(
    private var nativeHandle: Long,
) : Closeable {

    private val lock = ReentrantReadWriteLock()

    fun submitZeroCopyFrame(imageProxy: ImageProxy, mirrorHorizontal: Boolean): Boolean {
        val closeByCaller: Boolean = lock.read {
            val handle = nativeHandle
            if (handle == 0L || imageProxy.format != PixelFormat.RGBA_8888 || imageProxy.planes.isEmpty()) {
                true
            } else {
                val plane = imageProxy.planes[0]
                val buffer = plane.buffer
                if (!buffer.isDirect) {
                    true
                } else {
                    val status = nativeSubmitFrame(
                        handle = handle,
                        imageProxy = imageProxy,
                        directBuffer = buffer,
                        bufferPos = buffer.position(),
                        bufferLimit = buffer.limit(),
                        width = imageProxy.width,
                        height = imageProxy.height,
                        rowStride = plane.rowStride,
                        pixelStride = plane.pixelStride,
                        rotationDeg = imageProxy.imageInfo.rotationDegrees,
                        mirrorH = mirrorHorizontal,
                        timestampUs = imageProxy.imageInfo.timestamp / 1000L,
                    )
                    status == SUBMIT_NOT_ADOPTED
                }
            }
        }
        if (closeByCaller) {
            imageProxy.close()
            return false
        }
        return true
    }

    fun poll(): YoloTelemetry? {
        val rawJson = lock.read {
            val handle = nativeHandle
            if (handle == 0L) null else nativePoll(handle)
        } ?: return null
        return parseTelemetry(rawJson)
    }

    fun pause(): Boolean = lock.read {
        val handle = nativeHandle
        handle != 0L && nativePause(handle)
    }

    fun resume(): Boolean = lock.read {
        val handle = nativeHandle
        handle != 0L && nativeResume(handle)
    }

    override fun close() {
        val handleToDestroy = lock.write {
            val h = nativeHandle
            nativeHandle = 0L
            h
        }
        if (handleToDestroy != 0L) {
            nativeDestroy(handleToDestroy)
        }
    }

    private external fun nativeSubmitFrame(
        handle: Long,
        imageProxy: ImageProxy,
        directBuffer: ByteBuffer,
        bufferPos: Int,
        bufferLimit: Int,
        width: Int,
        height: Int,
        rowStride: Int,
        pixelStride: Int,
        rotationDeg: Int,
        mirrorH: Boolean,
        timestampUs: Long,
    ): Int

    private external fun nativePoll(handle: Long): String?
    private external fun nativePause(handle: Long): Boolean
    private external fun nativeResume(handle: Long): Boolean
    private external fun nativeDestroy(handle: Long)

    companion object {
        private const val SUBMIT_NOT_ADOPTED = 2

        init {
            System.loadLibrary("lmflow_yolov8_jni")
        }

        fun gpuName(): String = nativeGpuName()

        fun create(yaml: String): LmFlowYoloEngine {
            val handle = nativeCreate(yaml, ImageProxy::class.java)
            require(handle != 0L) { "Failed to create LMFlow YOLOv8n graph; inspect logcat LMFlowYoloV8" }
            return LmFlowYoloEngine(handle)
        }

        @JvmStatic
        private external fun nativeGpuName(): String

        @JvmStatic
        private external fun nativeCreate(yaml: String, imageProxyClass: Class<ImageProxy>): Long

        private fun parseTelemetry(raw: String): YoloTelemetry {
            val root = JSONObject(raw)
            val resObj = root.optJSONObject("result")
            val frameResult = resObj?.let { obj ->
                val detArr = obj.optJSONArray("detections")
                val boxes = ArrayList<DetectionBox>(detArr?.length() ?: 0)
                if (detArr != null) {
                    for (i in 0 until detArr.length()) {
                        val d = detArr.getJSONObject(i)
                        boxes.add(
                            DetectionBox(
                                classId = d.optInt("cls", 0),
                                label = d.optString("label", "obj"),
                                score = d.optDouble("score", 0.0).toFloat(),
                                x0 = d.optDouble("x0", 0.0).toFloat(),
                                y0 = d.optDouble("y0", 0.0).toFloat(),
                                x1 = d.optDouble("x1", 0.0).toFloat(),
                                y1 = d.optDouble("y1", 0.0).toFloat(),
                            ),
                        )
                    }
                }
                YoloFrameResult(
                    backend = obj.optString("backend", "cpu"),
                    inferMs = obj.optDouble("infer_ms", 0.0),
                    modelLoads = obj.optLong("model_loads", 1L),
                    imgWidth = obj.optInt("img_w", 0),
                    imgHeight = obj.optInt("img_h", 0),
                    padWidth = obj.optInt("pad_w", 0),
                    padHeight = obj.optInt("pad_h", 0),
                    preUs = obj.optLong("pre_us", 0L),
                    postUs = obj.optLong("post_us", 0L),
                    detections = boxes,
                )
            }

            return YoloTelemetry(
                hasResult = root.optBoolean("has_result", false),
                session = root.optLong("session", 0L),
                submitted = root.optLong("submitted", 0L),
                processed = root.optLong("processed", 0L),
                ingressDrops = root.optLong("ingress_drops", 0L),
                pollerDrops = root.optLong("poller_drops", 0L),
                queued = root.optLong("queued", 0L),
                activeLeases = root.optLong("active_leases", 0L),
                preprocessAvgUs = root.optDouble("preprocess_avg_us", 0.0),
                inferAvgUs = root.optDouble("infer_avg_us", 0.0),
                inferMaxUs = root.optLong("infer_max_us", 0L),
                postprocessAvgUs = root.optDouble("postprocess_avg_us", 0.0),
                result = frameResult,
            )
        }
    }
}
