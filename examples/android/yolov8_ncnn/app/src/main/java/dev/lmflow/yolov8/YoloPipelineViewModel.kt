package dev.lmflow.yolov8

import android.app.Application
import android.util.Log
import androidx.camera.core.ImageProxy
import androidx.lifecycle.AndroidViewModel
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

class YoloPipelineViewModel(application: Application) : AndroidViewModel(application) {

    private val engineRef = AtomicReference<LmFlowYoloEngine?>(null)
    private val lifecycleExecutor = Executors.newSingleThreadExecutor()
    private val switching = AtomicBoolean(false)

    @Volatile
    var useVulkan: Boolean = false
        private set

    @Volatile
    var targetSize: Int = 320
        private set

    @Volatile
    var lastError: String? = null
        private set

    @Volatile
    var gpuName: String = "probing..."
        private set

    private var paramFile: File? = null
    private var binFile: File? = null
    private var yamlTemplate: String = ""

    fun isSwitching(): Boolean = switching.get()

    fun ensureInitialized(onReady: (() -> Unit)? = null) {
        if (engineRef.get() != null) {
            onReady?.invoke()
            return
        }
        rebuildEngine(useVulkan, targetSize, onReady)
    }

    fun submitZeroCopyFrame(imageProxy: ImageProxy, mirrorHorizontal: Boolean): Boolean {
        val eng = engineRef.get()
        if (eng == null || switching.get()) {
            imageProxy.close()
            return false
        }
        return eng.submitZeroCopyFrame(imageProxy, mirrorHorizontal)
    }

    fun poll(): YoloTelemetry? = engineRef.get()?.poll()

    fun onHostStart() {
        lifecycleExecutor.execute {
            val eng = engineRef.get()
            if (eng == null) {
                prepareAndBuildLocked(useVulkan, targetSize)
            } else {
                eng.resume()
            }
        }
    }

    fun onHostStop() {
        lifecycleExecutor.execute {
            engineRef.get()?.pause()
        }
    }

    fun resetGraph(onDone: (() -> Unit)? = null) {
        lifecycleExecutor.execute {
            val eng = engineRef.get()
            if (eng != null) {
                eng.pause()
                eng.resume()
            }
            onDone?.invoke()
        }
    }

    fun toggleBackend(onDone: (() -> Unit)? = null) {
        val nextVulkan = !useVulkan
        rebuildEngine(nextVulkan, targetSize, onDone)
    }

    fun toggleTargetSize(onDone: (() -> Unit)? = null) {
        val nextSize = if (targetSize == 320) 640 else 320
        rebuildEngine(useVulkan, nextSize, onDone)
    }

    private fun rebuildEngine(nextVulkan: Boolean, nextSize: Int, onDone: (() -> Unit)?) {
        if (!switching.compareAndSet(false, true)) return
        lifecycleExecutor.execute {
            try {
                useVulkan = nextVulkan
                targetSize = nextSize
                prepareAndBuildLocked(nextVulkan, nextSize)
            } finally {
                switching.set(false)
                onDone?.invoke()
            }
        }
    }

    private fun prepareAndBuildLocked(vulkan: Boolean, size: Int) {
        try {
            val app = getApplication<Application>()
            if (paramFile == null || binFile == null || yamlTemplate.isEmpty()) {
                paramFile = extractAssetIfNeeded(app, "yolov8n.ncnn.param")
                binFile = extractAssetIfNeeded(app, "yolov8n.ncnn.bin")
                yamlTemplate = app.assets.open("yolo_pipeline.yaml").bufferedReader().use { it.readText() }
                gpuName = LmFlowYoloEngine.gpuName()
            }

            val old = engineRef.getAndSet(null)
            old?.close()

            val yaml = yamlTemplate
                .replace("__PARAM_PATH__", paramFile!!.absolutePath)
                .replace("__BIN_PATH__", binFile!!.absolutePath)
                .replace("__USE_VULKAN__", if (vulkan) "true" else "false")
                .replace("__TARGET_SIZE__", size.toString())

            val fresh = LmFlowYoloEngine.create(yaml)
            engineRef.set(fresh)
            lastError = null
        } catch (t: Throwable) {
            Log.e(TAG, "Failed to initialize LMFlow YOLOv8n engine", t)
            lastError = t.message ?: t.javaClass.simpleName
        }
    }

    private fun extractAssetIfNeeded(app: Application, name: String): File {
        val dst = File(app.filesDir, name)
        val expectedBytes = runCatching { app.assets.openFd(name).use { it.length } }.getOrDefault(-1L)
        if (dst.exists() && ((expectedBytes > 0L && dst.length() == expectedBytes) || (expectedBytes < 0L && dst.length() > 0L))) {
            return dst
        }
        val tmp = File(app.filesDir, "$name.tmp")
        app.assets.open(name).use { input ->
            tmp.outputStream().use { output ->
                input.copyTo(output, bufferSize = 64 * 1024)
            }
        }
        if (dst.exists()) dst.delete()
        tmp.renameTo(dst)
        return dst
    }

    override fun onCleared() {
        lifecycleExecutor.execute {
            engineRef.getAndSet(null)?.close()
        }
        lifecycleExecutor.shutdown()
        super.onCleared()
    }

    companion object {
        private const val TAG = "LMFlowYoloV8"
    }
}
