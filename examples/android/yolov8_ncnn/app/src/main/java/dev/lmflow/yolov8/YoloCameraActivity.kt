package dev.lmflow.yolov8

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import android.util.Size
import android.widget.Button
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicLong

class YoloCameraActivity : AppCompatActivity() {

    private val viewModel: YoloPipelineViewModel by viewModels()

    private lateinit var previewView: PreviewView
    private lateinit var detectionOverlay: DetectionOverlayView
    private lateinit var hudText: TextView
    private lateinit var backendButton: Button
    private lateinit var sizeButton: Button
    private lateinit var flipButton: Button
    private lateinit var resetButton: Button

    private lateinit var analysisExecutor: ExecutorService
    private val mainHandler = Handler(Looper.getMainLooper())

    private var cameraProvider: ProcessCameraProvider? = null
    private var lensFacing: Int = CameraSelector.LENS_FACING_BACK
    private var pollingActive = false

    private val camFrameCounter = AtomicLong(0L)
    private var lastFpsSampleMs = 0L
    private var lastCamCount = 0L
    private var lastProcessedCount = 0L
    private var measuredCamFps = 0.0
    private var measuredDetFps = 0.0
    private var latestResult: YoloFrameResult? = null
    private var lastLogMs = 0L

    private val requestPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) { granted ->
        if (granted) {
            startCamera()
        } else {
            Toast.makeText(this, R.string.camera_permission_rationale, Toast.LENGTH_LONG).show()
            hudText.text = getString(R.string.camera_permission_rationale)
        }
    }

    private val pollRunnable = object : Runnable {
        override fun run() {
            if (!pollingActive) return
            pollAndRender()
            mainHandler.postDelayed(this, POLL_INTERVAL_MS)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_yolo_camera)

        previewView = findViewById(R.id.previewView)
        detectionOverlay = findViewById(R.id.detectionOverlay)
        hudText = findViewById(R.id.hudText)
        backendButton = findViewById(R.id.backendButton)
        sizeButton = findViewById(R.id.sizeButton)
        flipButton = findViewById(R.id.flipButton)
        resetButton = findViewById(R.id.resetButton)

        analysisExecutor = Executors.newSingleThreadExecutor()

        syncButtonLabels()
        viewModel.ensureInitialized {
            runOnUiThread { syncButtonLabels() }
        }

        backendButton.setOnClickListener {
            hudText.text = "Switching NCNN backend..."
            detectionOverlay.clear()
            latestResult = null
            resetFpsWindow()
            viewModel.toggleBackend {
                runOnUiThread { syncButtonLabels() }
            }
        }

        sizeButton.setOnClickListener {
            hudText.text = "Rebuilding LMFlow graph for new input size..."
            detectionOverlay.clear()
            latestResult = null
            resetFpsWindow()
            viewModel.toggleTargetSize {
                runOnUiThread { syncButtonLabels() }
            }
        }

        flipButton.setOnClickListener {
            lensFacing = if (lensFacing == CameraSelector.LENS_FACING_BACK) {
                CameraSelector.LENS_FACING_FRONT
            } else {
                CameraSelector.LENS_FACING_BACK
            }
            detectionOverlay.clear()
            bindCameraUseCases()
        }

        resetButton.setOnClickListener {
            resetFpsWindow()
            viewModel.resetGraph()
        }

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED
        ) {
            startCamera()
        } else {
            requestPermissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    override fun onStart() {
        super.onStart()
        viewModel.onHostStart()
        resetFpsWindow()
        pollingActive = true
        mainHandler.post(pollRunnable)
    }

    override fun onStop() {
        pollingActive = false
        mainHandler.removeCallbacks(pollRunnable)
        viewModel.onHostStop()
        super.onStop()
    }

    override fun onDestroy() {
        analysisExecutor.shutdown()
        super.onDestroy()
    }

    private fun syncButtonLabels() {
        backendButton.setText(
            if (viewModel.useVulkan) R.string.btn_backend_vulkan else R.string.btn_backend_cpu,
        )
        sizeButton.setText(
            if (viewModel.targetSize == 640) R.string.btn_size_640 else R.string.btn_size_320,
        )
    }

    private fun resetFpsWindow() {
        lastFpsSampleMs = SystemClock.elapsedRealtime()
        lastCamCount = camFrameCounter.get()
        lastProcessedCount = 0L
        measuredCamFps = 0.0
        measuredDetFps = 0.0
    }

    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            cameraProvider = future.get()
            bindCameraUseCases()
        }, ContextCompat.getMainExecutor(this))
    }

    private fun bindCameraUseCases() {
        val provider = cameraProvider ?: return
        val selector = CameraSelector.Builder().requireLensFacing(lensFacing).build()

        val preview = Preview.Builder().build().also {
            it.surfaceProvider = previewView.surfaceProvider
        }

        val resolutionSelector = ResolutionSelector.Builder()
            .setResolutionStrategy(
                ResolutionStrategy(
                    Size(640, 480),
                    ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER,
                ),
            )
            .build()

        val imageAnalysis = ImageAnalysis.Builder()
            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .setResolutionSelector(resolutionSelector)
            .build()

        imageAnalysis.setAnalyzer(analysisExecutor) { imageProxy ->
            camFrameCounter.incrementAndGet()
            val mirror = (lensFacing == CameraSelector.LENS_FACING_FRONT)
            viewModel.submitZeroCopyFrame(imageProxy, mirror)
        }

        try {
            provider.unbindAll()
            provider.bindToLifecycle(this, selector, preview, imageAnalysis)
        } catch (exc: Exception) {
            Log.e(TAG, "CameraX bind failed", exc)
            hudText.text = "CameraX bind failed: ${exc.message}"
        }
    }

    private fun pollAndRender() {
        val err = viewModel.lastError
        if (err != null) {
            hudText.text = "LMFlow YOLOv8n error:\n$err"
            return
        }
        if (viewModel.isSwitching()) {
            return
        }

        val telemetry = viewModel.poll() ?: return
        val res = telemetry.result
        if (telemetry.hasResult && res != null) {
            latestResult = res
            detectionOverlay.updateDetections(res.detections, res.imgWidth, res.imgHeight)
        }

        val nowMs = SystemClock.elapsedRealtime()
        if (lastFpsSampleMs == 0L) {
            lastFpsSampleMs = nowMs
            lastCamCount = camFrameCounter.get()
            lastProcessedCount = telemetry.processed
        } else if (nowMs - lastFpsSampleMs >= 500L) {
            val dtSec = (nowMs - lastFpsSampleMs) / 1000.0
            val curCam = camFrameCounter.get()
            val curProc = telemetry.processed
            if (curProc >= lastProcessedCount) {
                measuredCamFps = (curCam - lastCamCount) / dtSec
                measuredDetFps = (curProc - lastProcessedCount) / dtSec
            }
            lastFpsSampleMs = nowMs
            lastCamCount = curCam
            lastProcessedCount = curProc
        }

        val cur = latestResult
        val backendLabel = when (cur?.backend) {
            "vulkan" -> "VULKAN FP16 (${viewModel.gpuName})"
            "cpu" -> "CPU 4T (FP16)"
            else -> if (viewModel.useVulkan) "VULKAN (loading)" else "CPU 4T (loading)"
        }
        val topSummary = if (cur == null || cur.detections.isEmpty()) {
            "none"
        } else {
            cur.detections.take(3).joinToString(", ") {
                String.format(Locale.US, "%s %.0f%%", it.label, it.score * 100f)
            }
        }
        val padLabel = if (cur != null) "${cur.padWidth}x${cur.padHeight}" else "${viewModel.targetSize}px"
        val loads = cur?.modelLoads ?: 1L
        val detCount = cur?.detections?.size ?: 0
        val inferLastMs = cur?.inferMs ?: (telemetry.inferAvgUs / 1000.0)

        val hudLine = String.format(
            Locale.US,
            "LMFlow v0.7.0 + NCNN YOLOv8n · Session #%d (loads=%d)\n" +
                "Backend: %s\n" +
                "Input: %s  |  FPS: cam=%.1f det=%.1f  |  Objs: %d\n" +
                "Pre: %.1fms  |  Infer: %.1fms (avg %.1f / max %.1f)\n" +
                "Post: %.2fms  |  Leases: %d  |  Drops: in=%d pol=%d\n" +
                "Top: %s",
            telemetry.session,
            loads,
            backendLabel,
            padLabel,
            measuredCamFps,
            measuredDetFps,
            detCount,
            telemetry.preprocessAvgUs / 1000.0,
            inferLastMs,
            telemetry.inferAvgUs / 1000.0,
            telemetry.inferMaxUs / 1000.0,
            telemetry.postprocessAvgUs / 1000.0,
            telemetry.activeLeases,
            telemetry.ingressDrops,
            telemetry.pollerDrops,
            topSummary,
        )
        hudText.text = hudLine
        if (nowMs - lastLogMs >= 1500L) {
            lastLogMs = nowMs
            Log.i(TAG, "TELEMETRY: " + hudLine.replace("\n", " || "))
        }
    }

    companion object {
        private const val TAG = "LMFlowYoloV8"
        private const val POLL_INTERVAL_MS = 16L
    }
}
