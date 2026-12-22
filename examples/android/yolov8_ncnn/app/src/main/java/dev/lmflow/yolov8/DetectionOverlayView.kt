package dev.lmflow.yolov8

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.Typeface
import android.util.AttributeSet
import android.view.View
import java.util.Locale
import kotlin.math.max

class DetectionOverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
) : View(context, attrs) {

    private val density = resources.displayMetrics.density

    private val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 2.6f * density
    }

    private val labelBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    private val labelTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 13f * density
        typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
    }

    private val boxRect = RectF()
    private val pillRect = RectF()
    private val textBounds = Rect()

    private var detections: List<DetectionBox> = emptyList()
    private var sourceWidth: Int = 0
    private var sourceHeight: Int = 0

    fun updateDetections(boxes: List<DetectionBox>, imgW: Int, imgH: Int) {
        detections = boxes
        sourceWidth = imgW
        sourceHeight = imgH
        invalidate()
    }

    fun clear() {
        detections = emptyList()
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (detections.isEmpty() || sourceWidth <= 0 || sourceHeight <= 0) return

        val viewW = width.toFloat()
        val viewH = height.toFloat()
        if (viewW <= 0f || viewH <= 0f) return

        // Match PreviewView default ScaleType.FILL_CENTER geometry.
        val srcW = sourceWidth.toFloat()
        val srcH = sourceHeight.toFloat()
        val scale = max(viewW / srcW, viewH / srcH)
        val drawnW = srcW * scale
        val drawnH = srcH * scale
        val offsetX = (viewW - drawnW) * 0.5f
        val offsetY = (viewH - drawnH) * 0.5f

        val cornerRadius = 6f * density
        val padH = 6f * density
        val padV = 3f * density

        for (det in detections) {
            val left = offsetX + det.x0 * drawnW
            val top = offsetY + det.y0 * drawnH
            val right = offsetX + det.x1 * drawnW
            val bottom = offsetY + det.y1 * drawnH
            if (right <= 0f || bottom <= 0f || left >= viewW || top >= viewH) continue

            val color = CLASS_PALETTE[det.classId % CLASS_PALETTE.size]
            boxPaint.color = color
            boxRect.set(
                left.coerceIn(0f, viewW),
                top.coerceIn(0f, viewH),
                right.coerceIn(0f, viewW),
                bottom.coerceIn(0f, viewH),
            )
            canvas.drawRoundRect(boxRect, cornerRadius, cornerRadius, boxPaint)

            val caption = String.format(Locale.US, "%s %.0f%%", det.label, det.score * 100f)
            labelTextPaint.getTextBounds(caption, 0, caption.length, textBounds)
            val pillW = textBounds.width() + padH * 2f
            val pillH = textBounds.height() + padV * 2f

            val pillLeft = boxRect.left.coerceIn(0f, max(0f, viewW - pillW))
            val pillTop = if (boxRect.top - pillH >= 0f) boxRect.top - pillH else boxRect.top
            pillRect.set(pillLeft, pillTop, pillLeft + pillW, pillTop + pillH)

            labelBgPaint.color = (color and 0x00FFFFFF) or (0xD8 shl 24)
            canvas.drawRoundRect(pillRect, 4f * density, 4f * density, labelBgPaint)
            canvas.drawText(
                caption,
                pillLeft + padH,
                pillTop + padV + textBounds.height().toFloat(),
                labelTextPaint,
            )
        }
    }

    companion object {
        private val CLASS_PALETTE = intArrayOf(
            Color.rgb(0, 229, 255),
            Color.rgb(255, 82, 82),
            Color.rgb(105, 240, 174),
            Color.rgb(255, 215, 64),
            Color.rgb(179, 136, 255),
            Color.rgb(255, 110, 64),
            Color.rgb(64, 196, 255),
            Color.rgb(255, 64, 129),
            Color.rgb(178, 255, 89),
            Color.rgb(255, 171, 64),
            Color.rgb(124, 77, 255),
            Color.rgb(29, 233, 182),
            Color.rgb(234, 128, 252),
            Color.rgb(255, 234, 0),
            Color.rgb(68, 138, 255),
            Color.rgb(255, 128, 171),
        )
    }
}
