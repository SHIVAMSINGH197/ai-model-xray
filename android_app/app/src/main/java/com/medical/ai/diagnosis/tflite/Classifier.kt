package com.medical.ai.diagnosis.tflite

import android.content.Context
import android.graphics.Bitmap
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.support.common.FileUtil
import org.tensorflow.lite.support.common.ops.NormalizeOp
import org.tensorflow.lite.support.image.ImageProcessor
import org.tensorflow.lite.support.image.TensorImage
import org.tensorflow.lite.support.image.ops.ResizeOp
import org.tensorflow.lite.support.tensorbuffer.TensorBuffer
import java.nio.ByteBuffer

class Classifier(context: Context) {
    private var interpreter: Interpreter
    private var labels: List<String>
    private val dimSize = 224

    init {
        // Automatically reads your assets folder mapping
        val modelBuffer: ByteBuffer = FileUtil.loadMappedFile(context, "best_model.tflite")
        interpreter = Interpreter(modelBuffer)
        labels = FileUtil.loadLabels(context, "labels.txt")
    }

    fun classifyImage(bitmap: Bitmap): Pair<String, Float> {
        // Preprocess bitmap image dynamically to match DenseNet shape: [1, 224, 224, 3]
        val imageProcessor = ImageProcessor.Builder()
            .add(ResizeOp(dimSize, dimSize, ResizeOp.ResizeMethod.BILINEAR))
            .add(NormalizeOp(0.0f, 255.0f)) // Scales pixels down to [0,1] just like Python training
            .build()

        var tensorImage = TensorImage(DataType.FLOAT32)
        tensorImage.load(bitmap)
        tensorImage = imageProcessor.process(tensorImage)

        // Setup output vector structure based on total category classes
        val outputBuffer = TensorBuffer.createFixedSize(intArrayOf(1, labels.size), DataType.FLOAT32)
        
        // Execute inference locally on device
        interpreter.run(tensorImage.buffer, outputBuffer.buffer.rewind())

        // Extract the target index with the highest confidence calculation
        val scores = outputBuffer.floatArray
        var maxIdx = 0
        var maxScore = 0.0f
        
        for (i in scores.indices) {
            if (scores[i] > maxScore) {
                maxScore = scores[i]
                maxIdx = i
            }
        }
        return Pair(labels[maxIdx], maxScore * 100)
    }
}