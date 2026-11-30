import os
import tensorflow as tf

def convert_and_compress():
    keras_path = os.path.join("models", "best_model.keras")
    tflite_path = os.path.join("models", "best_model.tflite")
    
    if not os.path.exists(keras_path):
        raise FileNotFoundError(f"Cannot find model file at {keras_path}")

    print("⚡ Loading Keras model for conversion (compile=False)...")
    # compile=False bypasses custom loss deserialization during export
    native_model = tf.keras.models.load_model(keras_path, compile=False)

    print("⚡ Converting to standard FLOAT32 TFLite format...")
    converter = tf.lite.TFLiteConverter.from_keras_model(native_model)
    tflite_model = converter.convert()

    with open(tflite_path, "wb") as f:
        f.write(tflite_model)

    size_mb = os.path.getsize(tflite_path) / (1024 * 1024)
    print(f"✅ Successfully exported TFLite model to '{tflite_path}' ({size_mb:.2f} MB)")

if __name__ == "__main__":
    convert_and_compress()