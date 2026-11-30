import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.preprocessing.image import ImageDataGenerator

TEST_DIR = "dataset/test"
MODEL_PATH = "models/best_model.keras"
REPORTS_DIR = "reports"
os.makedirs(REPORTS_DIR, exist_ok=True)

def evaluate_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Train the model first.")

    print(f"Loading trained weights from {MODEL_PATH}...")
    model = tf.keras.models.load_model(MODEL_PATH)

    # Prepare pure unaugmented test dataloader
    test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)
    test_gen = test_datagen.flow_from_directory(
        TEST_DIR,
        target_size=(224, 224),
        batch_size=32,
        class_mode="categorical",
        shuffle=False
    )

    class_labels = list(test_gen.class_indices.keys())
    print(f"\nEvaluating on {test_gen.samples} test images across classes: {class_labels}\n")

    # 1. Overall Loss and Accuracy
    loss, accuracy = model.evaluate(test_gen, verbose=1)
    print(f"\n==========================================")
    print(f" Test Loss:     {loss:.4f}")
    print(f" Test Accuracy: {accuracy * 100:.2f}%")
    print(f"==========================================\n")

    # 2. Detailed Classification Metrics
    predictions = model.predict(test_gen, verbose=1)
    y_pred = np.argmax(predictions, axis=1)
    y_true = test_gen.classes

    report = classification_report(y_true, y_pred, target_names=class_labels, digits=4)
    print("Classification Report:")
    print(report)

    with open(os.path.join(REPORTS_DIR, "classification_report.txt"), "w") as f:
        f.write(f"Test Accuracy: {accuracy * 100:.2f}%\nTest Loss: {loss:.4f}\n\n")
        f.write(report)

    # 3. Confusion Matrix Plot
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_labels, yticklabels=class_labels)
    plt.title("5-Class Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual True Label")
    plt.tight_layout()
    cm_path = os.path.join(REPORTS_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=300)
    plt.close()

    print(f"Saved evaluation metrics to '{REPORTS_DIR}/classification_report.txt'")
    print(f"Saved confusion matrix plot to '{cm_path}'")

if __name__ == "__main__":
    evaluate_model()