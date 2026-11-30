# Medical Image Diagnosis AI Pipeline

An end-to-end edge computing and deep learning system built to analyze Chest X-ray scans and identify conditions: COVID, Normal, Pneumonia, and Tuberculosis.

## 🚀 Execution Guide

1. **Train Model:** Run `python training/train_pipeline.py`
2. **Compress for Mobile:** Run `python training/export_tflite.py`
3. **Run Web Test Interface:** `streamlit run streamlit_app/app.py`
4. **Compile Android Target:** Load `android_app/` in Android Studio and compile Release APK.
