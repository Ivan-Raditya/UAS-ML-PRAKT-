import os
import json
import joblib
import numpy as np
import tensorflow as tf

def main():
    print("Loading models and artifacts...")
    MODEL_DIR = "saved_model"
    
    model = tf.keras.models.load_model(os.path.join(MODEL_DIR, "model_best.keras"))
    
    print("Converting Keras model to TFLite (No Optimization to avoid OpVersion mismatch)...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    
    # DO NOT USE Optimize.DEFAULT, it often forces newer Op versions!
    # converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    
    # Try to disable some experimental flags
    if hasattr(converter, '_experimental_disable_batchmatmul'):
        converter._experimental_disable_batchmatmul = True

    tflite_model = converter.convert()
    tflite_path = os.path.join(MODEL_DIR, "model_best.tflite")
    with open(tflite_path, "wb") as f:
        f.write(tflite_model)
    print(f"Saved TFLite model to {tflite_path}")

if __name__ == "__main__":
    main()
