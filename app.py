import os
import joblib
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS
from tensorflow import keras
import numpy as np
import traceback

app = Flask(__name__)
CORS(app)  # Mengizinkan akses dari aplikasi Flutter (CORS)

# Folder lokasi model disimpan (harus dihasilkan dari Jupyter Notebook)
MODEL_DIR = "saved_model"

# Variabel global untuk menampung model dan artefak
model = None
scaler = None
label_encoder = None
feature_columns = None
numeric_columns = None

def load_artifacts():
    global model, scaler, label_encoder, feature_columns, numeric_columns
    try:
        if not os.path.exists(MODEL_DIR):
            print(f"WARNING: Direktori {MODEL_DIR} tidak ditemukan. Harap jalankan Jupyter Notebook terlebih dahulu!")
            return False
        
        print("Memuat artefak model...")
        model = keras.models.load_model(os.path.join(MODEL_DIR, "model_best.keras"))
        scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.joblib"))
        label_encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder.joblib"))
        feature_columns = joblib.load(os.path.join(MODEL_DIR, "feature_columns.joblib"))
        numeric_columns = joblib.load(os.path.join(MODEL_DIR, "numeric_columns.joblib"))
        print("Artefak model berhasil dimuat!")
        return True
    except Exception as e:
        print(f"Error memuat artefak: {e}")
        return False

# Muat artefak saat server dijalankan
artifacts_loaded = load_artifacts()

@app.route("/", methods=["GET"])
def index():
    if not artifacts_loaded:
        return jsonify({"status": "error", "message": "Model belum dimuat. Jalankan notebook untuk membuat saved_model."}), 500
    return jsonify({"status": "success", "message": "Vehicle Classifier API is running!"})

@app.route("/predict", methods=["POST"])
def predict():
    if not artifacts_loaded:
         return jsonify({"error": "Model tidak tersedia di server. Cek folder saved_model."}), 500

    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No input data provided"}), 400

        # Konversi JSON ke DataFrame
        row = pd.DataFrame([data])
        
        # Samakan urutan kolom persis seperti saat training (isi 0 jika ada yang kurang)
        row = row.reindex(columns=feature_columns, fill_value=0)
        
        # Lakukan scaling untuk kolom numerik
        row[numeric_columns] = scaler.transform(row[numeric_columns])
        
        # Reshape menjadi 3D untuk input 1D-CNN / LSTM: (samples, timesteps, features)
        X_input = row.values.astype(np.float32).reshape(1, len(feature_columns), 1)
        
        # Lakukan prediksi (gunakan direct call model() alih-alih model.predict() untuk menghindari OSError di Windows)
        pred_prob = model(X_input, training=False).numpy()
        
        # Decode hasil prediksi
        pred_class_index = np.argmax(pred_prob, axis=1)[0]
        pred_class = label_encoder.inverse_transform([pred_class_index])[0]
        confidence = float(np.max(pred_prob))
        
        return jsonify({
            "predicted_class": str(pred_class),
            "confidence": confidence,
            "probabilities": {str(cls): float(prob) for cls, prob in zip(label_encoder.classes_, pred_prob[0])}
        })
        
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
