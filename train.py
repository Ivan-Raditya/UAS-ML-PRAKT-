# %% [markdown]
# # UAS Praktikum Machine Learning — Klasifikasi Kategori Kendaraan
# ### Perbandingan Arsitektur Deep Learning: **1D-CNN vs LSTM**
# 
# **Dataset:** `2023_Car_Model_Dataset.csv`
# **Target:** `VehicleClass` (hasil normalisasi dari kolom `Body Type`) → SUV, Sedan, Coupe, Hatchback, Sports, Truck, Convertible, Wagon, Van/MPV, Other
# **Fitur:** spesifikasi teknis kendaraan (Horsepower, Torque, Fuel Economy, Price, Doors, Cylinders, Model Year, Transmission, Drivetrain, dll.)
# 
# **Alur notebook ini:**
# 1. Input & Preprocessing (termasuk *data cleaning* ekstensif — dataset mentah sangat tidak rapi)
# 2. Data Splitting (70:20:10) & SMOTE
# 3. Pemodelan 1D-CNN & LSTM
# 4. Evaluasi & Visualisasi Komparasi
# 5. Model Checkpointing (persiapan integrasi ke GUI Flutter via Flask)
# 
# > **Catatan:** Dataset ini jauh lebih kotor dibanding dataset acuan pada jurnal (Sugianto & Wahyuningsih, 2025). Horsepower/Torque berupa teks campur satuan, Price campur mata uang ($ dan Rs/Lakh India), dan `Number of Doors`/`Number of Cylinders` rusak akibat auto-format Excel (mis. `"2-4"` menjadi `"02-Apr"`). Bagian *Preprocessing* di bawah ini melakukan rekayasa fitur (feature engineering) untuk mengatasi hal tersebut — ini adalah bagian penting yang bisa dijelaskan di laporan sebagai tantangan nyata data science.

# %% [markdown]
# ## 0. Setup — Install & Import Library
# Jalankan sel ini pertama kali di Google Colab.

# %%
# Install library tambahan yang belum tersedia default di Google Colab
# !pip install -q imbalanced-learn  # (Komentar otomatis: skip command system)

# %%
import os
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

warnings.filterwarnings("ignore")
np.random.seed(42)
tf.random.set_seed(42)

print("TensorFlow version:", tf.__version__)

# %% [markdown]
# ## 1. Input: Upload & Muat Dataset
# Jalankan sel di bawah untuk mengunggah file `2023_Car_Model_Dataset.csv` dari komputer kamu ke Google Colab.
# Jika notebook dijalankan di lingkungan lain (bukan Colab), cukup taruh file CSV di folder yang sama lalu lewati sel upload ini.

# %%
# Khusus Google Colab: upload file CSV secara interaktif
try:
    from google.colab import files
    uploaded = files.upload()
    DATA_PATH = list(uploaded.keys())[0]
except ImportError:
    # Jika bukan di Colab, sesuaikan path berikut
    DATA_PATH = "2023 Car Model Dataset.csv"

print("Menggunakan file:", DATA_PATH)

# %%
# Kolom pada dataset dipisahkan oleh titik-koma (;), bukan koma biasa
df_raw = pd.read_csv(DATA_PATH, sep=";", engine="python", on_bad_lines="skip")

print(f"Jumlah baris: {df_raw.shape[0]} | Jumlah kolom: {df_raw.shape[1]}")
df_raw.head()

# %% [markdown]
# ## 2. Data Cleaning & Feature Engineering
# Fungsi-fungsi berikut mengekstrak nilai numerik dari teks bebas menggunakan *regex*, menyatukan satuan yang berbeda (Nm → lb-ft, km/l → mpg, Rs/Lakh → USD), serta memperbaiki data yang rusak akibat auto-format Excel.

# %%
MONTH_MAP = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
             "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12}


def extract_mean_number(text, lo=None, hi=None):
    """Ambil semua angka dalam teks, plus konversi nama bulan (akibat
    korupsi auto-format Excel pada rentang seperti '2-4' -> '02-Apr'),
    lalu kembalikan rata-ratanya (opsional dibatasi rentang lo-hi)."""
    if pd.isna(text):
        return np.nan
    s = str(text).lower()
    nums = [float(x) for x in re.findall(r"\d+\.?\d*", s)]
    for m, v in MONTH_MAP.items():
        if m in s:
            nums.append(v)
    if lo is not None:
        nums = [n for n in nums if lo <= n <= hi]
    return float(np.mean(nums)) if nums else np.nan


def extract_horsepower(text):
    if pd.isna(text):
        return np.nan
    nums = [float(x) for x in re.findall(r"\d+\.?\d*", str(text))]
    return float(np.mean(nums)) if nums else np.nan


def extract_torque_lbft(text):
    """Torsi ditulis campur lb-ft dan Nm -> disatukan ke satuan lb-ft."""
    if pd.isna(text):
        return np.nan
    vals = []
    for chunk in str(text).lower().split(","):
        nums = [float(x) for x in re.findall(r"\d+\.?\d*", chunk)]
        if not nums:
            continue
        v = np.mean(nums)
        if "nm" in chunk:
            v = v / 1.35582  # 1 lb-ft = 1.35582 Nm
        vals.append(v)
    return float(np.mean(vals)) if vals else np.nan


def extract_fuel_economy_mpg(text):
    """Fuel economy campur mpg dan km/l -> disatukan ke satuan mpg."""
    if pd.isna(text):
        return np.nan
    s = str(text).lower()
    nums = [float(x) for x in re.findall(r"\d+\.?\d*", s)]
    if not nums:
        return np.nan
    v = np.mean(nums)
    if "km/l" in s:
        v = v * 2.352  # 1 km/l = 2.352 mpg
    return v


def extract_price_usd(text):
    """Price campur mata uang USD ($) dan Rupee India (Rs ... Lakh).
    Dikonversi kasar ke USD (1 Lakh = 100.000 INR, kurs approx 83 INR/USD)
    hanya untuk keperluan menjadikannya fitur numerik yang sebanding.
    Ini pendekatan kasar (bukan kurs real-time) -- disebutkan sebagai
    limitasi pada laporan."""
    if pd.isna(text):
        return np.nan
    s = str(text)
    if "rs" in s.lower() or "lakh" in s.lower():
        nums = [float(x.replace(",", "")) for x in re.findall(r"[\d,]+\.?\d*", s)]
        if not nums:
            return np.nan
        return float(np.mean(nums)) * 100000 / 83.0
    nums = [float(x.replace(",", "")) for x in re.findall(r"[\d,]+\.?\d*", s)]
    return float(np.mean(nums)) if nums else np.nan


def extract_year_start(text):
    m = re.findall(r"(?:19|20)\d{2}", str(text))
    return float(m[0]) if m else np.nan


def normalize_body_type(text):
    """Menyatukan >25 varian penulisan Body Type menjadi kelas kendaraan
    yang konsisten (mengambil kata pertama sebelum koma/slash)."""
    if pd.isna(text):
        return None
    s = str(text).lower()
    first = re.split(r"[,/]", s)[0].strip()
    if "suv" in first or "crossover" in first:
        return "SUV"
    if "sedan" in first or "saloon" in first:
        return "Sedan"
    if "coup" in first:
        return "Coupe"
    if "hatchback" in first:
        return "Hatchback"
    if "sport" in first or "roadster" in first or "track" in first or "tourer" in first:
        return "Sports"
    if "truck" in first:
        return "Truck"
    if "convertible" in first:
        return "Convertible"
    if "van" in first or "mpv" in first:
        return "Van_MPV"
    if "wagon" in first:
        return "Wagon"
    return "Other"


def simplify_transmission(text):
    if pd.isna(text):
        return "Unknown"
    s = str(text).lower().split(",")[0]
    if "manual" in s:
        return "Manual"
    if "cvt" in s:
        return "CVT"
    if "amt" in s:
        return "AMT"
    if "dual" in s or "dct" in s:
        return "DCT"
    if "auto" in s:
        return "Automatic"
    return "Other"


def engine_keyword_flags(text):
    """Ekstrak flag biner dari deskripsi mesin (Turbo/Hybrid/Diesel/Electric)
    -- lebih andal daripada mengambil angka displacement liter yang banyak
    kosong (>80% missing) pada dataset ini."""
    s = "" if pd.isna(text) else str(text).lower()
    return pd.Series({
        "engine_turbo": int("turbo" in s),
        "engine_hybrid": int("hybrid" in s),
        "engine_diesel": int("diesel" in s),
        "engine_electric": int("electric" in s or s.strip() == "ev"),
    })

print("Fungsi cleaning berhasil didefinisikan.")

# %%
# Terapkan semua fungsi pembersih -> bangun DataFrame fitur yang bersih
df = pd.DataFrame()
df["horsepower"] = df_raw["Horsepower"].apply(extract_horsepower)
df["torque_lbft"] = df_raw["Torque"].apply(extract_torque_lbft)
df["fuel_economy_mpg"] = df_raw["Fuel Economy"].apply(extract_fuel_economy_mpg)
df["price_usd"] = df_raw["Price"].apply(extract_price_usd)
df["doors"] = df_raw["Number of Doors"].apply(lambda s: extract_mean_number(s, 2, 8))
df["cylinders"] = df_raw["Number of Cylinders"].apply(lambda s: extract_mean_number(s, 2, 16))
df["model_year_start"] = df_raw["Model Year Range"].apply(extract_year_start)
df["transmission"] = df_raw["Transmission Type"].apply(simplify_transmission)
df["drivetrain"] = df_raw["Drivetrain"].fillna("Unknown")
df = pd.concat([df, df_raw["Engine Type"].apply(engine_keyword_flags)], axis=1)
df["VehicleClass"] = df_raw["Body Type"].apply(normalize_body_type)

NUMERIC_COLS = ["horsepower", "torque_lbft", "fuel_economy_mpg", "price_usd",
                 "doors", "cylinders", "model_year_start"]
CATEGORICAL_COLS = ["transmission", "drivetrain"]
BINARY_FLAG_COLS = ["engine_turbo", "engine_hybrid", "engine_diesel", "engine_electric"]

# Buang baris tanpa label target, lalu isi missing value numerik dengan median
df = df.dropna(subset=["VehicleClass"]).reset_index(drop=True)
for col in NUMERIC_COLS:
    df[col] = df[col].fillna(df[col].median())

# Gabungkan kelas yang jumlah sampelnya sangat sedikit (<5) ke kelas "Other"
# agar Data Splitting & SMOTE (butuh >=2 sampel per kelas) tetap bisa berjalan
class_counts = df["VehicleClass"].value_counts()
rare_classes = class_counts[class_counts < 5].index.tolist()
df["VehicleClass"] = df["VehicleClass"].apply(lambda c: "Other" if c in rare_classes else c)

print("Distribusi kelas target (VehicleClass) setelah normalisasi:")
print(df["VehicleClass"].value_counts())
df.head()

# %%
# Visualisasi cepat distribusi kelas target sebelum balancing
plt.figure(figsize=(8, 4))
sns.countplot(y="VehicleClass", data=df,
              order=df["VehicleClass"].value_counts().index, palette="viridis")
plt.title("Distribusi VehicleClass (Sebelum SMOTE)")
plt.xlabel("Jumlah")
plt.ylabel("Vehicle Class")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 3. Encoding & Scaling
# - `LabelEncoder` untuk target klasifikasi (`VehicleClass`)
# - One-Hot Encoding untuk fitur kategorikal (`transmission`, `drivetrain`)
# - `StandardScaler` untuk fitur numerik

# %%
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(df["VehicleClass"])
class_names = label_encoder.classes_
n_classes = len(class_names)

X_categorical = pd.get_dummies(df[CATEGORICAL_COLS], prefix=CATEGORICAL_COLS)
X_numeric = df[NUMERIC_COLS + BINARY_FLAG_COLS].copy()
X = pd.concat([X_numeric, X_categorical], axis=1)
X = X.astype("float32")  # pastikan semua kolom numerik (get_dummies -> bool -> float32)
feature_columns = X.columns.tolist()  # disimpan untuk konsistensi saat inference

print(f"Total fitur setelah encoding: {X.shape[1]}")
print(f"Jumlah kelas target: {n_classes} -> {list(class_names)}")

# %%
scaler = StandardScaler()
X[NUMERIC_COLS] = scaler.fit_transform(X[NUMERIC_COLS])
X.head()

# %% [markdown]
# ## 4. Data Splitting (70 : 20 : 10) & SMOTE
# Data dibagi menjadi **Train (70%)**, **Validation (20%)**, dan **Test (10%)**.
# SMOTE **hanya** diterapkan pada data Train untuk menyeimbangkan kelas minoritas — data Validation & Test dibiarkan apa adanya (imbalanced) agar evaluasi tetap mencerminkan kondisi dunia nyata.

# %%
X_train, X_temp, y_train, y_temp = train_test_split(
    X.values, y, test_size=0.30, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=1/3, random_state=42, stratify=y_temp)

print(f"Train: {X_train.shape[0]} | Validation: {X_val.shape[0]} | Test: {X_test.shape[0]}")

# %%
# SMOTE hanya pada data Train
min_class_size = pd.Series(y_train).value_counts().min()
k_neighbors = max(1, min(5, min_class_size - 1))

smote = SMOTE(random_state=42, k_neighbors=k_neighbors)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

print(f"k_neighbors SMOTE = {k_neighbors} (mengikuti ukuran kelas terkecil)")
print(f"Ukuran Train sebelum SMOTE: {X_train.shape[0]} -> sesudah: {X_train_res.shape[0]}")

# %%
# Reshape ke format 3D (samples, timesteps, features) agar sesuai input Conv1D & LSTM.
# Karena data tabular (bukan deret waktu asli), tiap fitur diperlakukan sebagai
# satu "timestep" dengan 1 channel.
n_features = X_train_res.shape[1]

def to_3d(arr):
    return arr.reshape(arr.shape[0], arr.shape[1], 1)

X_train_3d = to_3d(X_train_res)
X_val_3d = to_3d(X_val)
X_test_3d = to_3d(X_test)
print(f"Bentuk input 3D untuk CNN/LSTM: {X_train_3d.shape}")

y_train_cat = keras.utils.to_categorical(y_train_res, n_classes)
y_val_cat = keras.utils.to_categorical(y_val, n_classes)
y_test_cat = keras.utils.to_categorical(y_test, n_classes)

# %% [markdown]
# ## 5. Pemodelan: 1D-CNN vs LSTM
# 
# - **1D-CNN**: mengekstrak pola/kombinasi lokal antar fitur teknis kendaraan melalui filter konvolusi, lalu diringkas dengan `Flatten` (bukan `GlobalAveragePooling`) agar posisi tiap fitur tetap dipertimbangkan — penting karena data tabular bukan sinyal yang *translation-invariant*. `BatchNormalization` sengaja tidak dipakai karena dataset kecil (<1000 sampel) membuat statistik batch tidak stabil.
# - **LSTM**: memproses fitur kendaraan sebagai sebuah "urutan" untuk menangkap ketergantungan antar fitur secara sekuensial.

# %%
def build_cnn(input_shape, n_classes):
    model = keras.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv1D(32, kernel_size=3, padding="same", activation="relu"),
        layers.MaxPooling1D(pool_size=2),
        layers.Conv1D(64, kernel_size=3, padding="same", activation="relu"),
        layers.MaxPooling1D(pool_size=2),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(n_classes, activation="softmax"),
    ], name="CNN_1D")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=5e-4),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def build_lstm(input_shape, n_classes):
    model = keras.Sequential([
        layers.Input(shape=input_shape),
        layers.LSTM(32, return_sequences=False),
        layers.Dropout(0.4),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(n_classes, activation="softmax"),
    ], name="LSTM")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=5e-4),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    return model


input_shape = (n_features, 1)
cnn_model = build_cnn(input_shape, n_classes)
lstm_model = build_lstm(input_shape, n_classes)

cnn_model.summary()

# %%
lstm_model.summary()

# %%
early_stop = keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=10, restore_best_weights=True)

print("Training model 1D-CNN...")
history_cnn = cnn_model.fit(
    X_train_3d, y_train_cat,
    validation_data=(X_val_3d, y_val_cat),
    epochs=50, batch_size=16, callbacks=[early_stop], verbose=2)

# %%
print("Training model LSTM...")
history_lstm = lstm_model.fit(
    X_train_3d, y_train_cat,
    validation_data=(X_val_3d, y_val_cat),
    epochs=50, batch_size=16, callbacks=[early_stop], verbose=2)

# %% [markdown]
# ## 6. Visualisasi Grafik Accuracy & Loss (Train vs Validation)

# %%
def plot_history(history, title):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(history.history["accuracy"], label="Train Accuracy")
    axes[0].plot(history.history["val_accuracy"], label="Validation Accuracy")
    axes[0].set_title(f"{title} - Model Accuracy")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy"); axes[0].legend()

    axes[1].plot(history.history["loss"], label="Train Loss")
    axes[1].plot(history.history["val_loss"], label="Validation Loss")
    axes[1].set_title(f"{title} - Model Loss")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss"); axes[1].legend()

    plt.tight_layout()
    plt.show()

plot_history(history_cnn, "1D-CNN")

# %%
plot_history(history_lstm, "LSTM")

# %% [markdown]
# ## 7. Evaluasi pada Data Testing: Confusion Matrix & Classification Report

# %%
def evaluate_model(model, X_test_3d, y_test, class_names, title):
    y_pred_prob = model.predict(X_test_3d, verbose=0)
    y_pred = np.argmax(y_pred_prob, axis=1)

    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=class_names, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    print(f"===== Hasil Evaluasi {title} pada Data Testing =====")
    print(f"Akurasi Testing: {acc:.4f}\n")
    print(report)

    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f"Confusion Matrix - {title}")
    plt.xlabel("Predicted Class"); plt.ylabel("Actual Class")
    plt.tight_layout()
    plt.show()
    return acc, report, cm

acc_cnn, report_cnn, cm_cnn = evaluate_model(cnn_model, X_test_3d, y_test, class_names, "1D-CNN")

# %%
acc_lstm, report_lstm, cm_lstm = evaluate_model(lstm_model, X_test_3d, y_test, class_names, "LSTM")

# %% [markdown]
# ## 8. Komentar Perbandingan Model

# %%
better = "1D-CNN" if acc_cnn > acc_lstm else ("LSTM" if acc_lstm > acc_cnn else "Seri/sama")
print(f"Akurasi Testing -> 1D-CNN: {acc_cnn:.4f} | LSTM: {acc_lstm:.4f}")
print(f"Model dengan akurasi testing lebih tinggi: {better}.")
print()
print("Kestabilan (stabilitas) dapat dilihat dari seberapa dekat kurva Train dan")
print("Validation pada grafik loss: semakin kecil gap-nya, model semakin stabil")
print("(tidak overfitting). Karena data bersifat TABULAR (bukan sekuens/waktu asli),")
print("secara teori 1D-CNN cenderung lebih cocok menangkap kombinasi fitur lokal")
print("(mis. Horsepower-Torque-Weight), sedangkan LSTM lebih diuntungkan pada data")
print("yang benar-benar memiliki urutan/dependensi waktu.")

# %% [markdown]
# > **Isi narasi akhir laporan sesuai angka yang keluar saat kamu run notebook ini** (angka bisa sedikit berbeda tiap run karena inisialisasi bobot & SMOTE bersifat stokastik meski sudah diberi `random_state=42`/`seed`).

# %% [markdown]
# ## 9. Model Checkpointing (Persiapan Integrasi ke GUI Flutter via Flask)
# Model terbaik (berdasarkan akurasi testing), scaler, label encoder, dan daftar kolom fitur disimpan agar bisa di-load kembali oleh backend Flask tanpa perlu training ulang.

# %%
MODEL_DIR = "saved_model"
os.makedirs(MODEL_DIR, exist_ok=True)

best_model, best_name = (cnn_model, "cnn") if acc_cnn >= acc_lstm else (lstm_model, "lstm")

cnn_model.save(os.path.join(MODEL_DIR, "model_cnn.keras"))
lstm_model.save(os.path.join(MODEL_DIR, "model_lstm.keras"))
best_model.save(os.path.join(MODEL_DIR, "model_best.keras"))

joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.joblib"))
joblib.dump(label_encoder, os.path.join(MODEL_DIR, "label_encoder.joblib"))
joblib.dump(feature_columns, os.path.join(MODEL_DIR, "feature_columns.joblib"))
joblib.dump(NUMERIC_COLS, os.path.join(MODEL_DIR, "numeric_columns.joblib"))

print(f"Model terbaik: {best_name.upper()} (akurasi testing {max(acc_cnn, acc_lstm):.4f})")
print(f"Semua artefak tersimpan di folder: {MODEL_DIR}/")

# %%
# Khusus Google Colab: unduh seluruh folder saved_model sebagai zip
try:
    from google.colab import files
    import shutil
    shutil.make_archive("saved_model", "zip", MODEL_DIR)
    files.download("saved_model.zip")
except ImportError:
    print("Bukan di Colab -- folder saved_model/ sudah tersedia secara lokal.")

# %% [markdown]
# ### Panduan Integrasi ke Backend Flask → Aplikasi Mobile Flutter
# 
# **1) Saat server Flask start, load semua artefak sekali saja (bukan per-request):**
# ```python
# import joblib
# from tensorflow import keras
# import pandas as pd
# 
# model = keras.models.load_model("saved_model/model_best.keras")
# scaler = joblib.load("saved_model/scaler.joblib")
# label_encoder = joblib.load("saved_model/label_encoder.joblib")
# feature_columns = joblib.load("saved_model/feature_columns.joblib")
# numeric_columns = joblib.load("saved_model/numeric_columns.joblib")
# ```
# 
# **2) Buat endpoint `POST /predict` yang menerima JSON spesifikasi kendaraan dari Flutter:**
# ```python
# @app.route("/predict", methods=["POST"])
# def predict():
#     data = request.get_json()
#     row = pd.DataFrame([data])
#     # Samakan urutan & jumlah kolom persis seperti saat training
#     row = row.reindex(columns=feature_columns, fill_value=0)
#     row[numeric_columns] = scaler.transform(row[numeric_columns])
#     X_input = row.values.reshape(1, len(feature_columns), 1)
#     pred_prob = model.predict(X_input)
#     pred_class = label_encoder.inverse_transform([pred_prob.argmax()])[0]
#     return jsonify({"predicted_class": pred_class,
#                      "confidence": float(pred_prob.max())})
# ```
# 
# **3) Di sisi Flutter**, panggil endpoint ini dengan `http.post()` mengirim form input spesifikasi kendaraan pengguna, lalu tampilkan `predicted_class` dan `confidence` pada widget hasil prediksi.
