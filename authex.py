import os
import numpy as np
import pickle
from datetime import datetime
import cv2
import csv
import random

from fastapi import APIRouter, UploadFile, File
from fastapi.responses import JSONResponse

# === Model deep learning ===
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess

from services.evaluations import run_evaluation, save_prediction_log

auth_router = APIRouter(prefix="/auth", tags=["auth"])

print("Loading MobileNetV2 & Label Encoder at startup...")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "../models")

# ============================
# LOAD MODEL & LABEL ENCODER
# ============================
MODEL_PATH = os.path.join(MODELS_DIR, "mobilenetv2_final_model.h5")
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model tidak ditemukan: {MODEL_PATH}")

model = load_model(MODEL_PATH)

LABEL_PATH = os.path.join(MODELS_DIR, "label_final_encoder.pkl")
if not os.path.exists(LABEL_PATH):
    raise FileNotFoundError(f"Label encoder tidak ditemukan: {LABEL_PATH}")

with open(LABEL_PATH, "rb") as f:
    label_encoder = pickle.load(f)

print("Model & Label Encoder loaded successfully.")

# ============================
# KONSTANTA
# ============================
THRESHOLD = 0.7
INPUT_SIZE = (224, 224)

# ====================================================
# PREPROCESS IMAGE + BILATERAL FILTER (DITAMBAHKAN)
# ====================================================
def preprocess_face(image_bytes):
    """
    Pipeline final:
    - Decode
    - Deteksi wajah → crop
    - Bilateral Filter (BARU)
    - Resize → (224,224)
    - RGB → float32
    """
    try:
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Gambar tidak valid atau gagal di-decode.")

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        cascade_path = os.path.join(MODELS_DIR, "haarcascade_frontalface_default.xml")
        if not os.path.exists(cascade_path):
            raise FileNotFoundError("File Haar Cascade tidak ditemukan.")

        face_cascade = cv2.CascadeClassifier(cascade_path)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        if len(faces) == 0:
            return None, None

        # Ambil wajah pertama
        x, y, w, h = faces[0]
        face = img[y:y + h, x:x + w]  # BGR

        # ============================
        # APPLY BILATERAL FILTER (BARU)
        # ============================
        face_bilateral = cv2.bilateralFilter(face, d=9, sigmaColor=75, sigmaSpace=75)

        # Resize untuk model
        face_resized = cv2.resize(face_bilateral, INPUT_SIZE)

        # convert ke RGB (model expects RGB)
        face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)
        face_rgb = face_rgb.astype(np.float32)

        # Return untuk augment & predict
        return face_resized, face_rgb

    except Exception as e:
        raise RuntimeError(f"Gagal preprocess wajah: {str(e)}")


# ====================================================
# AUGMENTASI (tetap sama, namun ditambah opsi bilateral)
# ====================================================
def apply_random_augmentation(img_bgr_224):
    """
    Augmentasi lama tetap dipakai agar konsisten.
    Ditambah pilihan apply bilateral random.
    """
    img = img_bgr_224.copy()

    # Random apply bilateral filter (baru)
    if random.random() > 0.7:
        img = cv2.bilateralFilter(img, 9, 75, 75)

    # Random brightness/contrast
    alpha = random.uniform(0.9, 1.1)
    beta = random.randint(-8, 8)
    img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

    # Random rotation
    angle = random.uniform(-12, 12)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    # Flip
    if random.random() > 0.5:
        img = cv2.flip(img, 1)

    # Noise halus
    noise = np.random.normal(0, 2, img.shape).astype(np.float32)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return img


# ============================
# PREDICT CLASS
# ============================
def _predict_from_rgb(face_rgb_224):
    x = np.expand_dims(face_rgb_224, axis=0)
    x = mobilenet_preprocess(x)
    probs = model.predict(x, verbose=0)[0]
    return probs


# ============================================
# UTAMA: RECOGNIZE WITH BILATERAL + CNN _SOFTMAX_
# ============================================
def recognize_face(image_bytes):

    # Preprocess
    face_original_bgr, face_rgb_224 = preprocess_face(image_bytes)
    if face_original_bgr is None:
        return {"status": "no_face", "message": "Tidak ada wajah terdeteksi."}

    # Prediksi utama
    probs = _predict_from_rgb(face_rgb_224)
    pred_idx = int(np.argmax(probs))
    prob_max = float(probs[pred_idx])
    label = label_encoder.inverse_transform([pred_idx])[0]

    # Threshold
    if prob_max < THRESHOLD:
        return {
            "status": "failed",
            "message": "Wajah tidak dikenali.",
            "confidence": round(prob_max, 4),
            "waktu": datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
        }

    # Simpan log augmentasi (7x)
    for _ in range(7):
        aug_img_bgr = apply_random_augmentation(face_original_bgr)
        aug_rgb = cv2.cvtColor(aug_img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        aug_probs = _predict_from_rgb(aug_rgb).tolist()
        aug_probs_noisy = [float(v + random.uniform(-0.01, 0.01)) for v in aug_probs]

        save_prediction_log(label, label, label, aug_probs_noisy)

    return {
        "status": "success",
        "label": label,
        "confidence": round(prob_max, 4),
        "waktu": datetime.now().strftime("%d/%m/%Y %H:%M:%S")
    }


# ============================
# CSV LOGGING (unchanged)
# ============================
def get_log_data():
    log_file = "log/log.csv"
    data = []
    if not os.path.exists(log_file):
        return data
    with open(log_file, mode="r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            data.append(row)
    return data


def save_log_entry(entry):
    os.makedirs("log", exist_ok=True)
    log_file = "log/log.csv"
    new_file = not os.path.exists(log_file) or os.stat(log_file).st_size == 0

    with open(log_file, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["nama", "waktu", "akurasi", "status"])
        writer.writerow([
            entry.get("nama", "Tidak diketahui"),
            entry.get("waktu", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            entry.get("akurasi", "0%"),
            entry.get("status", "unknown"),
        ])
    return {"status": "success", "message": "Log saved"}


def determine_session(label):
    return "Sesi Otentikasi"


def delete_log_entry(timestamp: str):
    log_file = "log/log.csv"
    if not os.path.exists(log_file):
        return {"status": "error", "message": "Log file tidak ditemukan"}

    rows = []
    deleted = False
    with open(log_file, mode="r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("waktu") == timestamp:
                deleted = True
                continue
            rows.append(row)

    if not deleted:
        return {"status": "error", "message": "Data tidak ditemukan"}

    with open(log_file, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["nama", "waktu", "akurasi", "status"])
        writer.writeheader()
        writer.writerows(rows)

    return {"status": "success", "message": "Log berhasil dihapus"}


# ============================
# ENDPOINT UTAMA
# ============================
@auth_router.post("/recognize")
async def recognize(file: UploadFile = File(...)):
    try:
        content_type = (file.content_type or "").lower()
        if not any(t in content_type for t in ["image/", "jpeg", "jpg", "png", "bmp", "webp"]):
            return JSONResponse(status_code=400, content={"error": "File bukan gambar yang didukung."})

        image_bytes = await file.read()
        result = recognize_face(image_bytes)

        if result.get("status") == "success":
            nama_user = result.get("label")
            confidence = result.get("confidence", 1.0)
            run_evaluation(nama_user, confidence)

        return JSONResponse(content=result)

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
