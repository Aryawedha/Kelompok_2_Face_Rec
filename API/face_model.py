"""
Inti Face Recognition (InceptionV3 + CBAM) dengan 2 model final + late fusion.

  - "fullface" : KONDISI DATA BARU/Fase2_95/Training1/model_f2_upscale_final.h5
                 (wajah utuh, 95 kelas)
  - "tzone"    : KONDISI DATA BARU/MATA_HIDUNG_95/Training2/model_f3_gabung_tzone_final.h5
                 (masking T-Zone mata & hidung, 95 kelas)
  - "fusion"   : rata-rata berbobot probabilitas kedua model (default)

Kedua model memakai 95 kelas yang sama (class_names.json, urutan abjad seperti
flow_from_dataframe; sudah dicocokkan dengan folder di celebrities_cropped_dataset).

Kenapa arsitektur dibangun ulang dan bukan pakai load_model()?
Layer Lambda di blok CBAM tersimpan sebagai bytecode Python dari Colab. Bytecode itu
hanya bisa dibaca oleh versi Python yang sama, jadi load_model() gagal di laptop
dengan versi Python berbeda. Solusinya: rakit ulang arsitektur yang identik dengan
notebook, lalu muat bobotnya saja.
"""
import io
import json
import os

import cv2
import numpy as np
from PIL import Image, ImageOps

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf  # noqa: E402
# Import langsung dari paket keras (Keras 3), bukan "tensorflow.keras": sejak TF 2.16
# tensorflow.keras hanya alias yang dibuat saat runtime, sehingga Pylance tidak bisa
# menemukannya. Isinya identik (tf.keras.layers.Dense is keras.layers.Dense).
import keras  # noqa: E402
from keras import layers, models  # noqa: E402
from keras.applications.inception_v3 import preprocess_input  # noqa: E402

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(BASE_DIR, "..")
MODEL_DIR = os.path.join(PROJECT_DIR, "KONDISI DATA BARU")
CLASS_NAMES_PATH = os.path.join(BASE_DIR, "class_names.json")
IMG_SIZE = 299

# Data training (folder 'face') berukuran 112x112 lalu di-upscale ke 299 -> buram.
# Foto resolusi tinggi dibuat "seburam" data training dengan downscale ke 112 dulu.
TRAIN_RES = 112

# ----------------------------------------------------------------------------
# KONFIGURASI MODEL
#   tta_variants  : daftar (margin crop, resolusi antara) yang dirata-rata saat mode akurat
#                   (masing-masing juga diprediksi versi cerminnya)
#   fast_variants : varian untuk mode cepat (tanpa versi cermin)
# Varian dipilih lewat pengujian pada foto di folder Data_training (lihat README).
# ----------------------------------------------------------------------------
MODEL_CONFIGS = {
    "fullface": {
        "title": "Full Face",
        "file": os.path.join(MODEL_DIR, "Fase2_95", "Training1", "model_f2_upscale_final.h5"),
        "masking": False,
        "tta_variants": [(0.1, TRAIN_RES)],
        "fast_variants": [(0.1, TRAIN_RES)],
    },
    "tzone": {
        "title": "T-Zone (mata & hidung)",
        "file": os.path.join(MODEL_DIR, "MATA_HIDUNG_95", "Training2", "model_f3_gabung_tzone_final.h5"),
        "masking": True,
        "tta_variants": [(0.1, TRAIN_RES), (0.2, TRAIN_RES), (0.1, None), (0.2, None)],
        "fast_variants": [(0.1, TRAIN_RES)],
    },
}
# Bobot late fusion. Dari simulasi oklusi, rata-rata biasa (0.5/0.5) paling seimbang.
FUSION_WEIGHTS = {"fullface": 0.5, "tzone": 0.5}
MODES = ("fusion", "fullface", "tzone")

_face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


# ----------------------------------------------------------------------------
# 1. ARSITEKTUR (identik dengan notebook)
# ----------------------------------------------------------------------------
def _reduce_mean_channel(t):
    return tf.reduce_mean(t, axis=-1, keepdims=True)


def _reduce_max_channel(t):
    return tf.reduce_max(t, axis=-1, keepdims=True)


def _single_channel_shape(s):
    return (s[0], s[1], s[2], 1)


def cbam_block(x, ratio=8):
    channel = x.shape[-1]
    shared_layer_one = layers.Dense(channel // ratio, activation="relu", kernel_initializer="he_normal")
    shared_layer_two = layers.Dense(channel, kernel_initializer="he_normal")
    avg_pool = layers.Reshape((1, 1, channel))(layers.GlobalAveragePooling2D()(x))
    max_pool = layers.Reshape((1, 1, channel))(layers.GlobalMaxPooling2D()(x))
    avg_pool = shared_layer_two(shared_layer_one(avg_pool))
    max_pool = shared_layer_two(shared_layer_one(max_pool))
    cbam_feature = layers.Activation("sigmoid")(layers.Add()([avg_pool, max_pool]))
    x = layers.Multiply()([x, cbam_feature])

    avg_pool = layers.Lambda(_reduce_mean_channel, output_shape=_single_channel_shape)(x)
    max_pool = layers.Lambda(_reduce_max_channel, output_shape=_single_channel_shape)(x)
    concat = layers.Concatenate(axis=-1)([avg_pool, max_pool])
    cbam_feature = layers.Conv2D(1, kernel_size=7, strides=1, padding="same",
                                 activation="sigmoid", use_bias=False)(concat)
    return layers.Multiply()([x, cbam_feature])


def build_model(num_classes):
    base_model = keras.applications.InceptionV3(weights=None, include_top=False,
                                                   input_shape=(IMG_SIZE, IMG_SIZE, 3))
    x = cbam_block(base_model.output)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(512, activation="relu", kernel_initializer="he_normal")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3, name="dropout_head")(x)
    output = layers.Dense(num_classes, activation="softmax", name="output_f2_98kelas")(x)
    return models.Model(inputs=base_model.input, outputs=output)


# ----------------------------------------------------------------------------
# 2. PREPROCESSING
# ----------------------------------------------------------------------------
def gabung_mata_hidung_masking(img):
    """Fungsi masking T-Zone dari notebook: sisakan area mata & hidung saja."""
    img = preprocess_input(img)
    h, w, _ = img.shape
    img_masked = np.copy(img)
    img_masked[0:int(h * 0.35), :, :] = 0      # dahi / rambut
    img_masked[int(h * 0.75):, :, :] = 0       # mulut / dagu
    img_masked[:, 0:int(w * 0.15), :] = 0      # sisi kiri
    img_masked[:, int(w * 0.85):, :] = 0       # sisi kanan
    return img_masked


def load_image(image_bytes):
    # exif_transpose: putar foto HP sesuai orientasi EXIF (sama seperti yang tampil di browser)
    return np.array(ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB"))


def detect_face_box(img_rgb):
    """Cari wajah terbesar (Haar Cascade). Return (x, y, w, h) atau None."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    faces = _face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    if len(faces) == 0:
        return None
    return tuple(int(v) for v in max(faces, key=lambda b: b[2] * b[3]))


def crop_face(img_rgb, box, margin):
    if box is None:
        return img_rgb
    x, y, w, h = box
    H, W = img_rgb.shape[:2]
    mx, my = int(w * margin), int(h * margin)
    return img_rgb[max(0, y - my):min(H, y + h + my), max(0, x - mx):min(W, x + w + mx)]


def _to_model_input(img_rgb, inter_res, flip, masking):
    pil = Image.fromarray(img_rgb)
    if inter_res:
        pil = pil.resize((inter_res, inter_res), Image.BILINEAR)
    # Resize NEAREST = sama seperti ImageDataGenerator.flow_from_dataframe saat training
    arr = np.array(pil.resize((IMG_SIZE, IMG_SIZE), Image.NEAREST), dtype=np.float32)
    if flip:
        arr = arr[:, ::-1].copy()
    return gabung_mata_hidung_masking(arr) if masking else preprocess_input(arr)


def build_batch(img_rgb, box, variants, masking, flip):
    """Buat batch (N, 299, 299, 3) dari satu foto untuk satu model."""
    flips = (False, True) if flip else (False,)
    return np.stack([_to_model_input(crop_face(img_rgb, box, m), r, f, masking)
                     for m, r in variants for f in flips])


# ----------------------------------------------------------------------------
# 3. SERVICE
# ----------------------------------------------------------------------------
class FaceRecognizer:
    def __init__(self):
        with open(CLASS_NAMES_PATH, encoding="utf-8") as f:
            self.class_names = json.load(f)
        self.models = {}
        self.model_paths = {}
        for key, cfg in MODEL_CONFIGS.items():
            model = build_model(len(self.class_names))
            model.load_weights(cfg["file"])   # error jika jumlah kelas model != class_names.json
            self.models[key] = model
            self.model_paths[key] = os.path.abspath(cfg["file"])

        # warm-up agar request pertama tidak lambat
        for key, cfg in MODEL_CONFIGS.items():
            for n in sorted({1, len(cfg["tta_variants"]) * 2}):
                self.models[key](np.zeros((n, IMG_SIZE, IMG_SIZE, 3), np.float32), training=False)

    def _probs(self, key, img, box, tta):
        cfg = MODEL_CONFIGS[key]
        variants = cfg["tta_variants"] if tta else cfg["fast_variants"]
        batch = build_batch(img, box, variants, cfg["masking"], flip=tta)
        # model(x) lebih cepat daripada model.predict() untuk batch kecil
        return self.models[key](batch, training=False).numpy().mean(axis=0)

    def _summary(self, probs, top_k):
        top_idx = np.argsort(probs)[::-1][:top_k]
        return {
            "prediction": self.class_names[top_idx[0]],
            "confidence": float(probs[top_idx[0]]),
            "top_k": [{"label": self.class_names[i], "confidence": float(probs[i])} for i in top_idx],
        }

    def predict(self, image_bytes, mode="fusion", top_k=5, detect_face=True, tta=True):
        if mode not in MODES:
            raise ValueError(f"mode harus salah satu dari {MODES}")
        img = load_image(image_bytes)
        box = detect_face_box(img) if detect_face else None

        keys = list(MODEL_CONFIGS) if mode == "fusion" else [mode]
        per_model = {k: self._probs(k, img, box, tta) for k in keys}
        if mode == "fusion":
            final = sum(FUSION_WEIGHTS[k] * p for k, p in per_model.items())
            final = final / final.sum()
        else:
            final = per_model[mode]

        result = {"mode": mode, **self._summary(final, top_k)}
        result["models"] = {k: {"title": MODEL_CONFIGS[k]["title"], **self._summary(p, 3)}
                            for k, p in per_model.items()}
        if mode == "fusion":
            result["models_agree"] = len({m["prediction"] for m in result["models"].values()}) == 1
        result["face_detected"] = box is not None
        result["face_box"] = (None if box is None else
                              {"x": box[0], "y": box[1], "width": box[2], "height": box[3]})
        return result
