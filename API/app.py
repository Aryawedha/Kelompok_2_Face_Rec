"""
REST API Face Recognition - InceptionV3 + CBAM, 2 model + late fusion.
  - fullface : model_f2_upscale_final.h5 (wajah utuh)
  - tzone    : model_f3_gabung_tzone_final.h5 (mata & hidung)
  - fusion   : gabungan keduanya (default)

Jalankan (dari folder API):
    python -m uvicorn app:app --port 8000
    # atau: python app.py

Dokumentasi interaktif (Swagger): http://localhost:8000/docs
"""
import os
import sys
import time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import UnidentifiedImageError

from face_model import FUSION_WEIGHTS, MODEL_CONFIGS, FaceRecognizer

INDEX_HTML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "index.html")

# Path project mengandung karakter non-ASCII (ドキュメント); cegah crash saat print di console Windows
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
recognizer: FaceRecognizer | None = None


@asynccontextmanager
async def lifespan(_app):
    global recognizer
    print("Memuat 2 model... (sekitar 10-20 detik)")
    recognizer = FaceRecognizer()
    for key, path in recognizer.model_paths.items():
        print(f"  - {key}: {os.path.relpath(path, os.path.join(os.path.dirname(__file__), '..'))}")
    print(f"Model siap ({len(recognizer.class_names)} kelas)")
    yield


app = FastAPI(
    title="Face Recognition API",
    description="InceptionV3 + CBAM dengan 2 model (Full Face dan T-Zone mata & hidung) yang "
                "digabung lewat late fusion. Upload foto wajah, API mengembalikan prediksi identitas "
                "selebriti beserta confidence dan hasil masing-masing model.",
    version="2.0.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/health", tags=["Info"])
def health():
    return {"status": "ok", "model_loaded": recognizer is not None}


@app.get("/model-info", tags=["Info"])
def model_info():
    return {
        "architecture": "InceptionV3 + CBAM",
        "input_size": [299, 299, 3],
        "num_classes": len(recognizer.class_names),
        "default_mode": "fusion",
        "fusion_weights": FUSION_WEIGHTS,
        "models": {
            key: {
                "title": cfg["title"],
                "file": os.path.relpath(recognizer.model_paths[key],
                                        os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
                          .replace(os.sep, "/"),
                "masking_tzone": cfg["masking"],
            }
            for key, cfg in MODEL_CONFIGS.items()
        },
    }


@app.get("/classes", tags=["Info"])
def classes():
    return {"num_classes": len(recognizer.class_names), "classes": recognizer.class_names}


@app.post("/predict", tags=["Prediksi"])
def predict(
    file: UploadFile = File(..., description="Foto wajah (jpg/png/webp/bmp)"),
    mode: Literal["fusion", "fullface", "tzone"] = Query(
        "fusion", description="fusion = gabungan 2 model (default), fullface = model wajah utuh saja, "
                              "tzone = model mata & hidung saja"),
    top_k: int = Query(5, ge=1, le=95, description="Jumlah kandidat teratas yang dikembalikan"),
    detect_face: bool = Query(True, description="Deteksi & crop wajah otomatis sebelum prediksi"),
    tta: bool = Query(True, description="Test-Time Augmentation: rata-rata beberapa variasi crop + versi "
                                        "cermin. false = mode cepat (1 crop)"),
):
    top_k = min(top_k, len(recognizer.class_names))
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(400, "File kosong.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Ukuran file melebihi 10 MB.")

    start = time.perf_counter()
    try:
        result = recognizer.predict(data, mode=mode, top_k=top_k, detect_face=detect_face, tta=tta)
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "File bukan gambar yang valid.")
    result["filename"] = file.filename
    result["inference_ms"] = round((time.perf_counter() - start) * 1000, 1)
    if detect_face and not result["face_detected"]:
        result["warning"] = "Wajah tidak terdeteksi; prediksi memakai seluruh gambar sehingga kurang akurat."
    return result


@app.get("/", include_in_schema=False)
def index():
    """Halaman demo (UI ada di static/index.html)."""
    return FileResponse(INDEX_HTML)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
