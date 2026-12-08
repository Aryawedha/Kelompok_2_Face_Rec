# Face Recognition API

REST API face recognition **InceptionV3 + CBAM** dengan 2 model yang digabung lewat
**late fusion**:

| Mode | Model | Kelas | Input |
|---|---|---|---|
| `fullface` | `KONDISI DATA BARU/Fase2_95/Training1/model_f2_upscale_final.h5` | 95 | Wajah utuh |
| `tzone` | `KONDISI DATA BARU/MATA_HIDUNG_95/Training2/model_f3_gabung_tzone_final.h5` | 95 | Masking T-Zone (mata & hidung) |
| `fusion` (**default**) | Kedua model di atas | 95 | Rata-rata probabilitas keduanya |

Kedua model adalah versi **final** dari folder `_95` (dilatih setelah 3 kelas dihapus:
Akshaya Khanna, Akshaye Khanna, Sonam Kapoor). Struktur folder sama dengan Google Drive.

## Struktur

| File | Isi |
|---|---|
| `app.py` | Server FastAPI (endpoint API) |
| `face_model.py` | Konfigurasi model, rakit ulang arsitektur, load bobot, preprocessing, fusion |
| `static/index.html` | Halaman demo: upload foto, pilih metode, hasil per model, preview input |
| `class_names.json` | 95 nama kelas (dipakai kedua model) |
| `test_api.py` | Contoh client Python |
| `requirements.txt` | Dependensi |

## Menjalankan

```bash
cd API
pip install -r requirements.txt
python -m uvicorn app:app --port 8000
```

Kedua model dimuat saat server start (sekitar 10–20 detik). Setelah muncul
`Application startup complete.`, buka:
- http://localhost:8000 untuk halaman demo
- http://localhost:8000/docs untuk dokumentasi Swagger (bisa coba endpoint langsung)

Mematikan server: tekan `Ctrl + C` di terminal. Setelah mengubah file `.py`, server harus
dijalankan ulang. Kalau hanya mengubah `static/index.html`, cukup refresh browser (`Ctrl + F5`).

## Endpoint

| Method | Path | Keterangan |
|---|---|---|
| GET | `/health` | Status server & model |
| GET | `/model-info` | Info kedua model, bobot fusion, jumlah kelas |
| GET | `/classes` | Daftar 95 nama kelas |
| POST | `/predict` | Upload gambar (form-data `file`) dan dapatkan prediksi |

Parameter query `/predict`:
- `mode` (default `fusion`): `fusion`, `fullface`, atau `tzone`
- `top_k` (default 5): jumlah kandidat teratas
- `detect_face` (default `true`): deteksi & crop wajah otomatis (Haar Cascade)
- `tta` (default `true`): rata-rata beberapa variasi crop + versi cermin. `false` = mode cepat

Contoh:

```bash
curl -F "file=@foto.jpg" "http://127.0.0.1:8000/predict?mode=fusion&top_k=3"
python test_api.py "../Data_training/Angelina Jolie/image_1792506799031.jpg"
```

> Di Windows, client seperti Python/curl sebaiknya memakai `127.0.0.1`, bukan `localhost`.
> Kalau memakai `localhost`, koneksi dicoba lewat IPv6 dulu dan baru gagal setelah ~2 detik
> sehingga setiap request jadi lambat. Browser tidak terpengaruh.

Format respons (`mode=fusion`):

```json
{
  "mode": "fusion",
  "prediction": "Will Smith",
  "confidence": 0.886,
  "top_k": [{"label": "Will Smith", "confidence": 0.886}, "..."],
  "models": {
    "fullface": {"title": "Full Face", "prediction": "Will Smith", "confidence": 0.999, "top_k": ["..."]},
    "tzone": {"title": "T-Zone (mata & hidung)", "prediction": "Will Smith", "confidence": 0.774, "top_k": ["..."]}
  },
  "models_agree": true,
  "face_detected": true,
  "face_box": {"x": 60, "y": 95, "width": 130, "height": 130},
  "filename": "foto.jpg",
  "inference_ms": 1108.9
}
```

Untuk `mode=fullface` / `mode=tzone`, `models` hanya berisi model tersebut dan `models_agree`
tidak ada.

Error: `400` file kosong/bukan gambar, `413` file > 10 MB, `422` parameter tidak valid.

## Alur prediksi

1. Decode gambar, putar sesuai orientasi EXIF (foto HP), ubah ke RGB
2. Deteksi wajah terbesar dengan Haar Cascade (dilakukan **sekali**, dipakai kedua model).
   Kalau wajah tidak terdeteksi, seluruh gambar dipakai dan respons berisi `warning`.
3. Untuk setiap model:
   - crop wajah (margin 10%; T-Zone mode akurat juga 20%)
   - perkecil ke 112×112 lalu perbesar ke 299×299 (*nearest*, sama seperti `ImageDataGenerator`).
     Gambar `face` di data training hanya 112×112 lalu di-upscale ke 299 (buram), jadi foto
     resolusi tinggi dibuat mirip kondisi itu.
   - Full Face: `preprocess_input`. T-Zone: `gabung_mata_hidung_masking` (persis notebook).
   - Mode akurat: rata-rata dengan versi cermin (T-Zone: 8 variasi crop)
4. Fusion: `P = 0.5 × P_fullface + 0.5 × P_tzone`, lalu ambil top-k

Bobot fusion bisa diubah di `FUSION_WEIGHTS` (`face_model.py`).

## Catatan teknis

- **Kenapa tidak pakai `load_model()`?** Layer `Lambda` pada blok CBAM tersimpan di `.h5` sebagai
  bytecode Python dari Colab, dan bytecode itu tidak bisa dibaca oleh versi Python yang berbeda.
  Karena itu `face_model.py` merakit ulang arsitektur yang identik dengan notebook lalu hanya
  memuat **bobotnya** (`load_weights`).
- **Daftar kelas**: nama kelas tidak tersimpan di file `.h5`. `class_names.json` berisi 95 nama
  folder di `celebrities_cropped_dataset` (dataset training asli, 98 folder) tanpa 3 kelas yang
  dihapus, diurutkan abjad seperti `flow_from_dataframe`. Sudah diverifikasi: pada 285 foto `face`
  dari dataset, model Full Face menebak benar 99.3% dan T-Zone 96.1%.
- **Ukuran gambar training**: semua gambar `face`/`eyes`/`nose` di dataset berukuran 112×112.
  Inilah alasan langkah "perkecil ke 112×112" di preprocessing.
- **Cara input T-Zone final**: model `MATA_HIDUNG_95/Training2` dilatih pada gambar `face` dengan
  masking T-Zone (96.1% dengan masking vs 71.2% tanpa masking pada foto dataset).
- **Crop wajah**: crop yang meniru framing dataset (kotak Haar ≈ 76% lebar frame) sudah dicoba,
  tetapi pada foto test justru sedikit lebih buruk (Full Face 73.3% vs 75.1%), sehingga API tetap
  memakai crop kotak wajah + margin 10%.

## Hasil pengujian

### Foto tanpa oklusi

Semua foto di folder `Data_training` (962 foto, 95 kelas, sumber foto berbeda dari data
training; 900 foto wajahnya terdeteksi Haar Cascade), mode akurat:

| Metode | Top-1 | Top-5 | Waktu/foto (CPU) |
|---|---|---|---|
| Full Face | 75.1% | 87.0% | ~0.5 detik |
| T-Zone | 58.2% | 76.2% | ~0.8 detik |
| **Gabungan (fusion 0.5/0.5)** | **76.4%** | **86.2%** | ~1.2 detik |

Bobot fusion 0.6/0.4 juga dicoba (76.7% / 86.4%). Selisihnya hanya 3 foto, jadi tetap dipakai
0.5/0.5 yang memberi porsi lebih besar ke T-Zone saat ada oklusi.

Pada pengujian awal (129 foto), Full Face **tanpa crop wajah** (seperti sel testing notebook)
hanya mencapai 15% top-1. Crop wajah adalah langkah preprocessing terpenting.

### Simulasi oklusi

179 foto (2 per kelas, wajah terdeteksi) diberi oklusi buatan berupa kotak polos setelah wajah
dideteksi, diproses dengan kode API yang sama (`FaceRecognizer`, mode akurat):

| Oklusi | Full Face | T-Zone | Gabungan |
|---|---|---|---|
| Tanpa oklusi | 79% / 90% | 61% / 82% | **82% / 89%** |
| Dahi/rambut tertutup (topi, poni) | 42% / 68% | **61% / 82%** | 59% / 82% |
| Mulut & dagu tertutup | 71% / 86% | 58% / 78% | **74% / 84%** |
| Masker (menutupi hidung bawah) | **56% / 79%** | 20% / 43% | 54% / 74% |
| Kacamata hitam | 19% / 53% | 13% / 26% | 22% / 46% |

(Top-1 / Top-5)

Kesimpulan:
- Fusion paling membantu ketika oklusi berada **di luar** area mata & hidung. Untuk dahi tertutup,
  top-1 naik dari 42% (Full Face) ke 59%, karena model T-Zone tidak terpengaruh oklusi tersebut.
- Tanpa oklusi dan dengan mulut tertutup, fusion juga sedikit lebih baik dari Full Face saja.
- Masker menutupi hidung (bagian dari area T-Zone), sehingga T-Zone turun ke 20% dan fusion sedikit
  di bawah Full Face (54% vs 56%). Untuk masker dibutuhkan model yang hanya melihat area mata.
- Kacamata hitam merusak kedua model karena mata adalah fitur terpenting.
- Pada foto oklusi asli, detektor Haar Cascade bisa gagal menemukan wajah (terutama dengan masker
  atau kacamata). Kalau sering terjadi, ganti dengan detektor yang lebih kuat (MediaPipe, MTCNN).
