# Face Recognition dengan InceptionV3 + CBAM (Kelompok 2)

Proyek mata kuliah Deep Learning, Semester 5.

## Tentang sistem

Sistem ini mengenali identitas seseorang dari foto wajah. Pengguna mengirim sebuah foto ke API,
lalu API mengembalikan nama orang yang paling mungkin beserta tingkat keyakinannya dalam format JSON.
Model dilatih untuk mengenali 95 orang (selebriti) dari dataset `celebrities_cropped_dataset`.

Ada dua model yang bekerja bersama:

1. Model Full-Face, yang melihat seluruh wajah.
2. Model T-Zone, yang hanya melihat area mata dan hidung. Bagian wajah lain ditutup (masking)
   sebelum gambar masuk ke model. Tujuannya agar sistem tetap bisa mengenali wajah ketika
   sebagian wajah tertutup, misalnya oleh tangan atau benda lain di area mulut dan dagu.

Kedua model memakai arsitektur InceptionV3 yang ditambah modul attention CBAM (Convolutional
Block Attention Module). Hasil keduanya digabung dengan late fusion, yaitu rata-rata probabilitas
dengan bobot 0,5 untuk masing-masing model.

Pelatihan dilakukan bertahap (incremental learning). Fase 1 melatih 54 kelas, lalu Fase 2 menambah
41 kelas baru menjadi 95 kelas tanpa melatih ulang dari awal.

Alur saat sebuah foto dikirim ke API:

1. Foto dibaca dan diputar sesuai orientasi EXIF (foto dari HP).
2. Wajah dideteksi dengan Haar Cascade, lalu dipotong dengan margin 10%.
3. Potongan wajah diperkecil ke 112x112 lalu diperbesar ke 299x299, mengikuti kondisi gambar
   saat pelatihan.
4. Gambar diproses oleh model Full-Face dan model T-Zone (dengan masking mata dan hidung).
5. Probabilitas kedua model digabung, lalu diambil beberapa kandidat teratas (top-k).

## Hasil singkat

| Pengujian | Hasil |
|---|---|
| Akurasi validasi Full-Face (Fase 2) | 94,97% |
| Akurasi validasi T-Zone dengan masking | 81,93% |
| Akurasi data uji (962 foto dari internet) Full-Face, Top-1 / Top-5 | 75,05% / 87,01% |
| Akurasi data uji gabungan (fusion), Top-1 | 76,51% |
| Waktu proses per foto di CPU (Full-Face / T-Zone / gabungan) | 488 / 807 / 1295 ms |

Penjelasan lengkap ada di laporan kelompok dan di [API/README.md](API/README.md).

## Isi repository

| Folder / file | Isi |
|---|---|
| `API/` | Kode REST API (FastAPI), halaman demo, collection Postman, hasil pengujian |
| `API/hasil_pengujian/` | Hasil pengujian API dalam format JSON |
| `FaceRecognition(2).ipynb` | Notebook pelatihan model (Google Colab) |
| `KONDISI DATA BARU/` | Grafik dan laporan pelatihan model final |
| `KONDISI DATA LAMA/` | Grafik dari percobaan pelatihan sebelumnya |
| `Simulasi Skenario 1/`, `Simulasi Skenario 2/` | Gambar hasil simulasi skenario |
| `link project.txt` | Link notebook Google Colab |

## Dataset dan model

Dataset dan file model (`.h5`) tidak disimpan di GitHub karena ukurannya terlalu besar.
Semuanya ada dalam satu file zip (sekitar 2,7 GB):

https://drive.google.com/file/d/1lBNWfkpVBf18SRTlN_8gKu2lASGQQnCq/view?usp=sharing

Ekstrak isinya ke folder utama repository ini. API membutuhkan dua file model di lokasi berikut:

```
KONDISI DATA BARU/Fase2_95/Training1/model_f2_upscale_final.h5
KONDISI DATA BARU/MATA_HIDUNG_95/Training2/model_f3_gabung_tzone_final.h5
```

Dataset yang dipakai:

- `celebrities_cropped_dataset/`: data latih dan validasi (11.727 citra wajah untuk 95 kelas).
- `Data_training/`: data uji, berisi 962 foto yang diambil dari Google (9 sampai 13 foto per kelas).

## Menjalankan API

Kebutuhan: Python 3.10 sampai 3.13. API ini diuji dengan Python 3.13 dan TensorFlow 2.21.

```bash
cd API
pip install -r requirements.txt
python -m uvicorn app:app --port 8000
```

Tunggu sampai muncul tulisan `Application startup complete.` (pemuatan model butuh sekitar
10 sampai 20 detik). Setelah itu API bisa diakses di `http://127.0.0.1:8000`.

- `http://127.0.0.1:8000` untuk halaman demo (upload foto lewat browser)
- `http://127.0.0.1:8000/docs` untuk dokumentasi Swagger

Endpoint yang tersedia:

| Method | Endpoint | Fungsi |
|---|---|---|
| GET | `/health` | Mengecek server dan model sudah siap |
| GET | `/model-info` | Informasi kedua model dan bobot fusion |
| GET | `/classes` | Daftar 95 nama kelas |
| POST | `/predict` | Mengirim foto dan mendapatkan hasil prediksi |

Parameter untuk `/predict`:

| Parameter | Default | Keterangan |
|---|---|---|
| `file` | (wajib) | Foto wajah, dikirim sebagai form-data |
| `mode` | `fusion` | `fusion`, `fullface`, atau `tzone` |
| `top_k` | `5` | Jumlah kandidat yang ditampilkan (1 sampai 95) |
| `detect_face` | `true` | Deteksi dan potong wajah secara otomatis |
| `tta` | `true` | `true` lebih akurat, `false` lebih cepat |

## Pengujian API dengan Postman

File collection sudah disiapkan di `API/Face_Recognition_API.postman_collection.json`.
Collection ini berisi 11 request beserta test otomatisnya.

### 1. Import collection

1. Buka Postman.
2. Klik Import (kiri atas), lalu pilih file `API/Face_Recognition_API.postman_collection.json`.
3. Collection bernama "Face Recognition API" akan muncul di sidebar kiri.

Alamat server diatur lewat variabel `base_url` (default `http://127.0.0.1:8000`). Untuk
mengubahnya, klik nama collection, buka tab Variables, ubah nilai `base_url`, lalu simpan.

### 2. Atur file foto

Request prediksi membutuhkan file foto. Collection memakai path relatif
`sample/angelina_jolie.jpg` dan `class_names.json`, sehingga Postman perlu tahu folder asalnya.
Pilih salah satu cara:

- Buka Settings di Postman, bagian General, lalu atur Working Directory ke folder `API` dari
  repository ini.
- Atau buka setiap request prediksi, masuk ke tab Body, lalu pilih ulang file pada baris `file`.
  Kalau muncul tanda peringatan di samping nama file, artinya Postman tidak menemukan file
  tersebut dan file perlu dipilih ulang.

### 3. Menjalankan request satu per satu

Pastikan API sudah berjalan, lalu buka request yang ingin dicoba dan klik Send. Hasil test
terlihat di tab Test Results di bagian bawah.

| Folder | Request | Yang diuji |
|---|---|---|
| 1. Info | Health Check | Server aktif dan model sudah dimuat |
| 1. Info | Model Info | Informasi arsitektur dan bobot fusion |
| 1. Info | Daftar Kelas | Berisi 95 kelas |
| 2. Prediksi | Predict - Fusion (default) | Prediksi gabungan dua model |
| 2. Prediksi | Predict - Full Face | Prediksi model Full-Face saja |
| 2. Prediksi | Predict - T-Zone | Prediksi model T-Zone saja |
| 2. Prediksi | Predict - Mode Cepat | `tta=false` dan `top_k=3` |
| 3. Validasi Error | Error - Tanpa File | Harus ditolak dengan status 422 |
| 3. Validasi Error | Error - Mode Tidak Valid | Harus ditolak dengan status 422 |
| 3. Validasi Error | Error - top_k di Luar Batas | Harus ditolak dengan status 422 |
| 3. Validasi Error | Error - Bukan Gambar | Harus ditolak dengan status 400 |

Contoh respons dari request Predict - Fusion (diambil dari hasil pengujian):

```json
{
  "mode": "fusion",
  "prediction": "Angelina Jolie",
  "confidence": 0.8376,
  "top_k": [
    {"label": "Angelina Jolie", "confidence": 0.8376},
    {"label": "Scarlett Johansson", "confidence": 0.0350}
  ],
  "models": {
    "fullface": {"title": "Full Face", "prediction": "Angelina Jolie", "confidence": 0.9320, "top_k": []},
    "tzone": {"title": "T-Zone (mata & hidung)", "prediction": "Angelina Jolie", "confidence": 0.7431, "top_k": []}
  },
  "models_agree": true,
  "face_detected": true,
  "face_box": {"x": 136, "y": 79, "width": 165, "height": 165},
  "filename": "angelina_jolie.jpg",
  "inference_ms": 1654.4
}
```

Angka di atas dibulatkan, dan isi `top_k` dipersingkat. Respons asli berisi 5 kandidat untuk
setiap bagian.

Arti setiap field:

| Field | Arti |
|---|---|
| `prediction` | Nama orang yang paling mungkin |
| `confidence` | Tingkat keyakinan, dari 0 sampai 1 |
| `top_k` | Daftar kandidat teratas beserta keyakinannya |
| `models` | Hasil dari masing-masing model (Full-Face dan T-Zone) |
| `models_agree` | `true` jika kedua model menebak orang yang sama |
| `face_detected` | `true` jika wajah berhasil dideteksi |
| `face_box` | Posisi wajah pada foto (koordinat x, y, lebar, tinggi dalam piksel) |
| `inference_ms` | Lama proses prediksi dalam milidetik |

### 4. Menjalankan semua request sekaligus (Collection Runner)

1. Klik kanan nama collection, lalu pilih Run collection.
2. Pastikan semua request tercentang, lalu klik Run Face Recognition API.
3. Setelah selesai, Postman menampilkan jumlah test yang lulus dan gagal.
4. Untuk menyimpan hasilnya sebagai JSON, klik Export Results di halaman hasil run.

### 5. Menjalankan lewat command line (Newman)

Newman adalah versi command line dari Postman Collection Runner. Cara ini dipakai untuk membuat
file hasil pengujian di folder `API/hasil_pengujian/`. Jalankan dari folder `API` saat server
sedang aktif (membutuhkan Node.js):

```bash
npx newman run Face_Recognition_API.postman_collection.json --working-dir . -r cli,json --reporter-json-export hasil_pengujian/hasil_pengujian_newman.json
```

### Hasil pengujian

Hasil pengujian terakhir tersimpan dalam dua file:

- `API/hasil_pengujian/hasil_pengujian_ringkas.json`: ringkasan per request, berisi endpoint,
  status code, waktu respons, hasil setiap test, dan respons API.
- `API/hasil_pengujian/hasil_pengujian_newman.json`: laporan lengkap dari Newman.

Ringkasannya: 11 request dan 47 test dijalankan, semuanya lulus, dengan rata-rata waktu respons
344 ms.

## Mengakses API dari komputer lain

API berjalan di komputer lokal. Agar bisa dicoba oleh orang lain lewat internet, jalankan ngrok
di terminal terpisah ketika API sedang aktif:

```bash
ngrok http 8000
```

Salin alamat `https://...ngrok-free.app` yang muncul, lalu masukkan sebagai nilai `base_url`
di Postman. Alamat ini hanya berlaku selama ngrok dan API masih berjalan.

## Keterbatasan

- Model hanya mengenali 95 orang yang ada di dataset. Wajah orang lain tetap akan ditebak sebagai
  salah satu dari 95 orang tersebut.
- Jika Haar Cascade tidak menemukan wajah, seluruh gambar dipakai sebagai input dan akurasinya
  turun. Respons API akan berisi `warning` dalam kondisi ini.
- Pada wajah yang memakai masker (hidung ikut tertutup), model T-Zone kehilangan banyak informasi
  sehingga hasil gabungan bisa lebih rendah dibanding model Full-Face saja.
