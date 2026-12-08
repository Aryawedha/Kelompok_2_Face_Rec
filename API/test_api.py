"""
Contoh client untuk menguji API (pastikan server sudah jalan).
    python test_api.py "../Data_training/Brad Pitt/image_1792507756947.jpg"
"""
import json
import sys
import urllib.request
import uuid

# Pakai 127.0.0.1, bukan "localhost": di Windows, "localhost" dicoba lewat IPv6 dulu
# dan baru gagal setelah ~2 detik sehingga setiap request jadi lambat.
URL = "http://127.0.0.1:8000/predict?top_k=5"


def predict(path):
    boundary = uuid.uuid4().hex
    with open(path, "rb") as f:
        img = f.read()
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"image.jpg\"\r\n"
        f"Content-Type: application/octet-stream\r\n\r\n"
    ).encode() + img + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(URL, data=body, method="POST",
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req) as resp:
        return json.load(resp)


if __name__ == "__main__":
    print(json.dumps(predict(sys.argv[1]), indent=2, ensure_ascii=False))
