"""
Skrip Client Pengujian Web API (FastAPI)
Menguji endpoint POST /predict dan POST /predict/image secara otomatis.
"""

import os
import sys
import requests

API_URL_JSON = "http://127.0.0.1:8000/predict"
API_URL_IMAGE = "http://127.0.0.1:8000/predict/image"
TEST_IMAGE = sys.argv[1] if len(sys.argv) > 1 else ("crop_webcam.jpg" if os.path.exists("crop_webcam.jpg") else "test.jpg")
OUTPUT_IMAGE = "api_output_result.jpg"


def test_api():
    if not os.path.exists(TEST_IMAGE):
        print(f"[ERROR] File '{TEST_IMAGE}' tidak ditemukan.")
        return

    print("==================================================")
    print("  PENGUJIAN WEB API HELM & ROMPI (FASTAPI CLIENT) ")
    print("==================================================")
    print(f"[*] Mengirim '{TEST_IMAGE}' ke {API_URL_JSON} ...")

    # 1. Tes Endpoint JSON (/predict): kirim gambar via POST, terima daftar deteksi JSON
    try:
        with open(TEST_IMAGE, "rb") as f:
            files = {"file": (os.path.basename(TEST_IMAGE), f, "image/jpeg")}
            params = {"confidence": 0.35}
            response = requests.post(API_URL_JSON, files=files, params=params, timeout=10)

        if response.status_code == 200:
            data = response.json()
            print("[+] RESPON SUKSES (HTTP 200)")
            print(f"    - Total Objek Terdeteksi : {data.get('total_detections')}")
            print(f"    - Ringkasan APD          : {data.get('class_summary')}")
            print("\n[+] Rincian Deteksi:")
            for idx, item in enumerate(data.get("detections", []), start=1):
                box = item["box"]
                print(
                    f"    {idx}. {item['class_name']} "
                    f"({item['confidence'] * 100:.1f}%) -> Box: [{box['x1']}, {box['y1']}, {box['x2']}, {box['y2']}]"
                )
        else:
            print(f"[!] Server mengembalikan status {response.status_code}: {response.text}")
            return

    except requests.exceptions.ConnectionError:
        print("\n[ERROR] Tidak dapat terhubung ke server FastAPI!")
        print("Pastikan server sudah berjalan di terminal lain dengan perintah:")
        print("  uvicorn app:app --reload --host 127.0.0.1 --port 8000")
        return
    except Exception as e:
        print(f"[ERROR] {e}")
        return

    # 2. Tes Endpoint Gambar (/predict/image): kirim gambar, terima & simpan hasil JPEG beranotasi
    print("\n--------------------------------------------------")
    print(f"[*] Menguji unduh gambar beranotasi ke {API_URL_IMAGE} ...")
    try:
        with open(TEST_IMAGE, "rb") as f:
            files = {"file": (os.path.basename(TEST_IMAGE), f, "image/jpeg")}
            response_img = requests.post(API_URL_IMAGE, files=files, params={"confidence": 0.5}, timeout=10)

        if response_img.status_code == 200 and response_img.headers.get("content-type") == "image/jpeg":
            with open(OUTPUT_IMAGE, "wb") as out_f:
                out_f.write(response_img.content)
            print(f"[+] File gambar beranotasi berhasil diunduh dan disimpan ke: {OUTPUT_IMAGE}")
        else:
            print(f"[!] Gagal mengambil gambar beranotasi: status {response_img.status_code}")

    except Exception as e:
        print(f"[ERROR] {e}")

    print("==================================================")
    print("[+] Pengujian API selesai dengan sukses.")


if __name__ == "__main__":
    test_api()

