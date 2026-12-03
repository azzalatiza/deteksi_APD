"""
==============================================================================
PENGUJIAN DETEKSI HELM & ROMPI LOKAL (YOLO11 + OpenCV)
==============================================================================
Skrip ini membaca file gambar (test.jpg atau argumen CLI), mendeteksi
keberadaan Helm (hardhat), Rompi (vest), dan Pekerja (person), lalu
menggambar bounding box dan menyimpannya ke file gambar baru.
"""

import os
import sys
import cv2
import numpy as np
from ultralytics import YOLO

# ==============================================================================
# KONFIGURASI
# ==============================================================================
MODEL_PATH = "best.pt"
# Default gambar uji; jika user memberikan argumen di terminal, gunakan argumen tersebut
DEFAULT_IMAGE = "test.jpg" if os.path.exists("test.jpg") else "crop_webcam.jpg"
CONF_THRESHOLD = 0.35
OUTPUT_PATH = "output_result.jpg"

# Palet warna khusus APD (BGR)
CLASS_COLORS = {
    "hardhat": (0, 215, 255),   # Kuning Emas
    "vest":    (0, 255, 128),   # Hijau Stabilo
    "person":  (255, 191, 0),   # Cyan
}

CLASS_LABELS = {
    "hardhat": "HELM",
    "vest":    "ROMPI",
    "person":  "PEKERJA",
}


def main():
    # Ambil path gambar dari argumen jika ada
    image_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_IMAGE

    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] File model '{MODEL_PATH}' tidak ditemukan!")
        sys.exit(1)

    if not os.path.exists(image_path):
        print(f"[ERROR] File gambar '{image_path}' tidak ditemukan!")
        sys.exit(1)

    print("==================================================")
    print("      PENGUJIAN DETEKSI APD DENGAN YOLO11         ")
    print("==================================================")
    print(f"[*] Memuat model: {MODEL_PATH}")
    # [LOAD MODEL]: Muat bobot model hasil training dari file best.pt
    model = YOLO(MODEL_PATH)
    print(f"[*] Daftar kelas model: {model.names}")

    print(f"[*] Membaca gambar: {image_path}")
    # [PROSES PCD]: Baca file gambar menjadi matriks piksel BGR (OpenCV)
    image = cv2.imread(image_path)
    if image is None:
        print(f"[ERROR] Gagal membaca gambar '{image_path}'. Pastikan format valid.")
        sys.exit(1)

    print(f"[*] Menjalankan inferensi (Confidence Threshold: {CONF_THRESHOLD})...")
    # [DETEKSI YOLO]: Jalankan pengenalan objek APD & saring hasil di bawah threshold
    results = model.predict(source=image, conf=CONF_THRESHOLD, verbose=False)
    result = results[0]
    boxes = result.boxes

    total = len(boxes)
    print(f"[+] Total objek terdeteksi: {total}")
    print("--------------------------------------------------")

    annotated_image = image.copy()

    helm_count = 0
    vest_count = 0
    person_count = 0

    if total > 0:
        for idx, box in enumerate(boxes, start=1):
            # Ambil koordinat kotak [x1, y1, x2, y2], skor keyakinan, dan nama kelasnya
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf_val = float(box.conf[0])
            cls_id = int(box.cls[0])
            raw_name = model.names.get(cls_id, f"Class {cls_id}").lower()

            if "hardhat" in raw_name or "helmet" in raw_name:
                helm_count += 1
            elif "vest" in raw_name:
                vest_count += 1
            elif "person" in raw_name:
                person_count += 1

            label_indo = CLASS_LABELS.get(raw_name, raw_name.upper())
            color = CLASS_COLORS.get(raw_name, (0, 255, 255))

            print(f"  {idx}. {label_indo} ({raw_name}) | Akurasi: {conf_val * 100:.1f}% | Box: [{x1}, {y1}, {x2}, {y2}]")

            # Gambar kotak bounding box & label teks di atas objek
            cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color, thickness=2)

            text = f"{label_indo} {int(conf_val * 100)}%"
            font = cv2.FONT_HERSHEY_SIMPLEX
            (tw, th), baseline = cv2.getTextSize(text, font, 0.55, 1)
            text_y = max(y1, th + 10)
            cv2.rectangle(
                annotated_image,
                (x1, text_y - th - 8),
                (x1 + tw + 6, text_y + baseline - 4),
                color,
                thickness=-1,
            )
            cv2.putText(
                annotated_image,
                text,
                (x1 + 3, text_y - 4),
                font,
                0.55,
                (0, 0, 0),
                1,
                lineType=cv2.LINE_AA,
            )

        print("--------------------------------------------------")
        print(f"[+] Ringkasan: Helm={helm_count}, Rompi={vest_count}, Pekerja={person_count}")
        # [LOGIKA K3]: Evaluasi status kepatuhan dari jumlah helm & rompi yang terdeteksi
        if helm_count > 0 and vest_count > 0:
            print("[+] STATUS: APD Lengkap (Helm & Rompi Terpakai) - AMAN")
        elif helm_count > 0:
            print("[!] STATUS: Helm terdeteksi, namun Rompi tidak ditemukan.")
        elif vest_count > 0:
            print("[!] STATUS: Rompi terdeteksi, namun Helm tidak ditemukan.")
        else:
            print("[-] STATUS: Pekerja tanpa Helm dan Rompi!")
    else:
        print("[-] Tidak ada Helm atau Rompi yang terdeteksi pada ambang batas tersebut.")

    # Simpan gambar hasil deteksi & tampilkan preview jendela OpenCV
    cv2.imwrite(OUTPUT_PATH, annotated_image)
    print("--------------------------------------------------")
    print(f"[+] Gambar hasil anotasi berhasil disimpan di: {OUTPUT_PATH}")

    try:
        window_title = "YOLO11 Deteksi APD - Tekan tombol keyboard untuk keluar"
        cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)
        cv2.imshow(window_title, annotated_image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except Exception as gui_err:
        print(f"[!] Info GUI: Tidak dapat membuka jendela interaktif ({gui_err}).")
        print(f"    Silakan buka '{OUTPUT_PATH}' secara manual.")


if __name__ == "__main__":
    main()
