"""
==============================================================================
REALTIME MONITORING DETEKSI HELM & ROMPI (YOLO11)
==============================================================================
Skrip untuk mendeteksi Helm (hardhat), Rompi (vest), dan Pekerja (person)
secara langsung menggunakan Webcam laptop atau RTSP CCTV kamera proyek.
"""

import os
import sys
import time
import cv2
import numpy as np
from ultralytics import YOLO

# ==============================================================================
# KONFIGURASI
# ==============================================================================
MODEL_PATH = "best.pt"
# Gunakan 0 untuk webcam utama, atau isi path 'video.mp4' / URL RTSP CCTV
VIDEO_SOURCE = 0
DEFAULT_CONF = 0.35  # Ambang batas optimal untuk webcam indoor & outdoor

# Warna BGR khusus untuk setiap kelas APD
CLASS_COLORS = {
    "hardhat": (0, 215, 255),   # Kuning Emas / Helm Safety
    "vest":    (0, 255, 128),   # Hijau Stabilo / Rompi Safety
    "person":  (255, 191, 0),   # Cyan / Pekerja
}

# Terjemahan label ke Bahasa Indonesia
CLASS_LABELS = {
    "hardhat": "HELM",
    "vest":    "ROMPI",
    "person":  "PEKERJA",
}


def open_camera(source):
    """Buka webcam (prioritas DirectShow di Windows agar lebih cepat dan stabil)."""
    if isinstance(source, int):
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(source)
    else:
        cap = cv2.VideoCapture(source)
    return cap


def main():
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model bobot '{MODEL_PATH}' tidak ditemukan!")
        sys.exit(1)

    print("==================================================")
    print("   MONITORING APD REALTIME: HELMET & VEST (YOLO11) ")
    print("==================================================")
    print(f"[*] Memuat model YOLO11 dari: {MODEL_PATH}")
    # [LOAD MODEL]: Muat bobot model YOLO11 dari file best.pt
    model = YOLO(MODEL_PATH)

    print(f"[*] Kelas terdaftar pada model: {model.names}")
    print(f"[*] Membuka kamera (Sumber: {VIDEO_SOURCE})...")
    cap = open_camera(VIDEO_SOURCE)

    if not cap.isOpened():
        print(f"[ERROR] Tidak dapat membuka kamera (sumber {VIDEO_SOURCE}).")
        print("Pastikan kamera tidak sedang dipakai aplikasi lain (seperti Zoom/Teams/Browser).")
        sys.exit(1)

    # Set resolusi webcam standar (640x480 untuk framerate tinggi)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    prev_time = time.time()
    fps = 0.0
    current_conf = DEFAULT_CONF

    print("[+] Video stream aktif!")
    print("    - Tekan 'q' : Keluar")
    print("    - Tekan '+' : Naikkan batas confidence (+5%)")
    print("    - Tekan '-' : Turunkan batas confidence (-5%)")
    print("    - Tekan 's' : Simpan foto (snapshot)")

    # Loop real-time: ambil frame kamera -> deteksi YOLO -> gambar kotak & HUD -> tampilkan
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[-] Gagal membaca frame dari kamera.")
            break

        # 1. [DETEKSI YOLO]: Jalankan pengenalan objek APD pada frame kamera saat ini
        results = model.predict(source=frame, conf=current_conf, verbose=False)
        result = results[0]
        boxes = result.boxes

        # 2. Hitung jumlah helm, rompi, dan pekerja
        helm_count = 0
        vest_count = 0
        person_count = 0

        annotated_frame = frame.copy()

        # 3. Gambar kotak deteksi & label untuk tiap objek
        for box in boxes:
            cls_id = int(box.cls[0])
            raw_name = model.names.get(cls_id, f"class_{cls_id}").lower()
            conf_val = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            if "hardhat" in raw_name or "helmet" in raw_name:
                helm_count += 1
            elif "vest" in raw_name:
                vest_count += 1
            elif "person" in raw_name:
                person_count += 1

            color = CLASS_COLORS.get(raw_name, (255, 255, 255))
            label_ind = CLASS_LABELS.get(raw_name, raw_name.upper())
            caption = f"{label_ind} {int(conf_val * 100)}%"

            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)

            (tw, th), baseline = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            y_text = max(y1, th + 10)
            cv2.rectangle(
                annotated_frame,
                (x1, y_text - th - 8),
                (x1 + tw + 6, y_text + baseline - 4),
                color,
                -1,
            )
            cv2.putText(
                annotated_frame,
                caption,
                (x1 + 3, y_text - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 0),
                1,
                lineType=cv2.LINE_AA,
            )

        # 4. Hitung FPS (1 / waktu proses per frame)
        curr_time = time.time()
        td = curr_time - prev_time
        if td > 0:
            fps = 1.0 / td
        prev_time = curr_time

        # 5. Panel HUD transparan di pojok kiri atas (alpha blending cv2.addWeighted)
        h, w = annotated_frame.shape[:2]
        hud_w = min(480, w - 20)
        hud_h = 100

        overlay = annotated_frame.copy()
        cv2.rectangle(overlay, (10, 10), (10 + hud_w, 10 + hud_h), (15, 23, 42), -1)
        cv2.addWeighted(overlay, 0.75, annotated_frame, 0.25, 0, annotated_frame)
        cv2.rectangle(annotated_frame, (10, 10), (10 + hud_w, 10 + hud_h), (51, 65, 85), 1)

        # Baris 1: FPS & Parameter Model
        cv2.putText(
            annotated_frame,
            f"FPS: {fps:.1f} | YOLO11 APD | Conf: {int(current_conf * 100)}% (+/-)",
            (20, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (203, 213, 225),
            1,
            lineType=cv2.LINE_AA,
        )

        # Baris 2: Statistik Jumlah Objek
        stats_text = f"Helm: {helm_count}   Rompi: {vest_count}   Orang: {person_count}"
        cv2.putText(
            annotated_frame,
            stats_text,
            (20, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (248, 250, 252),
            2,
            lineType=cv2.LINE_AA,
        )

        # Baris 3: Status Evaluasi K3
        if helm_count > 0 and vest_count > 0:
            status_str = "[V] APD LENGKAP: Helm & Rompi Terpakai"
            status_col = (0, 255, 128)  # Hijau
        elif helm_count > 0 and vest_count == 0:
            status_str = "[!] Helm Ada | Rompi Belum Terdeteksi"
            status_col = (0, 215, 255)  # Kuning
        elif vest_count > 0 and helm_count == 0:
            status_str = "[!] Rompi Ada | Helm Belum Terdeteksi"
            status_col = (0, 215, 255)  # Kuning
        elif person_count > 0:
            status_str = "[X] PERINGATAN: Pekerja Tanpa Helm & Rompi!"
            status_col = (0, 0, 255)    # Merah
        else:
            status_str = "Menunggu objek APD (Helm / Rompi)..."
            status_col = (148, 163, 184)  # Abu-abu

        cv2.putText(
            annotated_frame,
            status_str,
            (20, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            status_col,
            2,
            lineType=cv2.LINE_AA,
        )

        # 6. Tampilkan Frame ke Window
        window_title = "YOLO11 Deteksi Helm & Rompi (Tekan 'q' untuk keluar)"
        cv2.imshow(window_title, annotated_frame)

        # 7. Kontrol keyboard ('q'=keluar, '+'/'-'=atur confidence, 's'=simpan foto)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key in (ord("+"), ord("=")):
            current_conf = min(0.95, round(current_conf + 0.05, 2))
            print(f"[*] Batas keyakinan (confidence) dinaikkan: {int(current_conf * 100)}%")
        elif key in (ord("-"), ord("_")):
            current_conf = max(0.05, round(current_conf - 0.05, 2))
            print(f"[*] Batas keyakinan (confidence) diturunkan: {int(current_conf * 100)}%")
        elif key == ord("s"):
            snap_name = f"snapshot_apd_{int(time.time())}.jpg"
            cv2.imwrite(snap_name, annotated_frame)
            print(f"[+] Tangkapan layar disimpan ke: {snap_name}")

    cap.release()
    cv2.destroyAllWindows()
    print("[*] Monitoring webcam dihentikan.")


if __name__ == "__main__":
    main()
