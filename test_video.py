"""
==============================================================================
SKRIP DETEKSI HELM & ROMPI PADA FILE VIDEO (YOLO11 + OpenCV)
==============================================================================
Skrip ini membaca file video input (MP4, AVI, dsb), mendeteksi Helm (hardhat),
Rompi (vest), dan Pekerja (person) pada setiap frame, lalu merender video baru
dengan bounding box dan statistik realtime.
"""

import argparse
import os
import sys
import time
import cv2
from ultralytics import YOLO

DEFAULT_MODEL = "best.pt"
DEFAULT_CONF = 0.35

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


def process_video(input_path: str, output_path: str, model_path: str = DEFAULT_MODEL, conf_threshold: float = DEFAULT_CONF):
    if not os.path.exists(model_path):
        print(f"[ERROR] File model '{model_path}' tidak ditemukan!")
        sys.exit(1)

    if not os.path.exists(input_path):
        print(f"[ERROR] File video input '{input_path}' tidak ditemukan!")
        sys.exit(1)

    print("==================================================")
    print("   DETEKSI HELM & ROMPI PADA VIDEO (YOLO11)       ")
    print("==================================================")
    print(f"[*] Memuat model: {model_path}")
    # [LOAD MODEL]: Muat bobot model YOLO11 dari file best.pt
    model = YOLO(model_path)
    print(f"[*] Kelas model: {model.names}")

    print(f"[*] Membuka video: {input_path}")
    # Buka video & ambil ukuran resolusi serta FPS-nya
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"[ERROR] Gagal membuka video '{input_path}'.")
        sys.exit(1)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / fps if total_frames > 0 else 0

    print(f"[+] Resolusi    : {width} x {height}")
    print(f"[+] Frame Rate  : {fps:.2f} FPS")
    print(f"[+] Total Frame : {total_frames} ({duration_sec:.1f} detik)")
    print(f"[+] Confidence  : {conf_threshold}")
    print("--------------------------------------------------")

    # Siapkan penulis video (VideoWriter) berformat MP4
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_count = 0
    start_time = time.time()

    print(f"[*] Memproses video ke: '{output_path}' ...")

    # Loop per frame: baca frame -> deteksi APD -> gambar kotak & HUD -> simpan ke video output
    while True:
        ret, frame = cap.read()
        if not ret:  # Video selesai dibaca
            break

        frame_count += 1

        # [DETEKSI YOLO]: Jalankan pengenalan objek APD pada frame saat ini
        results = model.predict(source=frame, conf=conf_threshold, verbose=False)
        result = results[0]
        boxes = result.boxes

        annotated_frame = frame.copy()

        helm_count = 0
        vest_count = 0
        person_count = 0

        # Gambar bounding box & label untuk setiap objek yang terdeteksi
        for box in boxes:
            cls_id = int(box.cls[0])
            raw_name = model.names.get(cls_id, "").lower()
            conf_val = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            if "hardhat" in raw_name or "helmet" in raw_name:
                helm_count += 1
            elif "vest" in raw_name:
                vest_count += 1
            elif "person" in raw_name:
                person_count += 1

            color = CLASS_COLORS.get(raw_name, (0, 255, 255))
            label_ind = CLASS_LABELS.get(raw_name, raw_name.upper())
            caption = f"{label_ind} {int(conf_val * 100)}%"

            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            (tw, th), baseline = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            y_text = max(y1, th + 10)
            cv2.rectangle(annotated_frame, (x1, y_text - th - 8), (x1 + tw + 6, y_text + baseline - 4), color, -1)
            cv2.putText(annotated_frame, caption, (x1 + 3, y_text - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, lineType=cv2.LINE_AA)

        # Panel HUD transparan di pojok kiri atas (alpha blending cv2.addWeighted)
        overlay = annotated_frame.copy()
        cv2.rectangle(overlay, (10, 10), (450, 110), (15, 23, 42), -1)
        cv2.addWeighted(overlay, 0.75, annotated_frame, 0.25, 0, annotated_frame)
        cv2.rectangle(annotated_frame, (10, 10), (450, 110), (51, 65, 85), 1)

        progress_pct = (frame_count / total_frames) * 100 if total_frames > 0 else 0
        cv2.putText(annotated_frame, f"APD Monitor | Frame {frame_count}/{total_frames} ({progress_pct:.0f}%)", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (203, 213, 225), 1, cv2.LINE_AA)

        cv2.putText(annotated_frame, f"Helm: {helm_count}   Rompi: {vest_count}   Orang: {person_count}", (20, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

        # [LOGIKA K3]: Evaluasi status kelengkapan APD pada frame ini
        if helm_count > 0 and vest_count > 0:
            status_text = "[V] APD Lengkap (Helm + Rompi)"
            status_color = (0, 255, 128)
        elif helm_count > 0:
            status_text = "[!] Helm Ada | Rompi Tidak Terdeteksi"
            status_color = (0, 215, 255)
        elif vest_count > 0:
            status_text = "[!] Rompi Ada | Helm Tidak Terdeteksi"
            status_color = (0, 215, 255)
        else:
            status_text = "[-] Menunggu Deteksi Helm / Rompi"
            status_color = (148, 163, 184)

        cv2.putText(annotated_frame, status_text, (20, 95),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, status_color, 2, cv2.LINE_AA)

        out.write(annotated_frame)

        # Cetak progress FPS & sisa waktu tiap 30 frame
        if frame_count % 30 == 0 or frame_count == total_frames:
            elapsed = time.time() - start_time
            proc_fps = frame_count / elapsed if elapsed > 0 else 0
            eta = (total_frames - frame_count) / proc_fps if proc_fps > 0 and total_frames > 0 else 0
            print(f"  Frame {frame_count}/{total_frames} ({progress_pct:.1f}%) | "
                  f"Kecepatan: {proc_fps:.1f} FPS | Estimasi Sisa: {eta:.1f} detik", end="\r")

    cap.release()
    out.release()
    total_elapsed = time.time() - start_time

    print("\n--------------------------------------------------")
    print("[+] PROSES VIDEO SELESAI!")
    print(f"[+] Total Waktu Pemrosesan : {total_elapsed:.2f} detik")
    print(f"[+] Rata-rata Kecepatan    : {frame_count / total_elapsed:.1f} FPS")
    print(f"[+] Video Hasil Disimpan di: {output_path}")
    print("==================================================")


def main():
    parser = argparse.ArgumentParser(description="Deteksi Helm & Rompi pada Video menggunakan YOLO11.")
    parser.add_argument("--input", "-i", type=str, default="input_video.mp4",
                        help="Path file video input (contoh: cctv.mp4)")
    parser.add_argument("--output", "-o", type=str, default="output_video.mp4",
                        help="Path file video output (default: output_video.mp4)")
    parser.add_argument("--conf", "-c", type=float, default=DEFAULT_CONF,
                        help="Threshold keyakinan deteksi (0.1 - 1.0, default 0.35)")
    parser.add_argument("--model", "-m", type=str, default=DEFAULT_MODEL,
                        help="Path model YOLO (default: best.pt)")

    args = parser.parse_args()
    process_video(args.input, args.output, args.model, args.conf)


if __name__ == "__main__":
    main()
