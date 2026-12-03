import os
import shutil
import tempfile
import time
from contextlib import asynccontextmanager
from typing import Dict, List, Optional
import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response
from pydantic import BaseModel
from ultralytics import YOLO

# ==============================================================================
# 1. KONFIGURASI SERVER & LOAD MODEL (best.pt)
# ==============================================================================
MODEL_PATH = "best.pt"  # File bobot model YOLO11 hasil training (otak pengenal APD)
INDEX_HTML_PATH = os.path.join(os.path.dirname(__file__), "index.html")
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ALLOWED_MIME_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

# Cache model di RAM agar tidak perlu load ulang best.pt di setiap request
model_cache: Optional[YOLO] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Dijalankan sekali saat server start (muat model) dan saat shutdown (bersihkan RAM)."""
    global model_cache
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"File bobot model '{MODEL_PATH}' tidak ditemukan. "
            "Pastikan best.pt berada di direktori aplikasi."
        )
    print(f"[*] Memuat model YOLOv8 dari: {MODEL_PATH}")
    # [LOAD MODEL]: Muat file bobot best.pt ke memori sekali saja saat server menyala
    model_cache = YOLO(MODEL_PATH)
    print("[+] Model berhasil dimuat ke memori dan siap melayani request.")
    yield
    model_cache = None
    print("[*] Server dimatikan, resource model telah dibersihkan.")


# Inisialisasi aplikasi FastAPI
app = FastAPI(
    title="Helmet & Vest Detection API - YOLO11",
    description=(
        "Web API untuk mendeteksi Helm Keselamatan (hardhat), Rompi (vest), dan Pekerja (person) "
        "berbasis model YOLO11. Siap diintegrasikan dengan aplikasi web seperti Laravel, Node.js, atau dashboard."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

# Konfigurasi CORS agar API dapat diakses dari domain frontend / Laravel
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Ubah sesuai domain produksi (misal: https://myapp.test)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==============================================================================
# 2. FORMAT DATA JSON (PYDANTIC) - Skema balasan API
# ==============================================================================
class BoundingBox(BaseModel):
    x1: float  # Koordinat kiri-atas kotak (piksel)
    y1: float
    x2: float  # Koordinat kanan-bawah kotak (piksel)
    y2: float


class DetectionItem(BaseModel):
    class_id: int       # ID kelas (0=hardhat, 1=vest, 2=person)
    class_name: str     # Nama kelas APD
    confidence: float   # Tingkat keyakinan model (0.0 - 1.0)
    box: BoundingBox    # Posisi kotak objek


class DetectionResponse(BaseModel):
    success: bool
    message: str
    filename: str
    total_detections: int
    class_summary: Dict[str, int]   # Rekap jumlah per kelas (misal: {"hardhat": 1, "vest": 1})
    detections: List[DetectionItem]


# ==============================================================================
# 3. HALAMAN WEB DASHBOARD & CEK STATUS SERVER
# ==============================================================================
# Menampilkan file index.html saat user membuka http://127.0.0.1:8000/
@app.get("/", response_class=HTMLResponse, tags=["Web Dashboard"])
def get_dashboard():
    """
    Halaman Dashboard Web APD Vision AI (Modern, Bersih, dan Interaktif).
    Menyediakan UI drag-and-drop, visualisasi bounding box sebelum/sesudah,
    serta indikator kepatuhan standar K3.
    """
    if os.path.exists(INDEX_HTML_PATH):
        with open(INDEX_HTML_PATH, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse(
        "<h1>Dashboard HTML tidak ditemukan di direktori proyek.</h1>",
        status_code=404,
    )


# Cek apakah server hidup dan model best.pt sudah termuat di memori
@app.get("/api/info", tags=["Health Check"])
def root():
    """Endpoint JSON untuk memeriksa status server dan kesiapan model."""
    return {
        "status": "online",
        "service": "YOLOv8 APD Detection API",
        "model_loaded": model_cache is not None,
        "available_classes": model_cache.names if model_cache else {},
    }


# ==============================================================================
# 4. FITUR UPLOAD FOTO (AMBIL DATA JSON) -> Dipakai tab "Analisis Foto" & API
# ==============================================================================
# Alur: Validasi file -> Baca ke RAM -> Decode ke OpenCV -> Deteksi YOLO -> Balas JSON
@app.post(
    "/predict",
    response_model=DetectionResponse,
    status_code=status.HTTP_200_OK,
    tags=["Detection"],
    summary="Deteksi APD dari file gambar yang diunggah",
)
async def predict_apd(
    file: UploadFile = File(..., description="File gambar (JPEG, PNG, WEBP, BMP)"),
    confidence: float = Query(
        0.5,
        ge=0.1,
        le=1.0,
        description="Ambang batas keyakinan deteksi (0.1 - 1.0, default 0.5)",
    ),
):
    """
    Endpoint utama deteksi APD:
    - Menerima file upload via form multipart
    - Memvalidasi ekstensi dan tipe MIME
    - Mendeteksi objek dengan model best.pt
    - Mengembalikan format JSON berisi total objek, rangkuman per kelas, dan koordinat box.
    """
    # 1. Validasi ekstensi file agar hanya gambar yang boleh masuk
    filename = file.filename or ""
    _, ext = os.path.splitext(filename.lower())
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Ekstensi file '{ext}' tidak diizinkan. "
                f"Format yang didukung: {', '.join(ALLOWED_EXTENSIONS)}"
            ),
        )

    # 2. Validasi tipe MIME dari header upload
    if file.content_type and file.content_type.lower() not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Tipe konten '{file.content_type}' bukan gambar yang valid.",
        )

    # 3. Baca file gambar ke memori (RAM) tanpa perlu disimpan ke harddisk
    try:
        contents = await file.read()
        if len(contents) == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="File gambar yang diunggah kosong (0 bytes).",
            )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Gagal membaca payload file: {str(e)}",
        )

    # 4. [PROSES PCD]: Ubah byte file menjadi matriks gambar OpenCV (array piksel BGR)
    np_arr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File rusak atau format byte bukan gambar valid yang dapat didecode.",
        )

    # 5. [DETEKSI YOLO]: Kenali helm, rompi, & pekerja dengan best.pt (otomatis resize, normalisasi, & NMS)
    if model_cache is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Model belum siap di memori server.",
        )

    try:
        results = model_cache.predict(source=image, conf=confidence, verbose=False)
        result = results[0]   # Hasil gambar ke-1
        boxes = result.boxes  # Daftar kotak objek yang lolos batas keyakinan (conf)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Terjadi kesalahan saat memproses gambar dengan model: {str(e)}",
        )

    # 6. Ambil hasil tebakan model (nama kelas, akurasi, & koordinat) untuk dikirim sebagai JSON
    detections: List[DetectionItem] = []
    class_summary: Dict[str, int] = {}

    for box in boxes:
        cls_id = int(box.cls[0])
        cls_name = model_cache.names.get(cls_id, f"Class {cls_id}")  # Ubah ID angka -> nama kelas
        conf_score = round(float(box.conf[0]), 4)
        x1, y1, x2, y2 = box.xyxy[0].tolist()

        # Hitung total masing-masing objek (hardhat, vest, person)
        class_summary[cls_name] = class_summary.get(cls_name, 0) + 1

        detections.append(
            DetectionItem(
                class_id=cls_id,
                class_name=cls_name,
                confidence=conf_score,
                box=BoundingBox(
                    x1=round(x1, 2),
                    y1=round(y1, 2),
                    x2=round(x2, 2),
                    y2=round(y2, 2),
                ),
            )
        )

    return DetectionResponse(
        success=True,
        message="Inferensi deteksi berhasil dilakukan.",
        filename=filename,
        total_detections=len(detections),
        class_summary=class_summary,
        detections=detections,
    )


# Alias endpoint '/detect' agar fleksibel
@app.post(
    "/detect",
    response_model=DetectionResponse,
    status_code=status.HTTP_200_OK,
    tags=["Detection"],
    include_in_schema=False,
)
async def detect_apd_alias(
    file: UploadFile = File(...),
    confidence: float = Query(0.5, ge=0.1, le=1.0),
):
    """Alias dari endpoint /predict untuk kemudahan integrasi."""
    return await predict_apd(file=file, confidence=confidence)


# ==============================================================================
# 5. FITUR UPLOAD FOTO (AMBIL GAMBAR BERANOTASI) -> Dipakai tab "Analisis Foto"
# ==============================================================================
# Alur: Validasi -> Baca & decode gambar -> Deteksi + gambar kotak (.plot) -> Balas file JPEG
@app.post(
    "/predict/image",
    tags=["Detection"],
    summary="Deteksi APD dan kembalikan langsung file gambar beranotasi (JPEG)",
    responses={
        200: {
            "content": {"image/jpeg": {}},
            "description": "File gambar hasil anotasi dengan bounding box dan label APD.",
        }
    },
)
async def predict_apd_annotated_image(
    file: UploadFile = File(..., description="File gambar yang akan dideteksi"),
    confidence: float = Query(0.5, ge=0.1, le=1.0, description="Confidence threshold"),
):
    """
    Endpoint tambahan untuk kebutuhan UI web / dashboard:
    Mendeteksi APD lalu mengembalikan respons file gambar JPEG beranotasi bounding box secara langsung,
    sehingga Laravel atau frontend dapat langsung menampilkannya pada tag <img>.
    """
    # 1. Validasi ekstensi file foto
    filename = file.filename or ""
    _, ext = os.path.splitext(filename.lower())
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Ekstensi file '{ext}' tidak diizinkan.",
        )

    # 2. Baca byte file foto ke memori (RAM)
    contents = await file.read()
    if len(contents) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File gambar kosong.",
        )

    # 3. [PROSES PCD]: Decode byte menjadi matriks gambar OpenCV (BGR)
    np_arr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File bukan format gambar yang valid.",
        )

    if model_cache is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Model belum siap di memori.",
        )

    # 4. [DETEKSI YOLO + VISUAL]: Deteksi APD lalu gambar kotak + label dengan .plot()
    results = model_cache.predict(source=image, conf=confidence, verbose=False)
    annotated_frame = results[0].plot()

    # 5. Encode gambar hasil ke format JPEG agar bisa langsung tampil di tag <img> browser
    success, encoded_img = cv2.imencode(".jpg", annotated_frame)
    if not success:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Gagal melakukan encoding gambar hasil anotasi.",
        )

    return Response(content=encoded_img.tobytes(), media_type="image/jpeg")


# ==============================================================================
# 6. FITUR LIVE WEBCAM BROWSER -> Dipakai tab "Live Webcam" (dipanggil tiap ~80ms)
# ==============================================================================
# Alur: Terima 1 frame JPEG -> Decode OpenCV -> Deteksi YOLO -> Hitung K3 -> Balas JSON ringan
@app.post(
    "/api/detect-frame",
    tags=["Webcam Live"],
    summary="Endpoint cepat untuk stream frame webcam dari browser",
)
async def detect_webcam_frame(
    file: UploadFile = File(...),
    confidence: float = Query(0.35, ge=0.05, le=0.95),
):
    """
    Endpoint ultra-cepat untuk mendeteksi frame yang dikirim langsung dari webcam browser.
    Mengembalikan koordinat bounding box, jumlah helm & rompi, serta status K3 untuk digambar di canvas.
    """
    if model_cache is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Model belum siap.",
        )

    # 1. Baca & ubah frame kamera dari browser menjadi gambar OpenCV
    contents = await file.read()
    if not contents:
        return {"success": False, "error": "Frame kosong"}

    np_arr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if image is None:
        return {"success": False, "error": "Decode frame gagal"}

    # 2. [DETEKSI YOLO]: Deteksi frame dengan best.pt lalu balas koordinat JSON saja (ringan agar FPS tinggi)
    results = model_cache.predict(source=image, conf=confidence, verbose=False)
    boxes = results[0].boxes

    helm_count = 0
    vest_count = 0
    person_count = 0
    detected_items = []

    # 3. Ambil koordinat & hitung jumlah helm, rompi, dan pekerja
    for box in boxes:
        cls_id = int(box.cls[0])
        cls_name = model_cache.names.get(cls_id, f"class_{cls_id}").lower()
        conf_val = round(float(box.conf[0]), 3)
        x1, y1, x2, y2 = [round(float(v), 1) for v in box.xyxy[0].tolist()]

        if "hardhat" in cls_name or "helmet" in cls_name:
            helm_count += 1
            std_name = "hardhat"
        elif "vest" in cls_name:
            vest_count += 1
            std_name = "vest"
        elif "person" in cls_name:
            person_count += 1
            std_name = "person"
        else:
            std_name = cls_name

        detected_items.append({
            "class_name": std_name,
            "confidence": conf_val,
            "box": [x1, y1, x2, y2]
        })

    # 4. [LOGIKA K3]: Tentukan status kepatuhan dari kombinasi helm, rompi, dan pekerja
    if helm_count > 0 and vest_count > 0:
        status_k3 = "safe"
        status_msg = "APD LENGKAP: Helm & Rompi Terpakai"
    elif helm_count > 0:
        status_k3 = "partial"
        status_msg = "Helm Ada | Rompi Belum Terdeteksi"
    elif vest_count > 0:
        status_k3 = "partial"
        status_msg = "Rompi Ada | Helm Belum Terdeteksi"
    elif person_count > 0:
        status_k3 = "violation"
        status_msg = "Pekerja Tanpa Helm & Rompi!"
    else:
        status_k3 = "none"
        status_msg = "Tidak ada objek APD terdeteksi"

    return {
        "success": True,
        "counts": {
            "hardhat": helm_count,
            "vest": vest_count,
            "person": person_count,
        },
        "status": status_k3,
        "status_message": status_msg,
        "boxes": detected_items,
    }


# ==============================================================================
# 7. FITUR UPLOAD VIDEO REKAMAN -> Dipakai tab "Analisis Video"
# ==============================================================================
# Alur: Validasi video -> Simpan sementara -> Baca frame -> Deteksi & gambar kotak -> Export MP4
@app.post(
    "/predict/video",
    tags=["Video Processing"],
    summary="Unggah video dan unduh hasil rekaman beranotasi APD",
)
async def predict_video_file(
    file: UploadFile = File(..., description="File video (MP4, AVI, MOV, WEBM)"),
    confidence: float = Query(0.35, ge=0.1, le=0.9),
    max_frames: int = Query(300, description="Batas maksimal frame yang diproses"),
):
    """
    Endpoint pemrosesan video:
    - Menerima unggahan video
    - Memproses frame demi frame dengan YOLO11
    - Menggambar bounding box helm & rompi
    - Mengembalikan file video MP4 hasil anotasi
    """
    if model_cache is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Model belum siap.",
        )

    # 1. Validasi format file video (MP4/AVI/MOV/MKV/WEBM)
    filename = file.filename or "video.mp4"
    _, ext = os.path.splitext(filename.lower())
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Format video '{ext}' tidak didukung. Format: {', '.join(ALLOWED_VIDEO_EXTENSIONS)}",
        )

    # 2. Simpan video sementara ke folder temp agar bisa dibuka OpenCV
    temp_dir = tempfile.gettempdir()
    input_video_path = os.path.join(temp_dir, f"input_{int(time.time())}{ext}")
    output_video_path = os.path.join(temp_dir, f"output_{int(time.time())}.mp4")

    try:
        with open(input_video_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # 3. Buka video input & baca ukuran resolusi serta FPS aslinya
        cap = cv2.VideoCapture(input_video_path)
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Gagal membuka file video yang diunggah.")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

        # 4. Siapkan VideoWriter (codec mp4v) untuk menulis video hasil berformat MP4
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

        # 5. [DETEKSI YOLO]: Loop per frame -> deteksi APD -> gambar kotak -> tulis ke video output
        frames_processed = 0
        while cap.isOpened() and frames_processed < max_frames:
            ret, frame = cap.read()
            if not ret:  # Video habis
                break

            results = model_cache.predict(source=frame, conf=confidence, verbose=False)
            annotated_frame = results[0].plot()
            out.write(annotated_frame)
            frames_processed += 1
 
        # 6. Tutup pembaca & penulis video agar file MP4 tersimpan sempurna, lalu kirim ke browser
        cap.release()
        out.release()

        if not os.path.exists(output_video_path) or os.path.getsize(output_video_path) == 0:
            raise HTTPException(status_code=500, detail="Gagal merender video output.")

        return FileResponse(
            path=output_video_path,
            media_type="video/mp4",
            filename=f"hasil_deteksi_{os.path.splitext(filename)[0]}.mp4",
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Terjadi kesalahan saat memproses video: {str(e)}")
    finally:
        # Selalu hapus file video input sementara setelah selesai
        if os.path.exists(input_video_path):
            try:
                os.remove(input_video_path)
            except Exception:
                pass



