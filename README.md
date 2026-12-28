<p align="center">
  <img src="assets/terasframe-logo.png" width="128" alt="TerasFrame AI Camera Logo" />
</p>

<div align="center">

# TerasFrame AI Camera (v8.6.6)

**Kamera AI Android 100% Offline-First dengan AI Frame Hunter, Transisi Zoom Optik Halus Ala iPhone, Film LUT Sinematik, dan Paket Restorasi Foto Flagship Lokal.**

![Version 8.6.6](https://img.shields.io/badge/Version-v8.6.6-FFD60A?style=flat-square&logoColor=black)
![Android API 29+](https://img.shields.io/badge/Android-API%2029%2B-3DDC84?style=flat-square&logo=android&logoColor=white)
![Kotlin](https://img.shields.io/badge/Kotlin-Jetpack%20Compose-7F52FF?style=flat-square&logo=kotlin&logoColor=white)
![CameraX + Camera2](https://img.shields.io/badge/Camera-CameraX%20%2B%20Camera2-4285F4?style=flat-square)
![License GPL-3.0](https://img.shields.io/badge/License-GPL--3.0-blue?style=flat-square)

</div>

**TerasFrame** (`com.terasframe.camera`) adalah aplikasi kamera AI Android independen berbasis **Jetpack Compose**, **CameraX**, **Camera2**, **Google LiteRT**, dan **ONNX Runtime** yang dirancang untuk menghasilkan foto estetik siap unggah secara cepat — baik di luar ruangan, senja, arsitektur, pemandangan alam, maupun kafe/dalam ruangan.

---

## Fitur Utama (v8.6.6)

### 1. AI Frame Hunter, Scenic Auto-Prediction & Sutradara Penuh
- **Auto-Prediksi Pemandangan Lokal (Tanpa Sentuh)**: Saat kamera stabil, model visi lokal (`YOLO11m`, `DepthAnythingV2`, `EfficientNet-Lite2`, `DINOv2`, `M-LSD`, `NIMA Aesthetic/Technical`) otomatis memetakan konteks pemandangan (monumen/candi/arsitektur, danau/laut/gunung/senja, bunga/daun framing alami, jembatan/garis pengarah, hingga potret perjalanan) tanpa membebani baterai.
- **Otak VLM Multimodal Offline On-Demand (`Gemma-4-E2B`)**: Hanya aktif saat tombol **AI** ditekan agar suhu perangkat tetap dingin dan hemat baterai. Memberikan arahan sutradara lengkap satu paket: pemilihan subjek utama, aturan komposisi, lensa/zoom, eksposur hardware (EV), *white balance* (Temp/Tint), filter LUT, serta opsi pindah sudut.
- **Cinematic AI Auto-AF/AE + Anti-Slit-Glare Guard**: Memisahkan titik fokus subjek (*hero AF*) dan pengukuran cahaya (*AE*) langsung di sensor kamera dengan perlindungan agar celah jendela sempit di dalam ruangan tidak menggelapkan seluruh ruangan secara keliru.
- **Tampilan Viewfinder Bersih & Dukungan Penuh 360°**: Bingkai kuning solid `#FFD60A` bersih tanpa efek warna-warni berlebih, *crosshair* tengah `(0.5, 0.5)`, serta dukungan orientasi portrait, landscape, terbalik 180°, dan sudut miring.

### 2. Transisi Lensa Halus & Konsistensi Eksposur (`0.5× ↔ 1×`)
- **Animasi Zoom Optik Halus Ala iPhone (`0.5× ↔ 1×`)**: Mendukung jalur *logical multi-camera zoom* mulus tanpa *rebind* (`setZoomRatio`) saat dibuka oleh HAL perangkat, serta *fallback* animasi *FoV-matched live preview morph* tanpa tepi hitam pada perangkat dengan perpindahan sensor fisik, sembari mempertahankan bingkai putih **ZoomBox 2×/3×** tetap tajam dan akurat.
- **Cross-Lens Exposure Consistency**: Menyamakan kecerahan otomatis saat berpindah antar lensa Ultrawide `0.5×` dan Primary `1×` agar tidak terjadi lonjakan terang-gelap mendadak.

### 3. Paket Restorasi Foto Pasca-Jepret Flagship (Tanpa Real-ESRGAN)
Seluruh peningkatan kualitas berjalan otomatis di latar belakang pasca-jepret (shutter tetap instan, zero efek "plastik" ala GAN; `realesrgan_x4plus.tflite` telah dihapus sepenuhnya):
- **`NAFNet-SIDD-width32` (59,6 MB · LiteRT FP16)**: *Natural photographic denoising* untuk foto redup, malam, dan zoom tanpa merusak tekstur kulit maupun dedaunan.
- **`NAFNet-GoPro-width32` (36,5 MB · LiteRT FP16)**: *Handheld motion-deblur rescue* otomatis saat detektor ketajaman mendeteksi goyangan tangan halus.
- **`RealPLKSR 4×` (28,3 MB · ONNX Runtime, darktable-org MSSIM-pretrain)**: *Partial Large Kernel CNN super-resolution* untuk zoom digital `≥ 1.35×` dan *crop* AI dengan detail fotografis yang tajam dan natural.
- **`CPGA-Net` (0,1 MB · LiteRT FP16, fallback `Zero-DCE`)**: Pencerahan foto malam berbasis *Channel Prior + Gamma Correction* (~2 ms) dengan warna malam lebih akurat serta perlindungan *highlight roll-off*.
- **`AiHdrEnhancer` & `SamsungCoolCastNeutralizer`**: HDR lokal adaptif + penetral bias biru dingin pada dinding/bayangan indoor.

### 4. Arsitektur AI Lokal Lengkap (100% Offline-First + Cloud Opsional)
- **Deteksi & Pelacakan**: `YOLO11m` (INT8), `Face Landmarks` (478 titik), `Face Blendshapes`, `Pose Landmarks Heavy` (33 titik), `Hand Detector`, `Hand Landmarks`, `Gesture Embedder`, `Canned Gesture Classifier` (auto-shutter gestur tangan).
- **Estetika, Ruang & Cahaya**: `NIMA Aesthetic`, `NIMA Technical`, `Depth Anything V2`, `M-LSD`, `FFNet-40S`, `DINOv2 ViT-S/14`, `EfficientNet-Lite2`, `Selfie Multiclass`, `U²-Net`.
- **Machine Learning Lokal Belajar Mandiri (`OnDeviceMlTasteEngine`)**: Belajar langsung dari gaya memotret Anda di perangkat (`terasframe_ml_brain_v7.json`) melalui bank prototipe `DINOv2`, *contextual bandit* komposisi, dan kalibrasi preferensi cahaya/filter.
- **VLM Offline (`Gemma-4-E2B`)**: Unduh 1-klik di **Pengaturan → AI Vision Offline** (disimpan di luar APK dengan fitur resume via **Google LiteRT-LM**). Opsi Cloud AI / REST API tersedia di Pengaturan (default **OFF**).

### 5. Warna Film & LUT 3D Sinematik
- Mendukung **3D LUT `.cube`** real-time di pratinjau OpenGL ES maupun hasil jepretan (CPU/GPU), termasuk `golden_200`, `warm_portrait`, `senja_iphone`, `muted_meadow`, `sunlit_spill`, `moody`, `vivid_cool_400`, `street_mono_400`, `monochrome_400`, `iphone17_neutral_clean`, `iphone17_warm_gold`, `iphone17_rich_contrast`, serta impor `.cube` kustom.
- Kontrol manual lengkap: **RAW (DNG)**, kompensasi eksposur (EV) & slider tap-to-meter, *white balance*, multi-lensa (`0.5×` Ultrawide, `1×` Primary, Tele), *double exposure*, dan galeri dalam aplikasi.

---

## ⚠️ Disclaimer & Spesifikasi Perangkat (AI Lokal)

> **Disclaimer Performa:** TerasFrame menjalankan model visi lokal (`.tflite` + `.onnx`) langsung di perangkat tanpa bergantung pada server cloud, ditambah opsional VLM multimodal offline (`Gemma-4-E2B`). Kelancaran pratinjau 60 FPS, kecepatan pemrosesan pasca-jepret, dan suhu perangkat bergantung pada kelas **chipset (CPU/GPU/NPU)** serta kapasitas **RAM**. Dilengkapi *Thermal AI Governor* untuk menjaga kestabilan perangkat.

### Spesifikasi Rekomendasi (Perangkat Acuan Utama: Samsung Galaxy A56 5G)
- **Arsitektur & OS**: Android 13–16 (`arm64-v8a`) dengan **Camera2 API (`FULL` / `LEVEL_3`)**, OpenGL ES 3.2 / Vulkan / LiteRT XNNPACK & ONNX Runtime.
- **Chipset / Prosesor**: Kelas menengah-atas hingga flagship, setara **Samsung Exynos 1580 (GPU Xclipse 540)**, **Snapdragon 7+ Gen 2 / 8 Gen 1** ke atas, **Dimensity 8200 / 9000** ke atas, atau **Google Tensor G3** ke atas.
- **RAM**: **8 GB – 12 GB** (**12 GB direkomendasikan** untuk menjalankan paket restorasi `NAFNet + RealPLKSR + CPGA-Net` bersama VLM offline `Gemma-4-E2B` secara mulus).
- **Penyimpanan Kosong**: Minimal **4 GB** (untuk APK, model VLM `Gemma-4-E2B` bila diunduh, dan hasil foto resolusi penuh / RAW DNG).

### Spesifikasi Minimum (Tanpa VLM Offline)
- **OS & Arsitektur**: Android 10 (API 29)+, 64-bit (`arm64-v8a`).
- **Chipset & RAM**: Setara **Snapdragon 778G / Exynos 1380 / Dimensity 7050** dengan RAM minimal **6 GB**.

---

## Cara Build APK Release (GitHub Actions / Gradle)

Workflow `.github/workflows/build-apk.yml` otomatis mengunduh & meng-cache 4 model restorasi flagship (`NAFNet-SIDD-width32`, `NAFNet-GoPro-width32`, `RealPLKSR 4×`, `CPGA-Net`) ke dalam `app/src/main/assets/` saat build APK Release sehingga langsung aktif 100% offline tanpa perlu mengunduh ulang di aplikasi.

Push perubahan ke branch `main` untuk memicu build otomatis di GitHub Actions, atau jalankan secara lokal:
```bash
./gradlew :app:assembleRelease --build-cache --parallel --no-daemon
```

---

## Lisensi & Atribusi Sumber Terbuka

Proyek ini berlisensi **GNU General Public License v3.0 (GPL-3.0)** — lihat file [`LICENSE`](LICENSE) untuk detail lengkap.

- **TerasFrame** dikembangkan sebagai proyek independen (`com.terasframe.camera`) di atas fondasi kode sumber terbuka **Zoom Box Camera** (GPL-3.0).
- Model AI lokal mengikuti lisensi open-source masing-masing (MIT / Apache-2.0 / BSD dari LiteRT Community, darktable-org, MediaPipe, Qualcomm AI Hub, dan Google Gemma).
