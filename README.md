<p align="center">
  <img src="assets/terasframe-logo.png" width="128" alt="TerasFrame AI Camera Logo" />
</p>

<div align="center">

# TerasFrame AI Camera

**Kamera AI Android dengan Panduan Komposisi Cerdas, Film LUT Sinematik, dan Machine Learning Lokal 100% di Perangkat.**

![Android API 29+](https://img.shields.io/badge/Android-API%2029%2B-3DDC84?style=flat-square&logo=android&logoColor=white)
![Kotlin](https://img.shields.io/badge/Kotlin-Jetpack%20Compose-7F52FF?style=flat-square&logo=kotlin&logoColor=white)
![CameraX + Camera2](https://img.shields.io/badge/Camera-CameraX%20%2B%20Camera2-4285F4?style=flat-square)
![License GPL-3.0](https://img.shields.io/badge/License-GPL--3.0-blue?style=flat-square)

</div>

**TerasFrame** (`com.terasframe.camera`) adalah aplikasi kamera AI Android independen berbasis **Jetpack Compose**, **CameraX**, dan **Camera2** yang dirancang untuk menghasilkan foto estetik siap unggah secara cepat — baik di luar ruangan, senja, maupun kafe/dalam ruangan.

---

## Fitur Utama

### 1. AI Komposisi & Auto-Frame Cerdas
- **Mesin Auto-Frame 14-Crop (`FramedCandidateCropEngine`)**: Memindai seluruh 9 kotak grid 3×3 secara adil tanpa bias objek tengah, menghasilkan hingga 14 kandidat bingkai di sekitar subjek utama, lalu menilai setiap kandidat dengan **NIMA Aesthetic** dan profil cahaya lokal.
- **Komposisi Adaptif Sesuai Pemandangan**: Otomatis memusatkan subjek kafe/makanan/produk di kotak tengah 3×3, atau menggeser ke **Langit 2/3 (`HORIZON_LOW_SKY`)**, **Rule of Thirds**, dan **Siluet** saat menghadapi senja, langit dramatis, atau arsitektur.
- **Frame Manual Cepat 100% Offline (`Your Frame`)**: Menggambar kotak pilihan sendiri langsung diproses secara lokal dalam `< 0,3` detik dengan kunci pelacakan stabil.
- **Dukungan Penuh 360°**: Mendukung mode portrait, landscape kiri/kanan, terbalik 180°, serta sudut miring/tilt dengan crosshair tengah `(0.5, 0.5)` yang bersih.

### 2. Arsitektur AI Hibrida (20 Model `.tflite` + VLM Offline + Cloud Opsional)
- **20 Model Lokal `.tflite`** (berjalan langsung di perangkat):
  - Deteksi & pelacakan: `YOLO11m` (INT8), `Face Landmarks` (478 titik), `Face Blendshapes`, `Pose Landmarks Heavy` (33 titik), `Hand Detector`, `Hand Landmarks`, `Gesture Embedder`, `Canned Gesture Classifier` (auto-shutter gestur tangan).
  - Estetika, ruang & cahaya: `NIMA Aesthetic`, `NIMA Technical`, `Depth Anything V2`, `M-LSD` (garis arsitektur/horizon), `FFNet-40S` (segmentasi langit/gedung/vegetasi), `DINOv2 ViT-S/14` (sidik visual), `EfficientNet-Lite2`, `Selfie Multiclass`, `U²-Net`.
  - Peningkatan kualitas foto pasca-jepret: `NAFNet-SIDD-width32` (denoise & ketajaman natural), `Real-ESRGAN x4plus` (cadangan), dan `Zero-DCE` (cahaya malam).
- **Otak VLM Multimodal Offline (`InternVL3.5-2B` · 1.62 GB)**: Dapat diunduh 1-klik langsung dari menu **Pengaturan → AI Vision Offline** (disimpan di luar APK dengan fitur resume) menggunakan runtime **Google LiteRT-LM**, dipasok data sensor & NIMA untuk arahan komposisi satu kalimat yang tajam tanpa internet.

### 3. Machine Learning Lokal Belajar Mandiri (`OnDeviceMlTasteEngine`)
- Belajar langsung dari kebiasaan memotret Anda di perangkat (tersimpan di `terasframe_ml_brain_v7.json`, tanpa unggah data pribadi):
  - **Bank Prototipe Visual `DINOv2`** (48 positif & 24 negatif) untuk mengenali gaya objek favorit Anda.
  - **Contextual Bandit Komposisi**: Mengingat pilihan sudut favorit (`Tengah`, `Rule of Thirds`, `Langit 2/3`, dll.) per jenis suasana dan orientasi.
  - **Bobot Cahaya & Subjek Adaptif**: Otomatis menyesuaikan preferensi warna hidup, cahaya hangat, kilau lampu, kontras, serta kecenderungan objek kafe maupun elektronik estetik.
  - **Regresi Zoom, EV & Filter**: Menyesuaikan bias zoom, kecerahan (EV), dan rekomendasi filter secara bertahap (Lv.1–Lv.5 di menu Pengaturan).

### 4. Warna Film & LUT 3D Sinematik
- Mendukung **3D LUT `.cube`** real-time di pratinjau OpenGL ES maupun hasil jepretan (CPU/GPU), termasuk preset **Senja i12** (`senja_iphone.cube`) yang diracik khusus untuk warna langit senja biru-merah muda dengan perlindungan warna kulit dan *highlight roll-off*, serta kemampuan impor file `.cube` milik sendiri.
- Kontrol manual lengkap: **RAW (DNG)**, kompensasi eksposur (EV), *white balance*, multi-lensa (Ultrawide, Primary, Tele), *double exposure*, dan galeri dalam aplikasi.

---

## ⚠️ Disclaimer & Spesifikasi Perangkat (AI Lokal)

> **Disclaimer Performa:** TerasFrame menjalankan hingga **20 model AI lokal (`.tflite`)** dan opsional **VLM multimodal offline (`InternVL3.5-2B`, 1,62 GB)** langsung di perangkat tanpa bergantung penuh pada server cloud. Kelancaran pratinjau 60 FPS, kecepatan *Auto-Frame*, suhu perangkat, dan penggunaan baterai sangat bergantung pada kelas **chipset (CPU/GPU/NPU)** serta kapasitas **RAM** ponsel Anda. Meski sudah dilengkapi *Thermal AI Governor* (otomatis meringankan beban saat suhu naik atau baterai rendah), ponsel kelas *entry-level* dapat mengalami penurunan FPS, jeda pemrosesan, atau gagal memuat model VLM 2B.

### Spesifikasi Minimum (20 Model `.tflite` Lokal — Tanpa VLM 2B)
- **Arsitektur & OS**: Android 10 (API 29)+, wajib **64-bit (`arm64-v8a`)** dengan dukungan **Camera2 API (`FULL` / `LEVEL_3`)**.
- **Chipset / Prosesor**: Kelas menengah setara **Snapdragon 778G / 7s Gen 2**, **MediaTek Dimensity 7050 / 8050**, atau **Samsung Exynos 1380** ke atas.
- **RAM**: Minimal **6 GB** (dengan sisa RAM bebas sekitar 2 GB saat kamera dibuka).
- **Penyimpanan Kosong**: Minimal **1 GB** untuk instalasi aplikasi dan cache pemrosesan foto.

### Spesifikasi Rekomendasi (60 FPS Mulus + 14-Crop NIMA + NAFNet + VLM `InternVL3.5-2B`)
- **Arsitektur & OS**: Android 13–15+ (`arm64-v8a`) dengan akselerasi GPU **OpenGL ES 3.2 / Vulkan / LiteRT GPU Delegate**.
- **Chipset / Prosesor**: Kelas menengah-atas hingga flagship, setara **Samsung Exynos 1580** (*perangkat acuan utama: Samsung Galaxy A56 5G*), **Snapdragon 7+ Gen 2 / 8 Gen 1** ke atas, **Dimensity 8200 / 9000** ke atas, atau **Google Tensor G3** ke atas.
- **RAM**: **8 GB – 12 GB** (**12 GB sangat disarankan** bila mengunduh & menjalankan VLM offline `InternVL3.5-2B` agar bebas *out-of-memory* dan tetap responsif).
- **Penyimpanan Kosong**: Minimal **3,5 GB** (untuk APK, file model `InternVL3.5-2B` ~1,62 GB, dan hasil foto RAW/DNG).

### Catatan Tambahan
- **Tanpa Unduh VLM 2B di HP RAM 6–8 GB**: Jika ponsel Anda berada di bawah spesifikasi rekomendasi, Anda tetap bisa menikmati seluruh **20 model `.tflite` ringan** + saran **Cloud AI gratis** saat online tanpa perlu mengunduh `InternVL3.5-2B`.
- **Dukungan Multi-Lensa (`0.5x` Ultrawide / Telephoto)**: Bergantung pada kebijakan pabrikan HP dalam membuka akses kamera fisik melalui Android Camera2 API.

---

## Cara Sinkronisasi Model & Build

### 1. Unduh 20 Model `.tflite` Lokal (Termux / Linux)
```bash
bash scripts/sync_v66_models.sh
```

### 2. Build APK Release via GitHub Actions / Gradle
Push perubahan ke branch `main` untuk memicu workflow `.github/workflows/build-apk.yml`, atau jalankan secara lokal:
```bash
./gradlew assembleRelease
```

---

## Lisensi & Atribusi Sumber Terbuka

Proyek ini berlisensi **GNU General Public License v3.0 (GPL-3.0)** — lihat file [`LICENSE`](LICENSE) untuk detail lengkap.

- **TerasFrame** dikembangkan sebagai proyek independen dengan Package ID terpisah (`com.terasframe.camera`) yang dibangun dan berevolusi di atas fondasi kode sumber terbuka **Zoom Box Camera** (GPL-3.0).
- Model AI lokal yang digunakan mengikuti lisensi open-source masing-masing (Apache-2.0 / MIT / BSD dari LiteRT Community, MediaPipe, Qualcomm AI Hub, dan OpenGVLab).
