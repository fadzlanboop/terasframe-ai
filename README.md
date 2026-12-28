<p align="center">
  <img src="assets/terasframe-logo.png" width="128" alt="TerasFrame AI Camera Logo" />
</p>

<div align="center">

# TerasFrame AI Camera (v8.7.7)

**Kamera AI Android 100% Offline-First dengan Full-Potential Multi-Model AI (U²-Net, DepthAnythingV2, FFNet-40S, Eye-AF + Anti-Blink, Postur & Poster Framing), Transisi Zoom Optik Halus Ala iPhone, dan Paket Restorasi Foto Flagship Lokal.**

![Version 8.7.7](https://img.shields.io/badge/Version-v8.7.7-FFD60A?style=flat-square&logoColor=black)
![Android API 29+](https://img.shields.io/badge/Android-API%2029%2B-3DDC84?style=flat-square&logo=android&logoColor=white)
![Kotlin](https://img.shields.io/badge/Kotlin-Jetpack%20Compose-7F52FF?style=flat-square&logo=kotlin&logoColor=white)
![CameraX + Camera2](https://img.shields.io/badge/Camera-CameraX%20%2B%20Camera2-4285F4?style=flat-square)
![License GPL-3.0](https://img.shields.io/badge/License-GPL--3.0-blue?style=flat-square)

</div>

**TerasFrame** (`com.terasframe.camera`) adalah aplikasi kamera AI Android independen berbasis **Jetpack Compose**, **CameraX**, **Camera2**, **Google LiteRT**, dan **ONNX Runtime** yang memaksimalkan seluruh 22 model lokal + VLM `Gemma-4-E2B` untuk menghasilkan foto estetik natural ala DSLR/iPhone tanpa bergantung pada server cloud.

---

## Fitur Utama (v8.7.7)

### 1. AI Frame Hunter, Postur/Pose, Poster/Mural & Eye-AF + Anti-Blink
- **Auto-Prediksi Pemandangan & Karya Visual (Tanpa Sentuh)**: Saat kamera stabil, model visi lokal (`YOLO11m`, `DepthAnythingV2`, `EfficientNet-Lite2`, `DINOv2`, `M-LSD`, `NIMA Aesthetic/Technical`) otomatis mengenali tugu/candi/arsitektur, danau/laut/gunung/senja, bunga/daun, jembatan, potret perjalanan, hingga **poster, mural, papan nama & karya visual** (otomatis membidik lurus simetris agar teks/bingkai tidak terpotong).
- **Eye-AF Presisi + Anti-Blink (~200 ms) + Arahan Postur (`FacePosePrecisionEngine`)**: Memanfaatkan **478 titik Face Landmarks**, **Face Blendshapes**, dan **33 titik Pose Landmarks** untuk mengunci fokus hardware langsung ke pupil mata, menunda shutter singkat (~0,2 detik) saat subjek tertangkap sedang berkedip, serta memberi arahan postur bahu/ekspresi natural.
- **Otak VLM Multimodal Offline On-Demand (`Gemma-4-E2B`)**: Hanya aktif saat tombol **AI** ditekan agar suhu perangkat tetap dingin. Mengarahkan subjek utama, komposisi, postur/pose orang, simetri poster/mural, lensa/zoom, eksposur hardware (EV), *white balance* (Temp/Tint), filter LUT, serta opsi pindah sudut.
- **Cinematic AI Auto-AF/AE + Anti-Slit-Glare Guard**: Memisahkan titik fokus subjek (*hero AF*) dan pengukuran cahaya (*AE*) langsung di sensor kamera dengan pelindung agar celah jendela sempit di dalam ruangan tidak menggelapkan seluruh ruangan secara keliru.
- **Viewfinder Bersih, Zoom Adaptif Jarak & Ekspansi Tracking 1:1 Lensa**: Bingkai kuning solid `#FFD60A` langsung **membesar 1:1 mengikuti zoom lensa hardware** saat terkunci (tanpa memunculkan kotak kuning baru), kalibrasi zoom jarak jauh otomatis (`2.0×–4.5×`), *crosshair* tengah `(0.5, 0.5)`, serta rotasi penuh 360°.

### 2. Transisi Lensa Halus & Konsistensi Eksposur (`0.5× ↔ 1×`)
- **Animasi Zoom Optik Halus Ala iPhone (`0.5× ↔ 1×`)**: Jalur *logical multi-camera zoom* mulus tanpa *rebind* (`setZoomRatio`) saat didukung HAL perangkat, serta *fallback* animasi *FoV-matched live preview morph* tanpa tepi hitam pada perpindahan sensor fisik, dengan bingkai putih **ZoomBox 2×/3×** tetap tajam.
- **Cross-Lens Exposure Consistency**: Menyamakan kecerahan otomatis saat berpindah antar lensa Ultrawide `0.5×` dan Primary `1×` agar bebas lonjakan terang-gelap.

### 3. Semantic Scene Master & Paket Restorasi Foto Flagship (100% Otomatis di Background)
Berjalan otomatis di latar belakang pasca-jepret dengan gaya **natural & halus ala DSLR/iPhone** (shutter tetap instan, zero efek plastik, `realesrgan_x4plus.tflite` telah dihapus sepenuhnya):
- **Natural Subject Pop-Out (`U²-Net` · 84,1 MB)**: Mengangkat kecerahan mikro subjek utama secara halus dan meredam latar ramai tanpa halo.
- **Natural 3D Depth Bokeh (`DepthAnythingV2` · 26,5 MB)**: Pelembutan latar belakang jauh bertingkat sesuai jarak 3D asli tanpa potongan kasar ala stiker.
- **Smart Zone Grading (`FFNet-40S` · 13,5 MB)**: Mengolah langit, dedaunan, dan garis arsitektur secara terpisah sambil melindungi warna kulit manusia (`Selfie Multiclass`).
- **`NAFNet-SIDD-width32` (59,6 MB · LiteRT FP16)**: *Natural photographic denoising* untuk foto redup, malam, dan zoom.
- **`NAFNet-GoPro-width32` (36,5 MB · LiteRT FP16)**: *Handheld motion-deblur rescue* otomatis saat terdeteksi goyangan tangan halus.
- **`RealPLKSR 4×` (28,3 MB · ONNX Runtime, darktable-org MSSIM-pretrain)**: *Partial Large Kernel CNN super-resolution* untuk zoom digital `≥ 1.35×` dan *crop* AI dengan detail natural tanpa halusinasi GAN.
- **`CPGA-Net` (0,1 MB · LiteRT FP16, fallback `Zero-DCE`)**: Pencerahan foto malam ~2 ms dengan warna akurat serta perlindungan *highlight roll-off*.

### 4. Machine Learning Belajar Mandiri & Warna Film 3D LUT
- **`OnDeviceMlTasteEngine` + Preset Awal Bank Gaya DINOv2 (`dinov2_style_bank_presets.json`)**: Langsung siap pakai sejak jepretan pertama dengan 3 profil gaya terkurasi (**Editorial Natural**, **Hangat Senja**, **Street & Arsitektur** × 10 klaster adegan pro), lalu otomatis beradaptasi lewat sidik visual `DINOv2` asli dari jepretanmu atau impor foto referensi galeri.
- **3D LUT `.cube` Real-Time**: Termasuk `golden_200`, `warm_portrait`, `senja_iphone`, `muted_meadow`, `sunlit_spill`, `moody`, `vivid_cool_400`, `street_mono_400`, `monochrome_400`, `iphone17_neutral_clean`, `iphone17_warm_gold`, `iphone17_rich_contrast`, serta impor `.cube` kustom.
- **Kontrol Pro Lengkap**: **RAW (DNG)**, slider tap-to-meter EV, *white balance*, multi-lensa (`0.5×`, `1×`, Tele), *double exposure*, auto-shutter gestur tangan, dan galeri dalam aplikasi.

---

## ⚠️ Disclaimer & Spesifikasi Perangkat (AI Lokal)

> **Disclaimer Performa:** TerasFrame menjalankan 22 model visi lokal (`.tflite` + `.onnx`) langsung di perangkat tanpa server cloud, ditambah opsional VLM offline (`Gemma-4-E2B`). Kelancaran pratinjau 60 FPS, kecepatan pemrosesan pasca-jepret, dan suhu perangkat bergantung pada kelas **chipset (CPU/GPU/NPU)** serta kapasitas **RAM**. Dilengkapi *Thermal AI Governor* untuk menjaga kestabilan perangkat.

### Spesifikasi Rekomendasi (Perangkat Acuan Utama: Samsung Galaxy A56 5G)
- **OS & Arsitektur**: Android 13–16 (`arm64-v8a`) dengan **Camera2 API (`FULL` / `LEVEL_3`)**, OpenGL ES 3.2 / Vulkan / LiteRT XNNPACK & ONNX Runtime.
- **Chipset**: Setara **Samsung Exynos 1580 (GPU Xclipse 540)**, **Snapdragon 7+ Gen 2 / 8 Gen 1** ke atas, **Dimensity 8200 / 9000** ke atas, atau **Google Tensor G3** ke atas.
- **RAM**: **8 GB – 12 GB** (**12 GB direkomendasikan** untuk menjalankan seluruh 22 model lokal + VLM offline `Gemma-4-E2B` secara mulus).
- **Penyimpanan Kosong**: Minimal **4 GB**.

---

## Cara Build APK Release (GitHub Actions / Gradle)

Workflow `.github/workflows/build-apk.yml` otomatis mengunduh & meng-cache 4 model restorasi flagship (`NAFNet-SIDD-width32`, `NAFNet-GoPro-width32`, `RealPLKSR 4×`, `CPGA-Net`) ke `app/src/main/assets/` saat build APK Release sehingga langsung aktif 100% offline.

Push ke branch `main` untuk memicu build otomatis di GitHub Actions, atau jalankan secara lokal:
```bash
./gradlew :app:assembleRelease --build-cache --parallel --no-daemon
```

---

## Lisensi & Atribusi Sumber Terbuka

Proyek ini berlisensi **GNU General Public License v3.0 (GPL-3.0)** — lihat file [`LICENSE`](LICENSE).
- Dikembangkan sebagai proyek independen (`com.terasframe.camera`) di atas fondasi kode sumber terbuka **Zoom Box Camera** (GPL-3.0).
- Model AI lokal mengikuti lisensi open-source masing-masing (MIT / Apache-2.0 / BSD dari LiteRT Community, darktable-org, MediaPipe, Qualcomm AI Hub, dan Google Gemma).

### v8.7.7 — Progressive 2-Stage Background Rendering & Auto-Stopping Foreground Service
- **Simpan Instan Tahap 1 (< 0,3 detik)**: Foto langsung diputar tegak, di-crop sesuai rasio/zoom, dan langsung tampil di galeri & thumbnail viewfinder tanpa memblokir tombol jepret (bahkan saat jepret beruntun 3–5×).
- **Render AI Bertahap Tahap 2 di Latar Belakang (`PhotoRenderQueueManager`)**: Seluruh pipeline AI berat (*Zero-DCE Night*, *FFNet-40S*, *Cool-Cast Neutralizer*, *AI HDR*, *QuickSRNet Super-Res*, *U²-Net*, *DepthAnythingV2*, *Skin Refine*, *GPU LUT*, dan bingkai Polaroid) berjalan serial di latar belakang, lalu menimpa file & baris MediaStore secara atomik (`PhotoStore.updateOrSaveJpeg`, nol foto ganda).
- **Indikator Render Bertahap di Galeri**: Saat membuka foto yang masih diproses, versi cepatnya langsung tampil disertai bar progres halus (*Menyempurnakan cahaya & warna • 36%* → *Merender kedalaman & subjek • 72%* → selesai), lalu *crossfade* mulus ke versi tajam final begitu selesai.
- **Aman Saat Keluar Aplikasi & Hemat RAM (`PhotoRenderService`)**: Menggunakan Android `shortService` Foreground Service yang otomatis memanggil `stopSelf()` begitu antrean kosong (**0% RAM setelah selesai**), plus antrean persisten di disk (`pending_render_jobs.json`) yang otomatis melanjutkan sisa render bila aplikasi ditutup paksa dari *Recents*.

### v8.7.5 — Perbaikan Null-Safety `heroFocusX`/`heroFocusY` di `VisionAdvisorClient.kt`
- Memperbaiki tipe *nullable* `Float?` pada `heroFocusX`/`heroFocusY` di `mapResultToScreenCoords` agar kompilasi Release APK di GitHub Actions CI bersih 100%, dengan seluruh perbaikan loading foto ke-3, galeri cepat, dan mode lanskap 360° dari v8.7.4 tetap aktif penuh.

### v8.7.4 — Perbaikan Loading Foto ke-3, Galeri Instan & Mode Lanskap 360° (AI, Manual, Pilih)
- **Bebas Macet di Foto ke-3 (Post-Capture & Hardware)**: Mengalihkan `ImageCapture` ke `CAPTURE_MODE_MINIMIZE_LATENCY` (98% JPEG, sensor binned optimal 12–16 MP), menghilangkan eksekusi ganda `FFNet-40S` (kini 1× pass berbagi hasil untuk Cool-Cast Neutralizer & Scene Master), mendaur ulang `DirectByteBuffer` di `SkySceneSegmenter` & `DepthAnythingV2Estimator`, menambahkan *time-budget* termal & *watchdog* 6 detik pada `captureInFlight`, serta melepas tombol shutter segera setelah sensor menangkap gambar tanpa menunggu *post-processing* selesai.
- **Galeri & Thumbnail Viewfinder Super Ringan**: Thumbnail galeri 58dp di viewfinder kini men-decode `180px RGB_565` (menghemat 48–200 MB RAM per jepretan yang sebelumnya memicu GC/stutter di foto ke-3), tampilan layar penuh galeri dibatasi `1920px RGB_565` (`Precision.INEXACT`), `decodeGalleryAspect` di-cache per file, dan filmstrip beralih ke `itemsIndexed` ($O(N)$).
- **Perbaikan Total Mode Lanskap (±90° & 180°) untuk AI, Manual (*Your Frame*) & Pilih (*Pick Subject*)**:
  - **Mode Manual (`analyzeManualBoxHybrid`)**: Sekarang memutar *snapshot* ke posisi tegak (*upright*) dan memetakan kotak yang digambar user ke ruang *upright* sebelum menjalankan YOLO11m, NIMA, Rule-of-Thirds, dan Gemma-4-E2B, lalu memetakan hasilnya kembali ke koordinat layar.
  - **Mode AI & Pilih (`mapResultToScreenCoords` & `reframeToRuleOfThirdsForOrientation`)**: Kini turut memutar titik fokus/metering `heroFocusX`/`heroFocusY` ke koordinat layar dan menghitung pergeseran Rule-of-Thirds dalam ruang *upright* lanskap.
  - **Hitbox & Reset Mode**: Menukar dimensi `width`/`height` pada *hitbox* alignment `primaryCrosshairInsideBox` & `secCrosshairInsideBox` saat lanskap, serta mereset zoom, tracker, dan state AI secara bersih saat beralih ke mode Manual atau Pilih.

