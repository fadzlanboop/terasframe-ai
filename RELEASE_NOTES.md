## v8.6.4 (2026-12-28)
- **True iPhone-Style Smooth `0.5x ↔ 1x` Optical Zoom Animation (`CameraPreviewView.kt`, `CameraUi.kt`)**:
  - **Path A (Logical Multi-Cam `minZoomRatio <= 0.65f`)**: Smoothly animates native `CameraControl.setZoomRatio(1.0x ↔ 0.5x)` at 60/120fps on the same live camera session with zero `unbindAll()` teardown and zero flash.
  - **Path B (Physical Lens Fallback)**: Uses exact FoV-matched live-preview animation (`fovRatio = primMm / uwMm`, ~`1.72x`) — zooming `1x → 0.5x` smoothly pulls the **live `.5x` camera feed** out from `1.72x → 1.0x` with real full-bleed ultrawide pixels (zero black borders, zero snap), and zooming `0.5x → 1x` smoothly zooms in `1.0x → 1.72x` right into the matching `1x` FoV.
  - Iconic `2x`/`3x` ZoomBox white framelines preserved 100% untouched.

## v8.6.3 (2026-12-28)
- **Fast Zero-Freeze `.5x ↔ 1x` Lens Transition (`PreviewSessionManager.kt`, `CameraUi.kt`)**:
  - Removed the unconditional 80ms first-attempt bind delay (`RETRY_DELAYS_MS = [0, 90, 220]`), cutting physical lens switch latency on Samsung Exynos / Snapdragon while keeping MediaTek retries intact.
  - Replaced static `320ms` frozen cover pause with continuous full-bleed optical pull-back (`1.12x → 1.0x`) on `1x → .5x` and zoom-in (`1.0x → 1.42x`) on `.5x → 1x`, synced directly to new CameraX lens bind completion.
- **Cross-Lens Exposure Consistency (`CameraPreviewView.kt`)**:
  - Measures outgoing frame luminance before switching lenses and applies a smooth damped hardware EV match (`±0.9 EV` cap) after the new lens binds so brightness no longer jumps abruptly between `.5x` and `1x`.
  - Iconic `2x`/`3x` ZoomBox white framelines left 100% intact.

## v8.6.2 (2026-12-28)
- **Smarter Indoor vs. Outdoor Aesthetic Judgment & Anti-Slit-Glare Exposure**:
  - **Anti-Slit-Glare Guard (`CameraPreviewView.kt`)**: Stopped hardware auto-exposure from blindly crushing indoor rooms to pitch black for narrow/small window slits (`brightFrac < 26%`). Outdoor highlight-moody exposure now triggers only when Gemma-4-E2B explicitly judges the outdoor view aesthetic OR the bright outdoor view is genuinely wide and targeted by the hero focus point.
  - **Balanced Frame-Gap Gate (`VisionAdvisorClient.kt`)**: Tightened `hasNaturalFrameGap` (`centerLuma >= 95` & `meanLuma >= 58`, reduced blind score bias) so ordinary narrow window slits never hijack composition away from better indoor subjects.
  - **Aesthetic Indoor-vs-Outdoor Reasoning (`OfflineVlmDirectorEngine.kt`)**: Upgraded Gemma-4-E2B prompt to weigh whether indoor subjects/mood or the outdoor view is genuinely more aesthetic before choosing focus & exposure mood.

## v8.6.1 (2026-12-28)
- **Scenic-Aware Auto-Prediction + On-Demand Gemma-4-E2B (Battery-Smart)**:
  - Steady-camera background auto-prediction now includes full Scenic/Nature/Architecture domain mapping (`resolveScenicDomain`: monuments, temples/carvings, buildings, bridges, flowers, lakes, sea, swamp, mountains) alongside YOLO11m, DepthAnythingV2, EfficientNet-Lite2, DINOv2, M-LSD, and NIMA.
  - **Gemma-4-E2B runs strictly on-demand when AI mode is tapped** — keeping battery & thermals cool during normal shooting while delivering full mature Gemma-directed composition, Hero Spot AF, Hardware Sensor EV, Zoom, LUT, and White Balance on AI press.

## v8.6.0 (2026-12-28)
- **AI Frame Hunter & Full-Control Director (Travel, Nature, Water & Architecture)**:
  - **All-Models + Gemma-4-E2B Mature Single-Pass**: Waits for all local models (YOLO11m, DepthAnythingV2, EfficientNet-Lite2, DINOv2, M-LSD, NIMA) + Gemma-4-E2B to finish together so the single best, mature recommendation appears cleanly with full composition & foreground-background layering.
  - **Rich Scenic & Architectural Recognition**: Recognizes monuments/tugu, temples/carvings/ornaments, buildings, bridges, flowers/leaves, lakes, sea/coastline, swamps, mountains, sky/sunset, and travel portraits.
  - **Full Autonomous Camera Control**: Automatically controls Hero Spot AF (focusing on the main hero behind foreground leaves/frames), Hardware Sensor EV (`HIGHLIGHT_MOODY` / `BRIGHT_CLEAN` / `SHADOW_LIFT` / `ADAPTIVE`), Zoom/Lens, Filter LUT, and White Balance Temperature/Tint (restored cleanly when AI is closed).

## v8.5.13 (2026-12-28)
- **Zero-Tap Cinematic AI Auto-AF/AE & Hardware Exposure**: When AI locks onto a frame or when `Perbesar` is pressed, TerasFrame automatically analyzes the zoomed frame's highlight/shadow balance, fires tight hardware Spot AF/AE/AWB onto the AI target, and adjusts real hardware sensor EV (`setExposureCompensationIndex`) — turning indoor-to-outdoor window shots into rich, cinematic frame-within-a-frame compositions automatically without manual tapping, while brightening indoor/shadow subjects when targeted.
- **Manual Override Priority**: Any manual tap-to-focus or EV slider drag immediately takes over and stays locked until AI is dismissed or reset.
- **Zero Double-EV Stacking**: Removed redundant software GL exposure override on AI lock so hardware sensor EV drives true highlight recovery cleanly.

## v8.5.12 — Jepretan Anti-Buram Saat Langsung Gerak + Kunci Tombol Jepret Selama Galeri Loading

- **Foto Tetap Jernih Meski Langsung Menggerakkan HP Setelah Kedip (`PreviewSessionManager.kt`, `CameraUi.kt`):**
  - Mengubah mode tangkap sensor ke `CAPTURE_MODE_MINIMIZE_LATENCY` (tetap JPEG 100% + OIS penuh) dan menonaktifkan *multi-frame burst* lambat setelah tombol ditekan, sehingga sensor menangkap gambar seketika (~60ms) tanpa jeda panjang.
  - **Kedipan & Bunyi Shutter Jujur:** Layar sekarang baru berkedip dan berbunyi *cekrek* **tepat setelah sensor selesai menangkap gambar tajam** (bukan sebelumnya). Jadi begitu layar berkedip, kamu langsung bebas menggerakkan HP ke angle lain dan hasil foto dijamin tetap jernih!
- **Kunci Tombol Jepret Sampai Loading Galeri Selesai (`CameraUi.kt`):**
  - Tombol jepret (layar, tombol volume, dan auto-shutter) otomatis dikunci & sedikit meredup selama indikator kuning di galeri masih berputar, dan langsung aktif lagi begitu foto selesai tersimpan ke galeri.

## v8.5.11 — Perbaikan Tracking 3D Anti-Geser (Ultrawide & 1x) + Transisi Lensa Ultrawide Anti-Blink

- **Tracking Kotak Kuning Lebih Nempel & Anti-Geser (`CameraUi.kt`, `AiOverlay.kt`):**
  - Kalibrasi sudut lebar HFOV per lensa fisik pada `subjectTracker` (**96° untuk `.5x` Ultrawide**, **62° untuk `1x` Primary**, **24° untuk Tele**) sehingga tracking tidak lagi meleset saat menggeser HP di lensa `.5x`.
  - Menaikkan ambang kepercayaan visual tracker (`>= 0.80f`) dan mengunci koreksi visual hanya saat HP tidak sedang diputar cepat (`<= 8°/detik`) agar proyeksi 3D Gyro tetap kokoh menempel di objek.
- **Transisi Lensa Ultrawide (`.5x`) → `1x` Zoom Mulus Tanpa Blink (`CameraUi.kt`):**
  - Menyesuaikan durasi animasi zoom-morph & tahan cover (~480–520ms sebelum crossfade 220ms) agar sepenuhnya menutupi jeda rebind sensor fisik CameraX di Galaxy A56—bebas kedip/blink dan tetap 100% penuh layar.

## v8.5.10 — Perbaikan Glitch Layar Ganda & Bar Hitam Saat Ganti Lensa 0.5x ↔ 1x

- **Hapus Efek Kotak Melayang Saat Pindah ke 0.5x (`CameraUi.kt`):** Memperbaiki animasi `lensMorphScale` yang sebelumnya menyusutkan snapshot `1x` ke `0.72f` (72%) di tengah layar saat pindah ke `.5x`. Sekarang transisi ganti lensa memakai *full-bleed crossfade* halus (tidak pernah menyusut di bawah 100% layar).
- **Kunci Rasio Preview 4:3 di Semua Lensa (`PreviewSessionManager.kt`):** Menambahkan `AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY` pada `Preview.Builder()` agar lensa Ultrawide `.5x` selalu penuh memenuhi viewfinder `3:4` tanpa bar hitam atas/bawah.

## v8.5.8 — Gemma-4-E2B Sutradara Penuh + Sinergi Maksimal Seluruh Model Lokal

- **Gemma-4-E2B Sutradara Fotografi Penuh (`OfflineVlmDirectorEngine.kt`, `VisionAdvisorClient.kt`, `CameraUi.kt`):**
  - Gemma-4-E2B (2,48 GB) tidak lagi hanya menulis teks arahan! Kini Gemma langsung menganalisis foto secara visual untuk memutuskan **Aturan Komposisi & Posisi Angle** (Sepertiga Kiri/Kanan, Tengah Dominan, Langit 2/3, Garis Mata 1/3, Diagonal), **Tingkat Zoom**, **Koreksi Pencahayaan (EV)**, **Filter Warna `.cube` LUT**, sekaligus **Teks Arahan Fotografer** di Mode AI, Mode Manual, dan Tahap-2 latar belakang (langsung mengaktifkan filter warna pilihan Gemma secara live!).
- **Sinergi Penuh Seluruh Model Lokal pada Auto-Prediksi (`VisionAdvisorClient.kt`):**
  - Saat HP diam, auto-prediksi di belakang layar sekarang mengoptimalkan sinergi **YOLO11m + DepthAnythingV2 + EfficientNet/DINOv2/M-LSD + NIMA Aesthetic (8 kandidat) + ML Taste Engine** secara lokal dan aman tanpa bikin UI macet.

## v8.5.7 — Kalibrasi Batas Waktu 5–7 Detik Agar Semua Model Lokal + Gemma-4-E2B Benar-Benar Terpakai Penuh

- **Batas Tunggu Gemma-4-E2B 6,5 Detik (`VisionAdvisorClient.kt`):** Menaikkan batas waktu Gemma-4-E2B (2,48 GB) menjadi **6,5 detik** di Mode AI, Mode Manual, dan Tahap-2 latar belakang supaya model yang sudah diunduh selalu sempat menyelesaikan arahan fotografernya tanpa gugur prematur.
- **Model Sekunder Lokal 2,2 Detik & NIMA 8-Kandidat 1,2 Detik (`VisionAdvisorClient.kt`, `FramedCandidateCropEngine.kt`):** Memberi ruang cukup bagi DepthAnythingV2, EfficientNet, DINOv2, M-LSD, dan NIMA Aesthetic (8 variasi komposisi) agar bekerja maksimal, tetap jauh lebih cepat dari 24 detik (target **5–7 detik** saat scan segar, dan **<0,3 detik** instan saat HP diam lalu diperkaya Gemma di latar belakang).

## v8.5.6 — Arsitektur 2-Tahap: Kotak Instan (<0,2s) + Gemma-4-E2B Otomatis Aktif di Latar Belakang

- **Gemma-4-E2B 2-Tahap Tanpa Menunggu (`VisionAdvisorClient.kt`, `CameraUi.kt`):**
  - **Tahap 1 (Instan ~0,1–0,3s):** Begitu kamu menekan tombol **✨ (Mode AI)** saat HP diam, kotak kuning hasil auto-prediksi lokal langsung muncul seketika tanpa menunggu.
  - **Tahap 2 (Senyap sambil kamu mengarahkan `+`):** Jika model lokal **Gemma-4-E2B (2,48 GB)** terpasang, Gemma otomatis berjalan di latar belakang untuk menyempurnakan arahan fotografer di kartu atas **tanpa menggeser kotak kuning** dan **tanpa bikin HP panas saat idle**.
- Mencakup penuh v8.5.4–v8.5.5: base utama 100% AI Offline lokal, sakelar Cloud AI opsional di Pengaturan (default MATI), Auto-Prediksi saat kamera diam + filter anti-blur tangan gemetar, dan NIMA 5 kandidat super cepat.

## v8.5.5 — Filter Anti-Motion-Blur pada Auto-Prediksi Tangan Gemetar

- **Anti-Motion-Blur Sharpness Gate (`CameraUi.kt`):** Auto-prediksi di belakang layar kini mengecek ketajaman frame (`measureSharpnessScore >= 0.0012f`) sebelum menebak komposisi. Jika tangan sedang gemetar atau goyang mendadak sehingga gambar blur, frame dilewati otomatis dan hanya frame tajam yang disimpan ke cache instan.
- Mencakup seluruh peningkatan v8.5.4: Base utama 100% AI Offline lokal, Cloud AI / REST API opsional di Pengaturan (default MATI), Auto-Prediksi saat kamera diam, dan pemangkasan antrean NIMA/Stage 1.

## v8.5.4 — 100% Offline-First Local AI + Auto-Prediksi Saat Kamera Diam (24s -> Instan ~0,2–2,5s)

- **Base Utama 100% AI Offline Lokal (`ProCameraPrefs.kt`, `VisionAdvisorClient.kt`, `SettingsScreen.kt`):**
  - Mode AI utama sekarang berjalan **100% offline lokal di HP** tanpa menunggu upload gambar atau API REST online (memangkas hambatan jaringan 6–12 detik menjadi **0 detik**).
  - **Cloud AI / REST API** dipindahkan ke **Pengaturan → "Bantuan Cloud AI (API Online — Opsional)"** dengan kondisi default **MATI (OFF)**, dan tetap diisolasi non-blocking maks 2,4 detik bila diaktifkan.
- **Auto-Prediksi Senyap Saat Kamera Tidak Digerakkan (`CameraUi.kt`, `VisionAdvisorClient.kt`):**
  - Saat kamu sudah berhenti menggerakkan HP dan mengarah ke adegan, AI lokal otomatis aktif di belakang layar untuk memprediksi objek, komposisi, zoom, dan filter secara senyap.
  - Begitu tombol **✨ (Mode AI)** atau **Mode Manual** ditekan, hasil prediksi yang sudah matang langsung tampil nyaris seketika (~0,1–0,5 detik).
- **Optimasi Kecepatan Lokal (`FramedCandidateCropEngine.kt`, `VisionAdvisorClient.kt`):**
  - Penilaian NIMA dipangkas dari 14× berurutan menjadi maks 5 kandidat komposisi terbaik dengan batas waktu 600ms, model sekunder Stage 1 dibatasi non-blocking 750ms, dan batas tunggu Gemma-4-E2B diturunkan menjadi 1,8 detik.

## v8.5.3 — AI Bebas Memilih Angle & Komposisi Terbaik Saat Pilih Manual
- **Mode Tarik Kotak / Pilih Manual Kini Cerdas Otonom (`VisionAdvisorClient.kt`, `CameraUi.kt`)**: Kotak pilihan user kini berfungsi sebagai penanda subjek utama saja — AI bebas menjalankan **YOLO11m + Geometri + NIMA Aesthetic (`FramedCandidateCropEngine`) + `Gemma-4-E2B`** untuk memilih sendiri aturan komposisi terbaik (Rule of Thirds, Golden Ratio, Diagonal, Center, Tight Detail, atau Scenic Context), jarak zoom paling pas, filter warna, dan arahan posisi kamera terbaik (tidak lagi kaku memaksa `Pusat Dominan` mengikuti kotak mentah).

## v8.5.2 — UI Viewfinder Ultra-Clean Ala Framed & GudoCam (Zero Warna-Warni AI)
- **Hapus Total Bingkai Pelangi & Garis Pinggir Warna-Warni (`AiOverlay.kt`)**:
  - Menghapus efek gradasi pelangi `LockGlowBrush` di pinggir viewfinder — diganti bingkai kuning solid (`#FFD60A`) yang membesar bersih saat zoom lalu menghilang total begitu bidikan terkunci.
  - Menghapus garis vertikal merah-pink Clutter Radar di tepi kiri/kanan/atas/bawah viewfinder (cukup tampilkan pil teks peringatan yang rapi).
  - Menghapus halo kabur di sekitar kotak kuning (jadi garis tegas tipis 2,6dp ala Framed) dan mengganti border gradasi biru-ungu kartu atas dengan border kaca minimalis putih tipis.
- Mencakup penuh seluruh peningkatan v8.5.0–v8.5.1 (analisis AI cepat 2,5–5,5 dtk, Auto-Tutup Bersih 0 MB RAM, dan zero zoom dini di mode pilih objek manual & tarik kotak).

## v8.5.1 — Tahan Zoom Kotak Putih Sampai Diarahkan di Mode Pilih Objek & Tarik Kotak
- **Zero Premature Zoom di Pilih Objek Manual & Tarik Kotak (`CameraUi.kt`)**: Kotak putih ZoomBox kini tidak lagi langsung mengecil/zoom sesaat setelah pilih objek manual atau tarik kotak sendiri — tetap lebar 1x dulu selama tahap `ALIGN_CAMERA`, dan baru otomatis zoom begitu tanda `+` diarahkan masuk ke kotak kuning hingga mengunci hijau (`LOCKED`).
- Mencakup penuh seluruh perbaikan v8.5.0 (percepatan analisis AI 20 dtk → ~2,5–5,5 dtk non-blocking + Auto-Tutup Bersih saat keluar aplikasi).

## v8.5.0 — Percepatan Analisis AI (20 dtk → 3–5 dtk) & Auto-Tutup Bersih (Bebas RAM)
- **Non-Blocking Detached VLM Executor & Hard Cap 4,2 Detik (`VisionAdvisorClient.kt`)**: Panggilan JNI `Gemma-4-E2B` kini berjalan di thread terpisah dengan `CompletableDeferred` sehingga `withTimeoutOrNull(4_200L)` benar-benar memutus tunggu tepat di 4,2 detik (tidak pernah tersangkut 10–20 detik saat cold-load).
- **Skip Cloud AI Saat VLM Offline Sudah Menjawab (`VisionAdvisorClient.kt`)**: Menghemat 4–6 detik ekstra di setiap scan ketika `Gemma-4-E2B` lokal sudah memberi arahan; fallback Cloud AI dibatasi ketat 1,6 detik.
- **Auto-Tutup Bersih Saat Keluar (`MainActivity.kt`, `ProCameraPrefs.kt`, `SettingsScreen.kt`)**: Aktif bawaan (bisa diubah di Pengaturan). 1,8 detik setelah keluar dari aplikasi, RAM AI langsung dibersihkan dan proses dihentikan penuh (`finishAndRemoveTask` + `killProcess`) agar 0 MB RAM & HP tetap adem — tetap aman saat membuka pemilih foto/LUT atau saat mengunduh model VLM.

## v8.4.9 — 36 Pose Pro, Impor Referensi DINOv2 & 5 Sentuhan Kamera Pro (Framed/GudoCam 98%)
- **36 Template Pose Fotografer Pro (`AiPoseGuideOverlay.kt`)**: Diperluas dari 16 menjadi 36 siluet pose vektor across 5 kategori (`STAND`, `SIT`, `SELFIE`, `DUO`, `EDITORIAL`).
- **Impor Foto Referensi DINOv2 (`OnDeviceMlTasteEngine.kt`, `SettingsScreen.kt`)**: Impor 1–20 foto estetik favorit (Pinterest/IG/galeri) langsung ke memori vektor `DINOv2` lokal untuk Visual RAG.
- **Kunci Fokus & Eksposur Otomatis ke Kotak AI (`CameraPreviewView.kt`, `CameraUi.kt`)**: Koordinat titik tengah subjek AI langsung menembakkan `FocusMeteringAction` (AF + AE + AWB) otomatis saat bingkai mengunci (tetap menghormati tap-lock manual).
- **Shutter Pintar + Haptic Fisik `EFFECT_TICK` (`ProCameraPrefs.kt`, `CameraUi.kt`, `AndroidManifest.xml`)**: Getaran halus ala iOS (`VibrationEffect.EFFECT_TICK`) saat bingkai berubah hijau (`LOCKED`) + kunci syarat giroskop sejajar `≤ 1,5°` dan *Peak Moment* (mata terbuka/stabil) di Auto-Shutter.
- **Framelines Gelap 28% di Luar Kotak + Simpan 2 Versi Opsional (`AiOverlay.kt`, `CameraViewModel.kt`, `SettingsScreen.kt`)**: Area luar bingkai AI digelapkan lembut 28% agar komposisi langsung terbaca di semua orientasi 360°, plus toggle **"Simpan 2 Versi (1x Penuh + Crop AI)"** yang otomatis menyimpan foto 1x penuh sekaligus potongan bingkai AI yang diperhalus `NAFNet`.
- **Filmic Highlight Roll-Off Bawaan Sebelum 3D LUT (`RetroRenderParams.kt`)**: Semua 19 filter `.cube` otomatis memakai *highlight roll-off* lembut (`0.28`) sebelum LUT (live OpenGL + jepretan final) agar langit & lampu tidak pecah putih polos, sementara mode `Standard` tetap *pass-through* ringan.
- **Context-Aware Telemetry Injection untuk `Gemma-4-E2B` (`VisionAdvisorClient.kt`)**: Hasil cepat YOLO + Depth + Giroskop + Cahaya (~150–250ms) langsung disuapkan sebagai `telemetryHint` ke `Gemma-4-E2B` sehingga saran komposisinya jauh lebih presisi dan berbasis data sensor nyata.

**TerasFrame v8.4.7** — Bank 36 Pose Fotografer Pro + Impor Foto Referensi `DINOv2` (Visual RAG) + `Gemma-4-E2B`:

- **Bank 36 Template Pose Pro (`AiPoseGuideOverlay`)**: Diperluas dari 16 menjadi **36 siluet pose fotografer pro** dalam 5 kategori (`Berdiri`, `Duduk`, `Selfie`, `Berdua`, `Editorial`) — termasuk *Tampak Belakang*, *Jaket Bahu*, *Zebra Cross*, *Bingkai Pintu*, *Siluet Senja*, *Sandar Balkon*, *Mirror OOTD*, *Golden Sun-Kissed*, *Low-Angle Hero*, dan *Frame Minimalis*.
- **Impor Foto Referensi `DINOv2` di Pengaturan**: Pilih 1–20 foto estetik favoritmu (Pinterest/IG/galeri) di **Pengaturan → Otak AI Belajar Mandiri → Impor Foto Referensi** agar `DINOv2` langsung mengekstrak sidik visual, mood warna, & selera framing-mu 100% offline sejak hari pertama.
- **Upgrade `Gemma-4-E2B` (2,48 GB) + Pre-Load & Hemat RAM Galaxy A56**: Seluruh optimasi GPU Xclipse 540, KV-cache 256 token, bebas RAM otomatis saat background (`ON_STOP`), penghapusan `Real-ESRGAN` lama, perbaikan tracking `520 ms`, auto-zoom objek jauh hingga `5.0x`, custom zoom 1 jari, NAFNet 1x low-light, dan level giroskop `±1,5°` tetap aktif penuh.
