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
