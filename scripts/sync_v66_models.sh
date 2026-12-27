#!/data/data/com.termux/files/usr/bin/bash
set -euo pipefail

ASSETS="app/src/main/assets"
TMP="${TMPDIR:-$HOME/.cache}/terasframe_v66_models"
mkdir -p "$ASSETS" "$TMP"

echo "=== [1/3] Menghapus 3 model lama yang sudah diganti versi flagship ==="
rm -f "$ASSETS/u2netp.tflite" "$ASSETS/quicksrnetlarge.tflite" "$ASSETS/efficientnet_lite2_int8.tflite"

dl() {
  local url="$1"
  local dest="$2"
  echo "--> Mengunduh $(basename "$dest") ..."
  curl -fL --retry 3 --retry-delay 2 -C - "$url" -o "$dest"
}

echo "=== [2/3] Mengunduh model AI flagship v6.5.0 + v6.6.0 langsung dari Hugging Face ==="
# 1. U2-Net Full FP16 (84.14 MB)
dl "https://huggingface.co/litert-community/U-2-Net/resolve/main/u2net_fp16.tflite" "$ASSETS/u2net_fp16.tflite"

# 2. Real-ESRGAN-x4plus (63.93 MB)
dl "https://huggingface.co/qualcomm/Real-ESRGAN-x4plus/resolve/83a62b3ff0a164a3b0db52a395f4f849c20030db/Real-ESRGAN-x4plus.tflite" "$ASSETS/realesrgan_x4plus.tflite"

# 3. EfficientNet-Lite2 FP32 (23.20 MB)
dl "https://huggingface.co/litert-community/MediaPipe-ImageClassifier-EfficientNet-Lite2/resolve/main/efficientnet_lite2_float32.tflite" "$ASSETS/efficientnet_lite2_float32.tflite"

# 4. PoseLandmarker Heavy FP16 (26.42 MB)
dl "https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Heavy/resolve/main/pose_landmarker_heavy.task" "$TMP/pose_landmarker_heavy.task"
unzip -o -j "$TMP/pose_landmarker_heavy.task" "pose_landmarks_detector.tflite" -d "$ASSETS"

# 5. DINOv2 ViT-S/14 FP16 (42.81 MB)
dl "https://huggingface.co/litert-community/DINOv2-ViT-S14-LiteRT/resolve/main/dinov2_s_fp16.tflite" "$ASSETS/dinov2_s_fp16.tflite"

# 6. FFNet-40S w8a8 Cityscapes Sky & Scene Segmentation (13.53 MB)
dl "https://huggingface.co/qualcomm/FFNet-40S/resolve/a3196244e51c210180f784a8b231f94a268b6262/FFNet-40S_w8a8.tflite" "$ASSETS/ffnet40s_w8a8.tflite"

# 7. Face Blendshapes 52 ARKit Expressions (0.91 MB)
dl "https://huggingface.co/litert-community/MediaPipe-FaceLandmarker/resolve/main/face_landmarker.task" "$TMP/face_landmarker.task"
unzip -o -j "$TMP/face_landmarker.task" "face_blendshapes.tflite" -d "$ASSETS"

# 8. MediaPipe GestureRecognizer (4 sub-model Palm & Peace Auto-Shutter, ~8 MB)
dl "https://huggingface.co/litert-community/MediaPipe-GestureRecognizer/resolve/main/gesture_recognizer.task" "$TMP/gesture_recognizer.task"
unzip -o -j "$TMP/gesture_recognizer.task" "hand_landmarker.task" "hand_gesture_recognizer.task" -d "$TMP"
unzip -o -j "$TMP/hand_landmarker.task" "hand_detector.tflite" "hand_landmarks_detector.tflite" -d "$ASSETS"
unzip -o -j "$TMP/hand_gesture_recognizer.task" "gesture_embedder.tflite" "canned_gesture_classifier.tflite" -d "$ASSETS"

# 9. NAFNet-SIDD-width32 FP16 Natural Denoise & Detail Restoration (62.5 MB, v8.0.0)
dl "https://huggingface.co/litert-community/NAFNet-SIDD-width32-LiteRT/resolve/main/nafnet_sidd_width32_fp16.tflite" "$ASSETS/nafnet_sidd_width32_fp16.tflite"

rm -rf "$TMP"

echo "=== [3/3] Verifikasi 20 model .tflite di $ASSETS ==="
COUNT=$(ls -1 "$ASSETS"/*.tflite 2>/dev/null | wc -l)
echo "Total file .tflite ditemukan: $COUNT"
ls -lh "$ASSETS"/*.tflite
if [ "$COUNT" -lt 20 ]; then
  echo "PERINGATAN: Jumlah model kurang dari 20 ($COUNT). Cek koneksi internet lalu jalankan ulang."
  exit 1
fi
echo "SUKSES: Semua 20 model AI flagship v8.0.0 (termasuk NAFNet Natural Denoise) lengkap!"
