#!/usr/bin/env bash
# 下载 models.json 里登记的全部权重。默认走 hf-mirror（本机直连 HF 会超时）。
# 克隆时未拉 LFS 的话，models/ 里是 133 字节的指针文件；脚本会识别并重新下载。
#   bash scripts/download_models.sh
#   HF_ENDPOINT=https://huggingface.co bash scripts/download_models.sh
set -euo pipefail

cd "$(dirname "$0")/.."
HF="${HF_ENDPOINT:-https://hf-mirror.com}"
mkdir -p models

fetch() {
  local out="models/$1" url="$HF/$2"
  if [[ -s "$out" ]]; then
    if head -c 200 "$out" | grep -q "git-lfs.github.com/spec"; then
      echo "替换 LFS 指针 $1"
      rm -f "$out"
    else
      echo "跳过 $1"
      return
    fi
  fi
  echo "下载 $1"
  curl -L --retry 4 --retry-all-errors --fail -C - -o "$out" "$url"
  echo "  $(du -h "$out" | cut -f1)"
}

fetch RealESRGAN_x4plus.pth            "ai-forever/Real-ESRGAN/resolve/main/RealESRGAN_x4.pth"
fetch RealESRGAN_x2plus.pth            "ai-forever/Real-ESRGAN/resolve/main/RealESRGAN_x2.pth"
fetch 4x-UltraSharp.safetensors        "Kim2091/UltraSharp/resolve/main/4x-UltraSharp.safetensors"
fetch 4x-UltraMix_Restore.pth          "Kim2091/UltraSharp/resolve/main/Interpolations/4x-UltraMix_Restore.pth"
fetch 4x_NMKD-Siax_200k.pth            "uwg/upscaler/resolve/main/ESRGAN/4x_NMKD-Siax_200k.pth"
fetch 4x_foolhardy_Remacri.pth         "uwg/upscaler/resolve/main/ESRGAN/4x_foolhardy_Remacri.pth"
fetch 4xNomos8kDAT.pth                 "uwg/upscaler/resolve/main/ESRGAN/4xNomos8kDAT.pth"
fetch 1x-ITF-SkinDiffDetail-Lite.pth   "uwg/upscaler/resolve/main/ESRGAN/1x-ITF-SkinDiffDetail-Lite-v1.pth"
fetch 1xDeNoise_realplksr_otf.pth      "uwg/upscaler/resolve/main/ESRGAN/1xDeNoise_realplksr_otf.pth"
fetch SwinIR-L-x4-GAN.pth              "uwg/upscaler/resolve/main/SwinIR/003_realSR_BSRGAN_DFOWMFC_s64w8_SwinIR-L_x4_GAN-with-dict-keys-params-and-params_ema.pth"

echo
echo "完成。用 .venv/bin/python upscale.py --list-models 查看可用模型。"
