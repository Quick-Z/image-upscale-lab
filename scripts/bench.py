#!/usr/bin/env python3
"""
模型基准测试：速度 + 还原度（PSNR / SSIM）+ 锐度 + 色差。

做法：从高清原图裁一块 512×512 作为 ground truth，缩小 4 倍并压成低质量
JPEG，再让各模型放大 4 倍回 512，和原图逐像素比较。

用法：
    .venv/bin/python scripts/bench.py --source ~/path/to/photo.jpg --crop 340,100
    .venv/bin/python scripts/bench.py --source photo.jpg --models realesrgan-x4,ultrasharp-x4
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import upscale as U  # noqa: E402


def metrics(gt: Image.Image, out: Image.Image) -> dict:
    a = np.asarray(gt.convert("RGB"), dtype=np.float32)
    b = np.asarray(out.convert("RGB").resize(gt.size, Image.LANCZOS), dtype=np.float32)
    psnr = peak_signal_noise_ratio(a, b, data_range=255)
    ssim = structural_similarity(a, b, channel_axis=2, data_range=255)

    def sharp(im):
        g = np.asarray(im.convert("L"), dtype=np.float32)
        lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
        return float(lap.var())

    # 简单色差：RGB 均值偏移
    color = float(np.abs(a.mean(axis=(0, 1)) - b.mean(axis=(0, 1))).mean())
    return {"psnr": round(float(psnr), 2), "ssim": round(float(ssim), 4),
            "sharpness": round(sharp(out), 1), "color_shift": round(color, 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--crop", default="center", help="x,y 左上角；默认取中心")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--factor", type=int, default=4, help="退化倍数，也是模拟的放大倍数")
    ap.add_argument("--models", default="", help="逗号分隔，默认全部")
    ap.add_argument("--precision", default="auto", choices=["auto", "fp32", "fp16"])
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "bench.json")
    ap.add_argument("--save", type=Path, default=ROOT / "results" / "bench")
    args = ap.parse_args()

    args.save.mkdir(parents=True, exist_ok=True)
    im = Image.open(args.source).convert("RGB")
    if args.crop == "center":
        x = (im.width - args.size) // 2
        y = (im.height - args.size) // 3
    else:
        x, y = (int(v) for v in args.crop.split(","))
    gt = im.crop((x, y, x + args.size, y + args.size))

    # 构造退化输入：1/4 双三次 + JPEG q55
    small = gt.resize((args.size // args.factor, args.size // args.factor), Image.BICUBIC)
    tmp = ROOT / "results" / "_degraded.jpg"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    small.save(tmp, "JPEG", quality=55)
    lr = Image.open(tmp).convert("RGB")
    lr.save(args.save / "degraded_input.png") if args.save else None

    keys = args.models.split(",") if args.models else list(U.REGISTRY)
    device = U.pick_device("auto")
    rows = []
    for key in keys:
        spec, desc, model, half = U.load_model(key, device, args.precision)
        t = U.to_tensor(lr, device, half)
        tile = U.AUTO_TILE.get(spec["arch"], 512)
        # 预热一次，避免首个模型的编译开销算进成绩
        U.upscale_tensor(model, t, spec["scale"], tile, 24, desc.size_requirements.multiple_of or 1, quiet=True)
        t0 = time.time()
        out = U.upscale_tensor(model, t, spec["scale"], tile, 24, desc.size_requirements.multiple_of or 1, quiet=True)
        cost = time.time() - t0
        img = U.to_image(out)
        img.save(args.save / f"{key}.png")
        m = metrics(gt, img)
        m.update({"model": key, "arch": spec["arch"], "factor": args.factor, "seconds_512": round(cost, 2),
                  "mpix_per_s": round((args.size * args.size / 1e6) / cost, 3)})
        rows.append(m)
        print(f"{key:<18}{m['psnr']:>7} dB  SSIM {m['ssim']:.4f}  sharp {m['sharpness']:>7}  "
              f"{cost:5.2f}s  ({m['mpix_per_s']} MP/s)")
        del model
        if device.type == "mps":
            torch.mps.empty_cache()

    bil = lr.resize(gt.size, Image.BICUBIC)
    bil.save(args.save / "bicubic.png")
    m = metrics(gt, bil)
    m.update({"model": "bicubic(对照组)", "arch": "-", "seconds_512": 0, "mpix_per_s": 0})
    rows.append(m)
    print(f"{'bicubic':<18}{m['psnr']:>7} dB  SSIM {m['ssim']:.4f}  sharp {m['sharpness']:>7}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), "utf-8")
    print("→", args.out)


if __name__ == "__main__":
    main()
