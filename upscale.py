#!/usr/bin/env python3
"""
本地图片高清修复 / 超分辨率 CLI（Apple Silicon · MPS）

用法：
    .venv/bin/python upscale.py 输入图片 -m ultrasharp-x4
    .venv/bin/python upscale.py 输入目录 -o 输出目录 -m realesrgan-x4
    .venv/bin/python upscale.py --list-models

模型放在 models/，清单见 models.json。支持 ESRGAN / DAT / SwinIR 等
spandrel 能识别的权重，直接丢进 models/ 再登记即可。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from spandrel import ModelLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
REGISTRY = json.loads((ROOT / "models.json").read_text("utf-8"))["models"]
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".avif"}

# 不同架构的自动切片大小（输入像素）。Transformer 类注意力显存占用大，切小一点。
AUTO_TILE = {"ESRGAN": 512, "DAT": 256, "SwinIR": 384, "GFPGAN": 512}


def list_models() -> None:
    print(f"{'key':<18} {'scale':<5} {'arch':<8} title")
    for key, spec in REGISTRY.items():
        print(f"{key:<18} {spec['scale']}x{'':<4} {spec['arch']:<8} {spec['title']}  —  {spec['best_for']}")
    known = {spec["file"] for spec in REGISTRY.values()}
    extra = [p for p in MODELS_DIR.glob("*") if p.suffix.lower() in {".pth", ".safetensors", ".pt"} and p.name not in known]
    if extra:
        print("\nmodels/ 里还有未登记的权重，可直接用路径当模型名：")
        for p in extra:
            print("  ", p)


def pick_device(name: str) -> torch.device:
    if name == "auto":
        name = "mps" if torch.backends.mps.is_available() else "cpu"
    if name == "mps" and not torch.backends.mps.is_available():
        print("!! MPS 不可用，回退到 CPU", file=sys.stderr)
        name = "cpu"
    return torch.device(name)


def resolve_precision(precision: str, arch: str, device: torch.device) -> bool:
    """返回是否用 fp16。ESRGAN 在 MPS 上 fp16 与 fp32 差异 ≤3/255，速度约快 1.7 倍；
    DAT/SwinIR 的注意力在 fp16 下会溢出，必须 fp32。"""
    if precision == "fp16":
        use = True
    elif precision == "fp32":
        use = False
    else:
        use = arch == "ESRGAN"
    if use and device.type == "cpu":
        print("!! CPU 上不使用 fp16，已自动改为 fp32", file=sys.stderr)
        use = False
    return use


def load_model(ref: str, device: torch.device, precision: str = "auto"):
    """ref 可以是 models.json 里的 key，也可以直接是 .pth/.safetensors 路径。"""
    if ref in REGISTRY:
        spec = dict(REGISTRY[ref])
        path = MODELS_DIR / spec["file"]
    else:
        path = Path(ref).expanduser()
        if not path.exists():
            raise SystemExit(f"未知模型 {ref}，可用：{', '.join(REGISTRY)}；也可以直接传权重路径")
        spec = {"file": str(path), "title": path.name, "best_for": "自定义模型"}
    if not path.exists():
        raise SystemExit(f"缺少权重文件：{path}\n请先下载模型，或运行 scripts/download_models.sh")
    desc = ModelLoader().load_from_file(str(path))
    spec.setdefault("arch", desc.architecture.name)
    spec["scale"] = int(spec.get("scale") or desc.scale or 1)
    model = desc.model.eval().to(device)
    half = resolve_precision(precision, spec["arch"], device)
    if half:
        model = model.half()
    return spec, desc, model, half


def open_image(path: Path) -> tuple[Image.Image, Image.Image | None, bytes | None, str]:
    """返回 RGB 图、alpha 通道、ICC profile、原始 EXIF 方向说明。"""
    im = Image.open(path)
    icc = im.info.get("icc_profile")
    im = ImageOps.exif_transpose(im)

    alpha = None
    if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        alpha = im.getchannel("A")
        im = im.convert("RGB")
    elif im.mode in ("I;16", "I;16B", "I;16L", "I"):
        arr = np.asarray(im, dtype=np.float32)
        arr = arr / max(arr.max(), 1.0) * 255.0
        im = Image.fromarray(arr.clip(0, 255).astype(np.uint8))
        if im.mode != "RGB":
            im = im.convert("RGB")
    elif im.mode != "RGB":
        im = im.convert("RGB")

    return im, alpha, icc, im.mode


def to_tensor(im: Image.Image, device: torch.device, half: bool) -> torch.Tensor:
    arr = np.asarray(im, dtype=np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()
    t = t.to(device)
    return t.half() if half else t


def to_image(t: torch.Tensor) -> Image.Image:
    t = t.detach().float().clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray((t * 255.0 + 0.5).astype(np.uint8))


@torch.no_grad()
def run_padded(model, t: torch.Tensor, multiple: int, scale: int) -> torch.Tensor:
    """把输入 pad 到架构要求的倍数，推理后裁回精确的 scale 倍尺寸。"""
    h, w = t.shape[-2:]
    ph, pw = (-h) % multiple if multiple > 1 else 0, (-w) % multiple if multiple > 1 else 0
    if ph or pw:
        t = F.pad(t, (0, pw, 0, ph), mode="replicate")
    out = model(t)
    return out[..., : h * scale, : w * scale]


def _tta_forward(model, t: torch.Tensor, multiple: int, scale: int) -> torch.Tensor:
    """8 向 dihedral TTA，质量略升，耗时 ×8。"""
    acc = None
    for k in range(4):
        for flip in (False, True):
            y = torch.rot90(t, k, dims=(-2, -1))
            if flip:
                y = torch.flip(y, dims=(-1,))
            o = run_padded(model, y, multiple, scale)
            if flip:
                o = torch.flip(o, dims=(-1,))
            o = torch.rot90(o, -k, dims=(-2, -1))
            acc = o if acc is None else acc + o
    return acc / 8


@torch.no_grad()
def upscale_tensor(model, t: torch.Tensor, scale: int, tile: int, overlap: int, multiple: int,
                   quiet: bool = False, tta: bool = False, low_memory: bool = False) -> torch.Tensor:
    _, _, h, w = t.shape
    fwd = (lambda x: _tta_forward(model, x, multiple, scale)) if tta else (lambda x: run_padded(model, x, multiple, scale))
    if tile <= 0 or (h <= tile and w <= tile):
        return fwd(t)

    ctx = overlap
    out = None
    ys = list(range(0, h, tile))
    xs = list(range(0, w, tile))
    bar = tqdm(total=len(ys) * len(xs), unit="tile", disable=quiet, leave=False)

    for y in ys:
        for x in xs:
            th, tw = min(tile, h - y), min(tile, w - x)
            y0, x0 = max(0, y - ctx), max(0, x - ctx)
            y1, x1 = min(h, y + th + ctx), min(w, x + tw + ctx)
            o = fwd(t[..., y0:y1, x0:x1])
            top, left = y - y0, x - x0
            o = o[..., top * scale : (top + th) * scale, left * scale : (left + tw) * scale]
            if out is None:
                out = torch.empty((1, o.shape[1], h * scale, w * scale), dtype=o.dtype, device=o.device)
            out[..., y * scale : (y + th) * scale, x * scale : (x + tw) * scale] = o
            del o
            if low_memory and t.device.type == "mps":
                torch.mps.empty_cache()
            bar.update(1)
    bar.close()
    return out


def suffix_for(spec: dict, args) -> str:
    if args.suffix is not None:
        return args.suffix
    return f"_{args.model}_x{spec['scale']}"


def enhance_image(im: Image.Image, spec, desc, model, device, half: bool,
                  tile: int = -1, overlap: int = 24, tta: bool = False,
                  blend: float = 1.0, pre=None, low_memory: bool = False) -> Image.Image:
    """纯图像处理：输入 RGB 图，返回放大/修复后的 RGB 图。CLI 和 web 共用。"""
    t = to_tensor(im, device, half)
    multiple = desc.size_requirements.multiple_of or 1

    if pre is not None:
        pre_spec, pre_desc, pre_model, pre_half = pre
        t_pre = t.to(torch.float16 if pre_half else torch.float32)
        t = upscale_tensor(pre_model, t_pre, 1, max(AUTO_TILE.get(pre_spec["arch"], 512), 512),
                           overlap, pre_desc.size_requirements.multiple_of or 1, quiet=True)
        t = t.to(torch.float16 if half else torch.float32)

    t_tile = tile if tile >= 0 else AUTO_TILE.get(spec["arch"], 512)
    out = upscale_tensor(model, t, spec["scale"], t_tile, overlap, multiple,
                         quiet=True, tta=tta, low_memory=low_memory)
    res = to_image(out)
    del out, t
    if device.type == "mps":
        torch.mps.empty_cache()

    # 和双三次放大的结果混合，保留一部分原始纹理，减轻“塑料感”
    if blend < 1.0:
        base = im.resize(res.size, Image.LANCZOS)
        res = Image.blend(base, res, max(0.0, blend))
    return res


def process_one(path: Path, out_path: Path, spec, desc, model, device, args, half: bool, pre=None) -> dict:
    t0 = time.time()
    im, alpha, icc, _ = open_image(path)
    w, h = im.size

    res = enhance_image(im, spec, desc, model, device, half, args.tile, args.overlap,
                        args.tta, args.blend, pre, getattr(args, "low_memory", False))

    if alpha is not None:
        res.putalpha(alpha.resize(res.size, Image.LANCZOS))
        target_fmt = (args.format or out_path.suffix.lstrip(".")).lower()
        if target_fmt in ("jpg", "jpeg"):
            bg = Image.new("RGB", res.size, (255, 255, 255))
            bg.paste(res, mask=res.getchannel("A"))
            res = bg

    if args.scale and abs(args.scale - spec["scale"]) > 1e-6:
        target = (max(1, round(w * args.scale)), max(1, round(h * args.scale)))
        res = res.resize(target, Image.LANCZOS)

    if args.target_long_edge:
        tw = args.target_long_edge
        ratio = tw / max(res.size)
        if ratio < 1:
            res = res.resize((round(res.width * ratio), round(res.height * ratio)), Image.LANCZOS)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = args.format.upper() if args.format else out_path.suffix.lstrip(".").upper()
    if fmt == "JPG":
        fmt = "JPEG"
    save_kw = {}
    if fmt in ("JPEG", "WEBP"):
        save_kw["quality"] = args.quality
        save_kw["subsampling"] = 0
    if icc and not args.no_icc:
        save_kw["icc_profile"] = icc
    res.save(out_path, fmt, **save_kw)

    cost = time.time() - t0
    return {"input": str(path), "output": str(out_path), "in_size": f"{w}x{h}",
            "out_size": f"{res.width}x{res.height}", "seconds": round(cost, 2),
            "megapixels": round(res.width * res.height / 1e6, 2)}


def collect_inputs(src: Path, recursive: bool) -> list[Path]:
    if src.is_file():
        return [src]
    it = src.rglob("*") if recursive else src.glob("*")
    return sorted(p for p in it if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def main() -> None:
    ap = argparse.ArgumentParser(description="本地图片高清修复（MPS）", formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", nargs="?", type=Path, help="图片或目录")
    ap.add_argument("-o", "--output", type=Path, help="输出文件或目录；默认写到 output/")
    ap.add_argument("-m", "--model", default="realesrgan-x4", help="模型 key，见 --list-models")
    ap.add_argument("--list-models", action="store_true", help="列出已登记模型")
    ap.add_argument("-s", "--scale", type=float, default=0,
                    help="最终放大倍数；不填=模型原生倍数。例：4x 模型只要 2 倍就写 2")
    ap.add_argument("--tta", action="store_true", help="8 向 TTA，质量略升，耗时 ×8")
    ap.add_argument("--tile", type=int, default=-1, help="切片大小，-1=按架构自动，0=整图")
    ap.add_argument("--overlap", type=int, default=24, help="切片重叠像素")
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    ap.add_argument("--precision", default="auto", choices=["auto", "fp32", "fp16"],
                    help="推理精度。auto：ESRGAN 用 fp16，DAT/SwinIR 用 fp32")
    ap.add_argument("--format", default=None, choices=["png", "jpg", "webp"], help="输出格式，默认跟随输出文件后缀，否则 png")
    ap.add_argument("--quality", type=int, default=95, help="JPEG/WEBP 质量")
    ap.add_argument("--suffix", default=None, help="输出文件名后缀，默认 _模型_x倍数")
    ap.add_argument("--target-long-edge", type=int, default=0, help="输出长边限制，0=不限制")
    ap.add_argument("--pre", default=None, metavar="MODEL",
                    help="放大前先跑一个 1x 修复模型，如 skin-detail-1x / denoise-1x")
    ap.add_argument("--blend", type=float, default=1.0,
                    help="AI 结果与原图双三次放大的混合比例，1=全 AI，0.7 左右可保留皮肤纹理")
    ap.add_argument("--recursive", action="store_true", help="目录递归处理")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--no-icc", action="store_true", help="不写入 ICC 色彩配置")
    ap.add_argument("--low-memory", action="store_true",
                    help="低内存模式：每块推理后释放 MPS 缓存，峰值约降 3 倍，耗时多约 10%%")
    ap.add_argument("--max-output-mp", type=float, default=48,
                    help="单张输出像素上限（百万），默认 48；超过会跳过，防止爆内存")
    ap.add_argument("--report", type=Path, help="把每张图的耗时/尺寸写进 JSON")
    args = ap.parse_args()

    if args.list_models:
        list_models()
        return
    if not args.input:
        ap.error("需要输入图片或目录")

    device = pick_device(args.device)
    spec, desc, model, half = load_model(args.model, device, args.precision)
    pre = None
    if args.pre:
        pre_spec, pre_desc, pre_model, pre_half = load_model(args.pre, device, args.precision)
        if pre_spec["scale"] != 1:
            raise SystemExit("--pre 只接受 1x 模型")
        pre = (pre_spec, pre_desc, pre_model, pre_half)
    inputs = collect_inputs(args.input, args.recursive)
    if not inputs:
        raise SystemExit("没有找到图片")

    single = args.input.is_file()
    out_base = args.output
    if out_base is None:
        out_base = ROOT / "output"
    if single:
        if out_base.suffix.lower() in IMAGE_EXTS:
            out_dir, forced_name = out_base.parent, out_base.name
        else:
            out_dir, forced_name = out_base, None
    else:
        out_dir, forced_name = out_base, None

    if args.scale < 0:
        ap.error("--scale 不能为负数")
    fmt = args.format
    if fmt is None:
        fmt = "png"
        if single and out_base.suffix.lower() in IMAGE_EXTS:
            fmt = out_base.suffix.lstrip(".").lower()

    if single and forced_name:
        forced_name = str(Path(forced_name).with_suffix(f".{fmt}"))

    records, skipped = [], []
    for p in tqdm(inputs, disable=args.quiet, desc="图片"):
        with Image.open(p) as probe:
            out_mp = probe.width * probe.height * spec["scale"] ** 2 / 1e6
        if out_mp > args.max_output_mp:
            msg = f"跳过 {p.name}：预计输出 {out_mp:.0f}MP，超过上限 {args.max_output_mp:g}MP"
            skipped.append(str(p))
            tqdm.write("!! " + msg)
            continue
        if out_mp > 24 and not args.quiet:
            tqdm.write(f"… {p.name} 预计输出 {out_mp:.0f}MP，内存占用会比较高")

        if single:
            name = forced_name or f"{p.stem}{suffix_for(spec, args)}.{fmt}"
            dest = out_dir / name
        else:
            rel = p.relative_to(args.input) if args.input.is_dir() else Path(p.name)
            dest = out_base / rel.parent / f"{rel.stem}{suffix_for(spec, args)}.{fmt}"
        rec = process_one(p, dest, spec, desc, model, device, args, half, pre)
        records.append(rec)
        if not args.quiet:
            tqdm.write(f"✓ {p.name}  {rec['in_size']} → {rec['out_size']}  {rec['seconds']}s")

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(records, ensure_ascii=False, indent=2), "utf-8")
    total = sum(r["seconds"] for r in records)
    print(f"完成 {len(records)} 张，用时 {total:.1f}s → {out_dir}")
    if skipped:
        print(f"跳过 {len(skipped)} 张（输出过大）。可加 --max-output-mp 提高上限，或改用 2 倍模型。")


if __name__ == "__main__":
    main()
