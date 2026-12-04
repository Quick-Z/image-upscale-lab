#!/usr/bin/env python3
"""
本地网页版高清修复：拖拽图片 → 选模型 → 修复 → 下载。
只监听 127.0.0.1，图片不出本机。

    .venv/bin/python web.py
    .venv/bin/python web.py --port 8080 --no-open
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import tempfile
import threading
import time
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

from PIL import Image

import upscale as U

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "output" / "web"
MAX_BODY = 60 * 1024 * 1024          # 单张上传上限 60MB
MAX_OUTPUT_MP = 60                   # web 端更保守，避免浏览器里等太久
JOB_LOCK = threading.Lock()          # 24GB 内存，串行跑
MODEL_CACHE: dict[tuple[str, str], tuple] = {}
DEVICE = U.pick_device("auto")


def get_model(key: str, precision: str):
    cache_key = (key, precision)
    if cache_key not in MODEL_CACHE:
        spec, desc, model, half = U.load_model(key, DEVICE, precision)
        MODEL_CACHE[cache_key] = (spec, desc, model, half)
    return MODEL_CACHE[cache_key]


def run_job(data: bytes, filename: str, params: dict) -> dict:
    model_key = params.get("model") or "realesrgan-x4"
    scale = float(params.get("scale") or 0)
    tile = int(params.get("tile", -1))
    blend = min(1.0, max(0.0, float(params.get("blend", 1.0))))
    tta = params.get("tta") in ("1", "true", "on")
    lowmem = params.get("lowmem") in ("1", "true", "on")
    fmt = (params.get("format") or "png").lower()
    if fmt not in {"png", "jpg", "webp"}:
        fmt = "png"

    with JOB_LOCK:
        tmp = Path(tempfile.mkdtemp(prefix="upscale-web-"))
        src = tmp / ("input" + (Path(filename).suffix or ".png"))
        src.write_bytes(data)
        try:
            with Image.open(io.BytesIO(data)) as probe:
                w, h = probe.size
            native = U.REGISTRY.get(model_key, {}).get("scale", 4)
            target_scale = scale or native
            out_mp = w * h * target_scale * target_scale / 1e6
            if out_mp > MAX_OUTPUT_MP:
                raise ValueError(f"预计输出 {out_mp:.0f}MP，超过 {MAX_OUTPUT_MP}MP。请降低倍数或改用 2 倍模型。")

            spec, desc, model, half = get_model(model_key, params.get("precision", "auto"))
            args = SimpleNamespace(tile=tile, overlap=24, quiet=True, tta=tta, blend=blend,
                                   format=fmt, quality=95, no_icc=False, target_long_edge=0,
                                   scale=scale, suffix=None, model=model_key,
                                   low_memory=lowmem)
            job_id = uuid.uuid4().hex[:12]
            out_path = OUT_DIR / f"{job_id}.{fmt}"
            rec = U.process_one(src, out_path, spec, desc, model, DEVICE, args, half)

            with Image.open(out_path) as im:
                im = im.convert("RGB")
                im.thumbnail((1600, 1600), Image.LANCZOS)
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=88)
            preview = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

            ow, oh = (int(v) for v in rec["out_size"].split("x"))
            return {"id": job_id, "width": ow, "height": oh, "seconds": rec["seconds"],
                    "out_url": f"/api/result/{job_id}", "preview": preview,
                    "format": fmt, "model": model_key, "low_memory": lowmem,
                    "applied_scale": round(ow / w, 2)}
        finally:
            src.unlink(missing_ok=True)
            try:
                tmp.rmdir()
            except OSError:
                pass


class Handler(BaseHTTPRequestHandler):
    server_version = "ImageUpscaleLab/1.0"

    def log_message(self, fmt, *args):
        print("·", fmt % args)

    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path: Path, ctype: str, attachment: bool = True):
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        if attachment:
            self.send_header("Content-Disposition", f'attachment; filename="{path.name}"')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._file(ROOT / "web" / "index.html", "text/html; charset=utf-8", attachment=False)
        elif path == "/api/models":
            items = [{"key": k, **{kk: v.get(kk) for kk in ("title", "scale", "best_for", "arch")}}
                     for k, v in U.REGISTRY.items() if v.get("scale", 1) > 1]
            self._json({"models": items})
        elif path.startswith("/api/result/"):
            job_id = path.rsplit("/", 1)[-1]
            for ext in ("png", "jpg", "webp"):
                p = OUT_DIR / f"{job_id}.{ext}"
                if p.exists():
                    ctype = {"png": "image/png", "jpg": "image/jpeg", "webp": "image/webp"}[ext]
                    return self._file(p, ctype)
            self._json({"error": "结果不存在或已被清理"}, 404)
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        url = urlparse(self.path)
        if url.path != "/api/upscale":
            return self._json({"error": "not found"}, 404)
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                raise ValueError("没有收到图片")
            if length > MAX_BODY:
                raise ValueError("图片超过 60MB")
            data = self.rfile.read(length)
            params = {k: v[0] for k, v in parse_qs(url.query).items()}
            t0 = time.time()
            result = run_job(data, self.headers.get("X-Filename", "image.png"), params)
            result["total_seconds"] = round(time.time() - t0, 2)
            self._json(result)
        except Exception as exc:  # 返回给前端显示
            self._json({"error": str(exc)}, 400)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cutoff = time.time() - 7 * 86400
    for old in OUT_DIR.glob("*"):
        if old.is_file() and old.stat().st_mtime < cutoff:
            old.unlink(missing_ok=True)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{args.port}"
    print(f"图片高清修复已启动：{url}  (Ctrl+C 退出)")
    if not args.no_open:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已退出")


if __name__ == "__main__":
    main()
