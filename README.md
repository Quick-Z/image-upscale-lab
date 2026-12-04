# 图片高清修复实验室

本地图片超分 / 高清修复工具，跑在 Apple Silicon 的 PyTorch MPS 上。
不依赖云服务，图片不出本机。

## 先说结论

这台 **Mac mini（Apple M6 / 24GB 统一内存 / 12 核 GPU）可以本地做图片高清修复**：

- 日常 2–4 倍放大用 ESRGAN 系模型：512×512 约 1.3 秒，1000×1000 约 7.5 秒（含 PNG 编码）。
- 一张 1200×1800 商品图放大到 4800×7200，约 **16 秒**，输出 PNG 约 45MB。
- 画质明显好于双三次插值：发丝、睫毛、布料纹理会被重建；代价是皮肤容易“磨皮”，
  可用 `--blend 0.75~0.85` 混回一部分原图纹理。
- 24GB 内存是主要瓶颈；加 `--low-memory` 后 34MP 输出的内存峰值从 14.5GB 降到 4.4GB，耗时只多约 10%。

## 硬件

| 项目   | 配置                                       |
| ---- | ---------------------------------------- |
| 机型   | Mac mini (Mac18,5)                       |
| 芯片   | Apple M6，12 核 CPU（2 超级核 + 4 性能核 + 6 能效核） |
| GPU  | 12 核，Metal 4                             |
| 内存   | 24 GB 统一内存                               |
| 系统   | macOS 27.2.1                             |
| 磁盘可用 | 约 190 GB                                 |
| 推理后端 | PyTorch 2.15 + MPS（无 CUDA）               |

## 实测速度

测试图来自 `samples/`，`--precision auto`（ESRGAN 用 fp16，DAT/SwinIR 用 fp32）：

| 场景                    | 模型             | 耗时     | 备注                 |
| --------------------- | -------------- | ------ | ------------------ |
| 512² → 2048²          | Real-ESRGAN x4 | 1.3 s  | fp16；fp32 为 2.2 s  |
| 512² → 2048²          | 4x-UltraSharp  | 1.3 s  | fp16               |
| 512² → 2048²          | 4xNomos8kDAT   | 12.6 s | 注意力模型，慢约 9 倍       |
| 512² → 2048²          | SwinIR-L x4    | 18.4 s | 最慢                 |
| 1000² → 4000²         | Real-ESRGAN x4 | 7.5 s  | 含 PNG 编码           |
| 1200×1800 → 4800×7200 | Real-ESRGAN x4 | 15.9 s | 34.6MP 输出，PNG 45MB |

内存峰值（`/usr/bin/time -l` 的 peak memory footprint，含 Metal 分配）：

| 输出尺寸      | 峰值      | 说明                     |
| --------- | ------- | ---------------------- |
| 4000×4000 | 9.1 GB  | 默认 tile 512            |
| 4800×7200 | 14.5 GB | 默认 tile 512            |
| 4800×7200 | 7.8 GB  | `--tile 256`，耗时 18.6 s |

> 24GB 机器上同时开着浏览器/IDE 时，34MP 输出会吃紧。CLI 默认限制单张输出
> 48MP，超过会跳过，可用 `--max-output-mp` 调整。

## 画质实测

构造方式：从 1200×1800 商品图裁 512×512 人脸区域作 ground truth，缩小 4 倍
再压成 JPEG q55，让模型放大 4 倍后和原图比。`sharpness` 是拉普拉斯方差。

| 模型                   | PSNR      | SSIM       | 锐度    | 512² 耗时 |
| -------------------- | --------- | ---------- | ----- | ------- |
| bicubic（对照）          | **25.40** | **0.5249** | 6.6   | —       |
| Real-ESRGAN x4       | 23.83     | 0.4919     | 105.6 | 0.01 s  |
| 4x-UltraSharp        | 24.06     | 0.4767     | 230.9 | 0.01 s  |
| 4x_foolhardy_Remacri | 24.55     | 0.5189     | 184.7 | 0.01 s  |
| 4x_NMKD-Siax         | 23.99     | 0.4906     | 504.1 | 0.01 s  |
| 4xNomos8kDAT         | 25.33     | 0.5297     | 69.5  | 0.64 s  |
| SwinIR-L x4 GAN      | 24.92     | 0.5288     | 70.2  | 0.67 s  |
| 4x-UltraMix_Restore  | 24.46     | 0.5057     | 150.4 | 0.01 s  |

放大 2 倍时双三次同样最高（28.03 / 0.7272）。原因是测试退化就是双三次缩小，
等于让对照组“作弊”；GAN 模型会生成和原图不完全一致的高频细节，PSNR 反而吃亏。
**这两个指标只能当参考，不能当验收标准**；真实低清图（JPEG 噪点、模糊、压缩块）
上 AI 模型的观感明显更好。验收仍以 1:1 裁切目检为主。

### 人工观察

- Real-ESRGAN / UltraSharp：发丝、睫毛、布料边缘明显变实；皮肤偏光滑，娃娃图的
  硅胶质感会被抹掉一部分。
- Remacri / SwinIR / DAT：纹理更克制，皮肤保留多一些，但锐度不如前两者。
- 所有模型都会把水印、文字、logo 一起放大；错字不会自动纠正。
- 4 倍放大后建议 100% 查看脸、手、首饰、文字，再决定是否采用。

## 和 Upscayl 的对比

本机 `~/Documents/projects/upscayl-web` 是 Upscayl 的 Web 壳，后端是 ncnn + Vulkan
（macOS 走 MoltenVK）。同一张 1000×1000 图放大 4 倍实测：

| 后端                         | 耗时     | 说明              |
| -------------------------- | ------ | --------------- |
| ncnn / Vulkan（upscayl-bin） | 15.0 s | 能用，但依赖 MoltenVK |
| PyTorch / MPS（本项目）         | 7.5 s  | 原生 Metal，快约一倍   |

所以本项目不套 ncnn，直接用 PyTorch MPS；但借鉴了 Upscayl 的几个实用设计：

- **TTA**（`--tta`）：8 向翻转/旋转平均，PSNR +0.66dB、SSIM +0.03，耗时 ×8。
- **自定义输出倍数**（`-s`）：4x 模型也可以只出 2x/3x，内部用 Lanczos 收尾。
- **模型热插拔**：`-m` 除了模型 key，也可以直接给 `.pth/.safetensors` 路径；
  `--list-models` 会列出 `models/` 里未登记的权重。
- **自动切片**：按架构给默认 tile（ESRGAN 512 / DAT 256 / SwinIR 384），大图可手调。

Upscayl 的模型名对应关系：`upscayl-standard-4x` ≈ `realesrgan-x4`，
`ultrasharp-4x` ≈ `ultrasharp-x4`，`remacri-4x` ≈ `remacri-x4`，
`ultramix-balanced-4x` ≈ `ultramix-restore`。ncnn 的 `.param/.bin` 不能直接给
PyTorch 用，需要对应的 `.pth` 权重。

## 安装

```bash
git clone https://github.com/Quick-Z/image-upscale-lab.git
cd image-upscale-lab
git lfs install && git lfs pull      # 模型权重约 1.3GB
.venv/bin/python upscale.py --list-models
```

模型权重用 Git LFS 跟踪。网络受限时可以跳过 LFS，改用
`bash scripts/download_models.sh` 从 hf-mirror 重新下载（约 1GB）。

本机已建好 `.venv`（Python 3.12 + torch 2.15 + spandrel 0.4.2）。
重装依赖：

```bash
uv pip install --python .venv/bin/python \
  --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  torch spandrel pillow numpy scikit-image tqdm
```

> 网络说明：本机直连 huggingface.co / civitai.com 会超时；脚本默认走
> `https://hf-mirror.com`，可用 `HF_ENDPOINT` 覆盖。Civitai 上的 ESRGAN 权重多数
> 在 HF 有镜像（本项目的 UltraSharp、Remacri 等即来自镜像仓库 `uwg/upscaler`）。

## 网页界面

不想敲命令时，用本地网页版（拖动、选模型、前后对比、下载）：

```bash
.venv/bin/python web.py          # 打开 http://127.0.0.1:7860
.venv/bin/python web.py --port 8080 --no-open
```

- 只监听 `127.0.0.1`，图片不上传外网。
- 上传上限 60MB，单张输出上限 60MP；任务串行执行，避免 24GB 内存被并发撑爆。
- 支持模型切换、2/3/4 倍、切片、AI 占比、TTA、低内存模式、PNG/JPG/WEBP。
- 结果页有原图/成品滑块对比和一键下载。

## 用法

直接用

```
# 网页版
.venv/bin/python web.py

# 单张
.venv/bin/python upscale.py 图片.jpg -m ultrasharp-x4 --blend 0.8

# 批量
.venv/bin/python upscale.py 输入目录 -o 输出目录 -m realesrgan-x2

# 4x 模型只出 2 倍
.venv/bin/python upscale.py 图片.jpg -m ultrasharp-x4 -s 2

# 最高质量（耗时 ×8）
.venv/bin/python upscale.py 图片.jpg -m ultrasharp-x4 --tta

```



更多用法

```bash
# 单张，默认 Real-ESRGAN x4，输出到 output/
.venv/bin/python upscale.py 图片.jpg

# 指定模型和输出
.venv/bin/python upscale.py 图片.jpg -o 输出.png -m ultrasharp-x4

# 目录批量（可加 --recursive）
.venv/bin/python upscale.py 输入目录 -o 输出目录 -m realesrgan-x2

# 保留皮肤纹理：AI 结果和双三次结果七三开
.venv/bin/python upscale.py 人像.jpg -m ultrasharp-x4 --blend 0.75

# 先降噪再 2 倍（低质量 JPEG / 老图）
.venv/bin/python upscale.py 老照片.jpg -m remacri-x4 --pre denoise-1x --blend 0.9

# 只修复不放大
.venv/bin/python upscale.py 图片.jpg -m denoise-1x

# 大图控内存
.venv/bin/python upscale.py 大图.jpg -m realesrgan-x2 --low-memory

# 更极限：低内存 + 小切片
.venv/bin/python upscale.py 大图.jpg -m realesrgan-x2 --low-memory --tile 256

# 输出长边限制在 2048
.venv/bin/python upscale.py 图片.jpg -m realesrgan-x4 --target-long-edge 2048

# 4x 模型只出 2 倍
.venv/bin/python upscale.py 图片.jpg -m ultrasharp-x4 -s 2

# 最高质量（8 向 TTA，耗时 ×8）
.venv/bin/python upscale.py 图片.jpg -m ultrasharp-x4 --tta

# 直接用未登记的权重
.venv/bin/python upscale.py 图片.jpg -m models/我的模型.pth
```

常用参数：

| 参数                | 作用                                               |
| ----------------- | ------------------------------------------------ |
| `-m/--model`      | 模型 key，见 `--list-models`                         |
| `--pre`           | 放大前先跑一个 1x 修复模型（`denoise-1x` / `skin-detail-1x`） |
| `--blend`         | 0–1，AI 结果与原图双三次放大的混合比例，默认 1.0                    |
| `-s/--scale`      | 最终倍数，不填=模型原生倍数                                   |
| `--tta`           | 8 向 TTA，质量略升，耗时 ×8                               |
| `--tile`          | 切片大小，-1 自动，0 整图；大图用 256/384 省内存                  |
| `--precision`     | `auto`（默认）/ `fp32` / `fp16`                      |
| `--max-output-mp` | 单张输出像素上限，默认 48MP                                 |
| `--report`        | 输出每张图的尺寸/耗时 JSON                                 |

## 模型选择建议

| 需求          | 推荐                                        |
| ----------- | ----------------------------------------- |
| 商品图、通用照片，要快 | `realesrgan-x4`（或 `realesrgan-x2` 只要 2 倍） |
| 人像/脸部，要锐    | `ultrasharp-x4`，配 `--blend 0.75`          |
| 自然照片，怕过锐    | `remacri-x4`                              |
| 老照片、噪点、压缩块  | `--pre denoise-1x` + `remacri-x4`         |
| 细节优先、不赶时间   | `nomos8k-dat-x4` / `swinir-l-x4`          |
| 只修复不放大      | `denoise-1x`、`skin-detail-1x`             |

## 能力边界

能做：

- 2–4 倍超分，重建头发、织物、边缘等高频细节。
- 轻度降噪、去 JPEG 压缩感、轻度模糊修复。
- 批量处理，保留 EXIF 方向、ICC 色彩配置和 PNG 透明通道。

不能做：

- 无中生有的信息不可靠：文字、logo、首饰花纹可能被“编”错。
- 严重失焦、运动模糊、大面积划痕，GAN 模型修复有限，需要扩散模型或人工。
- 水印不会自动去掉，反而会更清楚。
- 不会自动识别人脸做专门修复（GFPGAN 权重已下载但尚未接入，见路线图）。

## 为什么暂时不上扩散模型

SUPIR、SeedVR2、StableSR 这类生成式修复对严重退化图效果更好，但：

- SUPIR 需要 SDXL 底座，权重 + 运行时约 10GB 以上；MPS 支持不完整，单张常以分钟计。
- SeedVR2 3B fp8 约 7GB，偏视频修复，MPS 上速度不划算。
- 24GB 统一内存要同时留给系统和浏览器，跑这类模型容易触发交换。

所以 v1 用 ESRGAN/DAT/SwinIR 这一档做日常主力，扩散修复留作实验分支。

## 目录

```
image-upscale-lab/
├── upscale.py              # CLI / 推理核心
├── web.py                  # 本地网页服务
├── web/index.html          # 网页界面
├── models.json             # 模型清单（key → 权重/架构/用途）
├── models/                 # 权重（Git LFS 跟踪）
├── .gitattributes          # 模型权重的 LFS 规则
├── scripts/
│   ├── download_models.sh  # 从 hf-mirror 下载权重
│   └── bench.py            # 速度 + PSNR/SSIM 基准
├── samples/                # 测试图（不进 git）
├── results/                # 测试输出（不进 git）
└── README.md
```

## 路线图

1. **CoreML 转换**：ESRGAN 转 CoreML 预计再快 2–3 倍、功耗更低；需要固定/灵活输入尺寸的转换脚本。
2. **人脸修复**：GFPGAN / CodeFormer 需要人脸检测 + 对齐，接在超分之后只修脸。
3. **Web UI**：现有 `upscayl-web` 是 Vulkan ncnn 壳，macOS 上要 MoltenVK；可以复用它的队列/接口设计，后端换成这个 Python 服务。
4. **渠道预设**：Shopify 2048、亚马逊 3000 等固定长边/体积的批处理预设。
5. **扩散修复实验**：SUPIR / SeedVR2 在 MPS 上的可行性验证，只针对严重破损图。
