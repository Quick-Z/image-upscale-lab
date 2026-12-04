# 项目约定

本地图片超分 / 高清修复。图片不出本机。

## 环境

- Python 与依赖都在 `.venv/`：`.venv/bin/python`，不要用系统 3.9。
- 依赖镜像：PyPI 直连超时，用 `https://pypi.tuna.tsinghua.edu.cn/simple`。
- 模型镜像：HF 直连超时，用 `https://hf-mirror.com`（下载脚本已内置）。

## 加新模型

1. 权重放进 `models/`（`scripts/download_models.sh` 里加一行 URL）。
2. 在 `models.json` 登记 key、文件、架构、倍数、用途。
3. 跑 `.venv/bin/python upscale.py --list-models` 确认 spandrel 能加载。
4. 必须用 `spandrel.ModelLoader()` 加载，不要写死各家的 infer 代码。
5. 临时模型可以直接 `-m path/to.pth`，不必先登记。

## 精度规则

- ESRGAN 系在 MPS 上默认 fp16：和 fp32 差异 ≤3/255，速度约 1.7 倍。
- DAT / SwinIR 必须 fp32：fp16 的注意力会数值溢出（实测整图崩坏）。
- 新增架构先做 fp16/fp32 输出差异检查，p99 超过 3/255 就固定 fp32。

## 验收

- 速度、PSNR/SSIM、锐度用 `scripts/bench.py`，结果写进 README 的实测表。
- PSNR/SSIM 对生成式超分不公平（双三次退化下对照组分数最高），只作参考。
- 真实低清图要 1:1 裁切目检脸、手、文字、水印区域，再决定是否采用。
- 不要只信单一指标；必要时用本机 VLM 复核，但 VLM 的 `face_same` 偏乐观。

## 网页服务

- `web.py` 复用 `upscale.enhance_image`，不要在网页层另写推理逻辑。
- 只绑定 127.0.0.1；上传 60MB、输出 60MP 上限，任务用全局锁串行。
- 改完跑一遍：`curl -X POST --data-binary @samples/face300.png "http://127.0.0.1:7860/api/upscale?model=realesrgan-x2"`。

## 输出与内存

- 默认单张输出上限 48MP，超过会跳过；大图用 `--tile 256`。
- 34.6MP 输出实测峰值 14.5GB（tile 512）/ 7.8GB（tile 256），24GB 机器别并发跑多张。
- `--tta` 是 8 倍耗时，只在出片时用，批量预览别开。
- `--low-memory` 不改切片和算法，只每块 `torch.mps.empty_cache()`；输出和普通模式一致。
  34MP 输出实测 14.5GB → 4.4GB，代价约 +10% 时间。改内存逻辑后必须用
  `/usr/bin/time -l ... | grep "peak memory"` 复测。

## 其他

- `models/` 用 Git LFS 跟踪（`.gitattributes` 已配置），提交前用 `git lfs status` 确认是 LFS 指针；`samples/`、`results/` 不进 git。
- 不要把图片贴进聊天窗口，只报告路径、尺寸、数量、耗时等文字指标。
- 父目录 `娃娃商城爬取` 的规则（新测试开新批次、不覆盖旧成品）不适用于本项目，
  但产物仍写入 `results/`，不要改 `samples/` 里的原图。
