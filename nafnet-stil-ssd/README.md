# NAFNet-STIL-SSD

Self-supervised NAFNet denoising for streak-tube imaging LiDAR waveform images.

This repository is a compact NAFNet-only version of the STIL denoising project. It keeps the training, inference, tiled inference, visualization, and evaluation utilities, while removing alternative model backbones.

## Features

- NAFNet denoiser with residual output: `denoised = noisy - predicted_noise`
- SN2N-style noisy-only training from single STIL frames
- TIF folder and NPZ input support
- Optional overlap-tile inference for reducing edge artifacts
- Shared `vmin/vmax` visualization for fair noisy/denoised comparison

## Layout

```text
configs/                  experiment configs
scripts/                  training, inference, visualization, evaluation
stil_denoise/
  data/                   STIL datasets and SN2N pair generation
  losses/                 self-supervised and physics losses
  models/                 NAFNet only
  utils/                  config, checkpoints, metrics, visualization
```

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

CUDA is used automatically when available.

## Train

```bash
python scripts/train.py --config configs/streaknet_sn2n_nafnet.yaml
```

Continue training:

```bash
python scripts/train.py --config configs/streaknet_sn2n_nafnet.yaml --resume outputs/streaknet_sn2n_nafnet/checkpoints/last.pt
```

When resuming, set `train.epochs` in the config to the new total epoch count.

## Infer

Infer from an NPZ file:

```bash
python scripts/infer.py --config configs/streaknet_sn2n_nafnet.yaml --checkpoint outputs/streaknet_sn2n_nafnet/checkpoints/best.pt --input data/sample_noisy.npz --output outputs/infer_nafnet
```

Infer selected frames from a TIF folder:

```bash
python scripts/infer.py --config configs/streaknet_sn2n_nafnet.yaml --checkpoint outputs/streaknet_sn2n_nafnet/checkpoints/best.pt --input data/tif_frames --output outputs/infer_nafnet_selected --indices 20,37
```

Use overlap-tile inference:

```bash
python scripts/infer.py --config configs/streaknet_sn2n_nafnet.yaml --checkpoint outputs/streaknet_sn2n_nafnet/checkpoints/best.pt --input data/tif_frames --output outputs/infer_nafnet_tiled --tile-size 256,512 --tile-overlap 128 --indices 20,37
```

## Data

For NPZ input, use:

```python
np.savez("sample_noisy.npz", noisy=frames)
```

where `frames` has shape:

```text
N x H x W
```

For TIF input, point `train_path`, `val_path`, or `--input` to a folder containing `.tif` or `.tiff` files.
