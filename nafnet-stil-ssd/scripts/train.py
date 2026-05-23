#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parents[1]))

from stil_denoise.data import create_dataloaders
from stil_denoise.losses import PhysicsLossConfig, denoising_loss, sn2n_symmetric_loss
from stil_denoise.models import build_model
from stil_denoise.utils import load_config, set_seed
from stil_denoise.utils.checkpoint import load_checkpoint, save_checkpoint
from stil_denoise.utils.metrics import psnr, snr_db


def parse_args() -> argparse.Namespace:
    # 训练脚本只需要指定配置文件路径。
    parser = argparse.ArgumentParser(description="Train STIL self-supervised denoiser.")
    parser.add_argument("--config", default="configs/streaknet_sn2n_nafnet.yaml")
    parser.add_argument("--resume", default=None, help="Checkpoint path for continuing training.")
    return parser.parse_args()


def device_from_config(cfg: dict[str, Any]) -> torch.device:
    # 优先使用 CUDA；如果机器没有 GPU，就自动退回 CPU。
    requested = cfg.get("device", "cuda")
    if requested == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested)


def validate(
    model: nn.Module,
    loader,
    loss_cfg: PhysicsLossConfig,
    device: torch.device,
    pair_mode: str,
) -> dict[str, float]:
    # 验证阶段只前向推理，不更新模型参数。
    model.eval()
    totals: dict[str, float] = {}
    count = 0
    with torch.no_grad():
        for batch in loader:
            # noisy_a 是输入，noisy_b 是 Noise2Noise 目标。
            noisy_a = batch["noisy_a"].to(device)
            noisy_b = batch["noisy_b"].to(device)
            pred = model(noisy_a)
            if pair_mode == "sn2n_diagonal":
                pred_b = model(noisy_b)
                _, parts = sn2n_symmetric_loss(pred, pred_b, noisy_a, noisy_b, loss_cfg)
            else:
                _, parts = denoising_loss(pred, noisy_b, noisy_a, loss_cfg)
            # 累加每个 batch 的损失，最后求平均。
            for key, val in parts.items():
                totals[key] = totals.get(key, 0.0) + val

            clean = batch["clean"]
            if clean.numel() > 0:
                # 如果验证集有 clean，就额外计算 SNR 和 PSNR。
                clean = clean.to(device)
                totals["snr"] = totals.get("snr", 0.0) + float(snr_db(clean, pred).mean().cpu())
                totals["psnr"] = totals.get("psnr", 0.0) + float(psnr(clean, pred).mean().cpu())
            count += 1
    return {k: v / max(count, 1) for k, v in totals.items()}


def main() -> None:
    # 初始化配置、随机种子和运行设备。
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))
    device = device_from_config(cfg)
    output_dir = Path(cfg["train"]["output_dir"])
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 创建数据、模型、损失配置和优化器。
    train_loader, val_loader = create_dataloaders(cfg)
    model = build_model(cfg["model"]).to(device)
    loss_cfg = PhysicsLossConfig(**cfg["loss"])
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["train"]["lr"],
        weight_decay=cfg["train"].get("weight_decay", 1e-6),
    )
    # 可选动态学习率：验证 loss 停滞时自动降低 lr。
    scheduler = None
    scheduler_cfg = cfg["train"].get("scheduler", {})
    if scheduler_cfg.get("type") == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt,
            mode="min",
            factor=scheduler_cfg.get("factor", 0.5),
            patience=scheduler_cfg.get("patience", 3),
            min_lr=scheduler_cfg.get("min_lr", 1e-6),
        )
    # AMP 混合精度可在 CUDA 上加速训练并减少显存占用。
    use_amp = bool(cfg["train"].get("amp", True) and device.type == "cuda")
    scaler = GradScaler(enabled=use_amp)
    best = float("inf")
    start_epoch = 1

    if args.resume:
        ckpt = load_checkpoint(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            opt.load_state_dict(ckpt["optimizer"])
            for group in opt.param_groups:
                group["lr"] = cfg["train"]["lr"]
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best = float(ckpt.get("metrics", {}).get("loss", best))
        print(f"resumed from {args.resume} at epoch {start_epoch}")

    for epoch in range(start_epoch, cfg["train"]["epochs"] + 1):
        # 每个 epoch 都遍历一遍训练集。
        model.train()
        pbar = tqdm(train_loader, desc=f"epoch {epoch}")
        for step, batch in enumerate(pbar, start=1):
            noisy_a = batch["noisy_a"].to(device, non_blocking=True)
            noisy_b = batch["noisy_b"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            # 前向传播：模型输出去噪结果，然后计算自监督+物理损失。
            with autocast(enabled=use_amp):
                pred = model(noisy_a)
                if cfg["data"].get("pair_mode") == "sn2n_diagonal":
                    pred_b = model(noisy_b)
                    loss, parts = sn2n_symmetric_loss(pred, pred_b, noisy_a, noisy_b, loss_cfg)
                else:
                    loss, parts = denoising_loss(pred, noisy_b, noisy_a, loss_cfg)
            # 反向传播并更新模型参数。
            scaler.scale(loss).backward()
            if cfg["train"].get("grad_clip"):
                scaler.unscale_(opt)
                # 梯度裁剪可以避免训练初期梯度爆炸。
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip"])
            scaler.step(opt)
            scaler.update()
            if step % cfg["train"].get("log_interval", 20) == 0:
                pbar.set_postfix({k: f"{v:.4f}" for k, v in parts.items()})

        if epoch % cfg["train"].get("val_interval", 1) == 0:
            # 定期验证并保存 checkpoint。
            metrics = validate(model, val_loader, loss_cfg, device, cfg["data"].get("pair_mode", ""))
            val_loss = metrics.get("loss", float("inf"))
            if scheduler is not None:
                scheduler.step(val_loss)
            print("validation", {k: round(v, 4) for k, v in metrics.items()})
            payload = {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "scaler": scaler.state_dict(),
                "config": cfg,
                "metrics": metrics,
            }
            save_checkpoint(ckpt_dir / "last.pt", payload)
            if val_loss < best:
                # best.pt 保存验证损失最低的模型。
                best = val_loss
                save_checkpoint(ckpt_dir / "best.pt", payload)


if __name__ == "__main__":
    # 只有直接运行 train.py 时才开始训练。
    main()
