# -*- coding: utf-8 -*-
"""
MAE 风格自监督预训练脚本（掩码重建）

说明：
- 使用 ViT patch embedding + Transformer encoder
- 随机掩码 patch 后重建被掩码 patch 的像素
- 输出权重可直接用于 finetune_mae.py 的 --pretrained
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from torchvision import models

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    CHECKPOINT_DIR,
    CONTROL_DIR,
    DEVICE,
    IMAGE_SIZE,
    MAE_MASK_RATIO,
    MAE_MODEL,
    NUM_WORKERS,
    PPHN_DIR,
    RANDOM_SEED,
)
from src.dataset import ChestXRaySSLDataset, get_file_list, get_ssl_transforms


class MAEReconstructionModel(nn.Module):
    def __init__(self, model_name="vit_base_patch16", mask_ratio=0.75):
        super().__init__()
        self.model_name = model_name
        self.mask_ratio = float(mask_ratio)

        if "large" in model_name.lower():
            self.vit = models.vit_l_16(weights=models.ViT_L_16_Weights.IMAGENET1K_V1)
            hidden_dim = 1024
        else:
            self.vit = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
            hidden_dim = 768

        self.hidden_dim = hidden_dim
        self.patch_size = int(self.vit.patch_size)
        self.patch_dim = self.patch_size * self.patch_size * 3
        self.mask_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        nn.init.normal_(self.mask_token, std=0.02)

        self.decoder = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.patch_dim),
        )

    def random_mask(self, batch_size, num_patches, device):
        num_mask = int(round(num_patches * self.mask_ratio))
        num_mask = max(1, min(num_mask, num_patches - 1))
        noise = torch.rand(batch_size, num_patches, device=device)
        ids_shuffle = torch.argsort(noise, dim=1)
        mask = torch.zeros(batch_size, num_patches, device=device, dtype=torch.bool)
        mask.scatter_(1, ids_shuffle[:, :num_mask], True)
        return mask

    def patchify(self, images):
        # images: [B, 3, H, W]
        b, c, h, w = images.shape
        p = self.patch_size
        if h % p != 0 or w % p != 0:
            raise ValueError(f"图像尺寸需能被 patch_size={p} 整除，当前: {h}x{w}")
        hp, wp = h // p, w // p
        patches = images.reshape(b, c, hp, p, wp, p)
        patches = patches.permute(0, 2, 4, 3, 5, 1).contiguous().reshape(b, hp * wp, p * p * c)
        return patches

    def forward(self, images):
        # patch embeddings: [B, N, D]
        patch_tokens = self.vit._process_input(images)
        b, n, _ = patch_tokens.shape

        mask = self.random_mask(b, n, patch_tokens.device)
        mask_token = self.mask_token.expand(b, n, -1)
        masked_tokens = torch.where(mask.unsqueeze(-1), mask_token, patch_tokens)

        cls_token = self.vit.class_token.expand(b, -1, -1)
        tokens = torch.cat([cls_token, masked_tokens], dim=1)

        encoded = self.vit.encoder(tokens)  # [B, N+1, D]
        encoded_patches = encoded[:, 1:, :]  # [B, N, D]

        pred_patches = self.decoder(encoded_patches)  # [B, N, patch_dim]
        target_patches = self.patchify(images)  # [B, N, patch_dim]

        per_patch_loss = ((pred_patches - target_patches) ** 2).mean(dim=-1)
        mask_f = mask.float()
        loss = (per_patch_loss * mask_f).sum() / (mask_f.sum() + 1e-6)
        return loss


def save_pretrain_checkpoint(path, model, optimizer, scheduler, epoch, loss, best_loss, args, history):
    vit_state = model.vit.state_dict()
    finetune_state = {f"encoder.vit.{k}": v for k, v in vit_state.items()}
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "encoder_vit_state_dict": vit_state,
            "finetune_state_dict": finetune_state,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "loss": loss,
            "best_loss": best_loss,
            "args": vars(args),
            "history": history,
        },
        path,
    )


def main():
    parser = argparse.ArgumentParser(description="MAE 自监督预训练（掩码重建）")
    parser.add_argument("--model", type=str, default=MAE_MODEL, help="ViT 模型名")
    parser.add_argument("--epochs", type=int, default=80, help="预训练轮数")
    parser.add_argument("--batch-size", type=int, default=32, help="预训练 batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="学习率")
    parser.add_argument("--weight-decay", type=float, default=0.05, help="AdamW 权重衰减")
    parser.add_argument("--mask-ratio", type=float, default=MAE_MASK_RATIO, help="掩码比例")
    parser.add_argument("--control-dir", type=str, default=CONTROL_DIR, help="control 数据目录")
    parser.add_argument("--pphn-dir", type=str, default=PPHN_DIR, help="pphn 数据目录")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="随机种子")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    file_list = get_file_list(args.control_dir, args.pphn_dir)
    if not file_list:
        raise RuntimeError(
            f"未找到可用于自监督预训练的图像，请检查目录:\n- {args.control_dir}\n- {args.pphn_dir}"
        )

    ssl_dataset = ChestXRaySSLDataset(file_list, transform=get_ssl_transforms())
    effective_batch = min(args.batch_size, max(1, len(ssl_dataset)))
    ssl_loader = DataLoader(
        ssl_dataset,
        batch_size=effective_batch,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        drop_last=False,
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = f"mae_ssl_pretrain_{args.model}_{timestamp}"
    exp_dir = os.path.join(CHECKPOINT_DIR, exp_name)
    os.makedirs(exp_dir, exist_ok=True)

    with open(os.path.join(exp_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump({**vars(args), "device": str(DEVICE)}, f, indent=2, ensure_ascii=False)

    model = MAEReconstructionModel(model_name=args.model, mask_ratio=args.mask_ratio).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    print("=" * 60)
    print(f"MAE 自监督预训练: {exp_name}")
    print("=" * 60)
    print(f"数据量: {len(ssl_dataset)}")
    print(f"batch: {effective_batch}")
    print(f"mask_ratio: {args.mask_ratio}")
    print(f"device: {DEVICE}")
    print("=" * 60)

    best_loss = float("inf")
    history = {"train_loss": [], "lr": []}

    for epoch in range(args.epochs):
        model.train()
        epoch_start = time.time()
        running_loss = 0.0

        pbar = tqdm(ssl_loader, desc=f"Epoch {epoch + 1}/{args.epochs}")
        for view1, view2 in pbar:
            images = torch.cat([view1, view2], dim=0).to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, enabled=(DEVICE.type == "cuda")):
                loss = model(images)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            avg_loss = running_loss / max(1, (pbar.n + 1))
            pbar.set_postfix(loss=f"{avg_loss:.4f}")

        scheduler.step()
        epoch_loss = running_loss / max(1, len(ssl_loader))
        current_lr = optimizer.param_groups[0]["lr"]
        history["train_loss"].append(epoch_loss)
        history["lr"].append(current_lr)

        print(
            f"\nEpoch {epoch + 1}/{args.epochs} 完成 | "
            f"loss={epoch_loss:.6f} | lr={current_lr:.6e} | "
            f"time={time.time() - epoch_start:.1f}s"
        )

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            save_pretrain_checkpoint(
                os.path.join(exp_dir, "best_model.pth"),
                model,
                optimizer,
                scheduler,
                epoch,
                epoch_loss,
                best_loss,
                args,
                history,
            )
            print(f"  [BEST] 已更新 best_model.pth (loss={best_loss:.6f})")

        if (epoch + 1) % 10 == 0:
            save_pretrain_checkpoint(
                os.path.join(exp_dir, f"checkpoint_epoch{epoch + 1}.pth"),
                model,
                optimizer,
                scheduler,
                epoch,
                epoch_loss,
                best_loss,
                args,
                history,
            )

    save_pretrain_checkpoint(
        os.path.join(exp_dir, "final_model.pth"),
        model,
        optimizer,
        scheduler,
        args.epochs - 1,
        history["train_loss"][-1],
        best_loss,
        args,
        history,
    )

    with open(os.path.join(exp_dir, "history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)

    print("\n预训练完成")
    print(f"实验目录: {exp_dir}")
    print(f"最优模型: {os.path.join(exp_dir, 'best_model.pth')}")


if __name__ == "__main__":
    main()
