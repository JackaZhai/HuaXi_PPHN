# -*- coding: utf-8 -*-
"""
一体化流程：先做 MAE 自监督预训练，再做有监督微调
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import BASE_DIR, CHECKPOINT_DIR


def run_cmd(cmd, cwd):
    print(f"\n[RUN] {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(cwd), check=True)


def latest_ssl_pretrain_dir():
    root = Path(CHECKPOINT_DIR)
    dirs = [d for d in root.glob("mae_ssl_pretrain_*") if d.is_dir()]
    if not dirs:
        return None
    dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return dirs[0]


def main():
    parser = argparse.ArgumentParser(description="MAE 自监督预训练 + 微调 一体化")
    parser.add_argument("--model", type=str, default="vit_base_patch16")
    parser.add_argument("--pretrain-epochs", type=int, default=80)
    parser.add_argument("--pretrain-batch-size", type=int, default=16)
    parser.add_argument("--pretrain-lr", type=float, default=1e-4)
    parser.add_argument("--mask-ratio", type=float, default=0.75)
    parser.add_argument("--control-dir", type=str, default=None, help="control 数据目录")
    parser.add_argument("--pphn-dir", type=str, default=None, help="pphn 数据目录")
    parser.add_argument("--finetune-epochs", type=int, default=50)
    parser.add_argument("--finetune-batch-size", type=int, default=16)
    parser.add_argument("--finetune-lr", type=float, default=1e-4)
    args = parser.parse_args()

    root = Path(BASE_DIR)

    pretrain_cmd = [
        sys.executable, "scripts/pretrain_mae_ssl.py",
        "--model", args.model,
        "--epochs", str(args.pretrain_epochs),
        "--batch-size", str(args.pretrain_batch_size),
        "--lr", str(args.pretrain_lr),
        "--mask-ratio", str(args.mask_ratio),
    ]
    if args.control_dir:
        pretrain_cmd.extend(["--control-dir", args.control_dir])
    if args.pphn_dir:
        pretrain_cmd.extend(["--pphn-dir", args.pphn_dir])
    run_cmd(pretrain_cmd, cwd=root)

    exp_dir = latest_ssl_pretrain_dir()
    if exp_dir is None:
        raise RuntimeError("未找到 MAE 自监督预训练实验目录")
    pretrain_ckpt = exp_dir / "best_model.pth"
    if not pretrain_ckpt.exists():
        raise FileNotFoundError(f"未找到预训练最优权重: {pretrain_ckpt}")

    finetune_cmd = [
        sys.executable, "scripts/finetune_mae.py",
        "--model", args.model,
        "--pretrained", str(pretrain_ckpt),
        "--epochs", str(args.finetune_epochs),
        "--batch-size", str(args.finetune_batch_size),
        "--lr", str(args.finetune_lr),
    ]
    if args.control_dir:
        finetune_cmd.extend(["--control-dir", args.control_dir])
    if args.pphn_dir:
        finetune_cmd.extend(["--pphn-dir", args.pphn_dir])
    run_cmd(finetune_cmd, cwd=root)

    print("\n全部完成")
    print(f"自监督预训练权重: {pretrain_ckpt}")


if __name__ == "__main__":
    main()
