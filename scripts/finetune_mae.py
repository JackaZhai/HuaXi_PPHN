# -*- coding: utf-8 -*-
"""
MAE 微调脚本
使用预训练的MAE模型在胸片分类任务上进行微调
"""
import os
import sys
import time
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
import numpy as np
from tqdm import tqdm
import json
from datetime import datetime

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    IMAGE_SIZE, RANDOM_SEED, DEVICE, NUM_WORKERS,
    CHECKPOINT_DIR,
    MAE_MODEL, NUM_CLASSES,
    FT_EPOCHS, FT_BATCH_SIZE, FT_LR, FT_WEIGHT_DECAY,
    FREEZE_BACKBONE, UNFREEZE_EPOCH,
    CONTROL_DIR, PPHN_DIR
)
from src.dataset import get_file_list, ChestXRayDataset, split_dataset
from src.models.mae_model import MAEClassifier


def get_transforms(train=True):
    """获取数据增强"""
    if train:
        return transforms.Compose([
            transforms.Resize(IMAGE_SIZE),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.CenterCrop(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize(IMAGE_SIZE),
            transforms.CenterCrop(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])


def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch):
    """训练一个 epoch"""
    model.train()
    
    total_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch+1} [Train]")
    for batch_idx, (images, labels) in enumerate(pbar):
        images = images.to(device)
        labels = labels.to(device)
        
        # 前向传播
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # 统计
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        # 更新进度条
        avg_loss = total_loss / (batch_idx + 1)
        acc = 100.0 * correct / total
        pbar.set_postfix({
            'loss': f'{avg_loss:.4f}',
            'acc': f'{acc:.2f}%'
        })
    
    epoch_loss = total_loss / len(dataloader)
    epoch_acc = 100.0 * correct / total
    
    return epoch_loss, epoch_acc


def validate(model, dataloader, criterion, device, epoch=None):
    """验证"""
    model.eval()
    
    total_loss = 0.0
    correct = 0
    total = 0
    
    desc = f"Epoch {epoch+1} [Val]" if epoch is not None else "Validating"
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc=desc):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    epoch_loss = total_loss / len(dataloader)
    epoch_acc = 100.0 * correct / total
    
    return epoch_loss, epoch_acc


def main():
    parser = argparse.ArgumentParser(description='MAE 微调')
    parser.add_argument('--model', type=str, default=MAE_MODEL,
                        help='MAE 模型类型')
    parser.add_argument('--pretrained', type=str, default=None,
                        help='预训练模型检查点路径')
    parser.add_argument('--epochs', type=int, default=FT_EPOCHS,
                        help='训练轮数')
    parser.add_argument('--batch-size', type=int, default=FT_BATCH_SIZE,
                        help='批次大小')
    parser.add_argument('--lr', type=float, default=FT_LR,
                        help='学习率')
    parser.add_argument('--weight-decay', type=float, default=FT_WEIGHT_DECAY,
                        help='权重衰减')
    parser.add_argument('--freeze-backbone', action='store_true',
                        default=FREEZE_BACKBONE,
                        help='是否冻结 backbone')
    parser.add_argument('--unfreeze-epoch', type=int, default=UNFREEZE_EPOCH,
                        help='解冻 backbone 的 epoch')
    parser.add_argument('--dropout', type=float, default=0.3,
                        help='Dropout 比例')
    parser.add_argument('--resume', type=str, default=None,
                        help='恢复训练的检查点路径')
    parser.add_argument('--seed', type=int, default=RANDOM_SEED,
                        help='随机种子')
    parser.add_argument('--control-dir', type=str, default=CONTROL_DIR,
                        help='control 数据目录')
    parser.add_argument('--pphn-dir', type=str, default=PPHN_DIR,
                        help='pphn 数据目录')
    
    args = parser.parse_args()
    
    # 设置随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # 创建输出目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = f"mae_finetune_{args.model}_{timestamp}"
    exp_dir = os.path.join(CHECKPOINT_DIR, exp_name)
    os.makedirs(exp_dir, exist_ok=True)
    
    # 保存配置
    config_dict = vars(args)
    config_dict['device'] = str(DEVICE)
    with open(os.path.join(exp_dir, 'config.json'), 'w', encoding='utf-8') as f:
        json.dump(config_dict, f, indent=2, ensure_ascii=False)
    
    print("=" * 60)
    print(f"MAE 微调实验: {exp_name}")
    print("=" * 60)
    print(f"模型: {args.model}")
    print(f"预训练模型: {args.pretrained if args.pretrained else '使用ImageNet预训练'}")
    print(f"训练轮数: {args.epochs}")
    print(f"批次大小: {args.batch_size}")
    print(f"学习率: {args.lr}")
    print(f"冻结backbone: {args.freeze_backbone}")
    if args.freeze_backbone:
        print(f"解冻epoch: {args.unfreeze_epoch}")
    print(f"设备: {DEVICE}")
    print("=" * 60)
    
    # 加载数据
    print("\n加载数据集...")
    print(f"  control目录: {args.control_dir}")
    print(f"  pphn目录: {args.pphn_dir}")
    file_list = get_file_list(args.control_dir, args.pphn_dir)
    print(f"  总样本数: {len(file_list)}")
    
    # 检查数据集是否为空
    if len(file_list) == 0:
        print("\n" + "=" * 60)
        print("错误: 未找到任何数据文件！")
        print("=" * 60)
        print("\n请检查以下数据路径是否正确：")
        print(f"  对照组: {args.control_dir}")
        print(f"  PPHN组: {args.pphn_dir}")
        print("\n提示:")
        print("  1. 确认数据目录存在")
        print("  2. 确认目录中包含.png格式的图像文件")
        print("  3. 可以在 config.py 中修改数据路径")
        print("=" * 60)
        sys.exit(1)
    
    # 统计类别分布
    label_counts = {0: 0, 1: 0}
    for _, label in file_list:
        label_counts[label] += 1
    print(f"  对照组 (0): {label_counts[0]}")
    print(f"  PPHN组 (1): {label_counts[1]}")
    
    # 划分数据集
    train_list, val_list, test_list = split_dataset(file_list, seed=args.seed)
    print(f"  训练集: {len(train_list)}")
    print(f"  验证集: {len(val_list)}")
    print(f"  测试集: {len(test_list)}")
    
    # 检查训练集是否足够
    if len(train_list) < args.batch_size:
        print(f"\n警告: 训练集样本数({len(train_list)})少于批次大小({args.batch_size})")
        print(f"  自动调整批次大小为: {len(train_list)}")
        args.batch_size = max(1, len(train_list))
    
    # 创建数据集
    train_transform = get_transforms(train=True)
    val_transform = get_transforms(train=False)
    
    train_dataset = ChestXRayDataset(train_list, transform=train_transform)
    val_dataset = ChestXRayDataset(val_list, transform=val_transform)
    test_dataset = ChestXRayDataset(test_list, transform=val_transform)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda")
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda")
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda")
    )
    
    # 创建模型
    print("\n创建 MAE 分类器...")
    model = MAEClassifier(
        model_name=args.model,
        num_classes=NUM_CLASSES,
        freeze_backbone=args.freeze_backbone,
        dropout=args.dropout
    )
    
    # 加载预训练权重
    if args.pretrained and os.path.exists(args.pretrained):
        print(f"\n加载预训练权重: {args.pretrained}")
        checkpoint = torch.load(args.pretrained, map_location='cpu')

        # 支持三种格式：
        # 1) finetune_state_dict: 已带 encoder.vit.* 前缀
        # 2) encoder_vit_state_dict: 仅 ViT 主干参数（无前缀）
        # 3) model_state_dict / 纯 state_dict
        if isinstance(checkpoint, dict) and 'finetune_state_dict' in checkpoint:
            pretrained_dict = checkpoint['finetune_state_dict']
        elif isinstance(checkpoint, dict) and 'encoder_vit_state_dict' in checkpoint:
            pretrained_dict = {f"encoder.vit.{k}": v for k, v in checkpoint['encoder_vit_state_dict'].items()}
        elif isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            pretrained_dict = checkpoint['model_state_dict']
        else:
            pretrained_dict = checkpoint

        # 过滤掉不匹配的键
        model_dict = model.state_dict()
        pretrained_dict = {
            k: v for k, v in pretrained_dict.items()
            if k in model_dict and v.shape == model_dict[k].shape
        }

        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict)
        print(f"  成功加载 {len(pretrained_dict)} 个参数")
    
    model = model.to(DEVICE)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  总参数量: {total_params / 1e6:.2f}M")
    print(f"  可训练参数: {trainable_params / 1e6:.2f}M")
    
    # 损失函数 - 使用类别权重处理不平衡
    class_weights = torch.tensor([
        len(train_list) / (2 * label_counts[0]),
        len(train_list) / (2 * label_counts[1])
    ]).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    # 优化器
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    # 学习率调度器
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.lr * 0.01
    )
    
    # 恢复训练
    start_epoch = 0
    best_val_acc = 0.0
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'lr': []
    }
    
    if args.resume and os.path.exists(args.resume):
        print(f"\n从检查点恢复: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=DEVICE)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_acc = checkpoint.get('best_val_acc', 0.0)
        if 'history' in checkpoint:
            history = checkpoint['history']
        print(f"  从 epoch {start_epoch} 继续训练")
    
    # 训练循环
    print("\n开始训练...")
    print("=" * 60)
    
    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()
        
        # 解冻 backbone
        if args.freeze_backbone and epoch == args.unfreeze_epoch:
            print(f"\n{'='*60}")
            print(f"Epoch {epoch+1}: 解冻 Backbone")
            print(f"{'='*60}")
            model.unfreeze_backbone()
            
            # 更新优化器
            optimizer = optim.AdamW(
                model.parameters(),
                lr=args.lr * 0.1,  # 使用更小的学习率
                weight_decay=args.weight_decay
            )
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=args.epochs - epoch,
                eta_min=args.lr * 0.001
            )
        
        # 训练
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, DEVICE, epoch
        )
        
        # 验证
        val_loss, val_acc = validate(
            model, val_loader, criterion, DEVICE, epoch
        )
        
        # 学习率调度
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        
        # 记录历史
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['lr'].append(current_lr)
        
        epoch_time = time.time() - epoch_start
        
        # 打印结果
        print(f"\nEpoch {epoch+1}/{args.epochs} 完成")
        print(f"  训练 - Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%")
        print(f"  验证 - Loss: {val_loss:.4f}, Acc: {val_acc:.2f}%")
        print(f"  学习率: {current_lr:.6f}")
        print(f"  耗时: {epoch_time:.2f}s")
        
        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_path = os.path.join(exp_dir, 'best_model.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_loss': train_loss,
                'train_acc': train_acc,
                'val_loss': val_loss,
                'val_acc': val_acc,
                'best_val_acc': best_val_acc,
                'history': history,
                'args': vars(args)
            }, best_path)
            print(f"  [BEST] 最佳模型已保存 (验证准确率: {val_acc:.2f}%)")
        
        # 定期保存检查点
        if (epoch + 1) % 10 == 0:
            checkpoint_path = os.path.join(exp_dir, f'checkpoint_epoch{epoch+1}.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_loss': train_loss,
                'train_acc': train_acc,
                'val_loss': val_loss,
                'val_acc': val_acc,
                'best_val_acc': best_val_acc,
                'history': history,
                'args': vars(args)
            }, checkpoint_path)
            print(f"  [CKPT] 检查点已保存")
    
    # 最终测试
    print("\n" + "=" * 60)
    print("在测试集上评估最佳模型...")
    print("=" * 60)
    
    best_checkpoint = torch.load(os.path.join(exp_dir, 'best_model.pth'))
    model.load_state_dict(best_checkpoint['model_state_dict'])
    
    test_loss, test_acc = validate(model, test_loader, criterion, DEVICE)
    
    print(f"\n测试集结果:")
    print(f"  Loss: {test_loss:.4f}")
    print(f"  Accuracy: {test_acc:.2f}%")
    
    # 保存最终模型
    final_path = os.path.join(exp_dir, 'final_model.pth')
    torch.save({
        'epoch': args.epochs - 1,
        'model_state_dict': model.state_dict(),
        'best_val_acc': best_val_acc,
        'test_acc': test_acc,
        'history': history,
        'args': vars(args)
    }, final_path)
    
    # 保存训练历史
    history['test_loss'] = test_loss
    history['test_acc'] = test_acc
    history_path = os.path.join(exp_dir, 'history.json')
    with open(history_path, 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
    
    print("\n" + "=" * 60)
    print("训练完成！")
    print(f"最佳验证准确率: {best_val_acc:.2f}%")
    print(f"测试准确率: {test_acc:.2f}%")
    print(f"结果保存在: {exp_dir}")
    print("=" * 60)


if __name__ == '__main__':
    main()
