# -*- coding: utf-8 -*-
"""
MAE (Masked Autoencoder) 评估脚本
用于评估预训练的MAE模型在胸片分类任务上的性能
"""
import os
import sys
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
import numpy as np
from tqdm import tqdm
import json
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, roc_auc_score, confusion_matrix,
    classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    IMAGE_SIZE, RANDOM_SEED, DEVICE, NUM_WORKERS,
    MAE_MODEL, NUM_CLASSES, CONTROL_DIR, PPHN_DIR
)
from src.dataset import get_file_list, ChestXRayDataset, split_dataset
from src.models.mae_model import MAEClassifier


def get_transforms(train=False):
    """获取数据转换"""
    if train:
        return transforms.Compose([
            transforms.Resize(IMAGE_SIZE),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(5),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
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


def evaluate_model(model, dataloader, device):
    """
    评估模型
    Returns:
        predictions: 预测标签
        probabilities: 预测概率
        true_labels: 真实标签
        loss: 平均损失
    """
    model.eval()
    
    all_preds = []
    all_probs = []
    all_labels = []
    total_loss = 0.0
    
    criterion = nn.CrossEntropyLoss()
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Evaluating"):
            images = images.to(device)
            labels = labels.to(device)
            
            # 前向传播
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # 获取预测
            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(probs, dim=1)
            
            # 收集结果
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            total_loss += loss.item()
    
    avg_loss = total_loss / len(dataloader)
    
    return (
        np.array(all_preds),
        np.array(all_probs),
        np.array(all_labels),
        avg_loss
    )


def compute_metrics(y_true, y_pred, y_prob):
    """计算评估指标"""
    metrics = {}
    
    # 基础指标
    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    metrics['precision'] = precision_score(y_true, y_pred, average='binary', zero_division=0)
    metrics['recall'] = recall_score(y_true, y_pred, average='binary', zero_division=0)
    metrics['f1'] = f1_score(y_true, y_pred, average='binary', zero_division=0)
    
    # AUC
    if y_prob.shape[1] == 2:  # 二分类
        metrics['auc'] = roc_auc_score(y_true, y_prob[:, 1])
    
    # 混淆矩阵
    cm = confusion_matrix(y_true, y_pred)
    metrics['confusion_matrix'] = cm.tolist()
    
    # 敏感性和特异性
    tn, fp, fn, tp = cm.ravel()
    metrics['sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0
    metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    # PPV 和 NPV
    metrics['ppv'] = tp / (tp + fp) if (tp + fp) > 0 else 0  # 阳性预测值
    metrics['npv'] = tn / (tn + fn) if (tn + fn) > 0 else 0  # 阴性预测值
    
    return metrics


def plot_confusion_matrix(cm, save_path, class_names=['对照组', 'PPHN']):
    """绘制混淆矩阵"""
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names,
                cbar_kws={'label': '样本数'})
    plt.xlabel('预测标签', fontsize=12)
    plt.ylabel('真实标签', fontsize=12)
    plt.title('混淆矩阵', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  混淆矩阵已保存: {save_path}")


def plot_roc_curve(y_true, y_prob, save_path, auc_score):
    """绘制ROC曲线"""
    from sklearn.metrics import roc_curve
    
    fpr, tpr, _ = roc_curve(y_true, y_prob[:, 1])
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, linewidth=2, label=f'ROC (AUC = {auc_score:.4f})')
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='随机猜测')
    plt.xlabel('假阳性率 (FPR)', fontsize=12)
    plt.ylabel('真阳性率 (TPR)', fontsize=12)
    plt.title('ROC 曲线', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ROC曲线已保存: {save_path}")


def print_metrics(metrics, dataset_name="测试集"):
    """打印评估指标"""
    print(f"\n{'='*60}")
    print(f"{dataset_name} 评估结果")
    print(f"{'='*60}")
    print(f"准确率 (Accuracy):    {metrics['accuracy']:.4f}")
    print(f"精确率 (Precision):   {metrics['precision']:.4f}")
    print(f"召回率 (Recall):      {metrics['recall']:.4f}")
    print(f"F1分数 (F1-Score):    {metrics['f1']:.4f}")
    print(f"AUC:                  {metrics['auc']:.4f}")
    print(f"-" * 60)
    print(f"敏感性 (Sensitivity): {metrics['sensitivity']:.4f}")
    print(f"特异性 (Specificity): {metrics['specificity']:.4f}")
    print(f"阳性预测值 (PPV):     {metrics['ppv']:.4f}")
    print(f"阴性预测值 (NPV):     {metrics['npv']:.4f}")
    print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(description='MAE 模型评估')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='模型检查点路径')
    parser.add_argument('--model', type=str, default=MAE_MODEL,
                        help='MAE 模型类型')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='批次大小')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='结果输出目录')
    parser.add_argument('--eval-train', action='store_true',
                        help='是否评估训练集')
    parser.add_argument('--eval-val', action='store_true',
                        help='是否评估验证集')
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
    if args.output_dir is None:
        checkpoint_dir = os.path.dirname(args.checkpoint)
        args.output_dir = os.path.join(checkpoint_dir, 'evaluation')
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("=" * 60)
    print("MAE 模型评估")
    print("=" * 60)
    print(f"检查点: {args.checkpoint}")
    print(f"模型类型: {args.model}")
    print(f"输出目录: {args.output_dir}")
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
    
    # 划分数据集
    train_list, val_list, test_list = split_dataset(file_list, seed=args.seed)
    print(f"  训练集: {len(train_list)}")
    print(f"  验证集: {len(val_list)}")
    print(f"  测试集: {len(test_list)}")
    
    # 检查测试集是否为空
    if len(test_list) == 0:
        print("\n错误: 测试集为空，无法评估！")
        sys.exit(1)
    
    # 创建数据加载器
    test_transform = get_transforms(train=False)
    test_dataset = ChestXRayDataset(test_list, transform=test_transform)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda")
    )
    
    # 可选：创建训练集和验证集加载器
    train_loader, val_loader = None, None
    if args.eval_train:
        train_dataset = ChestXRayDataset(train_list, transform=test_transform)
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=(DEVICE.type == "cuda")
        )
    
    if args.eval_val:
        val_dataset = ChestXRayDataset(val_list, transform=test_transform)
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=(DEVICE.type == "cuda")
        )
    
    # 加载模型
    print("\n加载模型...")
    model = MAEClassifier(
        model_name=args.model,
        num_classes=NUM_CLASSES,
        freeze_backbone=False
    )
    
    # 加载检查点
    checkpoint = torch.load(args.checkpoint, map_location=DEVICE)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(DEVICE)
    model.eval()
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  模型参数量: {total_params / 1e6:.2f}M")
    
    # 评估结果字典
    all_results = {}
    
    # 评估测试集
    print("\n" + "=" * 60)
    print("评估测试集...")
    print("=" * 60)
    
    test_preds, test_probs, test_labels, test_loss = evaluate_model(
        model, test_loader, DEVICE
    )
    
    test_metrics = compute_metrics(test_labels, test_preds, test_probs)
    test_metrics['loss'] = test_loss
    all_results['test'] = test_metrics
    
    print_metrics(test_metrics, "测试集")
    
    # 绘制测试集图表
    cm = np.array(test_metrics['confusion_matrix'])
    plot_confusion_matrix(
        cm,
        os.path.join(args.output_dir, 'test_confusion_matrix.png')
    )
    plot_roc_curve(
        test_labels,
        test_probs,
        os.path.join(args.output_dir, 'test_roc_curve.png'),
        test_metrics['auc']
    )
    
    # 评估训练集（可选）
    if args.eval_train and train_loader is not None:
        print("\n" + "=" * 60)
        print("评估训练集...")
        print("=" * 60)
        
        train_preds, train_probs, train_labels, train_loss = evaluate_model(
            model, train_loader, DEVICE
        )
        
        train_metrics = compute_metrics(train_labels, train_preds, train_probs)
        train_metrics['loss'] = train_loss
        all_results['train'] = train_metrics
        
        print_metrics(train_metrics, "训练集")
        
        # 绘制训练集图表
        cm = np.array(train_metrics['confusion_matrix'])
        plot_confusion_matrix(
            cm,
            os.path.join(args.output_dir, 'train_confusion_matrix.png')
        )
    
    # 评估验证集（可选）
    if args.eval_val and val_loader is not None:
        print("\n" + "=" * 60)
        print("评估验证集...")
        print("=" * 60)
        
        val_preds, val_probs, val_labels, val_loss = evaluate_model(
            model, val_loader, DEVICE
        )
        
        val_metrics = compute_metrics(val_labels, val_preds, val_probs)
        val_metrics['loss'] = val_loss
        all_results['val'] = val_metrics
        
        print_metrics(val_metrics, "验证集")
        
        # 绘制验证集图表
        cm = np.array(val_metrics['confusion_matrix'])
        plot_confusion_matrix(
            cm,
            os.path.join(args.output_dir, 'val_confusion_matrix.png')
        )
    
    # 保存详细的分类报告
    class_names = ['对照组', 'PPHN']
    report = classification_report(
        test_labels, 
        test_preds, 
        target_names=class_names,
        digits=4,
        zero_division=0,
    )
    
    report_path = os.path.join(args.output_dir, 'classification_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("分类报告\n")
        f.write("=" * 60 + "\n\n")
        f.write(report)
        f.write("\n\n")
        f.write("=" * 60 + "\n")
        f.write("详细指标\n")
        f.write("=" * 60 + "\n")
        for key, value in test_metrics.items():
            if key != 'confusion_matrix':
                f.write(f"{key}: {value}\n")
    
    print(f"\n分类报告已保存: {report_path}")
    
    # 保存JSON格式的结果
    results_path = os.path.join(args.output_dir, 'results.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    
    print(f"评估结果已保存: {results_path}")
    
    # 保存预测结果
    predictions_path = os.path.join(args.output_dir, 'predictions.npz')
    np.savez(
        predictions_path,
        test_preds=test_preds,
        test_probs=test_probs,
        test_labels=test_labels
    )
    print(f"预测结果已保存: {predictions_path}")
    
    print("\n" + "=" * 60)
    print("评估完成！")
    print(f"所有结果保存在: {args.output_dir}")
    print("=" * 60)


if __name__ == '__main__':
    main()
