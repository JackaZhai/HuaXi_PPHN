# -*- coding: utf-8 -*-
"""
胸片二分类数据集工具。
"""
import os
import sys
import random

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    CONTROL_DIR,
    PPHN_DIR,
    IMAGE_SIZE,
    TRAIN_RATIO,
    VAL_RATIO,
    RANDOM_SEED,
)


class ChestXRayDataset(Dataset):
    """
    胸片分类数据集。
    """

    def __init__(self, file_list, transform=None):
        self.file_list = file_list
        self.transform = transform

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        img_path, label = self.file_list[idx]
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


class ChestXRaySSLDataset(Dataset):
    """
    MAE 自监督预训练数据集。

    对每张图像返回两次随机增强视图。
    """

    def __init__(self, file_list, transform=None):
        self.file_list = file_list
        self.transform = transform

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        img_path, _ = self.file_list[idx]
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            view1 = self.transform(image)
            view2 = self.transform(image)
            return view1, view2

        return image, image


def get_file_list(control_dir=None, pphn_dir=None):
    """
    收集全部图像路径和标签。
    """
    if control_dir is None:
        control_dir = CONTROL_DIR
    if pphn_dir is None:
        pphn_dir = PPHN_DIR

    file_list = []

    if os.path.exists(control_dir):
        for fname in sorted(os.listdir(control_dir)):
            if fname.lower().endswith('.png') and '_mask' not in fname.lower():
                file_list.append((os.path.join(control_dir, fname), 0))

    if os.path.exists(pphn_dir):
        for fname in sorted(os.listdir(pphn_dir)):
            if fname.lower().endswith('.png') and '_mask' not in fname.lower():
                file_list.append((os.path.join(pphn_dir, fname), 1))

    return file_list


def split_dataset(file_list, train_ratio=TRAIN_RATIO, val_ratio=VAL_RATIO, seed=RANDOM_SEED):
    """
    按类别分层划分训练集、验证集、测试集。
    """
    random.seed(seed)

    class_0 = [f for f in file_list if f[1] == 0]
    class_1 = [f for f in file_list if f[1] == 1]

    random.shuffle(class_0)
    random.shuffle(class_1)

    def split_class(data):
        n = len(data)
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))
        return data[:train_end], data[train_end:val_end], data[val_end:]

    train_0, val_0, test_0 = split_class(class_0)
    train_1, val_1, test_1 = split_class(class_1)

    train_list = train_0 + train_1
    val_list = val_0 + val_1
    test_list = test_0 + test_1

    random.shuffle(train_list)
    random.shuffle(val_list)
    random.shuffle(test_list)

    return train_list, val_list, test_list


def get_transforms(mode='train'):
    """
    获取分类训练/评估所需的数据变换。
    """
    if mode == 'train':
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    else:  # val or test
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])


def get_ssl_transforms():
    """
    获取自监督学习的数据增强（更强的增强）
    """
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.2, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomApply([
            transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)
        ], p=0.8),
        transforms.RandomGrayscale(p=0.2),
        transforms.RandomApply([
            transforms.GaussianBlur(kernel_size=23, sigma=(0.1, 2.0))
        ], p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    train_list, val_list, test_list = split_dataset(file_list)
    print(f"\n划分后:")
    print(f"  训练集: {len(train_list)}")
    print(f"  验证集: {len(val_list)}")
    print(f"  测试集: {len(test_list)}")
