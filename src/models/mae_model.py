# -*- coding: utf-8 -*-
"""
MAE 分类模型定义。
"""
import os
import sys

import torch
import torch.nn as nn
import torchvision.models as models
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config import MAE_MODEL, NUM_CLASSES


class MAEEncoder(nn.Module):
    """
    使用 torchvision ViT 作为编码器。
    """

    def __init__(self, model_name=MAE_MODEL):
        super().__init__()

        print("加载 MAE 编码器...")
        if "large" in model_name.lower():
            print("  使用 ViT-Large (torchvision)")
            self.vit = models.vit_l_16(weights=models.ViT_L_16_Weights.IMAGENET1K_V1)
            self.feature_dim = 1024
        else:
            print("  使用 ViT-Base (torchvision)")
            self.vit = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
            self.feature_dim = 768

        self.vit.heads = nn.Identity()

        print(f"  特征维度: {self.feature_dim}")

    def forward(self, x):
        return self.vit(x)


class MAEClassifier(nn.Module):
    """
    MAE 编码器 + 二分类头。
    """

    def __init__(self, model_name=MAE_MODEL, num_classes=NUM_CLASSES, freeze_backbone=True, dropout=0.3):
        super().__init__()

        self.encoder = MAEEncoder(model_name)
        self.feature_dim = self.encoder.feature_dim
        self._freeze_backbone = freeze_backbone

        if freeze_backbone:
            self.freeze_backbone()

        self.classifier = nn.Sequential(
            nn.LayerNorm(self.feature_dim),
            nn.Dropout(dropout),
            nn.Linear(self.feature_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )
        self._init_classifier()
    
    def _init_classifier(self):
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def freeze_backbone(self):
        for param in self.encoder.parameters():
            param.requires_grad = False
        self._freeze_backbone = True
        print("  MAE Backbone 已冻结")

    def unfreeze_backbone(self):
        for param in self.encoder.parameters():
            param.requires_grad = True
        self._freeze_backbone = False
        print("  MAE Backbone 已解冻")

    def get_features(self, x):
        if self._freeze_backbone:
            with torch.no_grad():
                features = self.encoder(x)
        else:
            features = self.encoder(x)
        return features
    
    def forward(self, x):
        features = self.get_features(x)
        logits = self.classifier(features)
        return logits
