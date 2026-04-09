# -*- coding: utf-8 -*-
"""
基于 MAE 的新生儿 PPHN 胸片二分类配置。
"""
import os
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "finish")

CONTROL_DIR = os.path.join(DATA_DIR, "control")
PPHN_DIR = os.path.join(DATA_DIR, "pphn")

CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")

IMAGE_SIZE = 224
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
RANDOM_SEED = 42

MAE_MODEL = "vit_base_patch16"
MAE_MASK_RATIO = 0.75
NUM_CLASSES = 2

FT_EPOCHS = 50
FT_BATCH_SIZE = 16
FT_LR = 1e-4
FT_WEIGHT_DECAY = 1e-4
FREEZE_BACKBONE = True
UNFREEZE_EPOCH = 20

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_WORKERS = 0 if os.name == "nt" else 4

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
