# utils/__init__.py
import json
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Tuple
from torchvision import transforms
from sklearn.preprocessing import StandardScaler
from config import config

# 导入GraphRAGRetriever，而不是重新实现
from utils.graph import GraphRAGRetriever

def get_train_transforms() -> transforms.Compose:
    """
    定义训练时的图像数据增强策略。
    """
    return transforms.Compose([
        transforms.RandomResizedCrop(config.IMAGE_SIZE, scale=(0.8, 1.2)),
        transforms.RandomRotation(15),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485], std=[0.229])
    ])

def get_val_transforms() -> transforms.Compose:
    """
    定义验证时的图像预处理策略。
    """
    return transforms.Compose([
        transforms.Resize(config.IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485], std=[0.229])
    ])

def process_clinical_features(row: pd.Series) -> str:
    """
    将临床特征（数值型和类别型）标准化并转换为文本描述。
    """
    numeric_features: List[str] = []
    categorical_features: List[str] = []
    
    # 数值型特征：这里假设列名为 "age", "bmi", "tumor_size"
    numeric_cols = ["age", "bmi", "tumor_size"]
    try:
        numeric_vals = row[numeric_cols].values.astype(float).reshape(1, -1)
        scaler = StandardScaler()
        scaled_vals = scaler.fit_transform(numeric_vals)
        numeric_features = [f"{col}: {val:.2f}" for col, val in zip(numeric_cols, scaled_vals[0])]
    except Exception as e:
        print(f"Error processing numeric features: {e}")
    
    # 类别型特征：例如 "gender", "smoking_status", "family_history"
    categorical_cols = ["gender", "smoking_status", "family_history"]
    for col in categorical_cols:
        try:
            categorical_features.append(f"{col}: {row[col]}")
        except Exception as e:
            print(f"Error processing categorical feature {col}: {e}")
    
    return " | ".join(numeric_features + categorical_features) 