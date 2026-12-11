# config/settings.py
"""
全局配置设置，这些设置可以在不同环境中被覆盖。
"""

# 数据集配置
DATASET_CONFIG = {
    "train_ratio": 0.8,  # 训练集比例
    "val_ratio": 0.1,    # 验证集比例
    "test_ratio": 0.1,   # 测试集比例
    "random_seed": 42,   # 随机种子
}

# 模型训练配置
TRAINING_CONFIG = {
    "early_stopping": True,  # 是否使用早停
    "checkpoint_freq": 1,    # 每多少个epoch保存一次检查点
    "mixed_precision": True, # 是否使用混合精度训练
    "gradient_accumulation_steps": 1,  # 梯度累积步数
}

# 日志配置
LOGGING_CONFIG = {
    "log_level": "INFO",
    "use_tensorboard": True,
    "use_wandb": False,
    "wandb_project": "multimodal-cancer-model",
}

# 部署配置
DEPLOYMENT_CONFIG = {
    "export_formats": ["torchscript", "onnx"],
    "inference_batch_size": 16,
    "enable_quantization": False,
    "rest_api_port": 8000,
}

# 数据增强配置
AUGMENTATION_CONFIG = {
    "enable_mixup": False,
    "mixup_alpha": 0.2,
    "enable_cutmix": False,
    "cutmix_alpha": 1.0,
    "enable_strong_aug": True,
    "random_erasing_prob": 0.25,
}