# utils/transforms.py
import torch
from torchvision import transforms
from config import config

def get_train_transforms():
    """
    定义训练时的图像数据增强策略，增强强度更高，包含几何变换和颜色抖动。
    """
    return transforms.Compose([
        transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.RandomResizedCrop(config.IMAGE_SIZE, scale=(0.8, 1.2)),
        transforms.RandomRotation(15),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(p=0.1),  # 医学图像可能需要垂直翻转
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485], std=[0.229]),
        transforms.RandomErasing(p=0.2)  # 随机擦除，模拟遮挡
    ])

def get_val_transforms():
    """
    定义验证时的图像预处理策略，仅包含基本的尺寸调整和标准化。
    """
    return transforms.Compose([
        transforms.Resize(config.IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485], std=[0.229])
    ])

def get_test_transforms():
    """
    测试时的预处理策略，与验证时相同。
    """
    return get_val_transforms()

class MixupTransform:
    """
    Mixup数据增强策略: 对两张图像及其标签进行线性混合。
    """
    def __init__(self, alpha=0.2):
        self.alpha = alpha
        
    def __call__(self, batch):
        """
        对批次数据应用Mixup增强
        
        Args:
            batch: 字典形式的批次数据，包含'image', 'label'等
            
        Returns:
            增强后的批次数据
        """
        if self.alpha <= 0:
            return batch
            
        batch_size = batch['image'].size(0)
        indices = torch.randperm(batch_size)
        
        # 生成混合权重
        lam = torch.distributions.Beta(self.alpha, self.alpha).sample().to(batch['image'].device)
        
        # 混合图像
        mixed_images = lam * batch['image'] + (1 - lam) * batch['image'][indices]
        
        # 对于标签，我们保留原始标签和混合标签
        batch['mixed_image'] = mixed_images
        batch['mixed_indices'] = indices
        batch['mixed_lam'] = lam
        
        return batch
    
    @staticmethod
    def mixup_criterion(criterion, pred, y_a, y_b, lam):
        """
        Mixup损失函数
        
        Args:
            criterion: 原始损失函数
            pred: 模型预测
            y_a: 原始标签
            y_b: 混合标签
            lam: 混合权重
            
        Returns:
            混合损失
        """
        return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b) 