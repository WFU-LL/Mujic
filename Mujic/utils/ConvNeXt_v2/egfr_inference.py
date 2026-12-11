#!/usr/bin/env python3
"""
EGFR 病理图像分类推理模块
可直接复制到其他项目使用

使用方法:
    from egfr_inference import EGFRClassifier
    
    # 初始化
    classifier = EGFRClassifier(
        checkpoint_path='path/to/checkpoint-best.pth',
        device='cuda:0'
    )
    
    # 单张图片推理
    result = classifier.predict('path/to/image.jpg')
    print(f"预测类别: {result['class']}, 置信度: {result['confidence']:.2%}")
    
    # 批量推理
    results = classifier.predict_batch(['img1.jpg', 'img2.jpg'])
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from typing import List, Dict, Union, Optional
import numpy as np

# 导入模型定义
from .convnextv2_model import convnextv2_large, convnextv2_huge, convnextv2_base


class EGFRClassifier:
    """
    EGFR 病理图像分类器
    
    支持 5 类分类任务
    """
    
    # 类别名称映射
    CLASS_NAMES = {
        0: 'Class_0',
        1: 'Class_1', 
        2: 'Class_2',
        3: 'Class_3',
        4: 'Class_4'
    }
    
    def __init__(
        self,
        checkpoint_path: str,
        model_type: str = 'convnextv2_large',
        num_classes: int = 5,
        input_size: int = 384,
        device: str = 'cuda:0',
        use_head_dropout: bool = True,
        head_dropout_rate: float = 0.4
    ):
        """
        初始化分类器
        
        Args:
            checkpoint_path: 训练好的权重文件路径
            model_type: 模型类型 ('convnextv2_large', 'convnextv2_huge', 'convnextv2_base')
            num_classes: 类别数量
            input_size: 输入图像尺寸
            device: 推理设备
            use_head_dropout: 是否使用带Dropout的分类头（需要与训练时一致）
            head_dropout_rate: Dropout rate
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.input_size = input_size
        self.num_classes = num_classes
        
        # 创建模型
        print(f"创建模型: {model_type}")
        if model_type == 'convnextv2_huge':
            self.model = convnextv2_huge(num_classes=num_classes)
        elif model_type == 'convnextv2_base':
            self.model = convnextv2_base(num_classes=num_classes)
        else:
            self.model = convnextv2_large(num_classes=num_classes)
        
        # 如果训练时使用了head_dropout，需要替换head结构
        if use_head_dropout and head_dropout_rate > 0:
            in_features = self.model.head.in_features
            out_features = self.model.head.out_features
            self.model.head = nn.Sequential(
                nn.Dropout(p=head_dropout_rate),
                nn.Linear(in_features, out_features)
            )
            print(f"使用带Dropout的分类头 (rate={head_dropout_rate})")
        
        # 加载权重
        self._load_checkpoint(checkpoint_path)
        
        # 移动到设备
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # 创建预处理
        self.transform = self._build_transform()
        
        print(f"模型加载完成，设备: {self.device}")
    
    def _load_checkpoint(self, checkpoint_path: str):
        """加载checkpoint"""
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"权重文件不存在: {checkpoint_path}")
        
        print(f"加载权重: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        
        # 尝试不同的checkpoint格式
        if 'model' in checkpoint:
            state_dict = checkpoint['model']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        elif 'model_ema' in checkpoint:
            # 优先使用EMA权重
            state_dict = checkpoint['model_ema']
            print("使用EMA权重")
        else:
            state_dict = checkpoint
        
        # 处理可能的key前缀
        if any(k.startswith('module.') for k in state_dict.keys()):
            state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        
        # 加载权重
        msg = self.model.load_state_dict(state_dict, strict=False)
        if msg.missing_keys:
            print(f"缺失的keys: {msg.missing_keys}")
        if msg.unexpected_keys:
            print(f"意外的keys: {msg.unexpected_keys}")
        
        # 打印训练信息
        if 'epoch' in checkpoint:
            print(f"训练epoch: {checkpoint['epoch']}")
        if 'best_acc' in checkpoint:
            print(f"最佳准确率: {checkpoint['best_acc']:.2%}")
    
    def _build_transform(self) -> transforms.Compose:
        """构建预处理pipeline"""
        return transforms.Compose([
            transforms.Resize((self.input_size, self.input_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    def preprocess(self, image: Union[str, Image.Image, np.ndarray]) -> torch.Tensor:
        """
        预处理单张图片
        
        Args:
            image: 图片路径、PIL Image或numpy array
            
        Returns:
            预处理后的tensor [1, 3, H, W]
        """
        if isinstance(image, str):
            image = Image.open(image).convert('RGB')
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(image).convert('RGB')
        elif isinstance(image, Image.Image):
            image = image.convert('RGB')
        else:
            raise TypeError(f"不支持的图片类型: {type(image)}")
        
        tensor = self.transform(image)
        return tensor.unsqueeze(0)  # 添加batch维度
    
    @torch.no_grad()
    def predict(
        self, 
        image: Union[str, Image.Image, np.ndarray],
        return_probs: bool = False
    ) -> Dict:
        """
        对单张图片进行预测
        
        Args:
            image: 图片路径、PIL Image或numpy array
            return_probs: 是否返回所有类别的概率
            
        Returns:
            预测结果字典:
            {
                'class': 预测类别索引,
                'class_name': 预测类别名称,
                'confidence': 预测置信度,
                'probs': (可选) 所有类别的概率
            }
        """
        # 预处理
        input_tensor = self.preprocess(image).to(self.device)
        
        # 推理
        logits = self.model(input_tensor)
        probs = F.softmax(logits, dim=1)
        
        # 获取预测结果
        confidence, pred_class = probs.max(dim=1)
        pred_class = pred_class.item()
        confidence = confidence.item()
        
        result = {
            'class': pred_class,
            'class_name': self.CLASS_NAMES.get(pred_class, f'Class_{pred_class}'),
            'confidence': confidence
        }
        
        if return_probs:
            result['probs'] = probs.cpu().numpy()[0]
        
        return result
    
    @torch.no_grad()
    def predict_batch(
        self,
        images: List[Union[str, Image.Image, np.ndarray]],
        batch_size: int = 16,
        return_probs: bool = False
    ) -> List[Dict]:
        """
        批量预测
        
        Args:
            images: 图片列表
            batch_size: 批次大小
            return_probs: 是否返回所有类别的概率
            
        Returns:
            预测结果列表
        """
        results = []
        
        for i in range(0, len(images), batch_size):
            batch_images = images[i:i + batch_size]
            
            # 预处理批次
            batch_tensors = []
            for img in batch_images:
                tensor = self.preprocess(img)
                batch_tensors.append(tensor)
            
            batch_tensor = torch.cat(batch_tensors, dim=0).to(self.device)
            
            # 推理
            logits = self.model(batch_tensor)
            probs = F.softmax(logits, dim=1)
            
            # 处理每个结果
            confidences, pred_classes = probs.max(dim=1)
            
            for j in range(len(batch_images)):
                pred_class = pred_classes[j].item()
                confidence = confidences[j].item()
                
                result = {
                    'class': pred_class,
                    'class_name': self.CLASS_NAMES.get(pred_class, f'Class_{pred_class}'),
                    'confidence': confidence
                }
                
                if return_probs:
                    result['probs'] = probs[j].cpu().numpy()
                
                results.append(result)
        
        return results
    
    def get_features(self, image: Union[str, Image.Image, np.ndarray]) -> np.ndarray:
        """
        获取图片的特征向量（分类前的特征）
        
        Args:
            image: 图片路径、PIL Image或numpy array
            
        Returns:
            特征向量 numpy array
        """
        with torch.no_grad():
            input_tensor = self.preprocess(image).to(self.device)
            features = self.model.forward_features(input_tensor)
            return features.cpu().numpy()[0]


def load_classifier(
    checkpoint_path: str,
    device: str = 'cuda:0',
    **kwargs
) -> EGFRClassifier:
    """
    便捷函数：加载分类器
    
    Args:
        checkpoint_path: 权重文件路径
        device: 设备
        **kwargs: 其他参数传递给EGFRClassifier
        
    Returns:
        EGFRClassifier实例
    """
    return EGFRClassifier(checkpoint_path=checkpoint_path, device=device, **kwargs)


# 简单的推理函数（不需要实例化类）
def quick_predict(
    image_path: str,
    checkpoint_path: str,
    device: str = 'cuda:0'
) -> Dict:
    """
    快速推理函数（一次性使用）
    
    Args:
        image_path: 图片路径
        checkpoint_path: 权重文件路径
        device: 设备
        
    Returns:
        预测结果
    """
    classifier = EGFRClassifier(checkpoint_path=checkpoint_path, device=device)
    return classifier.predict(image_path)

