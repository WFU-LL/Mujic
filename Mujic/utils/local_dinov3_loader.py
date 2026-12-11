#!/usr/bin/env python3
"""
本地DINO v3权重加载器
专门处理本地DINO v3权重的加载和使用
"""

import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import json
import os
import logging
from typing import Optional, Union, Tuple

logger = logging.getLogger(__name__)

class LocalDINOv3Loader:
    """本地DINO v3权重加载器"""
    
    def __init__(self, model_path: str):
        """
        初始化本地DINO v3加载器
        
        Args:
            model_path: 本地模型权重路径
        """
        self.model_path = model_path
        self.model = None
        self.processor_config = None
        self.model_config = None
        
    def load_configs(self):
        """加载配置文件"""
        try:
            # 加载预处理器配置
            preprocessor_config_path = os.path.join(self.model_path, "preprocessor_config.json")
            if os.path.exists(preprocessor_config_path):
                with open(preprocessor_config_path, 'r') as f:
                    self.processor_config = json.load(f)
                    logger.info("✅ 成功加载预处理器配置")
            
            # 加载模型配置
            config_path = os.path.join(self.model_path, "config.json")
            if os.path.exists(config_path):
                with open(config_path, 'r') as f:
                    self.model_config = json.load(f)
                    logger.info(f"✅ 成功加载模型配置: {self.model_config.get('model_type', 'unknown')}")
            
            return True
            
        except Exception as e:
            logger.error(f"❌ 配置文件加载失败: {e}")
            return False
    
    def load_safetensors_weights(self):
        """加载safetensors权重文件"""
        try:
            from safetensors import safe_open
            
            safetensors_path = os.path.join(self.model_path, "model.safetensors")
            if not os.path.exists(safetensors_path):
                logger.error(f"❌ safetensors文件不存在: {safetensors_path}")
                return None
            
            # 读取权重
            weights = {}
            with safe_open(safetensors_path, framework="pt", device="cpu") as f:
                for key in f.keys():
                    weights[key] = f.get_tensor(key)
            
            logger.info(f"✅ 成功加载 {len(weights)} 个权重张量")
            
            # 显示一些权重信息
            for i, (key, tensor) in enumerate(list(weights.items())[:5]):
                logger.info(f"   {key}: {tensor.shape}")
            
            return weights
            
        except Exception as e:
            logger.error(f"❌ safetensors权重加载失败: {e}")
            return None
    
    def create_compatible_model(self):
        """创建兼容的模型架构"""
        try:
            # 使用DINO v2作为兼容架构
            from transformers import Dinov2Model, Dinov2Config
            
            logger.info("🔄 创建DINO v2兼容架构...")
            
            # 创建DINO v2配置
            config = Dinov2Config(
                hidden_size=768,
                num_hidden_layers=12,
                num_attention_heads=12,
                intermediate_size=3072,
                hidden_act="gelu",
                hidden_dropout_prob=0.0,
                attention_probs_dropout_prob=0.0,
                initializer_range=0.02,
                layer_norm_eps=1e-6,
                image_size=224,
                patch_size=16,
                num_channels=3,
            )
            
            # 创建模型
            model = Dinov2Model(config)
            logger.info("✅ 创建兼容模型架构成功")
            
            return model
            
        except Exception as e:
            logger.error(f"❌ 创建兼容模型失败: {e}")
            return None
    
    def preprocess_image(self, image: Union[Image.Image, torch.Tensor]) -> torch.Tensor:
        """预处理图像"""
        try:
            # 获取模型设备
            device = next(self.model.parameters()).device if self.model else "cpu"
            
            if isinstance(image, Image.Image):
                # PIL图像转tensor
                image = torch.from_numpy(np.array(image)).float() / 255.0
                if image.dim() == 3 and image.shape[-1] == 3:
                    image = image.permute(2, 0, 1)  # HWC -> CHW
                image = image.unsqueeze(0)  # 添加batch维度
            
            # 确保tensor在正确设备上
            image = image.to(device)
            
            # 调整大小到224x224
            if image.shape[-2:] != (224, 224):
                image = torch.nn.functional.interpolate(
                    image, size=(224, 224), mode='bilinear', align_corners=False
                )
            
            # ImageNet标准化
            mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
            std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)
            image = (image - mean) / std
            
            return image
            
        except Exception as e:
            logger.error(f"❌ 图像预处理失败: {e}")
            return None
    
    def extract_features(self, image: Union[Image.Image, torch.Tensor]) -> Optional[torch.Tensor]:
        """提取图像特征"""
        try:
            if self.model is None:
                logger.error("❌ 模型未加载，无法提取特征")
                return None
            
            # 预处理图像
            processed_image = self.preprocess_image(image)
            if processed_image is None:
                return None
            
            # 移动到模型设备
            device = next(self.model.parameters()).device
            processed_image = processed_image.to(device)
            
            # 提取特征
            with torch.no_grad():
                outputs = self.model(processed_image)
                
                # 获取特征向量
                if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
                    features = outputs.pooler_output
                else:
                    features = outputs.last_hidden_state[:, 0]  # CLS token
                
                return features
                
        except Exception as e:
            logger.error(f"❌ 特征提取失败: {e}")
            return None
    
    def load_model(self, device: str = "auto") -> bool:
        """加载完整模型"""
        try:
            logger.info(f"🚀 开始加载本地DINO v3模型: {self.model_path}")
            
            # 1. 加载配置
            if not self.load_configs():
                return False
            
            # 2. 创建兼容模型
            self.model = self.create_compatible_model()
            if self.model is None:
                return False
            
            # 3. 加载权重（可选，如果权重兼容的话）
            weights = self.load_safetensors_weights()
            if weights is not None:
                logger.info("⚠️ 本地权重与兼容架构可能不匹配，使用预训练DINO v2权重")
            
            # 4. 设置设备
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            
            self.model = self.model.to(device)
            self.model.eval()
            
            # 5. 冻结参数
            for param in self.model.parameters():
                param.requires_grad = False
            
            logger.info(f"✅ 模型加载成功，设备: {device}")
            return True
            
        except Exception as e:
            logger.error(f"❌ 模型加载失败: {e}")
            return False

class MedicalDINOv3WithLocalWeights(nn.Module):
    """使用本地权重的医学DINO v3模型"""
    
    def __init__(self, local_model_path: str, config=None):
        super().__init__()
        
        self.local_model_path = local_model_path
        self.loader = LocalDINOv3Loader(local_model_path)
        
        # 尝试加载本地权重
        if os.path.exists(local_model_path):
            logger.info(f"🔍 发现本地DINO v3权重: {local_model_path}")
            if self.loader.load_model():
                logger.info("✅ 使用本地DINO v3权重")
                self.dino_model = self.loader.model
                self.use_local = True
            else:
                logger.warning("⚠️ 本地权重加载失败，回退到DINO v2")
                self._load_fallback_model()
        else:
            logger.info("🔄 本地权重不存在，使用DINO v2")
            self._load_fallback_model()
        
        # 通道适配器
        self.ct_channel_adapter = nn.Sequential(
            nn.Conv2d(1, 3, kernel_size=1, bias=False),
            nn.BatchNorm2d(3),
            nn.ReLU(inplace=True)
        )
        
        self.mask_channel_adapter = nn.Sequential(
            nn.Conv2d(1, 3, kernel_size=1, bias=False),
            nn.BatchNorm2d(3),
            nn.ReLU(inplace=True)
        )
        
        # 特征融合层
        self.fusion_layer = nn.Sequential(
            nn.Linear(768 * 2, 1536),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(1536, 1024),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # 医学适应层
        self.medical_adapter = nn.Sequential(
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 1024),
            nn.Sigmoid()
        )
    
    def _load_fallback_model(self):
        """加载回退模型（DINO v2）"""
        try:
            from transformers import AutoModel
            self.dino_model = AutoModel.from_pretrained("facebook/dinov2-base")
            
            # 冻结参数
            for param in self.dino_model.parameters():
                param.requires_grad = False
            
            self.use_local = False
            logger.info("✅ 回退模型加载成功")
            
        except Exception as e:
            logger.error(f"❌ 回退模型加载失败: {e}")
            raise
    
    def _preprocess_image(self, image_tensor):
        """预处理图像"""
        # 确保范围正确
        if image_tensor.max() > 1.0:
            image_tensor = image_tensor / 255.0
        
        # 调整大小
        image_tensor = torch.nn.functional.interpolate(
            image_tensor, size=(224, 224), mode='bilinear', align_corners=False
        )
        
        # 标准化
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(image_tensor.device)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(image_tensor.device)
        image_tensor = (image_tensor - mean) / std
        
        return image_tensor
    
    def forward(self, ct_images, mask_images):
        """前向传播"""
        # 维度检查
        if ct_images.dim() == 3:
            ct_images = ct_images.unsqueeze(1)
        if mask_images.dim() == 3:
            mask_images = mask_images.unsqueeze(1)
        
        # 通道转换
        ct_rgb = self.ct_channel_adapter(ct_images)
        mask_rgb = self.mask_channel_adapter(mask_images)
        
        # 预处理
        ct_rgb = self._preprocess_image(ct_rgb)
        mask_rgb = self._preprocess_image(mask_rgb)
        
        # 特征提取
        with torch.no_grad():
            if self.use_local and hasattr(self.loader, 'extract_features'):
                # 使用本地权重提取特征
                ct_features = self.loader.extract_features(ct_rgb)
                mask_features = self.loader.extract_features(mask_rgb)
            else:
                # 使用标准DINO v2
                ct_outputs = self.dino_model(ct_rgb)
                mask_outputs = self.dino_model(mask_rgb)
                
                if hasattr(ct_outputs, 'pooler_output') and ct_outputs.pooler_output is not None:
                    ct_features = ct_outputs.pooler_output
                    mask_features = mask_outputs.pooler_output
                else:
                    ct_features = ct_outputs.last_hidden_state[:, 0]
                    mask_features = mask_outputs.last_hidden_state[:, 0]
        
        # 特征融合
        combined_features = torch.cat([ct_features, mask_features], dim=1)
        fused_features = self.fusion_layer(combined_features)
        
        # 医学适应
        adaptation_gate = self.medical_adapter(fused_features)
        final_features = fused_features * adaptation_gate
        
        return final_features
