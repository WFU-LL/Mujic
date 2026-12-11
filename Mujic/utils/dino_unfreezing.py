#!/usr/bin/env python3
"""
DINO v3灵活解冻策略实现
"""

import torch
import torch.nn as nn
import logging
from typing import Optional, List

logger = logging.getLogger(__name__)

class DINOUnfreezingManager:
    """DINO v3解冻管理器"""
    
    def __init__(self, dino_model, total_layers: int = 12):
        self.dino_model = dino_model
        self.total_layers = total_layers
        self.currently_unfrozen_layers = 0
        
    def freeze_all_layers(self):
        """完全冻结所有DINO层"""
        for param in self.dino_model.parameters():
            param.requires_grad = False
        self.currently_unfrozen_layers = 0
        logger.info("🔒 DINO v3完全冻结")
        
    def unfreeze_last_n_layers(self, n_layers: int, lr_scale: float = 0.1):
        """
        解冻最后n层
        
        Args:
            n_layers: 解冻层数
            lr_scale: 解冻层的学习率缩放因子
        """
        if n_layers <= 0 or n_layers > self.total_layers:
            raise ValueError(f"n_layers必须在1-{self.total_layers}之间")
            
        # 先冻结所有层
        self.freeze_all_layers()
        
        # 解冻最后n层
        unfrozen_params = 0
        total_params = 0
        
        # 访问DINO的layer属性
        if hasattr(self.dino_model, 'layer'):
            layers = self.dino_model.layer
            start_layer = max(0, len(layers) - n_layers)
            
            for i in range(start_layer, len(layers)):
                layer = layers[i]
                for param in layer.parameters():
                    param.requires_grad = True
                    unfrozen_params += param.numel()
                    
        # 统计总参数
        for param in self.dino_model.parameters():
            total_params += param.numel()
            
        self.currently_unfrozen_layers = n_layers
        unfrozen_ratio = (unfrozen_params / total_params) * 100
        
        logger.info(f"🔓 解冻DINO v3最后{n_layers}层")
        logger.info(f"📊 解冻参数: {unfrozen_params:,} ({unfrozen_ratio:.1f}%)")
        
        return unfrozen_params, unfrozen_ratio
        
    def get_unfrozen_parameters(self):
        """获取解冻的参数列表"""
        unfrozen_params = []
        for param in self.dino_model.parameters():
            if param.requires_grad:
                unfrozen_params.append(param)
        return unfrozen_params
        
    def create_parameter_groups(self, base_lr: float, unfrozen_lr_scale: float = 0.1):
        """
        创建不同学习率的参数组
        
        Args:
            base_lr: 基础学习率
            unfrozen_lr_scale: 解冻层学习率缩放
            
        Returns:
            参数组列表
        """
        frozen_params = []
        unfrozen_params = []
        
        for param in self.dino_model.parameters():
            if param.requires_grad:
                unfrozen_params.append(param)
            else:
                frozen_params.append(param)
                
        param_groups = []
        
        # 解冻层使用较小学习率
        if unfrozen_params:
            param_groups.append({
                'params': unfrozen_params,
                'lr': base_lr * unfrozen_lr_scale,
                'name': 'dino_unfrozen'
            })
            
        return param_groups

def modify_medical_dino_for_unfreezing(medical_dino_instance, unfreeze_layers: int = 0):
    """
    修改MedicalDINOv3实例以支持部分解冻
    
    Args:
        medical_dino_instance: MedicalDINOv3实例
        unfreeze_layers: 要解冻的层数 (0=完全冻结)
    """
    if not hasattr(medical_dino_instance, 'dino_model'):
        raise ValueError("MedicalDINOv3实例缺少dino_model属性")
        
    # 创建解冻管理器
    unfreezing_manager = DINOUnfreezingManager(medical_dino_instance.dino_model)
    
    if unfreeze_layers > 0:
        # 解冻指定层数
        unfrozen_params, unfrozen_ratio = unfreezing_manager.unfreeze_last_n_layers(unfreeze_layers)
        
        # 修改forward方法，解冻层不使用torch.no_grad()
        original_forward = medical_dino_instance.forward
        
        def modified_forward(ct_images, mask_images, overlay_images=None):
            """支持Overlay输入的修改版forward方法"""
            # 确保输入维度正确
            if ct_images.dim() == 3:
                ct_images = ct_images.unsqueeze(1)
            if mask_images.dim() == 3:
                mask_images = mask_images.unsqueeze(1)
            
            batch_size = ct_images.size(0)
            
            # 🚀 早期融合：在输入层面结合CT和mask信息
            # 1. 生成病灶区域CT (CT * Mask)
            masked_ct = ct_images * (mask_images > 0.5).float()
            
            # 2. 生成背景区域CT (CT * (1-Mask))
            background_ct = ct_images * (mask_images <= 0.5).float()
            
            # 3. 🆕 处理Overlay图像（带红色病灶标注）
            if overlay_images is not None:
                # 确保overlay是3通道
                if overlay_images.dim() == 3:
                    overlay_images = overlay_images.unsqueeze(0)
                if overlay_images.size(1) == 1:
                    overlay_images = overlay_images.repeat(1, 3, 1, 1)
                
                # 调整overlay大小匹配CT
                if overlay_images.shape[2:] != ct_images.shape[2:]:
                    import torch.nn.functional as F
                    overlay_images = F.interpolate(
                        overlay_images, 
                        size=ct_images.shape[2:], 
                        mode='bilinear', 
                        align_corners=False
                    )
                
                # 🆕 提取病灶区域attention权重（基于红色标注）
                lesion_attention = medical_dino_instance.overlay_processor(overlay_images)  # [batch, 1, H, W]
                
                # 🆕 使用attention加权原始CT
                attention_weighted_ct = ct_images * lesion_attention
            else:
                # 没有overlay时，使用mask作为attention
                overlay_images = ct_images.repeat(1, 3, 1, 1)  # 复制灰度为RGB
                attention_weighted_ct = masked_ct  # 使用mask加权的CT
            
            # 4. 🆕 7通道早期融合输入 [batch, 7, H, W]
            early_fused_input = torch.cat([
                ct_images,          # 原始CT - 提供完整解剖结构
                masked_ct,          # 病灶区域 - 突出肿瘤特征
                background_ct,      # 背景区域 - 提供对比信息
                mask_images,        # 掩码信息 - 提供空间定位
                overlay_images      # 🆕 RGB带标注图像 - 病灶可视化
            ], dim=1)
            
            # 5. 通过早期融合适配器转换为3通道
            fused_rgb = medical_dino_instance.early_fusion_adapter(early_fused_input)  # [batch, 3, H, W]
            
            # 6. 预处理到DINO标准输入
            # 修正: Adapter输出的是特征图，直接应用ImageNet Normalize会导致分布偏移
            # 改为 Sigmoid + 弱归一化，让Adapter自己学习如何匹配DINO输入
            import torch.nn.functional as F
            
            # 调整大小到224x224 (DINO v3标准输入尺寸)
            fused_rgb_resized = F.interpolate(
                fused_rgb, 
                size=(224, 224), 
                mode='bilinear', 
                align_corners=False
            )
            
            # 仅做简单的范围约束 [0, 1]
            fused_rgb_processed = torch.sigmoid(fused_rgb_resized)
            
            # 稍微归一化一下以配合DINO预训练分布，但不强求ImageNet精确均值
            mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(fused_rgb.device)
            std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(fused_rgb.device)
            fused_rgb_processed = (fused_rgb_processed - mean) / std
            
            # 7. 🔥 单次DINO v3特征提取 - 支持解冻层训练
            if unfreeze_layers > 0:
                # 有解冻层，允许梯度传播
                fused_outputs = medical_dino_instance.dino_model(fused_rgb_processed)
            else:
                # 完全冻结，使用no_grad
                with torch.no_grad():
                    fused_outputs = medical_dino_instance.dino_model(fused_rgb_processed)
            
            # 获取特征 [batch, 768]
            if hasattr(fused_outputs, 'pooler_output') and fused_outputs.pooler_output is not None:
                fused_features = fused_outputs.pooler_output
            else:
                fused_features = fused_outputs.last_hidden_state[:, 0]  # CLS token
            
            # 8. 特征增强 - 这部分参与训练
            enhanced_features = medical_dino_instance.fusion_layer(fused_features)  # [batch, 1024]
            
            # 9. 医学领域适应 - 这部分参与训练
            adaptation_gate = medical_dino_instance.medical_adapter(enhanced_features)  # [batch, 1024]
            final_features = enhanced_features * adaptation_gate  # 门控融合
            
            return final_features  # [batch, 1024]
        
        # 替换forward方法
        medical_dino_instance.forward = modified_forward
        medical_dino_instance.unfreezing_manager = unfreezing_manager
        
        logger.info(f"✅ MedicalDINOv3已配置为解冻最后{unfreeze_layers}层")
        
    else:
        # 完全冻结
        unfreezing_manager.freeze_all_layers()
        medical_dino_instance.unfreezing_manager = unfreezing_manager
        logger.info("✅ MedicalDINOv3保持完全冻结")
        
    return medical_dino_instance

if __name__ == "__main__":
    print("🧬 DINO v3解冻策略模块")
    print("使用方法:")
    print("1. modify_medical_dino_for_unfreezing(model, unfreeze_layers=2)")
    print("2. 在optimizer中使用不同学习率的参数组")
