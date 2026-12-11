import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer, AutoImageProcessor, Dinov2Model, Dinov2Config
from peft import LoraConfig, get_peft_model
from typing import Dict, Any, Tuple, Optional
import logging
import torch.nn.functional as F
import torchvision.transforms as transforms
import json
import os
from safetensors import safe_open

# 设置logger
logger = logging.getLogger(__name__)

class MedicalDINOv3(nn.Module):
    """基于DINO v3的医学图像处理器 - 使用本地权重，支持Overlay病灶标注"""
    def __init__(self, config=None):
        super().__init__()
        logger.info("🚀 初始化本地DINO v3医学图像编码器 - 早期融合版本 + Overlay支持...")
        
        # 使用本地DINO v3权重路径
        self.local_model_path = "/home/a4201/checkpoints/dinov3-vitb16-pretrain-lvd1689m"
        
        try:
            # 使用本地DINO v3权重 - 仅加载模型，不加载处理器
            logger.info(f"正在加载本地DINO v3模型: {self.local_model_path}")
            
            # 尝试直接加载
            try:
                self.dino_model = AutoModel.from_pretrained(self.local_model_path)
                logger.info("✅ 本地DINO v3模型加载成功 (AutoModel)")
            except Exception as load_err:
                logger.warning(f"⚠️ AutoModel加载失败，尝试手动加载兼容模式: {load_err}")
                
                # 手动加载逻辑: 视为DINOv2
                config_path = os.path.join(self.local_model_path, "config.json")
                safetensors_path = os.path.join(self.local_model_path, "model.safetensors")
                
                if os.path.exists(config_path) and os.path.exists(safetensors_path):
                    with open(config_path, 'r') as f:
                        model_config_dict = json.load(f)
                    
                    # 强制转换为dinov2类型以兼容transformers库
                    model_config_dict['model_type'] = 'dinov2'
                    dinov2_config = Dinov2Config.from_dict(model_config_dict)
                    
                    self.dino_model = Dinov2Model(dinov2_config)
                    logger.info("✅ 创建DINOv2兼容模型架构成功")
                    
                    # 加载权重
                    weights = {}
                    with safe_open(safetensors_path, framework="pt", device="cpu") as f:
                        for key in f.keys():
                            weights[key] = f.get_tensor(key)
                    
                    # 🔧 修复维度不匹配问题
                    if 'embeddings.mask_token' in weights:
                        if weights['embeddings.mask_token'].shape == torch.Size([1, 1, 768]):
                            logger.info("🔧 自动修复 mask_token 维度 [1, 1, 768] -> [1, 768]")
                            weights['embeddings.mask_token'] = weights['embeddings.mask_token'].squeeze(1)
                    
                    # 处理权重键名不匹配问题 (如果有)
                    # DINOv3可能与DINOv2的key基本一致，直接尝试加载
                    keys = self.dino_model.load_state_dict(weights, strict=False)
                    logger.info(f"✅ 权重加载完成. 缺失键: {len(keys.missing_keys)}, 意外键: {len(keys.unexpected_keys)}")
                else:
                    raise FileNotFoundError("找不到 config.json 或 model.safetensors")
            
            # 冻结DINO模型参数 - 仅前向传播，不参与训练
            for param in self.dino_model.parameters():
                param.requires_grad = False
            logger.info("🔒 DINO v3参数已冻结 - 仅前向传播模式")
            
        except Exception as e:
            logger.error(f"❌ 本地DINO v3模型加载失败: {e}")
            logger.error("请确保已升级Transformers版本: pip install git+https://github.com/huggingface/transformers.git")
            raise RuntimeError(f"无法加载本地DINO v3模型: {e}")
        
        # 🚀 早期融合优化：7通道输入适配器 
        # (CT + Masked_CT + Background_CT + Mask + Overlay_R + Overlay_G + Overlay_B)
        # 使用GroupNorm替代BatchNorm以适应小批量训练
        self.early_fusion_adapter = nn.Sequential(
            nn.Conv2d(7, 16, kernel_size=1, bias=False),  # 7->16通道扩展
            nn.GroupNorm(4, 16),  # 4组，每组4通道
            nn.ReLU(inplace=False),
            nn.Conv2d(16, 8, kernel_size=3, padding=1, bias=False),  # 空间特征融合
            nn.GroupNorm(4, 8),   # 4组，每组2通道
            nn.ReLU(inplace=False),
            nn.Conv2d(8, 3, kernel_size=1, bias=False),  # 8->3通道压缩
            nn.GroupNorm(1, 3),   # 1组（相当于LayerNorm for channel dim）
            # 🔧 移除最后的ReLU，允许输出负值，以便后续Sigmoid能映射到[0, 0.5]区间
            # nn.ReLU(inplace=False) 
        )
        
        # 🆕 Overlay专用特征提取器 - 处理红色标注的病灶区域
        self.overlay_processor = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False),  # 提取RGB特征
            nn.GroupNorm(4, 16),
            nn.ReLU(inplace=False),
            nn.Conv2d(16, 8, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, 8),
            nn.ReLU(inplace=False),
            nn.Conv2d(8, 1, kernel_size=1, bias=False),  # 生成attention map
            nn.Sigmoid()  # 病灶attention权重 [0,1]
        )
        
        # 📉 简化融合层 (单次DINO处理，只需要768维)
        self.fusion_layer = nn.Sequential(
            nn.Linear(768, 1024),     # 直接从768扩展到1024
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(1024, 1024),    # 保持输出维度
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # 医学领域适应层
        self.medical_adapter = nn.Sequential(
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 1024),
            nn.Sigmoid()  # 门控机制
        )
        
        logger.info("✅ 早期融合DINO v3医学图像编码器初始化完成（支持7通道Overlay输入）")
    
    def _preprocess_image_batch(self, image_tensor):
        """
        直接预处理图像张量批次，不依赖处理器
        
        Args:
            image_tensor: 输入图像张量 [batch, 3, H, W]
            
        Returns:
            处理后的图像张量，符合DINO v3输入要求
        """
        # 确保值在[0, 1]范围内
        if image_tensor.max() > 1.0:
            image_tensor = image_tensor / 255.0
        
        # 调整大小到224x224 (DINO v3标准输入尺寸)
        image_tensor = F.interpolate(
            image_tensor, 
            size=(224, 224), 
            mode='bilinear', 
            align_corners=False
        )
        
        # ImageNet标准化 (DINO v3使用相同的标准化参数)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(image_tensor.device)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(image_tensor.device)
        image_tensor = (image_tensor - mean) / std
        
        return image_tensor
    
    def freeze_dino_model(self):
        """根据解冻管理器状态决定是否冻结DINO模型"""
        # 检查是否有解冻管理器
        if hasattr(self, 'unfreezing_manager'):
            # 有解冻管理器，不强制冻结，保持当前状态
            logger.info("🔓 DINO v3解冻管理器存在，保持当前解冻状态")
        else:
            # 没有解冻管理器，按原逻辑冻结所有参数
            for param in self.dino_model.parameters():
                param.requires_grad = False
            logger.info("🔒 DINO v3模型参数已冻结")
    
    def train(self, mode=True):
        """重写train方法，确保DINO始终保持推理模式"""
        super().train(mode)
        # 确保DINO模型始终处于评估模式
        if hasattr(self, 'dino_model'):
            self.dino_model.eval()

    def forward(self, ct_images, mask_images, overlay_images=None):
        """
        早期融合处理图像、掩码和病灶标注图像 - 增强版本
        
        Args:
            ct_images: 单通道CT图像 [batch, 1, H, W]
            mask_images: 单通道掩码 [batch, 1, H, W]
            overlay_images: RGB带病灶标注的图像 [batch, 3, H, W] (可选)
            
        Returns:
            特征向量 [batch, 1024]
        """
        # 确保输入维度正确
        if ct_images.dim() == 3:
            ct_images = ct_images.unsqueeze(1)
        if mask_images.dim() == 3:
            mask_images = mask_images.unsqueeze(1)
        
        batch_size = ct_images.size(0)
        device = ct_images.device
        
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
                overlay_images = F.interpolate(
                    overlay_images, 
                    size=ct_images.shape[2:], 
                    mode='bilinear', 
                    align_corners=False
                )
            
            # 🆕 提取病灶区域attention权重（基于红色标注）
            lesion_attention = self.overlay_processor(overlay_images)  # [batch, 1, H, W]
            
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
        fused_rgb = self.early_fusion_adapter(early_fused_input)  # [batch, 3, H, W]
        
        # 6. 预处理到DINO标准输入
        # 修正: Adapter输出的是特征图(ReLU后)，需要Sigmoid约束到[0,1]才能匹配ImageNet均值方差
        fused_rgb = torch.sigmoid(fused_rgb)
        
        # 调整大小到224x224 (DINO v3标准输入尺寸)
        fused_rgb_resized = F.interpolate(
            fused_rgb, 
            size=(224, 224), 
            mode='bilinear', 
            align_corners=False
        )
        
        # ImageNet标准化 (DINO v3使用相同的标准化参数)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(fused_rgb.device)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(fused_rgb.device)
        image_tensor = (fused_rgb_resized - mean) / std
        
        # 7. DINO v3 特征提取
        outputs = self.dino_model(pixel_values=image_tensor)
        
        # 显式获取CLS token特征 (last_hidden_state的第一个token)
        if hasattr(outputs, 'last_hidden_state'):
            features = outputs.last_hidden_state[:, 0, :]
        elif isinstance(outputs, tuple):
            features = outputs[0][:, 0, :]
        else:
            features = outputs[:, 0, :]
            
        # 8. 特征增强 - 这部分参与训练
        enhanced_features = self.fusion_layer(features)  # [batch, 1024]
        
        # 9. 医学领域适应 - 这部分参与训练
        adaptation_gate = self.medical_adapter(enhanced_features)  # [batch, 1024]
        final_features = enhanced_features * adaptation_gate  # 门控融合
        
        return final_features  # [batch, 1024]


# 为了保持向后兼容性，创建别名
MedicalResNet = MedicalDINOv3

class KnowledgeGate(nn.Module):
    """
    知识门控机制 - 学习何时以及如何利用外部知识
    根据任务需要动态决定是否使用知识增强
    """
    def __init__(self, text_dim, knowledge_dim):
        super().__init__()
        # 投影层确保两个特征空间一致
        if text_dim != knowledge_dim:
            self.project = nn.Linear(knowledge_dim, text_dim)
        else:
            self.project = nn.Identity()
            
        # 门控网络
        self.gate = nn.Sequential(
            nn.Linear(text_dim + text_dim, text_dim),
            nn.LayerNorm(text_dim),
            nn.ReLU(),
            nn.Linear(text_dim, 1),
            nn.Sigmoid()
        )
        
        # 融合层
        self.fusion = nn.Sequential(
            nn.Linear(text_dim * 2, text_dim),
            nn.LayerNorm(text_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
    
    def forward(self, text_features, knowledge_features):
        """
        前向传播函数
        
        参数:
            text_features: 文本特征 [batch_size, text_dim]
            knowledge_features: 知识特征 [batch_size, knowledge_dim]，可能为None
            
        返回:
            enhanced_features: 增强后的特征 [batch_size, text_dim]
            gate_value: 门控值 [batch_size, 1]
        """
        # 检查知识特征是否为None
        if knowledge_features is None:
            # 如果知识特征为None，创建一个全零张量作为替代
            device = text_features.device
            knowledge_features = torch.zeros_like(text_features, device=device)
            gate_value = torch.zeros(text_features.size(0), 1, device=device)
            return text_features, gate_value
        
        # 投影知识特征到文本特征空间
        projected_knowledge = self.project(knowledge_features)
        
        # 计算门控值
        combined = torch.cat([text_features, projected_knowledge], dim=1)
        gate_value = self.gate(combined)
        
        # 控制知识特征的影响程度
        gated_knowledge = projected_knowledge * gate_value
        
        # 融合文本和知识特征
        enhanced = torch.cat([text_features, gated_knowledge], dim=1)
        enhanced_features = self.fusion(enhanced)
        
        return enhanced_features, gate_value

class EnhancedMultimodalFusion(nn.Module):
    """增强型多模态融合模块，使用注意力机制和知识门控
    🆕 支持病理图像特征融合 (ConvNeXt_v2)
    """
    
    def __init__(self, 
                 image_dim=1024, 
                 text_dim=768,  # 默认使用BERT维度，但会被动态覆盖
                 clinical_dim=16,  # 🆕 扩展为16维（含位置特征）
                 knowledge_dim=512,
                 pathology_dim=1536,  # 🆕 ConvNeXt_v2 Large 特征维度
                 fusion_dim=512,
                 use_cross_modal_attention: bool = False,
                 num_attention_heads: int = 8,
                 use_knowledge_gate: bool = True):
        """
        初始化增强型多模态融合层
        
        参数:
            image_dim: 图像特征维度
            text_dim: 文本特征维度 (会根据实际使用的模型动态设置)
            clinical_dim: 临床特征维度
            knowledge_dim: 知识图谱特征维度
            pathology_dim: 🆕 病理特征维度 (ConvNeXt_v2)
            fusion_dim: 融合后的特征维度
        """
        super().__init__()

        # 🧪 Ablation / architecture switches
        self.use_cross_modal_attention = bool(use_cross_modal_attention)
        self.use_knowledge_gate = bool(use_knowledge_gate)
        
        # 特征投影层
        self.image_proj = nn.Sequential(
            nn.Linear(image_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # 🚀 Qwen2.5优化文本特征投影 - 渐进式降维保持信息
        # 支持5120维Qwen2.5原始输出，渐进降维到目标维度
        if text_dim >= 5120:  # Qwen2.5原始输出
            self.text_proj = nn.Sequential(
                nn.Linear(text_dim, 2048),  # 第一步大幅降维
                nn.LayerNorm(2048),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(2048, fusion_dim),  # 第二步降维到目标
                nn.LayerNorm(fusion_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            )
        else:  # 兼容其他文本编码器
            intermediate_dim = min(text_dim, fusion_dim * 4)
            self.text_proj = nn.Sequential(
                nn.Linear(text_dim, intermediate_dim),
                nn.LayerNorm(intermediate_dim),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(intermediate_dim, fusion_dim),
                nn.LayerNorm(fusion_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            )
        
        # 🎯 临床特征扩展 - 避免信息淹没
        self.clinical_proj = nn.Sequential(
            nn.Linear(clinical_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 256),
            nn.ReLU(), 
            nn.Linear(256, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        self.knowledge_proj = nn.Sequential(
            nn.Linear(knowledge_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # 🆕 病理特征投影层 (ConvNeXt_v2 Large输出1536维)
        self.pathology_proj = nn.Sequential(
            nn.Linear(pathology_dim, fusion_dim * 2),  # 1536 -> 1024
            nn.LayerNorm(fusion_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(fusion_dim * 2, fusion_dim),  # 1024 -> 512
            nn.LayerNorm(fusion_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # 🆕 病理特征可学习融合权重 (注意力机制)
        self.pathology_attention = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim),  # CT特征 + 病理特征 拼接后
            nn.Tanh(),
            nn.Linear(fusion_dim, 1),
            nn.Sigmoid()  # 输出0-1的权重
        )
        
        # 知识门控机制（可消融）
        self.knowledge_gate = KnowledgeGate(fusion_dim, fusion_dim)

        # 跨模态/多模态注意力（可选，默认关闭以保持v2.3行为：Late Fusion）
        self.cross_attention = None
        self._attn_cls_token = None
        if self.use_cross_modal_attention:
            self.cross_attention = nn.MultiheadAttention(
                embed_dim=fusion_dim,
                num_heads=int(num_attention_heads),
                dropout=0.1,
                batch_first=True,
            )
            self._attn_cls_token = nn.Parameter(torch.zeros(1, 1, fusion_dim), requires_grad=True)
            nn.init.normal_(self._attn_cls_token, std=0.02)
        
        # 特征类型对应 - 🆕 增加pathology
        self.feature_types = ['image', 'text', 'clinical', 'knowledge', 'pathology']
        
        # 🔧 特征融合层 - 支持最多5种特征的拼接 (image + text + knowledge + clinical + pathology)
        # 最大输入维度 = fusion_dim * 5
        max_concat_dim = fusion_dim * 5
        self.fusion_layer = nn.Sequential(
            nn.Linear(max_concat_dim, fusion_dim * 2),
            nn.LayerNorm(fusion_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # 🔧 动态适配层 - 处理不同数量特征的融合
        # 用于将不同长度的拼接特征填充到max_concat_dim
        self._max_concat_dim = max_concat_dim
        
        # 最终融合层
        self.final_fusion = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # 保存维度信息
        self.fusion_dim = fusion_dim
        self.target_dim = fusion_dim  # 添加缺失的属性
    
    def forward(self, image_features=None, text_features=None, 
                clinical_features=None, knowledge_features=None,
                pathology_features=None):  # 🆕 添加病理特征参数
        """
        🔧 重写的前向传播函数 - 使用显式命名参数，移除危险的维度猜测和动态层重建
        🆕 支持病理图像特征融合
        
        Args:
            image_features: 图像特征 [batch, image_dim] (1024维)
            text_features: 文本特征 [batch, text_dim] (3584维 for Qwen2.5-7B)
            clinical_features: 临床特征 [batch, clinical_dim] (16维)
            knowledge_features: 知识图谱特征 [batch, knowledge_dim] (512维)
            pathology_features: 🆕 病理特征 [batch, pathology_dim] (1536维 from ConvNeXt_v2)
            
        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: 融合特征、注意力权重和知识门控值
        """
        projected_features = []
        attention_weights = None
        gate_value = None
        pathology_gate = None  # 🆕 病理特征融合权重
        
        # 1. 投影图像特征
        image_proj_feat = None
        if image_features is not None:
            expected_dim = self.image_proj[0].in_features
            actual_dim = image_features.size(-1)
            if actual_dim != expected_dim:
                raise ValueError(f"图像特征维度错误: 期望{expected_dim}, 实际{actual_dim}。请检查模型配置。")
            image_proj_feat = self.image_proj(image_features)
            projected_features.append(image_proj_feat)
        
        # 2. 投影文本特征
        if text_features is not None:
            expected_dim = self.text_proj[0].in_features
            actual_dim = text_features.size(-1)
            if actual_dim != expected_dim:
                raise ValueError(f"文本特征维度错误: 期望{expected_dim}, 实际{actual_dim}。请检查Qwen模型输出维度。")
            text_proj = self.text_proj(text_features)
            
            # 如果有知识特征，可选地应用知识门控增强文本
            if knowledge_features is not None:
                expected_kdim = self.knowledge_proj[0].in_features
                actual_kdim = knowledge_features.size(-1)
                if actual_kdim != expected_kdim:
                    raise ValueError(f"知识特征维度错误: 期望{expected_kdim}, 实际{actual_kdim}。")
                knowledge_proj = self.knowledge_proj(knowledge_features)
                if self.use_knowledge_gate:
                    text_proj, gate_value = self.knowledge_gate(text_proj, knowledge_proj)
                projected_features.append(knowledge_proj)  # 同时添加知识特征
            
            projected_features.append(text_proj)
        elif knowledge_features is not None:
            # 即使没有文本，也处理知识特征
            expected_kdim = self.knowledge_proj[0].in_features
            actual_kdim = knowledge_features.size(-1)
            if actual_kdim != expected_kdim:
                raise ValueError(f"知识特征维度错误: 期望{expected_kdim}, 实际{actual_kdim}。")
            projected_features.append(self.knowledge_proj(knowledge_features))
        
        # 3. 投影临床特征
        if clinical_features is not None:
            expected_dim = self.clinical_proj[0].in_features
            actual_dim = clinical_features.size(-1)
            if actual_dim != expected_dim:
                raise ValueError(f"临床特征维度错误: 期望{expected_dim}, 实际{actual_dim}。数据集提供{actual_dim}维，需要调整config。")
            projected_features.append(self.clinical_proj(clinical_features))
        
        # 🆕 4. 投影病理特征 (ConvNeXt_v2)
        if pathology_features is not None:
            expected_dim = self.pathology_proj[0].in_features
            actual_dim = pathology_features.size(-1)
            if actual_dim != expected_dim:
                raise ValueError(f"病理特征维度错误: 期望{expected_dim}, 实际{actual_dim}。请检查ConvNeXt_v2输出维度。")
            pathology_proj_feat = self.pathology_proj(pathology_features)
            
            # 🆕 使用注意力机制融合CT图像和病理图像特征
            if image_proj_feat is not None:
                # 拼接CT和病理特征，计算融合权重
                combined_for_attn = torch.cat([image_proj_feat, pathology_proj_feat], dim=-1)
                pathology_gate = self.pathology_attention(combined_for_attn)  # [batch, 1]
                
                # 自适应加权融合：enhanced = image * (1-w) + pathology * w
                # 但这里我们选择将两者都加入，让后续融合层学习最佳组合
                projected_features.append(pathology_proj_feat)
            else:
                projected_features.append(pathology_proj_feat)
        
        # 5. 确保至少有一个特征
        if len(projected_features) == 0:
            raise ValueError("没有提供任何有效特征输入")
        
        # 6. 特征融合（两种模式：可选注意力 / 默认拼接）
        if len(projected_features) == 1:
            fused = projected_features[0]
        elif self.use_cross_modal_attention and self.cross_attention is not None and self._attn_cls_token is not None:
            # 将各模态视为 token，做 self-attention，再取 CLS token 作为融合表示
            tokens = torch.stack(projected_features, dim=1)  # [B, N, D]
            cls = self._attn_cls_token.expand(tokens.size(0), 1, tokens.size(-1))  # [B,1,D]
            att_in = torch.cat([cls, tokens], dim=1)  # [B, 1+N, D]
            att_out, att_w = self.cross_attention(
                att_in, att_in, att_in,
                need_weights=True,
                average_attn_weights=False,
            )
            fused = att_out[:, 0, :]  # CLS token
            try:
                # att_w: [B, heads, L, S] -> use CLS query (0) attending to modality tokens (1..N)
                attention_weights = att_w[:, :, 0, 1:].mean(dim=1)  # [B, N]
            except Exception:
                attention_weights = None
        else:
            # 所有投影后的特征都是 fusion_dim 维度，可以直接拼接
            combined = torch.cat(projected_features, dim=-1)  # [batch, fusion_dim * num_features]

            # 🔧 填充到固定维度以确保融合层输入一致
            current_dim = combined.size(-1)
            if current_dim < self._max_concat_dim:
                # 用零填充到最大维度
                padding = torch.zeros(
                    combined.size(0), self._max_concat_dim - current_dim,
                    device=combined.device, dtype=combined.dtype
                )
                combined = torch.cat([combined, padding], dim=-1)

            fused = self.fusion_layer(combined)  # 降维到 fusion_dim
        
        # 7. 最终处理
        final_features = self.final_fusion(fused)
        
        # 🆕 返回额外的病理融合权重
        return final_features, attention_weights, gate_value, pathology_gate

class Classifier(nn.Module):
    """优化的层次化二分类器 - 强耦合分层与最终分类"""
    @staticmethod
    def resolve_final_focal_alpha(focal_alpha=None, class_weights=None):
        """Resolve per-class alpha for Final-head Focal (shared by M2 Final and M0-Focal)."""
        if focal_alpha is not None:
            if isinstance(focal_alpha, dict):
                return {int(k): float(v) for k, v in focal_alpha.items()}
            return {i: float(w) for i, w in enumerate(focal_alpha)}
        if class_weights is not None:
            if isinstance(class_weights, dict):
                return {int(k): float(v) for k, v in class_weights.items()}
            if isinstance(class_weights, (list, tuple, torch.Tensor)):
                return {i: float(w) for i, w in enumerate(class_weights)}
        return {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0}

    @staticmethod
    def final_head_focal_loss(logits, labels, focal_alpha=None, focal_gamma: float = 1.0, class_weights=None):
        """
        Final 5-class Focal Loss shared by M2 final head and M0-Focal.
        Numerically matches the hierarchical Final branch (gamma/alpha/clamp/mean).
        Does not apply label smoothing.
        Returns: (scalar_mean_loss, per_sample_loss)
        """
        device = logits.device
        labels = labels.long()
        alpha_dict = Classifier.resolve_final_focal_alpha(focal_alpha, class_weights)
        ce_loss = F.cross_entropy(logits, labels, reduction='none')
        ce_loss = torch.clamp(ce_loss, max=10.0)
        pt = torch.exp(-ce_loss)
        pt = torch.clamp(pt, min=0.01, max=1.0)
        alpha_t = torch.tensor(
            [alpha_dict.get(t.item(), 0.5) for t in labels],
            device=device,
            dtype=torch.float32,
        )
        focal_loss = alpha_t * (1 - pt) ** float(focal_gamma) * ce_loss
        focal_loss = torch.clamp(focal_loss, max=5.0)
        return focal_loss.mean(), focal_loss

    def __init__(self, input_dim=2048, hidden_dim=None, num_classes=5, dropout=0.1, use_hierarchical: bool = True,
                 final_without_level_probs: bool = False):
        super().__init__()
        # 如果没有提供hidden_dim，则使用input_dim的一半
        if hidden_dim is None:
            hidden_dim = input_dim // 2
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.dropout = dropout
        self.use_hierarchical = bool(use_hierarchical)
        self.final_without_level_probs = bool(final_without_level_probs)
        # M0-Focal: flat head + shared Final Focal (set by MultimodalModel from CLASSIFIER_CONFIG)
        self.use_m0_focal = False
        
        # 共享特征提取器
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        feature_dim = hidden_dim // 2
        
        # 层次化分类头
        # 第一层: 阴性 vs 阳性
        self.level1_classifier = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(feature_dim // 2, 2)
        )
        
        # 第二层: EGFR类型 (EGFR19 vs EGFR21)
        self.level2_classifier = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.ReLU(), 
            nn.Dropout(0.1),
            nn.Linear(feature_dim // 2, 2)
        )
        
        # 第三层: TP53状态 (无TP53 vs 有TP53)
        self.level3_classifier = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(feature_dim // 2, 2)
        )
        
        # 最终分类器：默认 h + L1/L2/L3 概率；M6 仅 h
        final_input_dim = feature_dim if self.final_without_level_probs else (feature_dim + 6)
        self.final_classifier = nn.Sequential(
            nn.Linear(final_input_dim, final_input_dim // 2),
            nn.LayerNorm(final_input_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(final_input_dim // 2, final_input_dim // 4),
            nn.LayerNorm(final_input_dim // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(final_input_dim // 4, num_classes)
        )

        # 🧪 扁平（非层次化）5分类头：用于B4消融（直接5分类）
        self.flat_classifier = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim, num_classes),
        )
        
        # 温度参数用于校准（支持动态调整）
        self.register_buffer('temperature', torch.tensor(2.0))  # 初始温度参数
    
    def update_temperature(self, new_temperature: float):
        """更新温度参数"""
        self.temperature.fill_(new_temperature)
        
    def forward(self, x):
        """
        优化的层次化前向传播 - 强耦合分层与最终分类
        
        Args:
            x: 输入特征 [batch, input_dim]
            
        Returns:
            logits: 5分类logits [batch, 5] (为了保持接口兼容性)
        """
        # 检查温度参数稳定性
        self._check_temperature_stability()
        
        batch_size = x.size(0)
        
        # 共享特征提取
        features = self.feature_extractor(x)
        
        # -----------------------------
        # 🧪 Flat classifier path (B4 ablation)
        # -----------------------------
        if not self.use_hierarchical:
            flat_logits = self.flat_classifier(features)
            flat_probs = torch.softmax(flat_logits / self.temperature, dim=1)
            self._last_hierarchical_outputs = {
                'final_logits': flat_logits,
                'final_probs': flat_probs,
                'features': features,
            }
            return flat_logits

        # -----------------------------
        # Hierarchical decision path (default)
        # -----------------------------
        # 层次化决策
        level1_logits = self.level1_classifier(features)  # 阴性 vs 阳性
        level2_logits = self.level2_classifier(features)  # EGFR19 vs EGFR21
        level3_logits = self.level3_classifier(features)  # 无TP53 vs 有TP53
        
        # 转换为概率
        level1_probs = torch.softmax(level1_logits / self.temperature, dim=1)
        level2_probs = torch.softmax(level2_logits / self.temperature, dim=1)
        level3_probs = torch.softmax(level3_logits / self.temperature, dim=1)
        
        # 改进: 软概率输入 Final；detach 由 LOSS_CONFIG.detach_level_probs 控制
        # M6: final_without_level_probs → 仅用共享特征 h
        if self.final_without_level_probs:
            final_input = features
        else:
            detach_levels = bool(getattr(self, "_detach_level_probs", False))
            l1_in = level1_probs.detach() if detach_levels else level1_probs
            l2_in = level2_probs.detach() if detach_levels else level2_probs
            l3_in = level3_probs.detach() if detach_levels else level3_probs
            final_input = torch.cat([
                features,
                l1_in,
                l2_in,
                l3_in,
            ], dim=1)
        
        final_logits = self.final_classifier(final_input)
        final_probs = torch.softmax(final_logits / self.temperature, dim=1)
        
        # 条件概率路径 (用于一致性损失)
        conditional_probs = self._combine_hierarchical_probs(
            level1_probs, level2_probs, level3_probs
        )
        
        # 存储中间结果用于损失计算
        # 注意: 不再存储onehot，因为已改为使用soft probs
        self._last_hierarchical_outputs = {
            'level1_logits': level1_logits,
            'level2_logits': level2_logits,
            'level3_logits': level3_logits,
            'level1_probs': level1_probs,
            'level2_probs': level2_probs,
            'level3_probs': level3_probs,
            'final_logits': final_logits,
            'final_probs': final_probs,
            'conditional_probs': conditional_probs,
            'features': features
        }
        
        return final_logits
    
    def _combine_hierarchical_probs(self, level1_probs, level2_probs, level3_probs):
        """组合层次化概率生成最终5分类概率"""
        batch_size = level1_probs.size(0)
        final_probs = torch.zeros(batch_size, 5, device=level1_probs.device)
        
        # P(阴性) = P(level1=阴性)
        final_probs[:, 0] = level1_probs[:, 0]
        
        # P(阳性) = P(level1=阳性)
        positive_prob = level1_probs[:, 1]
        
        # P(EGFR19) = P(阳性) * P(EGFR19|阳性) * P(无TP53|阳性)
        final_probs[:, 1] = positive_prob * level2_probs[:, 0] * level3_probs[:, 0]
        
        # P(EGFR21) = P(阳性) * P(EGFR21|阳性) * P(无TP53|阳性)
        final_probs[:, 2] = positive_prob * level2_probs[:, 1] * level3_probs[:, 0]
        
        # P(EGFR19+TP53) = P(阳性) * P(EGFR19|阳性) * P(有TP53|阳性)
        final_probs[:, 3] = positive_prob * level2_probs[:, 0] * level3_probs[:, 1]
        
        # P(EGFR21+TP53) = P(阳性) * P(EGFR21|阳性) * P(有TP53|阳性)
        final_probs[:, 4] = positive_prob * level2_probs[:, 1] * level3_probs[:, 1]
        
        # 归一化确保概率和为1
        final_probs = final_probs / (final_probs.sum(dim=1, keepdim=True) + 1e-8)
        
        return final_probs
    
    def compute_hierarchical_loss(self, labels, weight_final=0.2, weight_levels=None,
                                 weight_conditional=0.05, weight_confidence=0.02, weight_alignment=0.02,
                                 focal_alpha=None, focal_gamma=1.0, class_weights=None,
                                 epoch=None, total_epochs=None):
        # 🔧 修改: gamma从2.0降到1.0，减少Focal Loss对困难样本的过度关注导致的梯度爆炸
        """
        计算优化的层次化损失
        
        Args:
            labels: 5分类标签 [batch_size]
            weight_final: 最终5分类损失权重 (降低)
            weight_levels: 层次化损失权重 [L1, L2, L3] (提高L2权重)
            weight_conditional: 条件概率一致性损失权重
            weight_confidence: 置信度损失权重
            focal_alpha: Focal Loss alpha参数 (类别平衡)
            focal_gamma: Focal Loss gamma参数
            class_weights: 类别权重
            
        Returns:
            total_loss: 总损失
            loss_details: 损失详情字典
        """
        if not hasattr(self, '_last_hierarchical_outputs'):
            raise RuntimeError("需要先调用forward()方法")
        
        outputs = self._last_hierarchical_outputs
        device = labels.device
        batch_size = labels.size(0)
        
        # NOTE: `math` 必须在任何 comprehension 之前绑定。
        # 否则在 Python 3.11+ 下，函数内的 `import math` 会让 `math` 成为局部变量，
        # 并在 dict comprehension 中触发: "cannot access free variable 'math' ..."
        import math
        # NOTE: `alpha` 同理需要在任何 comprehension 之前绑定，否则当外部传入 class_weights
        # 时，下面的层级权重 dict comprehension 会触发:
        #   "cannot access free variable 'alpha' where it is not associated with a value"
        alpha = 1.02  # 平滑参数 (Class-balanced log 权重公式)

        # -----------------------------
        # 🧪 Flat classifier loss (B4 ablation / M0-Focal)
        # -----------------------------
        if not self.use_hierarchical:
            # M0-Focal: reuse M2 Final Focal exactly (no label smoothing, no level/KL/MSE)
            if bool(getattr(self, "use_m0_focal", False)):
                final_focal_loss, _ = Classifier.final_head_focal_loss(
                    outputs["final_logits"],
                    labels.long(),
                    focal_alpha=focal_alpha,
                    focal_gamma=focal_gamma,
                    class_weights=class_weights,
                )
                total_loss = final_focal_loss
                loss_details = {
                    "total_loss": total_loss.item(),
                    "final_loss": final_focal_loss.item(),
                    "conditional_loss": 0.0,
                    "alignment_loss": 0.0,
                    "confidence_loss": 0.0,
                    "temperature": self.temperature.item() if hasattr(self, "temperature") else 2.0,
                    "weights_used": {
                        "Final": 1.0,
                        "Conditional": 0.0,
                        "Alignment": 0.0,
                        "Confidence": 0.0,
                        "loss_mode": "m0_focal_shared_final",
                    },
                }
                return total_loss, loss_details

            # 仅使用最终5分类头损失（可用Focal/CE）— 保留原 M0 路径，勿改数值行为
            if focal_alpha is None and class_weights is not None:
                if isinstance(class_weights, dict):
                    focal_alpha = class_weights
                elif isinstance(class_weights, (list, tuple, torch.Tensor)):
                    focal_alpha = {i: float(w) for i, w in enumerate(class_weights)}
            if focal_alpha is None:
                focal_alpha = {i: 1.0 for i in range(5)}

            def compute_focal_loss(logits, targets, alpha_dict, gamma):
                ce_loss = F.cross_entropy(logits, targets, reduction='none')
                ce_loss = torch.clamp(ce_loss, max=10.0)
                pt = torch.exp(-ce_loss)
                pt = torch.clamp(pt, min=0.01, max=1.0)
                alpha_t = torch.tensor([alpha_dict.get(t.item(), 1.0) for t in targets], device=device, dtype=torch.float32)
                fl = alpha_t * (1 - pt) ** gamma * ce_loss
                return torch.clamp(fl, max=5.0)

            final_focal_loss_raw = compute_focal_loss(outputs['final_logits'], labels.long(), focal_alpha, focal_gamma)
            final_focal_loss = final_focal_loss_raw.mean()
            total_loss = final_focal_loss  # flat模式下直接以final为主

            loss_details = {
                'total_loss': total_loss.item(),
                'final_loss': final_focal_loss.item(),
                'conditional_loss': 0.0,
                'alignment_loss': 0.0,
                'confidence_loss': 0.0,
                'temperature': self.temperature.item() if hasattr(self, 'temperature') else 2.0,
                'weights_used': {
                    'Final': 1.0,
                    'Conditional': 0.0,
                    'Alignment': 0.0,
                    'Confidence': 0.0,
                },
            }
            return total_loss, loss_details
        
        # 动态权重调整 (根据训练阶段)
        if weight_levels is None:
            weight_levels = self._get_dynamic_weights(epoch, total_epochs)
        
        # 从5分类标签生成层次化标签
        level1_labels = (labels > 0).long()  # 阴性(0) vs 阳性(1)
        
        level2_labels = torch.zeros_like(labels)
        level2_labels[(labels == 1) | (labels == 3)] = 0  # EGFR19
        level2_labels[(labels == 2) | (labels == 4)] = 1  # EGFR21
        
        level3_labels = torch.zeros_like(labels)
        level3_labels[(labels == 3) | (labels == 4)] = 1  # 有TP53
        
        # 计算类别权重 (基于改进的平衡公式)
        if class_weights is None:
            # 基于数据集实际分布的类别计数 (Total: 4477)
            class_counts = {
                0: 1561,  # Negative (34.9%)
                1: 894,   # EGFR19 (20.0%)
                2: 1390,  # EGFR21 (31.0%)
                3: 399,   # EGFR19+TP53 (8.9%)
                4: 233    # EGFR21+TP53 (5.2%)
            }
            total = sum(class_counts.values())
            
            # 使用改进的Class-balanced权重公式: w_c = 1 / log(α + N_total/N_c)
            class_weights = {}
            for k, v in class_counts.items():
                class_weights[k] = 1.0 / math.log(alpha + total / v)
            
            # 归一化权重
            weight_sum = sum(class_weights.values())
            class_weights = {k: v/weight_sum * len(class_weights) for k, v in class_weights.items()}
        
        # 设置Focal Loss参数
        # 注意：如果使用了WeightedRandomSampler，Batch已经是平衡的，
        # 此时不应再施加激进的alpha权重，否则会导致严重的过矫正(Double Weighting)。
        if focal_alpha is None:
            if class_weights is not None:
                # 如果外部传入了class_weights，尝试将其转换为focal_alpha格式
                if isinstance(class_weights, dict):
                    focal_alpha = class_weights
                elif isinstance(class_weights, (list, tuple, torch.Tensor)):
                    focal_alpha = {i: float(w) for i, w in enumerate(class_weights)}
            else:
                # 默认使用温和的权重，假设数据流已通过Sampler平衡
                focal_alpha = {
                    0: 1.0,
                    1: 1.0,
                    2: 1.0,
                    3: 1.0,
                    4: 1.0
                }
        
        # 计算Focal Loss (🔧 增强数值稳定性)
        def compute_focal_loss(logits, targets, alpha_dict, gamma, level_name=""):
            ce_loss = F.cross_entropy(logits, targets, reduction='none')
            # 🔧 限制ce_loss最大值，防止梯度爆炸
            ce_loss = torch.clamp(ce_loss, max=10.0)
            pt = torch.exp(-ce_loss)
            # 🔧 限制pt的下限，防止(1-pt)^gamma和log(pt)产生极端梯度
            pt = torch.clamp(pt, min=0.01, max=1.0)
            
            # 获取每个样本的alpha值
            alpha_t = torch.tensor([alpha_dict.get(t.item(), 0.5) for t in targets], 
                                 device=device, dtype=torch.float32)
            
            focal_loss = alpha_t * (1 - pt) ** gamma * ce_loss
            # 🔧 限制单个样本的focal loss最大值
            focal_loss = torch.clamp(focal_loss, max=5.0)
            return focal_loss  # 返回未平均的loss，以便外部应用mask
        
        # 计算各层的类别平衡权重
        # Level1: 阴性 vs 阳性 (1561 vs 2916)
        level1_counts = {0: 1561, 1: 2916}
        level1_total = sum(level1_counts.values())
        level1_weights = {k: 1.0 / math.log(alpha + level1_total / v) for k, v in level1_counts.items()}
        level1_weight_sum = sum(level1_weights.values())
        level1_alpha = {k: v/level1_weight_sum * 2 for k, v in level1_weights.items()}
        
        # Level2: EGFR19 vs EGFR21 (1293 vs 1623, 仅阳性样本)
        level2_counts = {0: 1293, 1: 1623}  # EGFR19 (1+3) vs EGFR21 (2+4)
        level2_total = sum(level2_counts.values())
        level2_weights = {k: 1.0 / math.log(alpha + level2_total / v) for k, v in level2_counts.items()}
        level2_weight_sum = sum(level2_weights.values())
        level2_alpha = {
            0: 0.6,   # EGFR19
            1: 0.4    # EGFR21
        }
        
        # Level3: 无TP53 vs 有TP53 (2284 vs 632, 仅阳性样本)
        level3_counts = {0: 2284, 1: 632}  # 无TP53 (1+2) vs 有TP53 (3+4)
        level3_total = sum(level3_counts.values())
        level3_weights = {k: 1.0 / math.log(alpha + level3_total / v) for k, v in level3_counts.items()}
        level3_weight_sum = sum(level3_weights.values())
        level3_alpha = {k: v/level3_weight_sum * 2 for k, v in level3_weights.items()}
        
        # 🎭 创建正样本掩码 (仅阳性样本参与L2和L3的Loss计算)
        positive_mask = (labels > 0).float()
        num_positives = positive_mask.sum()
        
        # L1 Loss: 所有样本参与
        level1_loss_raw = compute_focal_loss(outputs['level1_logits'], level1_labels, 
                                       level1_alpha, focal_gamma, "L1")
        level1_loss = level1_loss_raw.mean()
        
        # L2 Loss: 仅阳性样本参与 (Negative样本不应被强制学习EGFR19特征)
        level2_loss_raw = compute_focal_loss(outputs['level2_logits'], level2_labels, 
                                       level2_alpha, focal_gamma, "L2")
        level2_loss = (level2_loss_raw * positive_mask).sum() / (num_positives + 1e-8)
        
        # L3 Loss: 仅阳性样本参与 (Negative样本不应被强制学习No TP53特征)
        level3_loss_raw = compute_focal_loss(outputs['level3_logits'], level3_labels, 
                                       level3_alpha, focal_gamma, "L3")
        level3_loss = (level3_loss_raw * positive_mask).sum() / (num_positives + 1e-8)
        
        # 最终5分类Focal Loss（与 M0-Focal 共用 final_head_focal_loss）
        # 修正: 使用logits而非probs，因为cross_entropy内部会进行log_softmax
        final_focal_loss, _ = Classifier.final_head_focal_loss(
            outputs["final_logits"],
            labels.long(),
            focal_alpha=focal_alpha,
            focal_gamma=focal_gamma,
            class_weights=None,  # focal_alpha already resolved above
        )
        
        # 条件概率一致性损失 (Conditional vs Final)
        # 🔧 使用更高的下限clamp (1e-4而非1e-6)，log(1e-4)=-9.2 比 log(1e-6)=-13.8 更稳定
        conditional_probs_clamped = torch.clamp(outputs['conditional_probs'], min=1e-4, max=1.0)
        final_probs_clamped = torch.clamp(outputs['final_probs'], min=1e-4, max=1.0)
        # 使用 F.kl_div 的 log_target=False (默认)，输入已经是 log 概率
        conditional_loss = F.kl_div(
            torch.log(conditional_probs_clamped), 
            final_probs_clamped, 
            reduction='batchmean'
        )
        # 🔧 更严格的clamp，从10.0降到2.0
        conditional_loss = torch.clamp(conditional_loss, max=2.0)
        
        # 添加一致性对齐损失 (确保两个路径输出接近)
        alignment_loss = F.mse_loss(conditional_probs_clamped, final_probs_clamped)
        
        # 类依赖置信度损失
        confidence_loss = self._compute_confidence_loss(outputs, labels, class_weights)
        
        # 组合总损失 (🔧 简化权重配置，减少辅助损失的影响)
        total_loss = (
            weight_levels[0] * level1_loss +      # L1: 层次分类
            weight_levels[1] * level2_loss +      # L2: 层次分类
            weight_levels[2] * level3_loss +      # L3: 层次分类
            weight_final * final_focal_loss +     # Final: 主分类任务
            weight_conditional * conditional_loss + # Conditional: 一致性 (降低)
            weight_confidence * confidence_loss +   # Confidence: 置信度 (降低)
            weight_alignment * alignment_loss      # Alignment: 对齐
        )
        
        loss_details = {
            'total_loss': total_loss.item(),
            'level1_loss': level1_loss.item(),
            'level2_loss': level2_loss.item(),
            'level3_loss': level3_loss.item(),
            'final_loss': final_focal_loss.item(),
            'conditional_loss': conditional_loss.item(),
            'alignment_loss': alignment_loss.item(),
            'confidence_loss': confidence_loss.item(),
            'temperature': self.temperature.item() if hasattr(self, 'temperature') else 2.0,
            'weights_used': {
                'L1': weight_levels[0],
                'L2': weight_levels[1], 
                'L3': weight_levels[2],
                'Final': weight_final,
                'Conditional': weight_conditional,
                'Alignment': weight_alignment,
                'Confidence': weight_confidence
            }
        }
        
        return total_loss, loss_details
    
    def _compute_conditional_probs(self, outputs):
        """计算严格的条件概率路径"""
        level1_probs = outputs['level1_probs']
        level2_probs = outputs['level2_probs']
        level3_probs = outputs['level3_probs']
        
        batch_size = level1_probs.size(0)
        cond_probs = torch.zeros(batch_size, 5, device=level1_probs.device)
        
        # 严格按照条件概率计算
        cond_probs[:, 0] = level1_probs[:, 0]  # P(阴性)
        positive_prob = level1_probs[:, 1]     # P(阳性)
        
        # 条件概率路径
        cond_probs[:, 1] = positive_prob * level2_probs[:, 0] * level3_probs[:, 0]  # EGFR19
        cond_probs[:, 2] = positive_prob * level2_probs[:, 1] * level3_probs[:, 0]  # EGFR21
        cond_probs[:, 3] = positive_prob * level2_probs[:, 0] * level3_probs[:, 1]  # EGFR19+TP53
        cond_probs[:, 4] = positive_prob * level2_probs[:, 1] * level3_probs[:, 1]  # EGFR21+TP53
        
        # 归一化
        cond_probs = cond_probs / (cond_probs.sum(dim=1, keepdim=True) + 1e-8)
        return cond_probs
    
    def _compute_confidence_loss(self, outputs, labels, class_weights):
        """计算类依赖的置信度损失"""
        final_probs = outputs['final_probs']
        batch_size = final_probs.size(0)
        
        # 计算每个样本的最大概率 (置信度)
        max_probs, pred_classes = torch.max(final_probs, dim=1)
        
        confidence_penalty = torch.zeros_like(max_probs)

        def _get_class_weight(label: int) -> float:
            """
            兼容 class_weights 的多种传入格式:
            - dict: {class_id: weight}
            - list/tuple: [w0, w1, ...]
            - torch.Tensor/np.ndarray: shape [num_classes]
            - None/其它: 默认 1.0
            """
            if class_weights is None:
                return 1.0
            if isinstance(class_weights, dict):
                return float(class_weights.get(label, 1.0))
            if isinstance(class_weights, (list, tuple)):
                return float(class_weights[label]) if 0 <= label < len(class_weights) else 1.0
            if torch.is_tensor(class_weights):
                if class_weights.numel() > label:
                    return float(class_weights.view(-1)[label].detach().cpu().item())
                return 1.0
            # numpy 等其它序列
            try:
                return float(class_weights[label])
            except Exception:
                return 1.0
        
        for i in range(batch_size):
            true_label = labels[i].item()
            pred_label = pred_classes[i].item()
            confidence = max_probs[i]
            
            # 获取类别权重 (少数类权重高)
            true_weight = _get_class_weight(int(true_label))
            pred_weight = _get_class_weight(int(pred_label))
            
            if true_label == pred_label:
                # 预测正确
                if true_weight > 1.5:  # 少数类
                    # 鼓励少数类的高置信度预测 (减少犹豫)
                    confidence_penalty[i] = -0.1 * confidence  # 负惩罚 = 奖励
                else:  # 多数类
                    # 对多数类的过度自信进行轻微惩罚
                    if confidence > 0.9:
                        confidence_penalty[i] = 0.1 * (confidence - 0.9)
            else:
                # 预测错误
                if pred_weight < 1.0:  # 预测为多数类但错误
                    # 对预测为多数类的过度自信进行重惩罚
                    confidence_penalty[i] = 0.5 * confidence
                else:  # 预测为少数类但错误
                    # 标准惩罚
                    confidence_penalty[i] = 0.2 * confidence
        
        return confidence_penalty.mean()
    
    def hierarchical_inference(self, x, use_calibration=True, confidence_threshold=0.1):
        """
        分层组合推理策略
        
        Args:
            x: 输入特征
            use_calibration: 是否使用温度校准
            confidence_threshold: 置信度差异阈值
            
        Returns:
            inference_results: 推理结果字典
        """
        with torch.no_grad():
            # 标准前向传播
            final_logits = self.forward(x)
            outputs = self._last_hierarchical_outputs
            
            # 分层推理路径
            level1_pred = outputs['level1_probs'].argmax(dim=1)  # 0: 阴性, 1: 阳性
            level2_pred = outputs['level2_probs'].argmax(dim=1)  # 0: EGFR19, 1: EGFR21
            level3_pred = outputs['level3_probs'].argmax(dim=1)  # 0: 无TP53, 1: 有TP53
            
            # 逐层组合预测
            hierarchical_pred = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
            for i in range(x.size(0)):
                if level1_pred[i] == 0:  # 阴性
                    hierarchical_pred[i] = 0
                else:  # 阳性
                    if level2_pred[i] == 0 and level3_pred[i] == 0:  # EGFR19, 无TP53
                        hierarchical_pred[i] = 1
                    elif level2_pred[i] == 1 and level3_pred[i] == 0:  # EGFR21, 无TP53
                        hierarchical_pred[i] = 2
                    elif level2_pred[i] == 0 and level3_pred[i] == 1:  # EGFR19, 有TP53
                        hierarchical_pred[i] = 3
                    else:  # EGFR21, 有TP53
                        hierarchical_pred[i] = 4
            
            # 最终分类器预测
            final_pred = outputs['final_probs'].argmax(dim=1)
            
            # 计算预测差异
            disagreement = (hierarchical_pred != final_pred).float()
            
            # 如果差异大于阈值，使用条件概率路径修正
            corrected_pred = final_pred.clone()
            high_disagreement = disagreement > confidence_threshold
            
            if high_disagreement.any():
                # 对有争议的样本，使用条件概率路径
                corrected_pred[high_disagreement] = hierarchical_pred[high_disagreement]
            
            # 温度校准
            if use_calibration:
                # 修正: 传入logits而非probs进行校准
                calibrated_probs = self._temperature_calibration(outputs['final_logits'])
            else:
                calibrated_probs = outputs['final_probs']
            
            inference_results = {
                'final_prediction': corrected_pred,
                'hierarchical_prediction': hierarchical_pred,
                'original_final_prediction': final_pred,
                'level1_prediction': level1_pred,
                'level2_prediction': level2_pred, 
                'level3_prediction': level3_pred,
                'disagreement_rate': disagreement.mean().item(),
                'calibrated_probabilities': calibrated_probs,
                'confidence_scores': calibrated_probs.max(dim=1)[0],
                'prediction_uncertainty': 1.0 - calibrated_probs.max(dim=1)[0]
            }
            
            return inference_results
    
    def _temperature_calibration(self, logits, learned_temperature=None):
        """
        温度校准 (Temperature Scaling)
        
        Args:
            logits: 原始logits或概率
            learned_temperature: 学习的温度参数 (如果为None则使用固定温度)
            
        Returns:
            calibrated_probs: 校准后的概率
        """
        if learned_temperature is None:
            # 使用类别特定的温度参数
            # 对于不同类别可以使用不同的校准强度
            class_temperatures = torch.tensor([
                1.2,  # 阴性 - 轻微校准
                1.5,  # EGFR19 - 中等校准
                1.0,  # EGFR21 - 主导类，无需校准
                2.0,  # EGFR19+TP53 - 强校准（减少过度自信）
                2.5   # EGFR21+TP53 - 最强校准（减少过度自信）
            ], device=logits.device)
            
            # 对每个类别应用不同的温度
            calibrated_logits = torch.zeros_like(logits)
            for i in range(logits.size(1)):
                calibrated_logits[:, i] = logits[:, i] / class_temperatures[i]
            
            calibrated_probs = torch.softmax(calibrated_logits, dim=1)
        else:
            # 使用统一的学习温度参数
            calibrated_probs = torch.softmax(logits / learned_temperature, dim=1)
        
        return calibrated_probs
    
    def get_prediction_explanation(self, x):
        """
        获取预测解释
        
        Args:
            x: 输入特征
            
        Returns:
            explanation: 预测解释字典
        """
        inference_results = self.hierarchical_inference(x)
        outputs = self._last_hierarchical_outputs
        
        explanation = {
            'hierarchical_path': {
                'level1': {
                    'decision': 'Negative' if inference_results['level1_prediction'] == 0 else 'Positive',
                    'confidence': outputs['level1_probs'].max(dim=1)[0].item(),
                    'probabilities': outputs['level1_probs'][0].tolist()
                },
                'level2': {
                    'decision': 'EGFR19' if inference_results['level2_prediction'] == 0 else 'EGFR21',
                    'confidence': outputs['level2_probs'].max(dim=1)[0].item(),
                    'probabilities': outputs['level2_probs'][0].tolist()
                },
                'level3': {
                    'decision': 'No TP53' if inference_results['level3_prediction'] == 0 else 'With TP53',
                    'confidence': outputs['level3_probs'].max(dim=1)[0].item(),
                    'probabilities': outputs['level3_probs'][0].tolist()
                }
            },
            'final_prediction': {
                'class_id': inference_results['final_prediction'].item(),
                'class_name': ['Negative', 'EGFR19', 'EGFR21', 'EGFR19+TP53', 'EGFR21+TP53'][inference_results['final_prediction'].item()],
                'confidence': inference_results['confidence_scores'].item(),
                'uncertainty': inference_results['prediction_uncertainty'].item(),
                'calibrated_probabilities': inference_results['calibrated_probabilities'][0].tolist()
            },
            'disagreement_analysis': {
                'hierarchical_vs_final': inference_results['disagreement_rate'],
                'correction_applied': inference_results['hierarchical_prediction'].item() != inference_results['original_final_prediction'].item()
            }
        }
        
        return explanation

    def _get_dynamic_weights(self, epoch, total_epochs):
        """
        根据训练阶段动态调整层次化损失权重
        
        Args:
            epoch: 当前训练轮数
            total_epochs: 总训练轮数
            
        Returns:
            List[float]: [L1权重, L2权重, L3权重]
        """
        if epoch is None or total_epochs is None:
            # 如果没有提供epoch信息，使用默认权重
            # 🔧 降低权重总和，从0.75降到0.5，减少梯度叠加
            return [0.15, 0.2, 0.15]
        
        progress = epoch / total_epochs
        
        if progress < 0.3:  # 前30% - 先把层次头拉起来
            return [0.6, 1.0, 0.6]
        elif progress < 0.7:  # 中期 - 保持 L2 高权重
            return [0.5, 1.0, 0.6]
        else:  # 后期 - 略降 level，仍高于旧版
            return [0.4, 0.8, 0.5]

    def _check_temperature_stability(self):
        """检查温度参数的数值稳定性"""
        if hasattr(self, 'temperature'):
            temp_val = self.temperature.item()
            if temp_val <= 0.1 or temp_val > 10.0 or torch.isnan(self.temperature).any():
                print(f"⚠️  温度参数异常: {temp_val}, 重置为2.0")
                self.temperature.fill_(2.0)
                return False
        return True

class MultimodalCancerModel(nn.Module):
    """多模态癌症预测模型"""
    
    def _apply_qwen_lora_fix(self):
        """
        为Qwen模型应用LoRA兼容性修复
        解决'Qwen2Model' object has no attribute 'prepare_inputs_for_generation'错误
        """
        from transformers import Qwen2Model
        
        if not hasattr(Qwen2Model, 'prepare_inputs_for_generation'):
            logger.info("🔧 应用Qwen2Model LoRA兼容性修复...")
            
            def prepare_inputs_for_generation(self, input_ids, **kwargs):
                """为生成任务准备输入的占位符方法"""
                return {
                    "input_ids": input_ids,
                    "attention_mask": kwargs.get("attention_mask", None),
                }
            
            # 动态添加方法
            Qwen2Model.prepare_inputs_for_generation = prepare_inputs_for_generation
            logger.info("✅ Qwen2Model LoRA兼容性修复完成")
        else:
            logger.info("✅ Qwen2Model已有prepare_inputs_for_generation方法")
    
    def __init__(self, config=None):
        """
        初始化多模态癌症预测模型
        
        参数:
            config: 配置对象，包含模型参数
        """
        super().__init__()
        
        if config is None:
            # 如果未提供配置，使用默认配置
            from config import config as default_config
            config = default_config

        # 保存配置（用于GRPO/GPO损失与消融开关读取）
        self.config = config
            
        # 初始化各个模态的编码器
        # 1. 图像编码器（处理CT图像和掩码）- 升级为DINO v3
        logger.info("🔧 初始化图像编码器...")
        self.image_encoder = MedicalDINOv3(config)
        logger.info("✅ 图像编码器初始化完成 (基于DINO v3)")
        
        # 2. 文本编码器（使用Qwen2.5）
        self.text_model_name = config.MODEL_CONFIG['qwen']['model_name']
        if self.text_model_name.startswith("Qwen") or self.text_model_name.startswith("qwen"):
            # 🔧 LoRA兼容性修复：为Qwen2Model添加缺失的方法
            self._apply_qwen_lora_fix()
            # 导入必要的库
            from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig
            from peft import get_peft_model, LoraConfig, TaskType, prepare_model_for_kbit_training
            
            # 设置量化配置
            use_4bit = config.MODEL_CONFIG['qwen'].get('use_4bit', False)
            use_8bit = config.MODEL_CONFIG['qwen'].get('use_8bit', False)
            use_nested_quant = config.MODEL_CONFIG['qwen'].get('use_nested_quant', False)
            
            # 检查是否要使用量化
            if use_4bit:
                logger.info("使用4-bit量化加载Qwen2.5模型...")
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_use_double_quant=use_nested_quant,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16
                )
                
                # 使用量化配置加载模型
                self.text_encoder = AutoModel.from_pretrained(
                    self.text_model_name, 
                    quantization_config=bnb_config,
                    device_map="auto", 
                    trust_remote_code=True
                )
                
                # 为k-bit训练准备模型
                self.text_encoder = prepare_model_for_kbit_training(self.text_encoder)
            elif use_8bit:
                logger.info("使用8-bit量化加载Qwen2.5模型...")
                # 使用8bit加载模型
                self.text_encoder = AutoModel.from_pretrained(
                    self.text_model_name, 
                    load_in_8bit=True,
                    device_map="auto", 
                    trust_remote_code=True
                )
                # 为k-bit训练准备模型
                self.text_encoder = prepare_model_for_kbit_training(self.text_encoder)
            else:
                # 正常加载模型
                logger.info("常规方式加载Qwen2.5模型...")
                self.text_encoder = AutoModel.from_pretrained(
                    self.text_model_name, 
                    trust_remote_code=True
                )
            
            # 获取模型隐藏层维度
            text_dim = self.text_encoder.config.hidden_size
            logger.info(f"Qwen模型隐藏层维度: {text_dim}")
            
            # 添加文本特征投影层
            self.text_proj = nn.Sequential(
                nn.Linear(text_dim, 1024),
                nn.LayerNorm(1024),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(1024, 512),
                nn.LayerNorm(512),
                nn.ReLU(),
                nn.Dropout(0.1)
            )
            
            # 设置微调配置
            self.trainable = config.MODEL_CONFIG['qwen']['trainable']
            if self.trainable:
                # 使用LoRA进行高效微调
                try:
                    # 获取LoRA配置
                    lora_config = config.MODEL_CONFIG['qwen']['lora_config']
                    peft_config = LoraConfig(
                        r=lora_config['r'],
                        lora_alpha=lora_config['alpha'],
                        target_modules=lora_config['target_modules'],
                        lora_dropout=lora_config['dropout'],
                        bias=lora_config['bias'],
                        task_type=TaskType.CAUSAL_LM
                    )
                    
                    # 将文本编码器转换为PEFT模型
                    logger.info("应用LoRA到Qwen2.5模型...")
                    try:
                        self.text_encoder = get_peft_model(self.text_encoder, peft_config)
                    except AttributeError as e:
                        if "prepare_inputs_for_generation" in str(e):
                            logger.warning(f"PEFT兼容性问题: {e}")
                            logger.info("使用兼容性模式初始化LoRA...")
                            # 手动添加缺失的方法
                            if not hasattr(self.text_encoder, 'prepare_inputs_for_generation'):
                                self.text_encoder.prepare_inputs_for_generation = lambda *args, **kwargs: {}
                            self.text_encoder = get_peft_model(self.text_encoder, peft_config)
                        else:
                            raise
                    
                    # 打印可训练参数比例
                    trainable_params = sum(p.numel() for p in self.text_encoder.parameters() if p.requires_grad)
                    all_params = sum(p.numel() for p in self.text_encoder.parameters())
                    logger.info(f"可训练参数: {trainable_params:,} ({100 * trainable_params / all_params:.2f}% of {all_params:,})")
                    
                except ImportError as e:
                    logger.error(f"PEFT库缺失: {e}，将使用完全微调模式")
                    # 如果没有PEFT，设置所有参数可训练
                    for param in self.text_encoder.parameters():
                        param.requires_grad = True
            else:
                # 冻结文本编码器
                for param in self.text_encoder.parameters():
                    param.requires_grad = False
                    
            # 启用梯度检查点以节省显存
            if config.MODEL_CONFIG.get('training', {}).get('gradient_checkpointing', False):
                logger.info("启用梯度检查点以节省显存...")
                self.text_encoder.gradient_checkpointing_enable()
                
        else:
            # 使用默认的BERT或其他模型
            from transformers import AutoModel
            self.text_encoder = AutoModel.from_pretrained(self.text_model_name)
            text_dim = self.text_encoder.config.hidden_size
            
            # 添加文本特征投影层
            self.text_proj = nn.Sequential(
                nn.Linear(text_dim, 768),
                nn.LayerNorm(768),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(768, 512),
                nn.LayerNorm(512),
                nn.ReLU(),
                nn.Dropout(0.1)
            )
            
            # 默认冻结文本编码器
            for param in self.text_encoder.parameters():
                param.requires_grad = False
        
        # 3. RAG模型用于获取知识特征
        if hasattr(config.MODEL_CONFIG['rag'], 'use_lightrag') and config.MODEL_CONFIG['rag']['use_lightrag']:
            from utils.graph import GraphRAGRetriever
            self.rag_model = GraphRAGRetriever(
                model_name=config.MODEL_CONFIG['rag'].get('model_name', 'gemma3:4b'),
                feature_dim=config.MODEL_CONFIG['fusion']['knowledge_dim'],
                embedding_model=config.MODEL_CONFIG['rag'].get('embedding_model', 'nomic-embed-text')
            )
            # 始终冻结RAG模型
            self.rag_trainable = False
        else:
            self.rag_model = None
        
        # 🆕 可学习的多层文本特征融合权重 (替代固定权重)
        # 对于Qwen-7B (32层), 我们提取4层特征进行融合
        self.layer_fusion_weights = nn.Parameter(torch.tensor([1.0, 1.5, 2.0, 2.5]), requires_grad=True)
        logger.info("✅ 初始化可学习的层融合权重参数")
        
        # 🆕 病理图像编码器 (ConvNeXt_v2) - 冻结权重
        self._init_pathology_encoder(config)
        
        # 特征融合层
        knowledge_dim = config.MODEL_CONFIG['fusion']['knowledge_dim']
        # 🔧 修复：从配置文件读取正确的维度，不再硬编码
        text_dim = config.MODEL_CONFIG['fusion'].get('text_dim', 3584)  # Qwen2.5-7B = 3584
        clinical_dim = 16  # 🔧 修复：数据集实际提供16维临床特征
        fusion_dim = config.MODEL_CONFIG['fusion'].get('fused_dim', 768)
        
        # 🆕 病理特征维度 (ConvNeXt_v2 Large = 1536)
        pathology_dim = config.MODEL_CONFIG.get('pathology', {}).get('feature_dim', 1536)
        
        logger.info(f"📐 融合层维度配置: image=1024, text={text_dim}, clinical={clinical_dim}, knowledge={knowledge_dim}, pathology={pathology_dim}, fusion={fusion_dim}")
        
        self.fusion_layer = EnhancedMultimodalFusion(
            image_dim=1024,
            text_dim=text_dim,      # 🔧 使用配置值3584
            clinical_dim=clinical_dim,  # 🔧 使用正确的16维
            knowledge_dim=knowledge_dim,
            pathology_dim=pathology_dim,  # 🆕 病理特征维度
            fusion_dim=fusion_dim,
            use_cross_modal_attention=bool(config.MODEL_CONFIG.get('fusion', {}).get('use_cross_modal_attention', False)),
            num_attention_heads=int(config.MODEL_CONFIG.get('fusion', {}).get('num_attention_heads', 8)),
            use_knowledge_gate=bool(config.MODEL_CONFIG.get('fusion', {}).get('use_knowledge_gate', True)),
        )
        
        # 🎯 优化的分类器 - 适配新的融合层输出
        # 动态计算分类器输入维度
        fusion_output_dim = self.fusion_layer.fusion_dim
        # 获取dropout配置
        dropout = config.TRAIN_CONFIG.get('dropout', 0.1)
        use_hierarchical = True
        try:
            use_hierarchical = bool(getattr(config, 'CLASSIFIER_CONFIG', {}).get('use_hierarchical', True))
        except Exception:
            use_hierarchical = True
        self.classifier = Classifier(
            input_dim=fusion_output_dim,  # 使用融合层实际输出维度
            hidden_dim=1024,  # 适度减小隐藏维度提高效率
            num_classes=5,  # 5分类：0-阴性，1-EGFR19，2-EGFR21，3-EGFR19+TP53，4-EGFR21+TP53
            dropout=dropout,  # 使用配置的dropout率
            use_hierarchical=use_hierarchical,
            final_without_level_probs=bool(
                getattr(config, "CLASSIFIER_CONFIG", {}).get("final_without_level_probs", False)
            ),
        )
        # Final←Level 是否 detach（默认 False，便于层次头学习）
        try:
            detach_lp = bool(getattr(config, "LOSS_CONFIG", {}).get("detach_level_probs", False))
        except Exception:
            detach_lp = False
        self.classifier._detach_level_probs = detach_lp
        logger.info(f"Classifier detach_level_probs={detach_lp}")
        # M0-Focal flag
        try:
            use_m0_focal = bool(getattr(config, "CLASSIFIER_CONFIG", {}).get("use_m0_focal", False))
        except Exception:
            use_m0_focal = False
        self.classifier.use_m0_focal = bool(use_m0_focal and (not use_hierarchical))
        if self.classifier.use_m0_focal:
            logger.info("M0-Focal: flat_classifier + shared final_head_focal_loss")
        # M0 扁平头：层次头不参与 forward/loss，冻结以免 DDP find_unused 误跟踪
        if not use_hierarchical:
            for head_name in (
                "level1_classifier",
                "level2_classifier",
                "level3_classifier",
                "final_classifier",
            ):
                head = getattr(self.classifier, head_name, None)
                if head is None:
                    continue
                for param in head.parameters():
                    param.requires_grad = False
            logger.info("M0: 已冻结未使用的层次分类头 (L1/L2/L3/final)")
        
        # 训练模式
        self.train_mode = config.MODEL_CONFIG['qwen'].get('train_mode', 'sft')
        
        # 🆕 输出融合权重 (ConvNeXt预测 + 原始分类器预测)
        # loss 走 classifier 缓存而非融合后 logits，故默认不训练该权重，避免 DDP unused 冲突
        self.output_fusion_weight = nn.Parameter(torch.tensor(0.3), requires_grad=False)
        logger.info("✅ 初始化输出融合权重参数 (requires_grad=False，loss 不依赖融合 logits)")
    
    def _init_pathology_encoder(self, config):
        """
        🆕 初始化病理图像编码器 (ConvNeXt_v2)
        
        - 加载预训练权重
        - 冻结所有参数
        - 仅使用特征提取功能
        """
        # 获取配置
        pathology_config = config.MODEL_CONFIG.get('pathology', {})
        
        # 🔧 检查是否启用病理分支
        if not pathology_config.get('enabled', False):
            logger.info("⏭️ 病理分支已禁用 (config.pathology.enabled=false)")
            # 使用 object.__setattr__ 绕过 nn.Module 的子模块注册，避免被DDP处理
            object.__setattr__(self, '_pathology_encoder', None)
            self.use_pathology = False
            self.pathology_feature_dim = 0
            return
        
        try:
            from utils.ConvNeXt_v2.convnextv2_model import convnextv2_large
            checkpoint_path = pathology_config.get('checkpoint_path', 'checkpoints/ConvNeXt.pth')
            model_type = pathology_config.get('model_type', 'convnextv2_large')
            num_classes = pathology_config.get('num_classes', 5)
            use_head_dropout = pathology_config.get('use_head_dropout', True)
            head_dropout_rate = pathology_config.get('head_dropout_rate', 0.4)
            
            logger.info(f"🔧 初始化病理编码器: {model_type}")
            
            # 创建模型 - 使用 object.__setattr__ 绕过 nn.Module 的子模块注册
            # 这样病理编码器不会被DDP处理，避免DDP初始化时广播大量冻结参数
            pathology_encoder = convnextv2_large(num_classes=num_classes)
            
            # 如果训练时使用了head_dropout，需要替换head结构
            if use_head_dropout and head_dropout_rate > 0:
                in_features = pathology_encoder.head.in_features
                out_features = pathology_encoder.head.out_features
                pathology_encoder.head = nn.Sequential(
                    nn.Dropout(p=head_dropout_rate),
                    nn.Linear(in_features, out_features)
                )
            
            # 加载预训练权重
            import os
            if os.path.exists(checkpoint_path):
                logger.info(f"📦 加载病理编码器权重: {checkpoint_path}")
                checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
                
                # 尝试不同的checkpoint格式
                if 'model' in checkpoint:
                    state_dict = checkpoint['model']
                elif 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                elif 'model_ema' in checkpoint:
                    state_dict = checkpoint['model_ema']
                else:
                    state_dict = checkpoint
                
                # 处理可能的key前缀
                if any(k.startswith('module.') for k in state_dict.keys()):
                    state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
                
                # 加载权重
                msg = pathology_encoder.load_state_dict(state_dict, strict=False)
                if msg.missing_keys:
                    logger.warning(f"病理编码器缺失的keys: {len(msg.missing_keys)}个")
                if msg.unexpected_keys:
                    logger.warning(f"病理编码器意外的keys: {len(msg.unexpected_keys)}个")
                
                logger.info("✅ 病理编码器权重加载成功")
            else:
                logger.warning(f"⚠️ 病理编码器权重文件不存在: {checkpoint_path}，使用随机初始化")
            
            # 🔒 冻结病理编码器所有参数
            for param in pathology_encoder.parameters():
                param.requires_grad = False
            logger.info("🔒 病理编码器参数已冻结")
            
            # 记录特征维度
            self.pathology_feature_dim = pathology_encoder.norm.normalized_shape[0]  # 1536 for Large
            logger.info(f"📐 病理特征维度: {self.pathology_feature_dim}")
            
            # 使用 object.__setattr__ 存储，绕过 nn.Module 的子模块注册
            object.__setattr__(self, '_pathology_encoder', pathology_encoder)
            self.use_pathology = True
            
        except Exception as e:
            logger.error(f"❌ 初始化病理编码器失败: {e}")
            logger.warning("将禁用病理分支")
            object.__setattr__(self, '_pathology_encoder', None)
            self.use_pathology = False
            self.pathology_feature_dim = 0
    
    def to(self, *args, **kwargs):
        """覆盖to方法，确保病理编码器也被移动到正确设备"""
        # 先调用父类的to方法
        result = super().to(*args, **kwargs)
        # 如果有病理编码器，也移动它
        if hasattr(self, '_pathology_encoder') and self._pathology_encoder is not None:
            self._pathology_encoder = self._pathology_encoder.to(*args, **kwargs)
        return result
    
    def cuda(self, device=None):
        """覆盖cuda方法，确保病理编码器也被移动到GPU"""
        result = super().cuda(device)
        if hasattr(self, '_pathology_encoder') and self._pathology_encoder is not None:
            self._pathology_encoder = self._pathology_encoder.cuda(device)
        return result
        
    def forward(self, 
             ct_images=None, 
             mask_images=None, 
             overlay_images=None,  # 🆕 带病灶标注的overlay图像
             pathology_images=None,  # [B,3,H,W] or [B,N,3,H,W]
             text_inputs=None, 
             clinical_features=None,
             knowledge_features=None,
             has_pathology=None,
             pathology_n_slides=None):
        """
        前向传播函数 - 处理多模态输入并返回预测结果
        🆕 支持病理图像输入
        
        参数:
            ct_images: CT图像 [batch_size, 1, height, width]
            mask_images: 掩码图像 [batch_size, 1, height, width]
            overlay_images: 🆕 带红色病灶标注的图像 [batch_size, 3, height, width]
            pathology_images: [B,3,H,W] 或 [B,N,3,H,W]（多图 encode 后特征 mean-pool）
            text_inputs: 文本输入 (input_ids, attention_mask) 元组
            clinical_features: 临床特征 [batch_size, num_clinical_features]
            knowledge_features: 知识图谱特征 [batch_size, knowledge_dim]
            has_pathology: 可选 [B] bool；False 时特征置零
            pathology_n_slides: 可选 [B]；多图 pad 时的有效张数
            
        返回:
            logits: 分类预测 [batch_size, num_classes]
            outputs: 包含额外信息的字典（如注意力权重、门控值等）
        """
        outputs = {}
        pathology_features = None
        pathology_logits = None
        
        # 处理图像特征（如果提供）- 🆕 现在支持overlay图像
        if ct_images is not None and mask_images is not None:
            # 传递overlay_images给image_encoder（如果有）
            image_features = self.image_encoder(ct_images, mask_images, overlay_images)
            outputs['image_features'] = image_features
        
        # 🆕 处理病理图像特征 (ConvNeXt_v2) — Phase-2: multi-slide mean-pool + mask
        if pathology_images is not None and self.use_pathology and self._pathology_encoder is not None:
            from mujic.pathology_policy import (
                encode_pathology_batch,
            )

            hp = has_pathology
            if hp is not None and not isinstance(hp, torch.Tensor):
                hp = torch.tensor([bool(x) for x in hp], device=pathology_images.device)
            elif isinstance(hp, torch.Tensor):
                hp = hp.to(device=pathology_images.device)

            n_sl = pathology_n_slides
            if isinstance(n_sl, torch.Tensor):
                n_sl = n_sl.to(device=pathology_images.device)

            with torch.no_grad():  # 病理编码器已冻结，确保不计算梯度
                pathology_features = encode_pathology_batch(
                    self._pathology_encoder.forward_features,
                    pathology_images,
                    has_pathology=hp,
                    n_slides=n_sl,
                )
                # logits head on pooled features (single vector per sample)
                pathology_logits = self._pathology_encoder.head(pathology_features)
            outputs['pathology_features'] = pathology_features
            outputs['pathology_logits'] = pathology_logits
            if hp is not None:
                outputs['has_pathology'] = hp.float().view(-1, 1)
        
        # 🚀 增强的Qwen2.5文本特征提取 - 多层特征融合
        if text_inputs is not None:
            input_ids, attention_mask = text_inputs
            
            # 检查是否是Qwen模型
            if self.text_model_name.startswith("Qwen") or self.text_model_name.startswith("qwen"):
                # Qwen模型的增强调用方式 - 提取多层特征
                text_outputs = self.text_encoder(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    return_dict=True,
                    output_hidden_states=True  # 获取所有隐藏层
                )
                
                # 🎯 修正: 获取最后一个有效token的索引 (padding通常在右侧)
                # attention_mask: [batch, seq_len], 1为有效, 0为padding
                # 最后一个有效token的索引 = sum(mask) - 1
                last_token_indices = attention_mask.sum(dim=1) - 1
                
                # 🎯 多层特征提取策略 - 提取关键层特征
                # 对于14B模型，提取后几层特征进行融合
                num_layers = len(text_outputs.hidden_states)
                if num_layers >= 48:  # 14B模型有48层
                    # 提取第40, 44, 47, 48层特征 (深层语义)
                    extract_layers = [40, 44, 47, num_layers-1]
                elif num_layers >= 24:  # 7B模型有32层
                    # 提取第20, 24, 28, 32层特征
                    extract_layers = [20, 24, 28, num_layers-1]
                else:
                    # 小模型，提取后4层
                    extract_layers = [max(0, num_layers-4), max(0, num_layers-3), 
                                    max(0, num_layers-2), num_layers-1]
                
                # 提取多层Last Token特征 (而非错误的CLS token 0)
                layer_features = []
                batch_indices = torch.arange(input_ids.shape[0], device=input_ids.device)

                for layer_idx in extract_layers:
                    # [batch, seq, hidden] -> [batch, hidden] using advanced indexing
                    layer_state = text_outputs.hidden_states[layer_idx]
                    layer_feat = layer_state[batch_indices, last_token_indices, :]
                    layer_features.append(layer_feat)
                
                # 🔄 层间注意力融合 - 使用可学习权重
                if len(layer_features) > 1:
                    # 将多层特征堆叠为序列 [batch, num_layers, hidden_dim]
                    layer_stack = torch.stack(layer_features, dim=1)
                    
                    # 🆕 使用可学习的融合权重 (替代固定tensor)
                    # self.layer_fusion_weights 是可训练参数
                    num_layers = len(layer_features)
                    fusion_weights = self.layer_fusion_weights[:num_layers]
                    weights = torch.softmax(fusion_weights, dim=0)
                    text_features = torch.sum(layer_stack * weights.view(1, -1, 1), dim=1)
                else:
                    text_features = layer_features[0]
                    weights = None
                    
                # 记录多层特征信息
                outputs['qwen_layer_features'] = layer_features
                outputs['qwen_fusion_weights'] = weights
                
            else:
                # 其他模型的调用方式
                text_outputs = self.text_encoder(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    return_dict=True
                )
                # 使用CLS标记作为文本表示
                text_features = text_outputs.last_hidden_state[:, 0, :]
            
            # 🔄 不再需要动态重新创建投影层，因为融合层已经处理了维度适配
            # 直接使用原始的Qwen特征，让融合层处理维度转换
            pass  # 跳过文本特征投影，融合层会处理所有维度适配
            
            # 🚀 直接使用Qwen原始特征，让融合层处理维度转换
            outputs['text_features'] = text_features
            outputs['text_feature_dim'] = text_features.size(-1)  # 记录实际维度
            
        # 处理临床特征（如果提供）
        if clinical_features is not None:
            outputs['clinical_features'] = clinical_features
            
        # 处理知识图谱特征（如果提供）
        if knowledge_features is not None:
            outputs['knowledge_features'] = knowledge_features
            
        # 🔧 使用显式命名参数调用融合层，避免特征类型混淆
        # 🆕 添加病理特征参数
        fused_features, attention_weights, gate_value, pathology_gate = self.fusion_layer(
            image_features=outputs.get('image_features'),
            text_features=outputs.get('text_features'),
            clinical_features=clinical_features,
            knowledge_features=knowledge_features,
            pathology_features=pathology_features  # 🆕 病理特征
        )
        
        # 记录注意力权重和门控值
        if attention_weights is not None:
            outputs['attention_weights'] = attention_weights
        if gate_value is not None:
            outputs['knowledge_gate'] = gate_value
        if pathology_gate is not None:
            outputs['pathology_gate'] = pathology_gate  # 🆕 病理融合权重
            
        # 记录融合特征
        outputs['fused_features'] = fused_features
        
        # 通过分类器处理融合特征
        main_logits = self.classifier(fused_features)
        
        # ✅ DDP 兼容性修复:
        # 当使用 find_unused_parameters=True 时，DDP 会从 forward 的返回值出发做 autograd 图遍历，
        # 以识别“本轮用到的参数”。而层次化损失使用的是 classifier 内部缓存的
        # `_last_hierarchical_outputs`（level1/2/3 logits 等），这些张量如果不在 forward 返回值里，
        # DDP 可能会误判对应 head 的参数为 unused，并在 backward 时触发:
        #   "Expected to mark a variable ready only once"
        # 因此把层次化输出也挂到 outputs 上（不改变数值，仅用于 DDP 正确追踪计算图）。
        if hasattr(self.classifier, "_last_hierarchical_outputs"):
            outputs["hierarchical_outputs"] = self.classifier._last_hierarchical_outputs
        
        # 🔧 修复: 移除错误的expand逻辑，添加正确的维度检查
        batch_size = fused_features.size(0)
        
        # 🚨 关键修复: Classifier应该始终返回[batch_size, num_classes]
        # 如果不是，说明模型架构有问题，不应该用expand"修复"
        if main_logits.dim() == 1:
            # 这种情况不应该发生，如果发生说明Classifier有问题
            raise RuntimeError(f"Classifier返回了1维logits {main_logits.shape}，期望[{batch_size}, 5]。"
                             f"这表明模型架构有问题，请检查Classifier定义。")
        elif main_logits.dim() != 2:
            raise RuntimeError(f"Classifier返回了{main_logits.dim()}维logits {main_logits.shape}，期望2维[{batch_size}, 5]")
        elif main_logits.size(0) != batch_size:
            raise RuntimeError(f"Classifier返回的批次大小不匹配: 得到{main_logits.size(0)}，期望{batch_size}")
        elif main_logits.size(1) != 5:
            raise RuntimeError(f"Classifier返回的类别数不匹配: 得到{main_logits.size(1)}，期望5")
        
        # 🆕 输出融合: 结合主分类器和病理分类器的预测
        fuse_logits = bool(self.config.MODEL_CONFIG.get('pathology', {}).get('fuse_logits', True))
        if pathology_logits is not None and self.use_pathology and fuse_logits:
            # 使用可学习的融合权重
            # output_fusion_weight 表示病理分类器的权重 (0-1)
            fusion_weight = torch.sigmoid(self.output_fusion_weight)  # 确保在0-1范围内
            
            # 加权融合: final = (1-w) * main + w * pathology
            logits = (1 - fusion_weight) * main_logits + fusion_weight * pathology_logits
            outputs['fusion_weight'] = fusion_weight.item()
            outputs['main_logits'] = main_logits
        else:
            logits = main_logits
        
        outputs['logits'] = logits
        
        # ------------------------------------------------------------------
        # DDP safety: avoid returning extra grad-tracking tensors
        # ------------------------------------------------------------------
        # DDP(find_unused_parameters=True) 会基于 forward 返回值里“requires_grad=True”的
        # tensor 来做计算图遍历与未使用参数判定。如果我们返回大量中间特征（image_features、
        # fused_features、attention_weights 等），但 loss 只依赖层次化输出（缓存于 classifier），
        # 就可能触发 DDP 的 reduction 同步错误。
        #
        # 这里在【训练 + 分布式已初始化】时：
        # - 仅保留 outputs["hierarchical_outputs"]（flat / 层次化 loss 都读这里）
        # - 顶层 logits 一律 detach：病理 fuse_logits 会把 output_fusion_weight
        #   挂进返回 logits，但 loss 不依赖它，否则 DDP 报
        #   "Expected to have finished reduction... Parameter indices ... did not receive grad"
        # - 其它中间特征 detach，仅用于日志/可视化
        if self.training:
            try:
                import torch.distributed as dist  # lazy import
                if dist.is_available() and dist.is_initialized():
                    def _detach_tree(val):
                        if torch.is_tensor(val):
                            return val.detach()
                        if isinstance(val, dict):
                            return {k: _detach_tree(v) for k, v in val.items()}
                        if isinstance(val, list):
                            return [_detach_tree(v) for v in val]
                        if isinstance(val, tuple):
                            return tuple(_detach_tree(v) for v in val)
                        return val

                    for k in list(outputs.keys()):
                        if k == "hierarchical_outputs":
                            continue
                        outputs[k] = _detach_tree(outputs[k])

                    logits = logits.detach()
                    outputs["logits"] = logits
            except Exception:
                # 不影响训练主路径
                pass
        
        return logits, outputs
    
    def _compute_gpo_loss(self,
                         logits: torch.Tensor,
                         label: torch.Tensor,
                         fused_features: torch.Tensor,
                         text_features: torch.Tensor,
                         relevance_score: torch.Tensor) -> torch.Tensor:
        """计算GPO模式的损失"""
        # 分类损失 - 使用交叉熵损失进行多分类
        cls_loss = F.cross_entropy(logits, label.long())
        
        # 对比损失
        # 归一化特征
        fused_norm = F.normalize(fused_features, dim=1)
        text_norm = F.normalize(text_features, dim=1)
        
        # 计算相似度矩阵
        similarity = torch.matmul(fused_norm, text_norm.t())
        
        # 创建正样本对
        pos_pairs = torch.eye(similarity.size(0), device=similarity.device)
        
        # 计算对比损失
        contrastive_loss = F.binary_cross_entropy_with_logits(
            similarity,
            pos_pairs
        )
        
        # 知识相关性损失
        relevance_loss = F.mse_loss(
            relevance_score,
            torch.ones_like(relevance_score)
        )
        
        # 组合损失
        total_loss = (
            cls_loss + 
            self.config.MODEL_CONFIG['qwen']['contrastive_weight'] * contrastive_loss +
            self.config.MODEL_CONFIG['rag'].get('relevance_weight', 0.1) * relevance_loss
        )
        
        return total_loss

    def _compute_grpo_loss(self,
                          logits: torch.Tensor,
                          label: torch.Tensor,
                          fused_features: torch.Tensor,
                          text_features: torch.Tensor,
                          relevance_score: torch.Tensor) -> torch.Tensor:
        """计算GRPO模式的损失函数"""
        # 获取配置参数
        beta = self.config.MODEL_CONFIG.get('grpo', {}).get('beta', 0.1)
        num_generations = self.config.MODEL_CONFIG.get('grpo', {}).get('num_generations', 3)
        
        # 1. 分类损失 - 使用交叉熵损失进行多分类
        cls_loss = F.cross_entropy(logits, label.long())
        
        # 2. 计算奖励
        with torch.no_grad():
            # 对于多分类，使用softmax和argmax获取预测类别
            pred_probs = F.softmax(logits, dim=-1)
            pred_class = torch.argmax(pred_probs, dim=-1)
            rewards = (pred_class == label.long()).float()
            
            # 结合知识相关性分数
            rewards = rewards * (0.7 + 0.3 * relevance_score)
            
            mean_reward = rewards.mean()
            std_reward = rewards.std() + 1e-8
            advantages = (rewards - mean_reward) / std_reward
        
        # 3. 计算KL散度
        with torch.no_grad():
            ref_logits = logits.clone()
        
        # 对于多分类，使用softmax概率分布计算KL散度
        current_probs = F.softmax(logits, dim=-1)
        ref_probs = F.softmax(ref_logits, dim=-1)
        
        # KL散度: KL(ref || current)
        kl_div = F.kl_div(
            F.log_softmax(logits, dim=-1),
            ref_probs,
            reduction='none'
        ).sum(dim=-1)
        
        # 4. 组合GRPO损失
        weighted_kl = advantages * beta * kl_div
        exploration_term = -weighted_kl.mean()
        
        # 最终GRPO损失
        grpo_loss = cls_loss + exploration_term
        
        # 记录损失组件
        self.loss_components = {
            "cls_loss": cls_loss.item(),
            "kl_div": kl_div.mean().item(),
            "advantages": advantages.mean().item(),
            "exploration_term": exploration_term.item(),
            "relevance_score": relevance_score.mean().item(),
            "total_loss": grpo_loss.item()
        }
        
        return grpo_loss 
    
    def freeze_vision_branch(self):
        """冻结视觉分支 - 在SFT/GRPO/Final所有阶段都调用"""
        if hasattr(self.image_encoder, 'freeze_dino_model'):
            self.image_encoder.freeze_dino_model()
        
        logger.info("🔒 视觉分支(纯DINO v3)已完全冻结，仅推理模式")
    
    def train(self, mode=True):
        """重写train方法，根据解冻设置管理视觉分支"""
        super().train(mode)
        # 检查是否有解冻管理器，如果有则不强制冻结
        if hasattr(self.image_encoder, 'unfreezing_manager'):
            # 有解冻管理器，说明启用了DINO解冻，不覆盖设置
            logger.info("🔓 DINO v3解冻管理器已启用，保持当前解冻状态")
        else:
            # 没有解冻管理器，按原逻辑冻结视觉分支
            self.freeze_vision_branch()