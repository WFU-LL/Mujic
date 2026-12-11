"""
多模态癌症预测模型训练模块
支持SFT、GPO、GRPO和Final阶段训练
"""

import os
import sys
import copy
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import numpy as np
import logging
import asyncio
import nest_asyncio
from typing import Optional, Tuple, Dict, List, Any, Union
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import AutoTokenizer, AutoModel
from peft import get_peft_model, LoraConfig, TaskType


class FocalLoss(nn.Module):
    """Focal Loss实现，用于处理类别不平衡问题"""
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        
        if self.alpha is not None:
            if isinstance(self.alpha, (float, int)):
                alpha_t = self.alpha
            else:
                alpha_t = self.alpha.gather(0, targets)
            focal_loss = alpha_t * focal_loss
            
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

# 添加项目根目录到Python路径
sys.path.append(os.path.abspath(os.path.dirname(os.path.dirname(__file__))))

from utils.model import MultimodalCancerModel
from dataset import MultimodalCancerDataset, create_datasets
from monitor_training import TrainingMonitor
from utils.balanced_sampler import ValidDataBalancedSampler

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 初始化nest_asyncio，用于异步知识图谱查询
nest_asyncio.apply()

# 设置matplotlib为非交互模式，避免图形显示问题
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端

def setup_model(config: Any, unfreeze_dino_layers: int = 0) -> MultimodalCancerModel:
    """
    初始化多模态癌症预测模型。
    
    Args:
        config: 配置对象。
        unfreeze_dino_layers: 解冻DINO v3最后N层 (0=完全冻结)
        
    Returns:
        MultimodalCancerModel: 初始化的模型。
    """
    try:
        # 尝试初始化模型
        model = MultimodalCancerModel(config)
        
        # 应用DINO解冻策略
        if unfreeze_dino_layers > 0:
            try:
                from utils.dino_unfreezing import modify_medical_dino_for_unfreezing
                model.image_encoder = modify_medical_dino_for_unfreezing(
                    model.image_encoder, 
                    unfreeze_layers=unfreeze_dino_layers
                )
                logger.info(f"🔓 DINO v3解冻策略已应用: 最后{unfreeze_dino_layers}层")
            except Exception as e:
                logger.warning(f"⚠️ DINO解冻失败，保持完全冻结: {e}")
        
        # 打印模型信息
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())
        
        logger.info(f"模型初始化成功: {total_params:,} 总参数, {trainable_params:,} 可训练参数 ({trainable_params/total_params:.2%})")
        logger.info(f"训练模式: {config.MODEL_CONFIG['qwen']['train_mode']}")
        
        if unfreeze_dino_layers > 0:
            logger.info(f"🧬 DINO v3状态: 最后{unfreeze_dino_layers}层解冻参与训练")
        
        # 检查文本编码器是否可训练
        if config.MODEL_CONFIG['qwen']['trainable']:
            logger.info("文本编码器将被训练（使用LoRA）")
        else:
            logger.info("文本编码器已冻结，不会被训练")
            
        # 检查是否启用了LoRA微调
        if config.MODEL_CONFIG['qwen']['trainable']:
            text_model_config = config.MODEL_CONFIG['qwen']
            if 'lora_config' in text_model_config:
                logger.info("Setting up LoRA for text encoder...")
                
                # 获取LoRA配置
                lora_config = text_model_config['lora_config']
                peft_config = LoraConfig(
                    r=lora_config['r'],
                    lora_alpha=lora_config['alpha'],
                    target_modules=lora_config['target_modules'],
                    lora_dropout=lora_config['dropout'],
                    bias=lora_config['bias'],
                    task_type=TaskType.CAUSAL_LM
                )
                
                # 将文本编码器转换为PEFT模型
                try:
                    model.text_encoder = get_peft_model(model.text_encoder, peft_config)
                    logger.info(f"LoRA配置应用于文本编码器: {peft_config}")
                except AttributeError as e:
                    if "prepare_inputs_for_generation" in str(e):
                        logger.warning(f"PEFT兼容性问题: {e}")
                        logger.info("使用兼容性模式初始化LoRA...")
                        # 手动添加缺失的方法
                        if not hasattr(model.text_encoder, 'prepare_inputs_for_generation'):
                            model.text_encoder.prepare_inputs_for_generation = lambda *args, **kwargs: {}
                        model.text_encoder = get_peft_model(model.text_encoder, peft_config)
                        logger.info(f"LoRA配置应用于文本编码器（兼容模式）: {peft_config}")
                    else:
                        raise

        return model
    except Exception as e:
        logger.error(f"模型初始化失败: {e}")
        # 重新引发异常以便上层捕获并处理
        raise

def setup_optimizer(model: MultimodalCancerModel, config: Any, dino_lr_scale: float = 0.1) -> torch.optim.Optimizer:
    """
    设置优化器。
    
    Args:
        model: 多模态癌症模型。
        config: 配置对象。
        
    Returns:
        torch.optim.Optimizer: 优化器。
    """
    joint_kind = (getattr(config, "CLASSIFIER_CONFIG", {}) or {}).get("joint_leaf")
    if joint_kind in {"b0", "h1"}:
        from mujic.train_diag import (
            assert_classifier_params_in_optimizer,
            build_joint_param_groups,
            FEATURE_LR as _DEF_FEAT_LR,
            FUSION_LR as _DEF_FUS_LR,
            HEAD_LR as _DEF_HEAD_LR,
        )

        joint_cfg = getattr(config, "CLASSIFIER_CONFIG", {}) or {}
        groups, report = build_joint_param_groups(
            model,
            head_lr=float(joint_cfg.get("head_lr", _DEF_HEAD_LR)),
            feature_lr=float(joint_cfg.get("feature_lr", _DEF_FEAT_LR)),
            fusion_lr=float(joint_cfg.get("fusion_lr", _DEF_FUS_LR)),
        )
        optimizer = torch.optim.AdamW(
            groups,
            weight_decay=float(config.TRAIN_CONFIG["weight_decay"]),
        )
        assert_classifier_params_in_optimizer(model, optimizer)
        for row in report:
            logger.info(
                "joint optimizer group name=%s n=%s lr=%s examples=%s",
                row["name"],
                row["n_params"],
                row["lr"],
                row["examples"],
            )
        logger.info("顺序已满足: 替换分类头 → requires_grad → to(device) → DDP → 创建 optimizer")
        return optimizer

    # 区分不同参数组，为不同组件设置不同的学习率
    text_encoder_params = []
    image_encoder_params = []
    dino_unfrozen_params = []
    other_params = []
    
    # 检查哪些参数需要更新
    for name, param in model.named_parameters():
        if param.requires_grad:
            if 'text_encoder' in name:
                text_encoder_params.append(param)
            elif 'image_encoder' in name:
                # 检查是否是DINO解冻层
                # 处理DDP包装的模型
                image_encoder = model.module.image_encoder if hasattr(model, 'module') else model.image_encoder
                if hasattr(image_encoder, 'unfreezing_manager'):
                    unfrozen_params = image_encoder.unfreezing_manager.get_unfrozen_parameters()
                    # 使用id比较而不是张量值比较
                    is_dino_unfrozen = any(param is unfrozen_param for unfrozen_param in unfrozen_params)
                    if is_dino_unfrozen:
                        dino_unfrozen_params.append(param)
                    else:
                        image_encoder_params.append(param)
                else:
                    image_encoder_params.append(param)
            else:
                other_params.append(param)
    
    # 设置参数组
    param_groups = []
    
    # 确保学习率是数值类型
    base_lr = float(config.TRAIN_CONFIG['learning_rate'])
    
    # 文本编码器通常需要较小的学习率
    if text_encoder_params and config.MODEL_CONFIG['qwen']['trainable']:
        # 🔑 修复: 优先使用命令行指定的学习率，文本编码器使用更小的学习率
        text_lr = base_lr / 10  # 文本编码器使用主学习率的1/10
        param_groups.append({'params': text_encoder_params, 'lr': text_lr})
        logger.info(f"文本编码器使用学习率: {text_lr} (主学习率的1/10)")
    
    # DINO解冻层参数 - 使用更小的学习率
    if dino_unfrozen_params:
        dino_lr = base_lr * dino_lr_scale
        param_groups.append({'params': dino_unfrozen_params, 'lr': dino_lr})
        logger.info(f"🔓 DINO解冻层使用学习率: {dino_lr} (缩放因子: {dino_lr_scale})")
    
    # 图像编码器其他参数
    if image_encoder_params:
        img_lr = base_lr
        param_groups.append({'params': image_encoder_params, 'lr': img_lr})
        logger.info(f"图像编码器使用学习率: {img_lr}")
    
    # 其他参数（融合层、分类器等）
    if other_params:
        param_groups.append({'params': other_params, 'lr': base_lr})
    
    # 创建AdamW优化器
    optimizer = torch.optim.AdamW(
        param_groups,
        weight_decay=float(config.TRAIN_CONFIG['weight_decay'])
    )
    
    return optimizer

def get_batch_knowledge_features(rag_model, patient_ids, case_descriptions, device):
    """
    获取批次的知识图谱特征
    
    Args:
        rag_model: 知识图谱检索模型
        patient_ids: 患者ID列表
        case_descriptions: 病例描述列表
        device: 设备
        
    Returns:
        torch.Tensor: 知识特征
    """
    knowledge_features_list = []
    
    for pid, desc in zip(patient_ids, case_descriptions):
        # 获取知识特征
        result = rag_model.get_knowledge_features(pid, desc)
        if result:
            knowledge_features_list.append(result["features"])
        else:
            # 如果没有获取到特征，添加零张量
            zero_features = torch.zeros(1, rag_model.embedding_dim)
            knowledge_features_list.append(zero_features)
    
    # 将特征堆叠为批次
    if knowledge_features_list:
        knowledge_features = torch.cat(knowledge_features_list, dim=0).to(device)
        return knowledge_features
    
    return None

def adversarial_loss(model, ct_images, mask_images, text_ids, text_mask, knowledge_features, labels, device, epsilon=0.01):
    """
    计算对抗性损失
    
    Args:
        model: 模型
        ct_images: CT图像
        mask_images: 掩码图像
        text_ids: 文本ID
        text_mask: 文本掩码
        knowledge_features: 知识特征
        labels: 标签
        device: 设备
        epsilon: 对抗强度
        
    Returns:
        torch.Tensor: 对抗性损失
    """
    # 创建输入的副本并要求梯度
    ct_images_adv = ct_images.clone().detach().requires_grad_(True)
    mask_images_adv = mask_images.clone().detach().requires_grad_(True)
    
    # 前向传播
    outputs = model(
        ct_images=ct_images_adv,
        mask_images=mask_images_adv,
        text_inputs=(text_ids, text_mask),
        knowledge_features=knowledge_features
    )
    
    # 计算标准损失
    loss = F.cross_entropy(outputs, labels)
    
    # 计算梯度
    loss.backward(retain_graph=True)
    
    # 基于梯度创建对抗样本
    with torch.no_grad():
        adv_ct_images = ct_images_adv + epsilon * ct_images_adv.grad.sign()
        adv_mask_images = mask_images_adv + epsilon * mask_images_adv.grad.sign()
        adv_ct_images = torch.clamp(adv_ct_images, 0, 1)
        adv_mask_images = torch.clamp(adv_mask_images, 0, 1)
    
    # 计算对抗损失
    adv_outputs = model(
        ct_images=adv_ct_images,
        mask_images=adv_mask_images,
        text_inputs=(text_ids, text_mask),
        knowledge_features=knowledge_features
    )
    adv_loss = F.cross_entropy(adv_outputs, labels)
    
    # 返回总损失
    return loss + adv_loss

class Trainer:
    """训练器类，实现多模态癌症预测模型的训练"""
    
    def __init__(
        self,
        model: MultimodalCancerModel,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        config: Any,
        monitor: Optional[TrainingMonitor] = None,
        rag_retriever = None,
        save_dir: str = "models",
        class_weights: Optional[torch.Tensor] = None
    ):
        """
        初始化训练器
        
        Args:
            model: 多模态癌症模型
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            optimizer: 优化器
            device: 设备
            config: 配置
            monitor: 训练监控器
            rag_retriever: 知识图谱检索器
            save_dir: 保存目录
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.device = device
        self.config = config
        self.monitor = monitor
        self.rag_retriever = rag_retriever
        self.save_dir = save_dir
        self.class_weights = class_weights
        
        # 创建保存目录
        os.makedirs(self.save_dir, exist_ok=True)
        
        # 设置类别权重
        if self.class_weights is not None:
            self.class_weights = self.class_weights.to(device)
            logger.info(f"✅ 使用类别权重: {self.class_weights.tolist()}")
        
        # Label smoothing配置
        self.label_smoothing = config.TRAIN_CONFIG.get('label_smoothing', 0.0)
        if self.label_smoothing > 0:
            logger.info(f"✅ 使用标签平滑: {self.label_smoothing}")
        
        # Focal Loss配置
        self.use_focal_loss = config.TRAIN_CONFIG.get('use_focal_loss', False)
        if self.use_focal_loss:
            focal_alpha = self.class_weights if self.class_weights is not None else None
            # 🔧 降低默认gamma从2.0到1.0，减少梯度爆炸风险
            focal_gamma = config.TRAIN_CONFIG.get('focal_gamma', 1.0)
            self.focal_loss_fn = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
            logger.info(f"✅ 使用Focal Loss: gamma={focal_gamma}")
        
        # 混合精度训练
        self.use_fp16 = bool(config.TRAIN_CONFIG.get('fp16', False))
        self.scaler = GradScaler() if self.use_fp16 else None
        
        # 是否使用对抗性训练
        self.use_adversarial = bool(config.TRAIN_CONFIG.get('adversarial', False))
        
        # 温度调度配置
        self.temperature_config = config.TRAIN_CONFIG.get('temperature_schedule', {})
        self.initial_temp = self.temperature_config.get('initial', 2.0)
        self.final_temp = self.temperature_config.get('final', 0.5)
        self.temp_schedule_type = self.temperature_config.get('schedule_type', 'cosine')
        
        # 初始化TensorBoard (仅Rank 0)
        self.writer = None
        if self.is_rank_zero:
            log_dir = self.monitor.log_dir if self.monitor else os.path.join("logs", "tensorboard")
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(log_dir=log_dir)
            logger.info(f"✅ TensorBoard日志目录: {log_dir}")

        # 学习率调度器
        joint_kind = (getattr(self.config, "CLASSIFIER_CONFIG", {}) or {}).get("joint_leaf")
        if joint_kind in {"b0", "h1"}:
            self.scheduler = None
            logger.info("joint_leaf 第一阶段: 恒定学习率，禁用 ReduceLROnPlateau / warmup scheduler")
        else:
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='max',
                factor=0.5,
                patience=5,
                min_lr=1e-8
            )

        self.warmup_scheduler = None
        warmup_steps = int(self.config.TRAIN_CONFIG.get("warmup_steps", 1000) or 0)
        if joint_kind:
            warmup_steps = 0
            self.label_smoothing = 0.0
            self.class_weights = None
            self.use_focal_loss = False
            self.use_fp16 = False
            self.scaler = None
            logger.info("joint_leaf 诊断: warmup/Focal/label_smoothing/class_weights/AMP 已关闭")
        if warmup_steps > 0:
            from torch.optim.lr_scheduler import LambdaLR
            def warmup_lambda(step):
                if step < warmup_steps:
                    return step / warmup_steps
                return 1.0
            self.warmup_scheduler = LambdaLR(self.optimizer, warmup_lambda)
            logger.info(f"✅ 启用学习率预热: {warmup_steps}步")

        self.best_val_loss = float('inf')
        self.best_epoch = -1
        self.global_step = 0
        logger.info(f"训练器初始化完成，混合精度训练: {self.use_fp16}, 对抗性训练: {self.use_adversarial}")
    
    @property
    def is_rank_zero(self):
        """检查是否为主进程 (Rank 0)"""
        return not dist.is_initialized() or dist.get_rank() == 0

    def _joint_active(self) -> bool:
        return bool((getattr(self.config, "CLASSIFIER_CONFIG", {}) or {}).get("joint_leaf"))

    def _log_and_assert_joint_lrs(self, epoch: int) -> Dict[str, float]:
        """Phase-1 B0/H1: constant LR only. Fail immediately if any group LR <= 0."""
        bucket_lrs = {"head": None, "feature_extractor": None, "fusion_other": None}
        for group in self.optimizer.param_groups:
            name = group.get("name")
            lr = float(group["lr"])
            if name in bucket_lrs:
                bucket_lrs[name] = lr
            if lr <= 0.0:
                raise RuntimeError(
                    f"joint_leaf epoch={epoch+1}: optimizer group name={name!r} has LR={lr} <= 0"
                )
        if any(v is None for v in bucket_lrs.values()):
            named = {g.get("name"): float(g["lr"]) for g in self.optimizer.param_groups if g.get("name")}
            for key in list(bucket_lrs):
                if bucket_lrs[key] is None and key in named:
                    bucket_lrs[key] = named[key]
        for key, lr in bucket_lrs.items():
            if lr is not None and lr <= 0.0:
                raise RuntimeError(f"joint_leaf epoch={epoch+1}: {key} LR={lr} <= 0")
        logger.info(
            "joint LR epoch=%s head=%s feature_extractor=%s fusion_other=%s (constant, no scheduler)",
            epoch + 1,
            bucket_lrs.get("head"),
            bucket_lrs.get("feature_extractor"),
            bucket_lrs.get("fusion_other"),
        )
        return {k: float(v) for k, v in bucket_lrs.items() if v is not None}

    def _joint_snapshot_head(self):
        if not self._joint_active() or getattr(self, "_joint_step_checked", False):
            return None
        from mujic.train_diag import head_parameters

        params = head_parameters(self.model)
        self._joint_head_params = params
        return [p.detach().clone() for p in params]

    def _joint_first_step_check(self, before) -> None:
        if before is None or getattr(self, "_joint_step_checked", False):
            return
        from mujic.train_diag import verify_first_step

        stats = verify_first_step(self._joint_head_params, before, self.optimizer, group_name="head")
        clf = self.model.module.classifier if hasattr(self.model, "module") else self.model.classifier
        h_stats = getattr(clf, "_last_h_stats", {})
        logger.info("joint first step summary: lr=%s max_grad_norm=%s max_abs_delta=%s", stats["lr"], stats["max_grad_norm"], stats["max_abs_delta"])
        for row in stats.get("params", []):
            logger.info(
                "joint head param[%s]: grad_is_none=%s grad_norm=%.6e max_abs_delta=%.6e lr=%s",
                row["index"],
                row["grad_is_none"],
                row["grad_norm"],
                row["max_abs_delta"],
                row["lr"],
            )
        logger.info("joint classifier input h: %s", h_stats)
        self._joint_step_checked = True

    def _log_detailed_layer_stats(self, step, outputs=None):
        """
        记录详细的网络层统计信息，用于诊断网络活动和死分支
        """
        if not self.writer or step % 50 != 0:  # 每50步记录一次，避免IO过重
            return
            
        try:
            # 1. 记录输出层统计 (激活情况)
            if outputs is not None:
                if 'image_features' in outputs:
                    feat = outputs['image_features']
                    self.writer.add_scalar('Features/Image_Mean', feat.mean().item(), step)
                    self.writer.add_scalar('Features/Image_Std', feat.std().item(), step)
                
                if 'knowledge_gate' in outputs:
                    gate = outputs['knowledge_gate']
                    self.writer.add_scalar('Gate/Knowledge_Usage_Mean', gate.mean().item(), step)
                    self.writer.add_histogram('Gate/Knowledge_Distribution', gate, step)
                
                if 'attention_weights' in outputs:
                    att = outputs['attention_weights']
                    # att shape [B, 4] -> Image, Text, Clinical, Knowledge
                    att_mean = att.mean(dim=0)
                    self.writer.add_scalar('Attention/Image', att_mean[0].item(), step)
                    self.writer.add_scalar('Attention/Text', att_mean[1].item(), step)
                    self.writer.add_scalar('Attention/Clinical', att_mean[2].item(), step)
                    self.writer.add_scalar('Attention/Knowledge', att_mean[3].item(), step)

            # 2. 记录关键层梯度范数 (判断是否学习)
            for name, param in self.model.named_parameters():
                if param.grad is None:
                    continue
                
                # 只关注几个关键部分
                if 'early_fusion_adapter' in name or 'fusion_layer' in name or 'classifier' in name or 'medical_adapter' in name:
                    if 'weight' in name: # 只看权重，不看bias
                        grad_norm = param.grad.norm().item()
                        weight_norm = param.data.norm().item()
                        
                        # 简化名称
                        short_name = name.replace('module.', '').replace('image_encoder.', 'ImgEnc.').replace('early_fusion_adapter', 'Adapter')
                        
                        self.writer.add_scalar(f'Gradients/{short_name}_grad_norm', grad_norm, step)
                        self.writer.add_scalar(f'Weights/{short_name}_norm', weight_norm, step)
                        
                        # 检查死神经元/消失梯度
                        if grad_norm < 1e-8:
                            # 记录极小梯度的次数，如果一直为0说明是死分支
                            pass

        except Exception as e:
            logger.warning(f"⚠️ 记录详细层统计信息失败: {e}")

    def update_temperature(self, epoch: int, total_epochs: int):
        """更新模型温度参数"""
        if self.temp_schedule_type == 'cosine':
            # 余弦退火调度
            import math
            progress = epoch / total_epochs
            current_temp = self.final_temp + (self.initial_temp - self.final_temp) * 0.5 * (1 + math.cos(math.pi * progress))
        elif self.temp_schedule_type == 'linear':
            # 线性调度
            progress = epoch / total_epochs
            current_temp = self.initial_temp + (self.final_temp - self.initial_temp) * progress
        else:
            current_temp = self.initial_temp
        
        # 更新分类器温度
        classifier = self.model.module.classifier if hasattr(self.model, 'module') else getattr(self.model, 'classifier', None)
        if classifier is not None and hasattr(classifier, 'update_temperature'):
            classifier.update_temperature(current_temp)
            if epoch % 5 == 0:  # 每5个epoch打印一次
                logger.info(f"🌡️ 温度调度: Epoch {epoch} → T={current_temp:.3f}")
    
    def save_checkpoint(self, epoch, val_loss, val_metrics, name="best_model.pth"):
        """
        保存检查点
        
        Args:
            epoch: 当前轮次
            val_loss: 验证损失
            val_metrics: 验证指标
            name: 检查点名称
        """
        # ✅ DDP 兼容性：只允许 Rank 0 写入同一路径，避免多进程并发写导致 checkpoint 损坏
        if not self.is_rank_zero:
            return
        try:
            from scripts.freeze_checkpoints import (
                assert_not_frozen_overwrite,
            )

            checkpoint_path_probe = os.path.join(self.save_dir, name)
            assert_not_frozen_overwrite(checkpoint_path_probe)
        except ImportError:
            pass
        try:
            # 检查磁盘空间
            import shutil
            disk_usage = shutil.disk_usage(self.save_dir)
            free_space_gb = disk_usage.free / (1024 ** 3)
            
            if free_space_gb < 0.5:  # 少于500MB空间
                logger.warning(f"磁盘空间不足 (剩余 {free_space_gb:.2f}GB)，尝试保存到临时目录")
                import tempfile
                tmp_dir = tempfile.gettempdir()
                checkpoint_path = os.path.join(tmp_dir, name)
            else:
                checkpoint_path = os.path.join(self.save_dir, name)
            
            # 准备检查点数据
            # 检查是否使用了LoRA微调
            is_lora = False
            if hasattr(self.model, 'text_encoder'):
                text_encoder = self.model.text_encoder
                is_lora = hasattr(text_encoder, 'peft_config') or hasattr(text_encoder, 'base_model')
            
            phase2_lr = os.environ.get("HIKNOW_PHASE2_INTERNAL_LR", "").strip() == "1"
            phase2_seed_matrix = os.environ.get("HIKNOW_PHASE2_SEED_MATRIX", "").strip() == "1"
            joint_leaf = bool((getattr(self.config, "CLASSIFIER_CONFIG", {}) or {}).get("joint_leaf"))
            # Prefer compact experimental-module save (~230MB) over full ~28GB zip.
            # Must include frozen-but-random LoRA/fusion/adapter/text_proj — seed rebuild forbidden.
            n_trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            n_total = sum(p.numel() for p in self.model.parameters())
            save_experimental_modules = bool(
                phase2_lr
                or phase2_seed_matrix
                or joint_leaf
                or os.environ.get("HIKNOW_SAVE_EXPERIMENTAL_MODULES", "").strip() == "1"
            )
            save_trainable_only = bool(
                (not save_experimental_modules)
                and (
                    is_lora
                    or (
                        n_total > 0
                        and n_trainable > 0
                        and n_trainable < max(10_000_000, n_total // 100)
                    )
                )
            )

            if save_experimental_modules:
                from mujic.checkpoint import (
                    collect_base_weight_manifest,
                    collect_experimental_state_dict,
                )

                experimental_state_dict = collect_experimental_state_dict(self.model)
                trainable_state_dict = {
                    n: p.data.detach().cpu().clone()
                    for n, p in self.model.named_parameters()
                    if p.requires_grad
                }
                base_weight_shas = collect_base_weight_manifest(self.config)
                logger.info(
                    "保存实验模块检查点 (phase2=%s seed_matrix=%s joint=%s "
                    "experimental_tensors=%s trainable=%s/%s)",
                    phase2_lr,
                    phase2_seed_matrix,
                    joint_leaf,
                    len(experimental_state_dict),
                    n_trainable,
                    n_total,
                )
                checkpoint = {
                    "epoch": int(epoch),
                    "experimental_state_dict": experimental_state_dict,
                    "trainable_state_dict": trainable_state_dict,
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "val_loss": float(val_loss),
                    "metrics": val_metrics,
                    "global_step": int(self.global_step),
                    "is_lora": bool(is_lora),
                    "trainable_only": False,
                    "experimental_modules_only": True,
                    "n_trainable_params": int(n_trainable),
                    "n_experimental_params": int(
                        sum(int(t.numel()) for t in experimental_state_dict.values())
                    ),
                    "base_weight_shas": base_weight_shas,
                    "save_contract": "experimental_modules_v1",
                }
                if is_lora and "text_encoder" in locals() and hasattr(text_encoder, "peft_config"):
                    checkpoint["peft_config"] = text_encoder.peft_config
            elif save_trainable_only:
                logger.info(
                    "保存可训练参数检查点 (phase2=%s is_lora=%s trainable=%s/%s) "
                    "[LEGACY — forbids seed-independent reload]",
                    phase2_lr,
                    is_lora,
                    n_trainable,
                    n_total,
                )
                trainable_state_dict = {}
                for pname, param in self.model.named_parameters():
                    if param.requires_grad:
                        trainable_state_dict[pname] = param.data.detach().cpu().clone()
                checkpoint = {
                    "epoch": int(epoch),
                    "trainable_state_dict": trainable_state_dict,
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "val_loss": float(val_loss),
                    "metrics": val_metrics,
                    "global_step": int(self.global_step),
                    "is_lora": bool(is_lora),
                    "trainable_only": True,
                    "experimental_modules_only": False,
                    "n_trainable_params": int(n_trainable),
                }
                if is_lora and "text_encoder" in locals() and hasattr(text_encoder, "peft_config"):
                    checkpoint["peft_config"] = text_encoder.peft_config
            else:
                logger.info("保存完整模型权重")
                checkpoint = {
                    "epoch": int(epoch),
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "val_loss": float(val_loss),
                    "metrics": val_metrics,
                    "global_step": int(self.global_step),
                    "is_lora": False,
                    "trainable_only": False,
                    "experimental_modules_only": False,
                }

            joint_cfg = getattr(self.config, "CLASSIFIER_CONFIG", {}) or {}
            if joint_cfg.get("joint_leaf"):
                from mujic.checkpoint import (
                    attach_meta,
                    build_meta,
                )
                from mujic.patient_metrics import (
                    count_patients_by_class,
                )
                n_pat = count_patients_by_class(self.train_loader.dataset)
                kind = joint_cfg.get("joint_leaf")
                run_name = "H1_hierarchical_leaf_nll" if kind == "h1" else "B0_direct_5class"
                meta = build_meta(
                    run_name=run_name,
                    kind=kind,
                    config={
                        "joint_leaf": kind,
                        "enable_main_protected_pcgrad": False,
                        "selection_metric": "patient_macro_f1",
                    },
                    n_patients_by_class=n_pat or {0: 0},
                )
                checkpoint = attach_meta(checkpoint, meta)

            # Atomic write: avoid truncated/corrupt ZIP if process dies mid-save.
            tmp_path = f"{checkpoint_path}.tmp.{os.getpid()}"
            torch.save(checkpoint, tmp_path)
            os.replace(tmp_path, checkpoint_path)
            logger.info(f"保存检查点到 {checkpoint_path}")

            # Monitor already logs best metric elsewhere; do not call with wrong arity.
            if self.monitor and hasattr(self.monitor, "best_val_metric"):
                metric = float(
                    (val_metrics or {}).get(
                        "patient_macro_f1",
                        (val_metrics or {}).get("macro_f1", (val_metrics or {}).get("f1", 0.0)),
                    )
                )
                if metric > float(getattr(self.monitor, "best_val_metric", float("-inf"))):
                    self.monitor.best_val_metric = metric
                    logger.info(
                        "💾 保存最佳模型: %s (macro-F1: %.3f) [权重已写入 models/]",
                        name,
                        metric,
                    )

        except Exception as e:
            logger.error(f"保存检查点失败: {e}")
            logger.warning("将继续训练，但不保存模型")
            try:
                if "tmp_path" in locals() and os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass
    
    def load_checkpoint(
        self,
        checkpoint_path: str,
        *,
        strict: bool = True,
        load_optimizer: bool = True,
        strict_optimizer: bool = True,
        restore_training_state: bool = True,
    ):
        """
        加载检查点
        
        Args:
            checkpoint_path: 检查点路径
            strict: 是否严格匹配模型参数键（仅对完整模型权重生效）
            load_optimizer: 是否加载优化器状态（跨阶段通常应为False）
            strict_optimizer: 优化器状态加载失败时是否抛错；False则忽略并继续
            restore_training_state: 是否恢复global_step/best_epoch等训练状态（跨阶段通常应为False）
            
        Returns:
            加载的检查点
        """
        if not os.path.exists(checkpoint_path):
            logger.warning(f"检查点 {checkpoint_path} 不存在，跳过加载")
            return None
        
        from mujic.checkpoint import (
            META_KEY,
            assert_checkpoint_not_invalid,
            load_joint_checkpoint,
        )
        assert_checkpoint_not_invalid(checkpoint_path)

        logger.info(f"尝试加载检查点 {checkpoint_path}")
        
        try:
            joint_cfg = getattr(self.config, "CLASSIFIER_CONFIG", {}) or {}
            kind = joint_cfg.get("joint_leaf")
            peek = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            use_canonical = bool(kind) or (isinstance(peek, dict) and META_KEY in peek)
            if use_canonical:
                checkpoint, load_report = load_joint_checkpoint(
                    self.model,
                    checkpoint_path,
                    expected_kind=kind,
                )
                logger.info("canonical loader coverage=%s", load_report.get("coverage"))
                self.model = self.model.to(self.device)
                # fall through to optimizer restore below
            else:
                checkpoint = peek
                if not isinstance(checkpoint, dict):
                    logger.info("检测到裸state_dict检查点，按权重方式加载")
                    incompatible = self.model.load_state_dict(checkpoint, strict=strict)
                    logger.info(
                        f"✅ 权重加载完成 (strict={strict}) | missing={len(incompatible.missing_keys)}, "
                        f"unexpected={len(incompatible.unexpected_keys)}"
                    )
                    self.model = self.model.to(self.device)
                    logger.info(f"模型已移至设备: {self.device}")
                    return {'model_state_dict': checkpoint}
                logger.info(f"加载完整模型权重 (strict={strict})")
                state_dict = checkpoint.get("model_state_dict", checkpoint.get("model", checkpoint))
                incompatible = self.model.load_state_dict(state_dict, strict=strict)
                logger.info(
                    f"✅ 权重加载完成 (strict={strict}) | missing={len(incompatible.missing_keys)}, "
                    f"unexpected={len(incompatible.unexpected_keys)}"
                )

            # 加载优化器状态（可选；跨阶段通常不加载，避免参数组不匹配）
            if load_optimizer and 'optimizer_state_dict' in checkpoint:
                try:
                    self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                except Exception as opt_err:
                    logger.warning(f"⚠️ 优化器状态加载失败，将跳过优化器恢复: {opt_err}")
                    if strict_optimizer:
                        raise

            # 恢复训练状态（可选；跨阶段通常不恢复）
            if restore_training_state:
                if 'global_step' in checkpoint:
                    self.global_step = int(checkpoint['global_step'])
                if 'epoch' in checkpoint:
                    self.best_epoch = int(checkpoint['epoch'])

            # 确保模型在正确的设备上
            self.model = self.model.to(self.device)
            logger.info(f"模型已移至设备: {self.device}")

            if restore_training_state:
                logger.info(f"成功加载检查点，继续从全局步骤 {self.global_step} 训练")
            else:
                logger.info("成功加载检查点（仅权重），将以全新训练状态继续")

            return checkpoint
        except Exception as e:
            logger.warning(f"加载检查点 {checkpoint_path} 失败: {e}")
            logger.info("将从头开始训练")
            return None
    
    def _load_reference_model(self):
        """
        加载参考模型（用于GRPO训练）
        
        Returns:
            参考模型（当前模型的冻结副本）
        """
        logger.info("创建参考模型（当前模型的副本）...")
        
        try:
            # 复制当前模型
            import copy
            reference_model = copy.deepcopy(self.model)
            
            # 冻结参考模型的所有参数
            for param in reference_model.parameters():
                param.requires_grad = False
            
            # 将模型设为评估模式
            reference_model.eval()
            
            logger.info("参考模型创建成功（当前模型的冻结副本）")
            return reference_model
        except Exception as e:
            logger.error(f"创建参考模型失败: {e}")
            
            # 作为备选方案，创建一个新的模型实例
            try:
                from utils.model import MultimodalCancerModel
                reference_model = MultimodalCancerModel(self.config)
                
                # 将参数从当前模型复制到参考模型
                reference_model.load_state_dict(self.model.state_dict())
                
                # 冻结参数
                for param in reference_model.parameters():
                    param.requires_grad = False
                    
                # 设为评估模式
                reference_model.eval()
                
                logger.info("参考模型创建成功（新实例，复制了权重）")
                return reference_model
            except Exception as inner_e:
                logger.error(f"备选参考模型创建也失败: {inner_e}")
                return None

    def train_epoch(
        self,
        epoch,
        train_mode="sft"
    ) -> Tuple[float, Dict[str, float], int]:
        """
        训练一个周期。
        
        Args:
            epoch: 当前轮次
            train_mode: 训练模式 (sft/gpo/grpo/final)
            
        Returns:
            Tuple[float, Dict[str, float], int]: 平均损失、指标和全局步数
        """
        self.model.train()
        total_loss = 0.0
        
        # 初始化指标
        all_preds = []
        all_labels = []
        
        # 设置进度条
        tqdm_desc = f"Epoch {epoch+1} ({train_mode})"
        tqdm_bar_format = '{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]'
        pbar = tqdm(self.train_loader, desc=tqdm_desc, bar_format=tqdm_bar_format)
        
        # 遍历批次
        for batch in pbar:
            # 记录步骤开始时间
            if self.monitor:
                start_time = time.time()
            
            # 🔑 统一数据处理：使用_prepare_batch_data方法
            batch_data = self._prepare_batch_data(batch)
            
            # 提取处理后的数据
            ct_images = batch_data.get('ct_images')
            mask_images = batch_data.get('mask_images')
            pathology_images = batch_data.get('pathology_images')  # 🆕 病理图像
            has_pathology = batch_data.get('has_pathology')
            pathology_n_slides = batch_data.get('pathology_n_slides')
            text_inputs = batch_data.get('text_inputs')
            clinical_features = batch_data.get('clinical_features')
            knowledge_features = batch_data.get('knowledge_features')
            labels = batch_data.get('_label')  # 标签现在存储为_label
            
            # 现在数据集应该提供真实的临床特征，不再需要创建默认值
            if clinical_features is None:
                logger.warning("数据集未提供clinical_features，这可能是一个问题")
                clinical_features = torch.zeros(ct_images.size(0), 10, device=self.device)
            
            # 如果启用知识图谱但没有知识特征，尝试获取
            if knowledge_features is None and self.config.MODEL_CONFIG.get('use_knowledge', True) and self.rag_retriever:
                # 从原始batch获取病例描述和患者ID
                case_descriptions = batch.get('case_description', [])
                if case_descriptions:
                    patient_ids = batch.get('patient_id', [])
                    knowledge_features = get_batch_knowledge_features(
                        self.rag_retriever, patient_ids, case_descriptions, self.device
                    )
            
            # 清除梯度
            self.optimizer.zero_grad()
            
            # 使用混合精度训练
            if self.use_fp16:
                with autocast():
                    # 根据训练模式选择不同的损失计算
                    if train_mode == "grpo":
                        # 检查是否有参考模型
                        reference_model = getattr(self, 'reference_model', None)
                        if reference_model is None:
                            logger.warning("GRPO训练需要参考模型，但未找到，尝试创建...")
                            reference_model = self._load_reference_model()
                            self.reference_model = reference_model
                        
                        # GRPO训练 - 使用KL散度和分类损失
                        outputs, loss = self._compute_grpo_loss(
                            self.model, reference_model, 
                            ct_images, mask_images, text_inputs, None, 
                            clinical_features, knowledge_features, labels
                        )
                        # 从输出元组中获取logits
                        logits, output_dict = outputs
                    elif self.use_adversarial:
                        # 对抗性训练
                        # 需要解包text_inputs元组
                        text_ids, text_mask = text_inputs if text_inputs is not None else (None, None)
                        loss = adversarial_loss(
                            self.model, ct_images, mask_images, text_ids, 
                            text_mask, knowledge_features, labels, 
                            self.device
                        )
                        # 重新计算正常输出以获取预测
                        outputs = self.model(
                            ct_images=ct_images,
                            mask_images=mask_images,
                            pathology_images=pathology_images,  # 🆕 病理图像
                            text_inputs=text_inputs,
                            clinical_features=clinical_features,
                            knowledge_features=knowledge_features,
                            has_pathology=has_pathology,
                            pathology_n_slides=pathology_n_slides,
                        )
                    else:
                        # 标准SFT或GPO或final训练
                        outputs = self.model(
                            ct_images=ct_images,
                            mask_images=mask_images,
                            pathology_images=pathology_images,  # 🆕 病理图像
                            text_inputs=text_inputs,
                            clinical_features=clinical_features,
                            knowledge_features=knowledge_features,
                            has_pathology=has_pathology,
                            pathology_n_slides=pathology_n_slides,
                        )
                        # 从输出元组中获取logits
                        logits, output_dict = outputs
                        
                        # 🔧 修复: 移除错误的logits维度"修复"，添加正确的检查
                        # MultimodalCancerModel现在会在维度错误时抛出异常，不需要这里"修复"
                        
                        # 验证logits形状是否正确
                        batch_size = labels.size(0) if labels.dim() > 0 else 1
                        if logits.shape != (batch_size, 5):
                            raise RuntimeError(f"训练中logits形状错误: 得到{logits.shape}，期望[{batch_size}, 5]")
                            
                        # 确保labels维度正确
                        if labels.dim() > 1:
                            labels = labels.squeeze()
                        
                        # 确保labels是长整型用于交叉熵损失
                        labels = labels.long()
                        
                        # 使用层次化损失进行5分类 (支持动态权重调整)
                        # 处理DDP包装的模型 - classifier
                        classifier = self.model.module.classifier if hasattr(self.model, 'module') else getattr(self.model, 'classifier', None)
                        if classifier is not None and hasattr(classifier, 'compute_hierarchical_loss'):
                            loss_cfg = getattr(self.config, 'LOSS_CONFIG', {}) or {}
                            use_dynamic_levels = bool(loss_cfg.get('use_dynamic_level_weights', True))
                            fixed_levels = loss_cfg.get('weight_levels', None) if not use_dynamic_levels else None
                            loss, loss_details = classifier.compute_hierarchical_loss(
                                labels,
                                weight_final=float(loss_cfg.get('weight_final', 0.2)),
                                weight_levels=fixed_levels,
                                weight_conditional=float(loss_cfg.get('weight_conditional', 0.05)),
                                weight_confidence=float(loss_cfg.get('weight_confidence', 0.02)),
                                weight_alignment=float(loss_cfg.get('weight_alignment', 0.02)),
                                focal_gamma=float(loss_cfg.get('focal_gamma', 1.0)),
                                epoch=epoch,
                                total_epochs=self.config.TRAIN_CONFIG.get('num_epochs', 20),
                                class_weights=self.class_weights,
                            )
                            
                            # 🔍 详细损失分析和NaN检测
                            self._analyze_and_print_hierarchical_loss(loss, loss_details, labels, self.global_step, logits)
                            
                            # 记录详细损失信息
                            if self.monitor:
                                for key, value in loss_details.items():
                                    # 只记录标量值，跳过字典等复杂类型
                                    if isinstance(value, (int, float, torch.Tensor)) and not isinstance(value, dict):
                                        if isinstance(value, torch.Tensor):
                                            value = value.item() if value.numel() == 1 else value.mean().item()
                                        self.monitor.log_metrics({f'hierarchical_{key}': value}, self.global_step)
                            
                            # 🚀 新增：记录详细的网络层统计信息 (Rank 0 Only)
                            if self.is_rank_zero:
                                self._log_detailed_layer_stats(self.global_step, output_dict)
                                # 记录Loss详情到TensorBoard
                                if self.writer:
                                    for k, v in loss_details.items():
                                        if isinstance(v, (int, float)) or (isinstance(v, torch.Tensor) and v.numel()==1):
                                            val = v.item() if isinstance(v, torch.Tensor) else v
                                            self.writer.add_scalar(f'Loss/{k}', val, self.global_step)
                        else:
                            # 回退到标准交叉熵损失
                            loss = F.cross_entropy(logits, labels)
                            
                            # 🔍 标准损失NaN检测
                            if torch.isnan(loss) or torch.isinf(loss):
                                print(f"\n🚨 检测到标准交叉熵损失NaN/Inf: {loss.item()}")
                                print(f"   Step: {self.global_step}, Labels: {labels.tolist()}")
                                print(f"   Logits范围: [{logits.min().item():.6f}, {logits.max().item():.6f}]")
                                print(f"   Logits包含NaN: {torch.isnan(logits).any().item()}")
                
                # 反向传播与优化
                self.scaler.scale(loss).backward()
                
                # 梯度裁剪
                if self.config.MODEL_CONFIG['qwen'].get('max_grad_norm'):
                    self.scaler.unscale_(self.optimizer)
                    max_grad_norm = self.config.MODEL_CONFIG['qwen']['max_grad_norm']
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)
                
                # 如果使用监控器，记录梯度统计
                if self.monitor:
                    self.monitor.log_gradient_stats(self.global_step)
                
                # 更新参数
                head_before = self._joint_snapshot_head()
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self._joint_first_step_check(head_before)
                
                # 强制刷新TensorBoard (避免数据丢失)
                if self.is_rank_zero and self.writer:
                    self.writer.flush()
            else:
                # 不使用混合精度训练
                # 根据训练模式选择不同的损失计算
                if train_mode == "grpo":
                    # 检查是否有参考模型
                    reference_model = getattr(self, 'reference_model', None)
                    if reference_model is None:
                        logger.warning("GRPO训练需要参考模型，但未找到，尝试创建...")
                        reference_model = self._load_reference_model()
                        self.reference_model = reference_model
                    
                    # GRPO训练 - 使用KL散度和分类损失
                    outputs, loss = self._compute_grpo_loss(
                        self.model, reference_model, 
                        ct_images, mask_images, text_inputs, None, 
                        clinical_features, knowledge_features, labels
                    )
                    # 从输出元组中获取logits
                    logits, output_dict = outputs
                elif self.use_adversarial:
                    # 对抗性训练
                    # 需要解包text_inputs元组
                    text_ids, text_mask = text_inputs if text_inputs is not None else (None, None)
                    loss = adversarial_loss(
                        self.model, ct_images, mask_images, text_ids, 
                        text_mask, knowledge_features, labels, 
                        self.device
                    )
                    # 重新计算正常输出以获取预测
                    outputs = self.model(
                        ct_images=ct_images,
                        mask_images=mask_images,
                        pathology_images=pathology_images,  # 🆕 病理图像
                        text_inputs=text_inputs,
                        clinical_features=clinical_features,
                        knowledge_features=knowledge_features,
                        has_pathology=has_pathology,
                        pathology_n_slides=pathology_n_slides,
                    )
                else:
                    # 标准SFT或GPO或final训练
                    outputs = self.model(
                        ct_images=ct_images,
                        mask_images=mask_images,
                        pathology_images=pathology_images,  # 🆕 病理图像
                        text_inputs=text_inputs,
                        clinical_features=clinical_features,
                        knowledge_features=knowledge_features,
                        has_pathology=has_pathology,
                        pathology_n_slides=pathology_n_slides,
                    )
                    # 从输出元组中获取logits
                    logits, output_dict = outputs
                    
                    # 对于5分类，确保logits和labels的维度正确
                    if logits.dim() == 1:
                        # 如果logits是1维，可能是批次大小为1的情况
                        logits = logits.unsqueeze(0)
                        
                    if labels.dim() > 1:
                        labels = labels.squeeze()
                    
                    # 确保labels是长整型用于交叉熵损失
                    labels = labels.long()
                    
                    # 与 AMP 路径一致：优先用 classifier 缓存的层次化/扁平损失（含 grad）
                    # DDP 下返回的 logits 可能被 detach，直接 CE(logits) 会触发
                    # "element 0 of tensors does not require grad"
                    classifier = self.model.module.classifier if hasattr(self.model, 'module') else getattr(self.model, 'classifier', None)
                    if classifier is not None and hasattr(classifier, 'compute_hierarchical_loss'):
                        loss_cfg = getattr(self.config, 'LOSS_CONFIG', {}) or {}
                        use_dynamic_levels = bool(loss_cfg.get('use_dynamic_level_weights', True))
                        fixed_levels = loss_cfg.get('weight_levels', None) if not use_dynamic_levels else None
                        loss, loss_details = classifier.compute_hierarchical_loss(
                            labels,
                            weight_final=float(loss_cfg.get('weight_final', 0.2)),
                            weight_levels=fixed_levels,
                            weight_conditional=float(loss_cfg.get('weight_conditional', 0.05)),
                            weight_confidence=float(loss_cfg.get('weight_confidence', 0.02)),
                            weight_alignment=float(loss_cfg.get('weight_alignment', 0.02)),
                            focal_gamma=float(loss_cfg.get('focal_gamma', 1.0)),
                            epoch=epoch,
                            total_epochs=self.config.TRAIN_CONFIG.get('num_epochs', 20),
                            class_weights=self.class_weights,
                        )
                        if self.monitor:
                            for key, value in loss_details.items():
                                if isinstance(value, (int, float, torch.Tensor)) and not isinstance(value, dict):
                                    if isinstance(value, torch.Tensor):
                                        value = value.item() if value.numel() == 1 else value.mean().item()
                                    self.monitor.log_metrics({f'hierarchical_{key}': value}, self.global_step)
                    else:
                        loss = F.cross_entropy(logits, labels)
                
                # 反向传播
                loss.backward()
                
                # 梯度裁剪
                if self.config.MODEL_CONFIG['qwen'].get('max_grad_norm'):
                    max_grad_norm = self.config.MODEL_CONFIG['qwen']['max_grad_norm']
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)
                
                # 如果使用监控器，记录梯度统计
                if self.monitor:
                    self.monitor.log_gradient_stats(self.global_step)
                
                # 更新参数
                head_before = self._joint_snapshot_head()
                self.optimizer.step()
                self._joint_first_step_check(head_before)
            
            # 更新全局步数
            self.global_step += 1
            
            # 累积损失
            total_loss += loss.item()
            
            # 收集预测和标签用于计算指标
            # 对于多分类，使用argmax获取预测类别
            preds = torch.argmax(F.softmax(logits, dim=-1), dim=-1)
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())
            
            # 更新进度条
            pbar.set_postfix({'loss': loss.item()})
            
            # 如果使用监控器，记录此步骤的统计信息
            if self.monitor:
                # 计算步骤耗时
                time_taken = time.time() - start_time
                
                # 计算批次指标
                batch_metrics = {
                    'loss': loss.item(),
                    'accuracy': (preds == labels).float().mean().item()
                }
                
                # 记录指标和统计信息
                self.monitor.log_metrics(batch_metrics, self.global_step)
                self.monitor.log_learning_rate(self.optimizer, self.global_step)
                self.monitor.log_gpu_stats(self.global_step)
                self.monitor.log_time_per_step(time_taken, self.global_step)
                
                # 如果模型有注意力权重，记录它们
                if hasattr(self.model, 'attention_weights') and self.model.attention_weights:
                    self.monitor.log_attention_weights(self.model.attention_weights, self.global_step)
        
        # 计算平均损失
        avg_loss = total_loss / len(self.train_loader)
        
        # 计算指标
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        
        metrics = {
            'accuracy': np.mean(all_preds == all_labels),
            'precision': precision_score(all_labels, all_preds, average='macro', zero_division=0),
            'recall': recall_score(all_labels, all_preds, average='macro', zero_division=0),
            'f1': f1_score(all_labels, all_preds, average='macro', zero_division=0)
        }
        
        logger.info(f"Epoch {epoch+1} 训练完成 - 损失: {avg_loss:.4f}, 指标: {metrics}")
        
        return avg_loss, metrics, self.global_step
    
    def evaluate(self, epoch: int) -> Tuple[float, Dict[str, float]]:
        """
        评估模型。
        
        Args:
            epoch: 当前轮次
            
        Returns:
            Tuple[float, Dict[str, float]]: 平均损失和指标。
        """
        joint_cfg_early = getattr(self.config, "CLASSIFIER_CONFIG", {}) or {}
        joint_leaf = joint_cfg_early.get("joint_leaf")
        if joint_leaf in {"b0", "h1"}:
            from pathlib import Path

            from mujic.evaluate_joint_leaf import (
                dataset_split_hash,
                evaluate_joint_leaf,
            )

            split_dir = getattr(self.config, "SPLIT_DIR", None) or joint_cfg_early.get("split_dir")
            if not split_dir:
                raise RuntimeError("joint evaluate requires SPLIT_DIR / CLASSIFIER_CONFIG.split_dir")
            split_hash = dataset_split_hash(Path(split_dir))
            expected_hash = joint_cfg_early.get("expected_split_hash", split_hash)
            result = evaluate_joint_leaf(
                self.model,
                self.val_loader,
                self.device,
                kind=joint_leaf,
                split_hash=split_hash,
                expected_split_hash=expected_hash,
                enforce_expected_counts=bool(joint_cfg_early.get("enforce_val_fingerprint", True)),
                distributed_gather=True,
            )
            metrics = dict(result["metrics"])
            avg_loss = float(metrics["val_loss"])
            # Optional online CSV for reconciliation
            dump_dir = joint_cfg_early.get("eval_csv_dir")
            if dump_dir and self.is_rank_zero:
                from pathlib import Path as _P

                out = _P(dump_dir)
                out.mkdir(parents=True, exist_ok=True)
                result["slice_frame"].to_csv(out / f"epoch{epoch+1}_online_slices.csv", index=False)
            if self.is_rank_zero:
                logger.info(
                    "Epoch %s joint evaluate_joint_leaf val_loss=%.4f patient_macro_f1=%.4f "
                    "slice_macro_f1=%.4f n_patients=%s predict_source=%s",
                    epoch + 1,
                    avg_loss,
                    metrics["patient_macro_f1"],
                    metrics["slice_macro_f1"],
                    int(metrics["n_patients"]),
                    metrics.get("predict_source"),
                )
            logger.info(f"Epoch {epoch+1} 评估完成 - 损失: {avg_loss:.4f}, 指标: {metrics}")
            return avg_loss, metrics

        # 设置matplotlib为非交互模式，避免图形显示问题
        import matplotlib
        matplotlib.use('Agg')  # 使用非交互式后端
        
        self.model.eval()
        loss_sum = 0.0
        sample_count = 0
        
        # 初始化指标
        all_outputs = []
        all_labels = []
        all_patient_ids = []
        all_sample_ids = []
        all_preds = []
        all_root_logits = []
        all_pos_logits = []
        classifier = None
        
        # 设置进度条
        tqdm_desc = f"Epoch {epoch+1} Evaluation"
        tqdm_bar_format = '{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]'
        pbar = tqdm(self.val_loader, desc=tqdm_desc, bar_format=tqdm_bar_format)
        
        # 遍历批次
        with torch.no_grad():
            for batch in pbar:
                # 将数据移动到设备
                ct_images = batch['ct_image'].to(self.device, non_blocking=True)
                mask_images = batch['mask_image'].to(self.device, non_blocking=True)
                labels = batch['label'].to(self.device, non_blocking=True)
                patient_ids = batch.get('patient_id', [])
                sample_ids = batch.get('sample_id', None)
                
                # 🆕 处理病理图像
                pathology_images = batch.get('pathology_image')
                if pathology_images is not None:
                    pathology_images = pathology_images.to(self.device, non_blocking=True)
                has_pathology = batch.get('has_pathology')
                if has_pathology is not None and not isinstance(has_pathology, torch.Tensor):
                    has_pathology = torch.tensor(
                        [bool(x) for x in has_pathology], device=self.device
                    )
                elif isinstance(has_pathology, torch.Tensor):
                    has_pathology = has_pathology.to(self.device, non_blocking=True)
                pathology_n_slides = batch.get('pathology_n_slides')
                if isinstance(pathology_n_slides, torch.Tensor):
                    pathology_n_slides = pathology_n_slides.to(self.device, non_blocking=True)

                
                # 处理文本输入
                text_input_ids = batch.get('text_input_ids')
                text_attention_mask = batch.get('text_attention_mask')
                
                if text_input_ids is not None:
                    text_input_ids = text_input_ids.to(self.device, non_blocking=True)
                    text_attention_mask = text_attention_mask.to(self.device, non_blocking=True)
                
                # 处理临床特征
                clinical_features = batch.get('clinical_features')
                if clinical_features is not None:
                    clinical_features = clinical_features.to(self.device, non_blocking=True)
                else:
                    # 如果数据集中没有提供临床特征，创建一个默认的
                    clinical_features = torch.zeros(ct_images.size(0), 10, device=self.device)
                
                # 获取知识特征
                knowledge_features = None
                if self.config.MODEL_CONFIG.get('use_knowledge', True) and self.rag_retriever:
                    # 获取病例描述
                    case_descriptions = batch.get('case_description', [])
                    if case_descriptions:
                        knowledge_features = get_batch_knowledge_features(
                            self.rag_retriever, patient_ids, case_descriptions, self.device
                        )
                
                # 前向传播 (🆕 添加病理图像)
                outputs = self.model(
                    ct_images=ct_images,
                    mask_images=mask_images,
                    pathology_images=pathology_images,  # 🆕 病理图像
                    text_inputs=(text_input_ids, text_attention_mask) if text_input_ids is not None else None,
                    clinical_features=clinical_features,
                    knowledge_features=knowledge_features,
                    has_pathology=has_pathology,
                    pathology_n_slides=pathology_n_slides,
                )
                
                # 从输出元组中获取logits
                logits, output_dict = outputs
                
                # 对于5分类，确保logits和labels的维度正确
                if logits.dim() == 1:
                    # 如果logits是1维，可能是批次大小为1的情况
                    logits = logits.unsqueeze(0)
                    
                if labels.dim() > 1:
                    labels = labels.squeeze()
                
                # 确保labels是长整型用于交叉熵损失
                labels = labels.long()
                
                # 使用层次化损失进行5分类 (支持动态权重调整)
                # 处理DDP包装的模型 - classifier
                classifier = self.model.module.classifier if hasattr(self.model, 'module') else getattr(self.model, 'classifier', None)
                if classifier is not None and hasattr(classifier, 'compute_hierarchical_loss'):
                    loss_cfg = getattr(self.config, 'LOSS_CONFIG', {}) or {}
                    use_dynamic_levels = bool(loss_cfg.get('use_dynamic_level_weights', True))
                    fixed_levels = loss_cfg.get('weight_levels', None) if not use_dynamic_levels else None
                    loss, loss_details = classifier.compute_hierarchical_loss(
                        labels,
                        weight_final=float(loss_cfg.get('weight_final', 0.2)),
                        weight_levels=fixed_levels,
                        weight_conditional=float(loss_cfg.get('weight_conditional', 0.05)),
                        weight_confidence=float(loss_cfg.get('weight_confidence', 0.02)),
                        weight_alignment=float(loss_cfg.get('weight_alignment', 0.02)),
                        focal_gamma=float(loss_cfg.get('focal_gamma', 1.0)),
                        epoch=epoch,
                        total_epochs=self.config.TRAIN_CONFIG.get('num_epochs', 20),
                        class_weights=self.class_weights,
                    )
                else:
                    # 回退到标准交叉熵损失
                    loss = F.cross_entropy(logits, labels)
                
                # 累积全局可归约的 loss_sum / sample_count（禁止直接平均各卡 mean loss）
                batch_n = int(labels.numel())
                loss_sum += float(loss.item()) * batch_n
                sample_count += batch_n
                
                # H1 输出是 log_p_leaf：直接 argmax；B0 为 raw logits
                if joint_leaf == "h1":
                    preds = torch.argmax(logits, dim=-1)
                else:
                    preds = torch.argmax(F.softmax(logits, dim=-1), dim=-1)
                
                # 收集输出和标签用于计算指标
                all_outputs.append(logits.cpu())
                all_labels.append(labels.cpu())
                all_preds.extend(preds.cpu().numpy().tolist())
                all_patient_ids.extend(patient_ids)
                if sample_ids is None:
                    start = len(all_sample_ids)
                    all_sample_ids.extend(range(start, start + int(labels.shape[0])))
                elif torch.is_tensor(sample_ids):
                    all_sample_ids.extend(int(x) for x in sample_ids.detach().cpu().tolist())
                else:
                    all_sample_ids.extend(int(x) for x in sample_ids)
                if joint_leaf == "h1" and classifier is not None:
                    packed = getattr(classifier, "_last_hierarchical_outputs", {}) or {}
                    if "root_logit" in packed and "positive_logits" in packed:
                        all_root_logits.append(packed["root_logit"].detach().cpu().reshape(-1))
                        all_pos_logits.append(packed["positive_logits"].detach().cpu())
                
                # 更新进度条
                pbar.set_postfix({'loss': loss.item()})
        
        # 计算平均损失：全局 loss_sum / 全局 sample_count
        from mujic.train_diag import reduce_mean_loss

        avg_loss = reduce_mean_loss(loss_sum, sample_count, device=self.device)
        
        # 合并所有批次的输出和标签
        all_outputs = torch.cat(all_outputs, dim=0)
        all_labels_tensor = torch.cat(all_labels, dim=0)
        
        # 转换为NumPy数组
        all_preds = np.array(all_preds)
        all_labels = all_labels_tensor.numpy()
        slice_macro = float(f1_score(all_labels, all_preds, average='macro', zero_division=0))
        slice_acc = float(np.mean(all_preds == all_labels))
        
        # 计算指标 - 切片级显式命名；不再输出含义不清的 f1 / macro_f1
        metrics = {
            'slice_accuracy': slice_acc,
            'slice_macro_f1': slice_macro,
            'precision': precision_score(all_labels, all_preds, average='macro', zero_division=0),
            'recall': recall_score(all_labels, all_preds, average='macro', zero_division=0),
            # Weighted平均（考虑样本数量）
            'weighted_precision': precision_score(all_labels, all_preds, average='weighted', zero_division=0),
            'weighted_recall': recall_score(all_labels, all_preds, average='weighted', zero_division=0),
            'weighted_f1': f1_score(all_labels, all_preds, average='weighted', zero_division=0),
            'pred_class_counts': {str(c): int((all_preds == c).sum()) for c in range(5)},
            'true_class_counts': {str(c): int((all_labels == c).sum()) for c in range(5)},
        }
        
        # 计算每个类别的指标
        try:
            precision_per_class = precision_score(all_labels, all_preds, average=None, zero_division=0)
            recall_per_class = recall_score(all_labels, all_preds, average=None, zero_division=0)
            f1_per_class = f1_score(all_labels, all_preds, average=None, zero_division=0)
            
            # 添加每个类别的指标
            class_names = ['negative', 'EGFR19', 'EGFR21', 'EGFR19_TP53', 'EGFR21_TP53']
            logger.info("📊 各类别详细指标:")
            for i, class_name in enumerate(class_names):
                if i < len(precision_per_class):
                    prec = precision_per_class[i]
                    rec = recall_per_class[i]
                    f1 = f1_per_class[i]
                    metrics[f'{class_name}_precision'] = prec
                    metrics[f'{class_name}_recall'] = rec
                    metrics[f'{class_name}_f1'] = f1
                    # 详细打印每个类别的指标
                    logger.info(f"  {class_name:12s}: P={prec:.3f}, R={rec:.3f}, F1={f1:.3f}")
            
            # 打印总体指标对比
            logger.info("📈 总体指标对比:")
            logger.info(f"  slice_macro_f1:    {metrics['slice_macro_f1']:.3f}")
            logger.info(f"  Weighted-F1: {metrics['weighted_f1']:.3f}")
            logger.info(f"  slice_accuracy:    {metrics['slice_accuracy']:.3f}")
        except Exception as e:
            logger.warning(f"计算每类指标失败: {e}")

        joint_cfg = getattr(self.config, "CLASSIFIER_CONFIG", {}) or {}
        if joint_cfg.get("joint_patient_select"):
            from mujic.patient_metrics import _as_pid_list
            from mujic.train_diag import (
                all_gather_rows,
                dedupe_and_patient_f1,
            )

            if joint_cfg.get("joint_leaf") == "h1":
                slice_probs = all_outputs.exp().detach().cpu()
            else:
                slice_probs = F.softmax(all_outputs, dim=-1).detach().cpu()
            pids = _as_pid_list(all_patient_ids, len(all_labels))
            extras = {}
            if joint_cfg.get("joint_leaf") == "h1" and all_root_logits and all_pos_logits:
                extras["root_logit"] = torch.cat(all_root_logits, dim=0)
                extras["positive_logits"] = torch.cat(all_pos_logits, dim=0)
            gathered = all_gather_rows(
                all_sample_ids, pids, all_labels.tolist(), slice_probs, extras=extras or None
            )
            expected = joint_cfg.get("expected_val_patients", 94)
            pm = dedupe_and_patient_f1(
                gathered["sample_ids"],
                gathered["patient_ids"],
                gathered["labels"],
                gathered["probs"],
                expected_patients=int(expected) if expected else None,
            )
            metrics["patient_macro_f1"] = float(pm["macro_f1"])
            metrics["patient_accuracy"] = float(pm["accuracy"])
            metrics["n_patients"] = float(pm["n_patients"])
            if self.is_rank_zero:
                logger.info(
                    "全局患者级选模指标 patient_macro_f1=%.4f patient_accuracy=%.4f n=%d "
                    "(本卡 slice_macro_f1=%.4f slice_accuracy=%.4f) val_loss=%.6f "
                    "(global loss_sum/sample_count)",
                    metrics["patient_macro_f1"],
                    metrics["patient_accuracy"],
                    int(metrics["n_patients"]),
                    metrics["slice_macro_f1"],
                    metrics["slice_accuracy"],
                    avg_loss,
                )
            if joint_cfg.get("joint_leaf") == "h1" and "root_logit" in gathered:
                from mujic.diag_metrics import (
                    leaf_and_gated_preds,
                    patient_leaf_vs_gated_from_probs,
                    positive_conditional_report,
                    positive_joint_four_class_metrics,
                    root_metrics,
                )

                # Deduplicate by sample_id for diagnostics (same filter as patient F1)
                seen = set()
                keep = []
                for i, sid in enumerate(gathered["sample_ids"]):
                    sid = int(sid)
                    if sid in seen:
                        continue
                    seen.add(sid)
                    keep.append(i)
                keep = np.asarray(keep, dtype=np.int64)
                g_labels = np.asarray(gathered["labels"], dtype=np.int64)[keep]
                g_pids = [gathered["patient_ids"][i] for i in keep]
                g_probs = (
                    gathered["probs"].numpy()
                    if torch.is_tensor(gathered["probs"])
                    else np.asarray(gathered["probs"])
                )[keep]
                g_root = (
                    gathered["root_logit"].numpy().reshape(-1)
                    if torch.is_tensor(gathered["root_logit"])
                    else np.asarray(gathered["root_logit"]).reshape(-1)
                )[keep]
                g_pos = (
                    gathered["positive_logits"].numpy()
                    if torch.is_tensor(gathered["positive_logits"])
                    else np.asarray(gathered["positive_logits"])
                )[keep]
                leaf_slice, gated_slice = leaf_and_gated_preds(
                    g_root, g_pos, p_leaf=g_probs
                )
                pos_cond = positive_conditional_report(g_labels, leaf_slice, g_pos)
                pos_joint = positive_joint_four_class_metrics(g_labels, leaf_slice)
                root_rep = root_metrics(g_labels, g_root)
                leaf_gated = patient_leaf_vs_gated_from_probs(
                    g_probs, g_root, g_pos, g_labels, g_pids
                )
                metrics["positive_conditional"] = pos_cond
                metrics["positive_joint_4class"] = pos_joint
                metrics["root"] = root_rep
                metrics["leaf_vs_gated"] = leaf_gated
                if self.is_rank_zero:
                    logger.info(
                        "阳性条件分布 true=%s pred=%s target-1=%s",
                        pos_cond["true_cond_counts"],
                        pos_cond["pred_cond_counts"],
                        pos_cond["target_minus_one_counts"],
                    )
                    logger.info(
                        "positive_joint_4class Acc=%.4f Macro-F1=%.4f recall=%s",
                        pos_joint["accuracy"],
                        pos_joint["macro_f1"],
                        pos_joint["per_class_recall"],
                    )
                    logger.info(
                        "root Acc=%.4f balAcc=%.4f F1=%.4f AUC=%s negR=%.4f posR=%.4f predPos=%.4f",
                        root_rep["accuracy"],
                        root_rep["balanced_accuracy"],
                        root_rep["f1"],
                        root_rep["auc"],
                        root_rep["negative_recall"],
                        root_rep["positive_recall"],
                        root_rep["pred_positive_rate"],
                    )
                    logger.info(
                        "leaf_vs_gated leaf_macro_f1=%.4f gated_macro_f1=%.4f disagree=%.4f "
                        "(gated 仅诊断，不参与 best)",
                        leaf_gated["leaf_macro_f1"],
                        leaf_gated["gated_macro_f1"],
                        leaf_gated["disagree_rate"],
                    )
        
        # 对于多分类，计算多类AUC（如果可能）
        try:
            # H1: all_outputs 是 log_p；B0: raw logits
            if joint_leaf == "h1":
                probas = all_outputs.exp()
            else:
                probas = F.softmax(all_outputs, dim=-1)
            if isinstance(probas, np.ndarray):
                probas = torch.as_tensor(probas, device=all_outputs.device)
            probas = probas.numpy()
            
            # 使用one-vs-rest方式计算AUC
            from sklearn.preprocessing import label_binarize
            y_bin = label_binarize(all_labels, classes=[0, 1, 2, 3, 4])
            if y_bin.shape[1] > 1:  # 确保有多个类别
                auc_score = roc_auc_score(y_bin, probas, multi_class='ovr', average='macro')
                metrics['auc'] = auc_score
        except Exception as e:
            logger.warning(f"计算多分类AUC失败: {e}")
        
        # 计算混淆矩阵
        conf_mat = confusion_matrix(all_labels, all_preds)
        
        # 如果使用监控器，记录更详细的评估信息
        if self.monitor:
            # 记录验证指标
            val_metrics = {f"val_{k}": v for k, v in metrics.items()}
            val_metrics["val_loss"] = avg_loss
            self.monitor.log_metrics(val_metrics, self.global_step)
            
            # 绘制混淆矩阵
            fig, ax = plt.subplots(figsize=(8, 8))
            sns.heatmap(conf_mat, annot=True, fmt='d', cmap='Blues', ax=ax)
            ax.set_xlabel('Predicted')
            ax.set_ylabel('True')
            ax.set_title('Confusion Matrix')
            
            # 添加到TensorBoard
            if self.monitor.writer:
                self.monitor.writer.add_figure('evaluation/confusion_matrix', fig, self.global_step)
            
            # 绘制ROC曲线（仅对二分类有效，多分类跳过）
            probas_array = np.array(probas) if not isinstance(probas, np.ndarray) else probas
            is_binary = len(np.unique(all_labels)) == 2 and (probas_array.ndim == 1 or probas_array.shape[1] == 1)
            if 'auc' in metrics and is_binary:
                # 确保probas是1D
                if probas_array.ndim > 1:
                    probas_1d = probas_array[:, 1] if probas_array.shape[1] > 1 else probas_array.flatten()
                else:
                    probas_1d = probas_array
                fpr, tpr, _ = roc_curve(all_labels, probas_1d)
                fig, ax = plt.subplots(figsize=(8, 8))
                ax.plot(fpr, tpr, label=f'AUC = {metrics["auc"]:.3f}')
                ax.plot([0, 1], [0, 1], 'k--')
                ax.set_xlabel('False Positive Rate')
                ax.set_ylabel('True Positive Rate')
                ax.set_title('ROC Curve')
                ax.legend()
                
                # 添加到TensorBoard
                if self.monitor.writer:
                    self.monitor.writer.add_figure('evaluation/roc_curve', fig, self.global_step)
            elif 'auc' in metrics:
                logger.info("多分类任务，绘制AUC曲线")
                try:
                    # 为多分类任务绘制每个类别的ROC曲线
                    from sklearn.preprocessing import label_binarize
                    
                    # 处理零维张量问题：确保标签是1D，输出是2D
                    processed_labels = []
                    processed_outputs = []
                    for labels, outputs in zip(all_labels, all_outputs):
                        # 统一转换为Tensor以支持 .dim() 操作
                        if not isinstance(labels, torch.Tensor):
                            # 处理numpy类型或python标量
                            labels = torch.as_tensor(labels)
                                
                        if not isinstance(outputs, torch.Tensor):
                            outputs = torch.as_tensor(outputs)

                        # 处理标签：确保至少是1D
                        if labels.dim() == 0:
                            labels = labels.unsqueeze(0)
                        processed_labels.append(labels.flatten().cpu())
                        
                        # 处理输出：确保是2D [batch, num_classes]
                        if outputs.dim() == 1:
                            outputs = outputs.unsqueeze(0)
                        processed_outputs.append(outputs.cpu())
                    
                    all_labels_tensor = torch.cat(processed_labels)
                    all_outputs_tensor = torch.cat(processed_outputs, dim=0)
                    
                    # 获取类别数量
                    n_classes = len(torch.unique(all_labels_tensor))
                    
                    # 将标签二值化
                    y_true_bin = label_binarize(all_labels_tensor.cpu().numpy(), 
                                              classes=list(range(n_classes)))
                    y_scores = torch.softmax(all_outputs_tensor, dim=1).cpu().numpy()
                    
                    # 计算每个类别的ROC曲线和AUC
                    fig, ax = plt.subplots(figsize=(10, 8))
                    
                    class_names = ['阴性', 'EGFR19', 'EGFR21', 'EGFR19+TP53', 'EGFR21+TP53']
                    colors = ['blue', 'red', 'green', 'orange', 'purple']
                    
                    for i in range(min(n_classes, len(class_names))):
                        if i < y_true_bin.shape[1]:  # 确保类别存在
                            fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_scores[:, i])
                            roc_auc = auc(fpr, tpr)
                            ax.plot(fpr, tpr, color=colors[i], lw=2,
                                   label=f'{class_names[i]} (AUC = {roc_auc:.2f})')
                    
                    ax.plot([0, 1], [0, 1], 'k--', lw=2, label='随机分类器')
                    ax.set_xlim([0.0, 1.0])
                    ax.set_ylim([0.0, 1.05])
                    ax.set_xlabel('假阳性率 (False Positive Rate)')
                    ax.set_ylabel('真阳性率 (True Positive Rate)')
                    ax.set_title('多分类ROC曲线')
                    ax.legend(loc="lower right")
                    ax.grid(True, alpha=0.3)
                    
                    # 添加到TensorBoard
                    if self.monitor.writer:
                        self.monitor.writer.add_figure('evaluation/multiclass_roc_curve', fig, self.global_step)
                    plt.close(fig)
                    
                    logger.info("多分类AUC曲线绘制完成")
                    
                except Exception as e:
                    logger.warning(f"绘制多分类AUC曲线失败: {e}")
                    logger.info("跳过AUC曲线绘制")
        
        logger.info(f"Epoch {epoch+1} 评估完成 - 损失: {avg_loss:.4f}, 指标: {metrics}")
        
        # 非 joint 路径保留旧字段别名，避免破坏其它训练入口
        joint_cfg_final = getattr(self.config, "CLASSIFIER_CONFIG", {}) or {}
        if not joint_cfg_final.get("joint_patient_select"):
            metrics.setdefault("accuracy", metrics.get("slice_accuracy", 0.0))
            metrics.setdefault("macro_f1", metrics.get("slice_macro_f1", 0.0))
            metrics.setdefault("f1", metrics.get("slice_macro_f1", 0.0))

        return avg_loss, metrics
    
    def _compute_grpo_loss(
        self, 
        model, 
        reference_model, 
        ct_images, 
        mask_images, 
        text_input_ids, 
        text_attention_mask, 
        clinical_features, 
        knowledge_features, 
        labels
    ):
        """
        计算GRPO损失（引导式强化偏好优化）
        
        Args:
            model: 当前模型
            reference_model: 参考模型
            ct_images: CT图像特征
            mask_images: 掩码特征
            text_input_ids: 文本输入ID
            text_attention_mask: 文本注意力掩码
            clinical_features: 临床特征
            knowledge_features: 知识特征
            labels: 标签
            
        Returns:
            outputs: 模型输出，包括logits
            total_loss: 总损失
        """
        # 1. 获取模型输出
        outputs = model(
            ct_images=ct_images,
            mask_images=mask_images,
            text_inputs=(text_input_ids, text_attention_mask) if text_input_ids is not None else None,
            clinical_features=clinical_features,
            knowledge_features=knowledge_features
        )
        
        # 2. 获取logits
        logits, output_dict = outputs
        
        # 确保维度正确
        # 确保 logits 是一个二维张量 [batch_size, num_classes]
        batch_size = labels.size(0)  # 通过标签获取批次大小
        if logits.dim() == 1:
            # 如果是一维，需要添加类别维度
            logits = logits.unsqueeze(0)
        elif logits.size(0) != batch_size:
            # 确保批次维度正确
            logits = logits.view(batch_size, -1)
        
        # 确保 labels 是长整型用于多分类交叉熵损失
        labels = labels.long()
        
        # 3. 计算损失 - 使用层次化损失或标准交叉熵 (支持动态权重调整)
        if hasattr(model.classifier, 'compute_hierarchical_loss'):
            # GRPO阶段通常在SFT之后，所以epoch应该从SFT的epoch继续
            # 这里简化处理，假设GRPO是在训练的后期阶段
            ce_loss, _ = model.classifier.compute_hierarchical_loss(
                labels, epoch=None, total_epochs=None  # GRPO使用默认权重
            )
        else:
            ce_loss = F.cross_entropy(logits, labels)
        
        # 4. 使用参考模型获取参考输出（无梯度）
        with torch.no_grad():
            ref_outputs, ref_output_dict = reference_model(
                ct_images=ct_images,
                mask_images=mask_images,
                text_inputs=(text_input_ids, text_attention_mask) if text_input_ids is not None else None,
                clinical_features=clinical_features,
                knowledge_features=knowledge_features
            )
            
            # 确保参考模型输出的维度也是正确的
            if ref_outputs.dim() == 1:
                ref_outputs = ref_outputs.unsqueeze(0)
            elif ref_outputs.size(0) != batch_size:
                ref_outputs = ref_outputs.view(batch_size, -1)
        
        # 5. 计算奖励
        with torch.no_grad():
            # 对于多分类，使用softmax和argmax获取预测类别
            pred_probs = F.softmax(logits, dim=-1)
            pred_class = torch.argmax(pred_probs, dim=-1)
            rewards = (pred_class == labels).float()
            
            # 如果有知识相关性分数，使用它调整奖励
            if 'knowledge_gate' in output_dict:
                knowledge_gate = output_dict['knowledge_gate']
                rewards = rewards * (0.7 + 0.3 * knowledge_gate.mean())
            
            # 归一化奖励
            mean_reward = rewards.mean()
            std_reward = rewards.std() + 1e-8  # 添加小值避免除零
            advantages = (rewards - mean_reward) / std_reward
        
        # 6. 计算KL散度 
        # 获取GRPO配置参数
        beta = float(self.config.MODEL_CONFIG.get('grpo', {}).get('beta', 0.1))
        
        # 对于多分类，使用softmax概率分布计算KL散度
        current_probs = F.softmax(logits, dim=-1)
        ref_probs = F.softmax(ref_outputs, dim=-1)
        
        # KL散度: KL(ref || current)
        kl_div = F.kl_div(
            F.log_softmax(logits, dim=-1),
            ref_probs,
            reduction='none'
        ).sum(dim=-1)
        kl_loss = kl_div.mean()
        
        # 7. 加权的KL散度作为探索项
        weighted_kl = advantages.mean() * beta * kl_loss
        
        # 8. 计算总损失 = 分类损失 + 探索项
        total_loss = ce_loss + weighted_kl
        
        # 9. 记录损失组件，便于调试
        if hasattr(self, 'monitor') and self.monitor:
            self.monitor.log_metrics({
                'ce_loss': ce_loss.item(),
                'kl_loss': kl_loss.item(),
                'weighted_kl': weighted_kl.item(),
                'advantages': advantages.mean().item(),
                'reward': rewards.mean().item()
            }, self.global_step)
        
        return outputs, total_loss
    
    def train_sft(self):
        """执行SFT训练"""
        logger.info(f"开始SFT训练，将训练 {self.config.NUM_EPOCHS} 轮")
        
        # 尝试加载之前的检查点
        try:
            loaded = self.load_checkpoint(os.path.join(self.save_dir, "best_model.pth"))
            if loaded:
                logger.info("成功加载先前的检查点，将从此继续训练")
            else:
                logger.info("未找到有效检查点，将从头开始训练")
        except Exception as e:
            logger.warning(f"加载检查点失败: {e}")
            logger.info("将从头开始训练")
        
        # 初始化最佳结果
        best_val_metric = 0.0
        best_epoch = -1
        
        # 遍历训练轮次
        for epoch in range(self.config.NUM_EPOCHS):
            logger.info(f"开始第 {epoch+1}/{self.config.NUM_EPOCHS} 轮训练...")
            
            if self._joint_active():
                epoch_lrs = self._log_and_assert_joint_lrs(epoch)
                logger.info("joint_leaf: 跳过温度调度")
                from mujic.train_diag import (
                    max_abs_delta,
                    snapshot_named_params,
                    summarize_channel_deltas,
                )

                def _pred(name: str) -> bool:
                    n = name.replace("module.", "")
                    return "classifier" in n or n.startswith("image_encoder") or "fusion" in n

                epoch_param_snap = snapshot_named_params(self.model, _pred)
            else:
                epoch_lrs = {}
                epoch_param_snap = None
                self.update_temperature(epoch, self.config.NUM_EPOCHS)
            
            # 训练一个周期
            train_loss, train_metrics, global_step = self.train_epoch(epoch, train_mode="sft")
            
            # 评估模型
            val_loss, val_metrics = self.evaluate(epoch)

            if self._joint_active() and epoch_param_snap is not None:
                from mujic.train_diag import (
                    max_abs_delta,
                    summarize_channel_deltas,
                )

                deltas = max_abs_delta(epoch_param_snap, self.model, lambda n: True)
                root_delta = summarize_channel_deltas(deltas, "root_head")
                head_delta = summarize_channel_deltas(deltas, "leaf_head")
                feat_delta = summarize_channel_deltas(deltas, "feature_extractor")
                fusion_delta = max(
                    [v for k, v in deltas.items() if "leaf_head" not in k and "feature_extractor" not in k] or [0.0]
                )
                # positive_joint last Linear weight: row i = channel i update magnitude
                pos_channel_delta = {}
                for name, param in self.model.named_parameters():
                    bare = name.replace("module.", "")
                    if "positive_joint_head" in bare and bare.endswith("weight") and param.ndim == 2 and param.size(0) == 4:
                        old = epoch_param_snap.get(name)
                        if old is not None:
                            d = (param.detach().float().cpu() - old).abs().max(dim=1).values
                            pos_channel_delta = {
                                n: float(d[i].item())
                                for i, n in enumerate(["EGFR19", "EGFR21", "EGFR19_TP53", "EGFR21_TP53"])
                            }
                logger.info(
                    "joint epoch=%s head_lr=%s feature_lr=%s fusion_lr=%s optimizer_steps=%s "
                    "max_abs_delta head=%.6e feature=%.6e fusion=%.6e root=%.6e pos_channels=%s",
                    epoch + 1,
                    epoch_lrs.get("head"),
                    epoch_lrs.get("feature_extractor"),
                    epoch_lrs.get("fusion_other"),
                    global_step,
                    head_delta,
                    feat_delta,
                    fusion_delta,
                    root_delta,
                    pos_channel_delta,
                )
                val_metrics["head_lr"] = float(epoch_lrs.get("head") or 0.0)
                val_metrics["feature_lr"] = float(epoch_lrs.get("feature_extractor") or 0.0)
                val_metrics["fusion_lr"] = float(epoch_lrs.get("fusion_other") or 0.0)
                val_metrics["optimizer_steps"] = float(global_step)
                val_metrics["param_delta_head"] = float(head_delta)
                val_metrics["param_delta_feature"] = float(feat_delta)
                val_metrics["param_delta_fusion"] = float(fusion_delta)
                val_metrics["param_delta_positive_channels"] = pos_channel_delta
            
            # 记录指标
            if self.monitor:
                metrics = {
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                    **{f'train_{k}': v for k, v in train_metrics.items()},
                    **{f'val_{k}': v for k, v in val_metrics.items()}
                }
                self.monitor.log_metrics(metrics, global_step)
            
            # 获取主要指标：joint 用 patient_macro_f1；其它路径兼容旧字段
            val_metric = val_metrics.get(
                "patient_macro_f1",
                val_metrics.get("macro_f1", val_metrics.get("f1", val_metrics.get("slice_macro_f1", 0.0))),
            )
            
            # 使用monitor保存模型（按配置策略）
            if self.monitor:
                self.monitor.save_model(
                    model=self.model,
                    epoch=epoch,
                    step=global_step,
                    val_loss=val_loss,
                    val_metric=val_metric,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler
                )
                
                # 每5个epoch检查磁盘使用情况
                if (epoch + 1) % 5 == 0:
                    self.monitor.get_disk_usage_info()
            
            # 🆕 额外保存逻辑：即使monitor策略不触发，也在以下情况保存
            # 1. 最佳验证损失改善时 - 覆盖 best_model.pth
            # 2. 每20个epoch强制保存一次 - 覆盖 latest_checkpoint.pth
            joint_select = bool(
                (getattr(self.config, "CLASSIFIER_CONFIG", {}) or {}).get("joint_patient_select")
            )
            if joint_select:
                from mujic.train_diag import should_replace_best

                replace = should_replace_best(val_metric, best_val_metric, val_loss, self.best_val_loss)
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                if replace:
                    logger.info(
                        "发现新的最佳模型! 患者级 Macro-F1: %.4f > %.4f",
                        val_metric,
                        best_val_metric,
                    )
                    best_val_metric = val_metric
                    best_epoch = epoch
                    self.best_epoch = epoch
                    self.save_checkpoint(epoch, val_loss, val_metrics, name="best_model.pth")
                    logger.info(
                        "💾 保存最佳患者级 Macro-F1 模型(覆盖): Epoch %s, F1=%.4f",
                        epoch + 1,
                        val_metric,
                    )
                elif self.is_rank_zero:
                    logger.info(
                        "val_loss=%.4f 未覆盖 best：患者 Macro-F1 %.4f 未超过 %.4f",
                        val_loss,
                        val_metric,
                        best_val_metric,
                    )
            elif val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_epoch = epoch
                # 🔧 使用固定名称覆盖，而不是独立命名
                self.save_checkpoint(epoch, val_loss, val_metrics, name="best_model.pth")
                logger.info(f"💾 保存最佳损失模型(覆盖): Epoch {epoch+1}, Val Loss: {val_loss:.4f}")
            
            if (epoch + 1) % 20 == 0:
                # 🔧 使用固定名称覆盖定期检查点
                self.save_checkpoint(epoch, val_loss, val_metrics, name="latest_checkpoint.pth")
                logger.info(f"💾 定期保存检查点(覆盖): Epoch {epoch+1}")
            
            # 检查是否是最佳模型（用于早停）
            if (not joint_select) and val_metric > best_val_metric:
                logger.info(f"发现新的最佳模型! Macro-F1: {val_metric:.4f} > {best_val_metric:.4f}")
                best_val_metric = val_metric
                best_epoch = epoch
            
            # 早停检查（分布式同步）
            should_stop = False
            if not getattr(self.config, 'DISABLE_EARLY_STOP', False) and epoch - best_epoch >= self.config.PATIENCE:
                should_stop = True
            
            # 在分布式训练中同步早停决定
            if dist.is_initialized():
                # 创建一个tensor来存储早停标志
                stop_tensor = torch.tensor([1 if should_stop else 0], dtype=torch.int64, device=self.device)
                # 使用all_reduce确保任何一个进程决定停止，所有进程都停止
                dist.all_reduce(stop_tensor, op=dist.ReduceOp.MAX)
                should_stop = stop_tensor.item() == 1
                # 同步所有进程
                dist.barrier()
            
            if should_stop:
                logger.info(f"达到早停条件，{self.config.PATIENCE} 轮未提升，停止训练")
                break
        
        return self.model
    
    def train_gpo(self):
        """
        使用引导式偏好优化(GPO)训练模型
        
        Returns:
            训练好的模型
        """
        logger.info(f"开始GPO训练，共 {self.config.TRAIN_CONFIG['num_epochs']} 轮...")
        
        # 确保文本编码器可训练（LoRA）
        self.config.MODEL_CONFIG['qwen']['trainable'] = True
        
        # GPO特定配置设置
        self.config.MODEL_CONFIG['qwen']['train_mode'] = 'gpo'
        
        # 如果有检查点，加载它
        if os.path.exists(os.path.join(self.save_dir, "best_model.pth")):
            self.load_checkpoint(os.path.join(self.save_dir, "best_model.pth"))
        
        # 训练循环
        for epoch in range(self.config.TRAIN_CONFIG['num_epochs']):
            # 训练一个周期
            train_loss, train_metrics, _ = self.train_epoch(epoch, train_mode="gpo")
            
            # 评估模型
            val_loss, val_metrics = self.evaluate(epoch)
            
            # 更新学习率
            self.scheduler.step(val_loss)
            
            # 保存最佳模型
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_epoch = epoch
                
                # 保存检查点
                self.save_checkpoint(epoch, val_loss, val_metrics)
                logger.info(f"保存新的最佳模型, 验证损失: {val_loss:.4f}")
        
        # 如果有最佳模型，加载它
        best_model_path = os.path.join(self.save_dir, "best_model.pth")
        if os.path.exists(best_model_path):
            self.load_checkpoint(best_model_path)
        
        logger.info(f"GPO训练完成! 最佳验证损失: {self.best_val_loss:.4f} (轮次 {self.best_epoch+1})")
        
        return self.model
    
    def train_grpo(self):
        """
        使用引导式强化偏好优化(GRPO)训练模型 - 内存优化版本
        
        Returns:
            训练好的模型
        """
        logger.info(f"🚀 开始内存优化GRPO训练，共 {self.config.TRAIN_CONFIG['num_epochs']} 轮...")
        
        # 导入内存优化模块
        from grpo_memory_optimization import MemoryOptimizedGRPO, get_memory_usage, optimize_grpo_config
        
        # 显示初始内存状态
        allocated, reserved = get_memory_usage()
        logger.info(f"💾 GRPO训练前GPU内存: 已分配={allocated:.2f}GB, 已保留={reserved:.2f}GB")
        
        # 应用内存优化配置
        optimized_config = optimize_grpo_config(self.config)
        logger.info("✅ 已应用GRPO内存优化配置")
        
        # 清理内存
        if torch.cuda.is_available():
            logger.info("🧹 GRPO训练前清理GPU内存...")
            torch.cuda.empty_cache()
            import gc
            gc.collect()
            
        # 创建内存优化的GRPO训练器
        grpo_trainer = MemoryOptimizedGRPO(self.config, self.model, self.device)
        
        # 创建轻量级参考模型
        if not grpo_trainer.create_lightweight_reference_model():
            logger.warning("⚠️ 参考模型创建失败，将使用简化模式")
        
        # 启用混合精度训练
        scaler = torch.cuda.amp.GradScaler() if optimized_config['train_config']['fp16'] else None
        if scaler:
            logger.info("🎯 启用混合精度训练")
        
        # 确保文本编码器可训练（LoRA）
        self.config.MODEL_CONFIG['qwen']['trainable'] = True
        
        # GRPO特定配置设置
        self.config.MODEL_CONFIG['qwen']['train_mode'] = 'grpo'
        
        # 如果有检查点，加载它以继续训练
        latest_checkpoint_path = os.path.join(self.save_dir, "best_model.pth")
        if os.path.exists(latest_checkpoint_path):
            self.load_checkpoint(latest_checkpoint_path)
            logger.info(f"已加载最新检查点: {latest_checkpoint_path}")
        
        # 应用优化的批次大小
        original_batch_size = self.train_loader.batch_size
        optimized_batch_size = optimized_config['dataloader']['batch_size']
        logger.info(f"📊 批次大小优化: {original_batch_size} → {optimized_batch_size}")
        
        # 内存优化的训练循环
        for epoch in range(self.config.TRAIN_CONFIG['num_epochs']):
            logger.info(f"🔄 GRPO训练 - 第 {epoch+1}/{self.config.TRAIN_CONFIG['num_epochs']} 轮")
            
            # 显示内存状态
            allocated, reserved = get_memory_usage()
            logger.info(f"💾 Epoch {epoch+1} 开始时GPU内存: {allocated:.2f}GB / {reserved:.2f}GB")
            
            # 设置模型为训练模式
            self.model.train()
            
            epoch_loss = 0.0
            epoch_metrics = {}
            num_batches = 0
            
            # 遍历训练数据（使用优化的批次大小）
            for batch_idx, batch in enumerate(self.train_loader):
                try:
                    # 准备批次数据
                    batch_data = self._prepare_batch_data(batch)
                    
                    # 使用内存优化的GRPO训练步骤
                    step_loss, step_metrics = grpo_trainer.train_step(
                        batch_data, self.optimizer, scaler
                    )
                    
                    epoch_loss += step_loss
                    
                    # 累积指标
                    for key, value in step_metrics.items():
                        if key not in epoch_metrics:
                            epoch_metrics[key] = 0.0
                        epoch_metrics[key] += value
                    
                    num_batches += 1
                    
                    # 定期显示进度和内存状态
                    if batch_idx % 10 == 0:
                        allocated, reserved = get_memory_usage()
                        logger.info(f"📊 Batch {batch_idx}: Loss={step_loss:.4f}, GPU={allocated:.1f}GB")
                        
                        # 显示多层次损失
                        level_losses = {k: v for k, v in step_metrics.items() if 'loss' in k}
                        if level_losses:
                            loss_str = ", ".join([f"{k}={v:.4f}" for k, v in level_losses.items()])
                            logger.info(f"🎯 多层次损失: {loss_str}")
                    
                    # 强制内存清理
                    if batch_idx % 5 == 0:
                        torch.cuda.empty_cache()
                        
                except RuntimeError as e:
                    if "out of memory" in str(e):
                        logger.error(f"❌ GPU内存不足在batch {batch_idx}: {e}")
                        torch.cuda.empty_cache()
                        
                        # 尝试降级处理
                        logger.info("🔄 尝试使用更小的微批次...")
                        grpo_trainer.memory_config['micro_batch_size'] = 1
                        continue
                    else:
                        raise e
            
            # 计算平均指标
            if num_batches > 0:
                avg_loss = epoch_loss / num_batches
                for key in epoch_metrics:
                    epoch_metrics[key] /= num_batches
                    
                logger.info(f"✅ Epoch {epoch+1} 训练完成:")
                logger.info(f"   平均损失: {avg_loss:.4f}")
                logger.info(f"   多层次损失: {epoch_metrics}")
            
            # 验证阶段
            logger.info(f"🔍 开始验证 Epoch {epoch+1}...")
            val_loss, val_metrics = self.evaluate_hierarchical(epoch)
            
            # 学习率调度
            if hasattr(self, 'scheduler') and self.scheduler:
                self.scheduler.step(val_loss)
            
            # 保存最佳模型
            if not hasattr(self, 'best_val_loss') or val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_epoch = epoch
                
                # 保存检查点
                self.save_checkpoint(epoch, val_loss, val_metrics)
                logger.info(f"💾 保存最佳模型: Epoch {epoch+1}, Val Loss: {val_loss:.4f}")
            
            # 内存清理
            torch.cuda.empty_cache()
            gc.collect()
        
            # 最终内存状态
            allocated, reserved = get_memory_usage()
            logger.info(f"💾 Epoch {epoch+1} 结束时GPU内存: {allocated:.2f}GB / {reserved:.2f}GB")
        
        logger.info(f"🎉 GRPO训练完成! 最佳验证损失: {self.best_val_loss:.4f} (轮次 {self.best_epoch+1})")
        return self.model
    
    def train_grpo_stepwise(self):
        """
        使用GSM8K风格分步分类GRPO训练模型
        
        Returns:
            训练好的模型
        """
        logger.info(f"🧬 开始GSM8K风格分步分类GRPO训练，共 {self.config.TRAIN_CONFIG['num_epochs']} 轮...")
        
        # 导入分步GRPO模块
        from grpo_memory_optimization import MemoryOptimizedGRPO, get_memory_usage, optimize_grpo_config
        
        # 显示初始内存状态
        allocated, reserved = get_memory_usage()
        logger.info(f"💾 分步GRPO训练前GPU内存: 已分配={allocated:.2f}GB, 已保留={reserved:.2f}GB")
        
        # 应用内存优化配置
        optimized_config = optimize_grpo_config(self.config)
        logger.info("✅ 已应用GRPO内存优化配置")
        
        # 清理内存
        if torch.cuda.is_available():
            logger.info("🧹 分步GRPO训练前清理GPU内存...")
            torch.cuda.empty_cache()
            import gc
            gc.collect()
            
        # 创建内存优化的分步GRPO训练器
        grpo_trainer = MemoryOptimizedGRPO(self.config, self.model, self.device, use_stepwise=True)
        
        # 创建轻量级参考模型
        if not grpo_trainer.create_lightweight_reference_model():
            logger.warning("⚠️ 参考模型创建失败，将使用简化模式")
        
        # 启用混合精度训练
        scaler = torch.cuda.amp.GradScaler() if optimized_config['train_config']['fp16'] else None
        if scaler:
            logger.info("🎯 启用混合精度训练")
        
        # 确保文本编码器可训练（LoRA）
        self.config.MODEL_CONFIG['qwen']['trainable'] = True
        
        # GRPO特定配置设置
        self.config.MODEL_CONFIG['qwen']['train_mode'] = 'grpo'
        
        # 如果有检查点，加载它以继续训练
        latest_checkpoint_path = os.path.join(self.save_dir, "best_model.pth")
        if os.path.exists(latest_checkpoint_path):
            self.load_checkpoint(latest_checkpoint_path)
            logger.info(f"已加载最新检查点: {latest_checkpoint_path}")
        
        # 应用优化的批次大小
        original_batch_size = self.train_loader.batch_size
        optimized_batch_size = optimized_config['dataloader']['batch_size']
        logger.info(f"📊 批次大小优化: {original_batch_size} → {optimized_batch_size}")
        
        # 内存优化的分步GRPO训练循环
        for epoch in range(self.config.TRAIN_CONFIG['num_epochs']):
            logger.info(f"🔄 分步GRPO训练 - 第 {epoch+1}/{self.config.TRAIN_CONFIG['num_epochs']} 轮")
            
            # 显示内存状态
            allocated, reserved = get_memory_usage()
            logger.info(f"💾 Epoch {epoch+1} 开始时GPU内存: {allocated:.2f}GB / {reserved:.2f}GB")
            
            # 设置模型为训练模式
            self.model.train()
            
            epoch_loss = 0.0
            epoch_metrics = {}
            num_batches = 0
            
            # 遍历训练数据（使用优化的批次大小）
            for batch_idx, batch in enumerate(self.train_loader):
                try:
                    # 准备批次数据
                    batch_data = self._prepare_batch_data(batch)
                    
                    # 使用内存优化的分步GRPO训练步骤
                    step_loss, step_metrics = grpo_trainer.train_step(
                        batch_data, self.optimizer, scaler
                    )
                    
                    epoch_loss += step_loss
                    
                    # 累积指标
                    for key, value in step_metrics.items():
                        if key not in epoch_metrics:
                            epoch_metrics[key] = 0.0
                        epoch_metrics[key] += value
                    
                    num_batches += 1
                    
                    # 定期显示进度和内存状态
                    if batch_idx % 10 == 0:
                        allocated, reserved = get_memory_usage()
                        logger.info(f"📊 Batch {batch_idx}: Loss={step_loss:.4f}, GPU={allocated:.1f}GB")
                        
                        # 显示分步损失详情
                        step_losses = {k: v for k, v in step_metrics.items() if 'step' in k and 'loss' in k}
                        if step_losses:
                            loss_str = ", ".join([f"{k}={v:.4f}" for k, v in step_losses.items()])
                            logger.info(f"🧬 分步损失: {loss_str}")
                        
                        # 显示准确率
                        step_accs = {k: v for k, v in step_metrics.items() if 'acc' in k}
                        if step_accs:
                            acc_str = ", ".join([f"{k}={v:.3f}" for k, v in step_accs.items()])
                            logger.info(f"🎯 分步准确率: {acc_str}")
                    
                    # 强制内存清理
                    if batch_idx % 5 == 0:
                        torch.cuda.empty_cache()
                        
                except RuntimeError as e:
                    if "out of memory" in str(e):
                        logger.error(f"❌ GPU内存不足在batch {batch_idx}: {e}")
                        torch.cuda.empty_cache()
                        
                        # 尝试降级处理
                        logger.info("🔄 尝试使用更小的微批次...")
                        grpo_trainer.memory_config['micro_batch_size'] = 1
                        continue
                    else:
                        raise e
            
            # 计算平均指标
            if num_batches > 0:
                avg_loss = epoch_loss / num_batches
                for key in epoch_metrics:
                    epoch_metrics[key] /= num_batches
                    
                logger.info(f"✅ Epoch {epoch+1} 分步GRPO训练完成:")
                logger.info(f"   平均损失: {avg_loss:.4f}")
                
                # 显示分步指标摘要
                step_metrics_summary = {k: v for k, v in epoch_metrics.items() if 'step' in k}
                if step_metrics_summary:
                    logger.info(f"   分步指标: {step_metrics_summary}")
            
            # 验证阶段
            logger.info(f"🔍 开始验证 Epoch {epoch+1}...")
            val_loss, val_metrics = self.evaluate_hierarchical(epoch)
            
            # 学习率调度
            if hasattr(self, 'scheduler') and self.scheduler:
                self.scheduler.step(val_loss)
            
            # 保存最佳模型
            if not hasattr(self, 'best_val_loss') or val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_epoch = epoch
                
                # 保存检查点
                self.save_checkpoint(epoch, val_loss, val_metrics)
                logger.info(f"💾 保存最佳分步GRPO模型: Epoch {epoch+1}, Val Loss: {val_loss:.4f}")
            
            # 内存清理
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                gc.collect()
            
            # 显示最终内存状态
            allocated, reserved = get_memory_usage()
            logger.info(f"💾 Epoch {epoch+1} 结束时GPU内存: {allocated:.2f}GB / {reserved:.2f}GB")
            
            # 监控记录
            if self.monitor:
                self.monitor.log_epoch({
                    'epoch': epoch + 1,
                    'train_loss': avg_loss,
                    'val_loss': val_loss,
                    **epoch_metrics,
                    **val_metrics
                })
        
        logger.info(f"🎊 分步GRPO训练完成! 最佳验证损失: {self.best_val_loss:.4f} (轮次 {self.best_epoch+1})")
        
        return self.model
    
    def train_final(self):
        """
        Final阶段训练: 锁定大语言模型，开放DINO v3和分类器训练
        """
        logger.info("🚀 开始Final阶段训练 (锁定LLM + 开放DINO v3 + 分类器)")
        
        # 冻结文本编码器参数（大语言模型）
        if hasattr(self.model, 'text_encoder'):
            for param in self.model.text_encoder.parameters():
                param.requires_grad = False
            logger.info("🔒 大语言模型(文本编码器)参数已锁定")
        
        # 图像编码器参数处理：根据解冻设置决定是否可训练
        if hasattr(self.model, 'image_encoder'):
            # 处理DDP包装的模型
            image_encoder = self.model.module.image_encoder if hasattr(self.model, 'module') else self.model.image_encoder
            
            # 检查是否有解冻管理器
            if hasattr(image_encoder, 'unfreezing_manager'):
                # 有解冻管理器，保持当前解冻状态
                trainable_params = sum(1 for param in image_encoder.parameters() if param.requires_grad)
                total_params = sum(1 for param in image_encoder.parameters())
                logger.info(f"✅ DINO v3解冻状态保持: {trainable_params}/{total_params} 参数可训练")
            else:
                # 没有解冻管理器，设置为可训练（但DINO内部可能仍然冻结）
                for param in image_encoder.parameters():
                    param.requires_grad = True
                logger.info("✅ 图像编码器参数设置为可训练")
        
        # 确保分类器参数可训练
        classifier = self.model.module.classifier if hasattr(self.model, 'module') else getattr(self.model, 'classifier', None)
        if classifier is not None:
            for param in classifier.parameters():
                param.requires_grad = True
            logger.info("✅ 分类器参数可训练")
        
        # 使用标准训练方法而不是GRPO（因为final阶段专注于分类任务）
        logger.info("🎯 使用标准监督学习进行Final训练...")
        return self.train_sft()
    
    def _prepare_batch_data(self, batch):
        """准备批次数据"""
        batch_data = {}
        for key, value in batch.items():
            if torch.is_tensor(value):
                batch_data[key] = value.to(self.device)
            else:
                batch_data[key] = value
        
        # 修复键名映射以匹配模型forward方法
        if 'ct_image' in batch_data:
            batch_data['ct_images'] = batch_data.pop('ct_image')
        if 'mask_image' in batch_data:
            batch_data['mask_images'] = batch_data.pop('mask_image')
        # 🆕 处理overlay图像
        if 'overlay_image' in batch_data:
            batch_data['overlay_images'] = batch_data.pop('overlay_image')
        # 🆕 处理病理图像
        if 'pathology_image' in batch_data:
            batch_data['pathology_images'] = batch_data.pop('pathology_image')
        if 'input_ids' in batch_data and 'attention_mask' in batch_data:
            # 模型期望text_inputs是一个元组(input_ids, attention_mask)
            batch_data['text_inputs'] = (
                batch_data.pop('input_ids'),
                batch_data.pop('attention_mask')
            )
        
        # 处理case_description - 它包含重要的临床信息
        # case_description已经通过数据集的文本处理流程融入到text_inputs中了
        # 但我们保留原始的case_description供知识图谱检索使用
        
        # 确保模型所需的所有参数都存在，如果不存在则设置为None
        # 🆕 添加overlay_images和pathology_images到参数列表
        # Phase-2: has_pathology + pathology_n_slides 进入模型（多图 mean-pool / 缺失置零）
        model_params = [
            'ct_images', 'mask_images', 'overlay_images', 'pathology_images',
            'text_inputs', 'clinical_features', 'knowledge_features',
            'has_pathology', 'pathology_n_slides',
        ]
        for param in model_params:
            if param not in batch_data:
                batch_data[param] = None

        # -----------------------------
        # 🧪 Ablation switches (Chapter 7 runbook)
        # -----------------------------
        ab_cfg = getattr(self.config, 'ABLATION_CONFIG', {}) or {}
        if ab_cfg.get('disable_text', False):
            batch_data['text_inputs'] = None
        if ab_cfg.get('disable_clinical', False):
            batch_data['clinical_features'] = None
        if ab_cfg.get('disable_knowledge', False):
            batch_data['knowledge_features'] = None
        if ab_cfg.get('disable_pathology', False):
            batch_data['pathology_images'] = None
            batch_data['has_pathology'] = None
            batch_data['pathology_n_slides'] = None
        
        # 移除模型不需要的字段
        # has_pathology / pathology_n_slides 已列入 model_params，不再剥离
        non_model_keys = ['patient_id', 'label', 'case_description', 'position_info', 'lesion_position_desc']
        for key in list(batch_data.keys()):  # 使用list()避免字典大小在迭代中改变
            if key in non_model_keys:
                if key == 'label':
                    # 保存label供损失计算使用，但不传给模型
                    batch_data['_label'] = batch_data.pop(key)
                else:
                    # 直接移除其他非模型字段
                    batch_data.pop(key)
        
        return batch_data

    def _analyze_and_print_hierarchical_loss(self, loss, loss_details, labels, step, logits):
        """分析和打印层次化损失详情 - 增强版"""
        try:
            # 基本损失信息
            print(f"\n🔍 Step {step} 层次化损失分析:")
            print(f"  总损失: {loss.item():.6f}")
            
            # 详细损失分解
            if isinstance(loss_details, dict):
                for key, value in loss_details.items():
                    if isinstance(value, torch.Tensor):
                        if value.numel() == 1:
                            print(f"  {key}: {value.item():.6f}")
                        else:
                            print(f"  {key}: {value.mean().item():.6f} (tensor)")
                    elif isinstance(value, (int, float)):
                        print(f"  {key}: {value:.6f}")
            
            # 🎯 增强的预测分析
            if logits is not None:
                print(f"  🔍 调试信息: logits.shape={logits.shape}, labels.shape={labels.shape}")
                preds = torch.argmax(logits, dim=1)
                
                # 1. 完整的预测和标签序列
                print(f"  📊 完整预测序列: {preds.tolist()}")
                print(f"  📊 完整标签序列: {labels.tolist()}")
                
                # 2. 类别分布分析
                pred_counts = torch.bincount(preds, minlength=5)
                label_counts = torch.bincount(labels, minlength=5)
                class_names = ['阴性', 'EGFR19', 'EGFR21', 'EGFR19+TP53', 'EGFR21+TP53']
                
                print(f"  📈 预测vs真实分布:")
                for i, name in enumerate(class_names):
                    print(f"    {name}: 预测{pred_counts[i]}个, 实际{label_counts[i]}个")
                
                # 3. Logits和概率分析
                logits_max = torch.max(logits, dim=1)[0]
                logits_min = torch.min(logits, dim=1)[0]
                probs = torch.softmax(logits, dim=1)
                avg_probs = probs.mean(dim=0)
                
                print(f"  📊 Logits范围: max={logits_max.mean().item():.4f}, min={logits_min.mean().item():.4f}")
                print(f"  📊 各类别平均概率: {[f'{p:.3f}' for p in avg_probs.tolist()]}")
                
                # 4. 预测多样性检查
                unique_preds = torch.unique(preds)
                unique_labels = torch.unique(labels)
                print(f"  🎯 唯一预测类别: {unique_preds.tolist()}")
                print(f"  🎯 唯一真实类别: {unique_labels.tolist()}")
                print(f"  🎯 预测多样性: {len(unique_preds)}/5 个类别")
                
                # 5. 详细准确率分析
                correct = (preds == labels).sum().item()
                total = labels.size(0)
                overall_acc = correct / total * 100
                print(f"  📈 总体准确率: {overall_acc:.2f}% ({correct}/{total})")
                
                # 6. 各类别准确率
                print(f"  📊 各类别准确率:")
                for class_id in range(5):
                    class_mask = labels == class_id
                    if class_mask.any():
                        class_correct = ((preds == labels) & class_mask).sum().item()
                        class_total = class_mask.sum().item()
                        class_acc = class_correct / class_total * 100
                        print(f"    {class_names[class_id]}: {class_acc:.1f}% ({class_correct}/{class_total})")
                
                # 7. 问题诊断
                if len(unique_preds) < 3:
                    print(f"  ⚠️  警告: 预测多样性不足 ({len(unique_preds)}/5)，可能存在严重类别偏向")
                
                # 8. 置信度分析
                max_probs = torch.max(probs, dim=1)[0]
                avg_confidence = max_probs.mean().item()
                print(f"  🎲 平均预测置信度: {avg_confidence:.4f}")
                
                # 9. 特别关注稀有类别
                rare_classes = [3, 4]  # EGFR19+TP53, EGFR21+TP53
                rare_predicted = sum(pred_counts[i].item() for i in rare_classes)
                rare_actual = sum(label_counts[i].item() for i in rare_classes)
                print(f"  🎯 稀有类别(3,4): 预测{rare_predicted}个, 实际{rare_actual}个")
            
        except Exception as e:
            print(f"❌ 损失分析出错: {e}")

    def evaluate_hierarchical(self, epoch):
        """层次化评估"""
        self.model.eval()
        total_loss = 0.0
        total_metrics = {}
        num_batches = 0
        
        with torch.no_grad():
            for batch in self.val_loader:
                batch_data = self._prepare_batch_data(batch)
                
                # 提取标签，但不传递给模型
                labels = batch_data.pop('_label', None)  # 移除_label，避免传递给模型
                if labels is None:
                    labels = batch_data.pop('label', None)  # 备用方案
                
                # 前向传播 - 现在batch_data中不包含_label
                outputs = self.model(**batch_data)
                
                # 计算层次化损失（评估模式）
                if labels is not None:
                    # 尝试使用模型的compute_hierarchical_loss方法（如果可用）
                    # 处理DDP包装的模型
                    classifier = self.model.module.classifier if hasattr(self.model, 'module') else getattr(self.model, 'classifier', None)
                    if classifier is not None and hasattr(classifier, 'compute_hierarchical_loss'):
                        loss_cfg = getattr(self.config, 'LOSS_CONFIG', {}) or {}
                        use_dynamic_levels = bool(loss_cfg.get('use_dynamic_level_weights', True))
                        fixed_levels = loss_cfg.get('weight_levels', None) if not use_dynamic_levels else None
                        loss, _ = classifier.compute_hierarchical_loss(
                            labels,
                            weight_final=float(loss_cfg.get('weight_final', 0.2)),
                            weight_levels=fixed_levels,
                            weight_conditional=float(loss_cfg.get('weight_conditional', 0.05)),
                            weight_confidence=float(loss_cfg.get('weight_confidence', 0.02)),
                            weight_alignment=float(loss_cfg.get('weight_alignment', 0.02)),
                            focal_gamma=float(loss_cfg.get('focal_gamma', 1.0)),
                            epoch=epoch,
                            total_epochs=self.config.TRAIN_CONFIG.get('num_epochs', 20),
                            class_weights=self.class_weights,
                        )
                    else:
                        loss = self._compute_hierarchical_eval_loss(outputs, labels)
                    
                    total_loss += loss.item()
                
                num_batches += 1
        
        avg_loss = total_loss / num_batches if num_batches > 0 else float('inf')
        
        self.model.train()
        return avg_loss, total_metrics

    def _compute_hierarchical_eval_loss(self, outputs, labels):
        """计算层次化评估损失 - 完全修复版本"""
        try:
            # 处理不同的模型输出格式
            if isinstance(outputs, tuple) and len(outputs) >= 2:
                # 模型返回(logits, outputs_dict)
                logits, outputs_dict = outputs
                
                # 验证logits格式
                if not torch.is_tensor(logits):
                    logger.error(f"❌ 期望logits为张量，但得到: {type(logits)}")
                    return torch.tensor(0.0, device=self.device)
                    
                # 验证标签格式
                if not torch.is_tensor(labels):
                    logger.error(f"❌ 期望labels为张量，但得到: {type(labels)}")
                    return torch.tensor(0.0, device=self.device)
                
                # 检查维度匹配
                if logits.size(0) != labels.size(0):
                    logger.error(f"❌ 批次大小不匹配: logits={logits.size(0)}, labels={labels.size(0)}")
                    return torch.tensor(0.0, device=self.device)
                
                # 计算损失（支持Focal Loss、类别权重和标签平滑）
                if self.use_focal_loss:
                    loss = self.focal_loss_fn(logits, labels.long())
                elif self.class_weights is not None:
                    loss = F.cross_entropy(logits, labels.long(), weight=self.class_weights, label_smoothing=self.label_smoothing)
                else:
                    loss = F.cross_entropy(logits, labels.long(), label_smoothing=self.label_smoothing)
                
                # 记录验证信息（仅在debug模式）
                if logger.isEnabledFor(logging.DEBUG):
                    with torch.no_grad():
                        pred = torch.argmax(logits, dim=1)
                        acc = (pred == labels.long()).float().mean()
                        logger.debug(f"验证损失: {loss:.4f}, 准确率: {acc:.4f}")
                
                return loss
                
            elif hasattr(outputs, 'logits'):
                # 如果是对象形式
                # 使用类别权重和标签平滑
                if self.class_weights is not None:
                    return F.cross_entropy(outputs.logits, labels.long(), weight=self.class_weights, label_smoothing=self.label_smoothing)
                else:
                    return F.cross_entropy(outputs.logits, labels.long(), label_smoothing=self.label_smoothing)
            elif torch.is_tensor(outputs):
                # 如果直接是logits张量
                if self.class_weights is not None:
                    return F.cross_entropy(outputs, labels.long(), weight=self.class_weights, label_smoothing=self.label_smoothing)
                else:
                    return F.cross_entropy(outputs, labels.long(), label_smoothing=self.label_smoothing)
            else:
                # 兜底情况，记录详细信息
                logger.error(f"❌ 无法识别的模型输出格式: {type(outputs)}")
                if isinstance(outputs, tuple):
                    logger.error(f"   元组长度: {len(outputs)}")
                    for i, item in enumerate(outputs):
                        logger.error(f"   元素{i}: {type(item)}")
                return torch.tensor(0.0, device=self.device)
                
        except Exception as e:
            logger.error(f"❌ 验证损失计算出错: {e}")
            logger.error(f"   outputs类型: {type(outputs)}")
            logger.error(f"   labels类型: {type(labels)}")
            return torch.tensor(0.0, device=self.device)

    def _load_reference_model(self):
        """加载参考模型的备用方法"""
        try:
            # 创建当前模型的副本作为参考模型
            from utils.model import MultimodalCancerModel
            reference_model = MultimodalCancerModel(self.config)
            reference_model.load_state_dict(self.model.state_dict())
            reference_model = reference_model.to(self.device)
            reference_model.eval()
            
            # 冻结参数
            for param in reference_model.parameters():
                param.requires_grad = False
                
            logger.info("✅ 创建当前模型副本作为参考模型")
            return reference_model
            
        except Exception as e:
            logger.error(f"❌ 创建参考模型失败: {e}")
            return None
