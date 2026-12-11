#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
EGFR-MP 模型评估与推理脚本

功能:
1. 加载训练好的模型权重
2. 对整个数据集进行推理并计算完整指标
3. 支持手动输入病人ID进行单个预测
"""

import os
import sys
import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
import logging
from pathlib import Path
from collections import Counter
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm

# 设置项目路径
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from config import config
from utils.model import MultimodalCancerModel
from utils.graph import GraphRAGRetriever
from dataset import create_datasets, MultimodalCancerDataset, custom_collate_fn
from transformers import AutoTokenizer
from torch.utils.data import DataLoader

# 指标计算
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
    balanced_accuracy_score, cohen_kappa_score, matthews_corrcoef
)
from utils.hierarchical_metrics import evaluate_and_write, render_markdown, render_paper_tables

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# 类别名称
CLASS_NAMES = ["阴性", "EGFR19", "EGFR21", "EGFR19+TP53", "EGFR21+TP53"]


def _strip_module_prefix(state_dict: dict) -> dict:
    """去掉 DDP 保存时的 module. 前缀。"""
    if not state_dict:
        return state_dict
    if not any(str(k).startswith("module.") for k in state_dict.keys()):
        return state_dict
    return {
        (k[len("module."):] if str(k).startswith("module.") else k): v
        for k, v in state_dict.items()
    }


def apply_ablation_config(
    no_hierarchical: bool = False,
    no_knowledge_gate: bool = False,
    final_without_level_probs: bool = False,
    joint_leaf: str | None = None,
) -> None:
    """按 M0–M8 消融开关改写全局 config（须在构建模型前调用）。"""
    if not hasattr(config, "CLASSIFIER_CONFIG") or config.CLASSIFIER_CONFIG is None:
        config.CLASSIFIER_CONFIG = {}
    config.CLASSIFIER_CONFIG["use_hierarchical"] = not bool(no_hierarchical)
    config.CLASSIFIER_CONFIG["final_without_level_probs"] = bool(final_without_level_probs)
    if joint_leaf:
        config.CLASSIFIER_CONFIG["joint_leaf"] = joint_leaf
        config.MODEL_CONFIG.setdefault("pathology", {})["fuse_logits"] = False
    fusion_cfg = config.MODEL_CONFIG.setdefault("fusion", {})
    if no_knowledge_gate:
        fusion_cfg["use_knowledge_gate"] = False
    logger.info(
        "消融配置: use_hierarchical=%s, use_knowledge_gate=%s, final_without_level_probs=%s, joint_leaf=%s",
        config.CLASSIFIER_CONFIG["use_hierarchical"],
        fusion_cfg.get("use_knowledge_gate", True),
        config.CLASSIFIER_CONFIG["final_without_level_probs"],
        config.CLASSIFIER_CONFIG.get("joint_leaf"),
    )


def load_model(
    checkpoint_path: str,
    device: torch.device,
    no_hierarchical: bool = False,
    no_knowledge_gate: bool = False,
    final_without_level_probs: bool = False,
    joint_leaf: str | None = None,
) -> MultimodalCancerModel:
    """
    加载模型和权重
    
    Args:
        checkpoint_path: 检查点文件路径
        device: 设备
        no_hierarchical: M0 扁平头
        no_knowledge_gate: M3 关闭知识门控
        final_without_level_probs: M6
        
    Returns:
        加载好权重的模型
    """
    logger.info(f"🔄 正在加载模型...")
    apply_ablation_config(
        no_hierarchical=no_hierarchical,
        no_knowledge_gate=no_knowledge_gate,
        final_without_level_probs=final_without_level_probs,
        joint_leaf=joint_leaf,
    )
    
    # 初始化模型
    model = MultimodalCancerModel(config)

    logger.info(f"📦 加载检查点: {checkpoint_path}")
    from mujic.checkpoint import (
        META_KEY,
        assert_checkpoint_not_invalid,
        validate_meta,
    )
    assert_checkpoint_not_invalid(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    from mujic.adapter import attach_joint_leaf_classifier

    kind = joint_leaf
    freeze_meta = None
    if isinstance(checkpoint, dict) and META_KEY in checkpoint:
        run = str(checkpoint[META_KEY].get("run_name", ""))
        if kind is None:
            kind = "h1" if "H1" in run else "b0"
        from pathlib import Path as _P
        import json as _json

        ckpt_p = _P(checkpoint_path)
        repo = _P(__file__).resolve().parent
        candidates = [
            ckpt_p.parent.parent / "FROZEN_CHECKPOINT.json",
            repo
            / "mujic/gate_runs/frozen_checkpoints"
            / f"{kind}_freeze_meta.json",
        ]
        for cand in candidates:
            if cand.exists():
                freeze_meta = _json.loads(cand.read_text(encoding="utf-8"))
                break
        validate_meta(
            checkpoint,
            expected_kind=kind,
            freeze_meta=freeze_meta,
            allow_missing_head_type=True,
        )
        logger.info(
            "checkpoint meta: %s -> joint_leaf=%s head_type=%s arch=%s (freeze_meta=%s)",
            run,
            kind,
            (freeze_meta or {}).get("head_type") or checkpoint[META_KEY].get("head_type"),
            (freeze_meta or {}).get("arch_version_canonical")
            or checkpoint[META_KEY].get("arch_version"),
            bool(freeze_meta),
        )
    if kind in {"b0", "h1"}:
        attach_joint_leaf_classifier(model, kind)
        from mujic.checkpoint import load_weights_into_model

        load_report = load_weights_into_model(
            model,
            checkpoint,
            expected_kind=kind,
            checkpoint_path=checkpoint_path,
        )
        logger.info("canonical loader coverage=%s", load_report.get("coverage"))
        model = model.to(device)
        model.eval()
        return model

    # 根据检查点格式加载权重
    if isinstance(checkpoint, dict):
        if 'is_lora' in checkpoint and checkpoint['is_lora']:
            logger.info("🔄 检测到LoRA检查点，加载可训练参数...")
            if 'trainable_state_dict' in checkpoint:
                trainable_state_dict = _strip_module_prefix(checkpoint['trainable_state_dict'])
                model_state_dict = model.state_dict()
                
                loaded_keys = []
                for key, value in trainable_state_dict.items():
                    if key in model_state_dict:
                        if model_state_dict[key].shape == value.shape:
                            model_state_dict[key] = value
                            loaded_keys.append(key)
                        else:
                            logger.warning(f"⚠️ 跳过形状不匹配的参数: {key}")
                    else:
                        # 尝试模糊匹配
                        for model_key in model_state_dict.keys():
                            if key in model_key or model_key in key:
                                if model_state_dict[model_key].shape == value.shape:
                                    model_state_dict[model_key] = value
                                    loaded_keys.append(model_key)
                                    break
                
                model.load_state_dict(model_state_dict, strict=False)
                logger.info(f"✅ LoRA参数加载完成，共加载 {len(loaded_keys)} 个参数")
        elif 'model_state_dict' in checkpoint:
            state = _strip_module_prefix(checkpoint['model_state_dict'])
            missing, unexpected = model.load_state_dict(state, strict=False)
            logger.info(
                f"✅ 标准检查点加载完成 (missing={len(missing)}, unexpected={len(unexpected)})"
            )
        elif 'model' in checkpoint:
            state = _strip_module_prefix(checkpoint['model'])
            model.load_state_dict(state, strict=False)
            logger.info("✅ 旧格式检查点加载完成")
        else:
            state = _strip_module_prefix(checkpoint)
            model.load_state_dict(state, strict=False)
            logger.info("✅ 直接state_dict加载完成")
    else:
        model.load_state_dict(checkpoint, strict=False)
        logger.info("✅ 直接state_dict加载完成")
    
    model = model.to(device)
    model.eval()
    
    # 打印检查点信息
    if isinstance(checkpoint, dict):
        if 'epoch' in checkpoint:
            logger.info(f"📊 检查点来自 Epoch: {checkpoint['epoch']}")
        if 'best_acc' in checkpoint:
            logger.info(f"📊 最佳准确率: {checkpoint['best_acc']:.4f}")
        if 'val_loss' in checkpoint:
            logger.info(f"📊 验证损失: {checkpoint['val_loss']:.4f}")
        if 'metrics' in checkpoint and isinstance(checkpoint['metrics'], dict):
            m = checkpoint['metrics']
            logger.info(
                f"📊 ckpt 验证 Macro-F1={m.get('macro_f1')} Acc={m.get('accuracy')}"
            )
    
    return model


def prepare_dataloader(
    tokenizer: AutoTokenizer,
    rag_retriever: Optional[GraphRAGRetriever],
    batch_size: int = 8,
    use_full_dataset: bool = True,
    split: str = "val",
    split_dir: Optional[str] = None,
) -> Tuple[DataLoader, pd.DataFrame]:
    """
    准备数据加载器
    
    Args:
        tokenizer: 分词器
        rag_retriever: 知识图谱检索器
        batch_size: 批次大小
        use_full_dataset: 是否使用完整数据集
        split: full | val | test —— 有 split_dir 时读对应 csv；否则 val 为行级 20%
        split_dir: 患者级划分目录（Part4）
        
    Returns:
        数据加载器和原始DataFrame
    """
    # 读取数据
    csv_path = config.CSV_FILE
    logger.info(f"📂 读取数据: {csv_path}")
    df = pd.read_csv(csv_path)
    logger.info(f"📊 总样本数: {len(df)}")

    split = (split or "full").lower()
    split_dir = split_dir or os.environ.get("HIKNOW_SPLIT_DIR")
    if split_dir:
        split_dir = Path(split_dir)
        # Part4: val=早停集，test=独立报告集
        fname = {"train": "train.csv", "val": "val.csv", "test": "test.csv"}.get(split, "test.csv")
        csv_split = split_dir / fname
        if not csv_split.exists():
            raise FileNotFoundError(f"split_dir 缺少 {fname}: {split_dir}")
        df = pd.read_csv(csv_split).reset_index(drop=True)
        logger.info(f"📊 患者级划分 {split} from {csv_split}: {len(df)} 样本, patients={df['patient_id'].nunique()}")
    elif split == "val":
        from sklearn.model_selection import train_test_split
        label_counts = df["label"].value_counts()
        if label_counts.min() >= 2:
            _, df = train_test_split(
                df, test_size=0.2, random_state=42, stratify=df["label"]
            )
        else:
            _, df = train_test_split(df, test_size=0.2, random_state=42)
        df = df.reset_index(drop=True)
        logger.warning(f"📊 行级验证划分（有患者泄漏风险）: {len(df)} 样本；Part4 请传 --split_dir")
    elif split == "test":
        test_csv = Path(csv_path).parent / "test.csv"
        if test_csv.exists():
            df = pd.read_csv(test_csv)
            logger.info(f"📊 使用 test.csv: {len(df)} 样本")
        else:
            logger.warning("未找到 test.csv，回退到全量数据")
    elif split != "full" and not use_full_dataset:
        logger.warning(f"未知 split={split}，使用全量数据")
    
    # 显示类别分布
    label_counts = df['label'].value_counts().sort_index()
    logger.info("📊 类别分布:")
    for label, count in label_counts.items():
        class_name = CLASS_NAMES[label] if label < len(CLASS_NAMES) else f"Class_{label}"
        logger.info(f"   {class_name}: {count} 样本 ({count/len(df)*100:.1f}%)")
    
    # 创建图像变换
    from utils.transforms import get_val_transforms
    transform = get_val_transforms()
    
    # 创建数据集
    dataset = MultimodalCancerDataset(
        df=df,
        image_transform=transform,
        tokenizer=tokenizer,
        graph_rag_retriever=rag_retriever,
        is_train=False,
        enable_vision_analysis=False,  # 推理时禁用视觉分析以加速
        enable_pathology=True
    )
    
    # 创建数据加载器
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        collate_fn=custom_collate_fn
    )
    
    return dataloader, df


@torch.no_grad()
def evaluate_full_dataset(
    model: MultimodalCancerModel,
    dataloader: DataLoader,
    device: torch.device,
    predict_source: str = "final",
) -> Dict:
    """
    对完整数据集进行评估
    
    Args:
        model: 模型
        dataloader: 数据加载器
        device: 设备
        predict_source: final | comp —— M5/M8 用组合路径 conditional_probs
        
    Returns:
        包含所有评估指标的字典
    """
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    all_patient_ids = []
    head_l1, head_l2, head_l3 = [], [], []
    leaf_root, leaf_q, leaf_p = [], [], []
    gate_values = []

    logger.info("🚀 开始全数据集推理...")

    def _ids_from_batch(raw, n: int) -> List[str]:
        if raw is None:
            return [f"unknown_{i}" for i in range(n)]
        if torch.is_tensor(raw):
            return [str(x) for x in raw.detach().cpu().tolist()]
        if isinstance(raw, (list, tuple, np.ndarray)):
            return [str(x) for x in raw]
        return [str(raw)] * n
    
    for batch in tqdm(dataloader, desc="推理进度"):
        try:
            # 准备输入数据
            ct_images = batch.get('ct_image')
            mask_images = batch.get('mask_image')
            overlay_images = batch.get('overlay_image')
            pathology_images = batch.get('pathology_image')
            text_inputs = batch.get('text_inputs')
            clinical_features = batch.get('clinical_features')
            knowledge_features = batch.get('knowledge_features')
            labels = batch.get('label')
            patient_ids = batch.get('patient_id', ['unknown'] * len(labels))
            
            # 移动到设备
            if ct_images is not None:
                ct_images = ct_images.to(device)
            if mask_images is not None:
                mask_images = mask_images.to(device)
            if overlay_images is not None:
                overlay_images = overlay_images.to(device)
            if pathology_images is not None:
                pathology_images = pathology_images.to(device)
            if clinical_features is not None:
                clinical_features = clinical_features.to(device)
            if knowledge_features is not None:
                knowledge_features = knowledge_features.to(device)
            
            # 处理文本输入
            processed_text_inputs = None
            if text_inputs is not None:
                if isinstance(text_inputs, list):
                    # 列表格式，需要重新处理
                    pass
                elif isinstance(text_inputs, dict):
                    processed_text_inputs = (
                        text_inputs['input_ids'].to(device),
                        text_inputs['attention_mask'].to(device)
                    )
            
            # 前向传播
            logits, outputs = model(
                ct_images=ct_images,
                mask_images=mask_images,
                overlay_images=overlay_images,
                pathology_images=pathology_images,
                text_inputs=processed_text_inputs,
                clinical_features=clinical_features,
                knowledge_features=knowledge_features
            )
            
            # 计算概率和预测
            probs = F.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)

            hout = None
            if isinstance(outputs, dict):
                hout = outputs.get("hierarchical_outputs")
                gate = outputs.get("knowledge_gate")
                if gate is not None and torch.is_tensor(gate):
                    gate_values.extend(gate.detach().cpu().numpy().reshape(-1).tolist())
                if predict_source == "comp" and isinstance(hout, dict) and "conditional_probs" in hout:
                    probs = hout["conditional_probs"].detach()
                    preds = torch.argmax(probs, dim=1)
                if isinstance(hout, dict) and "log_p_leaf" in hout:
                    from mujic.eval_guards import (
                        assert_no_final_bypass,
                    )
                    clf = model.module.classifier if hasattr(model, "module") else model.classifier
                    if type(clf).__name__ == "JointLeafClassifier":
                        assert_no_final_bypass(clf.leaf_head, hout)
                        probs = hout.get("p_leaf", hout["log_p_leaf"].exp()).detach()
                        preds = hout["log_p_leaf"].argmax(dim=-1)
            
            # 收集结果
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())
            n_b = int(labels.shape[0]) if hasattr(labels, "shape") else len(labels)
            all_patient_ids.extend(_ids_from_batch(patient_ids, n_b))

            if isinstance(hout, dict) and "level1_probs" in hout:
                head_l1.extend(hout["level1_probs"].detach().cpu().numpy())
                head_l2.extend(hout["level2_probs"].detach().cpu().numpy())
                head_l3.extend(hout["level3_probs"].detach().cpu().numpy())
            if isinstance(hout, dict) and "p_cond" in hout:
                leaf_root.extend(hout["root_logit"].detach().cpu().numpy().reshape(-1).tolist())
                leaf_q.extend(hout["p_cond"].detach().cpu().numpy())
                leaf_p.extend(hout["p_leaf"].detach().cpu().numpy())
            
        except Exception as e:
            logger.warning(f"⚠️ 批次处理失败: {e}")
            continue
    
    # 转换为numpy数组
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # 计算各种指标
    metrics = compute_metrics(all_labels, all_preds, all_probs)
    
    # 添加详细结果
    metrics['predictions'] = all_preds
    metrics['labels'] = all_labels
    metrics['probabilities'] = all_probs
    metrics['patient_ids'] = all_patient_ids
    if len(head_l1) == len(all_labels):
        metrics['head_probs'] = {
            "level1": np.asarray(head_l1),
            "level2": np.asarray(head_l2),
            "level3": np.asarray(head_l3),
        }
    if len(gate_values) == len(all_labels):
        metrics["knowledge_gate"] = np.asarray(gate_values, dtype=np.float64)
    if len(leaf_p) == len(all_labels):
        metrics["joint_leaf"] = {
            "root_logit": np.asarray(leaf_root),
            "p_cond": np.asarray(leaf_q),
            "p_leaf": np.asarray(leaf_p),
        }
    
    return metrics


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray
) -> Dict:
    """
    计算完整的分类评估指标
    
    Args:
        y_true: 真实标签
        y_pred: 预测标签
        y_prob: 预测概率
        
    Returns:
        指标字典
    """
    metrics = {}
    
    # 1. 基础指标
    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    metrics['balanced_accuracy'] = balanced_accuracy_score(y_true, y_pred)
    
    # 2. 精确率、召回率、F1
    metrics['precision_macro'] = precision_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['precision_micro'] = precision_score(y_true, y_pred, average='micro', zero_division=0)
    metrics['precision_weighted'] = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    
    metrics['recall_macro'] = recall_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['recall_micro'] = recall_score(y_true, y_pred, average='micro', zero_division=0)
    metrics['recall_weighted'] = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    
    metrics['f1_macro'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['f1_micro'] = f1_score(y_true, y_pred, average='micro', zero_division=0)
    metrics['f1_weighted'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    # 3. 每个类别的指标
    metrics['precision_per_class'] = precision_score(y_true, y_pred, average=None, zero_division=0)
    metrics['recall_per_class'] = recall_score(y_true, y_pred, average=None, zero_division=0)
    metrics['f1_per_class'] = f1_score(y_true, y_pred, average=None, zero_division=0)
    
    # 4. 混淆矩阵
    metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred)
    
    # 5. Cohen's Kappa
    metrics['cohen_kappa'] = cohen_kappa_score(y_true, y_pred)
    
    # 6. Matthews相关系数
    metrics['mcc'] = matthews_corrcoef(y_true, y_pred)
    
    # 7. AUC-ROC (如果有概率)
    try:
        if y_prob is not None and len(y_prob.shape) > 1:
            # One-vs-Rest AUC
            n_classes = y_prob.shape[1]
            y_true_onehot = np.eye(n_classes)[y_true]
            
            # 计算每个类别的AUC
            auc_per_class = []
            for i in range(n_classes):
                if len(np.unique(y_true_onehot[:, i])) > 1:
                    auc = roc_auc_score(y_true_onehot[:, i], y_prob[:, i])
                    auc_per_class.append(auc)
                else:
                    auc_per_class.append(np.nan)
            metrics['auc_per_class'] = auc_per_class
            
            # 宏平均AUC
            valid_aucs = [a for a in auc_per_class if not np.isnan(a)]
            metrics['auc_macro'] = np.mean(valid_aucs) if valid_aucs else 0.0
            
            # OvR AUC
            metrics['auc_ovr'] = roc_auc_score(y_true_onehot, y_prob, average='macro', multi_class='ovr')
    except Exception as e:
        logger.warning(f"⚠️ AUC计算失败: {e}")
        metrics['auc_per_class'] = [0.0] * 5
        metrics['auc_macro'] = 0.0
    
    # 8. 分类报告
    metrics['classification_report'] = classification_report(
        y_true, y_pred, 
        target_names=CLASS_NAMES,
        zero_division=0
    )
    
    return metrics


def print_metrics(metrics: Dict):
    """
    打印评估指标
    
    Args:
        metrics: 指标字典
    """
    print("\n" + "="*70)
    print("📊 模型评估结果")
    print("="*70)
    
    # 总体指标
    print("\n🎯 总体指标:")
    print(f"   准确率 (Accuracy):          {metrics['accuracy']*100:.2f}%")
    print(f"   平衡准确率 (Balanced Acc):  {metrics['balanced_accuracy']*100:.2f}%")
    print(f"   Cohen's Kappa:              {metrics['cohen_kappa']:.4f}")
    print(f"   Matthews CC:                {metrics['mcc']:.4f}")
    
    # Macro/Micro/Weighted 指标
    print("\n📈 聚合指标:")
    print(f"   {'指标':<15} {'Macro':<12} {'Micro':<12} {'Weighted':<12}")
    print(f"   {'-'*15} {'-'*12} {'-'*12} {'-'*12}")
    print(f"   {'Precision':<15} {metrics['precision_macro']*100:<12.2f} {metrics['precision_micro']*100:<12.2f} {metrics['precision_weighted']*100:<12.2f}")
    print(f"   {'Recall':<15} {metrics['recall_macro']*100:<12.2f} {metrics['recall_micro']*100:<12.2f} {metrics['recall_weighted']*100:<12.2f}")
    print(f"   {'F1-Score':<15} {metrics['f1_macro']*100:<12.2f} {metrics['f1_micro']*100:<12.2f} {metrics['f1_weighted']*100:<12.2f}")
    
    # 每个类别的指标
    print("\n📋 各类别指标:")
    print(f"   {'类别':<15} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'AUC':<12}")
    print(f"   {'-'*15} {'-'*12} {'-'*12} {'-'*12} {'-'*12}")
    for i, name in enumerate(CLASS_NAMES):
        precision = metrics['precision_per_class'][i] * 100 if i < len(metrics['precision_per_class']) else 0
        recall = metrics['recall_per_class'][i] * 100 if i < len(metrics['recall_per_class']) else 0
        f1 = metrics['f1_per_class'][i] * 100 if i < len(metrics['f1_per_class']) else 0
        auc = metrics.get('auc_per_class', [0]*5)[i] * 100 if i < len(metrics.get('auc_per_class', [])) else 0
        print(f"   {name:<15} {precision:<12.2f} {recall:<12.2f} {f1:<12.2f} {auc:<12.2f}")
    
    # AUC
    if 'auc_macro' in metrics:
        print(f"\n🎲 AUC-ROC (宏平均): {metrics['auc_macro']*100:.2f}%")
    
    # 混淆矩阵
    print("\n📊 混淆矩阵:")
    cm = metrics['confusion_matrix']
    # 打印表头
    print(f"   {'预测→':<12}", end="")
    for name in CLASS_NAMES:
        print(f"{name[:6]:<8}", end="")
    print()
    print(f"   {'真实↓':<12}", end="")
    print("-"*40)
    # 打印矩阵
    for i, name in enumerate(CLASS_NAMES):
        print(f"   {name:<12}", end="")
        for j in range(len(CLASS_NAMES)):
            print(f"{cm[i, j]:<8}", end="")
        print()
    
    # 详细分类报告
    print("\n📝 详细分类报告:")
    print(metrics['classification_report'])

    if metrics.get("hierarchical_markdown"):
        print("\n" + metrics["hierarchical_markdown"])
    
    print("="*70)


def predict_single_patient(
    model: MultimodalCancerModel,
    df: pd.DataFrame,
    tokenizer: AutoTokenizer,
    rag_retriever: Optional[GraphRAGRetriever],
    patient_id: str,
    device: torch.device
) -> Dict:
    """
    对单个病人进行预测
    
    Args:
        model: 模型
        df: 数据DataFrame
        tokenizer: 分词器
        rag_retriever: 知识图谱检索器
        patient_id: 病人ID
        device: 设备
        
    Returns:
        预测结果字典
    """
    # 查找病人数据
    patient_df = df[df['patient_id'].astype(str) == str(patient_id)]
    
    if len(patient_df) == 0:
        return {'error': f"未找到病人ID: {patient_id}"}
    
    logger.info(f"🔍 找到病人 {patient_id} 的 {len(patient_df)} 条记录")
    
    # 创建数据集
    from utils.transforms import get_val_transforms
    transform = get_val_transforms()
    
    dataset = MultimodalCancerDataset(
        df=patient_df,
        image_transform=transform,
        tokenizer=tokenizer,
        graph_rag_retriever=rag_retriever,
        is_train=False,
        enable_vision_analysis=False,
        enable_pathology=True
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=len(patient_df),
        shuffle=False,
        collate_fn=custom_collate_fn
    )
    
    # 推理
    model.eval()
    results = []
    
    with torch.no_grad():
        for batch in dataloader:
            ct_images = batch.get('ct_image')
            mask_images = batch.get('mask_image')
            overlay_images = batch.get('overlay_image')
            pathology_images = batch.get('pathology_image')
            clinical_features = batch.get('clinical_features')
            knowledge_features = batch.get('knowledge_features')
            labels = batch.get('label')
            
            # 移动到设备
            if ct_images is not None:
                ct_images = ct_images.to(device)
            if mask_images is not None:
                mask_images = mask_images.to(device)
            if overlay_images is not None:
                overlay_images = overlay_images.to(device)
            if pathology_images is not None:
                pathology_images = pathology_images.to(device)
            if clinical_features is not None:
                clinical_features = clinical_features.to(device)
            if knowledge_features is not None:
                knowledge_features = knowledge_features.to(device)
            
            # 前向传播
            logits, outputs = model(
                ct_images=ct_images,
                mask_images=mask_images,
                overlay_images=overlay_images,
                pathology_images=pathology_images,
                text_inputs=None,
                clinical_features=clinical_features,
                knowledge_features=knowledge_features
            )
            
            probs = F.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)
            
            for i in range(len(labels)):
                results.append({
                    'sample_idx': i,
                    'true_label': int(labels[i]),
                    'true_label_name': CLASS_NAMES[int(labels[i])],
                    'pred_label': int(preds[i]),
                    'pred_label_name': CLASS_NAMES[int(preds[i])],
                    'probabilities': probs[i].cpu().numpy().tolist(),
                    'confidence': float(probs[i].max())
                })
    
    # 聚合结果（按病人投票）
    if len(results) > 1:
        # 多数投票
        pred_counter = Counter([r['pred_label'] for r in results])
        final_pred = pred_counter.most_common(1)[0][0]
        
        # 平均概率
        avg_probs = np.mean([r['probabilities'] for r in results], axis=0)
        
        aggregated = {
            'patient_id': patient_id,
            'num_samples': len(results),
            'true_label': results[0]['true_label'],
            'true_label_name': results[0]['true_label_name'],
            'final_prediction': final_pred,
            'final_prediction_name': CLASS_NAMES[final_pred],
            'avg_probabilities': avg_probs.tolist(),
            'confidence': float(avg_probs.max()),
            'vote_distribution': dict(pred_counter),
            'sample_results': results
        }
    else:
        aggregated = {
            'patient_id': patient_id,
            'num_samples': 1,
            'true_label': results[0]['true_label'],
            'true_label_name': results[0]['true_label_name'],
            'final_prediction': results[0]['pred_label'],
            'final_prediction_name': results[0]['pred_label_name'],
            'avg_probabilities': results[0]['probabilities'],
            'confidence': results[0]['confidence'],
            'sample_results': results
        }
    
    return aggregated


def print_patient_result(result: Dict):
    """
    打印单个病人的预测结果
    
    Args:
        result: 预测结果字典
    """
    if 'error' in result:
        print(f"\n❌ {result['error']}")
        return
    
    print("\n" + "="*60)
    print(f"🏥 病人ID: {result['patient_id']}")
    print("="*60)
    
    print(f"\n📊 数据统计:")
    print(f"   样本数量: {result['num_samples']}")
    
    print(f"\n🎯 预测结果:")
    print(f"   真实标签: {result['true_label_name']} ({result['true_label']})")
    print(f"   预测标签: {result['final_prediction_name']} ({result['final_prediction']})")
    print(f"   置信度:   {result['confidence']*100:.2f}%")
    
    # 是否正确
    is_correct = result['true_label'] == result['final_prediction']
    status = "✅ 正确" if is_correct else "❌ 错误"
    print(f"   结果:     {status}")
    
    # 概率分布
    print(f"\n📈 概率分布:")
    probs = result['avg_probabilities']
    for i, name in enumerate(CLASS_NAMES):
        bar_len = int(probs[i] * 30)
        bar = "█" * bar_len + "░" * (30 - bar_len)
        print(f"   {name:<12} [{bar}] {probs[i]*100:5.2f}%")
    
    # 投票分布（如果有多个样本）
    if 'vote_distribution' in result and result['num_samples'] > 1:
        print(f"\n🗳️ 投票分布:")
        for label, count in result['vote_distribution'].items():
            print(f"   {CLASS_NAMES[label]}: {count} 票")
    
    print("="*60)


def interactive_menu(
    model: MultimodalCancerModel,
    df: pd.DataFrame,
    tokenizer: AutoTokenizer,
    rag_retriever: Optional[GraphRAGRetriever],
    device: torch.device
):
    """
    交互式菜单
    """
    print("\n" + "="*60)
    print("🏥 EGFR-MP 模型评估与推理系统")
    print("="*60)
    
    while True:
        print("\n📋 请选择操作:")
        print("   1. 全数据集推理 (计算完整指标)")
        print("   2. 单个病人推理 (输入病人ID)")
        print("   3. 查看数据集统计")
        print("   4. 随机抽样测试")
        print("   0. 退出")
        
        choice = input("\n请输入选项 (0-4): ").strip()
        
        if choice == '0':
            print("👋 再见!")
            break
            
        elif choice == '1':
            print("\n🚀 开始全数据集推理...")
            dataloader, _ = prepare_dataloader(
                tokenizer, rag_retriever, 
                batch_size=8, use_full_dataset=True
            )
            metrics = evaluate_full_dataset(model, dataloader, device)
            print_metrics(metrics)
            
        elif choice == '2':
            patient_id = input("\n请输入病人ID: ").strip()
            if patient_id:
                result = predict_single_patient(
                    model, df, tokenizer, rag_retriever, patient_id, device
                )
                print_patient_result(result)
            else:
                print("❌ 病人ID不能为空")
                
        elif choice == '3':
            print("\n📊 数据集统计:")
            print(f"   总样本数: {len(df)}")
            print(f"   病人数: {df['patient_id'].nunique()}")
            print("\n   类别分布:")
            for label, count in df['label'].value_counts().sort_index().items():
                name = CLASS_NAMES[label] if label < len(CLASS_NAMES) else f"Class_{label}"
                print(f"      {name}: {count} ({count/len(df)*100:.1f}%)")
                
        elif choice == '4':
            n_samples = input("\n请输入抽样数量 (默认5): ").strip()
            n_samples = int(n_samples) if n_samples.isdigit() else 5
            
            # 随机抽取病人
            unique_patients = df['patient_id'].unique()
            sample_patients = np.random.choice(
                unique_patients, 
                min(n_samples, len(unique_patients)), 
                replace=False
            )
            
            print(f"\n🎲 随机抽取 {len(sample_patients)} 个病人进行测试:")
            correct = 0
            for pid in sample_patients:
                result = predict_single_patient(
                    model, df, tokenizer, rag_retriever, str(pid), device
                )
                if 'error' not in result:
                    is_correct = result['true_label'] == result['final_prediction']
                    status = "✅" if is_correct else "❌"
                    if is_correct:
                        correct += 1
                    print(f"   {status} 病人 {pid}: 真实={result['true_label_name']}, "
                          f"预测={result['final_prediction_name']} (置信度: {result['confidence']*100:.1f}%)")
            
            print(f"\n📈 抽样准确率: {correct}/{len(sample_patients)} ({correct/len(sample_patients)*100:.1f}%)")
            
        else:
            print("❌ 无效选项，请重新输入")


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="EGFR-MP 模型评估与推理")
    parser.add_argument(
        "--checkpoint", type=str, 
        default="models/sft/best_model.pth",
        help="检查点路径 (默认: models/sft/best_model.pth)"
    )
    parser.add_argument(
        "--batch_size", type=int, default=8,
        help="批次大小 (默认: 8)"
    )
    parser.add_argument(
        "--mode", type=str, default="interactive",
        choices=["interactive", "full", "patient"],
        help="运行模式: interactive(交互), full(全量评估), patient(单病人)"
    )
    parser.add_argument(
        "--patient_id", type=str, default=None,
        help="病人ID (仅在mode=patient时使用)"
    )
    parser.add_argument(
        "--save_dir", type=str, default="outputs/eval",
        help="L1/L2/L3 与文献 3 类表输出目录"
    )
    parser.add_argument(
        "--no_hierarchical",
        action="store_true",
        help="M0: 扁平 5 类头 (use_hierarchical=False)",
    )
    parser.add_argument(
        "--no_knowledge_gate",
        action="store_true",
        help="M3: 关闭知识门控",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["val", "test", "full"],
        help="评估划分：有 --split_dir 时读对应 csv；否则 val=行级 20%",
    )
    parser.add_argument(
        "--split_dir",
        type=str,
        default=None,
        help="患者级划分目录（含 train/val/test.csv）",
    )
    parser.add_argument(
        "--predict_source",
        type=str,
        default="final",
        choices=["final", "comp"],
        help="final=最终头；comp=p_comp 组合路径（M5/M8）",
    )
    parser.add_argument(
        "--joint_leaf",
        type=str,
        default=None,
        choices=["b0", "h1"],
        help="加载 hierarchical_joint 分类头（若 checkpoint 含 meta 会自动识别）",
    )
    parser.add_argument(
        "--final_without_level_probs",
        action="store_true",
        help="加载时 Final 头不含 L1/L2/L3 输入（须与训练一致；M6 / M2-aux-only）",
    )
    
    args = parser.parse_args()
    if args.joint_leaf:
        from mujic.eval_joint import run_joint_eval

        run_joint_eval(args)
        return
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"🖥️ 使用设备: {device}")
    
    # 检查检查点
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        # 尝试其他路径
        alt_paths = [
            Path("models/sft/best_model.pth"),
            Path("models/sft/latest_checkpoint.pth"),
            Path("models/sft/final_model.pth")
        ]
        for alt in alt_paths:
            if alt.exists():
                checkpoint_path = alt
                logger.info(f"📦 使用备选检查点: {checkpoint_path}")
                break
        else:
            logger.error(f"❌ 找不到检查点文件!")
            return
    
    # 加载模型
    model = load_model(
        str(checkpoint_path),
        device,
        no_hierarchical=bool(args.no_hierarchical),
        no_knowledge_gate=bool(args.no_knowledge_gate),
        final_without_level_probs=bool(args.final_without_level_probs),
        joint_leaf=args.joint_leaf,
    )
    
    # 初始化tokenizer
    logger.info("🔄 加载Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        config.MODEL_CONFIG['qwen']['model_name'],
        trust_remote_code=True
    )
    
    # 初始化RAG检索器（可选）
    rag_retriever = None
    
    # 读取数据
    df = pd.read_csv(config.CSV_FILE)
    
    if args.mode == "interactive":
        interactive_menu(model, df, tokenizer, rag_retriever, device)
        
    elif args.mode == "full":
        dataloader, _ = prepare_dataloader(
            tokenizer, rag_retriever, 
            batch_size=args.batch_size,
            split=args.split,
            split_dir=args.split_dir,
        )
        metrics = evaluate_full_dataset(
            model, dataloader, device, predict_source=args.predict_source
        )
        save_dir = Path(args.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        run_name = save_dir.name
        pred_payload = {
            "patient_id": metrics["patient_ids"],
            "true_label": metrics["labels"],
            "pred_label": metrics["predictions"],
            **{f"prob_{i}": metrics["probabilities"][:, i] for i in range(metrics["probabilities"].shape[1])},
        }
        if metrics.get("knowledge_gate") is not None:
            pred_payload["knowledge_gate"] = metrics["knowledge_gate"]
        pred_df = pd.DataFrame(pred_payload)
        pred_csv = save_dir / "predictions.csv"
        pred_df.to_csv(pred_csv, index=False)
        if metrics.get("head_probs") is not None:
            hp = metrics["head_probs"]
            y_nat = np.asarray(metrics["labels"])
            l1 = np.asarray(hp["level1"])
            l2 = np.asarray(hp["level2"])
            l3 = np.asarray(hp["level3"])
            native_df = pd.DataFrame(
                {
                    "patient_id": metrics["patient_ids"],
                    "true_label": y_nat,
                    "l1_true": (y_nat > 0).astype(int),
                    "l1_pred": l1.argmax(axis=1),
                    "l1_prob_0": l1[:, 0],
                    "l1_prob_1": l1[:, 1],
                    "l2_true": np.where((y_nat == 2) | (y_nat == 4), 1, 0),
                    "l2_pred": l2.argmax(axis=1),
                    "l2_prob_0": l2[:, 0],
                    "l2_prob_1": l2[:, 1],
                    "l3_true": np.where((y_nat == 3) | (y_nat == 4), 1, 0),
                    "l3_pred": l3.argmax(axis=1),
                    "l3_prob_0": l3[:, 0],
                    "l3_prob_1": l3[:, 1],
                }
            )
            native_csv = save_dir / "native_heads.csv"
            native_df.to_csv(native_csv, index=False)
            logger.info(f"💾 native_heads.csv 已写入 {native_csv}")
        if metrics.get("joint_leaf") is not None:
            jl = metrics["joint_leaf"]
            q = np.asarray(jl["p_cond"])
            p = np.asarray(jl["p_leaf"])
            leaf_df = pd.DataFrame(
                {
                    "patient_id": metrics["patient_ids"],
                    "true_label": metrics["labels"],
                    "pred_label": metrics["predictions"],
                    "root_logit": jl["root_logit"],
                    "p_neg": p[:, 0],
                    "p_egfr19": p[:, 1],
                    "p_egfr21": p[:, 2],
                    "p_egfr19_tp53": p[:, 3],
                    "p_egfr21_tp53": p[:, 4],
                    "q_egfr19": q[:, 0],
                    "q_egfr21": q[:, 1],
                    "q_egfr19_tp53": q[:, 2],
                    "q_egfr21_tp53": q[:, 3],
                }
            )
            leaf_csv = save_dir / "hierarchical_leaf.csv"
            leaf_df.to_csv(leaf_csv, index=False)
            logger.info(f"💾 hierarchical_leaf.csv 已写入 {leaf_csv}")
        hier = evaluate_and_write(
            metrics["labels"],
            metrics["predictions"],
            metrics["probabilities"],
            save_dir,
            patient_ids=metrics["patient_ids"],
            head_probs=metrics.get("head_probs"),
            run_name=run_name,
        )
        metrics["hierarchical_markdown"] = render_markdown(hier)
        paper_md = render_paper_tables(hier, run_name=run_name)
        logger.info(f"💾 predictions.csv / hierarchical_report / paper_tables 已写入 {save_dir}")
        print_metrics(metrics)
        print("\n" + paper_md)
        
    elif args.mode == "patient":
        if args.patient_id:
            result = predict_single_patient(
                model, df, tokenizer, rag_retriever, args.patient_id, device
            )
            print_patient_result(result)
        else:
            logger.error("❌ patient模式需要指定 --patient_id")


if __name__ == "__main__":
    main()
