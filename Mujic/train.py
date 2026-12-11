# train.py
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
import pandas as pd
import argparse
import logging
import sys
import os
import time
import gc
from pathlib import Path
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
import random
import numpy as np

# 添加项目根目录到Python路径
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
import config  # 直接导入config模块
from utils.model import MultimodalCancerModel
from utils.graph import GraphRAGRetriever
from dataset import create_datasets, MultimodalCancerDataset, custom_collate_fn
from training import Trainer, setup_model, setup_optimizer
from monitor_training import TrainingMonitor

# 设置无缓冲日志输出
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, line_buffering=True)
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, line_buffering=True)

# 设置环境变量以处理NVML问题和内存优化
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:512'
os.environ['CUDA_LAUNCH_BLOCKING'] = '0'
os.environ['TORCH_USE_CUDA_DSA'] = '1'  # 启用CUDA设备侧断言

# 设置日志 - 修复版本，避免日志配置问题
try:
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_dir / 'train.log'),
            logging.StreamHandler(sys.stdout)
        ],
        force=True  # 强制重新配置日志
    )
except Exception as e:
    # 如果日志配置失败，使用简单配置
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True
    )
logger = logging.getLogger(__name__)

def setup_distributed():
    """设置分布式训练环境"""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        
        # 初始化分布式环境
        dist.init_process_group(backend='nccl', init_method='env://')
        torch.cuda.set_device(local_rank)
        
        logger.info(f"🚀 分布式训练初始化: rank={rank}, world_size={world_size}, local_rank={local_rank}")
        return rank, world_size, local_rank
    else:
        # 单GPU训练
        return 0, 1, 0

def cleanup_distributed():
    """清理分布式环境"""
    if dist.is_initialized():
        dist.destroy_process_group()

def is_main_process():
    """检查是否是主进程"""
    return not dist.is_initialized() or dist.get_rank() == 0

def get_gpu_memory_usage():
    """获取GPU内存使用情况"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3  # GB
        reserved = torch.cuda.memory_reserved() / 1024**3   # GB
        return allocated, reserved
    return 0, 0

def clear_gpu_memory():
    """清理GPU内存"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        gc.collect()

def set_seed(seed: int = 42):
    """设置随机种子，保证实验可复现"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    logger.info(f"随机种子已设置为: {seed}")

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="训练多模态癌症预测模型")
    parser.add_argument(
        "--stage",
        type=str,
        default="sft",
        choices=["sft", "gpo", "grpo", "final", "all"],
        help="训练阶段: sft(监督微调), gpo(引导式优化), grpo(引导式强化优化), final(仅图像分类), all(全部阶段)"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=config.config.TRAIN_CONFIG['batch_size'],
        help="批次大小"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=config.config.TRAIN_CONFIG['num_epochs'],
        help="训练轮次"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=config.config.TRAIN_CONFIG['learning_rate'],
        help="学习率"
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=config.config.TRAIN_CONFIG['learning_rate'],
        help="学习率（与--lr相同，兼容性参数）"
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=config.config.MODEL_CONFIG.get('grpo', {}).get('beta', 0.2),
        help="GRPO的beta系数，控制KL惩罚强度"
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=config.config.TRAIN_CONFIG['weight_decay'],
        help="权重衰减"
    )
    parser.add_argument(
        "--use_knowledge",
        action="store_true",
        help="是否使用知识图谱增强"
    )
    parser.add_argument(
        "--adversarial",
        action="store_true",
        help="是否使用对抗性训练"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子"
    )
    parser.add_argument(
        "--fp16",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="是否使用混合精度训练（默认沿用 configs/config.yaml 的 fp16；可用 --no-fp16 关闭）"
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="恢复训练的检查点路径"
    )
    parser.add_argument(
        "--model_save_dir",
        type=str,
        default=str(config.config.MODEL_SAVE_DIR),
        help="模型保存目录"
    )
    parser.add_argument(
        "--log_dir",
        type=str,
        default=str(config.config.LOG_DIR),
        help="日志保存目录"
    )
    # RAG相关参数
    parser.add_argument(
        "--enable_rag",
        action="store_true",
        help="强制启用RAG知识图谱检索"
    )
    parser.add_argument(
        "--disable_rag",
        action="store_true",
        help="完全禁用RAG检索（静默模式）"
    )
    parser.add_argument(
        "--rag_silent",
        action="store_true",
        default=True,
        help="RAG静默模式，不输出警告日志"
    )
    parser.add_argument(
        "--stepwise_grpo",
        action="store_true",
        help="启用GSM8K风格的分步分类GRPO训练"
    )
    parser.add_argument(
        "--skip_sft_loading",
        action="store_true",
        help="跳过SFT模型加载，直接使用预训练模型开始GRPO训练"
    )
    parser.add_argument(
        "--unfreeze_dino_layers",
        type=int,
        default=0,
        help="解冻DINO v3最后N层参与训练 (0=完全冻结, 2=解冻最后2层, 4=解冻最后4层)"
    )
    parser.add_argument(
        "--dino_lr_scale",
        type=float,
        default=0.1,
        help="DINO解冻层的学习率缩放因子 (相对于主学习率)"
    )
    parser.add_argument(
        "--local-rank",
        type=int,
        default=0,
        help="分布式训练的本地rank"
    )
    parser.add_argument(
        "--disable_early_stop",
        action="store_true",
        help="禁用早停机制，训练完整的epoch数"
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=None,
        help="早停耐心值（默认沿用 configs/config.yaml 的 patience；不设则不覆盖）"
    )
    parser.add_argument(
        "--use_class_weights",
        action="store_true",
        help="是否使用类别权重解决不平衡问题"
    )
    parser.add_argument(
        "--class_weights",
        type=float,
        nargs='+',
        default=[1.0, 1.0, 1.0, 1.0, 1.0],
        help="类别权重列表，用于解决类别不平衡问题"
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=config.config.TRAIN_CONFIG.get('gradient_accumulation_steps', 8),
        help="梯度累积步数"
    )
    parser.add_argument(
        "--no_hierarchical",
        action="store_true",
        help="M0: 关闭层次化分类头，使用扁平 5 类头",
    )
    parser.add_argument(
        "--joint_leaf",
        type=str,
        default=None,
        choices=["b0", "h1", "mujic", "muhic"],
        help="MuJIC/MuHiC：b0|mujic=直接五分类(MuJIC)，h1|muhic=层次条件叶节点NLL(MuHiC)",
    )
    parser.add_argument(
        "--weight_conditional",
        type=float,
        default=None,
        help="组合路径 KL 一致性损失权重；M1 设为 0",
    )
    parser.add_argument(
        "--weight_alignment",
        type=float,
        default=None,
        help="组合路径 MSE 对齐损失权重；M1 设为 0",
    )
    parser.add_argument(
        "--weight_confidence",
        type=float,
        default=None,
        help="类依赖置信度损失权重；M2-aux-only 设为 0",
    )
    parser.add_argument(
        "--no_knowledge_gate",
        action="store_true",
        help="M3: 关闭知识门控，知识特征直接拼接或不注入",
    )
    parser.add_argument(
        "--split_dir",
        type=str,
        default=None,
        help="患者级划分目录（含 train.csv/val.csv/test.csv 与 split_manifest.json）；Part4 必填",
    )
    parser.add_argument(
        "--final_without_level_probs",
        action="store_true",
        help="Final 头仅输入共享特征 h，不拼接 L1/L2/L3 概率（M6 / M2-aux-only）",
    )
    parser.add_argument(
        "--detach_level_probs",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Final←Level 是否 stop-gradient；M7 用 --no-detach_level_probs",
    )
    parser.add_argument(
        "--weight_final",
        type=float,
        default=None,
        help="最终 5 类损失权重；M8 可设 0 仅优化层次路径",
    )
    parser.add_argument(
        "--run_name",
        type=str,
        default="",
        help="实验名，写入保存目录后缀，如 hiknow_m0",
    )
    
    return parser.parse_args()

def find_best_model_path(stage):
    """查找指定阶段的最佳模型路径"""
    logs_dir = Path("logs") / stage
    if not logs_dir.exists():
        return None
    
    # 查找所有时间戳目录
    timestamp_dirs = [d for d in logs_dir.iterdir() if d.is_dir()]
    if not timestamp_dirs:
        return None
    
    # 找到最新的时间戳目录
    latest_dir = max(timestamp_dirs, key=lambda x: x.name)
    models_dir = latest_dir / "models"
    
    if not models_dir.exists():
        return None
    
    # 查找best_model.pth或最佳loss的模型
    best_model_path = models_dir / "best_model.pth"
    if best_model_path.exists():
        return str(best_model_path)
    
    # 如果没有best_model.pth，查找loss最低的模型
    model_files = list(models_dir.glob("model_epoch_*_loss_*.pth"))
    if model_files:
        # 按loss排序，选择最小的
        def extract_loss(path):
            try:
                loss_part = path.stem.split("_loss_")[1]
                return float(loss_part)
            except:
                return float('inf')
        
        best_model = min(model_files, key=extract_loss)
        return str(best_model)
    
    return None

def load_checkpoint(model, checkpoint_path, device):
    """加载checkpoint - 修复版本，支持LoRA和PyTorch 2.6"""
    try:
        # 修复PyTorch 2.6的weights_only问题
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        
        # 检查是否是LoRA检查点
        if isinstance(checkpoint, dict) and 'is_lora' in checkpoint and checkpoint['is_lora']:
            logger.info("🔄 检测到LoRA检查点，加载可训练参数...")
            if 'trainable_state_dict' in checkpoint:
                # 只加载可训练参数（LoRA参数）
                trainable_state_dict = checkpoint['trainable_state_dict']
                
                # 获取当前模型的state_dict
                model_state_dict = model.state_dict()
                
                # 只更新存在于检查点中的参数
                loaded_params = 0
                for name, param in trainable_state_dict.items():
                    if name in model_state_dict:
                        model_state_dict[name].copy_(param)
                        loaded_params += 1
                    else:
                        logger.warning(f"⚠️ 参数 {name} 在当前模型中不存在，跳过")
                
                logger.info(f"✅ LoRA检查点加载完成，更新了 {loaded_params} 个参数")
                
                # 显示训练信息
                if 'epoch' in checkpoint:
                    logger.info(f"📊 SFT训练信息: 轮次={checkpoint['epoch']}, 验证损失={checkpoint.get('val_loss', 'N/A'):.6f}")
                if 'metrics' in checkpoint and checkpoint['metrics']:
                    metrics = checkpoint['metrics']
                    logger.info(f"📈 SFT性能: 准确率={metrics.get('accuracy', 0):.4f}, F1={metrics.get('f1', 0):.4f}")
                
            else:
                logger.warning("⚠️ LoRA检查点中未找到trainable_state_dict")
                return model
                
        elif isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            # 标准检查点格式
            model.load_state_dict(checkpoint['model_state_dict'])
            logger.info("✅ 标准检查点加载完成")
        elif isinstance(checkpoint, dict) and 'model' in checkpoint:
            # 旧格式
            model.load_state_dict(checkpoint['model'])
            logger.info("✅ 旧格式检查点加载完成")
        else:
            # 直接是state_dict
            model.load_state_dict(checkpoint)
            logger.info("✅ 直接state_dict加载完成")
            
        logger.info(f"✅ 成功加载模型: {checkpoint_path}")
        return model
        
    except Exception as e:
        logger.error(f"❌ 加载模型失败: {checkpoint_path}")
        logger.error(f"   错误详情: {e}")
        logger.warning("🔄 将继续使用预训练模型")
        return model

def update_config(args):
    """根据命令行参数更新配置"""
    # 更新训练配置
    config.config.TRAIN_CONFIG['batch_size'] = args.batch_size
    config.config.TRAIN_CONFIG['num_epochs'] = args.epochs
    
    # 处理学习率参数（支持--lr和--learning_rate两种形式）
    learning_rate = getattr(args, 'learning_rate', None) or args.lr
    config.config.TRAIN_CONFIG['learning_rate'] = learning_rate
    
    config.config.TRAIN_CONFIG['weight_decay'] = args.weight_decay
    # 仅在 CLI 显式传入时覆盖；否则保留 yaml（此前 store_true 默认 False 会关掉混合精度）
    if args.fp16 is not None:
        config.config.TRAIN_CONFIG['fp16'] = bool(args.fp16)
    
    # 处理类别权重参数
    if hasattr(args, 'use_class_weights') and args.use_class_weights:
        config.config.TRAIN_CONFIG['use_class_weights'] = True
        config.config.TRAIN_CONFIG['class_weights'] = args.class_weights
        logger.info(f"✅ 启用类别权重: {args.class_weights}")
    
    # 处理梯度累积步数
    if hasattr(args, 'gradient_accumulation_steps'):
        config.config.TRAIN_CONFIG['gradient_accumulation_steps'] = args.gradient_accumulation_steps
    
    # 🔑 关键修复：同时更新基础属性
    config.config.BATCH_SIZE = args.batch_size
    config.config.NUM_EPOCHS = args.epochs
    config.config.LEARNING_RATE = learning_rate
    config.config.WEIGHT_DECAY = args.weight_decay
    
    # 早停控制参数（仅显式传入时覆盖 yaml，避免默认 patience=3 截断训练）
    config.config.DISABLE_EARLY_STOP = args.disable_early_stop
    if args.patience is not None:
        config.config.PATIENCE = int(args.patience)
        config.config.TRAIN_CONFIG['patience'] = int(args.patience)    
    # 更新模型配置
    if args.stage in ["sft", "gpo", "grpo"]:
        config.config.MODEL_CONFIG['qwen']['train_mode'] = args.stage
    
    # 更新知识图谱使用配置
    if args.disable_rag:
        config.config.MODEL_CONFIG['use_knowledge'] = False
        config.config.TRAIN_CONFIG['enable_rag'] = False
        config.config.TRAIN_CONFIG['rag_silent_mode'] = True
        logger.info("知识图谱增强: 完全禁用（静默模式）")
    elif args.enable_rag:
        config.config.MODEL_CONFIG['use_knowledge'] = True
        config.config.TRAIN_CONFIG['enable_rag'] = True
        config.config.TRAIN_CONFIG['rag_silent_mode'] = not args.rag_silent
        logger.info("知识图谱增强: 强制启用")
    else:
        config.config.MODEL_CONFIG['use_knowledge'] = args.use_knowledge
        config.config.TRAIN_CONFIG['enable_rag'] = args.use_knowledge
        config.config.TRAIN_CONFIG['rag_silent_mode'] = args.rag_silent
        logger.info(f"知识图谱增强: {'启用' if args.use_knowledge else '禁用'}")
    
    # 更新GRPO特定配置
    if args.stage == "grpo" or args.stage == "all":
        if 'grpo' not in config.config.MODEL_CONFIG:
            config.config.MODEL_CONFIG['grpo'] = {}
        config.config.MODEL_CONFIG['grpo']['beta'] = args.beta
        # 添加分步GRPO配置
        if hasattr(args, 'stepwise_grpo'):
            config.config.use_stepwise_grpo = args.stepwise_grpo
            logger.info(f"分步GRPO: {'启用' if args.stepwise_grpo else '禁用'}")
    
    # 更新对抗性训练配置
    config.config.TRAIN_CONFIG['adversarial'] = args.adversarial
    
    # 更新SFT跳过配置
    if hasattr(args, 'skip_sft_loading'):
        config.config.skip_sft_loading = args.skip_sft_loading
        logger.info(f"SFT模型加载: {'跳过' if args.skip_sft_loading else '正常'}")
    
    # 更新目录配置
    config.config.MODEL_SAVE_DIR = Path(args.model_save_dir)
    config.config.LOG_DIR = Path(args.log_dir)
    if getattr(args, "run_name", ""):
        config.config.MODEL_SAVE_DIR = config.config.MODEL_SAVE_DIR / args.run_name
        config.config.LOG_DIR = config.config.LOG_DIR / args.run_name

    # HiKnow 消融开关（M0–M3 / M0-Focal）
    if not hasattr(config.config, "CLASSIFIER_CONFIG") or config.config.CLASSIFIER_CONFIG is None:
        config.config.CLASSIFIER_CONFIG = {}
    use_m0_focal = bool(getattr(args, "m0_focal", False))
    if getattr(args, "joint_leaf", None):
        _jl = str(args.joint_leaf)
        _jl = {"mujic": "b0", "muhic": "h1"}.get(_jl, _jl)
        config.config.CLASSIFIER_CONFIG["joint_leaf"] = _jl
        config.config.CLASSIFIER_CONFIG["joint_patient_select"] = True
        config.config.CLASSIFIER_CONFIG["use_m0_focal"] = False
        patho = config.config.MODEL_CONFIG.setdefault("pathology", {})
        patho["fuse_logits"] = False
        config.config.CLASSIFIER_CONFIG["expected_val_patients"] = 94
        config.config.TRAIN_CONFIG["use_class_weights"] = False
        config.config.TRAIN_CONFIG["label_smoothing"] = 0.0
        config.config.TRAIN_CONFIG["fp16"] = False
        config.config.TRAIN_CONFIG["warmup_steps"] = 0
        config.config.TRAIN_CONFIG["use_focal_loss"] = False
        if not hasattr(config.config, "LOSS_CONFIG") or config.config.LOSS_CONFIG is None:
            config.config.LOSS_CONFIG = {}
        config.config.LOSS_CONFIG["weight_conditional"] = 0.0
        config.config.LOSS_CONFIG["weight_alignment"] = 0.0
        config.config.LOSS_CONFIG["weight_confidence"] = 0.0
        # Phase-2 internal LR matrix / three-seed matrix overrides (env only; no 94/test)
        if os.environ.get("HIKNOW_PHASE2_INTERNAL_LR") == "1" or os.environ.get(
            "HIKNOW_PHASE2_SEED_MATRIX"
        ) == "1":
            jc = config.config.CLASSIFIER_CONFIG
            jc["head_lr"] = float(os.environ["HIKNOW_HEAD_LR"])
            jc["feature_lr"] = float(os.environ["HIKNOW_FEATURE_LR"])
            jc["fusion_lr"] = float(os.environ["HIKNOW_FUSION_LR"])
            jc["expected_val_patients"] = int(os.environ["HIKNOW_EXPECTED_VAL_PATIENTS"])
            jc["enforce_val_fingerprint"] = False
            jc["phase2_freeze_fusion_backbone"] = True
            jc["split_dir"] = os.environ.get("HIKNOW_SPLIT_DIR") or jc.get("split_dir")
            logger.info(
                "PHASE2_MATRIX: head_lr=%s feature_lr=%s fusion_lr=%s expected_patients=%s seed=%s",
                jc["head_lr"],
                jc["feature_lr"],
                jc["fusion_lr"],
                jc["expected_val_patients"],
                getattr(args, "seed", None),
            )
        logger.info(
            "joint_leaf=%s: 诊断关闭 sampler权重/Focal/LS/AMP/warmup/KL/MSE/confidence；头LR将在optimizer设为1e-3",
            args.joint_leaf,
        )
    elif use_m0_focal:
        # Force flat head + shared Final Focal; disable label smoothing for fairness vs M2 Final
        config.config.CLASSIFIER_CONFIG["use_hierarchical"] = False
        config.config.CLASSIFIER_CONFIG["use_m0_focal"] = True
        config.config.TRAIN_CONFIG["label_smoothing"] = 0.0
        logger.info("M0-Focal: flat head + shared final_head_focal_loss; label_smoothing=0")
    elif getattr(args, "no_hierarchical", False):
        config.config.CLASSIFIER_CONFIG["use_hierarchical"] = False
        config.config.CLASSIFIER_CONFIG["use_m0_focal"] = False
        logger.info("M0: 扁平 5 类头 (use_hierarchical=False)")
    else:
        config.config.CLASSIFIER_CONFIG["use_hierarchical"] = True
        config.config.CLASSIFIER_CONFIG["use_m0_focal"] = False

    if not hasattr(config.config, "LOSS_CONFIG") or config.config.LOSS_CONFIG is None:
        config.config.LOSS_CONFIG = {}
    if args.weight_conditional is not None:
        config.config.LOSS_CONFIG["weight_conditional"] = float(args.weight_conditional)
        logger.info(f"weight_conditional={args.weight_conditional}")
    if args.weight_alignment is not None:
        config.config.LOSS_CONFIG["weight_alignment"] = float(args.weight_alignment)
        logger.info(f"weight_alignment={args.weight_alignment}")
    if getattr(args, "weight_confidence", None) is not None:
        config.config.LOSS_CONFIG["weight_confidence"] = float(args.weight_confidence)
        logger.info(f"weight_confidence={args.weight_confidence}")

    fusion_cfg = config.config.MODEL_CONFIG.setdefault("fusion", {})
    if getattr(args, "no_knowledge_gate", False):
        fusion_cfg["use_knowledge_gate"] = False
        logger.info("M3: 关闭知识门控 (use_knowledge_gate=False)")

    if getattr(args, "final_without_level_probs", False):
        config.config.CLASSIFIER_CONFIG["final_without_level_probs"] = True
        logger.info("final_without_level_probs=True (Final 仅接收共享特征 h)")
    if getattr(args, "detach_level_probs", None) is not None:
        config.config.LOSS_CONFIG["detach_level_probs"] = bool(args.detach_level_probs)
        logger.info(f"detach_level_probs={args.detach_level_probs}")
    if getattr(args, "weight_final", None) is not None:
        config.config.LOSS_CONFIG["weight_final"] = float(args.weight_final)
        logger.info(f"weight_final={args.weight_final}")
    if getattr(args, "split_dir", None):
        config.config.SPLIT_DIR = str(args.split_dir)
        logger.info(f"使用患者级划分目录: {args.split_dir}")
    
    logger.info(f"已根据命令行参数更新配置")
    return config.config

def load_data(config):
    """加载数据"""
    logger.info("开始加载数据...")
    try:
        # 🔑 关键修复：检查是否有环境变量指定的数据文件
        csv_file_path = os.environ.get('TRAIN_DATA_FILE')
        if csv_file_path:
            csv_file = Path(csv_file_path)
            logger.info(f"🔄 使用环境变量指定的数据文件: {csv_file}")
        else:
            csv_file = config.CSV_FILE
            logger.info(f"📁 使用配置文件默认数据文件: {csv_file}")
        
        # 检查CSV文件是否存在
        if not csv_file.exists():
            raise FileNotFoundError(f"CSV文件不存在: {csv_file}")
        
        # 加载CSV数据，处理末尾额外逗号的问题
        df = pd.read_csv(csv_file)
        logger.info(f"原始CSV数据加载完成，共 {len(df)} 条记录")
        
        # 删除空列（由末尾逗号产生）
        df = df.dropna(axis=1, how='all')
        
        # 确保标签列存在且是整数类型
        if 'label' in df.columns:
            # 过滤掉无效的标签值（只保留0-4的整数标签）
            df = df[df['label'].astype(str).str.match(r'^[0-4]$')]
            df['label'] = df['label'].astype(int)
            logger.info(f"✅ 标签列已清理并转换为整数类型，保留 {len(df)} 条有效记录")
        else:
            raise ValueError("CSV文件中未找到'label'列")
        
        # 🔧 改进：优先使用CSV中已有的图像路径，只在缺失时才生成
        # 检查CSV中是否已有有效的ct_image和mask_image列
        if 'ct_image' in df.columns and 'mask_image' in df.columns:
            # CSV中已有路径，检查是否有效
            has_valid_paths = df['ct_image'].notna().any() and df['mask_image'].notna().any()
            if has_valid_paths:
                logger.info("✅ 使用CSV中已有的图像路径")
            else:
                logger.info("⚠️ CSV中的图像路径为空，将生成新路径")
                has_valid_paths = False
        else:
            has_valid_paths = False
            logger.info("⚠️ CSV中缺少图像路径列，将生成新路径")
        
        # 只在没有有效路径时才生成
        if not has_valid_paths:
            def generate_image_paths(patient_id):
                """根据patient_id生成正确的图像文件路径"""
                patient_str = str(patient_id)
                # patient_id格式: base_id_slice_num (如: 00050374_1)
                if '_' in patient_str:
                    base_id, slice_num = patient_str.rsplit('_', 1)
                    ct_filename = f"{base_id}_ct_{slice_num}.jpg"
                    mask_filename = f"{base_id}_mask_{slice_num}.png"
                else:
                    # 兼容其他格式
                    ct_filename = f"{patient_str}_ct.jpg"
                    mask_filename = f"{patient_str}_mask.png"
                return ct_filename, mask_filename
            
            # 生成正确的图像文件路径
            image_paths = df["patient_id"].apply(generate_image_paths)
            df["ct_image"] = [path[0] for path in image_paths]
            df["mask_image"] = [path[1] for path in image_paths]
        
        # 🔑 关键改进：在数据源头过滤无效数据
        logger.info("🔍 过滤无效数据...")
        valid_rows = []
        invalid_count = 0
        
        for idx, row in df.iterrows():
            ct_path = config.IMAGE_DIR / row["ct_image"]
            mask_path = config.MASK_DIR / row["mask_image"]
            
            if ct_path.exists() and mask_path.exists():
                valid_rows.append(row)
            else:
                invalid_count += 1
        
        # 只保留有效数据
        df = pd.DataFrame(valid_rows).reset_index(drop=True)
        
        logger.info(f"📊 数据过滤完成:")
        logger.info(f"   有效数据: {len(df)} 条记录 ({len(df)/(len(df)+invalid_count)*100:.1f}%)")
        logger.info(f"   无效数据: {invalid_count} 条记录 ({invalid_count/(len(df)+invalid_count)*100:.1f}%)")
        
        if len(df) == 0:
            raise ValueError("没有找到任何有效的数据样本！请检查数据路径和文件命名格式。")
        
        # 初始化Tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            config.MODEL_CONFIG['qwen']['model_name'],
            trust_remote_code=True
        )
        logger.info(f"成功加载Tokenizer: {config.MODEL_CONFIG['qwen']['model_name']}")
        
        # 初始化知识图谱检索器
        logger.info("初始化知识图谱检索器...")
        rag_retriever = None
        if config.MODEL_CONFIG.get('use_knowledge', False):
            try:
                rag_model_name = config.MODEL_CONFIG['rag'].get('model_name', 'gemma3:4b')
                rag_retriever = GraphRAGRetriever(model_name=rag_model_name)
                logger.info("成功初始化知识图谱检索器")
            except Exception as e:
                logger.error(f"初始化知识图谱检索器失败: {e}")
                logger.warning("将继续训练，但不使用知识图谱增强")
                config.MODEL_CONFIG['use_knowledge'] = False
        
        if not config.MODEL_CONFIG.get('use_knowledge', False):
            # 创建一个功能完整的Mock RAG检索器，避免len()错误
            class MockRAGRetriever:
                def __init__(self, knowledge_dim=512, silent_mode=True):
                    self.knowledge_dim = knowledge_dim
                    self._silent_mode = silent_mode  # 静默模式标志
                
                def get_knowledge_features(self, patient_id, case_description):
                    """返回Mock知识特征"""
                    return {
                        "features": torch.zeros(1, self.knowledge_dim), 
                        "relevance_score": torch.tensor(0.0)
                    }
                
                def retrieve(self, patient_id, query=None):
                    """Mock检索方法，返回固定文本"""
                    return "无可用的知识图谱数据"
                
                def __len__(self):
                    """修复len()错误"""
                    return 0
                
                def __bool__(self):
                    """确保布尔值判断正常"""
                    return True
                
                def __iter__(self):
                    """修复迭代错误"""
                    return iter([])
            
            knowledge_dim = config.MODEL_CONFIG['fusion'].get('knowledge_dim', 512)
            silent_mode = config.TRAIN_CONFIG.get('rag_silent_mode', True)
            rag_retriever = MockRAGRetriever(knowledge_dim, silent_mode)
            logger.info("使用Mock知识图谱检索器（静默模式：不使用知识增强）")
        
        # 创建数据集
        logger.info("创建训练和验证数据集...")
        from sklearn.model_selection import train_test_split
        import torchvision.transforms as transforms
        
        # 设置图像转换
        train_transform = transforms.Compose([
            transforms.Resize(config.IMAGE_SIZE),
            transforms.ToTensor(),
        ])
        
        val_transform = transforms.Compose([
            transforms.Resize(config.IMAGE_SIZE),
            transforms.ToTensor(),
        ])
        
        # 划分：优先患者级 manifest（Part4）；否则回退行级 80/20（历史行为，存在患者泄漏）
        split_dir = getattr(config, "SPLIT_DIR", None) or os.environ.get("HIKNOW_SPLIT_DIR")
        if split_dir:
            split_dir = Path(split_dir)
            train_csv, val_csv = split_dir / "train.csv", split_dir / "val.csv"
            if not train_csv.exists() or not val_csv.exists():
                raise FileNotFoundError(f"SPLIT_DIR 缺少 train.csv/val.csv: {split_dir}")
            train_df = pd.read_csv(train_csv)
            val_df = pd.read_csv(val_csv)
            # 仅保留当前 df 中存在的路径有效行（与上文过滤一致）
            key = "ct_image" if "ct_image" in df.columns else None
            if key:
                ok = set(df[key].astype(str))
                train_df = train_df[train_df[key].astype(str).isin(ok)].reset_index(drop=True)
                val_df = val_df[val_df[key].astype(str).isin(ok)].reset_index(drop=True)
            tr_p = set(train_df["patient_id"].astype(str))
            va_p = set(val_df["patient_id"].astype(str))
            if tr_p & va_p:
                raise RuntimeError(f"患者级划分泄漏: train∩val={len(tr_p & va_p)}")
            logger.info(f"✅ 患者级划分: {split_dir}")
            logger.info(f"   train patients={len(tr_p)} slices={len(train_df)}; val patients={len(va_p)} slices={len(val_df)}")
        else:
            label_counts = df['label'].value_counts()
            min_count = label_counts.min()
            if min_count >= 2:
                train_df, val_df = train_test_split(
                    df, test_size=0.2, random_state=42, stratify=df['label']
                )
                logger.warning("⚠️ 使用行级分层划分（存在患者切片跨集合泄漏风险）；Part4 请传 --split_dir")
            else:
                logger.warning(f"⚠️ 某些类别样本过少 (最少: {min_count})，使用随机划分")
                train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)
        
        logger.info(f"📊 数据集划分完成:")
        logger.info(f"   训练集: {len(train_df)} 样本")
        logger.info(f"   验证集: {len(val_df)} 样本")
        
        # 创建数据集实例
        train_dataset = MultimodalCancerDataset(
            df=train_df.reset_index(drop=True),
            image_transform=train_transform,
            tokenizer=tokenizer,
            graph_rag_retriever=rag_retriever,  # 使用已初始化的RAG检索器
            is_train=True
        )
        
        val_dataset = MultimodalCancerDataset(
            df=val_df.reset_index(drop=True),
            image_transform=val_transform,
            tokenizer=tokenizer,
            graph_rag_retriever=rag_retriever,  # 使用已初始化的RAG检索器
            is_train=False
        )
        
        logger.info(f"数据集创建完成: 训练集 {len(train_dataset)} 样本, 验证集 {len(val_dataset)} 样本")
        
        # 创建WeightedRandomSampler进行类别平衡
        from torch.utils.data import WeightedRandomSampler
        from collections import Counter
        
        # 获取训练集标签
        train_labels = train_df['label'].tolist()
        train_label_counts = Counter(train_labels)
        
        logger.info("📊 训练数据分布:")
        class_names = ['阴性', 'EGFR19', 'EGFR21', 'EGFR19+TP53', 'EGFR21+TP53']
        total_train = len(train_labels)
        
        for class_id in sorted(train_label_counts.keys()):
            count = train_label_counts[class_id]
            percentage = count / total_train * 100
            logger.info(f"   {class_names[class_id]}: {count:,} 样本 ({percentage:.1f}%)")
        
        # 计算类别权重 (inverse frequency)
        class_weights = {}
        for class_id, count in train_label_counts.items():
            class_weights[class_id] = total_train / (len(train_label_counts) * count)
        
        # 为每个样本分配权重
        sample_weights = [class_weights[label] for label in train_labels]
        
        # 创建WeightedRandomSampler
        balanced_sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(train_labels),  # 保持原数据集大小
            replacement=True
        )
        
        logger.info("🎯 使用PyTorch原生WeightedRandomSampler")
        logger.info(f"⚖️ 采样配置:")
        logger.info(f"   训练样本数: {len(train_labels)}")
        logger.info(f"   采样数量: {len(balanced_sampler)}")
        logger.info(f"   类别权重: {class_weights}")
        
        # 计算原始不平衡比率
        max_count = max(train_label_counts.values())
        min_count = min(train_label_counts.values())
        imbalance_ratio = max_count / min_count
        logger.info(f"   原始不平衡比率: {imbalance_ratio:.2f}:1")
        logger.info(f"   预期采样后显著改善平衡")
        
        # 创建数据加载器（支持分布式训练）
        if dist.is_initialized():
            # 分布式训练：使用DistributedSampler
            train_sampler = DistributedSampler(train_dataset, shuffle=True, drop_last=True)
            val_sampler = DistributedSampler(val_dataset, shuffle=False, drop_last=False)
            logger.info("🔄 使用分布式采样器")
            
            train_loader = DataLoader(
                train_dataset,
                batch_size=config.TRAIN_CONFIG['batch_size'],
                sampler=train_sampler,
                num_workers=4,  # 分布式训练可以使用多进程
                pin_memory=True,
                persistent_workers=True,
                collate_fn=custom_collate_fn  # 自定义collate处理字典字段
            )
            
            val_loader = DataLoader(
                val_dataset,
                batch_size=config.TRAIN_CONFIG['batch_size'],
                sampler=val_sampler,
                num_workers=4,
                pin_memory=True,
                persistent_workers=True,
                collate_fn=custom_collate_fn  # 自定义collate处理字典字段
            )
        else:
            joint_kind = (getattr(config, "CLASSIFIER_CONFIG", {}) or {}).get("joint_leaf")
            if joint_kind:
                logger.info("joint_leaf: 关闭 WeightedRandomSampler，按原始患者/切片分布训练")
                train_loader = DataLoader(
                    train_dataset,
                    batch_size=config.TRAIN_CONFIG["batch_size"],
                    shuffle=True,
                    num_workers=0,
                    pin_memory=False,
                    collate_fn=custom_collate_fn,
                )
            else:
                # 单GPU训练：使用平衡采样器
                train_loader = DataLoader(
                    train_dataset,
                    batch_size=config.TRAIN_CONFIG['batch_size'],
                    sampler=balanced_sampler,  # 使用平衡采样器，不能同时使用shuffle
                    num_workers=0,  # 禁用多进程，避免文件访问问题
                    pin_memory=False,  # 禁用pin_memory，避免共享内存问题
                    collate_fn=custom_collate_fn  # 自定义collate处理字典字段
                )
            
            val_loader = DataLoader(
                val_dataset,
                batch_size=config.TRAIN_CONFIG['batch_size'],
                shuffle=False,
                num_workers=0,  # 禁用多进程，避免文件访问问题
                pin_memory=False,  # 禁用pin_memory，避免共享内存问题
                collate_fn=custom_collate_fn  # 自定义collate处理字典字段
            )
        
        logger.info(f"数据加载完成: 训练集 {len(train_dataset)} 样本, 验证集 {len(val_dataset)} 样本")
        
        return train_loader, val_loader, rag_retriever
    
    except Exception as e:
        logger.error(f"加载数据失败: {e}")
        raise

def train_stage(stage, model, train_loader, val_loader, device, config, args, rag_retriever=None, resume_path=None):
    """
    执行指定阶段的训练
    
    Args:
        stage: 训练阶段 (sft, gpo, grpo, final)
        model: 模型
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        device: 设备
        config: 配置
        args: 命令行参数对象
        rag_retriever: 知识图谱检索器
        resume_path: 恢复训练的检查点路径
    
    Returns:
        训练好的模型
    """
    # 创建优化器
    optimizer = setup_optimizer(model, config, dino_lr_scale=args.dino_lr_scale)
    
    # 创建训练监控器
    save_dir = config.MODEL_SAVE_DIR / stage
    save_dir.mkdir(parents=True, exist_ok=True)
    monitor = TrainingMonitor(model, log_dir=str(config.LOG_DIR / stage), config=vars(config))
    
    # 创建类别权重
    class_weights = None
    if hasattr(config, 'TRAIN_CONFIG') and config.TRAIN_CONFIG.get('use_class_weights', False):
        weights_list = config.TRAIN_CONFIG.get('class_weights', [1.0, 1.0, 1.0, 1.0, 1.0])
        class_weights = torch.tensor(weights_list, dtype=torch.float32)
        logger.info(f"🎯 使用类别权重解决不平衡问题: {weights_list}")
    
    # 创建Trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        config=config,
        monitor=monitor,
        rag_retriever=rag_retriever,
        save_dir=str(save_dir),
        class_weights=class_weights
    )
    
    # 如果需要恢复训练
    if resume_path:
        # 对GRPO/Final：常见用法是“跨阶段加载上一阶段最佳权重”
        # 此时优化器参数组通常不同，强行加载optimizer_state会报:
        #   loaded state dict has a different number of parameter groups
        # 因此跨阶段默认采用“非严格、尽量加载权重、跳过优化器/训练状态”的策略。
        try:
            resume_path_abs = os.path.abspath(str(resume_path))
            stage_save_dir_abs = os.path.abspath(str(save_dir))
            is_same_stage_resume = resume_path_abs.startswith(stage_save_dir_abs + os.sep)

            if stage in {"grpo", "final"} and not is_same_stage_resume:
                logger.info("📌 跨阶段加载：仅恢复权重（non-strict），跳过优化器与训练状态")
                trainer.load_checkpoint(
                    resume_path,
                    strict=False,
                    load_optimizer=False,
                    strict_optimizer=False,
                    restore_training_state=False,
                )
            else:
                # 同阶段恢复：保持原有行为（尽量完整恢复训练态）
                trainer.load_checkpoint(resume_path)
        except Exception as e:
            logger.warning(f"⚠️ resume加载策略选择失败，回退到默认加载方式: {e}")
            trainer.load_checkpoint(resume_path)
    
    # 根据训练阶段加载前一阶段的最佳模型
    if stage == "grpo" and not resume_path:
        # 检查是否跳过SFT模型加载
        skip_sft = hasattr(config, 'skip_sft_loading') and config.skip_sft_loading
        
        if skip_sft:
            logger.info("⚠️ 跳过SFT模型加载，直接使用预训练模型开始GRPO训练")
        else:
            # GRPO阶段: 加载SFT的最佳模型
            sft_model_path = find_best_model_path("sft")
            if sft_model_path:
                logger.info(f"🔄 GRPO阶段加载SFT最佳模型: {sft_model_path}")
                try:
                    model = load_checkpoint(model, sft_model_path, device)
                    logger.info("✅ SFT模型加载成功")
                except Exception as e:
                    logger.error(f"❌ SFT模型加载失败: {e}")
                    logger.warning("🔄 由于SFT模型不兼容，将使用预训练模型继续GRPO训练")
                    logger.info("💡 提示: 可使用 --skip_sft_loading 参数跳过SFT模型加载")
            else:
                logger.warning("⚠️ 未找到SFT最佳模型，使用预训练模型继续")
    elif stage == "final" and not resume_path:
        # Final阶段: 加载GRPO的最佳模型
        grpo_model_path = find_best_model_path("grpo")
        if grpo_model_path:
            logger.info(f"🔄 Final阶段加载GRPO最佳模型: {grpo_model_path}")
            model = load_checkpoint(model, grpo_model_path, device)
        else:
            logger.warning("⚠️ 未找到GRPO最佳模型，尝试加载SFT模型")
            sft_model_path = find_best_model_path("sft")
            if sft_model_path:
                logger.info(f"🔄 Final阶段加载SFT最佳模型: {sft_model_path}")
                model = load_checkpoint(model, sft_model_path, device)
    
    # 根据阶段执行不同的训练
    logger.info(f"开始执行 {stage} 阶段训练...")
    
    if stage == "sft":
        # SFT阶段: 可训练LoRA参数和图像编码器，支持DINO解冻
        config.MODEL_CONFIG['qwen']['trainable'] = True
        
        # 在SFT阶段应用DINO解冻策略
        if args.unfreeze_dino_layers > 0:
            logger.info(f"🔓 SFT阶段启用DINO v3解冻: 最后{args.unfreeze_dino_layers}层")
        
        model = trainer.train_sft()
    elif stage == "gpo":
        # GPO阶段: 使用生成式偏好优化，支持DINO解冻
        config.MODEL_CONFIG['qwen']['trainable'] = True
        
        # 在GPO阶段应用DINO解冻策略
        if args.unfreeze_dino_layers > 0:
            logger.info(f"🔓 GPO阶段启用DINO v3解冻: 最后{args.unfreeze_dino_layers}层")
        
        model = trainer.train_gpo()
    elif stage == "grpo":
        # GRPO阶段: 使用优化的GRPO训练方法（基于成功的train_unified.py逻辑）
        config.MODEL_CONFIG['qwen']['trainable'] = True
        logger.info("🧬 开始GRPO训练...")
        
        # 在GRPO阶段应用DINO解冻策略
        if args.unfreeze_dino_layers > 0:
            logger.info(f"🔓 GRPO阶段启用DINO v3解冻: 最后{args.unfreeze_dino_layers}层")
        
        # 导入优化模块
        from grpo_memory_optimization import MemoryOptimizedGRPO, get_memory_usage, optimize_grpo_config
        
        # 应用内存优化配置
        optimized_config = optimize_grpo_config(config)
        use_stepwise = hasattr(config, 'use_stepwise_grpo') and config.use_stepwise_grpo
        grpo_trainer = MemoryOptimizedGRPO(config, model, device, use_stepwise=use_stepwise)
        grpo_trainer.create_lightweight_reference_model()
        
        if use_stepwise:
            logger.info("🧬 启用GSM8K风格的分步分类GRPO训练")
        else:
            logger.info("📊 使用传统的层次化GRPO训练")
        
        # 显示初始内存状态
        allocated, reserved = get_memory_usage()
        logger.info(f"💾 初始GPU内存: {allocated:.2f}GB / {reserved:.2f}GB")
        
        # 开始训练循环
        logger.info("🚀 开始GRPO训练循环...")
        
        for epoch in range(config.TRAIN_CONFIG['num_epochs']):
            # 设置分布式采样器的epoch（确保每个epoch的数据顺序不同）
            if hasattr(train_loader.sampler, 'set_epoch'):
                train_loader.sampler.set_epoch(epoch)
            logger.info(f"📖 开始第 {epoch+1}/{config.TRAIN_CONFIG['num_epochs']} 轮训练")
            
            # 设置模型为训练模式
            model.train()
            
            epoch_loss = 0.0
            epoch_metrics = {}
            num_batches = 0
            
            start_time = time.time()
            
            # 遍历训练数据
            for batch_idx, batch in enumerate(train_loader):
                batch_start_time = time.time()
                
                try:
                    # 准备批次数据
                    batch_data = trainer._prepare_batch_data(batch)
                    
                    # 使用内存优化的GRPO训练步骤
                    # 确保使用正确的优化器（使用命令行指定的学习率）
                    step_loss, step_metrics = grpo_trainer.train_step(
                        batch_data, optimizer, None
                    )
                    
                    epoch_loss += step_loss
                    
                    # 累积指标
                    for key, value in step_metrics.items():
                        if key not in epoch_metrics:
                            epoch_metrics[key] = 0.0
                        epoch_metrics[key] += value
                    
                    num_batches += 1
                    
                    # 计算进度和ETA
                    batch_time = time.time() - batch_start_time
                    progress = (batch_idx + 1) / len(train_loader) * 100
                    
                    if batch_idx == 0:
                        eta_total = batch_time * len(train_loader) * config.TRAIN_CONFIG['num_epochs']
                        eta_hours = int(eta_total // 3600)
                        eta_mins = int((eta_total % 3600) // 60)
                        eta_str = f"{eta_hours:02d}:{eta_mins:02d}"
                    else:
                        elapsed = time.time() - start_time
                        eta_remaining = (elapsed / (batch_idx + 1)) * (len(train_loader) - batch_idx - 1)
                        eta_mins = int(eta_remaining // 60)
                        eta_secs = int(eta_remaining % 60)
                        eta_str = f"{eta_mins:02d}:{eta_secs:02d}"
                    
                    # 定期显示进度
                    if batch_idx % 5 == 0 or batch_idx < 10:
                        allocated, reserved = get_memory_usage()
                        logger.info(f"🔄 Batch {batch_idx+1}/{len(train_loader)} ({progress:.1f}%) | Loss: {step_loss:.4f} | Time: {batch_time:.2f}s | GPU: {allocated:.1f}GB | ETA: {eta_str}")
                        
                        # 显示分步损失详情（如果启用分步GRPO）
                        if use_stepwise:
                            step_losses = {k: v for k, v in step_metrics.items() if 'step' in k and 'loss' in k}
                            if step_losses:
                                loss_str = ", ".join([f"{k}={v:.4f}" for k, v in step_losses.items()])
                                logger.info(f"🧬 分步损失: {loss_str}")
                    
                    # 强制内存清理
                    if batch_idx % 20 == 0:
                        torch.cuda.empty_cache()
                        logger.info("🧹 GPU内存清理完成")
                        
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
                    
                logger.info(f"✅ Epoch {epoch+1} GRPO训练完成:")
                logger.info(f"   平均损失: {avg_loss:.4f}")
                
                # 显示指标摘要
                if use_stepwise:
                    step_metrics_summary = {k: v for k, v in epoch_metrics.items() if 'step' in k}
                    if step_metrics_summary:
                        logger.info(f"   分步指标: {step_metrics_summary}")
            
            # 验证阶段
            logger.info(f"🔍 开始验证 Epoch {epoch+1}...")
            val_loss, val_metrics = trainer.evaluate_hierarchical(epoch)
            
            # 🔧 新增: 使用GRPO训练器的保存功能
            saved = grpo_trainer.save_best_model(epoch, val_loss, val_metrics)
            if saved:
                logger.info(f"💾 GRPO训练器已保存最佳模型: Epoch {epoch+1}, Val Loss: {val_loss:.4f}")
            
            # 保持原有的trainer保存逻辑作为备份
            if not hasattr(trainer, 'best_val_loss') or val_loss < trainer.best_val_loss:
                trainer.best_val_loss = val_loss
                trainer.best_epoch = epoch
                
                # 保存检查点到trainer目录（作为备份）
                try:
                    trainer.save_checkpoint(epoch, val_loss, val_metrics, name="trainer_backup.pth")
                    logger.info(f"💾 Trainer备份已保存: Epoch {epoch+1}")
                except Exception as e:
                    logger.warning(f"⚠️ Trainer备份保存失败: {e}")
            
            # 内存清理
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                gc.collect()
            
            # 显示最终内存状态
            allocated, reserved = get_memory_usage()
            logger.info(f"💾 Epoch {epoch+1} 结束时GPU内存: {allocated:.2f}GB / {reserved:.2f}GB")
            
            # 监控记录
            if monitor:
                monitor.log_metrics({
                    'epoch': epoch + 1,
                    'train_loss': avg_loss,
                    'val_loss': val_loss,
                    **epoch_metrics,
                    **val_metrics
                }, step=epoch + 1)
        
        # 🔧 新增: 保存GRPO最终模型和显示统计信息
        grpo_info = grpo_trainer.get_best_model_info()
        logger.info(f"🎊 GRPO训练完成!")
        logger.info(f"📊 GRPO最佳验证损失: {grpo_info['best_val_loss']:.4f} (轮次 {grpo_info['best_epoch']+1})")
        logger.info(f"📊 Trainer最佳验证损失: {trainer.best_val_loss:.4f} (轮次 {trainer.best_epoch+1})")
        
        # 强制保存最终模型（覆盖保存）
        final_saved = grpo_trainer.save_best_model(
            epoch=grpo_info['best_epoch'], 
            val_loss=grpo_info['best_val_loss'], 
            force_save=True
        )
        if final_saved:
            logger.info("💾 GRPO最终模型已强制保存")
        
        model = trainer.model
    elif stage == "final":
        # Final阶段: 锁定大语言模型，开放DINO v3和分类头训练
        config.MODEL_CONFIG['qwen']['trainable'] = False
        logger.info("🔒 Final阶段: 大语言模型已锁定，不参与训练")
        
        # Final阶段支持DINO解冻，开放视觉编码器训练
        if args.unfreeze_dino_layers > 0:
            logger.info(f"🔓 Final阶段启用DINO v3解冻: 最后{args.unfreeze_dino_layers}层")
            logger.info("✅ Final阶段: DINO v3部分解冻，支持视觉特征微调")
        else:
            logger.info("🔒 Final阶段: DINO v3完全冻结")
        
        model = trainer.train_final()
    
    # 关闭监控器
    monitor.close()
    
    return model

def main():
    """主函数"""
    # 解析命令行参数
    args = parse_args()
    
    # 初始化分布式训练环境
    rank, world_size, local_rank = setup_distributed()
    
    # 只在主进程中显示详细日志
    if rank == 0:
        logger.info(f"🚀 启动训练: 使用 {world_size} 个GPU")
    
    # 设置随机种子
    set_seed(args.seed)
    
    # 更新配置
    config_obj = update_config(args)
    
    # 为分布式训练调整batch size
    if world_size > 1:
        # 保持全局batch size不变，每个GPU处理batch_size/world_size的数据
        config_obj.TRAIN_CONFIG['batch_size'] = args.batch_size // world_size
        config_obj.BATCH_SIZE = args.batch_size // world_size
        if rank == 0:
            logger.info(f"🔄 分布式训练: 调整每GPU batch size为 {config_obj.TRAIN_CONFIG['batch_size']}")
            logger.info(f"   全局有效batch size: {args.batch_size}")
    
    # 确保目录存在
    for d in [config_obj.MODEL_SAVE_DIR, config_obj.LOG_DIR, config_obj.TENSORBOARD_DIR]:
        d.mkdir(parents=True, exist_ok=True)
    
    # 选择设备 - 支持分布式训练
    if torch.cuda.is_available() and world_size > 1:
        device = torch.device(f'cuda:{local_rank}')
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    
    if rank == 0:
        logger.info(f"使用设备: {device} (world_size={world_size})")
    
    # 预热CUDA以避免NVML初始化问题
    if device.type == 'cuda':
        try:
            # 创建一个小的测试张量来预热CUDA
            test_tensor = torch.randn(1, 1, device=device)
            del test_tensor
            torch.cuda.empty_cache()
            logger.info("✅ CUDA预热成功")
        except Exception as e:
            logger.warning(f"⚠️ CUDA预热失败: {e}")
            logger.info("🔄 尝试重置CUDA环境...")
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                logger.info("✅ CUDA环境重置成功")
            except Exception as reset_e:
                logger.error(f"❌ CUDA环境重置失败: {reset_e}")
                logger.info("🔄 降级到CPU模式")
                device = torch.device('cpu')
    
    try:
        # 加载数据
        train_loader, val_loader, rag_retriever = load_data(config_obj)
        
        # 初始化模型
        logger.info("初始化模型...")
        model = setup_model(config_obj, unfreeze_dino_layers=args.unfreeze_dino_layers)
        joint_kind = (getattr(config_obj, "CLASSIFIER_CONFIG", {}) or {}).get("joint_leaf")
        if joint_kind in {"b0", "h1"}:
            from mujic.adapter import attach_joint_leaf_classifier

            attach_joint_leaf_classifier(model, str(joint_kind))
            joint_cfg = getattr(config_obj, "CLASSIFIER_CONFIG", {}) or {}
            if joint_cfg.get("phase2_freeze_fusion_backbone"):
                for name, param in model.named_parameters():
                    bare = name.replace("module.", "")
                    param.requires_grad = (
                        "classifier.leaf_head" in bare
                        or "classifier.feature_extractor" in bare
                    )
                if rank == 0:
                    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
                    n_freeze = sum(p.numel() for p in model.parameters() if not p.requires_grad)
                    logger.info(
                        "PHASE2 freeze: only leaf_head+feature_extractor trainable "
                        "n_train=%s n_freeze=%s",
                        n_train,
                        n_freeze,
                    )
            else:
                for param in model.classifier.parameters():
                    param.requires_grad = True
            if rank == 0:
                logger.info(
                    "顺序: 构建模型并加载基础权重 → 替换分类头(%s) → 设置 requires_grad；下一步 to(device) → DDP → optimizer",
                    joint_kind,
                )
        
        # 安全地将模型移动到设备
        try:
            if rank == 0:
                logger.info(f"🔄 将模型移动到设备: {device}")
            
            # 清理内存后再移动模型
            clear_gpu_memory()
            
            model = model.to(device)
            
            # 监控内存使用
            allocated, reserved = get_gpu_memory_usage()
            if rank == 0:
                logger.info(f"✅ 模型成功移动到设备")
                logger.info(f"💾 当前GPU内存使用: {allocated:.2f}GB / {reserved:.2f}GB")
                
                # 如果内存使用过高，发出警告
                if allocated > 70:  # 70GB threshold
                    logger.warning(f"⚠️ GPU内存使用过高: {allocated:.2f}GB")
                    logger.info("💡 建议减小batch_size或解冻层数")
                    
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                if rank == 0:
                    logger.error(f"❌ GPU内存不足: {e}")
                    logger.info("🔄 尝试清理内存后重试...")
                
                clear_gpu_memory()
                
                try:
                    model = model.to(device)
                    if rank == 0:
                        logger.info("✅ 内存清理后模型加载成功")
                except RuntimeError as e2:
                    if rank == 0:
                        logger.error(f"❌ 内存清理后仍然失败，切换到CPU: {e2}")
                    device = torch.device('cpu')
                    model = model.to(device)
            elif "NVML" in str(e):
                if rank == 0:
                    logger.error(f"❌ NVML错误: {e}")
                    logger.info("🔄 尝试使用CPU模式")
                device = torch.device('cpu')
                model = model.to(device)
                if rank == 0:
                    logger.info("✅ 已切换到CPU模式")
            else:
                raise
        
        # 如果有进程降级到CPU而仍尝试多卡训练，直接退出避免DDP卡死
        if dist.is_initialized() and device.type == 'cpu':
            if rank == 0:
                logger.error("❌ 有进程降级到CPU，无法继续多卡DDP，建议减小显存占用后重试")
            cleanup_distributed()
            return

        # 分布式训练：用DDP包装模型
        if dist.is_initialized():
            # 🧹 DDP前清理显存
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            
            # 打印每个进程的状态
            logger.info(f"🔄 [Rank {rank}] 准备DDP包装，设备: {device}, local_rank: {local_rank}")
            
            # 同步所有进程
            dist.barrier()
            
            if rank == 0:
                free_mem = torch.cuda.get_device_properties(local_rank).total_memory - torch.cuda.memory_allocated(local_rank)
                logger.info(f"💾 DDP前可用显存: {free_mem / 1024**3:.2f}GB")
                logger.info("🔄 所有进程已同步，开始DDP包装...")
            
            # 再次同步确保rank 0的日志先输出
            dist.barrier()
            
            # 使用 find_unused_parameters=True 支持动态分支（如病理分支可能被禁用）
            # broadcast_buffers=False 减少内存开销
            # gradient_as_bucket_view=True 优化梯度内存
            try:
                model = DDP(
                    model, 
                    device_ids=[local_rank], 
                    output_device=local_rank, 
                    find_unused_parameters=True,
                    broadcast_buffers=False,
                    gradient_as_bucket_view=True
                )
                logger.info(f"✅ [Rank {rank}] DDP包装完成")
            except Exception as e:
                logger.error(f"❌ [Rank {rank}] DDP包装失败: {e}")
                raise
            
            dist.barrier()  # 确保所有进程DDP包装完成
            if rank == 0:
                logger.info("✅ 所有进程DDP包装完成")
        
        logger.info("模型初始化完成")
        
        # 如果运行所有阶段
        if args.stage == "all":
            # 顺序执行所有训练阶段
            logger.info("执行全部训练阶段 (SFT -> GRPO -> Final)")
            
            # 第一阶段: SFT
            logger.info("开始第一阶段: SFT训练...")
            sft_model = train_stage("sft", model, train_loader, val_loader, device, config_obj, args, rag_retriever, args.resume)
            
            # 第二阶段: GRPO (使用SFT模型作为起点)
            logger.info("开始第二阶段: GRPO训练...")
            resume_path = str(config_obj.MODEL_SAVE_DIR / "sft" / "best_model.pth")
            grpo_model = train_stage("grpo", sft_model, train_loader, val_loader, device, config_obj, args, rag_retriever, resume_path)
            
            # 第三阶段: Final (仅训练图像部分)
            logger.info("开始第三阶段: Final训练...")
            resume_path = str(config_obj.MODEL_SAVE_DIR / "grpo" / "best_model.pth")
            final_model = train_stage("final", grpo_model, train_loader, val_loader, device, config_obj, args, rag_retriever, resume_path)
            
            logger.info("所有训练阶段完成!")
            model = final_model
        else:
            # 执行单个阶段
            model = train_stage(args.stage, model, train_loader, val_loader, device, config_obj, args, rag_retriever, args.resume)
            logger.info(f"{args.stage}阶段训练完成!")
        
        # 保存最终模型（只在主进程中保存）
        if rank == 0:
            final_save_path = config_obj.MODEL_SAVE_DIR / args.stage / "final_model.pth"
            final_save_path.parent.mkdir(parents=True, exist_ok=True)  # 确保父目录存在
            raw = model.module if isinstance(model, DDP) else model
            phase2_lr = os.environ.get("HIKNOW_PHASE2_INTERNAL_LR", "").strip() == "1"
            if phase2_lr:
                # Avoid ~28GB truncated zip: persist trainable tensors only.
                trainable_state_dict = {
                    n: p.detach().cpu().clone()
                    for n, p in raw.named_parameters()
                    if p.requires_grad
                }
                payload = {
                    "trainable_state_dict": trainable_state_dict,
                    "trainable_only": True,
                    "n_trainable_params": int(sum(t.numel() for t in trainable_state_dict.values())),
                }
                tmp = f"{final_save_path}.tmp.{os.getpid()}"
                torch.save(payload, tmp)
                os.replace(tmp, final_save_path)
            else:
                torch.save(raw.state_dict(), final_save_path)
            logger.info(f"最终模型已保存到: {final_save_path}")
        
        # 等待所有进程完成
        if dist.is_initialized():
            dist.barrier()
        
    except Exception as e:
        if rank == 0:
            logger.error(f"训练过程出错: {e}")
        raise
    finally:
        # 清理分布式环境
        cleanup_distributed()

if __name__ == "__main__":
    start_time = time.time()
    try:
        main()
        total_time = time.time() - start_time
        logger.info(f"训练完成! 总耗时: {total_time/60:.2f}分钟")
    except KeyboardInterrupt:
        logger.info("训练被用户中断")
    except Exception as e:
        logger.error(f"运行出错: {e}")
        raise 