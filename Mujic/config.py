# flake8: noqa
# mypy: ignore-errors
# config.py
import torch
import os
from pathlib import Path
from typing import Tuple, Dict, Any, List, Union
import yaml
from torch.utils.data import DataLoader

class Config:
    # 配置文件路径
    CONFIG_FILE: Path = Path("configs/config.yaml")
    
    # 设备设置
    DEVICE: torch.device = None  # 将在__init__中初始化
    
    # 各种配置项，将从yaml文件加载
    DATA_DIR: Path = None
    CSV_FILE: Path = None
    IMAGE_DIR: Path = None
    MASK_DIR: Path = None
    OVERLAY_DIR: Path = None
    
    # 分类相关
    NUM_CLASSES: int = 5
    CLASS_NAMES: List[str] = None
    
    MODEL_PATH: str = None
    GRAPH_RAG_MODEL_PATH: Path = None
    
    BATCH_SIZE: int = None
    NUM_EPOCHS: int = None
    LEARNING_RATE: float = None
    WEIGHT_DECAY: float = None
    PATIENCE: int = None
    MAX_GRAD_NORM: float = None
    
    MODEL_SAVE_DIR: Path = None
    LOG_DIR: Path = None
    TENSORBOARD_DIR: Path = None
    
    IMAGE_SIZE: Tuple[int, int] = None
    
    NEO4J_URI: str = None
    NEO4J_CREDENTIALS: Dict[str, str] = None
    
    LIGHTRAG_CONFIG: Dict[str, Any] = None
    MODEL_CONFIG: Dict[str, Any] = None
    DATALOADER_CONFIG: Dict[str, Any] = None
    OPTIMIZER_CONFIG: Dict[str, Any] = None
    TRAIN_CONFIG: Dict[str, Any] = None  # 这里保持为TRAIN_CONFIG，维持兼容性
    ABLATION_CONFIG: Dict[str, Any] = None  # 🧪 消融/实验开关（Chapter 7 runbook）
    
    # 新增配置
    FUSION_CONFIG: Dict[str, Any] = None
    CLASSIFIER_CONFIG: Dict[str, Any] = None
    LOSS_CONFIG: Dict[str, Any] = None
    QWEN_MODEL_NAME: str = None
    
    def __init__(self):
        # 加载YAML配置
        self._load_config()
        
        # 设置设备
        device_name = self.yaml_config.get('device', 'cuda')
        self.DEVICE = torch.device(device_name if torch.cuda.is_available() else 'cpu')
        
        # 创建所有必要目录
        directories = [
            self.MODEL_SAVE_DIR,
            self.LOG_DIR,
            self.TENSORBOARD_DIR,
            self.IMAGE_DIR,
            self.MASK_DIR,
            Path(self.LIGHTRAG_CONFIG['working_dir'])
        ]
        for d in directories:
            d.mkdir(parents=True, exist_ok=True)
        
        # 加载知识图谱查询模板
        try:
            with open("config/knowledge_queries.yaml") as f:
                self.kg_queries = yaml.safe_load(f)
        except Exception as e:
            print(f"Warning: Could not load knowledge queries: {e}")
            self.kg_queries = {}
    
    def _load_config(self):
        """从YAML文件加载配置"""
        if not os.path.exists(self.CONFIG_FILE):
            raise FileNotFoundError(f"配置文件 {self.CONFIG_FILE} 不存在!")
            
        with open(self.CONFIG_FILE, 'r', encoding='utf-8') as f:
            self.yaml_config = yaml.safe_load(f)
        
        # 从配置文件加载各项配置
        # 数据路径
        data_config = self.yaml_config.get('data', {})
        self.DATA_DIR = Path(data_config.get('data_dir', './data'))
        self.CSV_FILE = Path(data_config.get('csv_file', './data/wide_table_data.csv'))
        self.IMAGE_DIR = Path(data_config.get('image_dir', './data/images'))
        self.MASK_DIR = Path(data_config.get('mask_dir', './data/masks'))
        self.OVERLAY_DIR = Path(data_config.get('overlay_dir', './data/overlays'))  # 带病灶标注的overlay图像
        self.NUM_CLASSES = data_config.get('num_classes', 5)
        self.CLASS_NAMES = data_config.get('class_names', ["阴性", "EGFR19", "EGFR21", "EGFR19+TP53", "EGFR21+TP53"])
        
        # 模型路径
        model_config = self.yaml_config.get('model', {})
        self.MODEL_PATH = model_config.get('model_path', '/home/a4201/checkpoints/Qwen2.5-14B-Instruct')
        self.GRAPH_RAG_MODEL_PATH = Path(model_config.get('graph_rag_model_path', './models/graph_rag_model.bin'))
        
        # 输出路径
        output_config = self.yaml_config.get('output', {})
        self.MODEL_SAVE_DIR = Path(output_config.get('model_save_dir', './models'))
        self.LOG_DIR = Path(output_config.get('log_dir', './logs'))
        self.TENSORBOARD_DIR = Path(output_config.get('tensorboard_dir', './logs/tensorboard'))
        
        # 图像处理
        image_config = self.yaml_config.get('image', {})
        self.IMAGE_SIZE = tuple(image_config.get('size', [512, 512]))
        
        # 知识图谱配置
        kg_config = self.yaml_config.get('knowledge_graph', {})
        self.NEO4J_URI = kg_config.get('neo4j_uri', 'bolt://localhost:7687')
        self.NEO4J_CREDENTIALS = kg_config.get('neo4j_credentials', {"user": "neo4j", "password": "password"})
        
        # LightRAG配置
        lightrag_config = self.yaml_config.get('lightrag', {})
        self.LIGHTRAG_CONFIG = {
            'working_dir': str(Path(lightrag_config.get('working_dir', str(self.DATA_DIR / "lightrag_dataset")))),
            'ollama_host': lightrag_config.get('ollama_host', 'http://localhost:11434'),
            'llm_model_name': lightrag_config.get('llm_model_name', 'gemma3:4b'),
            'embed_model_name': lightrag_config.get('embed_model_name', 'nomic-embed-text'),
            'num_ctx': lightrag_config.get('num_ctx', 8192),
            'max_token_size': lightrag_config.get('max_token_size', 8192),
            'entity_types': lightrag_config.get('entity_types', ["gene", "mutation", "drug", "biomarker", "cancer", "symptom", "treatment"])
        }
        
        # 模型配置
        model_details = self.yaml_config.get('model', {})
        self.MODEL_CONFIG = {
            'qwen': model_details.get('qwen', {
                'model_name': self.MODEL_PATH,
                'max_length': 2048,
                'trainable': True,
                'train_mode': 'sft',
                'lora_config': {
                    'r': 8,
                    'alpha': 16,
                    'target_modules': ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
                    'dropout': 0.1,
                    'bias': 'none',
                    'task_type': 'CAUSAL_LM'
                },
                'contrastive_weight': 0.1,
                'max_grad_norm': 1.0,
                'learning_rate': 1e-4,
                'use_8bit': False,
                'use_4bit': False,
                'use_nested_quant': False,
                'medical_domain_prompts': [
                    "分析以下肺癌病例的EGFR突变可能性:",
                    "基于CT影像和临床特征，预测EGFR突变状态:",
                    "针对非小细胞肺癌患者的基因突变预测:"
                ]
            }),
            'rag': model_details.get('rag', {
                'model_name': self.MODEL_PATH,
                'max_length': 512,
                'trainable': False,
                'use_lightrag': True,
                'embedding_model': 'nomic-embed-text',
                'cache_size': 200,
                'prompt_templates': [
                    "基于患者{patient_id}的病例描述，提供EGFR突变的相关医学知识:",
                    "对于{description}，分析可能的EGFR突变类型和临床意义:"
                ]
            }),
            'fusion': model_details.get('fusion', {
                'image_dim': 1024,
                'text_dim': 4096,
                'knowledge_dim': 512,
                'fused_dim': 2048,
                'dropout': 0.1
            }),
            'training': model_details.get('training', {
                'gradient_accumulation_steps': 4,
                'mixed_precision': True,
                'gradient_checkpointing': True
            }),
            'grpo': model_details.get('grpo', {
                'beta': 0.2,
                'num_generations': 3,
                'reference_model': 'sft',
                'reward_scaling': 1.0,
                'advantage_type': 'normalized',
                'reward_metrics': {
                    'accuracy': 1.0,
                    'confidence': 0.5
                }
            }),
            # 🆕 病理图像编码器配置 (ConvNeXt_v2)
            'pathology': model_details.get('pathology', {
                'enabled': False,
                'checkpoint_path': 'checkpoints/ConvNeXt.pth',
                'model_type': 'convnextv2_large',
                'num_classes': 5,
                'feature_dim': 1536,
                'input_size': 384,
                'use_head_dropout': True,
                'head_dropout_rate': 0.4,
                'freeze': True
            })
        }
        
        # 数据加载器配置
        dataloader_config = self.yaml_config.get('dataloader', {})
        self.DATALOADER_CONFIG = {
            'batch_size': dataloader_config.get('batch_size', 8),
            'num_workers': dataloader_config.get('num_workers', 4),
            'pin_memory': dataloader_config.get('pin_memory', True),
            'shuffle': dataloader_config.get('shuffle', True),
            'drop_last': dataloader_config.get('drop_last', True)
        }
        
        # 优化器配置
        optimizer_config = self.yaml_config.get('optimizer', {})
        self.OPTIMIZER_CONFIG = {
            'learning_rate': optimizer_config.get('learning_rate', 1e-5),
            'weight_decay': optimizer_config.get('weight_decay', 1e-4),
            'max_grad_norm': optimizer_config.get('max_grad_norm', 1.0)
        }
        
        # 训练配置
        training_config = self.yaml_config.get('training', {})
        focal_cfg = training_config.get('focal_loss', {}) or {}
        self.TRAIN_CONFIG = {
            'batch_size': training_config.get('batch_size', 8),
            'num_epochs': training_config.get('num_epochs', 20),
            'learning_rate': training_config.get('learning_rate', 1e-4),
            'weight_decay': training_config.get('weight_decay', 0.01),
            'warmup_steps': training_config.get('warmup_steps', 1000),
            'max_grad_norm': training_config.get('max_grad_norm', 1.0),
            'patience': training_config.get('patience', 3),
            'gradient_accumulation_steps': training_config.get('gradient_accumulation_steps', 4),
            'use_amp': training_config.get('use_amp', True),
            'use_gradient_checkpointing': training_config.get('use_gradient_checkpointing', True),
            'fp16': training_config.get('fp16', False),
            'num_workers': training_config.get('num_workers', 4),
            'adversarial': training_config.get('adversarial', False),
            # 常用正则/校准超参（与training.py读取逻辑对齐）
            'dropout': training_config.get('dropout', 0.1),
            'label_smoothing': training_config.get('label_smoothing', 0.0),
            'temperature_schedule': training_config.get('temperature_schedule', {}) or {},
            # Focal Loss（training.py中为use_focal_loss / focal_gamma命名）
            'use_focal_loss': bool(focal_cfg.get('enabled', False)),
            'focal_gamma': float(focal_cfg.get('gamma', 1.0)),
            'focal_alpha': focal_cfg.get('alpha', None),
            # 兼容：类别权重（可能与采样器叠加产生double-weighting，应在C4消融中验证）
            'use_class_weights': bool(training_config.get('use_class_weights', False)),
            'class_weights': training_config.get('class_weights', [1.0, 1.0, 1.0, 1.0, 1.0]),
        }
        
        # 设置其他基础属性
        self.BATCH_SIZE = self.TRAIN_CONFIG['batch_size']
        self.NUM_EPOCHS = self.TRAIN_CONFIG['num_epochs']
        self.LEARNING_RATE = self.TRAIN_CONFIG['learning_rate']
        self.WEIGHT_DECAY = self.TRAIN_CONFIG['weight_decay']
        self.PATIENCE = self.TRAIN_CONFIG['patience']
        self.MAX_GRAD_NORM = self.TRAIN_CONFIG['max_grad_norm']
        
        # Qwen模型路径
        qwen_config = model_details.get('qwen', {})
        self.QWEN_MODEL_NAME = qwen_config.get('model_name', self.MODEL_PATH)
        
        # 融合层配置
        fusion_config = model_details.get('fusion', {})
        self.FUSION_CONFIG = {
            'image_dim': fusion_config.get('image_dim', 1024),
            'text_dim': fusion_config.get('text_dim', 5120),
            'clinical_dim': fusion_config.get('clinical_dim', 16),
            'knowledge_dim': fusion_config.get('knowledge_dim', 512),
            'fusion_dim': fusion_config.get('fusion_dim', 768),
            'num_heads': fusion_config.get('num_heads', 8),
            'dropout': fusion_config.get('dropout', 0.2)
        }
        
        # 分类器配置
        classifier_config = self.yaml_config.get('classifier', {})
        self.CLASSIFIER_CONFIG = {
            'hidden_dims': classifier_config.get('hidden_dims', [512, 256]),
            'dropout': classifier_config.get('dropout', 0.3),
            'use_hierarchical': classifier_config.get('use_hierarchical', True)
        }
        
        # 损失函数配置
        loss_config = self.yaml_config.get('loss', training_config)
        self.LOSS_CONFIG = {
            'focal_gamma': loss_config.get('focal_gamma', 1.0),  # 🔧 降低默认值从2.5到1.0
            'class_weights': loss_config.get('class_weights', [0.3, 0.8, 0.9, 0.7, 0.6]),
            'level_weights': loss_config.get('level_weights', [0.15, 0.35, 0.20, 0.30]),
            'label_smoothing': loss_config.get('label_smoothing', 0.1),
            # 🧪 Dissertation-style loss switches (align with Chapter 7 runbook)
            'weight_final': loss_config.get('weight_final', 0.2),
            'weight_conditional': loss_config.get('weight_conditional', 0.05),
            'weight_alignment': loss_config.get('weight_alignment', 0.02),
            'weight_confidence': loss_config.get('weight_confidence', 0.02),
            'use_dynamic_level_weights': loss_config.get('use_dynamic_level_weights', True),
            'weight_levels': loss_config.get('weight_levels', None),
            'detach_level_probs': loss_config.get('detach_level_probs', False),
        }

        # 🧪 消融/实验开关（可在训练/评估阶段统一读取）
        ablation_config = self.yaml_config.get('ablation', {}) or {}
        self.ABLATION_CONFIG = {
            'disable_text': bool(ablation_config.get('disable_text', False)),
            'disable_clinical': bool(ablation_config.get('disable_clinical', False)),
            'disable_knowledge': bool(ablation_config.get('disable_knowledge', False)),
            'disable_pathology': bool(ablation_config.get('disable_pathology', False)),
        }
        
        # 添加vision配置到LIGHTRAG_CONFIG
        self.LIGHTRAG_CONFIG['vision_enabled'] = lightrag_config.get('vision_enabled', False)
        self.LIGHTRAG_CONFIG['vision_model'] = lightrag_config.get('vision_model', 'qwen3-vl:30b')
    
    def get_model_config(self) -> Dict[str, Any]:
        """获取模型配置"""
        return self.MODEL_CONFIG
    
    def get_training_config(self) -> Dict[str, Any]:
        """获取训练配置"""
        return self.TRAIN_CONFIG
    
    def get_dataloader_config(self) -> Dict[str, Any]:
        """获取数据加载配置"""
        return self.DATALOADER_CONFIG
    
    def get_optimizer_config(self) -> Dict[str, Any]:
        """获取优化器配置"""
        return {
            'lr': self.TRAIN_CONFIG['learning_rate'],
            'weight_decay': self.TRAIN_CONFIG['weight_decay'],
            'warmup_steps': self.TRAIN_CONFIG['warmup_steps']
        }
    
    def get_lightrag_config(self) -> Dict[str, Any]:
        """获取LightRAG配置"""
        return self.LIGHTRAG_CONFIG
    
    def update_from_args(self, args):
        """根据命令行参数更新配置"""
        if hasattr(args, 'batch_size') and args.batch_size is not None:
            self.TRAIN_CONFIG['batch_size'] = args.batch_size
            self.BATCH_SIZE = args.batch_size
            self.DATALOADER_CONFIG['batch_size'] = args.batch_size
            
        if hasattr(args, 'epochs') and args.epochs is not None:
            self.TRAIN_CONFIG['num_epochs'] = args.epochs
            self.NUM_EPOCHS = args.epochs
            
        if hasattr(args, 'fp16') and args.fp16 is not None:
            self.TRAIN_CONFIG['fp16'] = args.fp16
            
        if hasattr(args, 'stage') and args.stage is not None:
            self.MODEL_CONFIG['qwen']['train_mode'] = args.stage
            
        return self

# 全局配置实例
config = Config() 