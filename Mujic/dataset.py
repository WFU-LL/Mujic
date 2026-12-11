# dataset.py
import logging
import pandas as pd
import torch
from torch.utils.data import Dataset
from pathlib import Path
from PIL import Image, ImageFile
from transformers import AutoTokenizer
from typing import Callable, Dict, Any, Tuple, Optional, List
import torch.nn.functional as F
import os
import sys
import re
from sklearn.model_selection import train_test_split # Ensure train_test_split is imported

# 添加项目根目录到Python路径
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from utils.graph import GraphRAGRetriever, get_vision_analyzer, OllamaVisionAnalyzer
from config import config


def _collate_pathology_images(values: List[torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Pad variable-length multi-slide pathology to [B, N, 3, H, W] (+ counts).

    Single-slide [3,H,W] stays [B,3,H,W] when every sample is single-slide
    (train path). Mixed / multi-slide batches always use [B,N,3,H,W].
    """
    norms: List[torch.Tensor] = []
    for v in values:
        if v.dim() == 3:
            norms.append(v.unsqueeze(0))
        elif v.dim() == 4:
            norms.append(v)
        else:
            raise ValueError(f"pathology_image rank must be 3 or 4, got {tuple(v.shape)}")
    max_n = max(int(t.shape[0]) for t in norms)
    if max_n == 1 and all(t.shape[0] == 1 for t in norms):
        return {
            "pathology_image": torch.stack([t[0] for t in norms], dim=0),
            "pathology_n_slides": torch.ones(len(norms), dtype=torch.long),
        }
    padded = []
    counts = []
    for t in norms:
        n = int(t.shape[0])
        counts.append(n)
        if n < max_n:
            pad = torch.zeros((max_n - n,) + tuple(t.shape[1:]), dtype=t.dtype)
            t = torch.cat([t, pad], dim=0)
        padded.append(t)
    return {
        "pathology_image": torch.stack(padded, dim=0),
        "pathology_n_slides": torch.tensor(counts, dtype=torch.long),
    }


def custom_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    自定义collate函数，处理包含字典、字符串和张量的混合数据
    
    Args:
        batch: 样本列表，每个样本是一个字典
        
    Returns:
        Dict: 合并后的批次数据
    """
    if not batch:
        return {}
    
    # 获取所有键
    keys = batch[0].keys()
    collated = {}
    
    for key in keys:
        values = [sample[key] for sample in batch]
        
        # 检查第一个值的类型
        first_val = values[0]

        if key == "pathology_image" and isinstance(first_val, torch.Tensor):
            collated.update(_collate_pathology_images(values))
            continue
        
        if isinstance(first_val, torch.Tensor):
            # 张量类型：使用torch.stack合并
            collated[key] = torch.stack(values, dim=0)
        elif isinstance(first_val, dict):
            # 字典类型：保持为列表，不进行collate
            collated[key] = values
        elif isinstance(first_val, (str, int, float, type(None), bool)):
            # 字符串、数值或None类型：保持为列表
            collated[key] = values
        else:
            # 其他类型：尝试转换为张量
            try:
                collated[key] = torch.tensor(values)
            except (TypeError, ValueError):
                # 无法转换时保持为列表
                collated[key] = values
    
    return collated

# 配置日志
logging.basicConfig(filename=config.LOG_DIR/'data_errors.log', level=logging.WARNING)
logger = logging.getLogger(__name__)
ImageFile.LOAD_TRUNCATED_IMAGES = True


def parse_overlay_filename(filename: str) -> Dict[str, Any]:
    """
    解析overlay文件名，提取病灶位置信息
    
    文件名格式: {patient_id}_Im{slice_num}_{total_slices}_overlay.png
    例如: 00050374_Im50_328_overlay.png
    
    参数:
        filename: overlay文件名
        
    返回:
        dict: 包含以下键的字典:
            - patient_id: 患者ID
            - slice_num: 当前层号
            - total_slices: 总层数
            - position_ratio: 位置比例 (0-1, 0=头部, 1=腹部)
            - anatomical_region: 解剖区域描述
    """
    result = {
        'patient_id': None,
        'slice_num': None,
        'total_slices': None,
        'position_ratio': None,
        'anatomical_region': '未知区域'
    }
    
    if not filename:
        return result
    
    # 尝试解析文件名
    # 格式1: {patient_id}_Im{slice_num}_{total_slices}_overlay.png
    pattern1 = r'(\d+)_Im(\d+)_(\d+)_overlay\.png'
    # 格式2: {patient_id}_Im{slice_num}_{total_slices}.jpg (CT原图)
    pattern2 = r'(\d+)_Im(\d+)_(\d+)\.(?:jpg|png)'
    
    match = re.match(pattern1, filename) or re.match(pattern2, filename)
    
    if match:
        patient_id, slice_num, total_slices = match.groups()
        result['patient_id'] = patient_id
        result['slice_num'] = int(slice_num)
        result['total_slices'] = int(total_slices)
        
        # 计算位置比例
        position_ratio = int(slice_num) / int(total_slices)
        result['position_ratio'] = position_ratio
        
        # 根据位置比例确定解剖区域
        result['anatomical_region'] = get_anatomical_region(position_ratio)
    
    return result


def get_anatomical_region(position_ratio: float) -> str:
    """
    根据CT扫描位置比例确定胸部解剖区域
    
    CT扫描通常从头到脚方向扫描：
    - 0-15%: 颈部/锁骨上区域
    - 15-35%: 肺尖/上纵隔
    - 35-55%: 肺中部/主支气管水平
    - 55-75%: 肺下部/隆突下
    - 75-90%: 肺底/膈肌水平
    - 90-100%: 膈下/上腹部
    
    参数:
        position_ratio: 0-1的位置比例
        
    返回:
        str: 解剖区域描述
    """
    if position_ratio < 0.15:
        return "颈部/锁骨上区域，靠近肺尖"
    elif position_ratio < 0.35:
        return "肺尖部/上纵隔区域，上叶可能区域"
    elif position_ratio < 0.55:
        return "肺中部/主支气管水平，中叶或舌段可能区域"
    elif position_ratio < 0.75:
        return "肺下部/隆突下区域，下叶上段可能区域"
    elif position_ratio < 0.90:
        return "肺底部/膈肌水平，下叶基底段可能区域"
    else:
        return "膈下/上腹部区域"


def generate_lesion_position_description(position_info: Dict[str, Any], case_description: str = "") -> str:
    """
    生成病灶位置的详细描述文本
    
    参数:
        position_info: parse_overlay_filename返回的位置信息
        case_description: 原始病例描述（用于提取更多信息）
        
    返回:
        str: 病灶位置描述文本
    """
    # 安全检查：使用.get()方法避免KeyError
    if not position_info or position_info.get('slice_num') is None:
        return ""
    
    description_parts = []
    
    # 基础位置信息
    slice_num = position_info['slice_num']
    total_slices = position_info['total_slices']
    position_ratio = position_info['position_ratio']
    anatomical_region = position_info['anatomical_region']
    
    description_parts.append(f"病灶位于胸部CT第{slice_num}层（共{total_slices}层）")
    description_parts.append(f"相对位置：从头侧算起{position_ratio*100:.1f}%处")
    description_parts.append(f"解剖区域：{anatomical_region}")
    
    # 尝试从病例描述中提取左/右肺信息
    if case_description:
        if '右肺' in case_description:
            description_parts.append("位于右肺")
        elif '左肺' in case_description:
            description_parts.append("位于左肺")
        
        # 提取叶段信息
        lobe_patterns = [
            ('上叶', '上叶'), ('中叶', '中叶'), ('下叶', '下叶'),
            ('尖段', '尖段'), ('后段', '后段'), ('前段', '前段'),
            ('舌段', '舌段'), ('背段', '背段'), ('基底段', '基底段')
        ]
        for pattern, desc in lobe_patterns:
            if pattern in case_description:
                description_parts.append(f"累及{desc}")
                break
    
    return "；".join(description_parts)

def process_clinical_features(row: pd.Series) -> str:
    """
    将临床特征处理为文本描述
    
    参数:
        row: 包含临床特征的数据行
        
    返回:
        str: 文本格式的临床特征描述
    """
    features = []
    
    # 添加年龄
    if 'age' in row and not pd.isna(row['age']):
        features.append(f"年龄: {row['age']}岁")
    
    # 添加BMI
    if 'bmi' in row and not pd.isna(row['bmi']):
        features.append(f"BMI: {row['bmi']}")
    
    # 添加肿瘤大小
    if 'tumor_size' in row and not pd.isna(row['tumor_size']):
        features.append(f"肿瘤大小: {row['tumor_size']}cm")
    
    # 添加性别
    if 'gender' in row and not pd.isna(row['gender']):
        gender_text = "男性" if row['gender'].lower() in ['male', 'm', '男', '男性'] else "女性"
        features.append(f"性别: {gender_text}")
    
    # 添加吸烟状态
    if 'smoking_status' in row and not pd.isna(row['smoking_status']):
        smoking_map = {
            'never': '从不吸烟', 
            'former': '曾经吸烟', 
            'current': '当前吸烟者',
            '从不': '从不吸烟',
            '曾经': '曾经吸烟',
            '当前': '当前吸烟者'
        }
        smoking_text = smoking_map.get(str(row['smoking_status']).lower(), str(row['smoking_status']))
        features.append(f"吸烟状态: {smoking_text}")
    
    # 添加家族史
    if 'family_history' in row and not pd.isna(row['family_history']):
        has_history = row['family_history'] in [1, '1', 'yes', 'y', '是', '有', True, 'true']
        history_text = "有肺癌家族史" if has_history else "无肺癌家族史"
        features.append(f"家族史: {history_text}")
    
    # 将所有特征连接成文本
    return "，".join(features)

class MultimodalCancerDataset(Dataset):
    """
    使用大宽表数据构建的多模态癌症数据集，包含CT图像、Mask图像、Overlay图像、文本描述、临床特征及知识图谱先行知识。
    🆕 支持使用qwen3-vl多模态模型分析overlay图像
    🆕 支持病理图像加载 (ConvNeXt_v2)
    """
    def __init__(
        self,
        df: pd.DataFrame,
        image_transform: Callable,
        tokenizer: AutoTokenizer,
        graph_rag_retriever: GraphRAGRetriever,
        is_train: bool = True,
        enable_vision_analysis: bool = True,  # 🆕 是否启用视觉分析
        enable_pathology: bool = True  # 🆕 是否启用病理图像
    ):
        self.df = df.reset_index(drop=True)
        self.image_transform = image_transform
        self.tokenizer = tokenizer
        self.graph_rag = graph_rag_retriever
        self.is_train = is_train
        
        # 🆕 初始化病理图像加载
        self.enable_pathology = enable_pathology
        self.pathology_dir = config.IMAGE_DIR.parent / "病理"  # dataset/dataset/病理/
        self.pathology_map = {}  # patient_id -> [pathology_image_paths]
        self.pathology_transform = None
        
        if enable_pathology:
            self._build_pathology_map()
        
        # 🆕 初始化视觉分析器
        self.enable_vision_analysis = enable_vision_analysis
        self.vision_analyzer = None
        self._vision_analysis_cache = {}  # 缓存视觉分析结果
        
        if enable_vision_analysis:
            try:
                self.vision_analyzer = get_vision_analyzer()
                if self.vision_analyzer.is_available():
                    logger.info("🔬 Ollama多模态视觉分析器已启用 (qwen3-vl)")
                else:
                    logger.warning("⚠️ Ollama视觉服务不可用，禁用视觉分析")
                    self.enable_vision_analysis = False
            except Exception as e:
                logger.warning(f"⚠️ 视觉分析器初始化失败: {e}")
                self.enable_vision_analysis = False
    
    def _build_pathology_map(self):
        """
        🆕 初始化病理图像加载所需的transform
        
        注意: 病理图像路径现在直接从CSV的 pathology_images 列读取，
        不再需要扫描文件系统，大幅提升数据加载效率。
        """
        if not self.pathology_dir.exists():
            logger.warning(f"⚠️ 病理图像目录不存在: {self.pathology_dir}")
            self.enable_pathology = False
            return
        
        # 检查CSV是否包含 pathology_images 列
        if 'pathology_images' not in self.df.columns:
            logger.warning("⚠️ CSV中缺少 pathology_images 列，将禁用病理功能")
            self.enable_pathology = False
            return
        
        # 统计有病理图像的记录数
        has_pathology_count = (self.df['pathology_images'].notna() & (self.df['pathology_images'] != '')).sum()
        logger.info(f"🔬 病理图像直接从CSV读取: {has_pathology_count}/{len(self.df)} 条记录有病理图像")
        
        # 构建病理图像的transform (ConvNeXt_v2使用384x384)
        from torchvision import transforms
        self.pathology_transform = transforms.Compose([
            transforms.Resize((384, 384)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    def _load_pathology_image(self, pathology_images_str: str) -> Tuple[torch.Tensor, bool]:
        """Load pathology for Phase-2 formal policy.

        Returns:
            - train: [3, 384, 384] one random slide (or zeros if missing)
            - eval/dev-val/test: [N, 3, 384, 384] ALL slides for encode-then-mean-pool
              (N=1 if single slide). sorted[0]-only is forbidden as formal input.
            - has_pathology=False → zeros placeholder (never torch.randn)
        """
        from mujic.pathology_policy import (
            missing_pathology_tensor,
            parse_pathology_filenames,
            select_pathology_filenames,
        )

        if not self.enable_pathology or not pathology_images_str or pd.isna(pathology_images_str):
            if self.is_train:
                return missing_pathology_tensor(), False
            return missing_pathology_tensor().unsqueeze(0), False

        pathology_list = parse_pathology_filenames(pathology_images_str)
        if not pathology_list:
            if self.is_train:
                return missing_pathology_tensor(), False
            return missing_pathology_tensor().unsqueeze(0), False

        chosen = select_pathology_filenames(
            pathology_list, is_train=self.is_train, formal_eval=True
        )
        tensors: List[torch.Tensor] = []
        for selected_filename in chosen:
            selected_path = self.pathology_dir / selected_filename
            try:
                img = Image.open(selected_path).convert("RGB")
                tensors.append(self.pathology_transform(img))
            except Exception as e:
                logger.warning(f"⚠️ 加载病理图像失败 {selected_path}: {e}")
        if not tensors:
            if self.is_train:
                return missing_pathology_tensor(), False
            return missing_pathology_tensor().unsqueeze(0), False
        if self.is_train:
            return tensors[0], True
        # Formal eval: stack all slides [N,3,H,W] — model mean-pools features.
        return torch.stack(tensors, dim=0), True

    def __len__(self) -> int:
        return len(self.df)

    def _log_corrupted_image(self, path: Path):
        """记录损坏的图像路径"""
        logging.warning(f"Corrupted image: {path}")
        with open(config.LOG_DIR/'corrupted_images.txt', 'a') as f:
            f.write(f"{path}\n")
    
    def _extract_clinical_features(self, row: pd.Series, 
                                     position_info: Dict[str, Any] = None) -> torch.Tensor:
        """
        提取并数值化临床特征 - 针对CSV实际格式进行鲁棒性增强
        
        Args:
            row: 数据行
            position_info: 病灶位置信息字典（可选）
            
        Returns:
            torch.Tensor: 数值化的临床特征向量（16维）
        """
        features = []
        case_desc = str(row.get('case_description', ''))
        
        # 1. 年龄 (归一化到0-1)
        age = row.get('age', 0.0)
        try:
            age_num = float(age)
            if age_num <= 0 or age_num > 120:
                age_num = 60.0
        except (ValueError, TypeError):
            # 尝试从描述中提取 "患者79岁"
            import re
            age_match = re.search(r'(\d{2,3})岁', case_desc)
            if age_match:
                age_num = float(age_match.group(1))
            else:
                age_num = 60.0
        features.append(age_num / 100.0)
        
        # 2. BMI / HU值 (CT值) 处理
        # CSV中'bmi'列实际上存储的是HU值 (e.g., "14Hounsfield单位（Hu）")
        # 我们将其作为 密度/HU特征 处理
        raw_val = str(row.get('bmi', ''))
        hu_value = 0.0
        import re
        
        # 尝试提取HU值
        hu_match = re.search(r'(-?\d+)\s*Hounsfield', raw_val, re.IGNORECASE)
        if not hu_match:
             hu_match = re.search(r'密度.*?(-?\d+)H', case_desc) # 从描述中找
             
        if hu_match:
            try:
                hu_val = float(hu_match.group(1))
                # HU值通常在 -1000 到 +1000 之间，归一化
                # 实性肿瘤通常 20-100，磨玻璃 -600 到 -200
                # 归一化策略: (val + 1000) / 2000 -> 0~1
                hu_value = (max(-1000, min(1000, hu_val)) + 1000) / 2000.0
            except:
                hu_value = 0.5 # 0 HU
        else:
            hu_value = 0.5 # Default 0 HU
            
        features.append(hu_value) # Slot 2 used for Density/HU
        
        # 3. 肿瘤大小 (处理 "38x17mm" 格式)
        tumor_size_str = str(row.get('tumor_size', ''))
        tumor_max_diam = 0.0
        
        # 尝试匹配 "38x17mm" 或 "3.5cm" 或 纯数字
        size_match = re.search(r'(\d+(?:\.\d+)?)[xX*](\d+(?:\.\d+)?)', tumor_size_str)
        if size_match:
            #如果是 AxB 格式，取最大值
            d1 = float(size_match.group(1))
            d2 = float(size_match.group(2))
            tumor_max_diam = max(d1, d2) / 10.0 # mm -> cm
        else:
            # 尝试匹配单数字
            try:
                val = float(re.sub(r'[^\d\.]', '', tumor_size_str))
                if 'mm' in tumor_size_str:
                    tumor_max_diam = val / 10.0
                else:
                    tumor_max_diam = val # 假设是cm
            except:
                # 从描述中找 "大小为38x17mm"
                desc_match = re.search(r'大小为(\d+)[xX*](\d+)mm', case_desc)
                if desc_match:
                    d1 = float(desc_match.group(1))
                    d2 = float(desc_match.group(2))
                    tumor_max_diam = max(d1, d2) / 10.0
                else:
                    tumor_max_diam = 3.0 # Default 3cm

        # 归一化 (0-10cm -> 0-1)
        features.append(min(10.0, tumor_max_diam) / 10.0)
        
        # 4. 性别
        gender = str(row.get('gender', 'unknown')).lower()
        if gender in ['male', 'm', '男', '男性']:
            features.extend([1.0, 0.0])
        elif gender in ['female', 'f', '女', '女性']:
            features.extend([0.0, 1.0])
        else:
            features.extend([0.0, 0.0])
        
        # 5. 吸烟状态
        smoking = str(row.get('smoking_status', 'unknown')).lower()
        if smoking in ['never', '从不', '无']:
            features.extend([1.0, 0.0, 0.0])
        elif smoking in ['former', '曾经', '戒烟']:
            features.extend([0.0, 1.0, 0.0])
        elif smoking in ['current', '当前', '吸烟']:
            features.extend([0.0, 0.0, 1.0])
        else:
            features.extend([0.0, 0.0, 0.0])
        
        # 6. CEA值提取 (新功能: 替换原本无用的家族史)
        # 家族史在CSV中全是"无"，价值极低。CEA是强特征。
        cea_val = 0.0
        cea_match = re.search(r'cea数值[：:]\s*(\d+(?:\.\d+)?)', case_desc, re.IGNORECASE)
        if cea_match:
            try:
                cea_raw = float(cea_match.group(1))
                # CEA 正常<5，肺癌可达几百。log归一化。
                # log1p(val) / 6.0 (约覆盖0-400范围)
                import math
                cea_val = min(1.0, math.log1p(cea_raw) / 6.0)
            except:
                cea_val = 0.0
        features.append(cea_val)
            
        # 7. 偏置特征
        features.append(1.0)
        
        # 8. 病灶位置特征 (保持不变)
        if position_info and position_info.get('slice_num') is not None:
            position_ratio = position_info.get('position_ratio', 0.5)
            features.append(position_ratio)
            region_encoding = [0.0, 0.0, 0.0, 0.0, 0.0]
            if position_ratio < 0.15: region_encoding[0] = 1.0
            elif position_ratio < 0.35: region_encoding[1] = 1.0
            elif position_ratio < 0.55: region_encoding[2] = 1.0
            elif position_ratio < 0.75: region_encoding[3] = 1.0
            else: region_encoding[4] = 1.0
            features.extend(region_encoding)
        else:
            features.append(0.5)
            features.extend([0.0, 0.0, 1.0, 0.0, 0.0])
        
        # 确保长度为16
        if len(features) != 16:
            # 如果长度不对（可能是上面修改导致的），补齐或截断
            if len(features) < 16:
                features.extend([0.0] * (16 - len(features)))
            else:
                features = features[:16]
                
        return torch.tensor(features, dtype=torch.float32)
    
    def _build_optimized_prompt(self, row: pd.Series, patient_id: str, 
                                  position_info: Dict[str, Any] = None,
                                  lesion_position_desc: str = "",
                                  vision_analysis: str = "") -> str:
        """
        构建优化的多模态prompt，整合临床信息、知识图谱、病灶位置信息和视觉分析结果
        
        Args:
            row: 数据行
            patient_id: 患者ID
            position_info: 病灶位置信息字典
            lesion_position_desc: 病灶位置描述文本
            vision_analysis: 🆕 qwen3-vl多模态视觉分析结果
            
        Returns:
            str: 优化的prompt文本
        """
        # 1. 获取基础信息
        case_description = row.get('case_description', '')
        
        # 2. 提取结构化临床特征
        clinical_features = self._extract_structured_clinical_info(row)
        
        # 3. RAG知识检索
        rag_knowledge = self._get_rag_knowledge(patient_id, case_description, clinical_features)
        
        # 4. 构建结构化prompt
        prompt_parts = []
        
        # 患者基本信息
        if clinical_features['basic_info']:
            prompt_parts.append(f"【患者信息】{clinical_features['basic_info']}")
        
        # 🆕 病灶位置信息（从overlay文件名解析）
        if lesion_position_desc:
            prompt_parts.append(f"【病灶位置】{lesion_position_desc}")
        elif position_info and position_info.get('slice_num'):
            # 备用：使用原始位置信息
            pos_desc = f"CT第{position_info['slice_num']}层/{position_info['total_slices']}层"
            pos_desc += f"，位于{position_info.get('anatomical_region', '胸部')}"
            prompt_parts.append(f"【病灶位置】{pos_desc}")
        
        # 🆕🔥 视觉模型分析结果（qwen3-vl多模态分析）
        if vision_analysis and vision_analysis.strip():
            prompt_parts.append(f"【影像AI分析】{vision_analysis.strip()}")
        
        # 病历描述（主要内容）
        if case_description.strip():
            prompt_parts.append(f"【病历描述】{case_description.strip()}")
        
        # 临床指标
        if clinical_features['clinical_metrics']:
            prompt_parts.append(f"【临床指标】{clinical_features['clinical_metrics']}")
        
        # 肿瘤特征
        if clinical_features['tumor_info']:
            prompt_parts.append(f"【肿瘤特征】{clinical_features['tumor_info']}")
        
        # 影像分析提示（如果没有视觉分析结果，添加提示）
        if not vision_analysis:
            prompt_parts.append("【影像分析提示】请重点关注CT图像中红色标注的病灶区域，分析病灶的位置、大小、形态和边界特征")
        
        # 相关医学知识
        if rag_knowledge.strip():
            prompt_parts.append(f"【相关知识】{rag_knowledge.strip()}")
        
        # 组合成完整prompt
        full_prompt = " ".join(prompt_parts)
        
        # 确保prompt不为空
        if not full_prompt.strip():
            full_prompt = f"患者ID: {patient_id}，待分析的医学影像数据。请分析CT图像中的病灶特征。"
        
        return full_prompt
    
    def _extract_structured_clinical_info(self, row: pd.Series) -> dict:
        """
        提取结构化的临床信息 - 修复版本，准确反映CSV内容
        
        Args:
            row: 数据行
            
        Returns:
            dict: 结构化的临床信息
        """
        info = {
            'basic_info': '',
            'clinical_metrics': '',
            'tumor_info': ''
        }
        
        case_desc = str(row.get('case_description', ''))
        
        # 基本信息
        basic_parts = []
        age = row.get('age')
        if not pd.isna(age):
            try:
                age_num = float(age)
                if age_num > 0:
                    basic_parts.append(f"年龄{int(age_num)}岁")
            except (ValueError, TypeError):
                import re
                age_match = re.search(r'(\d{2,3})岁', case_desc)
                if age_match:
                    basic_parts.append(f"年龄{age_match.group(1)}岁")
        
        gender = str(row.get('gender', '')).lower()
        if gender in ['male', 'm', '男', '男性']:
            basic_parts.append("男性")
        elif gender in ['female', 'f', '女', '女性']:
            basic_parts.append("女性")
        
        if basic_parts:
            info['basic_info'] = "，".join(basic_parts)
        
        # 临床指标 (修复: BMI实际上是CT值，且增加CEA)
        clinical_parts = []
        
        # 尝试提取密度 (HU)
        hu_val_str = str(row.get('bmi', '')) # 脏数据列
        import re
        hu_match = re.search(r'(-?\d+)\s*Hounsfield', hu_val_str, re.IGNORECASE)
        if not hu_match:
             hu_match = re.search(r'密度.*?(-?\d+)H', case_desc)
        
        if hu_match:
            clinical_parts.append(f"病灶密度{hu_match.group(1)}HU")
        
        # 尝试提取CEA
        cea_match = re.search(r'cea数值[：:]\s*(\d+(?:\.\d+)?)', case_desc, re.IGNORECASE)
        if cea_match:
            clinical_parts.append(f"CEA指标{cea_match.group(1)}")
        
        smoking = str(row.get('smoking_status', '')).lower()
        if smoking in ['never', '从不', '无']:
            clinical_parts.append("无吸烟史")
        elif smoking in ['former', '曾经', '戒烟']:
            clinical_parts.append("既往吸烟史")
        elif smoking in ['current', '当前', '吸烟']:
            clinical_parts.append("当前吸烟")
        
        if clinical_parts:
            info['clinical_metrics'] = "，".join(clinical_parts)
        
        # 肿瘤信息 (修复大小提取)
        tumor_parts = []
        tumor_size_str = str(row.get('tumor_size', ''))
        
        # 优先使用原始字符串如 "38x17mm"
        if 'x' in tumor_size_str or 'mm' in tumor_size_str:
             tumor_parts.append(f"肿瘤尺寸{tumor_size_str}")
        else:
            # 尝试提取数字
            try:
                tumor_num = float(tumor_size_str)
                if tumor_num > 0:
                    # 只有当它真的是float时才显示，避免显示"3.0cm"默认值
                    # 这里CSV如果解析失败会是0或默认值，我们尽量从描述里找
                    pass 
            except:
                pass
        
        # 如果没有解析出尺寸，尝试从描述提取
        if not tumor_parts:
             size_match = re.search(r'大小为(\d+[xX*]\d+mm)', case_desc)
             if size_match:
                 tumor_parts.append(f"肿瘤尺寸{size_match.group(1)}")
        
        if tumor_parts:
            info['tumor_info'] = "，".join(tumor_parts)
        
        return info
    
    def _get_rag_knowledge(self, patient_id: str, case_description: str, clinical_features: dict) -> str:
        """
        获取RAG知识图谱相关信息，使用优化的查询策略
        
        Args:
            patient_id: 患者ID
            case_description: 病例描述
            clinical_features: 临床特征字典
            
        Returns:
            str: RAG知识文本
        """
        # 检查是否完全禁用RAG
        if self.graph_rag is None:
            return "无知识图谱数据"
        
        # 检查是否为Mock检索器（静默模式）
        if hasattr(self.graph_rag, '__class__') and 'Mock' in self.graph_rag.__class__.__name__:
            return "无知识图谱数据"
        
        try:
            # 构建智能化的RAG查询prompt
            rag_query = self._build_rag_query(case_description, clinical_features)
            
            # 执行RAG检索
            rag_result = self.graph_rag.retrieve(patient_id, rag_query)
            
            # 清理和优化RAG结果
            if rag_result and rag_result.strip() and rag_result != "无可用的知识图谱数据":
                # 后处理RAG结果，提取关键信息
                processed_result = self._process_rag_result(rag_result)
                return processed_result
            else:
                return "无相关知识图谱信息"
                
        except Exception as e:
            # 只在非静默模式下输出警告
            if not getattr(self.graph_rag, '_silent_mode', False):
                logger.warning(f"RAG检索失败 for patient {patient_id}: {e}")
            return "知识图谱检索异常"
    
    def _build_rag_query(self, case_description: str, clinical_features: dict) -> str:
        """
        构建优化的RAG查询prompt，专门用于知识图谱检索
        
        Args:
            case_description: 病例描述
            clinical_features: 临床特征字典
            
        Returns:
            str: 优化的RAG查询文本
        """
        query_parts = []
        
        # 1. 从病例描述中提取关键医学术语
        if case_description.strip():
            # 提取关键信息：病灶位置、CT表现、转移情况等
            key_medical_terms = self._extract_medical_keywords(case_description)
            if key_medical_terms:
                query_parts.append(f"医学关键词: {', '.join(key_medical_terms)}")
        
        # 2. 添加结构化的临床特征作为查询上下文
        if clinical_features.get('basic_info'):
            query_parts.append(f"患者特征: {clinical_features['basic_info']}")
        
        if clinical_features.get('tumor_info'):
            query_parts.append(f"肿瘤信息: {clinical_features['tumor_info']}")
        
        if clinical_features.get('clinical_metrics'):
            query_parts.append(f"临床指标: {clinical_features['clinical_metrics']}")
        
        # 3. 构建专门的RAG查询prompt
        if query_parts:
            rag_query = "请根据以下临床信息提供相关的医学知识和诊断参考：" + " | ".join(query_parts)
        else:
            rag_query = "肺癌EGFR突变相关医学知识"
        
        return rag_query
    
    def _extract_medical_keywords(self, case_description: str) -> list:
        """
        从病例描述中提取关键医学术语
        
        Args:
            case_description: 病例描述
            
        Returns:
            list: 关键医学术语列表
        """
        keywords = []
        text = case_description.lower()
        
        # 解剖位置关键词
        anatomical_terms = ['右肺', '左肺', '上叶', '中叶', '下叶', '纵隔', '肺门', '胸膜']
        for term in anatomical_terms:
            if term in text:
                keywords.append(term)
        
        # CT表现关键词
        ct_terms = ['肿块', '结节', '磨玻璃', '实性', '空洞', '钙化', '强化']
        for term in ct_terms:
            if term in text:
                keywords.append(term)
        
        # 转移相关关键词
        metastasis_terms = ['脑转移', '骨转移', '肝转移', '肺转移', '淋巴结', '胸腔积液']
        for term in metastasis_terms:
            if term in text:
                keywords.append(term)
        
        # 分期关键词
        staging_terms = ['T1', 'T2', 'T3', 'T4', 'N0', 'N1', 'N2', 'N3', 'M0', 'M1', 'IA', 'IB', 'IIA', 'IIB', 'IIIA', 'IIIB', 'IV']
        for term in staging_terms:
            if term in text:
                keywords.append(term)
        
        return list(set(keywords))  # 去重
    
    def _process_rag_result(self, rag_result: str) -> str:
        """
        后处理RAG结果，提取和优化关键信息
        
        Args:
            rag_result: 原始RAG结果
            
        Returns:
            str: 处理后的RAG结果
        """
        if not rag_result or len(rag_result.strip()) == 0:
            return "无相关知识"
        
        # 限制长度，避免prompt过长
        max_length = 150  # 适当减少长度，为其他信息留空间
        if len(rag_result) > max_length:
            # 智能截断：优先保留前半部分和关键信息
            truncated = rag_result[:max_length]
            # 尝试在句号或逗号处截断
            for punct in ['。', '，', '.', ',']:
                last_punct = truncated.rfind(punct)
                if last_punct > max_length * 0.7:  # 至少保留70%的内容
                    truncated = truncated[:last_punct + 1]
                    break
            rag_result = truncated + "..."
        
        # 清理和格式化
        rag_result = rag_result.strip()
        
        # 移除可能的重复信息
        sentences = rag_result.split('。')
        unique_sentences = []
        for sentence in sentences:
            sentence = sentence.strip()
            if sentence and sentence not in unique_sentences:
                unique_sentences.append(sentence)
        
        return '。'.join(unique_sentences[:3])  # 最多保留3个句子

    def _load_image(self, path: Path) -> Image.Image:
        """
        尝试加载图像，如加载失败返回一张空白图像并记录错误。
        """
        try:
            img = Image.open(str(path)).convert("L")
            if img.mode != 'L':
                img = img.convert('L')
            if img.size != config.IMAGE_SIZE:
                img = img.resize(config.IMAGE_SIZE)
            return img
        except Exception as e:
            self._log_corrupted_image(path)
            print(f"Error loading {path}: {e}")
            return Image.new('L', config.IMAGE_SIZE)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]
        
        # 获取患者ID，确保为字符串类型
        patient_id = str(row["patient_id"])
        
        # 图像加载与数据增强 - 支持两种CSV格式
        # 格式1: ct_path/mask_path 包含完整路径
        # 格式2: ct_image/mask_image 仅包含文件名，需要与IMAGE_DIR/MASK_DIR组合
        if "ct_path" in row and pd.notna(row.get("ct_path")):
            ct_path = Path(row["ct_path"])
            mask_path = Path(row["mask_path"])
        elif "ct_image" in row and pd.notna(row.get("ct_image")):
            # 使用config中的目录配置
            ct_path = config.IMAGE_DIR / row["ct_image"]
            mask_path = config.MASK_DIR / row["mask_image"]
        else:
            raise ValueError(f"CSV缺少ct_path/ct_image列，无法加载图像: patient_id={patient_id}")
        
        ct_img = self._load_image(ct_path)
        mask_img = self._load_image(mask_path)
        
        # 🆕 加载overlay图像（带红色病灶标注）
        overlay_img = None
        overlay_filename = None
        overlay_path = None
        position_info = {}
        vision_analysis = ""  # 🆕 多模态视觉分析结果
        
        if "overlays_image" in row and pd.notna(row.get("overlays_image")):
            overlay_filename = row["overlays_image"]
            overlay_path = config.OVERLAY_DIR / overlay_filename
            
            if overlay_path.exists():
                # 加载overlay为RGB图像（保留红色标注）
                overlay_img = self._load_overlay_image(overlay_path)
                # 解析文件名获取位置信息
                position_info = parse_overlay_filename(overlay_filename)
                
                # 🆕 使用qwen3-vl多模态模型分析overlay图像
                vision_analysis = self._get_vision_analysis(str(overlay_path), position_info)
            else:
                logger.warning(f"Overlay图像不存在: {overlay_path}")
        
        if self.image_transform:
            ct_img = self.image_transform(ct_img)
            mask_img = self.image_transform(mask_img)
            if overlay_img is not None:
                overlay_img = self.image_transform(overlay_img)
        
        # 确保图像是单通道的 [1, H, W]
        if isinstance(ct_img, torch.Tensor) and ct_img.dim() == 2:
            ct_img = ct_img.unsqueeze(0)
        if isinstance(mask_img, torch.Tensor) and mask_img.dim() == 2:
            mask_img = mask_img.unsqueeze(0)
        
        # 如果没有overlay图像，创建一个占位符（与CT图像相同）
        if overlay_img is None:
            overlay_img = ct_img.clone()
        
        # 确保overlay是3通道的 [3, H, W] 或 [1, H, W]
        if isinstance(overlay_img, torch.Tensor):
            if overlay_img.dim() == 2:
                overlay_img = overlay_img.unsqueeze(0)
            # 如果是3通道，保持原样；如果是1通道，扩展为3通道
            if overlay_img.size(0) == 1:
                overlay_img = overlay_img.repeat(3, 1, 1)
        
        # 🆕 获取病例描述用于位置信息提取
        case_description = row.get("case_description", "")
        
        # 🆕 生成病灶位置描述
        lesion_position_desc = generate_lesion_position_description(position_info, case_description)
        
        # 优化的文本信息处理 - 🆕 加入位置信息和视觉分析结果
        full_text = self._build_optimized_prompt(
            row, patient_id, position_info, lesion_position_desc, vision_analysis
        )
        
        # 文本编码 - 增加max_length以容纳更多位置信息和长病历描述
        # 建议从384提升到768，以防止关键的病历描述或RAG知识被截断
        text_enc = self.tokenizer(
            full_text,
            max_length=768,  # 🆕 提升到768
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        # 提取临床特征（数值化）- 🆕 加入位置信息
        clinical_features = self._extract_clinical_features(row, position_info)
        
        # 🆕 加载病理图像 - 直接从CSV的pathology_images列读取
        pathology_images_str = row.get('pathology_images', '')
        pathology_img, has_pathology = self._load_pathology_image(pathology_images_str)
        
        return {
            "ct_image": ct_img,  # [1, H, W]
            "mask_image": mask_img,  # [1, H, W]
            "overlay_image": overlay_img,  # 🆕 [3, H, W] 带红色病灶标注
            "pathology_image": pathology_img,  # 🆕 [3, 384, 384] 病理图像
            "has_pathology": has_pathology,  # 🆕 是否有真实病理图像
            "input_ids": text_enc["input_ids"].squeeze(0),
            "attention_mask": text_enc["attention_mask"].squeeze(0),
            "clinical_features": clinical_features,  # 数值化的临床特征 + 位置信息
            "label": torch.tensor(int(str(row["label"]).strip()), dtype=torch.long) if str(row["label"]).strip().isdigit() else torch.tensor(0, dtype=torch.long),
            "patient_id": patient_id,
            "sample_id": int(idx),
            "case_description": case_description,
            "position_info": position_info,  # 🆕 位置信息字典
            "lesion_position_desc": lesion_position_desc  # 🆕 位置描述文本
        }
    
    def _load_overlay_image(self, path: Path) -> Image.Image:
        """
        加载overlay图像（RGB格式，保留红色病灶标注）
        """
        try:
            img = Image.open(str(path)).convert("RGB")
            if img.size != config.IMAGE_SIZE:
                img = img.resize(config.IMAGE_SIZE)
            return img
        except Exception as e:
            self._log_corrupted_image(path)
            logger.error(f"Error loading overlay {path}: {e}")
            # 返回空白RGB图像
            return Image.new('RGB', config.IMAGE_SIZE)
    
    def _get_vision_analysis(self, overlay_path: str, position_info: Dict[str, Any]) -> str:
        """
        🆕 使用qwen3-vl多模态模型分析overlay图像
        
        优先从预计算的缓存文件读取，避免训练时实时调用Ollama
        
        Args:
            overlay_path: overlay图像路径
            position_info: 位置信息字典
            
        Returns:
            str: 视觉分析结果（病灶特征描述）
        """
        # 1. 检查内存缓存
        cache_key = Path(overlay_path).name  # 使用文件名作为缓存键
        if cache_key in self._vision_analysis_cache:
            return self._vision_analysis_cache[cache_key]
        
        # 2. 检查预计算的JSON缓存文件
        precomputed_cache_file = config.DATA_DIR / "vision_analysis_cache.json"
        if precomputed_cache_file.exists():
            try:
                import json
                if not hasattr(self, '_precomputed_vision_cache'):
                    with open(precomputed_cache_file, 'r', encoding='utf-8') as f:
                        self._precomputed_vision_cache = json.load(f)
                    logger.info(f"📂 加载预计算视觉分析缓存: {len(self._precomputed_vision_cache)} 条")
                
                if cache_key in self._precomputed_vision_cache:
                    analysis = self._precomputed_vision_cache[cache_key].get('analysis', '')
                    self._vision_analysis_cache[cache_key] = analysis  # 也存入内存缓存
                    return analysis
            except Exception as e:
                logger.warning(f"读取预计算缓存失败: {e}")
        
        # 3. 如果没有缓存且启用了实时分析，则调用Ollama
        if not self.enable_vision_analysis or self.vision_analyzer is None:
            return ""
        
        try:
            # 调用视觉分析器获取简洁的病灶描述
            analysis = self.vision_analyzer.get_lesion_description_for_prompt(
                overlay_path=overlay_path,
                position_info=position_info,
                max_length=200  # 限制长度以避免prompt过长
            )
            
            # 缓存结果
            self._vision_analysis_cache[cache_key] = analysis
            
            return analysis
        except Exception as e:
            logger.warning(f"视觉分析失败 ({overlay_path}): {e}")
            return ""

def create_datasets(
    data_file: Path, 
    tokenizer_name: str,
    image_dir: Path,
    mask_dir: Path,
    val_split: float = 0.2,
    max_length: int = 512,
    image_size: tuple = (224, 224)
):
    """
    根据CSV文件路径创建训练和验证数据集
    
    参数:
        data_file: CSV数据文件路径
        tokenizer_name: 分词器名称
        image_dir: 图像目录
        mask_dir: 掩码目录
        val_split: 验证集比例
        max_length: 文本最大长度
        image_size: 图像尺寸
        
    返回:
        train_dataset, val_dataset: 训练集和验证集
    """
    from sklearn.model_selection import train_test_split
    import torchvision.transforms as transforms
    
    # 加载数据
    try:
        df = pd.read_csv(data_file)
        logger.info(f"成功加载CSV数据，共 {len(df)} 条记录")
    except Exception as e:
        logger.error(f"加载CSV文件失败: {e}")
        raise
    
    # 加载分词器
    try:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        logger.info(f"成功加载Tokenizer: {tokenizer_name}")
    except Exception as e:
        logger.error(f"加载Tokenizer失败: {e}")
        raise
    
    # 初始化简化版的GraphRAGRetriever
    from utils.graph import GraphRAGRetriever
    try:
        logger.info("正在初始化GraphRAGRetriever...")
        # 使用配置文件中的参数初始化GraphRAGRetriever
        graph_rag = GraphRAGRetriever(
            model_name=config.MODEL_CONFIG['rag'].get('model_name', 'gemma3:4b'),
            feature_dim=config.MODEL_CONFIG['fusion']['knowledge_dim'],
            base_url=config.LIGHTRAG_CONFIG['ollama_host'],
            embedding_model=config.MODEL_CONFIG['rag'].get('embedding_model', 'nomic-embed-text'),
            cache_size=config.MODEL_CONFIG['rag'].get('cache_size', 200)
        )
        # 测试检索功能
        sample_text = graph_rag.retrieve("test_patient", "测试病例描述")
        if isinstance(sample_text, dict) and sample_text.get("knowledge_text", "") == "无可用的知识图谱数据":
            logger.warning("GraphRAGRetriever返回了Mock数据，可能初始化不完整")
        else:
            logger.info("GraphRAGRetriever初始化成功")
    except Exception as e:
        logger.warning(f"初始化GraphRAGRetriever失败: {e}, 使用Mock版本")
        # 使用Mock版本
        from unittest.mock import Mock
        graph_rag = Mock()
        graph_rag.retrieve = lambda patient_id, case_description=None: "无可用的知识图谱数据"
    
    # 设置图像转换
    train_transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
    ])
    
    # 划分数据集 - 根据用户要求，使用全量数据训练，并选择20%作为测试/验证集
    # 这意味着训练集和验证集有重叠 (训练集 = 100% 数据, 验证集 = 20% 数据)
    # 验证集采用类别平衡采样，确保所有5个类别都有足够的代表性
    
    logger.info("📊 数据集划分策略: 全量数据训练 (100% Train) + 20% 均衡验证 (Balanced Validation)")
    
    # 1. 训练集 = 全部数据
    train_df = df.copy().reset_index(drop=True)
    
    # 2. 验证集 = 20% 均衡采样
    # 计算每个类别应该采样的数量: (总数 * 0.2) / 5
    target_val_size = int(len(df) * 0.2)
    target_per_class = target_val_size // 5
    
    val_fragments = []
    for label in range(5):
        class_subset = df[df["label"] == label]
        # 确保有足够样本，如果不足则取全部
        n_samples = min(len(class_subset), target_per_class)
        if n_samples > 0:
            val_fragments.append(class_subset.sample(n=n_samples, random_state=42))
            logger.info(f"   - 验证集 Class {label}: {n_samples} 样本")
        else:
            logger.warning(f"⚠️ 验证集 Class {label}: 没有样本！")
            
    val_df = pd.concat(val_fragments).sample(frac=1, random_state=42).reset_index(drop=True)
    
    logger.info(f"数据集准备完成:")
    logger.info(f"   - 总数据量: {len(df)}")
    logger.info(f"   - 训练集(100%): {len(train_df)}")
    logger.info(f"   - 验证集(均衡子集): {len(val_df)}")
    
    # 创建数据集
    train_dataset = MultimodalCancerDataset(train_df, train_transform, tokenizer, graph_rag, is_train=True)
    val_dataset = MultimodalCancerDataset(val_df, val_transform, tokenizer, graph_rag, is_train=False)
    
    return train_dataset, val_dataset 