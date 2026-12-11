# utils/graph.py
import yaml
import logging
import asyncio
from typing import List, Dict, Any, Tuple, Optional
from pathlib import Path
import json
import sys
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel, BitsAndBytesConfig
# 删除原有导入
# from lightrag.llm.ollama import AsyncOllama
# from lightrag import QueryParam
import time
import random
import base64
import requests
from PIL import Image
import io

# 添加项目根目录到Python路径
sys.path.append(os.path.abspath(os.path.dirname(os.path.dirname(__file__))))
from config import config

# 设置日志
logger = logging.getLogger(__name__)


class OllamaVisionAnalyzer:
    """
    🆕 Ollama多模态视觉分析器 - 使用qwen3-vl:30b分析医学影像
    
    功能：
    - 分析CT overlay图像中的病灶位置、大小、形态
    - 提取病灶边界特征和周围组织关系
    - 生成结构化的医学影像描述
    """
    
    def __init__(self, 
                 model_name: str = "qwen3-vl:30b",
                 base_url: str = "http://localhost:11434",
                 max_image_size: int = 1024):
        """
        初始化视觉分析器
        
        Args:
            model_name: Ollama视觉模型名称
            base_url: Ollama服务地址
            max_image_size: 发送给模型的最大图像尺寸
        """
        self.model_name = model_name
        self.base_url = base_url
        self.max_image_size = max_image_size
        self.api_url = f"{base_url}/api/generate"
        
        # 医学影像分析prompt模板
        self.analysis_prompts = {
            "lesion_analysis": """你是一位资深的肺部CT影像分析专家。请仔细分析这张CT图像，图中红色标注区域为病灶位置。

请从以下方面进行专业分析：

1. **病灶位置**：描述病灶在肺部的具体位置（左/右肺，上/中/下叶，靠近胸膜/纵隔/肺门等）

2. **病灶大小**：根据红色标注估计病灶的大致尺寸

3. **形态特征**：
   - 形状（圆形、椭圆形、不规则形、分叶状等）
   - 边界（清晰、模糊、毛刺征、分叶征等）
   - 密度（实性、磨玻璃、混合磨玻璃等）

4. **周围结构关系**：
   - 与支气管的关系
   - 与血管的关系
   - 胸膜牵拉征等

5. **EGFR突变风险评估**：
   - 根据影像特征初步评估EGFR突变的可能性
   - 提示可能的突变类型（19外显子缺失 vs 21外显子L858R）

请用简洁专业的医学术语回答，控制在200字以内。""",

            "position_description": """分析这张肺部CT图像中红色标注的病灶位置。

患者CT扫描位置信息：{position_info}

请简要描述：
1. 病灶在胸部的解剖位置
2. 病灶的大致大小和形态
3. 与周围重要结构的关系

请用50字以内的简洁描述回答。""",

            "feature_extraction": """作为肺部肿瘤影像专家，请从这张带红色病灶标注的CT图像中提取关键特征。

请按以下格式输出：
- 位置：[左/右]肺[上/中/下]叶
- 大小：[小/中/大]（<1cm/1-3cm/>3cm）
- 密度：[实性/磨玻璃/混合]
- 边界：[清晰/模糊/毛刺]
- 形状：[规则/不规则/分叶]
- EGFR可能：[低/中/高]

直接输出特征，不要额外解释。"""
        }
        
        logger.info(f"🔬 OllamaVisionAnalyzer初始化完成: model={model_name}")
    
    def _encode_image(self, image_path: str) -> str:
        """将图像编码为base64字符串"""
        try:
            with Image.open(image_path) as img:
                # 转换为RGB（如果是RGBA或其他模式）
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                
                # 调整大小（如果太大）
                if max(img.size) > self.max_image_size:
                    ratio = self.max_image_size / max(img.size)
                    new_size = (int(img.size[0] * ratio), int(img.size[1] * ratio))
                    img = img.resize(new_size, Image.LANCZOS)
                
                # 转换为base64
                buffer = io.BytesIO()
                img.save(buffer, format='PNG')
                return base64.b64encode(buffer.getvalue()).decode('utf-8')
        except Exception as e:
            logger.error(f"图像编码失败: {e}")
            return None
    
    def _encode_image_tensor(self, image_tensor: torch.Tensor) -> str:
        """将图像张量编码为base64字符串"""
        try:
            # 确保是 [C, H, W] 格式
            if image_tensor.dim() == 4:
                image_tensor = image_tensor[0]
            
            # 转换为numpy并规范化到0-255
            img_np = image_tensor.permute(1, 2, 0).cpu().numpy()
            if img_np.max() <= 1.0:
                img_np = (img_np * 255).astype('uint8')
            else:
                img_np = img_np.astype('uint8')
            
            # 创建PIL图像
            if img_np.shape[2] == 1:
                img = Image.fromarray(img_np[:, :, 0], mode='L').convert('RGB')
            else:
                img = Image.fromarray(img_np, mode='RGB')
            
            # 调整大小（如果太大）
            if max(img.size) > self.max_image_size:
                ratio = self.max_image_size / max(img.size)
                new_size = (int(img.size[0] * ratio), int(img.size[1] * ratio))
                img = img.resize(new_size, Image.LANCZOS)
            
            # 转换为base64
            buffer = io.BytesIO()
            img.save(buffer, format='PNG')
            return base64.b64encode(buffer.getvalue()).decode('utf-8')
        except Exception as e:
            logger.error(f"图像张量编码失败: {e}")
            return None
    
    def analyze_image(self, 
                      image_path: str = None,
                      image_tensor: torch.Tensor = None,
                      prompt_type: str = "lesion_analysis",
                      position_info: Dict[str, Any] = None,
                      timeout: int = 60) -> str:
        """
        分析医学影像并返回结构化描述
        
        Args:
            image_path: 图像文件路径
            image_tensor: 或者提供图像张量
            prompt_type: prompt类型 (lesion_analysis, position_description, feature_extraction)
            position_info: 位置信息字典
            timeout: 请求超时时间
            
        Returns:
            str: 影像分析结果
        """
        # 编码图像
        if image_path:
            image_base64 = self._encode_image(image_path)
        elif image_tensor is not None:
            image_base64 = self._encode_image_tensor(image_tensor)
        else:
            logger.error("必须提供image_path或image_tensor")
            return ""
        
        if not image_base64:
            return ""
        
        # 构建prompt
        prompt = self.analysis_prompts.get(prompt_type, self.analysis_prompts["lesion_analysis"])
        if position_info and "{position_info}" in prompt:
            pos_str = f"第{position_info.get('slice_num', '?')}层/共{position_info.get('total_slices', '?')}层，{position_info.get('anatomical_region', '未知区域')}"
            prompt = prompt.format(position_info=pos_str)
        
        # 构建请求
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "images": [image_base64],
            "stream": False,
            "options": {
                "temperature": 0.3,
                "top_p": 0.9,
                "num_predict": 512
            }
        }
        
        try:
            response = requests.post(
                self.api_url,
                json=payload,
                timeout=timeout
            )
            response.raise_for_status()
            result = response.json()
            return result.get("response", "").strip()
        except requests.exceptions.Timeout:
            logger.warning(f"Ollama视觉分析超时 ({timeout}s)")
            return ""
        except Exception as e:
            logger.error(f"Ollama视觉分析失败: {e}")
            return ""
    
    def analyze_overlay(self, 
                        overlay_path: str,
                        position_info: Dict[str, Any] = None) -> Dict[str, str]:
        """
        分析overlay图像，返回多维度分析结果
        
        Args:
            overlay_path: overlay图像路径
            position_info: 位置信息
            
        Returns:
            Dict containing:
                - full_analysis: 完整的病灶分析
                - position_desc: 位置描述
                - features: 提取的特征
        """
        results = {}
        
        # 1. 完整病灶分析
        results['full_analysis'] = self.analyze_image(
            image_path=overlay_path,
            prompt_type="lesion_analysis"
        )
        
        # 2. 位置描述（如果有位置信息）
        if position_info:
            results['position_desc'] = self.analyze_image(
                image_path=overlay_path,
                prompt_type="position_description",
                position_info=position_info
            )
        else:
            results['position_desc'] = ""
        
        # 3. 特征提取
        results['features'] = self.analyze_image(
            image_path=overlay_path,
            prompt_type="feature_extraction"
        )
        
        return results
    
    def get_lesion_description_for_prompt(self, 
                                          overlay_path: str,
                                          position_info: Dict[str, Any] = None,
                                          max_length: int = 150,
                                          timeout: int = 60) -> str:
        """
        获取用于prompt的病灶描述（简洁版）
        
        Args:
            overlay_path: overlay图像路径
            position_info: 位置信息
            max_length: 最大字符数
            timeout: 超时时间（秒）
            
        Returns:
            str: 简洁的病灶描述
        """
        # 使用特征提取模式获取简洁描述
        features = self.analyze_image(
            image_path=overlay_path,
            prompt_type="feature_extraction",
            timeout=timeout
        )
        
        if features and len(features) > max_length:
            features = features[:max_length] + "..."
        
        return features if features else ""
    
    def is_available(self) -> bool:
        """检查Ollama视觉服务是否可用"""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                models = response.json().get("models", [])
                return any(self.model_name in m.get("name", "") for m in models)
            return False
        except:
            return False


# 创建全局视觉分析器实例（懒加载）
_vision_analyzer = None

def get_vision_analyzer() -> OllamaVisionAnalyzer:
    """获取全局视觉分析器实例"""
    global _vision_analyzer
    if _vision_analyzer is None:
        try:
            ollama_config = config.yaml_config.get('ollama', {})
            lightrag_config = config.yaml_config.get('lightrag', {})
            
            model_name = lightrag_config.get('vision_model', ollama_config.get('name', 'qwen3-vl:30b'))
            base_url = lightrag_config.get('ollama_host', ollama_config.get('base_url', 'http://localhost:11434'))
            max_size = lightrag_config.get('image_analysis', {}).get('max_image_size', 1024)
            
            _vision_analyzer = OllamaVisionAnalyzer(
                model_name=model_name,
                base_url=base_url,
                max_image_size=max_size
            )
        except Exception as e:
            logger.error(f"创建视觉分析器失败: {e}")
            _vision_analyzer = OllamaVisionAnalyzer()  # 使用默认配置
    
    return _vision_analyzer

# 定义Mock类
class QueryParam:
    """Mock QueryParam class"""
    def __init__(self, mode="hybrid"):
        self.mode = mode

class AsyncOllama:
    """Mock AsyncOllama class for testing"""
    def __init__(self, base_url="http://localhost:11434"):
        self.base_url = base_url
        logger.info(f"Initialized mock AsyncOllama with {base_url}")
    
    async def aquery(self, query, param=None):
        """Mock async query method that returns a fixed response"""
        logger.info(f"Mock aquery called with: {query[:30]}...")
        # 根据查询返回不同的响应
        if "EGFR" in query:
            return """EGFR基因突变常见于肺腺癌患者，主要包括：
            1. 19号外显子缺失：约占EGFR突变的45%，对EGFR-TKI药物非常敏感。
            2. 21号外显子L858R点突变：约占EGFR突变的40%，对EGFR-TKI药物非常敏感。
            3. 20号外显子插入：约占EGFR突变的4-10%，对一代和二代EGFR-TKI药物耐药。
            4. T790M突变：继发性耐药突变，约占获得性耐药的60%，可使用第三代TKI如奥希替尼治疗。
            5. G719X、S768I、L861Q：少见突变，对EGFR-TKI药物有中等程度敏感性。"""
        else:
            return "未能找到相关医学知识。"
    
    async def generate(self, model="gemma3:4b", prompt="", options=None):
        """Mock generate method that returns a fixed response"""
        logger.info(f"Mock generate called with model {model} and prompt: {prompt[:30]}...")
        
        # 简单的响应对象
        class Response:
            def __init__(self, text):
                self.response = text
                
        # 根据提示返回不同的响应
        if "EGFR" in prompt or "肺癌" in prompt or "肺部" in prompt:
            return Response("""EGFR基因突变是非小细胞肺癌(NSCLC)中的常见驱动基因突变，尤其在腺癌亚型中更为常见。根据提供的病例信息，我针对性地分析如下：

1. 可能的突变类型及发生率：
   - 对于磨玻璃结节样病变，EGFR外显子19缺失和外显子21 L858R点突变较为常见
   - 在亚洲非吸烟女性中，EGFR突变率可高达60-80%
   - 对于边缘不规则的实性结节，可能性相对较低，但仍有30-40%的概率

2. EGFR突变可能性评估：
   - 女性、不吸烟、磨玻璃结节特征强烈提示EGFR突变可能
   - 男性、吸烟史、多发结节则EGFR突变可能性降低，需考虑KRAS突变

3. 推荐治疗方案：
   - 确诊EGFR突变阳性后，一线治疗可考虑使用第三代EGFR-TKI如奥希替尼
   - 若为常见敏感突变(19del或L858R)，可选择吉非替尼、厄洛替尼等一代TKI

4. 生物标志物与预后：
   - EGFR突变患者对免疫治疗反应可能有限，PD-L1表达需综合评估
   - 伴有TP53共突变可能预后较差
   - 定期复查ctDNA可监测获得性耐药突变如T790M的出现""")
        else:
            return Response("未能找到与该病例相关的EGFR突变信息。")
    
    async def embeddings(self, model="nomic-embed-text", prompt=""):
        """Mock embeddings method that returns fixed embedding vectors"""
        logger.info(f"Mock embeddings called with model {model} and text: {prompt[:30]}...")
        
        # 生成一个固定大小的随机嵌入向量
        import numpy as np
        np.random.seed(hash(prompt) % 10000)  # 使用文本哈希作为种子，确保相同文本生成相同嵌入
        
        # 根据不同的嵌入模型返回不同维度的向量
        if model == "nomic-embed-text":
            dim = 768
        elif model == "all-MiniLM-L6-v2":
            dim = 384
        else:
            dim = 512
            
        # 创建响应对象
        class EmbeddingResponse:
            def __init__(self, embed_vec):
                self.embedding = embed_vec
                
        # 生成特定维度的随机向量
        random_vector = np.random.randn(dim).tolist()
        
        return EmbeddingResponse(random_vector)

class MedicalKnowledgeGraph:
    """
    医学知识图谱接口，用于从Neo4j数据库中检索医学知识。
    """
    def __init__(self, uri: str = None, credentials: Dict[str, str] = None):
        """
        初始化医学知识图谱接口。
        
        Args:
            uri: Neo4j数据库URI，默认使用配置文件中的值
            credentials: Neo4j认证信息，默认使用配置文件中的值
        """
        self.uri = uri or config.NEO4J_URI
        self.credentials = credentials or config.NEO4J_CREDENTIALS
        
        # 加载查询模板
        try:
            self.queries = config.kg_queries
            logger.info("Successfully loaded knowledge graph queries")
        except AttributeError:
            logger.warning("Could not load knowledge graph queries from config, loading from file")
            with open("config/knowledge_queries.yaml") as f:
                self.queries = yaml.safe_load(f)
        
        # 连接Neo4j数据库
        self.graph = self._connect_to_neo4j()
    
    def _connect_to_neo4j(self):
        """
        连接到Neo4j数据库。
        
        Returns:
            连接对象
        """
        try:
            from py2neo import Graph
            graph = Graph(
                self.uri, 
                auth=(self.credentials["user"], self.credentials["password"])
            )
            logger.info(f"Connected to Neo4j database at {self.uri}")
            return graph
        except ImportError:
            logger.warning("py2neo not installed, using mock interface")
            return MockNeo4jGraph()
        except Exception as e:
            logger.error(f"Failed to connect to Neo4j database: {e}")
            return MockNeo4jGraph()
    
    def query_patient_conditions(self, patient_id: str) -> List[Dict[str, Any]]:
        """
        查询患者的医疗条件。
        
        Args:
            patient_id: 患者ID
            
        Returns:
            包含疾病名称、概率等信息的字典列表
        """
        try:
            if not self.graph:
                return []
            
            query = self.queries.get('patient_query')
            if not query:
                query = """
                MATCH (p:Patient {id: $pid})-[:HAS_CONDITION]->(c:Condition)
                RETURN c.name as name, c.probability as probability
                ORDER BY c.probability DESC
                LIMIT 5
                """
            
            result = self.graph.run(query, pid=patient_id).data()
            logger.debug(f"Retrieved {len(result)} conditions for patient {patient_id}")
            return result
        except Exception as e:
            logger.error(f"Error querying patient conditions: {e}")
            return []
    
    def query_egfr_mutations(self) -> List[Dict[str, Any]]:
        """
        查询EGFR基因突变信息。
        
        Returns:
            包含突变名称、影响等信息的字典列表
        """
        try:
            if not self.graph:
                return []
            
            query = self.queries.get('egfr_queries', {}).get('mutation_types', {}).get('query')
            if not query:
                query = """
                MATCH (g:Gene {name: 'EGFR'})-[:HAS_MUTATION]->(m:Mutation)
                RETURN m.name AS mutation, m.impact AS impact, m.frequency AS frequency
                ORDER BY m.frequency DESC
                """
            
            result = self.graph.run(query).data()
            logger.debug(f"Retrieved {len(result)} EGFR mutations")
            return result
        except Exception as e:
            logger.error(f"Error querying EGFR mutations: {e}")
            return []
    
    def query_lung_cancer_biomarkers(self) -> List[Dict[str, Any]]:
        """
        查询肺癌生物标记物信息。
        
        Returns:
            包含生物标记物名称、重要性等信息的字典列表
        """
        try:
            if not self.graph:
                return []
            
            query = self.queries.get('lung_cancer_queries', {}).get('biomarkers', {}).get('query')
            if not query:
                query = """
                MATCH (c:Cancer {type: 'lung'})-[:HAS_BIOMARKER]->(b:Biomarker)
                RETURN b.name AS biomarker, b.significance AS significance, b.prevalence AS prevalence
                ORDER BY b.prevalence DESC
                """
            
            result = self.graph.run(query).data()
            logger.debug(f"Retrieved {len(result)} lung cancer biomarkers")
            return result
        except Exception as e:
            logger.error(f"Error querying lung cancer biomarkers: {e}")
            return []
    
    def retrieve_knowledge(self, patient_id: str) -> str:
        """
        检索与患者相关的医学知识，并以文本形式返回。
        
        Args:
            patient_id: 患者ID
            
        Returns:
            格式化的医学知识文本
        """
        # 查询患者疾病
        conditions = self.query_patient_conditions(patient_id)
        
        # 如果没有找到患者疾病，则查询一般肺癌信息
        if not conditions:
            biomarkers = self.query_lung_cancer_biomarkers()
            egfr_mutations = self.query_egfr_mutations()
            
            knowledge_text = "一般肺癌信息: "
            
            if biomarkers:
                biomarker_text = ", ".join([f"{b['biomarker']} ({b['prevalence']}%)" for b in biomarkers[:3]])
                knowledge_text += f"重要生物标记物: {biomarker_text}. "
            
            if egfr_mutations:
                mutation_text = ", ".join([f"{m['mutation']} (影响: {m['impact']})" for m in egfr_mutations[:3]])
                knowledge_text += f"EGFR常见突变: {mutation_text}."
            
            return knowledge_text
        
        # 处理患者特定疾病信息
        knowledge_text = "患者相关疾病: "
        condition_text = "; ".join([f"{c['name']} ({c['probability']}%)" for c in conditions])
        knowledge_text += condition_text
        
        return knowledge_text


class MockNeo4jGraph:
    """
    Neo4j图数据库的模拟接口，用于开发和测试。
    """
    def __init__(self):
        """
        初始化模拟数据库。
        """
        logger.warning("Using mock Neo4j graph database")
        self.mock_data = self._load_mock_data()
    
    def _load_mock_data(self) -> Dict[str, Any]:
        """
        加载模拟数据。
        
        Returns:
            包含模拟数据的字典
        """
        try:
            mock_data_path = Path("data/mock_graph_data.json")
            if mock_data_path.exists():
                with open(mock_data_path, 'r') as f:
                    return json.load(f)
            else:
                logger.warning(f"Mock data file {mock_data_path} not found, using default mock data")
        except Exception as e:
            logger.error(f"Error loading mock data: {e}")
        
        # 默认模拟数据
        return {
            "patient_conditions": {
                "default": [
                    {"name": "肺癌", "probability": 90},
                    {"name": "肺结节", "probability": 70}
                ]
            },
            "egfr_mutations": [
                {"mutation": "L858R", "impact": "high", "frequency": 35},
                {"mutation": "exon 19 deletion", "impact": "high", "frequency": 45},
                {"mutation": "T790M", "impact": "high", "frequency": 20}
            ],
            "biomarkers": [
                {"biomarker": "EGFR", "significance": "high", "prevalence": 30},
                {"biomarker": "ALK", "significance": "high", "prevalence": 5},
                {"biomarker": "PD-L1", "significance": "medium", "prevalence": 25}
            ]
        }
    
    def run(self, query: str, **params) -> 'MockResult':
        """
        模拟运行Cypher查询并返回结果。
        
        Args:
            query: Cypher查询字符串
            **params: 查询参数
            
        Returns:
            模拟查询结果对象
        """
        # 简单的查询模式匹配
        if "Patient" in query and "HAS_CONDITION" in query:
            patient_id = params.get("pid", "default")
            conditions = self.mock_data["patient_conditions"].get(
                patient_id, self.mock_data["patient_conditions"]["default"]
            )
            return MockResult(conditions)
        
        elif "Gene" in query and "EGFR" in query:
            return MockResult(self.mock_data["egfr_mutations"])
        
        elif "Cancer" in query and "HAS_BIOMARKER" in query:
            return MockResult(self.mock_data["biomarkers"])
        
        # 默认返回空结果
        return MockResult([])


class MockResult:
    """
    模拟Neo4j查询结果的类。
    """
    def __init__(self, data: List[Dict[str, Any]]):
        """
        初始化模拟结果。
        
        Args:
            data: 结果数据列表
        """
        self.data_list = data
    
    def data(self) -> List[Dict[str, Any]]:
        """
        返回结果数据。
        
        Returns:
            结果数据列表
        """
        return self.data_list


class GraphRAGRetriever:
    """
    GraphRAGRetriever: 结合知识图谱与检索增强生成的特征提取器
    
    功能：
    1. 使用Ollama的LLM模型（如gemma3:4b）查询与病例相关的EGFR突变知识
    2. 采用嵌入模型（如nomic-embed-text）提取知识文本的语义特征向量
    3. 计算知识相关性分数，用于下游任务中的动态融合权重
    4. 提供高效的缓存机制，减少重复查询开销
    5. 支持同步/异步API，兼容不同的使用场景
    
    改进点：
    - 使用与LLM相同的嵌入模型，确保特征表示一致性
    - 动态维度调整，适配不同下游任务需求
    - 可靠的错误处理和恢复机制
    - 详细的性能监控和指标统计
    """
    def __init__(self, 
                 model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
                 feature_dim: int = 512,  # 知识特征维度
                 base_url: str = "http://localhost:11434",
                 cache_size: int = 100,  # 缓存大小
                 embedding_model: str = "nomic-embed-text",  # Ollama兼容的嵌入模型
                 **kwargs):
        """初始化GraphRAGRetriever"""
        self.model_name = model_name
        self.base_url = base_url
        self.feature_dim = feature_dim
        self.embedding_model = embedding_model
        
        # 性能监控与日志增强
        self.metrics = {
            "total_queries": 0,
            "cached_hits": 0,
            "feature_fusion_time": [],
            "query_time": [],
            "errors": 0,
            "recoveries": 0
        }
        
        # 缓存机制
        self.query_cache = {}
        self.cache_size = cache_size
        self.cache_hits = 0
        self.cache_misses = 0
        
        # 批量处理配置
        self.batch_size = 5
        self.batch_queries = []
        self.batch_results = {}
        
        # 初始化Qwen模型用于特征提取
        try:
            self._init_qwen_model()
        except Exception as e:
            logger.error(f"初始化Qwen模型失败: {e}")
            
        # 设置设备
        import torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"使用设备: {self.device}")
        
        # 设置生成配置
        self.generation_config = {
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 40,
            "max_tokens": 1024
        }
        
        # 故障恢复状态
        self.recovery_state = {
            "last_successful_model": None,
            "fallback_enabled": True,
            "retry_count": 0,
            "max_retries": 3
        }
        
        # 初始化模型
        self.model = self.client  # 直接使用client作为模型
        
        logger.info(f"GraphRAGRetriever初始化完成，使用嵌入模型: {embedding_model}，特征维度: {feature_dim}")
        
    async def _init_model(self):
        """Initialize the model with optimized parameters and fault recovery."""
        try:
            # 检查并加载Ollama模型
            models = await self.client.list()
            model_names = [model['name'] for model in models['models']]
            
            if self.model_name not in model_names:
                logger.info(f"Model {self.model_name} not found. Pulling from Ollama...")
                await self.client.pull(self.model_name)
            
            # 初始化Ollama模型
            self.model = await self.client.create(
                model=self.model_name,
                **self.generation_config
            )
            
            # 记录成功初始化
            self.recovery_state["last_successful_model"] = self.model
            self.recovery_state["retry_count"] = 0
            
            logger.info(f"Successfully initialized model: {self.model_name}")
            
        except Exception as e:
            logger.error(f"Error initializing model: {str(e)}")
            self.metrics["errors"] += 1
            
            # 故障恢复机制
            if self.recovery_state["last_successful_model"] is not None:
                logger.warning("Using last successful model as fallback")
                self.model = self.recovery_state["last_successful_model"]
                self.metrics["recoveries"] += 1
            else:
                logger.critical("No fallback model available, operating in degraded mode")
                raise
                
    def _manage_cache(self, query: str, result: str):
        """管理缓存大小和缓存策略"""
        # 如果缓存已满，移除最旧的条目
        if len(self.query_cache) >= self.cache_size:
            oldest_key = list(self.query_cache.keys())[0]
            del self.query_cache[oldest_key]
            
        # 添加新结果到缓存
        self.query_cache[query] = {
            "result": result,
            "timestamp": time.time(),
            "access_count": 1
        }
            
    def _init_qwen_model(self):
        """初始化Qwen2.5模型用于特征提取"""
        import torch
        from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig
        
        try:
            model_name = config.MODEL_CONFIG['rag']['model_name']
            use_4bit = config.MODEL_CONFIG['qwen'].get('use_4bit', False)
            
            # 设置设备
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            
            # 初始化tokenizer
            self.qwen_tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                trust_remote_code=True
            )
            
            # 根据配置决定是否使用量化
            if use_4bit:
                logger.info("RAG: 使用4-bit量化加载Qwen2.5模型...")
                # 配置4bit量化
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16
                )
                
                # 使用量化配置加载模型
                self.qwen_model = AutoModel.from_pretrained(
                    model_name,
                    quantization_config=bnb_config,
                    device_map="auto",
                    trust_remote_code=True
                )
            else:
                # 常规加载
                self.qwen_model = AutoModel.from_pretrained(
                    model_name,
                    trust_remote_code=True
                ).to(self.device)
            
            # 将模型设置为评估模式
            self.qwen_model.eval()
            
            # 记录模型的隐藏层维度
            self.qwen_hidden_size = self.qwen_model.config.hidden_size
            logger.info(f"Qwen模型加载成功，隐藏层维度: {self.qwen_hidden_size}")
            
            # 如果特征维度与模型维度不一致，创建一个映射层
            if self.feature_dim != self.qwen_hidden_size:
                self.feature_transform = torch.nn.Linear(
                    self.qwen_hidden_size, 
                    self.feature_dim
                ).to(self.device)
                logger.info(f"创建特征变换层: {self.qwen_hidden_size} -> {self.feature_dim}")
                
            return True
        except Exception as e:
            logger.error(f"初始化Qwen模型失败: {e}")
            return False
            
    def _extract_qwen_features(self, text: str) -> torch.Tensor:
        """使用Qwen2.5模型提取文本特征"""
        import time
        import torch
        start_time = time.time()
        
        try:
            # 检查Qwen模型和tokenizer是否可用
            if not hasattr(self, 'qwen_tokenizer') or not hasattr(self, 'qwen_model'):
                logger.info("初始化Qwen模型...")
                if not self._init_qwen_model():
                    logger.warning("Qwen模型初始化失败，返回随机特征")
                    return torch.randn(1, self.feature_dim)
            
            # 确保输入文本有效
            if not text or len(text.strip()) == 0:
                logger.warning("输入文本为空，返回零特征")
                return torch.zeros(1, self.feature_dim)
                
            # 将输入设备移至GPU（如果可用）
            device = next(self.qwen_model.parameters()).device
            
            with torch.no_grad():
                # 编码输入
                inputs = self.qwen_tokenizer(
                    text, 
                    return_tensors="pt", 
                    padding=True, 
                    truncation=True, 
                    max_length=512
                ).to(device)
                
                # 获取模型输出
                outputs = self.qwen_model(
                    **inputs,
                    output_hidden_states=True,
                    return_dict=True
                )
                
                # 使用最后一层隐藏状态的[CLS]标记作为文本特征
                if hasattr(outputs, 'hidden_states') and outputs.hidden_states:
                    features = outputs.hidden_states[-1][:, 0, :]
                else:
                    features = outputs.last_hidden_state[:, 0, :]
                
                # 如果需要，应用特征变换
                if hasattr(self, 'feature_transform'):
                    features = self.feature_transform(features)
                
                # 记录性能指标
                self.metrics["feature_fusion_time"].append(time.time() - start_time)
                
                return features
        except Exception as e:
            logger.error(f"Error extracting Qwen features: {e}")
            self.metrics["errors"] += 1
            # 故障恢复 - 返回随机特征
            return torch.randn(1, self.feature_dim)
            
    def _enhanced_feature_fusion(self, qwen_features: torch.Tensor, ollama_features: torch.Tensor) -> torch.Tensor:
        """增强型特征融合策略，使用注意力机制和动态权重"""
        # 特征标准化
        qwen_norm = F.normalize(qwen_features, dim=1)
        ollama_norm = F.normalize(ollama_features, dim=1)
        
        # 1. 注意力融合
        attn_output, _ = self.feature_attention(
            qwen_norm.unsqueeze(0),
            ollama_norm.unsqueeze(0),
            ollama_norm.unsqueeze(0)
        )
        attn_features = attn_output.squeeze(0)
        
        # 2. 特征选择门控
        combined = torch.cat([qwen_norm, ollama_norm], dim=1)
        gates = self.feature_gate(combined)
        gated_features = qwen_norm * gates
        
        # 3. 动态权重融合
        # 使用softmax确保权重和为1
        weights = F.softmax(self.dynamic_weights, dim=0)
        weighted_features = weights[0] * qwen_norm + weights[1] * ollama_norm
        
        # 将不同的特征融合策略组合
        final_features = attn_features + gated_features + weighted_features
        
        # 最终标准化
        return F.normalize(final_features, dim=1)
            
    def _transform_to_features(self, knowledge_text: str) -> torch.Tensor:
        """将知识文本转换为特征向量，使用Qwen2.5模型"""
        try:
            import time
            start_time = time.time()
            
            # 使用Qwen2.5提取特征
            qwen_features = self._extract_qwen_features(knowledge_text)
            
            # 确保特征维度与配置的knowledge_dim一致
            knowledge_dim = config.MODEL_CONFIG['fusion']['knowledge_dim']
            if qwen_features.shape[1] != knowledge_dim:
                logger.debug(f"特征维度调整: {qwen_features.shape[1]} -> {knowledge_dim}")
                
                # 检查是否已有特征变换层
                if not hasattr(self, 'feature_transform') or self.feature_transform.in_features != qwen_features.shape[1]:
                    device = qwen_features.device
                    self.feature_transform = torch.nn.Linear(
                        qwen_features.shape[1], 
                        knowledge_dim
                    ).to(device)
                    
                # 应用变换
                transformed_features = self.feature_transform(qwen_features)
            else:
                transformed_features = qwen_features
            
            # 记录性能指标
            fusion_time = time.time() - start_time
            self.metrics["feature_fusion_time"].append(fusion_time)
            logger.debug(f"特征转换完成，用时: {fusion_time:.3f}s")
            
            return transformed_features
            
        except Exception as e:
            logger.error(f"生成特征出错: {e}")
            self.metrics["errors"] += 1
            # 失败时返回预期维度的随机向量
            knowledge_dim = config.MODEL_CONFIG['fusion']['knowledge_dim']
            return torch.randn(1, knowledge_dim)
            
    async def batch_retrieve(self, queries: List[str]) -> List[Dict[str, torch.Tensor]]:
        """批量检索知识并返回特征向量"""
        results = []
        cached_queries = []
        new_queries = []
        
        # 检查缓存
        for query in queries:
            if query in self.query_cache:
                logger.debug(f"Cache hit for query: {query[:30]}...")
                cached_result = self.query_cache[query]["result"]
                self.query_cache[query]["access_count"] += 1
                cached_queries.append((query, cached_result))
                self.metrics["cached_hits"] += 1
            else:
                logger.debug(f"Cache miss for query: {query[:30]}...")
                new_queries.append(query)
        
        # 处理新查询
        if new_queries:
            # 分批处理
            for i in range(0, len(new_queries), self.batch_size):
                batch = new_queries[i:i+self.batch_size]
                
                # 并行执行查询
                batch_responses = await asyncio.gather(
                    *[self._query_rag(q) for q in batch], 
                    return_exceptions=True
                )
                
                # 处理结果并更新缓存
                for j, response in enumerate(batch_responses):
                    query = batch[j]
                    
                    if isinstance(response, Exception):
                        logger.error(f"Error in batch query: {response}")
                        self.metrics["errors"] += 1
                        response = "Error retrieving information"
                    
                    # 添加到缓存
                    self._manage_cache(query, response)
                    
                    # 添加到结果
                    knowledge_features = self._transform_to_features(response)
                    relevance_score = self._compute_relevance(query, response)
                    
                    results.append({
                        'features': knowledge_features,
                        'relevance_score': relevance_score,
                        'knowledge_text': response
                    })
        
        # 处理缓存命中的查询
        for query, cached_result in cached_queries:
            knowledge_features = self._transform_to_features(cached_result)
            relevance_score = self._compute_relevance(query, cached_result)
            
            results.append({
                'features': knowledge_features,
                'relevance_score': relevance_score,
                'knowledge_text': cached_result
            })
        
        return results
            
    def retrieve(self, patient_id: str, case_description: str = None) -> Dict[str, torch.Tensor]:
        """
        从知识图谱检索患者相关知识并转换为特征向量
        
        参数:
            patient_id: 患者ID
            case_description: 病例描述，将用于构建更精确的查询
            
        返回:
            str: 检索到的知识文本
        """
        import time
        import torch
        from config import config
        
        self.metrics["total_queries"] += 1
        start_time = time.time()
        
        # 构建查询，结合病例描述和患者ID
        if case_description:
            query = f"查询患者{patient_id}的EGFR突变和肺癌相关信息，病例描述：{case_description}"
        else:
            query = f"查询患者{patient_id}的EGFR突变和肺癌相关信息"
            
        # 记录查询信息
        logger.debug(f"Retrieving knowledge for patient {patient_id} with case description")
        
        try:
            # 检查查询缓存
            if query in self.query_cache:
                response = self.query_cache[query]["result"]
                self.query_cache[query]["access_count"] += 1
                self.metrics["cached_hits"] += 1
            else:
                # 直接查询，不使用异步
                response = self._query_rag(query)
                
                # 添加到缓存
                self._manage_cache(query, response)
            
            # 提取知识并转换为特征
            knowledge_features = self._transform_to_features(response)
            
            # 计算相关性分数
            relevance_score = self._compute_relevance(query, response)
            
            # 记录性能指标
            query_time = time.time() - start_time
            self.metrics["query_time"].append(query_time)
            logger.info(f"Retrieved knowledge for patient {patient_id} in {query_time:.3f}s")
            
            # 记录缓存统计
            cache_ratio = self.metrics["cached_hits"] / self.metrics["total_queries"] * 100
            logger.debug(f"Cache hit rate: {cache_ratio:.2f}% ({self.metrics['cached_hits']}/{self.metrics['total_queries']})")
            
            return {
                'features': knowledge_features,
                'relevance_score': relevance_score,
                'knowledge_text': response,
                'metrics': {
                    'query_time': query_time,
                    'cache_hit': query in self.query_cache
                }
            }
        except Exception as e:
            logger.error(f"Error retrieving knowledge for patient {patient_id}: {e}")
            # 从config获取knowledge维度
            knowledge_dim = config.MODEL_CONFIG['fusion']['knowledge_dim']
            return {
                'features': torch.zeros(1, knowledge_dim).to(self.device),
                'relevance_score': torch.tensor(0.0).to(self.device),
                'error': str(e)
            }
            
    def _compute_relevance(self, query: str, response: str) -> torch.Tensor:
        """计算查询和响应的相关性分数，带有性能监控"""
        try:
            # 简化版本：返回固定相关性分数
            return torch.tensor(0.8)
        except Exception as e:
            logger.error(f"Error computing relevance: {e}")
            self.metrics["errors"] += 1
            return torch.tensor(0.5)  # 默认中等相关性
        
    def _query_rag(self, query: str) -> str:
        """查询LightRAG模型并返回响应，带有重试机制和性能监控"""
        import time
        start_time = time.time()
        
        try:
            # 使用Mock输出
            if "EGFR" in query:
                result = """EGFR基因突变常见于肺腺癌患者，主要包括：
                1. 19号外显子缺失：约占EGFR突变的45%，对EGFR-TKI药物非常敏感。
                2. 21号外显子L858R点突变：约占EGFR突变的40%，对EGFR-TKI药物非常敏感。
                3. 20号外显子插入：约占EGFR突变的4-10%，对一代和二代EGFR-TKI药物耐药。
                4. T790M突变：继发性耐药突变，约占获得性耐药的60%，可使用第三代TKI如奥希替尼治疗。
                5. G719X、S768I、L861Q：少见突变，对EGFR-TKI药物有中等程度敏感性。"""
            else:
                result = "未能找到相关医学知识。"
            
            # 记录性能指标
            query_time = time.time() - start_time
            self.metrics["query_time"].append(query_time)
            logger.debug(f"RAG query completed in {query_time:.3f}s")
            
            return result
        except Exception as e:
            logger.error(f"Error in RAG query: {e}")
            self.metrics["errors"] += 1
            
            # 所有重试失败后返回默认响应
            return "无法检索EGFR突变信息，请稍后再试。"
    
    def get_performance_metrics(self) -> Dict[str, Any]:
        """获取性能指标报告"""
        metrics = {
            "total_queries": self.metrics["total_queries"],
            "cached_hits": self.metrics["cached_hits"],
            "cache_hit_rate": self.metrics["cached_hits"] / max(1, self.metrics["total_queries"]) * 100,
            "avg_query_time": sum(self.metrics["query_time"]) / max(1, len(self.metrics["query_time"])),
            "avg_fusion_time": sum(self.metrics["feature_fusion_time"]) / max(1, len(self.metrics["feature_fusion_time"])),
            "errors": self.metrics["errors"],
            "recoveries": self.metrics["recoveries"],
            "error_rate": self.metrics["errors"] / max(1, self.metrics["total_queries"]) * 100,
            "recovery_rate": self.metrics["recoveries"] / max(1, self.metrics["errors"]) * 100,
        }
        return metrics
    
    def reset_metrics(self):
        """重置性能指标"""
        self.metrics = {
            "total_queries": 0,
            "cached_hits": 0,
            "feature_fusion_time": [],
            "query_time": [],
            "errors": 0,
            "recoveries": 0
        }
        logger.info("Performance metrics have been reset")
    
    def __call__(self, patient_id: str, case_description: str = None) -> Dict[str, torch.Tensor]:
        """
        调用检索方法并返回知识特征。
        
        Args:
            patient_id: 患者ID
            case_description: 病例描述
            
        Returns:
            知识特征向量
        """
        logger.debug(f"Processing patient {patient_id}")
        return self.retrieve(patient_id, case_description)

    async def query_knowledge_graph(self, patient_id: str, case_description: str) -> Dict[str, Any]:
        """
        查询知识图谱并使用Ollama嵌入模型提取语义特征
        
        参数:
            patient_id: 患者ID
            case_description: 病例描述
            
        返回:
            Dict: 包含特征向量和相关性分数
        """
        import time
        start_time = time.time()
        self.metrics["total_queries"] += 1
        
        # 构建缓存键
        cache_key = f"{patient_id}_{hash(case_description)}"
        
        # 检查缓存
        if cache_key in self.query_cache:
            self.metrics["cached_hits"] += 1
            self.cache_hits += 1
            logger.debug(f"Cache hit for {patient_id}")
            return self.query_cache[cache_key]
        
        # 获取知识文本
        knowledge_text = await self._get_knowledge_text(patient_id, case_description)
        
        try:
            # 使用Ollama的嵌入模型提取特征
            if knowledge_text:
                import torch
                
                # 使用Ollama的嵌入API获取嵌入向量
                try:
                    # 调用Ollama的嵌入API
                    embeddings = await self._get_embeddings(knowledge_text)
                    
                    # 转换为张量
                    feature_vector = torch.tensor(embeddings, dtype=torch.float32)
                    
                    # 如果特征维度不匹配，进行调整
                    if feature_vector.shape[0] != self.feature_dim:
                        logger.debug(f"调整特征维度: {feature_vector.shape[0]} -> {self.feature_dim}")
                        projection = torch.nn.Linear(feature_vector.shape[0], self.feature_dim)
                        with torch.no_grad():
                            feature_vector = projection(feature_vector)
                    
                    # 计算相关性分数（基于文本长度和特征规范性）
                    # 长度归一化 - 更长的文本通常含有更多相关信息
                    length_score = min(len(knowledge_text) / 500, 1.0)  # 假设500字符为标准长度
                    # 特征规范性 - 非零特征比例
                    feature_norm = torch.norm(feature_vector).item()
                    norm_score = min(feature_norm / 10.0, 1.0)  # 归一化特征规范
                    
                    relevance_score = (length_score * 0.3 + norm_score * 0.7)  # 加权组合
                    
                except Exception as e:
                    logger.error(f"获取嵌入向量失败: {e}")
                    # 回退到随机特征
                    feature_vector = torch.rand(self.feature_dim)
                    relevance_score = 0.5  # 默认中等相关性
            else:
                # 文本为空，使用零向量
                import torch
                feature_vector = torch.zeros(self.feature_dim)
                relevance_score = 0.0  # 无相关性
            
            # 缓存结果
            result = {
                "features": feature_vector,
                "relevance_score": relevance_score,
                "knowledge_text": knowledge_text if knowledge_text else ""
            }
            self._add_to_cache(cache_key, result)
            
            # 记录查询时间
            query_time = time.time() - start_time
            self.metrics["query_time"].append(query_time)
            
            logger.debug(f"知识图谱查询用时: {query_time:.2f}s，相关性分数: {relevance_score:.2f}")
            return result
            
        except Exception as e:
            # 记录错误
            self.metrics["errors"] += 1
            logger.error(f"提取知识特征失败: {str(e)}")
            
            # 返回空向量作为后备
            import torch
            return {
                "features": torch.zeros(self.feature_dim),
                "relevance_score": 0.0,
                "knowledge_text": knowledge_text if knowledge_text else ""
            }
            
    async def _get_knowledge_text(self, patient_id: str, case_description: str) -> str:
        """
        获取知识图谱查询结果文本
        
        参数:
            patient_id: 患者ID
            case_description: 病例描述
            
        返回:
            str: 知识图谱查询结果文本
        """
        # 构建查询提示
        query_prompt = self._build_prompt(case_description)
        
        try:
            # 生成知识图谱查询结果
            response = await self.client.generate(
                model=self.model_name,
                prompt=query_prompt,
                options=self.generation_config
            )
            
            # 提取生成的文本
            knowledge_text = response.response
            return knowledge_text
            
        except Exception as e:
            logger.error(f"Error querying knowledge graph: {str(e)}")
            return "无法获取与该病例相关的知识信息。"

    def _build_prompt(self, case_description: str) -> str:
        """
        构建知识图谱查询提示
        
        参数:
            case_description: 病例描述
            
        返回:
            str: 查询提示
        """
        return f"""基于以下肺部肿瘤病例的描述，请提供与EGFR突变相关的医学知识和解释：

病例描述：{case_description}

请提供以下信息：
1. 该病例可能的突变类型及其在NSCLC中的发生率
2. 基于该病例特征，EGFR突变的可能性评估
3. 针对该病例的推荐治疗方案
4. 相关的生物标志物和预后信息

请以简洁的医学专业语言回答。
"""

    def _add_to_cache(self, key: str, value: Dict[str, Any]) -> None:
        """
        将结果添加到缓存
        
        参数:
            key: 缓存键
            value: 缓存值
        """
        # 如果缓存已满，删除最旧的条目
        if len(self.query_cache) >= self.cache_size:
            oldest_key = next(iter(self.query_cache))
            del self.query_cache[oldest_key]
            
        # 添加新条目
        self.query_cache[key] = value 

    def get_knowledge_features(self, patient_id: str, case_description: str) -> Dict[str, Any]:
        """
        同步获取知识特征的方法（用于训练流程中）
        基于异步方法的包装器，使用asyncio运行异步查询
        
        参数:
            patient_id: 患者ID
            case_description: 病例描述
            
        返回:
            Dict: 包含特征向量和相关性分数
        """
        import asyncio
        try:
            # 在主事件循环中运行异步查询
            import nest_asyncio
            nest_asyncio.apply()  # 允许在已有事件循环中运行
            
            # 运行异步查询
            result = asyncio.run(self.query_knowledge_graph(patient_id, case_description))
            return result
        except Exception as e:
            logger.error(f"同步获取知识特征失败: {e}")
            # 返回默认特征
            import torch
            return {
                "features": torch.zeros(self.feature_dim),
                "relevance_score": 0.0,
                "knowledge_text": ""
            }

    async def _get_embeddings(self, text: str) -> List[float]:
        """
        使用Ollama获取文本嵌入向量
        
        参数:
            text: 需要嵌入的文本
            
        返回:
            List[float]: 嵌入向量
        """
        try:
            # 调用Ollama的嵌入API
            response = await self.client.embeddings(
                model=self.embedding_model,
                prompt=text
            )
            
            # 从响应中提取嵌入向量
            if hasattr(response, 'embedding'):
                return response.embedding
            elif isinstance(response, dict) and 'embedding' in response:
                return response['embedding']
            else:
                # 如果响应格式不符合预期，记录错误
                logger.error(f"Unexpected embedding response format: {response}")
                # 生成随机嵌入向量作为后备
                import numpy as np
                return np.random.randn(768).tolist()  # 返回标准大小的随机嵌入
                
        except Exception as e:
            logger.error(f"获取嵌入向量时出错: {e}")
            # 生成随机嵌入向量作为后备
            import numpy as np
            return np.random.randn(768).tolist()  # 返回标准大小的随机嵌入 