#!/usr/bin/env python3
"""
类别平衡采样器
实现基于有效数据的平衡采样策略
"""

import torch
import numpy as np
from torch.utils.data import Sampler
from collections import Counter
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)

class ValidDataBalancedSampler(Sampler):
    """
    基于有效数据的平衡采样器
    - 确保每个类别在每个epoch中都有相似的采样数量
    - 通过重复采样少数类来平衡数据
    - 只使用真实存在的图像数据
    """
    
    def __init__(
        self,
        labels: List[int],
        valid_indices: List[int],
        samples_per_class: Optional[int] = None
    ):
        """
        初始化采样器
        
        Args:
            labels: 所有样本的标签列表
            valid_indices: 有效样本的索引列表
            samples_per_class: 每个类别的采样数量，如果为None则使用最大类别的数量
        """
        super().__init__(None)
        
        self.labels = labels
        self.valid_indices = valid_indices
        
        # 按类别分组有效索引
        self.indices_by_class = {}
        for idx in valid_indices:
            label = labels[idx]
            if label not in self.indices_by_class:
                self.indices_by_class[label] = []
            self.indices_by_class[label].append(idx)
        
        # 计算每个类别的有效样本数
        self.class_counts = {
            class_id: len(indices) 
            for class_id, indices in self.indices_by_class.items()
        }
        
        # 设置每个类别的采样数量
        if samples_per_class is None:
            # 使用最大类别的数量，但限制在合理范围内
            max_count = max(self.class_counts.values())
            self.samples_per_class = min(max_count, 1000)  # 最多1000个样本/类
        else:
            self.samples_per_class = samples_per_class
        
        # 计算总采样数量
        self.num_samples = len(self.indices_by_class) * self.samples_per_class
        
        logger.info(f"🎯 ValidDataBalancedSampler 初始化完成")
        logger.info(f"   类别数量: {len(self.indices_by_class)}")
        logger.info(f"   每类采样数: {self.samples_per_class}")
        logger.info(f"   总采样数: {self.num_samples}")
        logger.info(f"   各类有效样本数: {self.class_counts}")
    
    def __iter__(self):
        """生成采样索引"""
        sampled_indices = []
        
        for class_id, class_indices in self.indices_by_class.items():
            available_count = len(class_indices)
            target_count = self.samples_per_class
            
            if target_count <= available_count:
                # 随机选择子集
                selected = np.random.choice(
                    class_indices, 
                    size=target_count, 
                    replace=False
                ).tolist()
            else:
                # 需要重复采样
                selected = np.random.choice(
                    class_indices, 
                    size=target_count, 
                    replace=True
                ).tolist()
            
            sampled_indices.extend(selected)
        
        # 随机打乱顺序
        np.random.shuffle(sampled_indices)
        
        return iter(sampled_indices)
    
    def __len__(self):
        return self.num_samples
    
    def get_class_distribution(self) -> Dict[str, Dict[int, int]]:
        """获取类别分布信息"""
        return {
            "valid_counts": self.class_counts,
            "samples_per_class": self.samples_per_class,
            "total_samples": self.num_samples
        }

# 为了兼容性，创建别名
SimpleBalancedSampler = ValidDataBalancedSampler