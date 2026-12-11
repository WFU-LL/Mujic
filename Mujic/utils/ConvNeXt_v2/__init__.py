"""
EGFR 病理图像分类推理包

使用方法:
    from usedcode import EGFRClassifier
    
    classifier = EGFRClassifier(
        checkpoint_path='path/to/checkpoint-best.pth',
        device='cuda:0'
    )
    
    result = classifier.predict('image.jpg')
"""

from .egfr_inference import EGFRClassifier, load_classifier, quick_predict
from .convnextv2_model import convnextv2_large, convnextv2_huge, convnextv2_base, ConvNeXtV2

__all__ = [
    'EGFRClassifier',
    'load_classifier', 
    'quick_predict',
    'ConvNeXtV2',
    'convnextv2_large',
    'convnextv2_huge',
    'convnextv2_base'
]

__version__ = '1.0.0'

