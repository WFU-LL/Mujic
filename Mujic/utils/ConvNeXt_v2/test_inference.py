#!/usr/bin/env python3
"""
推理测试脚本

使用方法:
    python test_inference.py --checkpoint path/to/checkpoint.pth --image path/to/image.jpg
    
或测试整个数据集:
    python test_inference.py --checkpoint path/to/checkpoint.pth --data_dir path/to/images/
"""

import os
import sys
import argparse
import glob
from pathlib import Path

# 添加当前目录到路径（如果作为独立脚本运行）
current_dir = Path(__file__).parent
if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))

import torch
from egfr_inference import EGFRClassifier


def test_single_image(classifier, image_path):
    """测试单张图片"""
    print(f"\n处理图片: {image_path}")
    
    result = classifier.predict(image_path, return_probs=True)
    
    print(f"  预测类别: {result['class_name']} (索引: {result['class']})")
    print(f"  置信度: {result['confidence']:.4f} ({result['confidence']:.2%})")
    print(f"  各类概率: {[f'{p:.4f}' for p in result['probs']]}")
    
    return result


def test_directory(classifier, data_dir, extensions=['jpg', 'jpeg', 'png', 'bmp']):
    """测试目录下所有图片"""
    image_paths = []
    for ext in extensions:
        image_paths.extend(glob.glob(os.path.join(data_dir, f'*.{ext}')))
        image_paths.extend(glob.glob(os.path.join(data_dir, f'*.{ext.upper()}')))
    
    if not image_paths:
        print(f"未找到图片文件在: {data_dir}")
        return
    
    print(f"\n找到 {len(image_paths)} 张图片")
    
    # 批量预测
    results = classifier.predict_batch(image_paths, return_probs=True)
    
    # 统计
    class_counts = {}
    for i, (path, result) in enumerate(zip(image_paths, results)):
        pred_class = result['class']
        class_counts[pred_class] = class_counts.get(pred_class, 0) + 1
        
        print(f"[{i+1}/{len(image_paths)}] {os.path.basename(path)}: "
              f"{result['class_name']} ({result['confidence']:.2%})")
    
    print("\n=== 预测统计 ===")
    for cls in sorted(class_counts.keys()):
        count = class_counts[cls]
        print(f"  Class_{cls}: {count} ({count/len(results)*100:.1f}%)")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='EGFR分类器推理测试')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='权重文件路径')
    parser.add_argument('--image', type=str, default=None,
                       help='单张图片路径')
    parser.add_argument('--data_dir', type=str, default=None,
                       help='图片目录路径')
    parser.add_argument('--device', type=str, default='cuda:0',
                       help='推理设备')
    parser.add_argument('--model_type', type=str, default='convnextv2_large',
                       choices=['convnextv2_large', 'convnextv2_huge', 'convnextv2_base'],
                       help='模型类型')
    parser.add_argument('--input_size', type=int, default=384,
                       help='输入图像尺寸')
    parser.add_argument('--num_classes', type=int, default=5,
                       help='类别数量')
    parser.add_argument('--no_head_dropout', action='store_true',
                       help='不使用head dropout（训练时未使用时设置此项）')
    
    args = parser.parse_args()
    
    if not args.image and not args.data_dir:
        print("错误: 请指定 --image 或 --data_dir")
        sys.exit(1)
    
    print("=" * 60)
    print("EGFR 病理图像分类推理")
    print("=" * 60)
    print(f"权重文件: {args.checkpoint}")
    print(f"模型类型: {args.model_type}")
    print(f"输入尺寸: {args.input_size}")
    print(f"设备: {args.device}")
    
    # 初始化分类器
    classifier = EGFRClassifier(
        checkpoint_path=args.checkpoint,
        model_type=args.model_type,
        num_classes=args.num_classes,
        input_size=args.input_size,
        device=args.device,
        use_head_dropout=not args.no_head_dropout,
        head_dropout_rate=0.4
    )
    
    # 执行推理
    if args.image:
        test_single_image(classifier, args.image)
    elif args.data_dir:
        test_directory(classifier, args.data_dir)
    
    print("\n推理完成!")


if __name__ == '__main__':
    main()

