#!/usr/bin/env python3
"""
合并多个 .pt 特征文件，并全局打乱样本顺序
用法: python merge_pt.py --inputs file1.pt file2.pt ... --output merged.pt --seed 42
"""

import argparse
import torch
from pathlib import Path
from tqdm import tqdm
import glob

def merge_pt_files(input_paths, output_path, seed=42):
    if len(input_paths) == 0:
        raise ValueError("至少指定一个输入文件")

    # 固定随机种子，保证打乱结果可复现
    torch.manual_seed(seed)
    print(f"使用随机种子: {seed}")

    X_list = []
    y_list = []

    for path in tqdm(input_paths, desc="加载文件"):
        data = torch.load(path, map_location='cpu')
        if 'X' not in data or 'y' not in data:
            raise ValueError(f"{path} 缺少 'X' 或 'y' 键")
        X_list.append(data['X'])
        y_list.append(data['y'])

    # 维度一致性检查
    if len(set(x.shape[1:] for x in X_list)) != 1:
        raise ValueError("各文件的 X 特征维度不一致")
    if len(set(y.shape[1:] for y in y_list)) != 1:
        raise ValueError("各文件的 y 维度不一致")

    # 沿样本轴拼接
    X_merged = torch.cat(X_list, dim=0)
    y_merged = torch.cat(y_list, dim=0)

    print(f"合并前: X形状 {X_merged.shape}, y形状 {y_merged.shape}")

    # ===== 全局打乱 =====
    num_samples = X_merged.size(0)
    indices = torch.randperm(num_samples)   # 生成随机排列索引
    X_merged = X_merged[indices]
    y_merged = y_merged[indices]
    print(f"已打乱样本顺序，前5个标签: {y_merged[:5].tolist()}")

    # 保存
    torch.save({'X': X_merged, 'y': y_merged}, output_path)
    print(f"保存到 {output_path} (打乱后 X形状 {X_merged.shape}, y形状 {y_merged.shape})")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="合并多个 .pt 特征文件并全局打乱")
    parser.add_argument('--inputs', '-i', nargs='+', required=True,
                        help='输入 .pt 文件列表（支持通配符）')
    parser.add_argument('--output', '-o', required=True, help='输出 .pt 文件路径')
    parser.add_argument('--seed', type=int, default=42, help='随机种子，用于打乱')
    args = parser.parse_args()

    # 展开通配符
    input_files = []
    for pattern in args.inputs:
        expanded = glob.glob(pattern)
        if expanded:
            input_files.extend(expanded)
        else:
            input_files.append(pattern)

    input_files = sorted(set(input_files))
    for f in input_files:
        if not Path(f).exists():
            raise FileNotFoundError(f"文件不存在: {f}")

    print(f"将合并 {len(input_files)} 个文件:")
    for f in input_files:
        print(f"  {f}")

    merge_pt_files(input_files, args.output, args.seed)