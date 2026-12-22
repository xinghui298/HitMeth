#!/usr/bin/env python3
"""
标签添加器 - 根据亚硫酸盐数据为特征文件添加连续浮点标签（甲基化比例）
修复：正确处理特征中的 methyl_ratio 列，使用 bisulfite 的 methyl_ratio 作为标签
"""

import argparse
import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class LabelAdder:
    def __init__(self, min_depth: int = 0):
        self.min_depth = min_depth

    def load_bisulfite_data_fast(self, bisulfite_path: str) -> pd.DataFrame:
        print(f"[{datetime.now()}] 快速加载亚硫酸盐数据...")
        file_size = os.path.getsize(bisulfite_path) / (1024 * 1024)
        print(f"[{datetime.now()}] 亚硫酸盐文件大小: {file_size:.2f} MB")

        dtypes = {
            0: 'category',
            1: 'int32',
            3: 'float32',
            4: 'int32',
            5: 'int32'
        }
        bisulfite_df = pd.read_csv(
            bisulfite_path, 
            sep='\t', 
            header=None,
            usecols=[0, 1, 3, 4, 5],
            names=['chrom', 'pos', 'methyl_percent', 'support', 'oppose'],
            dtype=dtypes,
            engine='c',
            memory_map=True
        )
        print(f"[{datetime.now()}] 原始数据加载完成，总行数: {len(bisulfite_df):,}")
        bisulfite_df['total_depth'] = bisulfite_df['support'] + bisulfite_df['oppose']
        if self.min_depth > 0:
            initial_count = len(bisulfite_df)
            bisulfite_df = bisulfite_df[bisulfite_df['total_depth'] >= self.min_depth].copy()
            print(f"[{datetime.now()}] 过滤掉 {initial_count - len(bisulfite_df):,} 个低深度位点 (深度 < {self.min_depth})")
        bisulfite_df['methyl_ratio'] = bisulfite_df['methyl_percent'] / 100.0
        bisulfite_df = bisulfite_df[['chrom', 'pos', 'methyl_ratio']].copy()
        print(f"[{datetime.now()}] 亚硫酸盐数据处理完成，有效位点数: {len(bisulfite_df):,}")
        return bisulfite_df

    def load_features_data(self, features_path: str) -> pd.DataFrame:
        print(f"[{datetime.now()}] 加载特征数据...")
        sample_df = pd.read_csv(features_path, nrows=5)
        all_columns = sample_df.columns.tolist()
        print(f"[{datetime.now()}] 特征文件列: {all_columns}")
        features_df = pd.read_csv(features_path)
        if 'label' not in features_df.columns:
            features_df['label'] = '.'
        print(f"[{datetime.now()}] 特征数据加载完成，总位点数: {len(features_df):,}")
        return features_df

    def add_labels_fast(self, features_df: pd.DataFrame, bisulfite_df: pd.DataFrame) -> pd.DataFrame:
        print(f"[{datetime.now()}] 开始合并数据分配标签...")
        features_df['chrom'] = features_df['chrom'].astype(str)
        features_df['pos'] = features_df['pos'].astype(np.int32)
        bisulfite_df['chrom'] = bisulfite_df['chrom'].astype(str)
        bisulfite_df['pos'] = bisulfite_df['pos'].astype(np.int32)

        # 左连接，左侧特征保留所有列，右侧的甲基化比例列名为 'methyl_ratio'（左侧无同名列，无后缀）
        merged_df = pd.merge(
            features_df,
            bisulfite_df[['chrom', 'pos', 'methyl_ratio']],
            on=['chrom', 'pos'],
            how='left'
        )
        print(f"[{datetime.now()}] 合并完成，分配浮点标签...")

        # 使用 'methyl_ratio' 列作为标签
        has_value = merged_df['methyl_ratio'].notna()
        merged_df.loc[has_value, 'label'] = merged_df.loc[has_value, 'methyl_ratio'].astype(float)
        # 无值保留原 label（默认为 '.'）

        # 删除临时列 'methyl_ratio'（因为特征中没有此列，且已存入 label）
        merged_df = merged_df.drop(columns=['methyl_ratio'])

        # 确保 label 列类型正确
        merged_df['label'] = merged_df['label'].astype(object)
        merged_df['label'] = merged_df['label'].fillna('.')
        merged_df.loc[merged_df['label'] == '.', 'label'] = '.'

        print(f"[{datetime.now()}] 标签分配完成")
        return merged_df

    def add_labels_chunked(self, features_path: str, bisulfite_path: str, 
                          chunk_size: int = 100000) -> pd.DataFrame:
        print(f"[{datetime.now()}] 使用分块处理模式...")
        bisulfite_df = self.load_bisulfite_data_fast(bisulfite_path)
        bisulfite_dict = {}
        for idx, row in bisulfite_df.iterrows():
            key = (str(row['chrom']), int(row['pos']))
            bisulfite_dict[key] = row['methyl_ratio']
        del bisulfite_df

        print(f"[{datetime.now()}] 分块读取特征数据...")
        results = []
        total_chunks = 0
        for chunk in pd.read_csv(features_path, chunksize=chunk_size):
            total_chunks += 1
            if 'label' not in chunk.columns:
                chunk['label'] = '.'
            # 收集亚硫酸盐标签
            ratios = []
            for idx, row in chunk.iterrows():
                key = (str(row['chrom']), int(row['pos']))
                ratios.append(bisulfite_dict.get(key, np.nan))
            ratio_array = np.array(ratios, dtype=np.float32)
            has_value = ~np.isnan(ratio_array)
            chunk.loc[has_value, 'label'] = ratio_array[has_value].astype(float)
            # 确保 label 列类型正确
            chunk['label'] = chunk['label'].astype(object)
            chunk['label'] = chunk['label'].fillna('.')
            results.append(chunk)
            if total_chunks % 10 == 0:
                print(f"[{datetime.now()}] 已处理 {total_chunks} 个块，累计行数: {total_chunks * chunk_size:,}")
        merged_df = pd.concat(results, ignore_index=True)
        return merged_df

    def add_labels(self, features_path: str, bisulfite_path: str, 
                   memory_efficient: bool = False) -> pd.DataFrame:
        if memory_efficient:
            return self.add_labels_chunked(features_path, bisulfite_path)
        else:
            try:
                features_df = self.load_features_data(features_path)
                bisulfite_df = self.load_bisulfite_data_fast(bisulfite_path)
                return self.add_labels_fast(features_df, bisulfite_df)
            except MemoryError:
                print(f"[{datetime.now()}] 内存不足，切换到分块处理模式...")
                return self.add_labels_chunked(features_path, bisulfite_path)

    def print_label_statistics(self, features_df: pd.DataFrame):
        total_count = len(features_df)
        valid_mask = features_df['label'] != '.'
        valid_labels = features_df.loc[valid_mask, 'label'].astype(float)
        valid_count = len(valid_labels)
        placeholder_count = total_count - valid_count
        print("\n" + "="*60)
        print("标签分配统计 (浮点比例: methyl_percent/100):")
        print("="*60)
        print(f"总位点数: {total_count:,}")
        print(f"有效标签数: {valid_count:,} ({valid_count/total_count*100:.1f}%)")
        if valid_count > 0:
            print(f"标签均值: {valid_labels.mean():.6f}")
            print(f"标签标准差: {valid_labels.std():.6f}")
            print(f"标签范围: [{valid_labels.min():.6f}, {valid_labels.max():.6f}]")
        print(f"占位符 '.' 数量: {placeholder_count:,} ({placeholder_count/total_count*100:.1f}%)")
        print("="*60)

    def save_labeled_features(self, features_df: pd.DataFrame, output_path: str):
        print(f"[{datetime.now()}] 保存带标签的特征数据到 {output_path}...")
        output_dir = os.path.dirname(os.path.abspath(output_path))
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        # 确保 label 列为字符串，占位符 '.' 正确
        if 'label' in features_df.columns:
            features_df['label'] = features_df['label'].astype(str)
            features_df['label'] = features_df['label'].replace(['nan', ''], '.')
            features_df['label'] = features_df['label'].fillna('.')
        features_df.to_csv(output_path, index=False, na_rep='.')
        file_size = os.path.getsize(output_path) / (1024 * 1024)
        print(f"[{datetime.now()}] 保存完成，文件大小: {file_size:.2f} MB")

def main():
    parser = argparse.ArgumentParser(description='为特征文件添加连续甲基化比例标签（0-1浮点数）')
    parser.add_argument('--features', '-f', required=True, help='特征文件路径')
    parser.add_argument('--bisulfite', '-b', required=True, help='亚硫酸盐数据文件路径')
    parser.add_argument('--output', '-o', required=True, help='输出文件路径')
    parser.add_argument('--min-depth', '-d', type=int, default=10,
                       help='最小深度要求（默认: 10）')
    parser.add_argument('--memory-efficient', '-m', action='store_true',
                       help='使用内存高效模式（分块处理）')
    parser.add_argument('--chunk-size', type=int, default=100000,
                       help='分块大小（仅内存高效模式使用，默认: 100000）')
    args = parser.parse_args()

    print(f"初始化标签添加器，最小深度={args.min_depth} (标签为连续浮点比例)")
    adder = LabelAdder(min_depth=args.min_depth)

    try:
        if args.memory_efficient:
            labeled_features = adder.add_labels_chunked(
                features_path=args.features,
                bisulfite_path=args.bisulfite,
                chunk_size=args.chunk_size
            )
        else:
            labeled_features = adder.add_labels(
                features_path=args.features,
                bisulfite_path=args.bisulfite
            )
        adder.save_labeled_features(labeled_features, args.output)
        adder.print_label_statistics(labeled_features)
    except Exception as e:
        print(f"处理过程中出错: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()