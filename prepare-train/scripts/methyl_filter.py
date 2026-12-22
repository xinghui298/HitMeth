#!/usr/bin/env python3
"""
甲基化数据筛选脚本
支持选定模式和反选模式，可基于染色体区域、甲基化分数、支持条数、否决条数和总条数进行筛选
"""

import argparse
import sys
import gzip
from typing import List, Tuple, Dict

def parse_region_args(region_args: List[str]) -> Dict[str, List[Tuple[int, int]]]:
    """
    解析区域参数，返回染色体到区域列表的映射
    格式: [chrom, start, end, chrom, start, end, ...]
    """
    regions = {}
    
    i = 0
    while i < len(region_args):
        chrom = region_args[i]
        i += 1
        
        # 如果没有指定区域，则使用整个染色体
        if i >= len(region_args) or region_args[i].startswith('chr'):
            if chrom not in regions:
                regions[chrom] = []
            continue
        
        # 解析起始和结束位置
        try:
            start = int(region_args[i])
            end = int(region_args[i+1])
            i += 2
            
            if chrom not in regions:
                regions[chrom] = []
            regions[chrom].append((start, end))
        except (ValueError, IndexError):
            # 如果解析失败，则使用整个染色体
            if chrom not in regions:
                regions[chrom] = []
    
    return regions

def in_region(position: int, regions: List[Tuple[int, int]]) -> bool:
    """检查位置是否在任一区域内"""
    if not regions:  # 空列表表示整个染色体
        return True
    
    for start, end in regions:
        if start <= position < end:
            return True
    return False

def parse_methylation_data(line: str) -> Tuple[str, int, int, float, int, int]:
    """解析甲基化数据行"""
    parts = line.strip().split('\t')
    if len(parts) < 6:
        raise ValueError(f"无效的数据行: {line}")
    
    chrom = parts[0]
    start = int(parts[1])
    end = int(parts[2])
    
    # 解析甲基化分数（可能包含百分比符号）
    meth_score_str = parts[3]
    if '%' in meth_score_str:
        meth_score = float(meth_score_str.rstrip('%'))
    else:
        meth_score = float(meth_score_str)
    
    meth_count = int(parts[4])
    unmeth_count = int(parts[5])
    
    return chrom, start, end, meth_score, meth_count, unmeth_count

def open_file(filename: str, mode: str):
    """根据文件扩展名自动选择打开方式"""
    if filename.endswith('.gz'):
        return gzip.open(filename, mode + 't')  # 文本模式
    else:
        return open(filename, mode)

def main():
    parser = argparse.ArgumentParser(
        description='甲基化数据筛选工具',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
使用示例:
  # 选定模式: 提取chr1和chr2的指定区域
  python methyl_filter.py --input input.txt --output output.txt --include chr1 10000 50000 chr2 20000 80000
  
  # 反选模式: 排除指定区域
  python methyl_filter.py --input input.txt --output output.txt --exclude chr1 10000 50000
  
  # 筛选甲基化分数
  python methyl_filter.py --input input.txt --output output.txt --include chr1 --min-meth 90 --max-meth 100
  
  # 筛选支持条数和否决条数
  python methyl_filter.py --input input.txt --output output.txt --include chr1 --min-support 10 --max-oppose 5
  
  # 筛选总条数
  python methyl_filter.py --input input.txt --output output.txt --include chr1 --min-total 20 --max-total 100
  
  # 组合筛选条件
  python methyl_filter.py --input input.txt --output output.txt --include chr1 chr2 --min-meth 80 --min-support 5 --max-oppose 3 --min-total 10
        '''
    )
    
    # 必需参数
    parser.add_argument('--input', '-i', required=True, help='输入文件路径')
    parser.add_argument('--output', '-o', required=True, help='输出文件路径')
    
    # 模式选择（互斥）
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--include', nargs='+', metavar='REGION',
                      help='选定模式: 染色体和区域列表 [chrom [start end] ...]')
    group.add_argument('--exclude', nargs='+', metavar='REGION',
                      help='反选模式: 要排除的染色体和区域列表 [chrom [start end] ...]')
    
    # 甲基化分数筛选
    parser.add_argument('--min-meth', type=float, help='最小甲基化分数')
    parser.add_argument('--max-meth', type=float, help='最大甲基化分数')
    
    # 支持条数筛选
    parser.add_argument('--min-support', type=int, help='最小支持甲基化条数')
    parser.add_argument('--max-support', type=int, help='最大支持甲基化条数')
    
    # 否决条数筛选
    parser.add_argument('--min-oppose', type=int, help='最小否决甲基化条数')
    parser.add_argument('--max-oppose', type=int, help='最大否决甲基化条数')
    
    # 新增：总条数筛选
    parser.add_argument('--min-total', type=int, help='最小总条数（支持条数 + 否决条数）')
    parser.add_argument('--max-total', type=int, help='最大总条数（支持条数 + 否决条数）')
    
    args = parser.parse_args()
    
    # 解析区域参数
    if args.include:
        regions = parse_region_args(args.include)
        mode = 'include'
    else:
        regions = parse_region_args(args.exclude)
        mode = 'exclude'
    
    print(f"输入文件: {args.input}")
    print(f"输出文件: {args.output}")
    print(f"模式: {mode}")
    print(f"区域筛选条件:")
    for chrom, chrom_regions in regions.items():
        if chrom_regions:
            for start, end in chrom_regions:
                print(f"  {chrom}:{start}-{end}")
        else:
            print(f"  {chrom}: 整个染色体")
    
    # 显示其他筛选条件
    filter_conditions = []
    if args.min_meth is not None:
        filter_conditions.append(f"甲基化分数 ≥ {args.min_meth}")
    if args.max_meth is not None:
        filter_conditions.append(f"甲基化分数 ≤ {args.max_meth}")
    if args.min_support is not None:
        filter_conditions.append(f"支持条数 ≥ {args.min_support}")
    if args.max_support is not None:
        filter_conditions.append(f"支持条数 ≤ {args.max_support}")
    if args.min_oppose is not None:
        filter_conditions.append(f"否决条数 ≥ {args.min_oppose}")
    if args.max_oppose is not None:
        filter_conditions.append(f"否决条数 ≤ {args.max_oppose}")
    # 新增：总条数筛选条件
    if args.min_total is not None:
        filter_conditions.append(f"总条数 ≥ {args.min_total}")
    if args.max_total is not None:
        filter_conditions.append(f"总条数 ≤ {args.max_total}")
    
    if filter_conditions:
        print("其他筛选条件:")
        for condition in filter_conditions:
            print(f"  {condition}")
    
    # 处理文件
    input_count = 0
    output_count = 0
    
    try:
        with open_file(args.input, 'r') as infile, open_file(args.output, 'w') as outfile:
            for line in infile:
                input_count += 1
                
                # 跳过空行
                if not line.strip():
                    continue
                
                try:
                    chrom, start, end, meth_score, meth_count, unmeth_count = parse_methylation_data(line)
                except (ValueError, IndexError) as e:
                    print(f"警告: 跳过无效行 {input_count}: {e}")
                    continue
                
                # 计算总条数
                total_count = meth_count + unmeth_count
                
                # 区域筛选
                region_match = False
                if chrom in regions:
                    region_match = in_region(start, regions[chrom])
                
                if mode == 'include':
                    # 选定模式: 只在指定区域内才保留
                    if chrom not in regions and regions:  
                        # 如果指定了区域但当前染色体不在列表中，跳过
                        continue
                    if regions and not region_match:
                        # 如果在区域内检查但不在任何区域内，跳过
                        continue
                else:
                    # 反选模式: 在排除区域内则跳过
                    if region_match:
                        continue
                
                # 甲基化分数筛选
                if args.min_meth is not None and meth_score < args.min_meth:
                    continue
                if args.max_meth is not None and meth_score > args.max_meth:
                    continue
                
                # 支持条数筛选
                if args.min_support is not None and meth_count < args.min_support:
                    continue
                if args.max_support is not None and meth_count > args.max_support:
                    continue
                
                # 否决条数筛选
                if args.min_oppose is not None and unmeth_count < args.min_oppose:
                    continue
                if args.max_oppose is not None and unmeth_count > args.max_oppose:
                    continue
                
                # 新增：总条数筛选
                if args.min_total is not None and total_count < args.min_total:
                    continue
                if args.max_total is not None and total_count > args.max_total:
                    continue
                
                # 通过所有筛选，写入输出文件
                outfile.write(line)
                output_count += 1
        
        print(f"\n处理完成!")
        print(f"输入文件行数: {input_count}")
        print(f"输出文件行数: {output_count}")
        print(f"筛选保留比例: {output_count/input_count*100:.2f}%" if input_count > 0 else "N/A")
        
    except FileNotFoundError:
        print(f"错误: 找不到输入文件 {args.input}")
        sys.exit(1)
    except Exception as e:
        print(f"错误: {e}")
        sys.exit(1)

if __name__ == '__main__':
    main()
