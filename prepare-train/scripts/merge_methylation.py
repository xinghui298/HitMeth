#!/usr/bin/env python3
import argparse
import os
import sys
import tempfile
import random
from collections import defaultdict
from heapq import merge

def get_chromosome_key(chrom):
    """将染色体名称转换为排序键"""
    if chrom.startswith('chr'):
        chrom_num = chrom[3:]
    else:
        chrom_num = chrom
    
    if chrom_num == 'X':
        return (100, 'X')
    elif chrom_num == 'Y':
        return (101, 'Y')
    elif chrom_num == 'M' or chrom_num == 'MT':
        return (102, 'M')
    elif not chrom_num.isdigit():
        return (200, chrom_num)
    else:
        return (int(chrom_num), chrom_num)

def merge_and_sort_methylation_files(methylated_file, unmethylated_file, output_file, temp_dir=None):
    """合并两个甲基化文件并按染色体和位置排序（外部排序方式）"""
    if temp_dir is None:
        temp_dir = tempfile.gettempdir()
    
    print(f"Merging and sorting methylation data (external)...")
    print(f"  Methylated file: {methylated_file}")
    print(f"  Unmethylated file: {unmethylated_file}")
    print(f"  Output file: {output_file}")
    print(f"  Temp directory: {temp_dir}")
    
    stats = {'methylated_count': 0, 'unmethylated_count': 0}
    chromosome_files = defaultdict(list)
    
    # 处理甲基化文件
    with open(methylated_file, 'r') as f:
        for line_num, line in enumerate(f, 1):
            fields = line.strip().split('\t')
            if len(fields) < 2:
                continue
            chrom = fields[0]
            start_pos = int(fields[1])
            if not chromosome_files[chrom]:
                temp_file = tempfile.NamedTemporaryFile(mode='w', dir=temp_dir, delete=False, suffix=f'_{chrom}.tmp')
                chromosome_files[chrom] = [temp_file, []]
            chromosome_files[chrom][1].append((start_pos, line.strip()))
            stats['methylated_count'] += 1
            if line_num % 1000000 == 0:
                print(f"  Processed {line_num:,} lines from methylated file")
    
    # 处理非甲基化文件
    with open(unmethylated_file, 'r') as f:
        for line_num, line in enumerate(f, 1):
            fields = line.strip().split('\t')
            if len(fields) < 2:
                continue
            chrom = fields[0]
            start_pos = int(fields[1])
            if not chromosome_files[chrom]:
                temp_file = tempfile.NamedTemporaryFile(mode='w', dir=temp_dir, delete=False, suffix=f'_{chrom}.tmp')
                chromosome_files[chrom] = [temp_file, []]
            chromosome_files[chrom][1].append((start_pos, line.strip()))
            stats['unmethylated_count'] += 1
            if line_num % 1000000 == 0:
                print(f"  Processed {line_num:,} lines from unmethylated file")
    
    # 对每个染色体的数据进行排序并写入临时文件
    print("Sorting each chromosome...")
    sorted_chromosome_files = {}
    for chrom, (temp_file, data_list) in chromosome_files.items():
        data_list.sort(key=lambda x: x[0])
        for start_pos, line in data_list:
            temp_file.write(line + '\n')
        temp_file.flush()
        sorted_chromosome_files[chrom] = temp_file.name
        temp_file.close()
    
    # 按染色体顺序合并输出
    print("Merging chromosomes in order...")
    chromosomes_sorted = sorted(chromosome_files.keys(), key=get_chromosome_key)
    with open(output_file, 'w') as out_f:
        for chrom in chromosomes_sorted:
            temp_filename = sorted_chromosome_files[chrom]
            with open(temp_filename, 'r') as temp_f:
                for line in temp_f:
                    out_f.write(line)
            os.unlink(temp_filename)
            print(f"  Processed chromosome {chrom}")
    
    total = stats['methylated_count'] + stats['unmethylated_count']
    print(f"\nSort completed! Total records: {total:,}")

def merge_and_sort_simple(methylated_file, unmethylated_file, output_file):
    """合并两个甲基化文件并按染色体和位置排序（内存方式）"""
    print("Using simple in-memory sort...")
    all_data = []
    
    with open(methylated_file, 'r') as f:
        for line in f:
            fields = line.strip().split('\t')
            if len(fields) >= 2:
                all_data.append((fields[0], int(fields[1]), line.strip()))
    with open(unmethylated_file, 'r') as f:
        for line in f:
            fields = line.strip().split('\t')
            if len(fields) >= 2:
                all_data.append((fields[0], int(fields[1]), line.strip()))
    
    print(f"Total records in memory: {len(all_data):,}")
    print("Sorting...")
    all_data.sort(key=lambda x: (get_chromosome_key(x[0]), x[1]))
    
    with open(output_file, 'w') as out_f:
        for chrom, pos, line in all_data:
            out_f.write(line + '\n')
    
    print(f"Sort completed! Output: {output_file}")

def merge_and_shuffle_files(methylated_file, unmethylated_file, output_file, simple_hint=False):
    """合并两个文件并随机打乱（内存方式）"""
    print("Using random shuffle (in-memory)...")
    all_lines = []
    
    # 读取甲基化文件
    with open(methylated_file, 'r') as f:
        for line in f:
            all_lines.append(line.strip())
    # 读取非甲基化文件
    with open(unmethylated_file, 'r') as f:
        for line in f:
            all_lines.append(line.strip())
    
    total_lines = len(all_lines)
    print(f"Total lines read: {total_lines:,}")
    
    # 警告大数据量
    if total_lines > 10_000_000:
        print("WARNING: Large number of lines, shuffling may consume significant memory.")
        print("Consider using --sort if memory issues occur.")
    
    print("Shuffling...")
    random.shuffle(all_lines)
    
    with open(output_file, 'w') as f:
        for line in all_lines:
            f.write(line + '\n')
    
    print(f"Shuffling completed. Output written to {output_file}")

def main():
    parser = argparse.ArgumentParser(description='Merge methylation data files (default: random shuffle)')
    parser.add_argument('--methylated', required=True, help='Methylated BED file')
    parser.add_argument('--unmethylated', required=True, help='Unmethylated BED file')
    parser.add_argument('--output', required=True, help='Output merged BED file')
    parser.add_argument('--temp-dir', help='Temporary directory for sorting (only used with --sort)')
    parser.add_argument('--simple', action='store_true', help='Use simple in-memory sorting (only with --sort)')
    parser.add_argument('--sort', action='store_true', help='Sort output by chromosome and position (default: random shuffle)')
    
    args = parser.parse_args()
    
    # 检查输入文件
    for f in [args.methylated, args.unmethylated]:
        if not os.path.exists(f):
            print(f"Error: File {f} does not exist!")
            return 1
    
    # 创建输出目录
    out_dir = os.path.dirname(args.output)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    
    try:
        if args.sort:
            # 执行排序合并
            print("Sort mode enabled.")
            if args.simple:
                merge_and_sort_simple(args.methylated, args.unmethylated, args.output)
            else:
                merge_and_sort_methylation_files(args.methylated, args.unmethylated, args.output, args.temp_dir)
        else:
            # 默认：随机打乱合并
            print("Shuffle mode enabled (default).")
            merge_and_shuffle_files(args.methylated, args.unmethylated, args.output, args.simple)
        
        # 验证输出行数
        print("\nVerifying output...")
        out_lines = sum(1 for _ in open(args.output))
        met_lines = sum(1 for _ in open(args.methylated))
        unmet_lines = sum(1 for _ in open(args.unmethylated))
        expected = met_lines + unmet_lines
        
        print(f"  Methylated input: {met_lines:,}")
        print(f"  Unmethylated input: {unmet_lines:,}")
        print(f"  Merged output: {out_lines:,}")
        
        if out_lines != expected:
            print(f"  WARNING: Line count mismatch! Expected {expected:,}, got {out_lines:,}")
        else:
            print(f"  SUCCESS: All lines preserved!")
        
        # 排序模式下额外检查顺序
        if args.sort:
            print("\nChecking sort order...")
            prev_chrom = None
            prev_pos = -1
            correct = True
            with open(args.output, 'r') as f:
                for i, line in enumerate(f):
                    if i >= 100000:
                        break
                    fields = line.strip().split('\t')
                    if len(fields) >= 2:
                        chrom = fields[0]
                        pos = int(fields[1])
                        if prev_chrom is not None:
                            ckey = get_chromosome_key(chrom)
                            pkey = get_chromosome_key(prev_chrom)
                            if ckey < pkey or (chrom == prev_chrom and pos < prev_pos):
                                print(f"  ERROR: Order incorrect at line {i+1}")
                                correct = False
                                break
                        prev_chrom, prev_pos = chrom, pos
            if correct:
                print("  SUCCESS: File is correctly sorted!")
    
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())