#!/usr/bin/env python3
"""
精确抽样加标签（两遍扫描，内存安全）
使用随机索引集合，确保输出数量精确等于目标值。
加入写入缓冲池，减少I/O。
"""
import argparse
import random
import sys

# 缓冲池大小
BUFFER_SIZE = 10000

def count_lines_by_chrom(input_file, train_chr_set, valid_chr_set):
    """第一遍扫描：分别统计 train 和 valid 组的行数"""
    train_total = 0
    valid_total = 0
    with open(input_file, 'r') as f:
        for line in f:
            chrom = line.split('\t')[0]
            if chrom in train_chr_set:
                train_total += 1
            elif chrom in valid_chr_set:
                valid_total += 1
    return train_total, valid_total

def sample_indices(total, k, seed):
    """生成随机索引集合。若 k 为 None 或 -1 或 >= total，则返回 None（表示保留全部）"""
    if k is None or k < 0 or k >= total:
        return None
    rng = random.Random(seed)
    return set(rng.sample(range(total), k))

def flush_buffer(buffer, out_file):
    """将缓冲列表写入文件并清空"""
    if buffer:
        out_file.write(''.join(buffer))
        buffer.clear()

def write_sampled(input_file, output_train, output_valid,
                  train_chr_set, valid_chr_set,
                  train_set, valid_set, label):
    """第二遍扫描：根据索引集合决定是否输出，并添加标签，使用缓冲池批量写入"""
    with open(output_train, 'w') as out_train, open(output_valid, 'w') as out_valid:
        train_buffer = []
        valid_buffer = []
        
        with open(input_file, 'r') as f:
            train_count = 0
            valid_count = 0
            for line in f:
                chrom = line.split('\t')[0]
                if chrom in train_chr_set:
                    if train_set is None or train_count in train_set:
                        train_buffer.append(f"{line.rstrip()}\t{label}\n")
                        if len(train_buffer) >= BUFFER_SIZE:
                            flush_buffer(train_buffer, out_train)
                    train_count += 1
                elif chrom in valid_chr_set:
                    if valid_set is None or valid_count in valid_set:
                        valid_buffer.append(f"{line.rstrip()}\t{label}\n")
                        if len(valid_buffer) >= BUFFER_SIZE:
                            flush_buffer(valid_buffer, out_valid)
                    valid_count += 1
        
        # 写入剩余缓冲
        flush_buffer(train_buffer, out_train)
        flush_buffer(valid_buffer, out_valid)

def main():
    parser = argparse.ArgumentParser(description='精确抽样加标签，内存安全，带缓冲池')
    parser.add_argument('--input', required=True)
    parser.add_argument('--label', type=int, required=True)
    parser.add_argument('--train-chr', nargs='+', required=True)
    parser.add_argument('--valid-chr', nargs='+', required=True)
    parser.add_argument('--train-n', type=int, required=True,
                        help='目标抽样数量，-1 表示保留全部')
    parser.add_argument('--valid-n', type=int, required=True,
                        help='目标抽样数量，-1 表示保留全部')
    parser.add_argument('--output-train', required=True)
    parser.add_argument('--output-valid', required=True)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    train_chr_set = set(args.train_chr)
    valid_chr_set = set(args.valid_chr)

    # 第一遍：统计各组的行数
    train_total, valid_total = count_lines_by_chrom(args.input, train_chr_set, valid_chr_set)

    train_k = None if args.train_n == -1 else args.train_n
    valid_k = None if args.valid_n == -1 else args.valid_n

    train_set = sample_indices(train_total, train_k, args.seed)
    valid_set = sample_indices(valid_total, valid_k, args.seed + 1)

    write_sampled(args.input, args.output_train, args.output_valid,
                  train_chr_set, valid_chr_set,
                  train_set, valid_set, args.label)

if __name__ == '__main__':
    main()