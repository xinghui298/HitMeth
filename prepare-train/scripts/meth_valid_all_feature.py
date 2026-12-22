#!/usr/bin/env python3
import argparse
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from collections import defaultdict
import time
import sys

class MethylationProcessor:
    def __init__(self, ref_file, exp_file, output_dir, num_threads=None):
        self.ref_file = ref_file
        self.exp_file = exp_file
        self.output_dir = output_dir
        self.num_threads = num_threads or min(32, (os.cpu_count() or 1) + 4)
        
        # 存储参考数据的字典 {chrom: {pos: methylation_probability}}
        self.ref_data = defaultdict(dict)
        
        # 输出文件
        self.output_file = os.path.join(output_dir, "methylation_labels.bed")
        
        # 线程锁和进度统计
        self.lock = threading.Lock()
        self.processed_lines = 0
        self.matched_count = 0
        self.start_time = None
        
        # 注意：移除了去重集合，因为我们不需要去重
    
    def load_reference_file(self):
        """加载参考文件到内存"""
        print("Loading reference file...")
        start_time = time.time()
        
        # 加载混合参考文件（包含甲基化概率）
        with open(self.ref_file, 'r') as f:
            for line_num, line in enumerate(f, 1):
                fields = line.strip().split()
                if len(fields) >= 4:  # 至少需要染色体、起始位置、结束位置和甲基化概率
                    chrom, start, end, methylation_prob = fields[0], fields[1], fields[2], fields[3]
                    try:
                        # 将甲基化概率转换为浮点数并归一化到0-1范围
                        prob_float = float(methylation_prob)
                        prob_float = prob_float / 100.0
                        self.ref_data[chrom][start] = prob_float
                    except ValueError:
                        print(f"Warning: Invalid methylation probability at line {line_num}: {methylation_prob}")
                        continue
                
                if line_num % 1000000 == 0:
                    print(f"  Loaded {line_num:,} lines from reference file...")
        
        elapsed = time.time() - start_time
        print(f"Reference file loaded in {elapsed:.2f} seconds")
        print(f"  Total reference sites: {sum(len(sites) for sites in self.ref_data.values()):,}")
        
        # 打印一些样本数据以验证
        print("Sample methylation probabilities from reference:")
        sample_count = 0
        for chrom in list(self.ref_data.keys())[:3]:  # 前3个染色体
            for start, prob in list(self.ref_data[chrom].items())[:5]:  # 每个染色体前5个位点
                print(f"  {chrom}:{start} -> {prob:.3f}")
                sample_count += 1
                if sample_count >= 10:
                    break
            if sample_count >= 10:
                break
    
    def print_progress(self, force=False):
        """打印处理进度"""
        with self.lock:
            elapsed = time.time() - self.start_time
            lines_per_sec = self.processed_lines / elapsed if elapsed > 0 else 0
            progress_msg = (
                f"Processed: {self.processed_lines:,} lines | "
                f"Matched: {self.matched_count:,} | "
                f"Speed: {lines_per_sec:,.0f} lines/sec | "
                f"Elapsed: {elapsed:.1f}s"
            )
            if force or self.processed_lines % 1000000 == 0:
                print(progress_msg)
                sys.stdout.flush()
    
    def process_chunk(self, chunk_lines, chunk_id):
        """处理一个数据块，不去重"""
        matched_results = []
        chunk_stats = {"processed": 0, "matched": 0}
        
        for line in chunk_lines:
            fields = line.strip().split()
            if len(fields) < 2:
                continue
                
            chrom = fields[0]
            start_pos = fields[1]
            
            chunk_stats["processed"] += 1
            
            # 检查是否在参考文件中
            if chrom in self.ref_data and start_pos in self.ref_data[chrom]:
                methylation_prob = self.ref_data[chrom][start_pos]
                matched_results.append(line.strip() + f"\t{methylation_prob:.3f}\n")
                chunk_stats["matched"] += 1
        
        return chunk_id, matched_results, chunk_stats
    
    def write_results(self, writer, matched_results):
        """写入结果（线程安全）"""
        with self.lock:
            for line in matched_results:
                writer.write(line)
    
    def process_experimental_file(self):
        """处理实验文件"""
        print(f"Processing experimental file with {self.num_threads} threads...")
        self.start_time = time.time()
        
        # 创建输出目录
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 统计总行数（用于进度显示）
        print("Counting total lines in experimental file...")
        total_lines = 0
        with open(self.exp_file, 'r') as f:
            for line in f:
                total_lines += 1
        print(f"Total lines to process: {total_lines:,}")
        
        # 检查实验文件的前几行，确认格式
        print("Checking experimental file format...")
        with open(self.exp_file, 'r') as f:
            sample_lines = []
            for i, line in enumerate(f):
                if i >= 5:
                    break
                sample_lines.append(line.strip())
        
        print("Sample lines from experimental file:")
        for i, line in enumerate(sample_lines):
            print(f"  Line {i+1}: {line}")
        
        # 打开输出文件
        with open(self.output_file, 'w') as output_writer:
            
            # 读取实验文件并分块
            chunk_size = 100000  # 每块10万行
            current_chunk = []
            chunk_id = 0
            futures = []
            
            with ThreadPoolExecutor(max_workers=self.num_threads) as executor:
                print(f"Starting processing with chunk size {chunk_size}...")
                print("Note: All matched records will be kept (no deduplication).")
                
                with open(self.exp_file, 'r') as f:
                    for line_num, line in enumerate(f, 1):
                        current_chunk.append(line)
                        
                        # 当块达到指定大小时提交处理
                        if len(current_chunk) >= chunk_size:
                            futures.append(executor.submit(self.process_chunk, current_chunk, chunk_id))
                            current_chunk = []
                            chunk_id += 1
                            
                            # 限制内存中的任务数量并处理完成的任务
                            if len(futures) >= self.num_threads * 2:
                                for future in as_completed(futures):
                                    cid, matched_results, stats = future.result()
                                    self.write_results(output_writer, matched_results)
                                    with self.lock:
                                        self.processed_lines += stats["processed"]
                                        self.matched_count += stats["matched"]
                                    self.print_progress()
                                futures = []
                
                # 处理最后一个块
                if current_chunk:
                    futures.append(executor.submit(self.process_chunk, current_chunk, chunk_id))
                
                # 等待所有任务完成
                print("Waiting for remaining tasks to complete...")
                for future in as_completed(futures):
                    cid, matched_results, stats = future.result()
                    self.write_results(output_writer, matched_results)
                    with self.lock:
                        self.processed_lines += stats["processed"]
                        self.matched_count += stats["matched"]
                    self.print_progress()
            
            # 最终进度报告
            self.print_progress(force=True)
            print(f"Processing completed in {time.time() - self.start_time:.2f} seconds")
    
    def run(self):
        """运行完整的处理流程"""
        print("Starting methylation data processing...")
        print(f"Reference file: {self.ref_file}")
        print(f"Experimental file: {self.exp_file}")
        print(f"Output directory: {self.output_dir}")
        print(f"Number of threads: {self.num_threads}")
        print("-" * 60)
        
        try:
            # 步骤1: 加载参考文件
            self.load_reference_file()
            print("-" * 60)
            
            # 步骤2: 处理实验文件
            self.process_experimental_file()
            print("-" * 60)
            
            # 输出统计信息
            print(f"\nProcessing completed successfully!")
            print(f"  Total experimental lines processed: {self.processed_lines:,}")
            print(f"  All matched records found: {self.matched_count:,}")
            print(f"  Match rate: {self.matched_count / self.processed_lines * 100:.2f}%")
            print(f"  Output file: {self.output_file}")
            
            # 验证结果
            print(f"\nVerifying results...")
            output_file_lines = sum(1 for _ in open(self.output_file))
            print(f"  Output file actual lines: {output_file_lines:,}")
            
            # 显示输出文件的一些样本行
            print(f"\nSample lines from output file:")
            with open(self.output_file, 'r') as f:
                for i, line in enumerate(f):
                    if i < 5:
                        print(f"  {line.strip()}")
                    else:
                        break
            
            if output_file_lines != self.matched_count:
                print(f"  WARNING: Matched count mismatch! Expected {self.matched_count:,}, got {output_file_lines:,}")
            
        except Exception as e:
            print(f"\nError occurred: {e}")
            import traceback
            traceback.print_exc()
            return 1
        
        return 0

def main():
    parser = argparse.ArgumentParser(description='Process methylation data from large experimental files with float methylation probabilities')
    parser.add_argument('--ref', required=True, help='Reference file with mixed methylation probabilities (0-100 or 0-1)')
    parser.add_argument('--exp', required=True, help='Experimental file')
    parser.add_argument('--output-dir', required=True, help='Output directory')
    parser.add_argument('--threads', type=int, help='Number of threads (default: auto)')
    
    args = parser.parse_args()
    
    # 检查输入文件是否存在
    for file_path in [args.ref, args.exp]:
        if not os.path.exists(file_path):
            print(f"Error: File {file_path} does not exist!")
            return 1
    
    # 创建处理器并运行
    processor = MethylationProcessor(
        ref_file=args.ref,
        exp_file=args.exp,
        output_dir=args.output_dir,
        num_threads=args.threads
    )
    
    return processor.run()

if __name__ == "__main__":
    exit(main())
