#!/usr/bin/env python3
import argparse
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from collections import defaultdict
import time
import sys

class MethylationProcessor:
    def __init__(self, ref_file1, ref_file2, exp_file, output_dir, num_threads=None):
        self.ref_file1 = ref_file1
        self.ref_file2 = ref_file2
        self.exp_file = exp_file
        self.output_dir = output_dir
        self.num_threads = num_threads or min(32, (os.cpu_count() or 1) + 4)
        
        # 存储参考数据的字典
        self.ref_data_100 = defaultdict(dict)  # {chrom: {pos: data}}
        self.ref_data_0 = defaultdict(dict)    # {chrom: {pos: data}}
        
        # 输出文件
        self.methylated_file = os.path.join(output_dir, "methylated.bed")
        self.unmethylated_file = os.path.join(output_dir, "unmethylated.bed")
        
        # 线程锁和进度统计
        self.lock = threading.Lock()
        self.processed_lines = 0
        self.methylated_count = 0
        self.unmethylated_count = 0
        self.start_time = None
        
        # 注意：移除了去重集合，因为我们不需要去重
        
    def load_reference_files(self):
        """加载参考文件到内存"""
        print("Loading reference files...")
        start_time = time.time()
        
        # 加载甲基化概率为100的参考文件
        with open(self.ref_file1, 'r') as f:
            for line_num, line in enumerate(f, 1):
                fields = line.strip().split()
                if len(fields) >= 3:
                    chrom, start, end = fields[0], fields[1], fields[2]
                    self.ref_data_100[chrom][start] = (end, fields[3], fields[4], fields[5])
                if line_num % 1000000 == 0:
                    print(f"  Loaded {line_num:,} lines from reference file 1...")
        
        # 加载甲基化概率为0的参考文件
        with open(self.ref_file2, 'r') as f:
            for line_num, line in enumerate(f, 1):
                fields = line.strip().split()
                if len(fields) >= 3:
                    chrom, start, end = fields[0], fields[1], fields[2]
                    self.ref_data_0[chrom][start] = (end, fields[3], fields[4], fields[5])
                if line_num % 1000000 == 0:
                    print(f"  Loaded {line_num:,} lines from reference file 2...")
        
        elapsed = time.time() - start_time
        print(f"Reference files loaded in {elapsed:.2f} seconds")
        print(f"  Methylated sites (100): {sum(len(sites) for sites in self.ref_data_100.values()):,}")
        print(f"  Unmethylated sites (0): {sum(len(sites) for sites in self.ref_data_0.values()):,}")
        
        # 检查是否有重叠的位点
        overlap_count = 0
        for chrom in set(self.ref_data_100.keys()) & set(self.ref_data_0.keys()):
            common_starts = set(self.ref_data_100[chrom].keys()) & set(self.ref_data_0[chrom].keys())
            overlap_count += len(common_starts)
        if overlap_count > 0:
            print(f"  WARNING: Found {overlap_count:,} overlapping sites in both reference files!")
    
    def print_progress(self, force=False):
        """打印处理进度"""
        with self.lock:
            elapsed = time.time() - self.start_time
            lines_per_sec = self.processed_lines / elapsed if elapsed > 0 else 0
            progress_msg = (
                f"Processed: {self.processed_lines:,} lines | "
                f"Methylated: {self.methylated_count:,} | "
                f"Unmethylated: {self.unmethylated_count:,} | "
                f"Speed: {lines_per_sec:,.0f} lines/sec | "
                f"Elapsed: {elapsed:.1f}s"
            )
            if force or self.processed_lines % 1000000 == 0:
                print(progress_msg)
                sys.stdout.flush()
    
    def process_chunk(self, chunk_lines, chunk_id):
        """处理一个数据块，不去重"""
        methylated_results = []
        unmethylated_results = []
        chunk_stats = {"processed": 0, "methylated": 0, "unmethylated": 0}
        
        for line in chunk_lines:
            fields = line.strip().split()
            if len(fields) < 2:
                continue
                
            chrom = fields[0]
            start_pos = fields[1]
            
            chunk_stats["processed"] += 1
            
            # 检查是否在甲基化参考文件中
            if chrom in self.ref_data_100 and start_pos in self.ref_data_100[chrom]:
                methylated_results.append(line.strip() + "\t1\n")
                chunk_stats["methylated"] += 1
            
            # 检查是否在非甲基化参考文件中
            elif chrom in self.ref_data_0 and start_pos in self.ref_data_0[chrom]:
                unmethylated_results.append(line.strip() + "\t0\n")
                chunk_stats["unmethylated"] += 1
        
        return chunk_id, methylated_results, unmethylated_results, chunk_stats
    
    def write_results(self, methylated_writer, unmethylated_writer, methylated_results, unmethylated_results):
        """写入结果（线程安全）"""
        with self.lock:
            for line in methylated_results:
                methylated_writer.write(line)
            for line in unmethylated_results:
                unmethylated_writer.write(line)
    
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
        with open(self.methylated_file, 'w') as methylated_out, \
             open(self.unmethylated_file, 'w') as unmethylated_out:
            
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
                                    cid, meth_results, unmeth_results, stats = future.result()
                                    self.write_results(methylated_out, unmethylated_out, meth_results, unmeth_results)
                                    with self.lock:
                                        self.processed_lines += stats["processed"]
                                        self.methylated_count += stats["methylated"]
                                        self.unmethylated_count += stats["unmethylated"]
                                    self.print_progress()
                                futures = []
                
                # 处理最后一个块
                if current_chunk:
                    futures.append(executor.submit(self.process_chunk, current_chunk, chunk_id))
                
                # 等待所有任务完成
                print("Waiting for remaining tasks to complete...")
                for future in as_completed(futures):
                    cid, meth_results, unmeth_results, stats = future.result()
                    self.write_results(methylated_out, unmethylated_out, meth_results, unmeth_results)
                    with self.lock:
                        self.processed_lines += stats["processed"]
                        self.methylated_count += stats["methylated"]
                        self.unmethylated_count += stats["unmethylated"]
                    self.print_progress()
            
            # 最终进度报告
            self.print_progress(force=True)
            print(f"Processing completed in {time.time() - self.start_time:.2f} seconds")
    
    def run(self):
        """运行完整的处理流程"""
        print("Starting methylation data processing...")
        print(f"Reference file 1: {self.ref_file1}")
        print(f"Reference file 2: {self.ref_file2}")
        print(f"Experimental file: {self.exp_file}")
        print(f"Output directory: {self.output_dir}")
        print(f"Number of threads: {self.num_threads}")
        print("-" * 60)
        
        try:
            # 步骤1: 加载参考文件
            self.load_reference_files()
            print("-" * 60)
            
            # 步骤2: 处理实验文件
            self.process_experimental_file()
            print("-" * 60)
            
            # 输出统计信息
            print(f"\nProcessing completed successfully!")
            print(f"  Total experimental lines processed: {self.processed_lines:,}")
            print(f"  Methylated records found: {self.methylated_count:,}")
            print(f"  Unmethylated records found: {self.unmethylated_count:,}")
            print(f"  Total matched records: {self.methylated_count + self.unmethylated_count:,}")
            print(f"  Match rate: {(self.methylated_count + self.unmethylated_count) / self.processed_lines * 100:.2f}%")
            print(f"  Output files:")
            print(f"    - {self.methylated_file}")
            print(f"    - {self.unmethylated_file}")
            
            # 验证结果
            print(f"\nVerifying results...")
            methylated_file_lines = sum(1 for _ in open(self.methylated_file))
            unmethylated_file_lines = sum(1 for _ in open(self.unmethylated_file))
            print(f"  Methylated file actual lines: {methylated_file_lines:,}")
            print(f"  Unmethylated file actual lines: {unmethylated_file_lines:,}")
            
            # 显示输出文件的一些样本行
            print(f"\nSample lines from output files:")
            print("Methylated file:")
            with open(self.methylated_file, 'r') as f:
                for i, line in enumerate(f):
                    if i < 3:
                        print(f"  {line.strip()}")
                    else:
                        break
            print("Unmethylated file:")
            with open(self.unmethylated_file, 'r') as f:
                for i, line in enumerate(f):
                    if i < 3:
                        print(f"  {line.strip()}")
                    else:
                        break
            
            if methylated_file_lines != self.methylated_count:
                print(f"  WARNING: Methylated count mismatch! Expected {self.methylated_count:,}, got {methylated_file_lines:,}")
            if unmethylated_file_lines != self.unmethylated_count:
                print(f"  WARNING: Unmethylated count mismatch! Expected {self.unmethylated_count:,}, got {unmethylated_file_lines:,}")
            
        except Exception as e:
            print(f"\nError occurred: {e}")
            import traceback
            traceback.print_exc()
            return 1
        
        return 0

def main():
    parser = argparse.ArgumentParser(description='Process methylation data from large experimental files')
    parser.add_argument('--ref1', required=True, help='Reference file 1 (methylation 100)')
    parser.add_argument('--ref2', required=True, help='Reference file 2 (methylation 0)')
    parser.add_argument('--exp', required=True, help='Experimental file')
    parser.add_argument('--output-dir', required=True, help='Output directory')
    parser.add_argument('--threads', type=int, help='Number of threads (default: auto)')
    
    args = parser.parse_args()
    
    # 检查输入文件是否存在
    for file_path in [args.ref1, args.ref2, args.exp]:
        if not os.path.exists(file_path):
            print(f"Error: File {file_path} does not exist!")
            return 1
    
    # 创建处理器并运行
    processor = MethylationProcessor(
        ref_file1=args.ref1,
        ref_file2=args.ref2,
        exp_file=args.exp,
        output_dir=args.output_dir,
        num_threads=args.threads
    )
    
    return processor.run()

if __name__ == "__main__":
    exit(main())
