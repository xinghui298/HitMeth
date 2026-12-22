#!/usr/bin/env python3
import argparse
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import time
import sys

class MethylationProcessor:
    def __init__(self, exp_file, output_file, mode, num_threads=None):
        """
        mode: 1 for methylated (--meth), 0 for unmethylated (--unmeth)
        """
        self.exp_file = exp_file
        self.output_file = output_file
        self.mode = mode
        self.num_threads = num_threads or min(32, (os.cpu_count() or 1) + 4)
        
        # 线程锁和进度统计
        self.lock = threading.Lock()
        self.processed_lines = 0
        self.start_time = None
        
    def print_progress(self, force=False):
        """打印处理进度"""
        with self.lock:
            elapsed = time.time() - self.start_time
            lines_per_sec = self.processed_lines / elapsed if elapsed > 0 else 0
            progress_msg = (
                f"Processed: {self.processed_lines:,} lines | "
                f"Speed: {lines_per_sec:,.0f} lines/sec | "
                f"Elapsed: {elapsed:.1f}s"
            )
            if force or self.processed_lines % 1000000 == 0:
                print(progress_msg)
                sys.stdout.flush()
    
    def process_chunk(self, chunk_lines, chunk_id):
        """处理一个数据块：为每行添加标签"""
        results = []
        chunk_stats = {"processed": 0}
        
        for line in chunk_lines:
            line = line.rstrip('\n')  # 去掉末尾换行符
            if not line:
                continue
            # 添加标签（1 或 0）
            new_line = f"{line}\t{self.mode}\n"
            results.append(new_line)
            chunk_stats["processed"] += 1
        
        return chunk_id, results, chunk_stats
    
    def write_results(self, output_handle, results):
        """写入结果（线程安全）"""
        with self.lock:
            for line in results:
                output_handle.write(line)
    
    def process_experimental_file(self):
        """处理实验文件"""
        print(f"Processing experimental file with {self.num_threads} threads...")
        self.start_time = time.time()
        
        # 确保输出目录存在
        os.makedirs(os.path.dirname(os.path.abspath(self.output_file)), exist_ok=True)
        
        # 统计总行数（用于进度显示）
        print("Counting total lines in experimental file...")
        total_lines = 0
        with open(self.exp_file, 'r') as f:
            for line in f:
                total_lines += 1
        print(f"Total lines to process: {total_lines:,}")
        
        # 打开输出文件
        with open(self.output_file, 'w') as out_f:
            # 读取实验文件并分块
            chunk_size = 100000  # 每块10万行
            current_chunk = []
            chunk_id = 0
            futures = []
            
            with ThreadPoolExecutor(max_workers=self.num_threads) as executor:
                print(f"Starting processing with chunk size {chunk_size}...")
                print(f"Mode: {'methylated' if self.mode == 1 else 'unmethylated'} (adding '\\t{self.mode}' to each line)")
                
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
                                    cid, results, stats = future.result()
                                    self.write_results(out_f, results)
                                    with self.lock:
                                        self.processed_lines += stats["processed"]
                                    self.print_progress()
                                futures = []
                
                # 处理最后一个块
                if current_chunk:
                    futures.append(executor.submit(self.process_chunk, current_chunk, chunk_id))
                
                # 等待所有任务完成
                print("Waiting for remaining tasks to complete...")
                for future in as_completed(futures):
                    cid, results, stats = future.result()
                    self.write_results(out_f, results)
                    with self.lock:
                        self.processed_lines += stats["processed"]
                    self.print_progress()
            
            # 最终进度报告
            self.print_progress(force=True)
            print(f"Processing completed in {time.time() - self.start_time:.2f} seconds")
    
    def run(self):
        """运行完整的处理流程"""
        print("Starting methylation data processing...")
        print(f"Experimental file: {self.exp_file}")
        print(f"Output file: {self.output_file}")
        print(f"Mode: {'methylated (1)' if self.mode == 1 else 'unmethylated (0)'}")
        print(f"Number of threads: {self.num_threads}")
        print("-" * 60)
        
        try:
            # 处理实验文件
            self.process_experimental_file()
            print("-" * 60)
            
            # 输出统计信息
            print(f"\nProcessing completed successfully!")
            print(f"  Total lines processed: {self.processed_lines:,}")
            print(f"  Output file: {self.output_file}")
            
            # 验证结果
            print(f"\nVerifying results...")
            output_lines = sum(1 for _ in open(self.output_file))
            print(f"  Output file actual lines: {output_lines:,}")
            
            if output_lines != self.processed_lines:
                print(f"  WARNING: Line count mismatch! Expected {self.processed_lines:,}, got {output_lines:,}")
            
            # 显示输出文件的样本行
            print(f"\nSample lines from output file:")
            with open(self.output_file, 'r') as f:
                for i, line in enumerate(f):
                    if i < 3:
                        print(f"  {line.strip()}")
                    else:
                        break
            
        except Exception as e:
            print(f"\nError occurred: {e}")
            import traceback
            traceback.print_exc()
            return 1
        
        return 0

def main():
    parser = argparse.ArgumentParser(description='Assign methylation tags (1 or 0) to all lines in an experimental file.')
    parser.add_argument('--exp', required=True, help='Experimental file')
    parser.add_argument('--output', required=True, help='Output file path')
    parser.add_argument('--threads', type=int, help='Number of threads (default: auto)')
    
    # 互斥组：必须选择 --meth 或 --unmeth 之一
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--meth', action='store_true', help='Tag all lines as methylated (1)')
    group.add_argument('--unmeth', action='store_true', help='Tag all lines as unmethylated (0)')
    
    args = parser.parse_args()
    
    # 检查输入文件是否存在
    if not os.path.exists(args.exp):
        print(f"Error: File {args.exp} does not exist!")
        return 1
    
    # 确定模式
    mode = 1 if args.meth else 0
    
    # 创建处理器并运行
    processor = MethylationProcessor(
        exp_file=args.exp,
        output_file=args.output,
        mode=mode,
        num_threads=args.threads
    )
    
    return processor.run()

if __name__ == "__main__":
    exit(main())