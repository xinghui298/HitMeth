#!/usr/bin/env python3
import argparse
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from collections import defaultdict
import time
import sys

class MethylationProcessor:
    def __init__(self, ref_file1, ref_file2, exp_file, output_dir, num_threads=None, label_float=False):
        self.ref_file1 = ref_file1
        self.ref_file2 = ref_file2
        self.exp_file = exp_file
        self.output_dir = output_dir
        self.num_threads = num_threads or min(32, (os.cpu_count() or 1) + 4)
        self.label_float = label_float  # 新增：是否使用浮点标签模式
        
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
        self.methylated_seen = set()  # 用于记录已见的甲基化位点
        self.unmethylated_seen = set()  # 用于记录已见的非甲基化位点
        self.start_time = None
    
    def load_reference_files(self):
        """加载参考文件到内存"""
        print("加载参考文件...")
        start_time = time.time()
        
        # 加载甲基化概率为100的参考文件
        with open(self.ref_file1, 'r') as f:
            for line_num, line in enumerate(f, 1):
                fields = line.strip().split()
                if len(fields) >= 6:  # 确保有6个字段
                    chrom, start, end, methyl_prob, support, oppose = fields[0], fields[1], fields[2], fields[3], fields[4], fields[5]
                    # 存储所有字段，包括甲基化概率
                    self.ref_data_100[chrom][start] = (end, methyl_prob, support, oppose)
                if line_num % 1000000 == 0:
                    print(f"  已加载 {line_num:,} 行从参考文件1...")
        
        # 加载甲基化概率为0的参考文件
        with open(self.ref_file2, 'r') as f:
            for line_num, line in enumerate(f, 1):
                fields = line.strip().split()
                if len(fields) >= 6:  # 确保有6个字段
                    chrom, start, end, methyl_prob, support, oppose = fields[0], fields[1], fields[2], fields[3], fields[4], fields[5]
                    # 存储所有字段，包括甲基化概率
                    self.ref_data_0[chrom][start] = (end, methyl_prob, support, oppose)
                if line_num % 1000000 == 0:
                    print(f"  已加载 {line_num:,} 行从参考文件2...")
        
        elapsed = time.time() - start_time
        print(f"参考文件加载完成，耗时 {elapsed:.2f} 秒")
        print(f"  甲基化位点 (100%): {sum(len(sites) for sites in self.ref_data_100.values()):,}")
        print(f"  非甲基化位点 (0%): {sum(len(sites) for sites in self.ref_data_0.values()):,}")
        
        # 检查是否有重叠的位点
        overlap_count = 0
        for chrom in set(self.ref_data_100.keys()) & set(self.ref_data_0.keys()):
            common_starts = set(self.ref_data_100[chrom].keys()) & set(self.ref_data_0[chrom].keys())
            overlap_count += len(common_starts)
        if overlap_count > 0:
            print(f"  警告: 发现 {overlap_count:,} 个位点同时出现在两个参考文件中!")
    
    def print_progress(self, force=False):
        """打印处理进度"""
        with self.lock:
            elapsed = time.time() - self.start_time
            lines_per_sec = self.processed_lines / elapsed if elapsed > 0 else 0
            progress_msg = (
                f"已处理: {self.processed_lines:,} 行 | "
                f"甲基化: {self.methylated_count:,} (去重后) | "
                f"非甲基化: {self.unmethylated_count:,} (去重后) | "
                f"速度: {lines_per_sec:,.0f} 行/秒 | "
                f"耗时: {elapsed:.1f}秒"
            )
            if force or self.processed_lines % 1000000 == 0:
                print(progress_msg)
                sys.stdout.flush()
    
    def get_label_for_position(self, chrom, start_pos):
        """根据染色体和起始位置获取标签值"""
        # 检查是否在甲基化参考文件中
        if chrom in self.ref_data_100 and start_pos in self.ref_data_100[chrom]:
            ref_data = self.ref_data_100[chrom][start_pos]
            methyl_prob = float(ref_data[1])  # 获取甲基化概率
            if self.label_float:
                return methyl_prob / 100.0  # 转换为小数
            else:
                return 1
        
        # 检查是否在非甲基化参考文件中
        elif chrom in self.ref_data_0 and start_pos in self.ref_data_0[chrom]:
            ref_data = self.ref_data_0[chrom][start_pos]
            methyl_prob = float(ref_data[1])  # 获取甲基化概率
            if self.label_float:
                return methyl_prob / 100.0  # 转换为小数
            else:
                return 0
        
        return None
    
    def process_chunk(self, chunk_lines, chunk_id):
        """处理一个数据块"""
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
            
            # 获取标签值
            label = self.get_label_for_position(chrom, start_pos)
            
            if label is not None:
                # 根据标签值判断是甲基化还是非甲基化
                if (not self.label_float and label == 1) or (self.label_float and label > 0.5):
                    methylated_results.append((chrom, start_pos, line.strip() + f"\t{label}\n"))
                    chunk_stats["methylated"] += 1
                else:
                    unmethylated_results.append((chrom, start_pos, line.strip() + f"\t{label}\n"))
                    chunk_stats["unmethylated"] += 1
        
        return chunk_id, methylated_results, unmethylated_results, chunk_stats
    
    def write_results_with_dedup(self, methylated_writer, unmethylated_writer, methylated_results, unmethylated_results):
        """写入结果并进行去重"""
        with self.lock:
            # 处理甲基化结果
            for chrom, start_pos, line in methylated_results:
                unique_key = (chrom, start_pos)
                if unique_key not in self.methylated_seen:
                    self.methylated_seen.add(unique_key)
                    methylated_writer.write(line)
                    self.methylated_count += 1
            
            # 处理非甲基化结果
            for chrom, start_pos, line in unmethylated_results:
                unique_key = (chrom, start_pos)
                if unique_key not in self.unmethylated_seen:
                    self.unmethylated_seen.add(unique_key)
                    unmethylated_writer.write(line)
                    self.unmethylated_count += 1
    
    def process_experimental_file(self):
        """处理实验文件"""
        print(f"使用 {self.num_threads} 个线程处理实验文件...")
        print(f"标签模式: {'浮点数(甲基化概率/100)' if self.label_float else '二进制(1/0)'}")
        self.start_time = time.time()
        
        # 创建输出目录
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 统计总行数
        print("统计实验文件总行数...")
        total_lines = 0
        with open(self.exp_file, 'r') as f:
            for line in f:
                total_lines += 1
        print(f"待处理总行数: {total_lines:,}")
        
        # 检查实验文件格式
        print("检查实验文件格式...")
        with open(self.exp_file, 'r') as f:
            sample_lines = []
            for i, line in enumerate(f):
                if i >= 5:
                    break
                sample_lines.append(line.strip())
        
        print("实验文件样例行:")
        for i, line in enumerate(sample_lines):
            print(f"  第 {i+1} 行: {line}")
        
        # 打开输出文件
        with open(self.methylated_file, 'w') as methylated_out, \
             open(self.unmethylated_file, 'w') as unmethylated_out:
            
            # 读取实验文件并分块
            chunk_size = 100000  # 每块10万行
            current_chunk = []
            chunk_id = 0
            futures = []
            
            with ThreadPoolExecutor(max_workers=self.num_threads) as executor:
                print(f"开始处理，块大小: {chunk_size}...")
                print("注意: 将进行去重处理，相同染色体和起始位置的行将被视为重复")
                print("去重标准: 染色体(chrom)和起始位置(start)相同的行视为重复")
                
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
                                    self.write_results_with_dedup(methylated_out, unmethylated_out, meth_results, unmeth_results)
                                    with self.lock:
                                        self.processed_lines += stats["processed"]
                                    self.print_progress()
                                futures = []
                
                # 处理最后一个块
                if current_chunk:
                    futures.append(executor.submit(self.process_chunk, current_chunk, chunk_id))
                
                # 等待所有任务完成
                print("等待剩余任务完成...")
                for future in as_completed(futures):
                    cid, meth_results, unmeth_results, stats = future.result()
                    self.write_results_with_dedup(methylated_out, unmethylated_out, meth_results, unmeth_results)
                    with self.lock:
                        self.processed_lines += stats["processed"]
                    self.print_progress()
            
            # 最终进度报告
            self.print_progress(force=True)
            print(f"处理完成，总耗时: {time.time() - self.start_time:.2f} 秒")
    
    def run(self):
        """运行完整的处理流程"""
        print("开始甲基化数据处理...")
        print(f"参考文件1: {self.ref_file1}")
        print(f"参考文件2: {self.ref_file2}")
        print(f"实验文件: {self.exp_file}")
        print(f"输出目录: {self.output_dir}")
        print(f"线程数: {self.num_threads}")
        print(f"标签模式: {'浮点数(甲基化概率/100)' if self.label_float else '二进制(1/0)'}")
        print("-" * 60)
        
        try:
            # 步骤1: 加载参考文件
            self.load_reference_files()
            print("-" * 60)
            
            # 步骤2: 处理实验文件
            self.process_experimental_file()
            print("-" * 60)
            
            # 输出统计信息
            print(f"\n处理成功完成!")
            print(f"  实验文件总行数: {self.processed_lines:,}")
            print(f"  甲基化记录(去重后): {self.methylated_count:,}")
            print(f"  非甲基化记录(去重后): {self.unmethylated_count:,}")
            print(f"  匹配记录总数(去重后): {self.methylated_count + self.unmethylated_count:,}")
            print(f"  匹配率: {(self.methylated_count + self.unmethylated_count) / self.processed_lines * 100:.2f}%")
            print(f"  输出文件:")
            print(f"    - 甲基化: {self.methylated_file}")
            print(f"    - 非甲基化: {self.unmethylated_file}")
            
            # 验证结果
            print(f"\n验证结果...")
            methylated_file_lines = sum(1 for _ in open(self.methylated_file))
            unmethylated_file_lines = sum(1 for _ in open(self.unmethylated_file))
            print(f"  甲基化文件实际行数: {methylated_file_lines:,}")
            print(f"  非甲基化文件实际行数: {unmethylated_file_lines:,}")
            
            # 显示去重统计
            print(f"\n去重统计:")
            print(f"  甲基化集合大小: {len(self.methylated_seen):,}")
            print(f"  非甲基化集合大小: {len(self.unmethylated_seen):,}")
            
            # 检查是否有重叠的匹配位点
            overlap_keys = self.methylated_seen & self.unmethylated_seen
            if overlap_keys:
                print(f"  警告: 发现 {len(overlap_keys):,} 个位点同时匹配到甲基化和非甲基化!")
                print(f"  示例重叠位点 (前5个):")
                for i, key in enumerate(list(overlap_keys)[:5]):
                    print(f"    {i+1}. 染色体: {key[0]}, 起始位置: {key[1]}")
            
            # 显示输出文件的一些样本行
            print(f"\n输出文件样例行:")
            print("甲基化文件:")
            with open(self.methylated_file, 'r') as f:
                for i, line in enumerate(f):
                    if i < 3:
                        print(f"  {line.strip()}")
                    else:
                        break
            print("非甲基化文件:")
            with open(self.unmethylated_file, 'r') as f:
                for i, line in enumerate(f):
                    if i < 3:
                        print(f"  {line.strip()}")
                    else:
                        break
            
            if methylated_file_lines != self.methylated_count:
                print(f"  警告: 甲基化计数不匹配! 预期 {self.methylated_count:,}, 实际 {methylated_file_lines:,}")
            if unmethylated_file_lines != self.unmethylated_count:
                print(f"  警告: 非甲基化计数不匹配! 预期 {self.unmethylated_count:,}, 实际 {unmethylated_file_lines:,}")
            
        except Exception as e:
            print(f"\n发生错误: {e}")
            import traceback
            traceback.print_exc()
            return 1
        
        return 0

def main():
    parser = argparse.ArgumentParser(description='处理大型实验文件的甲基化数据')
    parser.add_argument('--ref1', required=True, help='参考文件1 (甲基化概率100)')
    parser.add_argument('--ref2', required=True, help='参考文件2 (甲基化概率0)')
    parser.add_argument('--exp', required=True, help='实验文件')
    parser.add_argument('--output-dir', required=True, help='输出目录')
    parser.add_argument('--threads', type=int, help='线程数 (默认: 自动设置)')
    parser.add_argument('--label_float', action='store_true', 
                       help='使用浮点标签模式（甲基化概率/100），默认使用1/0标签')
    
    args = parser.parse_args()
    
    # 检查输入文件是否存在
    for file_path in [args.ref1, args.ref2, args.exp]:
        if not os.path.exists(file_path):
            print(f"错误: 文件 {file_path} 不存在!")
            return 1
    
    # 创建处理器并运行
    processor = MethylationProcessor(
        ref_file1=args.ref1,
        ref_file2=args.ref2,
        exp_file=args.exp,
        output_dir=args.output_dir,
        num_threads=args.threads,
        label_float=args.label_float  # 传递label_float参数
    )
    
    return processor.run()

if __name__ == "__main__":
    exit(main())
