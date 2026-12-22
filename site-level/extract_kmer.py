#!/usr/bin/env python3
"""
特征提取器（二进制版）- 双峰统计 + 4基因组 + k-mer
k 通过 --kmer-k 指定，默认 3

内存优化版：
  - 子进程流式写临时 CSV，主进程只拼接 + 聚合统计
  - 参考序列按需 fetch，不缓存整条染色体
  - numpy 排序分组替代 pandas groupby
"""

import argparse
import numpy as np
import multiprocessing as mp
import os
import sys
import glob
import csv
import shutil
import gc
from datetime import datetime
from typing import List, Dict, Optional
import warnings
warnings.filterwarnings('ignore')

import pysam

try:
    from genome_feature import GenomeFeatureExtractor
    HAS_GENOME = True
except ImportError:
    HAS_GENOME = False
    GenomeFeatureExtractor = None

RECORD_SIZE = 12
BIN_DTYPE = np.dtype([('pos', '<i8'), ('logit', '<f4')])
EPS = 1e-8

KMER_MAPPING = {'A': 0, 'C': 1, 'G': 2, 'T': 3}

STAT_FEATURES = [
    'ratio_high', 'log_odds',
    'mean_low', 'mean_high', 'gap',
    'std_low', 'std_high',
    'logit_min', 'logit_max', 'logit_iqr',
    'log1p_depth',
]
GENOME_FEAT_NAMES = ['genome_gc', 'genome_cpg_density', 'genome_oe', 'genome_complexity']

# ---------- 由 main 在启动时填充 ----------
KMER_K = 3
KMER_DIM = 4 * (2 * KMER_K + 1)
KMER_FEATURE_NAMES = [f'kmer_{i}' for i in range(KMER_DIM)]
ALL_FEATURES = STAT_FEATURES + GENOME_FEAT_NAMES + KMER_FEATURE_NAMES

# ---------- 每个子进程独立持有的全局变量 ----------
_FASTA = None
_GENOME_EXTRACTOR = None


def _init_worker(ref_path, kmer_k):
    global _FASTA, _GENOME_EXTRACTOR
    global KMER_K, KMER_DIM, KMER_FEATURE_NAMES, ALL_FEATURES

    if ref_path:
        _FASTA = pysam.FastaFile(ref_path)
        if HAS_GENOME:
            _GENOME_EXTRACTOR = GenomeFeatureExtractor(ref_path, window=100)

    # 保证 spawn 模式下子进程的全局参数也正确
    KMER_K = kmer_k
    KMER_DIM = 4 * (2 * KMER_K + 1)
    KMER_FEATURE_NAMES = [f'kmer_{i}' for i in range(KMER_DIM)]
    ALL_FEATURES = STAT_FEATURES + GENOME_FEAT_NAMES + KMER_FEATURE_NAMES


def encode_kmer_seq(seq):
    vec = np.zeros(KMER_DIM, dtype=np.float32)
    for i, b in enumerate(seq):
        idx = KMER_MAPPING.get(b, -1)
        if idx >= 0:
            vec[i * 4 + idx] = 1.0
    return vec


def extract_kmer(chrom, pos):
    """按需从参考基因组 fetch 局部序列，不缓存整条染色体。"""
    if _FASTA is None:
        return np.zeros(KMER_DIM, dtype=np.float32)
    start = pos - KMER_K
    end = pos + KMER_K + 1
    if start < 0:
        return np.zeros(KMER_DIM, dtype=np.float32)
    try:
        seq = _FASTA.fetch(chrom, start, end).upper()
    except (KeyError, ValueError):
        return np.zeros(KMER_DIM, dtype=np.float32)
    if len(seq) != 2 * KMER_K + 1:
        return np.zeros(KMER_DIM, dtype=np.float32)
    return encode_kmer_seq(seq)


class CpGFeatureExtractor:
    def __init__(self, min_depth: int = 4, ref_path: Optional[str] = None):
        self.min_depth = min_depth
        self.feature_names = ALL_FEATURES
        self.ref_path = ref_path
        # 参考基因组只打印提示，真正的 FastaFile 在子进程初始化时打开
        if ref_path and HAS_GENOME:
            print(f"[{datetime.now()}] 参考基因组加载: {ref_path}")

    # ---------------- 特征计算（与原实现一致） ----------------
    def calc_features_for_pos(self, logits, genome_feat, chrom, pos):
        depth = len(logits)
        if depth == 0:
            return None

        logits = logits.astype(np.float64, copy=False)

        low_mask = logits < 0
        high_mask = ~low_mask
        n_low = int(low_mask.sum())
        n_high = int(high_mask.sum())
        ratio_high = n_high / depth
        ratio_low = 1.0 - ratio_high
        log_odds = float(np.log((ratio_high + EPS) / (ratio_low + EPS)))

        mean_low = float(logits[low_mask].mean()) if n_low > 0 else 0.0
        mean_high = float(logits[high_mask].mean()) if n_high > 0 else 0.0
        gap = mean_high - mean_low

        std_low = float(logits[low_mask].std(ddof=0)) if n_low > 1 else 0.0
        std_high = float(logits[high_mask].std(ddof=0)) if n_high > 1 else 0.0

        logit_min = float(logits.min())
        logit_max = float(logits.max())
        if depth > 1:
            q1, q3 = np.percentile(logits, [25, 75])
            logit_iqr = float(q3 - q1)
        else:
            logit_iqr = 0.0

        log1p_depth = float(np.log1p(depth))

        result = {
            'depth': depth,
            'ratio_high': float(ratio_high),
            'log_odds': log_odds,
            'mean_low': mean_low,
            'mean_high': mean_high,
            'gap': float(gap),
            'std_low': std_low,
            'std_high': std_high,
            'logit_min': logit_min,
            'logit_max': logit_max,
            'logit_iqr': logit_iqr,
            'log1p_depth': log1p_depth,
        }

        if genome_feat is not None:
            result['genome_gc'] = float(genome_feat[0])
            result['genome_cpg_density'] = float(genome_feat[1])
            result['genome_oe'] = float(genome_feat[2])
            result['genome_complexity'] = float(genome_feat[3])
        else:
            result['genome_gc'] = 0.5
            result['genome_cpg_density'] = 0.0
            result['genome_oe'] = 0.5
            result['genome_complexity'] = 0.5

        kmer_vec = extract_kmer(chrom, pos)
        for i, v in enumerate(kmer_vec):
            result[f'kmer_{i}'] = float(v)

        return result

    # ---------------- 子进程工作函数 ----------------
    def _process_single_chrom_to_csv(self, bin_path, chrom, tmp_path):
        """
        在子进程中处理一条染色体：
          - 结果直接流式写入 tmp_path
          - 返回轻量统计信息（供主进程聚合打印）
        """
        header = ['chrom', 'pos'] + self.feature_names + ['label']
        n_features = len(self.feature_names)
        kmer_start = len(STAT_FEATURES) + len(GENOME_FEAT_NAMES)

        empty_result = {
            'path': tmp_path,
            'n_written': 0,
            'n_skipped': 0,
            'depths': np.empty(0, dtype=np.int32),
            'feat_sums': np.zeros(n_features, dtype=np.float64),
            'kmer_nonzero': 0,
            'chrom': chrom,
        }

        file_size = os.path.getsize(bin_path)
        if file_size < RECORD_SIZE:
            with open(tmp_path, 'w', newline='') as f:
                csv.writer(f).writerow(header)
            return empty_result

        num_records = file_size // RECORD_SIZE
        data = np.fromfile(bin_path, dtype=BIN_DTYPE, count=num_records)
        if len(data) == 0:
            with open(tmp_path, 'w', newline='') as f:
                csv.writer(f).writerow(header)
            return empty_result

        # ---- 按 pos 排序、分组 ----
        order = np.argsort(data['pos'], kind='mergesort')
        pos_sorted = data['pos'][order]
        logit_sorted = data['logit'][order]
        del data, order
        gc.collect()

        unique_pos, start_idx = np.unique(pos_sorted, return_index=True)
        end_idx = np.append(start_idx[1:], len(pos_sorted))

        # ---- 批量计算基因组特征 ----
        genome_feats_arr = None
        if _GENOME_EXTRACTOR is not None:
            try:
                genome_feats_arr = _GENOME_EXTRACTOR.compute_batch(
                    chrom, unique_pos.tolist()
                )
            except Exception as e:
                print(f"[{datetime.now()}] 染色体 {chrom} 基因组特征失败: {e}")
                genome_feats_arr = None

        n_written = 0
        n_skipped = 0
        depths_out = np.empty(len(unique_pos), dtype=np.int32)
        feat_sums = np.zeros(n_features, dtype=np.float64)
        kmer_nonzero = 0
        feature_names = self.feature_names

        with open(tmp_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(header)

            for i in range(len(unique_pos)):
                s = int(start_idx[i])
                e = int(end_idx[i])
                depth = e - s
                if depth < self.min_depth:
                    n_skipped += 1
                    continue

                logits = logit_sorted[s:e]
                pos = int(unique_pos[i])
                genome_feat = genome_feats_arr[i] if genome_feats_arr is not None else None

                feats = self.calc_features_for_pos(logits, genome_feat, chrom, pos)
                if feats is None:
                    continue

                row = [chrom, pos]
                for k, name in enumerate(feature_names):
                    v = feats.get(name, 0.0)
                    row.append(v)
                    feat_sums[k] += v
                row.append('.')
                writer.writerow(row)

                depths_out[n_written] = depth
                for k in range(kmer_start, n_features):
                    if feats.get(feature_names[k], 0.0) > 0:
                        kmer_nonzero += 1

                n_written += 1

        print(f"[{datetime.now()}] 染色体 {chrom} 完成，写出 {n_written:,} 个位点"
              f"（过滤 {n_skipped:,} 个低覆盖度）")

        return {
            'path': tmp_path,
            'n_written': n_written,
            'n_skipped': n_skipped,
            'depths': depths_out[:n_written].copy(),
            'feat_sums': feat_sums,
            'kmer_nonzero': kmer_nonzero,
            'chrom': chrom,
        }

    # ---------------- 并行调度 ----------------
    def extract_features_parallel(self, data_dir, tmp_dir, n_processes=None):
        if n_processes is None:
            n_processes = max(1, mp.cpu_count() - 1)

        bin_files = sorted(glob.glob(os.path.join(data_dir, "*.bin")))
        if not bin_files:
            raise FileNotFoundError(f"在 {data_dir} 中未找到任何 .bin 文件")

        print(f"[{datetime.now()}] 找到 {len(bin_files)} 个染色体文件")
        print(f"[{datetime.now()}] 使用 {n_processes} 个进程并行处理")

        os.makedirs(tmp_dir, exist_ok=True)

        tasks = []
        for bp in bin_files:
            chrom = os.path.basename(bp).replace('.bin', '')
            tmp_path = os.path.join(tmp_dir, f"{chrom}.csv")
            tasks.append((bp, chrom, tmp_path))

        with mp.Pool(processes=min(n_processes, len(tasks)),
                     initializer=_init_worker,
                     initargs=(self.ref_path, KMER_K)) as pool:
            results = pool.starmap(self._process_single_chrom_to_csv, tasks)

        total_written = sum(r['n_written'] for r in results)
        total_skipped = sum(r['n_skipped'] for r in results)

        if total_written == 0:
            print(f"[{datetime.now()}] 警告：没有提取到任何特征")

        print(f"[{datetime.now()}] 特征提取完成，总位点数: {total_written:,}")
        if total_skipped > 0:
            print(f"[{datetime.now()}] 过滤掉 {total_skipped:,} 个低覆盖度位点 "
                  f"(深度 < {self.min_depth})")
            print(f"[{datetime.now()}] 剩余 {total_written:,} 个位点")

        return results

    # ---------------- 合并 + 统计 ----------------
    def merge_results(self, results, output_path):
        print(f"[{datetime.now()}] 保存特征到 {output_path}...")
        output_dir = os.path.dirname(os.path.abspath(output_path))
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        # 字节级拼接（每个临时文件都带表头，只有第一个保留）
        with open(output_path, 'wb') as fout:
            first = True
            for r in results:
                path = r['path']
                if not os.path.exists(path):
                    continue
                with open(path, 'rb') as fin:
                    if first:
                        shutil.copyfileobj(fin, fout)
                        first = False
                    else:
                        fin.readline()  # 跳过表头
                        shutil.copyfileobj(fin, fout)
                try:
                    os.remove(path)
                except OSError:
                    pass

        file_size = os.path.getsize(output_path) / (1024 * 1024)
        print(f"[{datetime.now()}] 保存完成，文件大小: {file_size:.2f} MB")

        # ---- 聚合统计 ----
        total_n = sum(r['n_written'] for r in results)
        chroms = {r['chrom'] for r in results if r['n_written'] > 0}

        if total_n > 0:
            depths = np.concatenate(
                [r['depths'] for r in results if len(r['depths']) > 0]
            )
        else:
            depths = np.empty(0, dtype=np.int32)

        n_features = len(self.feature_names)
        feat_sums = np.zeros(n_features, dtype=np.float64)
        kmer_nonzero = 0
        for r in results:
            feat_sums += r['feat_sums']
            kmer_nonzero += r['kmer_nonzero']

        return {
            'n': total_n,
            'n_chrom': len(chroms),
            'depths': depths,
            'feat_sums': feat_sums,
            'kmer_nonzero': kmer_nonzero,
        }

    def print_statistics(self, stats):
        n = stats['n']
        if n == 0:
            print("没有数据可显示统计信息")
            return

        depths = stats['depths']
        feat_sums = stats['feat_sums']

        print("\n" + "=" * 60)
        print("特征提取统计:")
        print("=" * 60)
        print(f"总位点数: {n:,}")
        print(f"染色体数: {stats['n_chrom']}")
        print("\n覆盖深度统计:")
        print(f"  最小值: {int(depths.min())}")
        print(f"  平均值: {depths.mean():.2f}")
        print(f"  中位数: {int(np.median(depths))}")
        print(f"  最大值: {int(depths.max())}")

        print("\n各特征均值:")
        named = STAT_FEATURES + GENOME_FEAT_NAMES
        for i, name in enumerate(named):
            if i < len(feat_sums):
                print(f"  {name}: {feat_sums[i] / n:.4f}")

        kmer_total = n * KMER_DIM
        kmer_ratio = stats['kmer_nonzero'] / kmer_total if kmer_total > 0 else 0.0
        print(f"\nk-mer: {KMER_DIM} 维 (k={KMER_K}), 非零比例: {kmer_ratio:.4f}")
        print("=" * 60)


def main():
    global KMER_K, KMER_DIM, KMER_FEATURE_NAMES, ALL_FEATURES

    parser = argparse.ArgumentParser(
        description='从二进制位点目录提取双峰特征 + 基因组 + k-mer'
    )
    parser.add_argument('--input-dir', '-i', required=True)
    parser.add_argument('--output', '-o', required=True)
    parser.add_argument('--min-depth', '-d', type=int, default=4)
    parser.add_argument('--processes', '-p', type=int, default=None)
    parser.add_argument('--no-filter', action='store_true')
    parser.add_argument('--ref', type=str, required=True)
    parser.add_argument('--kmer-k', type=int, default=7,
                        help='k-mer 半窗（前后各 k bp），默认 3，对应 7bp/28维')
    args = parser.parse_args()

    if not os.path.exists(args.ref + '.fai'):
        print(f"错误：{args.ref}.fai 不存在，请先运行 samtools faidx {args.ref}")
        sys.exit(1)

    # 用命令行参数覆盖全局
    KMER_K = args.kmer_k
    KMER_DIM = 4 * (2 * KMER_K + 1)
    KMER_FEATURE_NAMES = [f'kmer_{i}' for i in range(KMER_DIM)]
    ALL_FEATURES = STAT_FEATURES + GENOME_FEAT_NAMES + KMER_FEATURE_NAMES

    print(f"k-mer: k={KMER_K}, 维度={KMER_DIM}, 特征总维度={len(ALL_FEATURES)}")

    # --no-filter 时 min_depth=0，相当于不过滤
    min_depth = args.min_depth if not args.no_filter else 0
    extractor = CpGFeatureExtractor(min_depth=min_depth, ref_path=args.ref)

    output_dir = os.path.dirname(os.path.abspath(args.output)) or os.getcwd()
    tmp_dir = os.path.join(output_dir, f".tmp_cpg_features_{os.getpid()}")

    try:
        results = extractor.extract_features_parallel(
            args.input_dir, tmp_dir, n_processes=args.processes
        )
        if not results or all(r['n_written'] == 0 for r in results):
            print("特征提取后数据为空")
            sys.exit(1)

        stats = extractor.merge_results(results, args.output)
        extractor.print_statistics(stats)
    except Exception as e:
        print(f"处理过程中出错: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    finally:
        if os.path.isdir(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()