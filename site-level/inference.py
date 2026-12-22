#!/usr/bin/env python3
"""
甲基化推理流水线（纯CPU版）- 单文件整合版 9.9
- spawn 启动 + 顶层无 torch + MALLOC_ARENA_MAX=2
- 核分配改为纯算法策略：Extractor 2/5 核（上限 32）、Inferencer 剩余核（sqrt 进程数、4~8 线程）
- GenomeFeatureExtractor 用 pysam.FastaFile，进程级 _FASTA 共享
- Inferencer 延迟窗口展开，batch_size 默认 2048
- 输出与原 9.3 版逐位等价
"""

import os
import sys
import time
import argparse
import logging
import queue
import struct
import mmap
import glob
import shutil
import tempfile
import math
import multiprocessing as mp
from multiprocessing import Process, Queue, cpu_count
from typing import List, Optional

# 在 import numpy/pysam 之前设置，spawn 子进程继承
os.environ.setdefault('MALLOC_ARENA_MAX', '2')
os.environ.setdefault('MALLOC_TRIM_THRESHOLD_', '131072')
os.environ.setdefault('MALLOC_MMAP_THRESHOLD_', '131072')

import numpy as np
import pysam

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

RECORD_SIZE = 12
REGION_ROWS = 10000
RESULT_BATCH_SIZE = 2000
EPS = 1e-8

RECORD_DTYPE = np.dtype([('pos', '<i8'), ('logit', '<f4')])

KMER_MAPPING = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
KMER_K = 3
KMER_DIM = 4 * (2 * KMER_K + 1)
FEATURE_DIM = 15 + KMER_DIM + 1
KMER_FETCH_CHUNK_SPAN = 2_000_000

STAT_FEATURES = [
    'ratio_high', 'log_odds', 'mean_low', 'mean_high', 'gap',
    'std_low', 'std_high', 'logit_min', 'logit_max', 'logit_iqr', 'log1p_depth',
]
GENOME_FEATURES = ['genome_gc', 'genome_cpg_density', 'genome_oe', 'genome_complexity']
ALL_FEATURES = STAT_FEATURES + GENOME_FEATURES

_FASTA = None


def _init_extractor(ref_path):
    global _FASTA
    if _FASTA is not None:
        return
    if ref_path and os.path.exists(ref_path):
        try:
            _FASTA = pysam.FastaFile(ref_path)
        except Exception as e:
            logger.warning(f"无法打开 FASTA {ref_path}: {e}")
            _FASTA = None


# ============================================================
# GenomeFeatureExtractor（pysam 版）
# ============================================================
class GenomeFeatureExtractor:
    def __init__(self, fasta_path: str, window: int = 100):
        if not os.path.exists(fasta_path):
            raise FileNotFoundError(f"FASTA 文件不存在: {fasta_path}")
        if not os.path.exists(fasta_path + ".fai"):
            raise FileNotFoundError(f"请先建立索引: samtools faidx {fasta_path}")
        self.fasta_path = fasta_path
        self.window = window
        self._fasta = None

    @property
    def fasta(self):
        global _FASTA
        if _FASTA is not None:
            return _FASTA
        if self._fasta is None:
            self._fasta = pysam.FastaFile(self.fasta_path)
        return self._fasta

    def _fetch_region(self, chrom, start, end):
        try:
            if start < 0:
                start = 0
            seq = self.fasta.fetch(chrom, start, end)
            return seq.upper() if seq else None
        except (KeyError, ValueError):
            return None

    def compute_batch(self, chrom, positions) -> np.ndarray:
        if positions is None or len(positions) == 0:
            return np.empty((0, 4), dtype=np.float32)

        unique_pos, inverse_idx = np.unique(positions, return_inverse=True)
        positions = unique_pos.tolist()

        min_pos = min(positions)
        max_pos = max(positions)
        ext_start = min_pos - self.window
        ext_end = max_pos + self.window + 1
        seq_raw = self._fetch_region(chrom, ext_start, ext_end)

        if seq_raw is None:
            raise ValueError(
                f"染色体 '{chrom}' 在参考基因组 '{self.fasta_path}' 中不存在！\n"
                f"请检查染色体命名是否一致、是否用了同一版本参考基因组。\n"
                f"  samtools faidx {self.fasta_path} | cut -f1 | head -20"
            )

        seq_len = len(seq_raw)
        offset = ext_start
        features = np.zeros((len(positions), 4), dtype=np.float32)

        for i, pos in enumerate(positions):
            start = pos - self.window - offset
            end = pos + self.window + 1 - offset
            if start < 0:
                start = 0
            if end > seq_len:
                end = seq_len

            sub_seq = seq_raw[start:end]
            sub_len = len(sub_seq)
            if sub_len == 0:
                features[i] = [0.5, 0.0, 0.5, 0.5]
                continue

            gc_count = sub_seq.count('G') + sub_seq.count('C')
            gc_ratio = gc_count / sub_len

            cpg_count = sub_seq.count('CG')
            cpg_density = cpg_count / sub_len

            c_count = sub_seq.count('C')
            g_count = sub_seq.count('G')
            cpg_oe = (cpg_count * sub_len) / (c_count * g_count) if (c_count > 0 and g_count > 0) else 0.0

            if sub_len >= 4:
                kmers = set()
                for j in range(sub_len - 3):
                    kmers.add(sub_seq[j:j+4])
                max_possible = min(256, sub_len - 3)
                complexity = len(kmers) / max_possible
            else:
                complexity = 0.5

            features[i] = [gc_ratio, cpg_density, cpg_oe, complexity]

        return features[inverse_idx].astype(np.float32)

    def invalidate_cache(self):
        pass


# ============================================================
# k-mer
# ============================================================
def encode_kmer_seq(seq):
    vec = np.zeros(KMER_DIM, dtype=np.float32)
    for i, b in enumerate(seq):
        idx = KMER_MAPPING.get(b, -1)
        if idx >= 0:
            vec[i * 4 + idx] = 1.0
    return vec


def _fill_kmer_from_seq(seq, block_min, positions, out, start_idx, end_idx):
    k = KMER_K
    win = 2 * k + 1
    L = len(seq)
    for t in range(start_idx, end_idx):
        pos = positions[t]
        start = pos - k - block_min
        end = start + win
        if start < 0 or end > L:
            continue
        sub = seq[start:end]
        if len(sub) != win:
            continue
        out[t] = encode_kmer_seq(sub)


def extract_kmer_batch(chrom, positions):
    N = len(positions)
    out = np.zeros((N, KMER_DIM), dtype=np.float32)
    if _FASTA is None or N == 0:
        return out

    k = KMER_K
    i = 0
    while i < N:
        block_min = max(0, positions[i] - k)
        block_max = block_min + KMER_FETCH_CHUNK_SPAN

        j = i
        while j < N and positions[j] + k + 1 <= block_max:
            j += 1
        if j == i:
            j = i + 1
            block_max = positions[i] + k + 1

        try:
            seq = _FASTA.fetch(chrom, block_min, block_max).upper()
        except (KeyError, ValueError):
            i = j
            continue

        if seq:
            _fill_kmer_from_seq(seq, block_min, positions, out, i, j)
        i = j

    return out


# ============================================================
# 双峰统计 / 特征变换
# ============================================================
def calc_bimodal_batch(logits_list):
    N = len(logits_list)
    if N == 0:
        return np.zeros((0, 11), dtype=np.float32)

    result = np.zeros((N, 11), dtype=np.float32)
    for i, logits in enumerate(logits_list):
        if len(logits) == 0:
            continue
        arr = np.asarray(logits, dtype=np.float64)
        depth = len(arr)

        low_mask = arr < 0
        high_mask = ~low_mask
        n_low = int(low_mask.sum())
        n_high = int(high_mask.sum())

        ratio_high = n_high / depth
        ratio_low = 1.0 - ratio_high
        log_odds = float(np.log((ratio_high + EPS) / (ratio_low + EPS)))

        mean_low = float(arr[low_mask].mean()) if n_low > 0 else 0.0
        mean_high = float(arr[high_mask].mean()) if n_high > 0 else 0.0
        gap = mean_high - mean_low

        std_low = float(arr[low_mask].std(ddof=0)) if n_low > 1 else 0.0
        std_high = float(arr[high_mask].std(ddof=0)) if n_high > 1 else 0.0

        logit_min = float(arr.min())
        logit_max = float(arr.max())
        if depth > 1:
            q1, q3 = np.percentile(arr, [25, 75])
            logit_iqr = float(q3 - q1)
        else:
            logit_iqr = 0.0

        log1p_depth = float(np.log1p(depth))

        result[i] = [
            ratio_high, log_odds, mean_low, mean_high, gap,
            std_low, std_high, logit_min, logit_max, logit_iqr, log1p_depth
        ]
    return result


def apply_transform(X_raw, scaler):
    idx = {c: i for i, c in enumerate(scaler['cols'])}
    X = X_raw.astype(np.float64).copy()

    for c in ['log_odds', 'mean_low', 'mean_high', 'logit_min', 'logit_max']:
        if c in idx:
            j = idx[c]
            X[:, j] = np.sign(X[:, j]) * np.log1p(np.abs(X[:, j]))

    for c in ['gap', 'std_low', 'std_high', 'logit_iqr']:
        if c in idx:
            j = idx[c]
            X[:, j] = np.log1p(np.maximum(X[:, j], 0))

    if 'genome_cpg_density' in idx:
        X[:, idx['genome_cpg_density']] *= 10.0

    X = (X - scaler['mean']) / scaler['std']
    return X.astype(np.float32)


def mean_sigmoid(logits):
    if len(logits) == 0:
        return 0.5
    arr = np.asarray(logits, dtype=np.float32)
    probs = 1.0 / (1.0 + np.exp(-arr))
    return float(np.mean(probs))


# ============================================================
# 二进制读取器
# ============================================================
class BinarySiteReader:
    __slots__ = ('bin_path', 'f', 'mm', 'num_records')

    def __init__(self, bin_path):
        self.bin_path = bin_path
        self.f = open(bin_path, 'rb')
        self.mm = mmap.mmap(self.f.fileno(), 0, prot=mmap.PROT_READ)
        self.num_records = os.path.getsize(bin_path) // RECORD_SIZE

    def close(self):
        if hasattr(self, 'mm') and self.mm:
            self.mm.close()
        if hasattr(self, 'f') and self.f:
            self.f.close()

    def fetch_by_index(self, start_idx, end_idx):
        start_idx = max(0, start_idx)
        end_idx = min(self.num_records, end_idx)
        if start_idx >= end_idx:
            return np.empty(0, dtype=RECORD_DTYPE)
        arr = np.frombuffer(self.mm, dtype=RECORD_DTYPE,
                            count=end_idx - start_idx,
                            offset=start_idx * RECORD_SIZE)
        return arr.copy()


# ============================================================
# Reader 进程
# ============================================================
def reader_worker(input_dir, region_q, window_size, min_depth):
    pid = os.getpid()
    logger.info(f"[Reader {pid}] 启动")
    bin_files = sorted(glob.glob(os.path.join(input_dir, "*.bin")))
    if not bin_files:
        raise FileNotFoundError(f"在 {input_dir} 中未找到任何 .bin 文件")

    for bin_path in bin_files:
        chrom = os.path.basename(bin_path).replace('.bin', '')
        reader = BinarySiteReader(bin_path)
        num_records = reader.num_records
        if num_records == 0:
            reader.close()
            continue

        core_blocks = []
        start = 0
        while start < num_records:
            end = min(start + REGION_ROWS, num_records)
            while end < num_records:
                pos_prev = struct.unpack_from('<q', reader.mm, (end - 1) * RECORD_SIZE)[0]
                pos_curr = struct.unpack_from('<q', reader.mm, end * RECORD_SIZE)[0]
                if pos_prev == pos_curr:
                    end += 1
                else:
                    break
            core_blocks.append((start, end))
            start = end

        for core_start, core_end in core_blocks:
            core_size = core_end - core_start
            max_extend_records = max(512, core_size // 2)

            fetch_start = core_start
            if fetch_start > 0:
                pos_depth = {}
                pos_order = []
                idx = core_start - 1
                scan_count = 0
                while idx >= 0 and len(pos_order) < window_size * 2 and scan_count < max_extend_records:
                    pos = struct.unpack_from('<q', reader.mm, idx * RECORD_SIZE)[0]
                    pos_depth[pos] = pos_depth.get(pos, 0) + 1
                    if pos not in pos_order:
                        pos_order.append(pos)
                    idx -= 1
                    scan_count += 1
                valid_positions = [p for p in pos_order if pos_depth[p] >= min_depth]
                fetch_start = idx + 1 if len(valid_positions) >= window_size else core_start

            fetch_end = core_end
            if fetch_end < num_records:
                pos_depth = {}
                pos_order = []
                idx = core_end
                scan_count = 0
                while idx < num_records and len(pos_order) < window_size * 2 and scan_count < max_extend_records:
                    pos = struct.unpack_from('<q', reader.mm, idx * RECORD_SIZE)[0]
                    pos_depth[pos] = pos_depth.get(pos, 0) + 1
                    if pos not in pos_order:
                        pos_order.append(pos)
                    idx += 1
                    scan_count += 1
                valid_positions = [p for p in pos_order if pos_depth[p] >= min_depth]
                fetch_end = idx if len(valid_positions) >= window_size else core_end

            region_q.put((chrom, max(0, fetch_start), min(num_records, fetch_end), core_start, core_end))

        reader.close()
    logger.info(f"[Reader {pid}] 读取完成")


# ============================================================
# Extractor 进程
# ============================================================
def extractor_worker(region_q, feature_q, result_q, stats_q, bin_dir,
                     window_size, min_depth, extractor_id, ref_path, scaler, kmer_k):
    global KMER_K, KMER_DIM
    KMER_K = kmer_k
    KMER_DIM = 4 * (2 * kmer_k + 1)

    pid = os.getpid()
    logger.info(f"[Extractor {extractor_id} ({pid})] 启动 (k={KMER_K}, kmer_dim={KMER_DIM})")

    _init_extractor(ref_path)

    genome_extractor = None
    if ref_path and os.path.exists(ref_path):
        try:
            genome_extractor = GenomeFeatureExtractor(ref_path, window=100)
            _ = genome_extractor.fasta
            logger.info(f"[Extractor {extractor_id}] 加载 GenomeFeatureExtractor (pysam)")
        except Exception as e:
            logger.warning(f"[Extractor {extractor_id}] GenomeFeatureExtractor 加载失败: {e}")

    current_reader = None
    current_chrom = None
    result_buffer = []
    stats = {'total': 0, 'failed_depth': 0, 'failed_window': 0, 'success': 0}

    def get_reader(chrom):
        nonlocal current_reader, current_chrom
        if current_chrom != chrom:
            if current_reader:
                current_reader.close()
            bin_path = os.path.join(bin_dir, f"{chrom}.bin")
            if not os.path.exists(bin_path):
                raise FileNotFoundError(f"染色体文件不存在: {bin_path}")
            current_reader = BinarySiteReader(bin_path)
            current_chrom = chrom
        return current_reader

    def flush_result_buffer():
        nonlocal result_buffer
        if result_buffer:
            result_q.put(result_buffer)
            result_buffer = []

    while True:
        try:
            task = region_q.get(timeout=0.01)
        except queue.Empty:
            if result_buffer and len(result_buffer) >= RESULT_BATCH_SIZE // 2:
                flush_result_buffer()
            continue

        if task is None:
            flush_result_buffer()
            break

        chrom, fetch_start, fetch_end, core_start, core_end = task
        reader = get_reader(chrom)
        raw = reader.fetch_by_index(fetch_start, fetch_end)
        n_raw = len(raw)
        if n_raw == 0:
            continue

        positions = raw['pos']
        logits_all = raw['logit']

        change = np.empty(n_raw, dtype=bool)
        change[0] = True
        np.not_equal(positions[1:], positions[:-1], out=change[1:])
        group_start = np.flatnonzero(change)
        group_count = np.diff(np.append(group_start, n_raw))
        unique_pos = positions[group_start]
        n_unique = group_start.shape[0]
        group_first_gidx = fetch_start + group_start
        is_core = (group_first_gidx >= core_start) & (group_first_gidx < core_end)

        if genome_extractor is not None:
            genome_feats_all = genome_extractor.compute_batch(chrom, unique_pos)
            if not isinstance(genome_feats_all, np.ndarray):
                genome_feats_all = np.asarray(genome_feats_all, dtype=np.float32)
        else:
            genome_feats_all = None

        valid_mask = group_count >= min_depth
        valid_unique_idx = np.flatnonzero(valid_mask)
        n_valid = valid_unique_idx.shape[0]

        core_unique_idx = np.flatnonzero(is_core)
        core_depth = group_count[core_unique_idx]
        fd_mask = core_depth < min_depth
        failed_depth_idx = core_unique_idx[fd_mask]
        cand_idx = core_unique_idx[~fd_mask]

        valid_idx_of_unique = np.full(n_unique, -1, dtype=np.int64)
        valid_idx_of_unique[valid_unique_idx] = np.arange(n_valid)
        v_idx = valid_idx_of_unique[cand_idx]
        start_v = v_idx - window_size
        end_v = v_idx + window_size + 1
        ok = (start_v >= 0) & (end_v <= n_valid)
        failed_window_idx = cand_idx[~ok]

        stats['total'] += core_unique_idx.shape[0]
        stats['failed_depth'] += int(fd_mask.sum())
        stats['failed_window'] += int((~ok).sum())

        for gi in failed_depth_idx:
            s, c = group_start[gi], group_count[gi]
            result_buffer.append((chrom, int(unique_pos[gi]), mean_sigmoid(logits_all[s:s + c]), int(c)))
            if len(result_buffer) >= RESULT_BATCH_SIZE:
                flush_result_buffer()
        for gi in failed_window_idx:
            s, c = group_start[gi], group_count[gi]
            result_buffer.append((chrom, int(unique_pos[gi]), mean_sigmoid(logits_all[s:s + c]), int(c)))
            if len(result_buffer) >= RESULT_BATCH_SIZE:
                flush_result_buffer()

        n_sites = int(ok.sum())
        stats['success'] += n_sites
        if n_sites > 0:
            site_idx = cand_idx[ok]
            ok_start_v = start_v[ok]
            ok_end_v = end_v[ok]

            diff = (np.bincount(ok_start_v, minlength=n_valid + 1)
                    - np.bincount(ok_end_v, minlength=n_valid + 1))
            covered = np.cumsum(diff[:-1]) > 0
            needed_valid_idx = np.flatnonzero(covered)
            M = needed_valid_idx.shape[0]
            needed_unique_idx = valid_unique_idx[needed_valid_idx]
            all_needed_positions = unique_pos[needed_unique_idx]

            needed_gs = group_start[needed_unique_idx]
            needed_cnt = group_count[needed_unique_idx]
            logits_batch = [logits_all[needed_gs[t]:needed_gs[t] + needed_cnt[t]] for t in range(M)]
            stat_feature_matrix = calc_bimodal_batch(logits_batch)

            if genome_feats_all is not None:
                genome_feat_matrix = genome_feats_all[needed_unique_idx].astype(np.float32, copy=False)
            else:
                genome_feat_matrix = np.full((M, 4), [0.5, 0.0, 0.5, 0.5], dtype=np.float32)

            sg = np.empty((M, 15), dtype=np.float32)
            sg[:, :11] = stat_feature_matrix
            sg[:, 11:] = genome_feat_matrix
            sg = apply_transform(sg, scaler)

            kmer_matrix = extract_kmer_batch(chrom, all_needed_positions)

            feature_matrix = np.empty((M, 15 + KMER_DIM), dtype=np.float32)
            feature_matrix[:, :15] = sg
            feature_matrix[:, 15:] = kmer_matrix

            needed_pos_to_local = np.full(n_valid, -1, dtype=np.int64)
            needed_pos_to_local[needed_valid_idx] = np.arange(M)
            start_local = needed_pos_to_local[ok_start_v]
            end_local = needed_pos_to_local[ok_end_v - 1] + 1
            core_indices = np.stack([start_local, end_local], axis=1)

            packet = {
                'chrom': chrom,
                'num_sites': n_sites,
                'feature_matrix': feature_matrix,
                'positions_array': all_needed_positions,
                'core_indices': core_indices,
                'pos_list': unique_pos[site_idx],
                'depth_list': group_count[site_idx].astype(np.int32),
            }
            feature_q.put(packet)

    if current_reader:
        current_reader.close()
    stats_q.put(stats)
    logger.info(f"[Extractor {extractor_id}] 完成: 总{stats['total']}, "
                f"深度不足{stats['failed_depth']}, 窗口不足{stats['failed_window']}, 成功{stats['success']}")


# ============================================================
# Inferencer 进程
# ============================================================
def inferencer_worker(feature_q, result_q, model_path,
                      window_size, batch_size,
                      inferencer_id, threads):
    import torch
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)

    pid = os.getpid()
    logger.info(f"[Inferencer {inferencer_id} ({pid})] 启动 (threads={threads})")

    try:
        from model import create_model
    except ImportError as e:
        logger.error(f"无法导入 model 模块: {e}")
        raise

    device = torch.device('cpu')
    ckpt = torch.load(model_path, map_location='cpu')
    config = ckpt['config'].copy()
    config['seq_len'] = 2 * window_size + 1

    model = create_model(config)
    model.load_state_dict(ckpt['model_state_dict'])
    model = model.to(device)
    model.eval()
    del ckpt

    buffer_packets = []
    buffer_num_sites = 0
    buffer_chrom = None
    result_buffer = []
    last_flush_time = time.time()
    FLUSH_TIMEOUT = 0.05
    seq_len = 2 * window_size + 1
    _arange = np.arange(seq_len, dtype=np.int64)

    def flush_result_buffer():
        nonlocal result_buffer
        if result_buffer:
            result_q.put(result_buffer)
            result_buffer = []

    def flush_infer_buffer():
        nonlocal buffer_packets, buffer_num_sites, buffer_chrom
        if not buffer_packets:
            return

        all_windows = []
        all_pos = []
        all_depth = []
        all_chrom = []

        for chrom, fm, pa, ci, pl, dl in buffer_packets:
            starts = ci[:, 0]
            indices = starts[:, None] + _arange[None, :]
            win = fm[indices]
            delta = pa[indices] - pl[:, None]
            off = (np.sign(delta) * np.log1p(np.abs(delta))).astype(np.float32)
            off = off.reshape(len(ci), seq_len, 1)
            full = np.concatenate([win, off], axis=2).astype(np.float32)
            all_windows.append(full)
            all_pos.append(pl)
            all_depth.append(dl)
            all_chrom.extend([chrom] * len(pl))

        X = torch.from_numpy(np.concatenate(all_windows, axis=0))
        with torch.no_grad():
            outputs = model(X)
            probs = torch.sigmoid(outputs).cpu().numpy().flatten()

        pos_cat = np.concatenate(all_pos)
        depth_cat = np.concatenate(all_depth)
        n = len(probs)
        for idx in range(n):
            result_buffer.append((all_chrom[idx], int(pos_cat[idx]),
                                  float(probs[idx]), int(depth_cat[idx])))
            if len(result_buffer) >= RESULT_BATCH_SIZE:
                flush_result_buffer()

        buffer_packets = []
        buffer_num_sites = 0
        buffer_chrom = None

    def process_packet(packet):
        nonlocal buffer_packets, buffer_num_sites, buffer_chrom

        chrom = packet['chrom']
        if buffer_chrom is not None and buffer_chrom != chrom:
            flush_infer_buffer()
        buffer_chrom = chrom

        buffer_packets.append((
            chrom,
            packet['feature_matrix'],
            packet['positions_array'],
            packet['core_indices'],
            packet['pos_list'],
            packet['depth_list'],
        ))
        buffer_num_sites += packet['num_sites']

    while True:
        try:
            packet = feature_q.get(timeout=0.01)
        except queue.Empty:
            if buffer_num_sites > 0 and (time.time() - last_flush_time) >= FLUSH_TIMEOUT:
                flush_infer_buffer()
                last_flush_time = time.time()
            continue

        if packet is None:
            flush_infer_buffer()
            flush_result_buffer()
            break

        process_packet(packet)
        if buffer_num_sites >= batch_size:
            flush_infer_buffer()
            last_flush_time = time.time()
            if result_buffer:
                flush_result_buffer()

    logger.info(f"[Inferencer {inferencer_id}] 完成")


# ============================================================
# Writer / 合并 / Monitor
# ============================================================
def writer_worker(result_q, temp_dir, writer_id, batch_write=32768):
    pid = os.getpid()
    temp_file_path = os.path.join(temp_dir, f"part_{writer_id:04d}.bed")
    logger.info(f"[Writer {writer_id} ({pid})] 启动: {temp_file_path}")
    count = 0
    buffer_lines = []
    with open(temp_file_path, 'w') as f:
        while True:
            try:
                item = result_q.get(timeout=0.01)
            except queue.Empty:
                continue
            if item is None:
                break
            if not isinstance(item, list):
                item = [item]
            for chrom, pos, prob, depth in item:
                buffer_lines.append(f"{chrom}\t{pos}\t{pos+1}\t{prob:.6f}\t{depth}\n")
                count += 1
                if len(buffer_lines) >= batch_write:
                    f.writelines(buffer_lines)
                    buffer_lines.clear()
        if buffer_lines:
            f.writelines(buffer_lines)
    logger.info(f"[Writer {writer_id}] 写入 {count:,} 行")


def merge_sort_temp_files(temp_dir, output_path, no_sort=False):
    temp_files = sorted(glob.glob(os.path.join(temp_dir, "part_*.bed")))
    valid_files = [f for f in temp_files if os.path.exists(f) and os.path.getsize(f) > 0]
    if not valid_files:
        logger.warning("没有临时文件可合并")
        return

    if no_sort:
        if len(valid_files) == 1:
            os.rename(valid_files[0], output_path)
        else:
            with open(output_path, 'w') as out_f:
                for tf in valid_files:
                    with open(tf, 'r') as in_f:
                        out_f.write(in_f.read())
                    os.remove(tf)
        return

    import subprocess
    try:
        subprocess.check_call(["sort", "-S", "1G", "-k1,1", "-k2,2n", "-o", output_path] + valid_files)
        for tf in valid_files:
            os.remove(tf)
    except (subprocess.CalledProcessError, FileNotFoundError):
        logger.warning("sort 命令不可用，回退到内存排序")
        with open(output_path, 'w') as out_f:
            for tf in valid_files:
                with open(tf, 'r') as in_f:
                    out_f.write(in_f.read())
                os.remove(tf)
        with open(output_path, 'r') as f:
            lines = f.readlines()
        lines.sort(key=lambda x: (x.split('\t')[0], int(x.split('\t')[1])))
        with open(output_path, 'w') as f:
            f.writelines(lines)


def monitor_worker(queues, stop_q, interval):
    pid = os.getpid()
    logger.info(f"[Monitor {pid}] 启动")
    while True:
        try:
            for _ in range(int(interval / 0.5)):
                try:
                    if stop_q.get(timeout=0.5) is None:
                        return
                except queue.Empty:
                    continue
            status = " | ".join([f"{n}: {q.qsize()}" for n, q in queues.items() if q])
            logger.info(f"[Monitor {pid}] {status}")
        except KeyboardInterrupt:
            break


# ============================================================
# 核分配：纯算法策略（无用户参数）
# ============================================================
def calculate_core_allocation(total_cores):
    """
    纯算法策略：
      - Extractor: 2/5 剩余核，1核1进程，上限 32（Amdahl 拐点）
      - Inferencer: 剩余全部核，进程数 = sqrt(inf_cores)，线程强制 [4, 8]
      - Extractor 触顶后，多出的核自动转给 Inferencer
    """
    AUX = 3
    remaining = max(2, total_cores - AUX)

    EXTRACT_PROC_CAP = 32
    INFER_THREADS_MIN = 4
    INFER_THREADS_MAX = 8

    # Extractor: 2/5 剩余核，1核1进程
    ext_wanted = max(1, int(remaining * 2 / 5))
    n_extract = min(EXTRACT_PROC_CAP, ext_wanted)

    # Inferencer: 剩余核全给它
    inf_cores = remaining - n_extract

    # 进程数 = sqrt(inf_cores)
    n_infer = max(1, int(round(math.sqrt(inf_cores))))

    # 线程太少 → 减进程
    if inf_cores // n_infer < INFER_THREADS_MIN:
        n_infer = max(1, inf_cores // INFER_THREADS_MIN)

    # 线程太多 → 加进程
    if math.ceil(inf_cores / n_infer) > INFER_THREADS_MAX:
        n_infer = max(1, math.ceil(inf_cores / INFER_THREADS_MAX))

    threads_per = min(INFER_THREADS_MAX, max(1, math.ceil(inf_cores / n_infer)))

    return {
        'writer_processes': 1,
        'reader_processes': 1,
        'monitor_processes': 1,
        'infer_processes': n_infer,
        'infer_threads_per_process': threads_per,
        'extract_processes': n_extract,
        'total_cores': total_cores,
    }


# ============================================================
# main
# ============================================================
def main():
    global KMER_K, KMER_DIM, FEATURE_DIM

    import torch

    parser = argparse.ArgumentParser(description='甲基化推理流水线 - 单文件版 9.9')
    parser.add_argument('-i', '--input-dir', required=True)
    parser.add_argument('-m', '--model', required=True)
    parser.add_argument('-o', '--output', required=True)
    parser.add_argument('-t', '--total-cores', type=int, default=None)
    parser.add_argument('--min-depth', type=int, default=4)
    parser.add_argument('--window-size', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=2048)
    parser.add_argument('--monitor-interval', type=float, default=0.0)
    parser.add_argument('--no-sort', action='store_true')
    parser.add_argument('--ref', type=str, required=True)
    parser.add_argument('--kmer-k', type=int, default=7)
    args = parser.parse_args()

    if not os.path.exists(args.ref + '.fai'):
        logger.error(f"{args.ref}.fai 不存在，请先运行 samtools faidx {args.ref}")
        sys.exit(1)

    KMER_K = args.kmer_k
    KMER_DIM = 4 * (2 * KMER_K + 1)
    FEATURE_DIM = 15 + KMER_DIM + 1
    logger.info(f"k-mer: k={KMER_K}, dim={KMER_DIM}, feature_dim={FEATURE_DIM}")

    logger.info(f"加载 checkpoint: {args.model}")
    ckpt = torch.load(args.model, map_location='cpu')
    if 'scaler' not in ckpt:
        raise ValueError("checkpoint 里没有 scaler，请用新版 train.py 重新训练")
    scaler = ckpt['scaler']
    ckpt_input_dim = ckpt.get('config', {}).get('input_dim', None)
    del ckpt

    if ckpt_input_dim is not None and ckpt_input_dim != FEATURE_DIM:
        logger.error(f"checkpoint input_dim={ckpt_input_dim} != feature_dim={FEATURE_DIM}")
        sys.exit(1)

    total_cores = args.total_cores or cpu_count()
    alloc = calculate_core_allocation(total_cores)

    logger.info("=" * 60)
    logger.info(f"总核数: {alloc['total_cores']}")
    logger.info(f"  Reader: {alloc['reader_processes']}进程 | Extractor: {alloc['extract_processes']}进程")
    logger.info(f"  Inferencer: {alloc['infer_processes']}进程, 每进程 {alloc['infer_threads_per_process']} 线程")
    logger.info(f"  Writer: {alloc['writer_processes']}进程 | Monitor: {alloc['monitor_processes']}进程")
    logger.info(f"  总进程数: {alloc['reader_processes'] + alloc['extract_processes'] + alloc['infer_processes'] + alloc['writer_processes'] + alloc['monitor_processes']}")
    logger.info(f"特征维度: {FEATURE_DIM} (15统计/基因组 + {KMER_DIM} k-mer + 1偏移)")
    logger.info(f"batch_size: {args.batch_size}")
    logger.info("=" * 60)

    region_q = Queue(maxsize=16)
    feature_q = Queue(maxsize=6)
    result_q = Queue(maxsize=12)
    monitor_stop_q = Queue(maxsize=1)
    stats_q = Queue(maxsize=alloc['extract_processes'])

    output_dir = os.path.dirname(os.path.abspath(args.output)) or '.'
    temp_dir = tempfile.mkdtemp(prefix="tmp_writer_", dir=output_dir)
    logger.info(f"临时目录: {temp_dir}")

    reader = Process(target=reader_worker, args=(args.input_dir, region_q, args.window_size, args.min_depth))
    reader.daemon = True
    reader.start()

    extractors = []
    for i in range(alloc['extract_processes']):
        p = Process(target=extractor_worker,
                    args=(region_q, feature_q, result_q, stats_q, args.input_dir,
                          args.window_size, args.min_depth, i, args.ref, scaler, KMER_K))
        p.daemon = True
        p.start()
        extractors.append(p)

    inferencers = []
    for j in range(alloc['infer_processes']):
        p = Process(target=inferencer_worker,
                    args=(feature_q, result_q, args.model, args.window_size,
                          args.batch_size, j, alloc['infer_threads_per_process']))
        p.daemon = True
        p.start()
        inferencers.append(p)

    writers = []
    for w_id in range(alloc['writer_processes']):
        p = Process(target=writer_worker, args=(result_q, temp_dir, w_id))
        p.daemon = True
        p.start()
        writers.append(p)

    monitor = None
    if args.monitor_interval > 0:
        monitor = Process(target=monitor_worker,
                          args=({'region': region_q, 'feature': feature_q, 'result': result_q},
                                monitor_stop_q, args.monitor_interval))
        monitor.daemon = True
        monitor.start()

    reader.join()
    for _ in range(alloc['extract_processes']):
        region_q.put(None)
    for p in extractors:
        p.join()

    total_stats = {'total': 0, 'failed_depth': 0, 'failed_window': 0, 'success': 0}
    for _ in range(alloc['extract_processes']):
        try:
            s = stats_q.get(timeout=5)
            for k in total_stats:
                total_stats[k] += s[k]
        except queue.Empty:
            pass

    logger.info("=" * 60)
    logger.info(f"总位点: {total_stats['total']:,}")
    logger.info(f"深度不足: {total_stats['failed_depth']:,} ({total_stats['failed_depth']/max(1,total_stats['total'])*100:.2f}%)")
    logger.info(f"窗口不足: {total_stats['failed_window']:,} ({total_stats['failed_window']/max(1,total_stats['total'])*100:.2f}%)")
    logger.info(f"成功推理: {total_stats['success']:,} ({total_stats['success']/max(1,total_stats['total'])*100:.2f}%)")
    logger.info("=" * 60)

    for _ in range(alloc['infer_processes']):
        feature_q.put(None)
    for p in inferencers:
        p.join()

    for _ in range(alloc['writer_processes']):
        result_q.put(None)
    for p in writers:
        p.join()

    if monitor:
        monitor_stop_q.put(None)
        monitor.join(timeout=args.monitor_interval + 2)
        if monitor.is_alive():
            monitor.terminate()
            monitor.join()

    merge_sort_temp_files(temp_dir, args.output, args.no_sort)
    shutil.rmtree(temp_dir, ignore_errors=True)
    logger.info("流水线完成")


if __name__ == '__main__':
    try:
        mp.set_start_method('spawn', force=True)
        logger.info("启动方式: spawn")
    except RuntimeError as e:
        logger.warning(f"spawn 不可用，回退 fork: {e}")
        mp.set_start_method('fork', force=True)
    main()