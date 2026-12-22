#!/usr/bin/env python3
"""
预处理脚本：双峰 + 基因组 + k-mer -> .pt
按染色体切分任务，多进程并行，减少内存峰值

流程：
  1. 主进程读 CSV，变换 + 标准化
  2. 按 chrom 切成子任务，多进程并行构造窗口
  3. 每条染色体输出一个临时 .pt 文件
  4. 主进程按顺序合并，输出最终 .pt

内存峰值 ≈ 主进程 X (N × feature_dim) + n_workers × 单条染色体的窗口张量
"""

import pandas as pd
import numpy as np
import torch
from tqdm import tqdm
import argparse
import os
import pickle
import tempfile
import shutil
import gc
import warnings
import multiprocessing as mp
warnings.filterwarnings('ignore')

# ---------- 全局共享数据（fork 后子进程通过 COW 访问，不走 pickle） ----------
_SHARED = {}


def _process_one_chrom(args):
    """
    处理单条染色体：从 _SHARED 读取数据，构造窗口，输出临时 .pt
    args: (idx, chrom, start, end)
    """
    from numpy.lib.stride_tricks import sliding_window_view

    idx, chrom, start, end = args
    X = _SHARED['X']
    positions = _SHARED['positions']
    labels = _SHARED['labels']
    depths = _SHARED['depths']
    window_size = _SHARED['window_size']
    tmp_dir = _SHARED['tmp_dir']
    feature_dim = X.shape[1]
    seq_len = 2 * window_size + 1

    out_path = os.path.join(tmp_dir, f"chrom_{idx:06d}.pt")

    # 数据已按 chrom 排序，直接切片
    chrom_X = X[start:end]
    chrom_pos = positions[start:end]
    chrom_labels = labels[start:end]
    chrom_depth = depths[start:end]

    n = len(chrom_pos)

    def _save_empty(n_skip):
        torch.save({
            'X': torch.zeros((0, seq_len, feature_dim + 1), dtype=torch.float32),
            'y': torch.zeros(0, dtype=torch.float32),
            'w': torch.zeros(0, dtype=torch.float32),
            'n_skipped': n_skip,
        }, out_path)
        return idx, out_path, 0, n_skip

    if n < seq_len:
        return _save_empty(n)

    X_windows = sliding_window_view(chrom_X, (seq_len, feature_dim), axis=(0, 1)).squeeze(1)
    pos_windows = sliding_window_view(chrom_pos, seq_len)

    center_indices = np.arange(window_size, n - window_size)
    center_pos = chrom_pos[center_indices]
    center_depth = chrom_depth[center_indices]

    signed_delta = pos_windows - center_pos[:, None]
    pos_feat = np.sign(signed_delta) * np.log1p(np.abs(signed_delta))

    # 拼接 [features | offset]
    n_windows = X_windows.shape[0]
    X_full = np.empty((n_windows, seq_len, feature_dim + 1), dtype=np.float32)
    X_full[..., :feature_dim] = X_windows
    X_full[..., feature_dim] = pos_feat

    center_labels = chrom_labels[center_indices]
    valid = ~np.isnan(center_labels)

    if valid.sum() == 0:
        del X_windows, X_full
        return _save_empty(n)

    X_sel = X_full[valid]
    y_sel = center_labels[valid]

    w = np.log1p(center_depth[valid])
    w = w / (w.mean() + 1e-8)
    w_sel = w.astype(np.float32)

    torch.save({
        'X': torch.from_numpy(X_sel).float(),
        'y': torch.from_numpy(y_sel).float(),
        'w': torch.from_numpy(w_sel).float(),
        'n_skipped': 0,
    }, out_path)

    n_kept = len(y_sel)
    del X_windows, X_full, X_sel
    return idx, out_path, n_kept, n


def merge_pt_files(sorted_results, output_path, seq_len, feature_dim):
    """按顺序合并临时 .pt 文件"""
    total = 0
    for _, path, _, _ in sorted_results:
        d = torch.load(path, map_location='cpu')
        total += len(d['y'])
        del d

    if total == 0:
        raise RuntimeError("合并后数据为空")

    print(f"合并 {len(sorted_results)} 个分片，总样本数: {total:,}")

    # 预分配最终张量
    X_final = torch.empty((total, seq_len, feature_dim), dtype=torch.float32)
    y_final = torch.empty((total,), dtype=torch.float32)
    w_final = torch.empty((total,), dtype=torch.float32)

    offset = 0
    for _, path, _, _ in tqdm(sorted_results, desc="合并分片"):
        d = torch.load(path, map_location='cpu')
        n = len(d['y'])
        if n > 0:
            X_final[offset:offset + n] = d['X']
            y_final[offset:offset + n] = d['y']
            w_final[offset:offset + n] = d['w']
            offset += n
        del d

    print(f"保存最终文件到 {output_path}")
    torch.save({'X': X_final, 'y': y_final, 'w': w_final}, output_path)


def signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


def transform_features(df, feature_cols, stat_cols, genome_cols):
    """只变换 stat + genome 列，k-mer 保持 0/1"""
    out = df[feature_cols].copy().astype(np.float64)

    # signed_log1p
    out['log_odds'] = signed_log1p(out['log_odds'].values)
    out['mean_low'] = signed_log1p(out['mean_low'].values)
    out['mean_high'] = signed_log1p(out['mean_high'].values)
    out['logit_min'] = signed_log1p(out['logit_min'].values)
    out['logit_max'] = signed_log1p(out['logit_max'].values)

    # log1p
    out['gap'] = np.log1p(np.maximum(out['gap'].values, 0))
    out['std_low'] = np.log1p(np.maximum(out['std_low'].values, 0))
    out['std_high'] = np.log1p(np.maximum(out['std_high'].values, 0))
    out['logit_iqr'] = np.log1p(np.maximum(out['logit_iqr'].values, 0))

    out['genome_cpg_density'] = out['genome_cpg_density'].values * 10.0

    return out.values.astype(np.float32)


def fit_scaler(X, n_scale, lower_pct=1.0, upper_pct=99.0):
    """前 n_scale 列算 mean/std，排除 [lower_pct, upper_pct] 范围外的离群值"""
    mean = np.zeros(n_scale, dtype=np.float64)
    std = np.zeros(n_scale, dtype=np.float64)
    for j in range(n_scale):
        col = X[:, j]
        lo = np.percentile(col, lower_pct)
        hi = np.percentile(col, upper_pct)
        mask = (col >= lo) & (col <= hi)
        col_clean = col[mask]
        if len(col_clean) < 2:
            mean[j] = col.mean()
            std[j] = col.std() + 1e-8
        else:
            mean[j] = col_clean.mean()
            std[j] = col_clean.std() + 1e-8
    return mean, std


def preprocess(input_path, output_path, window_size=5,
               scaler_path=None, load_scaler=False,
               lower_pct=1.0, upper_pct=99.0,
               n_workers=4, keep_tmp=False):
    print(f"读取: {input_path}")

    # 先扫一遍表头，确定要读哪些列
    sample = pd.read_csv(input_path, sep='\t' if input_path.endswith('.tsv') else ',', nrows=0)
    all_cols = list(sample.columns)
    del sample

    kmer_cols = sorted(
        [c for c in all_cols if c.startswith('kmer_')],
        key=lambda x: int(x.split('_')[1])
    )
    kmer_dim = len(kmer_cols)
    print(f"识别到 k-mer 列: {kmer_dim} 维")

    stat_cols = [
        'ratio_high', 'log_odds',
        'mean_low', 'mean_high', 'gap',
        'std_low', 'std_high',
        'logit_min', 'logit_max', 'logit_iqr',
        'log1p_depth',
    ]
    genome_cols = ['genome_gc', 'genome_cpg_density', 'genome_oe', 'genome_complexity']
    feature_cols = stat_cols + genome_cols + kmer_cols
    n_scale = len(stat_cols) + len(genome_cols)

    # 只读需要的列，节省内存
    usecols = ['chrom', 'pos', 'label'] + feature_cols
    if 'depth' in all_cols:
        usecols.append('depth')

    df = pd.read_csv(input_path, sep='\t' if input_path.endswith('.tsv') else ',',
                     usecols=usecols)
    df = df.sort_values(['chrom', 'pos']).reset_index(drop=True)
    print(f"总行数: {len(df):,}")

    # 变换
    print("变换特征...")
    X = transform_features(df, feature_cols, stat_cols, genome_cols)

    # 标准化
    if load_scaler:
        if scaler_path is None or not os.path.exists(scaler_path):
            raise FileNotFoundError(f"--load-scaler 需要 --scaler-path: {scaler_path}")
        with open(scaler_path, 'rb') as f:
            s = pickle.load(f)
        mean, std = s['mean'], s['std']
        print(f"从 {scaler_path} 加载 scaler")
    else:
        print(f"用 train 数据算 scaler (排除 [{lower_pct}%, {upper_pct}%] 范围外)...")
        mean, std = fit_scaler(X, n_scale, lower_pct, upper_pct)
        if scaler_path is None:
            scaler_path = os.path.join(os.path.dirname(output_path) or '.', 'scaler.pkl')
        with open(scaler_path, 'wb') as f:
            pickle.dump({
                'mean': mean, 'std': std,
                'cols': feature_cols,
                'n_scale': n_scale,
                'lower_pct': lower_pct, 'upper_pct': upper_pct,
            }, f)
        print(f"Scaler 保存到 {scaler_path}")

    X[:, :n_scale] = (X[:, :n_scale] - mean) / std

    # 标签、位置、深度
    labels_raw = df['label'].values
    labels = np.array(
        [np.nan if str(x) == '.' or str(x) == 'nan' else float(x) for x in labels_raw],
        dtype=np.float32
    )

    positions = df['pos'].values.astype(np.int64)
    if 'depth' in df.columns:
        depths = df['depth'].values.astype(np.float32)
    else:
        depths = np.ones(len(df), dtype=np.float32)
    chroms = df['chrom'].values

    # 释放 df 内存
    del df, labels_raw
    gc.collect()
    print(f"主进程 X 占用: {X.nbytes / 1024**3:.2f} GB")

    # ---- 找每条染色体的边界（数据已按 chrom 排序，是连续段）----
    boundaries = []  # [(start, end, chrom), ...]
    n = len(chroms)
    if n == 0:
        raise RuntimeError("输入数据为空")

    start = 0
    cur = chroms[0]
    for i in range(1, n):
        if chroms[i] != cur:
            boundaries.append((start, i, cur))
            start = i
            cur = chroms[i]
    boundaries.append((start, n, cur))

    print(f"共 {len(boundaries)} 条染色体")

    # 准备临时目录
    tmp_dir = tempfile.mkdtemp(prefix='preprocess_tmp_')
    print(f"临时目录: {tmp_dir}")

    # 设置共享数据（Linux fork 下，子进程通过 COW 访问，无 pickle 拷贝）
    _SHARED['X'] = X
    _SHARED['positions'] = positions
    _SHARED['labels'] = labels
    _SHARED['depths'] = depths
    _SHARED['window_size'] = window_size
    _SHARED['tmp_dir'] = tmp_dir

    tasks = [(i, chrom, s, e) for i, (s, e, chrom) in enumerate(boundaries)]

    seq_len = 2 * window_size + 1
    feature_dim = X.shape[1] + 1

    try:
        print(f"启动 {n_workers} 个进程并行处理 {len(tasks)} 条染色体...")
        ctx = mp.get_context('fork')
        with ctx.Pool(processes=n_workers) as pool:
            results = list(tqdm(
                pool.imap_unordered(_process_one_chrom, tasks, chunksize=1),
                total=len(tasks), desc="处理染色体"
            ))

        # 按 idx 排序，保证输出顺序与原来一致
        results.sort(key=lambda x: x[0])

        total_kept = sum(r[2] for r in results)
        total_skipped = sum(r[3] for r in results)
        print(f"保留样本: {total_kept:,}, 丢弃边界: {total_skipped:,}")

        merge_pt_files(results, output_path, seq_len, feature_dim)

    finally:
        if not keep_tmp:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        else:
            print(f"临时目录保留在: {tmp_dir}")

    print("完成！")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', '-i', required=True)
    parser.add_argument('--output', '-o', required=True)
    parser.add_argument('--window-size', '-w', type=int, default=5)
    parser.add_argument('--scaler-path', type=str, default=None)
    parser.add_argument('--load-scaler', action='store_true')
    parser.add_argument('--lower-pct', type=float, default=1.0)
    parser.add_argument('--upper-pct', type=float, default=99.0)
    parser.add_argument('--n-workers', '-j', type=int, default=4,
                        help='并行进程数，控制内存峰值（默认 4）')
    parser.add_argument('--keep-tmp', action='store_true',
                        help='保留临时目录，debug 用')
    args = parser.parse_args()

    preprocess(args.input, args.output, args.window_size,
               args.scaler_path, args.load_scaler,
               args.lower_pct, args.upper_pct,
               args.n_workers, args.keep_tmp)