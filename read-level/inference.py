#!/usr/bin/env python3
"""
bam2modbam.py - 多进程流水线（推理→标签处理→写回，支持CPU/GPU，动态核分配，批量写回，tqdm进度条）
所有 reads 均保留，无特征者不加 MM/ML。
支持 --fp16 混合精度推理加速（仅GPU）。
优化: 推理进程改为按位点数累积，避免内存爆炸。
优化: 分离序列(int64)与信号(float32)特征，避免类型转换。
优化: 固定内存+异步传输，重叠数据搬运与计算。
优化: 阻塞式队列，消除无效轮询。
优化: kmer编码向量化（np.take），消除Python循环。
新增: 队列监控线程，每3秒打印各队列积压情况。
新增: 额外输出位点信息文件（chrom, pos, strand, logit）——二进制分染色体文件，每条记录 12 字节（int64 pos + float32 logit），内部排序，支持 mmap 快速查找。
"""

import os
import sys
import time
import logging
import argparse
import numpy as np
import torch
import pysam
import queue
import threading
import struct
import glob
import multiprocessing
from collections import defaultdict
from multiprocessing import Process, Queue, Pool
from tqdm import tqdm
from torch.cuda.amp import autocast

from extract import ext_feature, get_motif_loc_in_seq, DECODE_TABLE, basepairs, norm_sig
from models import HitMeth

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ---------- 常量 ----------
base2code_dna = {'A': 0, 'C': 1, 'G': 2, 'T': 3, 'N': 4}

# ===== 优化：ASCII → 碱基编码的查找表（用于向量化） =====
ASCII_TO_CODE = np.full(256, 4, dtype=np.int64)   # 默认N=4
ASCII_TO_CODE[ord('A')] = 0
ASCII_TO_CODE[ord('C')] = 1
ASCII_TO_CODE[ord('G')] = 2
ASCII_TO_CODE[ord('T')] = 3
ASCII_TO_CODE[ord('a')] = 0
ASCII_TO_CODE[ord('c')] = 1
ASCII_TO_CODE[ord('g')] = 2
ASCII_TO_CODE[ord('t')] = 3

# ========== 二进制排序函数（模块级，可 Pickle） ==========
def sort_single_chrom_binary(tmp_path, final_path):
    """
    将临时二进制文件按 pos 排序，输出最终二进制文件。
    每条记录格式：<int64 pos> + <float32 logit> (12字节)
    """
    if not os.path.exists(tmp_path) or os.path.getsize(tmp_path) == 0:
        return
    dtype = np.dtype([('pos', '<i8'), ('logit', '<f4')])
    try:
        data = np.fromfile(tmp_path, dtype=dtype)
        if data.size == 0:
            os.remove(tmp_path)
            return
        data.sort(order='pos')
        data.tofile(final_path)
        os.remove(tmp_path)
    except Exception as e:
        logger.error(f"排序 {tmp_path} 失败: {e}")
        raise

# ========== 快速查询函数（供外部调用，此处仅注释） ==========
def fetch_interval(bin_path, start_pos, end_pos):
    """
    查询区间 [start_pos, end_pos] 内的所有位点 (0-based)。
    返回 list of (pos, logit)
    """
    import mmap
    with open(bin_path, 'rb') as f:
        size = os.path.getsize(bin_path)
        num_records = size // 12   # 每条12字节
        if num_records == 0:
            return []
        mm = mmap.mmap(f.fileno(), 0, prot=mmap.PROT_READ)
        lo, hi = 0, num_records
        while lo < hi:
            mid = (lo + hi) // 2
            mid_pos = struct.unpack_from('<q', mm, mid * 12)[0]
            if mid_pos < start_pos:
                lo = mid + 1
            else:
                hi = mid
        start_idx = lo
        results = []
        idx = start_idx
        while idx < num_records:
            offset = idx * 12
            pos, logit = struct.unpack_from('<qf', mm, offset)
            if pos > end_pos:
                break
            results.append((pos, logit))
            idx += 1
        mm.close()
        return results

# ===== 队列监控 =====
class QueueMonitor:
    """
    队列监视器：在后台线程中定期打印队列积压情况。
    """
    def __init__(self, queues, interval=3.0, name="监控"):
        self.queues = queues
        self.interval = interval
        self.name = name
        self._stop_event = threading.Event()
        self._thread = None

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._thread.start()
        logger.info(f"队列监视器已启动，间隔 {self.interval}s")

    def stop(self):
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval + 1)
            logger.info("队列监视器已停止")

    def _monitor_loop(self):
        while not self._stop_event.is_set():
            status_parts = []
            for name, q in self.queues.items():
                try:
                    qsize = q.qsize()
                    maxsize = q.maxsize if hasattr(q, 'maxsize') else '∞'
                    status_parts.append(f"{name}: {qsize}/{maxsize}")
                except Exception as e:
                    status_parts.append(f"{name}: ERR")
            msg = f"[{self.name}] " + " | ".join(status_parts)
            logger.info(msg)
            self._stop_event.wait(self.interval)

# ---------- 写回相关函数 ----------
def complement_seq(seq):
    comp = {'A': 'T', 'C': 'G', 'G': 'C', 'T': 'A', 'N': 'N'}
    return ''.join(comp.get(b, 'N') for b in seq[::-1])

def convert_locs_to_mmtag(locs, seq_fwdseq, base='C'):
    base_alllocs = [i for i, c in enumerate(seq_fwdseq) if c == base]
    loc_to_order = {bpos: idx for idx, bpos in enumerate(base_alllocs)}
    orders = [loc_to_order[loc] for loc in locs]
    mm_vals = [orders[0]]
    for i in range(1, len(orders)):
        mm_vals.append(orders[i] - orders[i-1] - 1)
    return mm_vals

def convert_probs_to_mltag(probs):
    return [int(round(p * 255)) if p < 1 else 255 for p in probs]

def add_mm_ml_tags(read_dict, read_name, preds, rm_pulse=True):
    preds = sorted(preds, key=lambda x: x[0])
    seq_seq = read_dict.get('seq', '')
    flag = read_dict.get('flag', 0)
    try:
        flag = int(flag)
    except (ValueError, TypeError):
        flag = 0
    is_reverse = bool(flag & 0x10)
    fwd_seq = complement_seq(seq_seq) if is_reverse else seq_seq

    valid_locs, valid_probs = [], []
    for loc, prob in preds:
        if 0 <= loc < len(fwd_seq) and fwd_seq[loc] == 'C':
            valid_locs.append(loc)
            valid_probs.append(prob)

    if valid_locs:
        mm_vals = convert_locs_to_mmtag(valid_locs, fwd_seq, base='C')
        ml_vals = convert_probs_to_mltag(valid_probs)
    else:
        mm_vals = ml_vals = None

    all_tags = read_dict.get('tag', [])
    new_tags = []
    for tagtuple in all_tags:
        if len(tagtuple) >= 2:
            tag, val = tagtuple[0], tagtuple[1]
        else:
            continue
        if tag in ('MM', 'ML'):
            continue
        if rm_pulse and tag in ('fi', 'fp', 'ri', 'rp'):
            continue
        if len(tagtuple) == 3:
            new_tags.append((tag, val, tagtuple[2]))  # 保留类型
        else:
            new_tags.append((tag, val))

    if mm_vals is not None:
        mm_str = 'C+m,' + ','.join(map(str, mm_vals)) + ';'
        new_tags.append(('MM', mm_str))
        new_tags.append(('ML', ml_vals))
    return new_tags

# ========== 核心推理函数 ==========
def predict_from_flat(seq_flat, sig_flat, model, seq_len, batch_size, device, use_fp16):
    """
    优化点：
    1. 将 sig_flat 重塑为 [N, 12, L]，直接按通道索引，避免切片后 stack。
    2. 减少中间张量分配，提升前向数据准备速度。
    返回: (logits_second_class, probs_second_class) 均为 numpy 数组
    """
    N = seq_flat.shape[0]
    L = seq_len

    seq_t = torch.from_numpy(seq_flat).pin_memory().to(device, non_blocking=True)
    sig_t = torch.from_numpy(sig_flat).pin_memory().to(device, non_blocking=True)

    sig_t = sig_t.view(N, 12, L)

    logits_list = []
    probs_list = []
    with torch.inference_mode():
        for i in range(0, N, batch_size):
            end = min(i + batch_size, N)
            seq_b = seq_t[i:end]
            sig_b = sig_t[i:end]

            f_kmer = seq_b[:, :L]
            r_kmer = seq_b[:, L:]

            f_ipd      = sig_b[:, 0, :]
            f_pw       = sig_b[:, 1, :]
            f_ipd_diff = sig_b[:, 2, :]
            f_pw_diff  = sig_b[:, 3, :]
            cross_ipd_f= sig_b[:, 4, :]
            cross_pw_f = sig_b[:, 5, :]
            r_ipd      = sig_b[:, 6, :]
            r_pw       = sig_b[:, 7, :]
            r_ipd_diff = sig_b[:, 8, :]
            r_pw_diff  = sig_b[:, 9, :]
            cross_ipd_r= sig_b[:, 10, :]
            cross_pw_r = sig_b[:, 11, :]

            f_pass = torch.zeros_like(f_kmer)
            r_pass = torch.zeros_like(r_kmer)

            if use_fp16:
                with autocast():
                    logits = model(
                        f_kmer, f_pass, f_ipd, f_pw, f_ipd_diff, f_pw_diff,
                        cross_ipd_f, cross_pw_f,
                        r_kmer, r_pass, r_ipd, r_pw, r_ipd_diff, r_pw_diff,
                        cross_ipd_r, cross_pw_r,
                        valid=True
                    )
            else:
                logits = model(
                    f_kmer, f_pass, f_ipd, f_pw, f_ipd_diff, f_pw_diff,
                    cross_ipd_f, cross_pw_f,
                    r_kmer, r_pass, r_ipd, r_pw, r_ipd_diff, r_pw_diff,
                    cross_ipd_r, cross_pw_r,
                    valid=True
                )
            logit_odds = logits[:, 1] - logits[:, 0]
            prob = torch.softmax(logits, dim=1)[:, 1]
            logits_list.append(logit_odds)
            probs_list.append(prob)

    if logits_list:
        logits_all = torch.cat(logits_list).cpu().numpy()
        probs_all = torch.cat(probs_list).cpu().numpy()
    else:
        logits_all = np.array([], dtype=np.float32)
        probs_all = np.array([], dtype=np.float32)
    return logits_all, probs_all

# ---------- 多进程工作函数 ----------
def reader_worker(input_bam, read_q):
    pid = os.getpid()
    count = 0
    start_all = time.time()
    with pysam.AlignmentFile(input_bam, 'rb', threads=1) as bam:
        for read in bam.fetch(until_eof=True):
            read_q.put(read.to_string())
            count += 1
    elapsed = time.time() - start_all
    logger.info(f"[Reader {pid}] 发送 {count} 条读段, 耗时 {elapsed:.2f}s")

def extractor_worker(read_q, feature_q, seq_len, norm_method, header, rm_pulse, args):
    pid = os.getpid()
    total_work = 0.0
    count = 0
    start_all = time.time()
    L = seq_len

    while True:
        item = read_q.get()
        if item is None:
            break
        t0 = time.time()
        read_string = item
        read_seg = pysam.AlignedSegment.fromstring(read_string, header)
        read_name = read_seg.query_name
        try:
            features, skip = ext_feature(read_seg, seq_len, norm_method, args)
        except Exception as e:
            logger.warning(f"提取特征失败 {read_name}: {e}")
            features = []
        read_dict = read_seg.to_dict()
        if not rm_pulse:
            read_dict['tag'] = read_seg.get_tags()   # 包含 fi/fp/ri/rp
        else:
            pass
        
        t1 = time.time()

        if features:
            num_sites = len(features)
            seq_flat = np.zeros((num_sites, 2 * L), dtype=np.int64)
            sig_flat = np.zeros((num_sites, 12 * L), dtype=np.float32)
            locs = []
            chroms = []
            poss = []
            strands = []
            for i, feat in enumerate(features):
                locs.append(feat[4])
                chroms.append(feat[0])
                poss.append(feat[1])
                strands.append(feat[2])
                # ---- 序列向量化 ----
                f_seq_str = feat[5]
                r_seq_str = feat[13]
                f_ascii = np.frombuffer(f_seq_str.encode('ascii'), dtype=np.uint8)
                r_ascii = np.frombuffer(r_seq_str.encode('ascii'), dtype=np.uint8)
                f_kmer = np.take(ASCII_TO_CODE, f_ascii.astype(np.uint8))
                r_kmer = np.take(ASCII_TO_CODE, r_ascii.astype(np.uint8))
                seq_flat[i, 0:L] = f_kmer
                seq_flat[i, L:2*L] = r_kmer

                # ---- 信号拼接 ----
                sig_list = [
                    feat[7],  # f_ipd_norm
                    feat[8],  # f_pw_norm
                    feat[9],  # f_ipd_diff
                    feat[10], # f_pw_diff
                    feat[11], # cross_ipd_f
                    feat[12], # cross_pw_f
                    feat[15], # r_ipd_norm
                    feat[16], # r_pw_norm
                    feat[17], # r_ipd_diff
                    feat[18], # r_pw_diff
                    feat[19], # cross_ipd_r
                    feat[20], # cross_pw_r
                ]
                sig_row = np.hstack(sig_list).astype(np.float32)
                sig_flat[i] = sig_row

            feature_q.put((read_dict, read_name, locs, chroms, poss, strands,
                           seq_flat.tobytes(), seq_flat.shape,
                           sig_flat.tobytes(), sig_flat.shape))
        else:
            feature_q.put((read_dict, read_name, [], [], [], [], b'', (0,0), b'', (0,0)))

        t2 = time.time()
        total_work += (t2 - t0)
        count += 1

    elapsed = time.time() - start_all
    logger.info(f"[Extractor {pid}] 处理 {count} 条读段, 耗时 {elapsed:.2f}s, 工作 {total_work:.2f}s")

def inference_worker(feature_q, pred_q, out_q, model_file, seq_len, batch_size,
                     model_args, rm_pulse, rank, total_workers, threads_per_infer,
                     force_cpu, use_fp16):
    pid = os.getpid()
    total_work = 0.0
    count_reads = 0
    start_all = time.time()

    if not force_cpu and torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        gpu_id = rank % num_gpus
        device = torch.device(f'cuda:{gpu_id}')
        logger.info(f"[Inference {pid}] 使用 GPU {gpu_id} (共{num_gpus}张)")
        torch.set_num_threads(1)
    else:
        device = torch.device('cpu')
        torch.set_num_threads(threads_per_infer)
        logger.info(f"[Inference {pid}] 使用 CPU，{threads_per_infer} 线程")

    checkpoint = torch.load(model_file, map_location='cpu')
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint
    if all(k.startswith('module.') for k in state_dict.keys()):
        state_dict = {k[7:]: v for k, v in state_dict.items()}
    model = HitMeth(vocab_size=5, seq_len=seq_len,
                dim=model_args.dim, atten_heads=model_args.atten_heads,
                tcn_layers=model_args.tcn_layers, atten_depth=model_args.atten_depth,
                hidden=model_args.hidden, dropout=model_args.dropout,
                share_encoder=model_args.share_encoder, num_queries=model_args.num_queries)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    if torch.cuda.is_available():
        try:
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_math_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
            logger.info(f"[Inference {pid}] Flash Attention 已启用")
        except AttributeError:
            pass

    task_queue = queue.Queue(maxsize=4)

    def inference_thread():
        while True:
            task = task_queue.get()
            if task is None:
                break
            pending_reads = task
            if not pending_reads:
                continue
            seq_list = [p[6] for p in pending_reads]
            sig_list = [p[7] for p in pending_reads]
            seq_all = np.vstack(seq_list)
            sig_all = np.vstack(sig_list)
            logits_all, probs_all = predict_from_flat(seq_all, sig_all, model, seq_len, batch_size, device, use_fp16)

            idx = 0
            for read_name, read_dict, locs, chroms, poss, strands, _, _ in pending_reads:
                n = len(locs)
                preds = [(locs[j], probs_all[idx + j]) for j in range(n)]
                pred_q.put((read_dict, read_name, preds))
                # 只传递 chrom, pos, strand, logit （去掉 prob）
                site_data = [(chroms[j], poss[j], strands[j], logits_all[idx + j]) for j in range(n)]
                out_q.put(site_data)
                idx += n

    infer_thread = threading.Thread(target=inference_thread)
    infer_thread.start()

    pending_reads = []
    total_sites = 0
    max_sites_per_batch = 20000
    max_reads_per_batch = 2048

    while True:
        item = feature_q.get()
        if item is None:
            break
        count_reads += 1
        read_dict, read_name, locs, chroms, poss, strands, seq_bytes, seq_shape, sig_bytes, sig_shape = item
        if seq_shape[0] > 0:
            seq_np = np.frombuffer(seq_bytes, dtype=np.int64).reshape(seq_shape)
            sig_np = np.frombuffer(sig_bytes, dtype=np.float32).reshape(sig_shape)
            pending_reads.append((read_name, read_dict, locs, chroms, poss, strands, seq_np, sig_np))
            total_sites += seq_shape[0]
            if total_sites >= max_sites_per_batch or len(pending_reads) >= max_reads_per_batch:
                task_queue.put(pending_reads)
                pending_reads = []
                total_sites = 0
        else:
            pred_q.put((read_dict, read_name, []))

    if pending_reads:
        task_queue.put(pending_reads)
    task_queue.put(None)
    infer_thread.join()

    elapsed = time.time() - start_all
    logger.info(f"[Inference {pid} ({device})] 处理 {count_reads} 条读段, 耗时 {elapsed:.2f}s")

def tag_processor_worker(pred_q, write_q, rm_pulse, header):
    pid = os.getpid()
    count = 0
    start_all = time.time()
    while True:
        item = pred_q.get()
        if item is None:
            break
        read_dict, read_name, preds = item
        try:
            new_tags = add_mm_ml_tags(read_dict, read_name, preds, rm_pulse)
            write_q.put((read_dict, new_tags))
            count += 1
        except Exception as e:
            logger.error(f"Tag processor 处理 read {read_name} 时出错: {e}", exc_info=True)
    elapsed = time.time() - start_all
    logger.info(f"[TagProcessor {pid}] 处理 {count} 条读段, 耗时 {elapsed:.2f}s")

def writer_worker(write_q, output_bam, header, total_reads, threads=1):
    pid = os.getpid()
    count = 0
    start_all = time.time()
    outfile = pysam.AlignmentFile(output_bam, 'wb', header=header, threads=threads)

    BATCH_SIZE = 4096
    buffer = []

    pbar = tqdm(
        total=total_reads,
        desc="写入进度",
        unit=" reads",
        leave=False,
        mininterval=1000,
        maxinterval=1000
    ) if total_reads else None

    stop_event = threading.Event()
    def refresher():
        while not stop_event.is_set():
            if stop_event.wait(0.5):
                break
            if pbar:
                pbar.refresh()
    if pbar:
        refresh_thread = threading.Thread(target=refresher, daemon=True)
        refresh_thread.start()
    else:
        refresh_thread = None

    def flush_buffer():
        nonlocal count
        for read_dict, new_tags in buffer:
            try:
                read_seg = pysam.AlignedSegment.from_dict(read_dict, header)
                read_seg.set_tags([])
                if new_tags:
                    read_seg.set_tags(new_tags)
                outfile.write(read_seg)
                count += 1
            except Exception as e:
                logger.error(f"Writer 写入 read 时出错: {e}", exc_info=True)
        buffer.clear()

    while True:
        item = write_q.get()
        if item is None:
            break
        buffer.append(item)
        if pbar:
            pbar.update(1)
        if len(buffer) >= BATCH_SIZE:
            flush_buffer()

    if buffer:
        flush_buffer()
    if pbar:
        pbar.close()
    outfile.close()
    if refresh_thread:
        stop_event.set()
        refresh_thread.join(timeout=1)

    elapsed = time.time() - start_all
    logger.info(f"[Writer {pid}] 写入 {count} 条读段, 耗时 {elapsed:.2f}s")

# ========== 修改：二进制位点写入进程（写入临时文件，使用 int64+float32） ==========
def writer_extra_worker(out_q, extra_output_dir):
    """按染色体写入临时二进制文件，每条记录 12 字节：<int64 pos> + <float32 logit>"""
    pid = os.getpid()
    os.makedirs(extra_output_dir, exist_ok=True)
    handles = {}
    counters = {}
    start_all = time.time()
    skipped = 0

    while True:
        item = out_q.get()
        if item is None:
            break
        for chrom, pos, strand, logit in item:
            # 坐标统一转为 0-based（假设 pos 为 1-based）
            stored_pos = pos if strand == '+' else pos - 1

            # 安全防护：跳过负数（极少情况）
            if stored_pos < 0:
                skipped += 1
                continue

            if chrom not in handles:
                tmp_path = os.path.join(extra_output_dir, f"{chrom}.tmp.bin")
                handles[chrom] = open(tmp_path, 'ab')
                counters[chrom] = 0

            # 使用 64 位有符号整数打包坐标
            handles[chrom].write(struct.pack('<qf', int(stored_pos), logit))
            counters[chrom] += 1

    for h in handles.values():
        h.close()
    if skipped:
        logger.warning(f"[ExtraWriter {pid}] 共跳过 {skipped} 个非法坐标位点")
    elapsed = time.time() - start_all
    logger.info(f"[ExtraWriter {pid}] 原始数据写入完成，耗时 {elapsed:.2f}s，目录: {extra_output_dir}")

# ---------- 主入口 ----------
def bam_to_modbam(args):
    logger.info("启动多进程 BAM -> modBAM 流水线 (推理→标签处理→写回)")
    start_time = time.time()

    if not os.path.exists(args.input):
        raise FileNotFoundError(f"输入 BAM 不存在: {args.input}")
    if not os.path.exists(args.model):
        raise FileNotFoundError(f"模型文件不存在: {args.model}")
    out_dir = os.path.dirname(os.path.abspath(args.output))
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir)

    # 处理额外输出目录
    if args.extra_output:
        extra_output_dir = args.extra_output
    else:
        base = os.path.splitext(args.output)[0]
        extra_output_dir = base + ".sites"
    os.makedirs(extra_output_dir, exist_ok=True)
    logger.info(f"额外位点二进制文件将写入目录: {extra_output_dir}")

    infile = pysam.AlignmentFile(args.input, 'rb', threads=args.threads)
    header = infile.header
    if not infile.has_index():
        logger.info("构建索引...")
        pysam.index("-@", str(args.threads), args.input)
        infile.close()
        infile = pysam.AlignmentFile(args.input, 'rb', threads=args.threads)

    total_reads = None
    try:
        stats = infile.get_index_statistics()
        if stats:
            total_reads = sum(stat.mapped + stat.unmapped for stat in stats)
            logger.info(f"从索引获取总 reads 数: {total_reads}")
        else:
            logger.warning("索引统计为空，进度条将不可用")
    except Exception as e:
        logger.warning(f"获取索引统计失败: {e}，进度条将不可用")
    infile.close()

    total_threads = args.threads
    if total_threads < 4:
        total_threads = 4
        logger.warning(f"总线程数小于4，已自动设为4")

    read_threads = 1
    use_gpu = not args.force_cpu

    if use_gpu:
        if args.model_threads > 0:
            model_threads = args.model_threads
        else:
            model_threads = max(2, total_threads // 8)
        extractor_threads = model_threads * max(2, args.batch_size // 4096)
        tag_processor_threads = model_threads
        write_threads = model_threads
        total_used = read_threads + extractor_threads + model_threads + tag_processor_threads + write_threads
        if total_used > total_threads:
            write_threads = max(1, write_threads - (total_used - total_threads))
            if write_threads < 1:
                write_threads = 1
        threads_per_infer = 1
    else:
        if args.model_threads > 0:
            model_threads = args.model_threads
        else:
            model_threads = max(1, (total_threads - 2) // 4)
        extractor_threads = model_threads
        tag_processor_threads = model_threads
        write_threads = 1
        remaining_for_infer = total_threads - read_threads - extractor_threads - tag_processor_threads - write_threads
        if remaining_for_infer < 1:
            remaining_for_infer = 1
        threads_per_infer = max(1, remaining_for_infer // model_threads)

    logger.info(f"模式: {'GPU' if use_gpu else 'CPU'}")
    logger.info(f"混合精度: {'启用' if args.fp16 and use_gpu else '禁用'}")
    logger.info(f"线程分配：推理进程 {model_threads} 个 (每进程 {threads_per_infer} CPU线程), "
                f"特征提取 {extractor_threads} 个, 标签处理 {tag_processor_threads} 个, "
                f"读 {read_threads}, 写 {write_threads}")

    feature_q_maxsize = max(2, model_threads // 4) * args.batch_size
    if feature_q_maxsize < 100:
        feature_q_maxsize = 100
    pred_q_maxsize = max(2, model_threads) * args.batch_size // 16
    write_q_maxsize = max(2, model_threads) * args.batch_size // 16
    read_q_maxsize = 200
    out_q_maxsize = max(2, model_threads) * args.batch_size // 8

    read_q = Queue(maxsize=read_q_maxsize)
    feature_q = Queue(maxsize=feature_q_maxsize)
    pred_q = Queue(maxsize=pred_q_maxsize)
    write_q = Queue(maxsize=write_q_maxsize)
    out_q = Queue(maxsize=out_q_maxsize)

    logger.info(f"队列上限: read_q={read_q_maxsize}, feature_q={feature_q_maxsize}, "
                f"pred_q={pred_q_maxsize}, write_q={write_q_maxsize}, out_q={out_q_maxsize}")

    # 启动子进程
    p_read = Process(target=reader_worker, args=(args.input, read_q))
    p_read.start()

    extractors = []
    for _ in range(extractor_threads):
        p = Process(target=extractor_worker,
                    args=(read_q, feature_q, args.seq_len, args.norm_method, header, not args.keep_pulse, args))
        p.start()
        extractors.append(p)

    callers = []
    for rank in range(model_threads):
        p = Process(target=inference_worker,
                    args=(feature_q, pred_q, out_q, args.model, args.seq_len,
                          args.batch_size, args, not args.keep_pulse, rank, model_threads, threads_per_infer,
                          args.force_cpu, args.fp16))
        p.start()
        callers.append(p)

    tag_processors = []
    for _ in range(tag_processor_threads):
        p = Process(target=tag_processor_worker,
                    args=(pred_q, write_q, not args.keep_pulse, header))
        p.start()
        tag_processors.append(p)

    p_write = Process(target=writer_worker,
                      args=(write_q, args.output, header, total_reads, write_threads))
    p_write.start()

    p_extra_write = Process(target=writer_extra_worker, args=(out_q, extra_output_dir))
    p_extra_write.start()

    # 等待主流水线结束
    p_read.join()
    for _ in range(extractor_threads):
        read_q.put(None)
    for p in extractors:
        p.join()
    for _ in range(model_threads):
        feature_q.put(None)
    for p in callers:
        p.join()
    for _ in range(tag_processor_threads):
        pred_q.put(None)
    for p in tag_processors:
        p.join()
    write_q.put(None)
    p_write.join()
    out_q.put(None)
    p_extra_write.join()

    # ===== 并行排序二进制染色体文件 =====
    if args.mode == 'align' and not args.no_sort:
        logger.info("开始按染色体并行排序二进制位点文件...")
        tmp_files = glob.glob(os.path.join(extra_output_dir, "*.tmp.bin"))
        if tmp_files:
            tasks = []
            for tmp_path in tmp_files:
                base = os.path.basename(tmp_path).replace('.tmp.bin', '')
                final_path = os.path.join(extra_output_dir, f"{base}.bin")
                tasks.append((tmp_path, final_path))
            # 并行排序（使用进程池，排序函数为模块级，可 pickle）
            with Pool(processes=min(len(tasks), max(1, args.threads))) as pool:
                pool.starmap(sort_single_chrom_binary, tasks)
            logger.info(f"所有染色体排序完成，共 {len(tasks)} 个文件")
        else:
            logger.warning("未找到需要排序的位点文件，跳过排序")

        # ===== BAM 排序和索引 =====
        logger.info("开始 BAM 排序和索引...")
        try:
            sorted_bam = args.output.replace('.bam', '.sorted.bam')
            pysam.sort("-o", sorted_bam, "-@", str(max(1, args.threads)), args.output)
            if os.path.exists(args.output):
                os.remove(args.output)
            os.rename(sorted_bam, args.output)
            pysam.index("-@", str(max(1, args.threads)), args.output)
            logger.info("BAM 排序与索引完成")
        except Exception as e:
            logger.error(f"BAM 排序/索引失败: {e}", exc_info=True)
            raise

    elapsed = time.time() - start_time
    logger.info(f"处理完成，耗时 {elapsed:.1f} 秒，输出 BAM: {args.output}")
    logger.info(f"二进制位点文件保存在: {extra_output_dir} （每个染色体一个 .bin 文件，记录格式：int64 pos + float32 logit）")

def main():
    parser = argparse.ArgumentParser(description="多进程 BAM -> modBAM (推理→标签处理→写回)")
    parser.add_argument('-i', '--input', required=True, help="输入 BAM 文件（需索引）")
    parser.add_argument('-o', '--output', required=True, help="输出 BAM 文件路径")
    parser.add_argument('-m', '--model', required=True, help="模型权重文件 (.ckpt)")
    parser.add_argument('--seq-len', type=int, default=21, help="窗口长度/模型输入序列长度")
    parser.add_argument('--norm-method', default='per_read_global',
                        choices=['per_read_global', 'window_global', 'g_based'],
                        help="标准化方法")
    parser.add_argument('--batch-size', type=int, default=1024, help="推理批次大小（用于GPU单次前向）")
    parser.add_argument('--threads', '-t', type=int, default=4, help="总线程数（影响CPU分配）")
    parser.add_argument('--model-threads', type=int, default=0, help="推理进程数（0自动计算）")
    parser.add_argument('--no-sort', action='store_true', help="不排序和索引输出 BAM（位点文件仍会排序）")
    parser.add_argument('--keep-pulse', action='store_true', help="保留脉冲信号 tags")
    parser.add_argument('--force-cpu', action='store_true', help="强制使用CPU（即使有GPU）")
    parser.add_argument('--fp16', action='store_true', help="启用混合精度推理 (FP16)，利用Tensor Core加速（仅GPU）")
    parser.add_argument('--extra-output', type=str, default=None,
                        help="额外输出二进制位点文件目录（默认：输出BAM同名但加 .sites 目录）")

    # 模型参数
    parser.add_argument('--dim', type=int, default=128)
    parser.add_argument('--atten-heads', type=int, default=8)
    parser.add_argument('--tcn-layers', type=int, default=4)
    parser.add_argument('--atten-depth', type=int, default=4)
    parser.add_argument('--hidden', type=int, default=512)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--share-encoder', action='store_true', default=True)
    parser.add_argument('--num-queries', type=int, default=4)

    # 过滤参数
    parser.add_argument('--mode', choices=['denovo', 'align'], default='align')
    parser.add_argument('--keep-unmapped', action='store_true', default=False)
    parser.add_argument('--keep-secondary', action='store_true', default=False)
    parser.add_argument('--keep-duplicate', action='store_true', default=False)
    parser.add_argument('--skip-supplementary', action='store_true', default=False)
    parser.add_argument('--min-mapq', type=int, default=1)
    parser.add_argument('--min-identity', type=float, default=0.0)
    parser.add_argument('--keep-insertions', action='store_true', default=False)
    parser.add_argument('--keep-out-of-interval', action='store_true', default=False)

    args = parser.parse_args()
    bam_to_modbam(args)

if __name__ == '__main__':
    main()
