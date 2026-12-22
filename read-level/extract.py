import pysam
import sys
import time
import os
import logging
import numpy as np
import multiprocessing as mp
from tqdm import tqdm
from collections import OrderedDict
from multiprocessing import Queue
import argparse

logging.getLogger().setLevel(logging.INFO)
time_wait = 0.2
default_ref_loc = -2
basepairs = {'A': 'T', 'C': 'G', 'G': 'C', 'T': 'A', 'N': 'N',
             'W': 'W', 'S': 'S', 'M': 'K', 'K': 'M', 'R': 'Y',
             'Y': 'R', 'B': 'V', 'V': 'B', 'D': 'H', 'H': 'D',
             'Z': 'Z'}

# ====== 优化1：预编译转换表和解码数组 ======
TRANS_TABLE = str.maketrans(basepairs)

# ------- CodecV1 解码查找表 ----------
def _get_decode_table():
    code2frames = [0] * 256
    for i in range(0, 64):
        code2frames[i] = i
    frames = []
    for frame in range(64, 190 + 1, 2):
        frames.append(frame)
    for i in range(64, 128):
        code2frames[i] = frames[i - 64]
    frames = []
    for frame in range(192, 444 + 1, 4):
        frames.append(frame)
    for i in range(128, 192):
        code2frames[i] = frames[i - 128]
    frames = []
    for frame in range(448, 952 + 1, 8):
        frames.append(frame)
    for i in range(192, 256):
        code2frames[i] = frames[i - 192]
    return code2frames

DECODE_TABLE = _get_decode_table()
DECODE_TABLE_NP = np.array(DECODE_TABLE, dtype=np.float32)   # 预转为 ndarray

# ---------- 计算一致率 ----------
def compute_pct_identity(cigar_stats):
    matches = cigar_stats[0]
    insertions = cigar_stats[1]
    deletions = cigar_stats[2]
    total = matches + insertions + deletions
    if total == 0:
        return 0.0
    return matches / total

def check_input_file(bamfile, threads=5):
    if not (bamfile.endswith(".bam") or bamfile.endswith(".sam")):
        raise ValueError("--input/-i must be in bam/sam format!")
    bampath = os.path.abspath(bamfile)
    if not os.path.exists(bampath):
        raise IOError("input file does not exist!")
    if str(bampath).endswith(".bam") and not os.path.exists(bampath + ".bai"):
        logging.info("indexing bam file-{}\n".format(bampath))
        pysam.index("-@", str(threads), bampath)
    if not pysam.AlignmentFile(bampath, "rb").check_index:
        raise ValueError("input bam must be index!")
    return bampath

def check_output_file(output_path):
    if os.path.exists(output_path):
        raise FileExistsError(f"Output file already exists: {output_path}")
    parent_dir = os.path.dirname(os.path.abspath(output_path))
    if not os.path.exists(parent_dir):
        raise FileNotFoundError(f"Parent directory does not exist: {parent_dir}")
    return output_path

def open_bam(bamfile, threads=5):
    if bamfile.endswith(".bam"):
        try:
            read_bam = pysam.AlignmentFile(bamfile, 'rb', threads=threads)
        except ValueError:
            logging.info("The input file has no sequences defined - Please align "
                         "the reads to genome reference first")
            return None
    else:
        read_bam = pysam.AlignmentFile(bamfile, 'r', threads=threads)
    return read_bam

def split_batch_queue(bamfile, batch_q, threads=5):
    logging.info("split_batches process-{} starts".format(os.getpid()))
    read_bam = open_bam(bamfile, threads=5)
    if read_bam is None:
        batch_q.put('kill')
        return
    total_num = read_bam.count(until_eof=True)
    read_bam.close()
    batch_size = 50
    batches = []
    for i in np.arange(0, total_num, batch_size):
        batches.append(i)
    logging.info("split_batches process-{} generates {} batch/read batches({})".format(os.getpid(), len(batches), batch_size))
    with tqdm(total=len(batches), desc="batch_reader") as pbar:
        read_bam = open_bam(bamfile, threads=5)
        all_reads = read_bam.fetch(until_eof=True)
        count = 0
        batch_count = 0
        batch_tmp = []
        for readitem in all_reads:
            readinfo_dict = readitem.to_dict()
            batch_tmp.append(readinfo_dict)
            count += 1
            if count % batch_size == 0 or count == total_num:
                batch_q.put(batch_tmp)
                pbar.update(1)
                batch_count += 1
                batch_tmp = []
                while batch_q.qsize() > (threads if threads > 1 else 2) * 3:
                    time.sleep(time_wait)
        read_bam.close()
        if batch_count != len(batches):
            logging.info("read {} batches while it should be {} batches!".format(batch_count, len(batches)))
        if len(batch_tmp) > 0:
            logging.info("There are still holes/reads that do not belong any batches!")
    batch_q.put("kill")
    logging.info("split_batches process-{} finished".format(os.getpid()))

def get_read_info(read_bam):
    read_name = read_bam.query_name
    align_start = read_bam.query_alignment_start
    align_end = read_bam.query_alignment_end
    align_pair = read_bam.get_aligned_pairs(matches_only=True)
    fwd_seq = read_bam.get_forward_sequence()
    fwd_quality = read_bam.get_forward_qualities()
    ref_name = read_bam.reference_name
    ref_start = read_bam.reference_start
    ref_end = read_bam.reference_end
    cigar_tuples = read_bam.cigartuples
    cigar_stats = read_bam.get_cigar_stats()
    flag = read_bam.flag
    mapq = read_bam.mapping_quality
    is_unmapped = read_bam.is_unmapped
    is_secondary = read_bam.is_secondary
    is_duplicate = read_bam.is_duplicate
    is_supplementary = read_bam.is_supplementary
    is_reverse = read_bam.is_reverse
    try:
        tag_fi = read_bam.get_tag("fi")
        tag_ri = read_bam.get_tag("ri")
        tag_fp = read_bam.get_tag("fp")
        tag_rp = read_bam.get_tag("rp")
    except KeyError:
        tag_fi = tag_ri = tag_fp = tag_rp = []
    try:
        tag_fn = read_bam.get_tag("fn")
        tag_rn = read_bam.get_tag("rn")
    except KeyError:
        tag_fn = tag_rn = 0
    return (read_name, align_start, align_end, align_pair, fwd_seq, fwd_quality,
            ref_name, ref_start, ref_end, cigar_tuples, cigar_stats, flag, mapq,
            is_unmapped, is_secondary, is_duplicate, is_supplementary, is_reverse,
            tag_fi, tag_ri, tag_fp, tag_rp, tag_fn, tag_rn)

def get_ref_seq_pos(cigar_tuples, reverse_label, align_len):
    cigar_op = cigar_tuples[::-1] if reverse_label == -1 else cigar_tuples
    ref_seq_pos = np.zeros(align_len + 1, dtype=np.int32)
    read_pos, ref_pos = 0, 0
    for cigar, cigar_len in cigar_op:
        if cigar == 1:
            for i in range(read_pos, read_pos + cigar_len):
                ref_seq_pos[i] = -1
            read_pos += cigar_len
        elif cigar in (2, 3):
            ref_pos += cigar_len
        elif cigar in (0, 7, 8):
            for j in range(cigar_len):
                ref_seq_pos[read_pos + j] = ref_pos + j
            read_pos += cigar_len
            ref_pos += cigar_len
        elif cigar == 6:
            pass
    ref_seq_pos[read_pos] = ref_pos
    return ref_seq_pos

# ====== 优化2：使用 str.find 查找 motif ======
def get_motif_loc_in_seq(seqstr, motif):
    """使用 C 级 str.find 加速，支持重叠查找"""
    sites = []
    start = 0
    while True:
        pos = seqstr.find(motif, start)
        if pos == -1:
            break
        sites.append(pos)
        start = pos + 1   # 允许重叠（如 "CGCG" 两个 CG）
    return sites

# ====== 优化3：norm_sig 直接返回 ndarray ======
def norm_sig(signals):
    sshift, sscale = np.mean(signals), np.std(signals)
    if sscale == 0.0:
        return np.zeros_like(signals)
    return np.around((signals - sshift) / sscale, decimals=6)

# ====== 优化4：数组转字符串（C 级，用于最终输出） ======
def _arr_to_str(arr):
    """将一维 numpy 数组转换为逗号分隔的字符串，精确到6位小数，无方括号"""
    if arr.size == 0:
        return ""
    return np.array2string(arr, precision=6, separator=',', max_line_width=np.inf)[1:-1]

# ================== 核心特征提取（已全面优化） ==================
def ext_feature(align_tem, seq_l, norm_method, args):
    (read_name, align_start, align_end, align_pair, fwd_seq, fwd_quality,
     ref_name, ref_start, ref_end, cigar_tuples, cigar_stats, flag, mapq,
     is_unmapped, is_secondary, is_duplicate, is_supplementary, is_reverse,
     tag_fi, tag_ri, tag_fp, tag_rp, tag_fn, tag_rn) = get_read_info(align_tem)

    if args.mode == 'denovo':
        use_ref = False
    else:
        use_ref = True

    # ---------- Read 级别过滤 ----------
    if use_ref:
        if not args.keep_unmapped and is_unmapped:
            return [], 0
        if not args.keep_secondary and is_secondary:
            return [], 0
        if not args.keep_duplicate and is_duplicate:
            return [], 0
        if args.skip_supplementary and is_supplementary:
            return [], 0
        if mapq < args.min_mapq:
            return [], 0
        identity = compute_pct_identity(cigar_stats[0])
        if identity < args.min_identity:
            return [], 0

    seq_seq = fwd_seq
    # ====== 优化5：反向互补用 translate ======
    com_seq = seq_seq[::-1].translate(TRANS_TABLE)

    reverse = is_reverse
    if reverse:
        seq_start = len(seq_seq) - align_end
        seq_end = len(seq_seq) - align_start
        reverse_label = -1
    else:
        seq_start = align_start
        seq_end = align_end
        reverse_label = 1

    if use_ref:
        align_len = seq_end - seq_start
        ref_seq_pos = get_ref_seq_pos(cigar_tuples, reverse_label, align_len)
    else:
        ref_seq_pos = None

    # ====== 优化6：使用 np.take 解码（C 级） ======
    ipd_fwd = np.take(DECODE_TABLE_NP, tag_fi)
    ipd_rev = np.take(DECODE_TABLE_NP, tag_ri)
    pw_fwd  = np.take(DECODE_TABLE_NP, tag_fp)
    pw_rev  = np.take(DECODE_TABLE_NP, tag_rp)

    if len(ipd_fwd) != len(seq_seq) or len(pw_fwd) != len(seq_seq):
        return [], 0
    if len(ipd_rev) != len(seq_seq) or len(pw_rev) != len(seq_seq):
        return [], 0

    # ====== 标准化，结果已是 ndarray ======
    if norm_method == "per_read_global":
        ipd_fwd_norm = norm_sig(ipd_fwd)
        ipd_rev_norm = norm_sig(ipd_rev)
        pw_fwd_norm = norm_sig(pw_fwd)
        pw_rev_norm = norm_sig(pw_rev)
    else:
        ipd_fwd_norm = ipd_fwd
        ipd_rev_norm = ipd_rev
        pw_fwd_norm = pw_fwd
        pw_rev_norm = pw_rev

    # ---- 差分和链间差异 ----
    f_ipd_diff = np.diff(ipd_fwd, prepend=ipd_fwd[0])
    f_pw_diff  = np.diff(pw_fwd, prepend=pw_fwd[0])
    r_ipd_diff = np.diff(ipd_rev, prepend=ipd_rev[0])
    r_pw_diff  = np.diff(pw_rev, prepend=pw_rev[0])

    r_ipd_flipped = ipd_rev[::-1]
    r_pw_flipped  = pw_rev[::-1]
    cross_ipd_f = ipd_fwd - r_ipd_flipped
    cross_pw_f  = pw_fwd - r_pw_flipped
    cross_ipd_r = (r_ipd_flipped - ipd_fwd)[::-1]
    cross_pw_r  = (r_pw_flipped - pw_fwd)[::-1]

    # 标准化差分（直接调用，结果已是 ndarray）
    f_ipd_diff_norm = norm_sig(f_ipd_diff)
    f_pw_diff_norm  = norm_sig(f_pw_diff)
    r_ipd_diff_norm = norm_sig(r_ipd_diff)
    r_pw_diff_norm  = norm_sig(r_pw_diff)
    cross_ipd_f_norm = norm_sig(cross_ipd_f)
    cross_pw_f_norm  = norm_sig(cross_pw_f)
    cross_ipd_r_norm = norm_sig(cross_ipd_r)
    cross_pw_r_norm  = norm_sig(cross_pw_r)

    num_fwd = tag_fn
    num_rev = tag_rn
    tsite_locs = get_motif_loc_in_seq(seq_seq, "CG")

    feature_list = []
    skip_count = 0
    half = seq_l // 2

    for loc in tsite_locs:
        rev_loc = loc + 1
        rev_loc_in_rev = len(seq_seq) - 1 - rev_loc

        if not (half <= loc < len(seq_seq) - half and half <= rev_loc_in_rev < len(seq_seq) - half):
            continue

        # ---------- 位置相关检查 ----------
        if use_ref:
            in_interval = (seq_start <= loc < seq_end)
            if not in_interval:
                if not args.keep_out_of_interval:
                    skip_count += 1
                    continue
                else:
                    chrom_pos = default_ref_loc
                    chrom = "."
                    strand = "."
            else:
                fwd_pos = loc - seq_start
                if ref_seq_pos[fwd_pos] == -1:  # 插入
                    if not args.keep_insertions:
                        skip_count += 1
                        continue
                    else:
                        chrom_pos = default_ref_loc
                        chrom = ref_name
                        strand = "-" if reverse else "+"
                else:
                    if reverse:
                        chrom_pos = ref_end - 1 - ref_seq_pos[fwd_pos]
                    else:
                        chrom_pos = ref_seq_pos[fwd_pos] + ref_start
                    chrom = ref_name
                    strand = "-" if reverse else "+"
        else:
            chrom = "."
            chrom_pos = default_ref_loc
            strand = "."

        f_kmer_seq = seq_seq[(loc - half):(loc + half + 1)]
        r_kmer_seq = com_seq[(rev_loc_in_rev - half):(rev_loc_in_rev + half + 1)]

        # 直接从 ndarray 切片（无需 tolist）
        f_ipd_norm_win = ipd_fwd_norm[(loc - half):(loc + half + 1)]
        f_pw_norm_win  = pw_fwd_norm[(loc - half):(loc + half + 1)]
        r_ipd_norm_win = ipd_rev_norm[(rev_loc_in_rev - half):(rev_loc_in_rev + half + 1)]
        r_pw_norm_win  = pw_rev_norm[(rev_loc_in_rev - half):(rev_loc_in_rev + half + 1)]

        f_ipd_diff_win = f_ipd_diff_norm[(loc - half):(loc + half + 1)]
        f_pw_diff_win  = f_pw_diff_norm[(loc - half):(loc + half + 1)]
        r_ipd_diff_win = r_ipd_diff_norm[(rev_loc_in_rev - half):(rev_loc_in_rev + half + 1)]
        r_pw_diff_win  = r_pw_diff_norm[(rev_loc_in_rev - half):(rev_loc_in_rev + half + 1)]
        cross_ipd_f_win = cross_ipd_f_norm[(loc - half):(loc + half + 1)]
        cross_pw_f_win  = cross_pw_f_norm[(loc - half):(loc + half + 1)]
        cross_ipd_r_win = cross_ipd_r_norm[(rev_loc_in_rev - half):(rev_loc_in_rev + half + 1)]
        cross_pw_r_win  = cross_pw_r_norm[(rev_loc_in_rev - half):(rev_loc_in_rev + half + 1)]

        # feature_list 直接存储 ndarray（不再 .tolist()）
        feature_list.append([
            chrom, chrom_pos, strand, read_name, loc,
            f_kmer_seq, num_fwd,
            f_ipd_norm_win, f_pw_norm_win,
            f_ipd_diff_win, f_pw_diff_win,
            cross_ipd_f_win, cross_pw_f_win,
            r_kmer_seq, num_rev,
            r_ipd_norm_win, r_pw_norm_win,
            r_ipd_diff_win, r_pw_diff_win,
            cross_ipd_r_win, cross_pw_r_win
        ])

    return feature_list, skip_count

# ---------- 以下函数中 modify_feature 已优化字符串转换 ----------
def process_read_info(bam_header, batch, seq_l, norm_method, args):
    total_num = 0
    fail_num = 0
    skip_num = 0
    feat_list = []
    for readinfo in batch:
        try:
            align_tmp = pysam.AlignedSegment.from_dict(readinfo, bam_header)
            feature, skip_this = ext_feature(align_tmp, seq_l, norm_method, args)
            if len(feature) == 0:
                fail_num += 1
            else:
                feat_list += feature
            skip_num += skip_this
        except Exception as e:
            fail_num += 1
        total_num += 1
    return feat_list, total_num, fail_num, skip_num

def modify_feature(features):
    (chrom, chrom_pos, strand, read_name, loc,
     f_kmer_seq, num_fwd,
     f_ipd_norm, f_pw_norm,
     f_ipd_diff, f_pw_diff,
     cross_ipd_f, cross_pw_f,
     r_kmer_seq, num_rev,
     r_ipd_norm, r_pw_norm,
     r_ipd_diff, r_pw_diff,
     cross_ipd_r, cross_pw_r) = features

    # ====== 优化7：使用 np.array2string（C 级）转换数组为字符串 ======
    f_ipd_norm_str = _arr_to_str(f_ipd_norm)
    f_pw_norm_str  = _arr_to_str(f_pw_norm)
    f_ipd_diff_str = _arr_to_str(f_ipd_diff)
    f_pw_diff_str  = _arr_to_str(f_pw_diff)
    cross_ipd_f_str = _arr_to_str(cross_ipd_f)
    cross_pw_f_str  = _arr_to_str(cross_pw_f)
    r_ipd_norm_str = _arr_to_str(r_ipd_norm)
    r_pw_norm_str  = _arr_to_str(r_pw_norm)
    r_ipd_diff_str = _arr_to_str(r_ipd_diff)
    r_pw_diff_str  = _arr_to_str(r_pw_diff)
    cross_ipd_r_str = _arr_to_str(cross_ipd_r)
    cross_pw_r_str  = _arr_to_str(cross_pw_r)

    return "\t".join([
        chrom, str(chrom_pos), strand, read_name, str(loc),
        f_kmer_seq, str(num_fwd),
        f_ipd_norm_str, f_pw_norm_str,
        f_ipd_diff_str, f_pw_diff_str,
        cross_ipd_f_str, cross_pw_f_str,
        r_kmer_seq, str(num_rev),
        r_ipd_norm_str, r_pw_norm_str,
        r_ipd_diff_str, r_pw_diff_str,
        cross_ipd_r_str, cross_pw_r_str
    ])

def ext_batch_feature(bam_header, batch_q, feature_q, stats_q, threads, seq_l, norm_method, args):
    logging.info("extract_batch_features process-{} starts".format(os.getpid()))
    if isinstance(bam_header, OrderedDict) or isinstance(bam_header, dict):
        bam_header = pysam.AlignmentHeader.from_dict(bam_header)
    cnt_batch = 0
    total_num_batch, failed_num_batch, skip_num_batch = 0, 0, 0
    while True:
        if batch_q.empty():
            time.sleep(time_wait)
            continue
        batch = batch_q.get()
        if batch == "kill":
            batch_q.put("kill")
            break
        feature_list, total_num, fail_num, skip_num = process_read_info(bam_header, batch, seq_l, norm_method, args)
        total_num_batch += total_num
        failed_num_batch += fail_num
        skip_num_batch += skip_num
        if len(feature_list) > 0:
            features_batch = [modify_feature(f) for f in feature_list]
            feature_q.put(features_batch)
            while feature_q.qsize() > (threads if threads > 1 else 2) * 3:
                time.sleep(time_wait)
        cnt_batch += 1
    stats_q.put((total_num_batch, failed_num_batch, skip_num_batch))
    logging.info("extract_features process-{} ending, proceed {} reads, {} failed, {} site skipped ."
                 .format(os.getpid(), total_num_batch, failed_num_batch, skip_num_batch))

def write_feature(write_path, feature_q):
    logging.info('write_process-{} starts'.format(os.getpid()))
    with open(write_path, 'w') as f:
        while True:
            if feature_q.empty():
                time.sleep(time_wait)
                continue
            state = feature_q.get()
            if state == "kill":
                logging.info('write_process-{} finished'.format(os.getpid()))
                break
            for feature in state:
                f.write(feature + "\n")
            f.flush()

def ext_ccs_feature(bamfile, seq_len, output_path, threads, norm_method, args):
    logging.info("Extract hifi bam start, please waiting ......")
    start = time.time()
    bamfile = check_input_file(bamfile)
    output_file = check_output_file(output_path)
    batch_q = Queue()
    feature_q = Queue()
    stats_q = Queue()
    read_bam = open_bam(bamfile)
    bam_header = read_bam.header
    read_bam.close()
    q_split = mp.Process(target=split_batch_queue, args=(bamfile, batch_q, threads))
    q_split.daemon = True
    q_split.start()
    p_extract = []
    if threads <= 3:
        extract_threads = 1
    else:
        extract_threads = threads - 3
    for _ in range(extract_threads):
        p = mp.Process(target=ext_batch_feature,
                       args=(bam_header, batch_q, feature_q, stats_q, threads, seq_len, norm_method, args))
        p.daemon = True
        p.start()
        p_extract.append(p)
    p_w = mp.Process(target=write_feature, args=(output_file, feature_q))
    p_w.daemon = True
    p_w.start()
    for p in p_extract:
        p.join()
    q_split.join()
    total_reads = 0
    total_failed = 0
    total_skipped = 0
    for _ in range(extract_threads):
        try:
            r, f, s = stats_q.get(timeout=5)
            total_reads += r
            total_failed += f
            total_skipped += s
        except:
            pass
    feature_q.put("kill")
    p_w.join()
    endtime = time.time()
    logging.info("[main]extract_features_hifi costs {:.1f} seconds".format(endtime - start))
    logging.info("Total reads processed: {}, failed reads: {}, sites successfully extracted: {}, sites skipped : {}"
                 .format(total_reads, total_failed, total_reads - total_failed, total_skipped))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Extract features from HiFi BAM for 5mC detection')
    parser.add_argument('-i', '--input', required=True, help='Input BAM file (indexed)')
    parser.add_argument('-o', '--output', required=True, help='Output file path')
    parser.add_argument('-w', '--window-size', type=int, default=21, help='Window size (odd number, default 21)')
    parser.add_argument('-t', '--threads', type=int, default=32, help='Number of threads (default 32)')
    parser.add_argument('--norm-method', choices=['per_read_global', 'window_global', 'g_based'], default='per_read_global',
                        help='Normalization method: "per_read_global" (global Z-score over entire read, default), '
                             '"window_global" (Z-score over all bases in window), '
                             '"g_based" (Z-score using only G bases in window, skip if G<2)')

    parser.add_argument('--mode', choices=['denovo', 'align'], default='align',
                        help='Mode: "denovo" ignores all alignment-related filters, "align" uses them (default).')
    parser.add_argument('--keep-unmapped', action='store_true', default=False,
                        help='Keep unmapped reads (default: False, i.e., skip)')
    parser.add_argument('--keep-secondary', action='store_true', default=False,
                        help='Keep secondary alignments (default: False, i.e., skip)')
    parser.add_argument('--keep-duplicate', action='store_true', default=False,
                        help='Keep duplicate reads (default: False, i.e., skip)')
    parser.add_argument('--skip-supplementary', action='store_true', default=False,
                        help='Skip supplementary alignments (default: False, i.e., keep)')
    parser.add_argument('--min-mapq', type=int, default=1,
                        help='Minimum MAPQ threshold (default: 1)')
    parser.add_argument('--min-identity', type=float, default=0.0,
                        help='Minimum alignment identity [0.0-1.0] (default: 0.0, no filter)')
    parser.add_argument('--keep-insertions', action='store_true', default=False,
                        help='Keep sites that are insertions (ref position == -1) (default: False, i.e., skip)')
    parser.add_argument('--keep-out-of-interval', action='store_true', default=False,
                        help='Keep sites outside the alignment interval (default: False, i.e., skip)')

    args = parser.parse_args()
    ext_ccs_feature(args.input, args.window_size, args.output, args.threads, args.norm_method, args)