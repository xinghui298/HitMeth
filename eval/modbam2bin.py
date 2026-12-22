#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
modbam_to_bin.py

从带 MM/ML 标签的 BAM 提取甲基化位点，输出 bam2modbam.py 兼容的 .bin。

输出格式：
    每个染色体一个文件：<output_dir>/<chrom>.bin
    每条记录 12 字节：<int64 pos><float32 logit>

坐标规则：
    - 输出 pos 为 0-based。
    - 只处理 MM 标签中的 C+m 条目。
    - MM 位置默认按“原始 read 方向”解释，与 bam2modbam.py 一致。
    - 默认不做位置转换，直接输出参考坐标 ref_pos。
    - 加 --convert-pos 后：
        反向 read 的原始 C 对应参考正链的 G，
        输出时减 1，换算成正链 CpG 的 C 坐标 (ref_pos - 1)。
    - 同一个位置出现多次时不合并，直接写多条记录。

MM 语法：
    ([ACGTUN][-+]([A-Za-z]+|[0-9]+)[.?]?(,[0-9]+)*;)*

    其中 code 后面的 '.' 或 '?' 是修饰状态标记，不是 modification code。
    例如：
        C+m?      -> code='m', status='?'
        A+a.      -> code='a', status='.'
        C+mh?     -> codes=['m','h'], status='?'
        G-h?,4397 -> code='h', status='?', skips=[4397]

    '?' 表示被跳过的碱基修饰状态未知；
    '.' 或没有标记表示被跳过的碱基大概率未修饰。
    这不影响被调用位点与 ML 的对应关系。

ML 转换：
    q = ML 字节值 (0-255)
    p = (q + 0.5) / 256
    logit = log(p / (1 - p))
    这样 q >= 128 对应 sigmoid(logit) >= 0.5。

加速点：
    - NumPy 向量化查找 C 位点
    - CIGAR 索引 + searchsorted 映射 query -> reference
    - 每条 read 批量写 records
    - 只处理包含 C+m 的 read
    - ML -> logit 向量化

依赖：
    pip install pysam numpy

示例：
    # 默认：不做位置转换
    python modbam_to_bin.py -i input.mod.bam -o output_sites

    # 反向 read 的 C 转成正链 CpG 的 C 坐标
    python modbam_to_bin.py -i input.mod.bam -o output_sites --convert-pos

    # 如果 MM 标签位置实际是相对 BAM 中存储的 SEQ 方向：
    python modbam_to_bin.py -i input.mod.bam -o output_sites --mm-orientation seq
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pysam

BIN_DTYPE = np.dtype([("pos", "<i8"), ("logit", "<f4")])
BIN_RECORD_SIZE = BIN_DTYPE.itemsize  # 12

_COMPLEMENT = str.maketrans(
    "ACGTNacgtn",
    "TGCANtgcan",
)

# CIGAR op codes
_CIGAR_M = 0
_CIGAR_I = 1
_CIGAR_D = 2
_CIGAR_N = 3
_CIGAR_S = 4
_CIGAR_H = 5
_CIGAR_P = 6
_CIGAR_EQ = 7
_CIGAR_X = 8


@dataclass
class MMEntry:
    base: str
    strand: str
    codes: List[str]
    skips: List[int]
    status: Optional[str] = None   # '.' 或 '?'


@dataclass
class CigarIndex:
    q_starts: np.ndarray
    q_lens: np.ndarray
    r_starts: np.ndarray
    aligned: np.ndarray


def reverse_complement(seq: str) -> str:
    return seq.translate(_COMPLEMENT)[::-1]


def get_first_tag(read, names: Tuple[str, ...]):
    for name in names:
        if read.has_tag(name):
            return read.get_tag(name)
    return None


def parse_mm_tag(mm: str) -> List[MMEntry]:
    """
    解析 MM:Z 标签。

    SAMtags 语法：
        ([ACGTUN][-+]([A-Za-z]+|[0-9]+)[.?]?(,[0-9]+)*;)*

    注意：
        code 后面的 '.' 或 '?' 是修饰状态标记，不是 modification code。
    """
    entries: List[MMEntry] = []

    for block in mm.split(";"):
        block = block.strip()
        if not block:
            continue

        parts = block.split(",")
        head = parts[0].strip()

        if len(head) < 3:
            raise ValueError(f"MM 条目头非法: {head!r}")

        base = head[0].upper()
        strand = head[1]
        code_str = head[2:].strip()

        if strand not in ("+", "-"):
            raise ValueError(f"MM strand 非法: {strand!r}")
        if not code_str:
            raise ValueError(f"MM modification code 为空: {head!r}")

        # 分离可选状态标记 '.' / '?'
        status: Optional[str] = None
        if code_str[-1] in (".", "?"):
            status = code_str[-1]
            code_str = code_str[:-1].strip()

        if not code_str:
            raise ValueError(f"MM modification code 为空: {head!r}")

        # 数字是单个 ChEBI code；字母串可能表示多个 code，例如 mh
        if code_str.isdigit():
            codes = [code_str]
        else:
            codes = list(code_str)

        skips: List[int] = []
        for token in parts[1:]:
            token = token.strip()
            if token == "":
                continue
            value = int(token)
            if value < 0:
                raise ValueError(f"MM skip count 为负数: {value}")
            skips.append(value)

        entries.append(
            MMEntry(
                base=base,
                strand=strand,
                codes=codes,
                skips=skips,
                status=status,
            )
        )

    return entries


def as_ml_array(ml) -> np.ndarray:
    if isinstance(ml, (bytes, bytearray, memoryview)):
        return np.frombuffer(ml, dtype=np.uint8)
    return np.asarray(ml, dtype=np.uint8)


def original_read_sequence(read) -> Optional[str]:
    """
    返回原始 read 方向序列，即未做 reverse complement 的序列。
    """
    try:
        seq = read.get_forward_sequence()
    except (AttributeError, ValueError):
        seq = None

    if seq is not None:
        return seq

    seq = read.query_sequence
    if seq is None:
        return None
    if read.is_reverse:
        seq = reverse_complement(seq)
    return seq


def canonical_positions(seq: str, base: str) -> np.ndarray:
    """
    向量化返回 seq 中所有 canonical base 的下标。
    """
    base = base.upper()
    if base == "U":
        base = "T"

    encoded = seq.encode("ascii", errors="replace")
    arr = np.frombuffer(encoded, dtype=np.uint8)

    upper = ord(base)
    lower = ord(base.lower())

    mask = (arr == upper) | (arr == lower)
    return np.flatnonzero(mask).astype(np.int64, copy=False)


def positions_from_skips(
    canonical: np.ndarray,
    skips: List[int],
) -> Optional[np.ndarray]:
    """
    MM skip counts -> 被修饰碱基在序列中的下标。

    skips[0] 表示第一个被修饰碱基前面有多少个 canonical base。
    """
    if not skips:
        return np.empty(0, dtype=np.int64)

    skip_arr = np.asarray(skips, dtype=np.int64)
    indices = np.cumsum(skip_arr + 1, dtype=np.int64) - 1

    if indices[-1] >= canonical.size:
        return None

    return canonical[indices]


def ml_to_logits(qvals: np.ndarray) -> np.ndarray:
    """ML 0-255 -> logit，向量化。"""
    q = np.clip(qvals.astype(np.float64), 0.0, 255.0)
    p = (q + 0.5) / 256.0
    return np.log(p / (1.0 - p))


def build_cigar_index(read) -> Optional[CigarIndex]:
    """
    为一条 read 建 CIGAR 索引。

    q_starts/q_lens 用于把 SEQ 上的 query position 映射到参考坐标。
    """
    cigartuples = read.cigartuples
    if not cigartuples:
        return None

    n_ops = len(cigartuples)
    q_starts = np.empty(n_ops, dtype=np.int64)
    q_lens = np.empty(n_ops, dtype=np.int64)
    r_starts = np.empty(n_ops, dtype=np.int64)
    aligned = np.zeros(n_ops, dtype=bool)

    q = 0
    r = int(read.reference_start)

    for i, (op, length) in enumerate(cigartuples):
        length = int(length)
        q_starts[i] = q
        r_starts[i] = r

        if op in (_CIGAR_M, _CIGAR_EQ, _CIGAR_X):
            q_lens[i] = length
            aligned[i] = True
            q += length
            r += length
        elif op in (_CIGAR_I, _CIGAR_S):
            q_lens[i] = length
            q += length
        elif op in (_CIGAR_D, _CIGAR_N):
            q_lens[i] = 0
            r += length
        elif op in (_CIGAR_H, _CIGAR_P):
            q_lens[i] = 0
        else:
            q_lens[i] = 0

    if q != read.query_length:
        return None

    return CigarIndex(
        q_starts=q_starts,
        q_lens=q_lens,
        r_starts=r_starts,
        aligned=aligned,
    )


def map_query_to_reference(
    qpos: np.ndarray,
    index: CigarIndex,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    把 SEQ 上的 query position 映射成参考坐标。

    返回：
        ref:   参考坐标，非法位置为 -1
        valid: 是否成功映射
    """
    if qpos.size == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=bool),
        )

    n_ops = index.q_starts.size

    # 找 qpos 落在哪个 CIGAR op
    op_idx = np.searchsorted(index.q_starts, qpos, side="right") - 1

    valid = op_idx >= 0
    op_idx_clipped = np.clip(op_idx, 0, n_ops - 1)

    op_q_start = index.q_starts[op_idx_clipped]
    op_q_end = op_q_start + index.q_lens[op_idx_clipped]

    valid &= qpos < op_q_end
    valid &= index.aligned[op_idx_clipped]

    ref = index.r_starts[op_idx_clipped] + (qpos - op_q_start)
    ref = np.where(valid, ref, -1)

    return ref, valid


def safe_chrom_name(chrom: str) -> str:
    if chrom in (".", ".."):
        raise ValueError(f"非法染色体名: {chrom!r}")
    if os.sep in chrom:
        raise ValueError(f"染色体名包含路径分隔符: {chrom!r}")
    if os.altsep and os.altsep in chrom:
        raise ValueError(f"染色体名包含路径分隔符: {chrom!r}")
    return chrom


def sort_bin_file(tmp_path: str, final_path: str) -> int:
    """按 pos 排序临时 bin，输出最终 bin，返回记录数。"""
    data = np.fromfile(tmp_path, dtype=BIN_DTYPE)

    if data.size == 0:
        with open(final_path, "wb"):
            pass
        n = 0
    else:
        data.sort(order="pos")
        data.tofile(final_path)
        n = int(data.size)

    os.remove(tmp_path)
    return n


def append_records(handle, positions: np.ndarray, logits: np.ndarray) -> None:
    """把一批记录一次性写入临时 bin。"""
    if positions.size == 0:
        return

    records = np.empty(positions.size, dtype=BIN_DTYPE)
    records["pos"] = positions
    records["logit"] = logits

    handle.write(records.tobytes())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="从带 MM/ML 标签的 BAM 生成 bam2modbam 兼容的 .bin 文件",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "-i", "--input",
        required=True,
        help="输入 BAM（必须包含 MM 和 ML 标签）",
    )
    parser.add_argument(
        "-o", "--output",
        required=True,
        help="输出目录，每个染色体写一个 <chrom>.bin",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="BAM 解压线程数",
    )
    parser.add_argument(
        "--min-mapq",
        type=int,
        default=0,
        help="最小 mapping quality",
    )
    parser.add_argument(
        "--include-secondary",
        action="store_true",
        help="保留 secondary alignments",
    )
    parser.add_argument(
        "--include-supplementary",
        action="store_true",
        help="保留 supplementary alignments",
    )
    parser.add_argument(
        "--mod-code",
        default="m",
        help="要提取的 modification code，默认 m (5mC)",
    )
    parser.add_argument(
        "--mm-orientation",
        choices=("forward", "seq"),
        default="forward",
        help=(
            "MM 位置的参考方向："
            "forward=原始 read 方向（bam2modbam 的写法，默认）；"
            "seq=按 BAM SEQ 字段方向解释"
        ),
    )
    parser.add_argument(
        "--convert-pos",
        "--pos-convert",
        "--convert-position",
        dest="convert_pos",
        action="store_true",
        help=(
            "开启位置转换：反向 read 的 C 输出为参考正链 CpG 的 C 坐标 "
            "(ref_pos - 1)。默认关闭，直接输出 ref_pos。"
        ),
    )

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not os.path.isfile(args.input):
        print(f"输入 BAM 不存在: {args.input}", file=sys.stderr)
        return 1

    if args.threads < 1:
        args.threads = 1
    if args.min_mapq < 0:
        parser.error("--min-mapq 不能为负数")

    out_dir = os.path.abspath(args.output)
    os.makedirs(out_dir, exist_ok=True)
    if not os.path.isdir(out_dir):
        print(f"输出路径不是目录: {out_dir}", file=sys.stderr)
        return 1

    print(f"输入 BAM: {args.input}")
    print(f"输出目录: {out_dir}")
    print(f"目标 modification: C+{args.mod_code}")
    print(f"MM 方向: {args.mm_orientation}")
    print(f"位置转换: {'开启' if args.convert_pos else '关闭'}")
    print("说明: 只处理 MM 中的 C+m 条目；其他 base/strand 条目会跳过")

    if args.convert_pos and args.mm_orientation == "seq":
        print(
            "[警告] --convert-pos 仅在 --mm-orientation forward 下生效；"
            "seq 模式不会做 -1 转换",
            file=sys.stderr,
        )

    handles: Dict[str, object] = {}
    tmp_paths: Dict[str, str] = {}

    reads_seen = 0
    reads_with_target = 0
    reads_used = 0
    bad_reads = 0

    calls_target = 0
    calls_written = 0
    calls_no_ref = 0
    calls_out_of_bounds = 0

    target_mod = args.mod_code

    try:
        with pysam.AlignmentFile(
            args.input,
            "rb",
            threads=args.threads,
        ) as bam:

            for read in bam.fetch(until_eof=True):
                reads_seen += 1

                if reads_seen % 100000 == 0:
                    print(
                        f"  已扫描 {reads_seen:,} reads, "
                        f"写出 {calls_written:,} calls"
                    )

                if read.is_unmapped:
                    continue
                if read.is_secondary and not args.include_secondary:
                    continue
                if read.is_supplementary and not args.include_supplementary:
                    continue
                if read.mapping_quality < args.min_mapq:
                    continue
                if read.reference_name is None:
                    continue

                mm = get_first_tag(read, ("MM", "Mm"))
                ml = get_first_tag(read, ("ML", "Ml"))

                if mm is None or ml is None:
                    continue

                if isinstance(mm, bytes):
                    mm = mm.decode("ascii", errors="replace")

                try:
                    entries = parse_mm_tag(mm)
                except Exception as exc:
                    bad_reads += 1
                    if bad_reads <= 5:
                        print(
                            f"[警告] read {read.query_name}: 解析 MM 失败: {exc}",
                            file=sys.stderr,
                        )
                    continue

                if not entries:
                    continue

                has_target = any(
                    entry.base == "C"
                    and entry.strand == "+"
                    and target_mod in entry.codes
                    for entry in entries
                )
                if not has_target:
                    continue

                reads_with_target += 1

                try:
                    ml_array = as_ml_array(ml)
                except Exception as exc:
                    bad_reads += 1
                    if bad_reads <= 5:
                        print(
                            f"[警告] read {read.query_name}: 读取 ML 失败: {exc}",
                            file=sys.stderr,
                        )
                    continue

                expected_ml = sum(
                    len(entry.skips) * len(entry.codes)
                    for entry in entries
                )
                if ml_array.size != expected_ml:
                    bad_reads += 1
                    if bad_reads <= 5:
                        print(
                            f"[警告] read {read.query_name}: "
                            f"ML 长度 {ml_array.size} != 期望 {expected_ml}，跳过",
                            file=sys.stderr,
                        )
                    continue

                seq_stored = read.query_sequence
                if seq_stored is None:
                    bad_reads += 1
                    continue

                if args.mm_orientation == "forward":
                    seq_for_mm = original_read_sequence(read)
                else:
                    seq_for_mm = seq_stored

                if seq_for_mm is None:
                    bad_reads += 1
                    continue

                length = len(seq_stored)
                if len(seq_for_mm) != length:
                    bad_reads += 1
                    if bad_reads <= 5:
                        print(
                            f"[警告] read {read.query_name}: 序列长度不一致，跳过",
                            file=sys.stderr,
                        )
                    continue

                cigar_index = build_cigar_index(read)
                if cigar_index is None:
                    bad_reads += 1
                    if bad_reads <= 5:
                        print(
                            f"[警告] read {read.query_name}: 构建 CIGAR 索引失败，跳过",
                            file=sys.stderr,
                        )
                    continue

                chrom = safe_chrom_name(read.reference_name)
                chrom_len = bam.get_reference_length(chrom)
                is_reverse = read.is_reverse

                coordinate_shift = -1 if (
                    args.convert_pos
                    and args.mm_orientation == "forward"
                    and is_reverse
                ) else 0

                # 只在包含目标 C+m 时计算一次 C 位点
                canonical_c = canonical_positions(seq_for_mm, "C")

                ml_offset = 0
                read_pos_chunks: List[np.ndarray] = []
                read_logit_chunks: List[np.ndarray] = []

                malformed = False

                for entry in entries:
                    n_pos = len(entry.skips)
                    n_codes = len(entry.codes)

                    is_target = (
                        entry.base == "C"
                        and entry.strand == "+"
                        and target_mod in entry.codes
                    )

                    if not is_target:
                        ml_offset += n_pos * n_codes
                        continue

                    positions = positions_from_skips(
                        canonical_c,
                        entry.skips,
                    )

                    if positions is None or positions.size != n_pos:
                        malformed = True
                        break

                    code_index = entry.codes.index(target_mod)
                    qvals = ml_array[
                        ml_offset + code_index:
                        ml_offset + n_pos * n_codes:
                        n_codes
                    ]

                    calls_target += positions.size

                    if args.mm_orientation == "forward" and is_reverse:
                        seq_positions = length - 1 - positions
                    else:
                        seq_positions = positions

                    ref_pos, mapped = map_query_to_reference(
                        seq_positions,
                        cigar_index,
                    )

                    if not mapped.any():
                        calls_no_ref += int(positions.size)
                        ml_offset += n_pos * n_codes
                        continue

                    calls_no_ref += int((~mapped).sum())

                    ref_valid = ref_pos[mapped]
                    q_valid = qvals[mapped]

                    bin_pos = ref_valid + coordinate_shift
                    in_bounds = (
                        (bin_pos >= 0)
                        & (bin_pos < chrom_len)
                    )

                    n_out = int((~in_bounds).sum())
                    calls_out_of_bounds += n_out

                    if in_bounds.any():
                        read_pos_chunks.append(bin_pos[in_bounds])
                        read_logit_chunks.append(
                            ml_to_logits(q_valid[in_bounds])
                        )

                    ml_offset += n_pos * n_codes

                if malformed:
                    bad_reads += 1
                    if bad_reads <= 5:
                        print(
                            f"[警告] read {read.query_name}: "
                            f"MM skip count 超出序列范围，跳过",
                            file=sys.stderr,
                        )
                    continue

                if not read_pos_chunks:
                    continue

                all_pos = np.concatenate(read_pos_chunks)
                all_logits = np.concatenate(read_logit_chunks)

                if chrom not in handles:
                    tmp_path = os.path.join(
                        out_dir,
                        f"{chrom}.tmp.bin",
                    )
                    handles[chrom] = open(
                        tmp_path,
                        "wb",
                        buffering=4 * 1024 * 1024,
                    )
                    tmp_paths[chrom] = tmp_path

                append_records(handles[chrom], all_pos, all_logits)

                calls_written += all_pos.size
                reads_used += 1

    except Exception as exc:
        print(f"处理 BAM 时出错: {exc}", file=sys.stderr)
        return 1

    finally:
        for handle in handles.values():
            handle.close()

    if not tmp_paths:
        print("\n没有写出任何位点。")
        print(f"扫描 reads: {reads_seen:,}")
        print(f"带目标 C+m 的 reads: {reads_with_target:,}")
        return 0

    print("\n开始排序并生成最终 .bin ...")

    sorted_chroms = 0
    for chrom in sorted(tmp_paths):
        tmp_path = tmp_paths[chrom]
        final_path = os.path.join(out_dir, f"{chrom}.bin")

        try:
            n = sort_bin_file(tmp_path, final_path)
        except Exception as exc:
            print(f"排序 {chrom} 失败: {exc}", file=sys.stderr)
            return 1

        sorted_chroms += 1
        print(f"  {chrom}.bin: {n:,} records")

    print("\n完成")
    print(f"扫描 reads              : {reads_seen:,}")
    print(f"带目标 C+m 的 reads      : {reads_with_target:,}")
    print(f"实际写出位点的 reads     : {reads_used:,}")
    print(f"目标 C+m calls           : {calls_target:,}")
    print(f"写出 records             : {calls_written:,}")
    print(f"无参考位置而跳过         : {calls_no_ref:,}")
    print(f"坐标越界而跳过           : {calls_out_of_bounds:,}")
    print(f"异常 reads               : {bad_reads:,}")
    print(f"输出染色体数             : {sorted_chroms:,}")
    print(f"输出目录                 : {out_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())