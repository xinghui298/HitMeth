#!/usr/bin/env python3
"""
软/硬投票推理脚本

输入：一阶段输出的二进制位点目录（每个染色体一个 .bin 文件）
      每条记录 12 字节：<int64 pos> + <float32 logit>
输出：BED 格式（chrom, pos, pos+1, prob, depth）

--mode 支持：
  prob_soft   同一 pos 的每个 logit 先 sigmoid，再对概率求均值（原行为，默认）
  hard        同一 pos 的每个 logit 以 0 为界二值化（>0 -> 1，否则 0），再求均值
  logits_soft 同一 pos 先求 logits 均值，再对均值做 sigmoid
"""

import os
import glob
import mmap
import argparse
import logging

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

RECORD_SIZE = 12
MODES = ("prob_soft", "hard", "logits_soft")


def sigmoid(x: np.ndarray) -> np.ndarray:
    """数值稳定版 sigmoid（避免大正/负值触发 exp 溢出警告）。"""
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x, dtype=np.float64)

    nonneg = x >= 0
    out[nonneg] = 1.0 / (1.0 + np.exp(-x[nonneg]))

    neg = ~nonneg
    exp_x = np.exp(x[neg])
    out[neg] = exp_x / (1.0 + exp_x)
    return out


def process_chrom(bin_path: str, mode: str = "prob_soft"):
    """
    读取单个 .bin 文件，返回 [(pos, prob, depth), ...]，按 pos 升序。

    同一 pos 上的多条记录按 mode 聚合：
      prob_soft   : mean(sigmoid(logit_i))
      hard        : mean(logit_i > 0)
      logits_soft : sigmoid(mean(logit_i))
    """
    size = os.path.getsize(bin_path)
    num_records, remainder = divmod(size, RECORD_SIZE)
    if remainder:
        logger.warning(
            "%s 的大小 %d 不是 %d 的整数倍，末尾 %d 字节被忽略",
            bin_path, size, RECORD_SIZE, remainder,
        )
    if num_records == 0:
        return []

    # 读取并按小端格式解析：每条 12 字节 = int64 pos + float32 logit
    with open(bin_path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            raw = np.frombuffer(
                mm, dtype=np.uint8, count=num_records * RECORD_SIZE
            ).reshape(num_records, RECORD_SIZE)

            # copy() 后数组与 mmap 解耦；否则 mm.close() 会因导出 buffer 抛 BufferError
            positions = raw[:, 0:8].copy().view("<i8").ravel()
            logits = raw[:, 8:12].copy().view("<f4").ravel()
        finally:
            raw = None  # 释放 numpy 对 mmap 的导出引用
            mm.close()

    # 按 pos 排序，便于分组
    order = np.argsort(positions, kind="stable")
    positions_sorted = positions[order]
    logits_sorted = logits[order].astype(np.float64)

    # 分组边界：同一 pos 的第一条记录下标
    unique_pos, start_idx = np.unique(positions_sorted, return_index=True)
    counts = np.diff(np.append(start_idx, len(positions_sorted)))

    if mode == "prob_soft":
        # 原行为：逐条 sigmoid 后求均值
        probs = np.add.reduceat(sigmoid(logits_sorted), start_idx) / counts
    elif mode == "hard":
        # logit > 0 记为 1，否则记为 0（logit == 0 视为 0）
        votes = (logits_sorted > 0.0).astype(np.float64)
        probs = np.add.reduceat(votes, start_idx) / counts
    elif mode == "logits_soft":
        # 先求 logits 均值，再 sigmoid
        mean_logits = np.add.reduceat(logits_sorted, start_idx) / counts
        probs = sigmoid(mean_logits)
    else:
        raise ValueError(f"未知模式: {mode}")

    return list(zip(unique_pos.tolist(), probs.tolist(), counts.tolist()))


def main():
    parser = argparse.ArgumentParser(
        description="软/硬投票推理（logits → 概率/二值 → 按 pos 聚合）"
    )
    parser.add_argument(
        "-i", "--input-dir", required=True,
        help="包含 *.bin 文件的目录",
    )
    parser.add_argument(
        "-o", "--output", required=True,
        help="输出 BED 文件路径",
    )
    parser.add_argument(
        "-m", "--mode",
        choices=MODES,
        default="prob_soft",
        help=(
            "投票模式：prob_soft=逐条 sigmoid 后平均（默认）；"
            "hard=logit>0 二值化后平均；"
            "logits_soft=先平均 logits 再 sigmoid"
        ),
    )
    parser.add_argument(
        "--no-sort", action="store_true",
        help="跳过全局排序（默认按 chrom, pos 排序）",
    )
    args = parser.parse_args()

    bin_files = sorted(glob.glob(os.path.join(args.input_dir, "*.bin")))
    if not bin_files:
        logger.error("在 %s 中未找到任何 .bin 文件", args.input_dir)
        return

    logger.info("找到 %d 个 .bin 文件", len(bin_files))
    logger.info("投票模式: %s", args.mode)

    os.makedirs(
        os.path.dirname(os.path.abspath(args.output)) or ".",
        exist_ok=True,
    )

    total = 0
    with open(args.output, "w") as out:
        for bin_path in bin_files:
            chrom = os.path.splitext(os.path.basename(bin_path))[0]
            results = process_chrom(bin_path, mode=args.mode)
            for pos, prob, depth in results:
                out.write(f"{chrom}\t{pos}\t{pos + 1}\t{prob:.6f}\t{depth}\n")
            total += len(results)
            logger.info("  %s: %s 个位点", chrom, f"{len(results):,}")

    if not args.no_sort and len(bin_files) > 1:
        logger.info("排序输出...")
        import subprocess

        tmp = args.output + ".tmp"
        try:
            subprocess.check_call(
                ["sort", "-k1,1", "-k2,2n", "-o", tmp, args.output]
            )
            os.replace(tmp, args.output)
        except (subprocess.CalledProcessError, FileNotFoundError):
            logger.warning("系统 sort 不可用，保持原始顺序")
            if os.path.exists(tmp):
                os.remove(tmp)

    logger.info("完成，共 %s 个位点 → %s", f"{total:,}", args.output)


if __name__ == "__main__":
    main()