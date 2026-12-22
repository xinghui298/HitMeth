#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
evaluate_sites.py

评测 bam2modbam.py 输出的 .bin 位点文件。

答案 BED 格式（至少 6 列）：
    chrom  start  end  score  support  reject

规则：
    score == 100  -> 正样本
    score == 0    -> 负样本
    其他 score    -> 忽略
    过滤条件      -> support + reject >= --min-support

实验样本参数格式：
    PATH:NAME

.bin 记录格式：
    <int64 pos><float32 logit>   # 每条 12 字节

抽样规则（指定 --sample-observations X 时）：
    1. 先构建所有样本的公共位点集合，交集按 (chrom, pos) 判断。
    2. 公共位点按标签分成正、负两组。
    3. 每轮在每个组内独立随机打乱位点。
    4. 对位点 i：
           k_i = min(各样本在该位点的记录数)
       如果样本 A 有 3 条、样本 B 有 4 条，则该位点每个样本贡献 3 条；
       B 的 4 条中随机抽 3 条。
    5. 正样本目标 X//2，负样本目标 X - X//2。
       X 为奇数时，随机决定哪一类多 1 条。
    6. 组内按 k_i 累加，直到达到该类目标。
       最后一个位点如果会超过目标，只取还差的条数，
       并从每个样本在该位点的记录中随机抽取相应条数。
    7. 如果某一类容量不足目标，则用尽该类容量，剩余从另一类补足。
       两类总容量仍然不足 X 时才会报错。
    8. 每轮每个样本的 N 都严格等于 X，且正负尽量接近 1:1。

输出：
    Acc、Precision、Recall、F1、AUC、Specificity、TP/TN/FP/FN
    多轮时输出 mean ± std。
"""

from __future__ import annotations

import argparse
import csv
import gzip
import math
import os
import sys
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

BIN_DTYPE = np.dtype([("pos", "<i8"), ("logit", "<f4")])
BIN_RECORD_SIZE = BIN_DTYPE.itemsize  # 12

POS_SCORE = 100.0
NEG_SCORE = 0.0

COUNT_KEYS = ("n", "pos", "neg", "tp", "tn", "fp", "fn")
METRIC_KEYS = ("accuracy", "precision", "recall", "f1", "auc", "specificity")
ALL_KEYS = COUNT_KEYS + METRIC_KEYS


# ---------------------------------------------------------------------------
# 答案 BED
# ---------------------------------------------------------------------------
@dataclass
class TruthChrom:
    """单个染色体的答案位点，pos 已去重并排序。"""

    pos: np.ndarray       # int64
    label: np.ndarray     # int8: 1=正样本, 0=负样本, -1=其他
    support: np.ndarray   # int64
    reject: np.ndarray    # int64


def _open_text(path: str):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def load_truth_bed(path: str) -> Tuple[Dict[str, TruthChrom], Dict[str, int]]:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"答案 BED 不存在: {path}")

    raw: Dict[str, Tuple[array, array, array, array]] = {}
    stats = {
        "lines": 0,
        "malformed": 0,
        "bad_score": 0,
        "duplicates": 0,
    }

    with _open_text(path) as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.lstrip("\ufeff").strip()
            if not line:
                continue
            if line.startswith("#") or line.startswith("track") or line.startswith("browser"):
                continue

            fields = line.split()
            if len(fields) < 6:
                stats["malformed"] += 1
                if stats["malformed"] <= 5:
                    print(
                        f"[警告] BED 第 {line_no} 行列数不足 6，已跳过: {line!r}",
                        file=sys.stderr,
                    )
                continue

            chrom, start_s, _end_s, score_s, support_s, reject_s = fields[:6]

            try:
                start = int(start_s)
                score = float(score_s)
                support = int(float(support_s))
                reject = int(float(reject_s))
            except ValueError:
                stats["malformed"] += 1
                if stats["malformed"] <= 5:
                    print(
                        f"[警告] BED 第 {line_no} 行解析失败，已跳过: {line!r}",
                        file=sys.stderr,
                    )
                continue

            if start < 0 or support < 0 or reject < 0:
                stats["malformed"] += 1
                if stats["malformed"] <= 5:
                    print(
                        f"[警告] BED 第 {line_no} 行坐标或计数非法，已跳过: {line!r}",
                        file=sys.stderr,
                    )
                continue

            if not math.isfinite(score):
                stats["bad_score"] += 1
                continue

            if chrom not in raw:
                raw[chrom] = (array("q"), array("d"), array("q"), array("q"))

            pos_arr, score_arr, sup_arr, rej_arr = raw[chrom]
            pos_arr.append(start)
            score_arr.append(score)
            sup_arr.append(support)
            rej_arr.append(reject)
            stats["lines"] += 1

    truth: Dict[str, TruthChrom] = {}

    for chrom, (pos_a, score_a, sup_a, rej_a) in raw.items():
        pos = np.frombuffer(pos_a, dtype=np.int64)
        score = np.frombuffer(score_a, dtype=np.float64)
        support = np.frombuffer(sup_a, dtype=np.int64)
        reject = np.frombuffer(rej_a, dtype=np.int64)

        # 答案按要求去重。np.unique 同时完成排序。
        # 必须用 first_idx 重排 score/support/reject，否则原 BED 乱序时标签会错位。
        uniq_pos, first_idx = np.unique(pos, return_index=True)
        duplicate_count = int(pos.size - uniq_pos.size)
        if duplicate_count:
            stats["duplicates"] += duplicate_count

        score = score[first_idx]
        support = support[first_idx]
        reject = reject[first_idx]

        label = np.full(uniq_pos.shape, -1, dtype=np.int8)
        label[score == POS_SCORE] = 1
        label[score == NEG_SCORE] = 0

        truth[chrom] = TruthChrom(
            pos=uniq_pos.astype(np.int64, copy=False),
            label=label,
            support=support,
            reject=reject,
        )

    if stats["duplicates"]:
        print(
            f"[警告] 答案 BED 中有 {stats['duplicates']} 个重复 (chrom, pos)，"
            f"已去重并保留排序后的第一条",
            file=sys.stderr,
        )

    return truth, stats


# ---------------------------------------------------------------------------
# 实验样本与 .bin
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Sample:
    path: Path
    name: str

    def bin_for_chrom(self, chrom: str) -> Optional[Path]:
        """返回该样本某条染色体的 bin 文件，不存在则返回 None。"""
        if self.path.is_dir():
            candidate = self.path / f"{chrom}.bin"
            return candidate if candidate.is_file() else None

        # 单文件模式：文件名必须与染色体名对应，例如 chr1.bin
        filename = self.path.name
        for suffix in (".tmp.bin", ".bin"):
            if filename.endswith(suffix):
                stem = filename[: -len(suffix)]
                return self.path if stem == chrom else None
        return None


def parse_sample_spec(spec: str) -> Sample:
    """
    解析 PATH:NAME。
    使用 rsplit(':', 1)，兼容 Windows 的 C:\\data\\sample.sites:name。
    """
    spec = spec.strip()
    if not spec:
        raise ValueError("空的样本参数")

    if ":" in spec:
        path_s, name = spec.rsplit(":", 1)
    else:
        path_s, name = spec, ""

    path = Path(path_s).expanduser()
    if not name:
        name = path.name

    if not path.exists():
        raise FileNotFoundError(f"样本路径不存在: {path}")
    if not name:
        raise ValueError(f"无法确定样本名: {spec!r}")

    return Sample(path=path, name=name)


def load_bin(path: Path) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    读取一个 bin 文件，返回按 pos 排序的 (pos, logit)。

    这里不去重、不聚合。
    同一位点出现几条记录，就返回几条记录。
    """
    size = path.stat().st_size
    if size == 0:
        return None
    if size % BIN_RECORD_SIZE != 0:
        raise ValueError(
            f"bin 文件大小 {size} 不是 {BIN_RECORD_SIZE} 的整数倍，"
            f"文件可能损坏: {path}"
        )

    data = np.fromfile(path, dtype=BIN_DTYPE)
    if data.size == 0:
        return None

    pos = data["pos"].astype(np.int64, copy=False)
    logit = data["logit"].astype(np.float64, copy=False)

    finite = np.isfinite(logit)
    if not finite.all():
        pos = pos[finite]
        logit = logit[finite]
        if pos.size == 0:
            return None

    # 保留重复记录，只做排序，便于后续 searchsorted 查区间。
    order = np.argsort(pos, kind="stable")
    return pos[order], logit[order]


def match_ranges(
    bin_pos: np.ndarray,
    query_pos: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    对每个 query_pos，查找 bin_pos 中所有相同位置所在的区间。

    返回：
        left:   起始索引
        counts: 该位置在 bin 中的记录数，0 表示不存在
        found:  counts > 0
    """
    left = np.searchsorted(bin_pos, query_pos, side="left").astype(np.int64, copy=False)
    right = np.searchsorted(bin_pos, query_pos, side="right").astype(np.int64, copy=False)
    counts = right - left
    return left, counts, counts > 0


def expand_matches(
    bin_logit: np.ndarray,
    left: np.ndarray,
    counts: np.ndarray,
) -> np.ndarray:
    """根据每个位点的 left/counts，把该位点的所有 logit 展开成一维观测数组。"""
    total = int(counts.sum())
    if total == 0:
        return np.empty(0, dtype=np.float64)

    starts = np.repeat(left, counts)

    group_offsets = np.cumsum(counts, dtype=np.int64) - counts
    group_offsets = np.repeat(group_offsets, counts)

    within = np.arange(total, dtype=np.int64) - group_offsets
    indices = starts + within

    return bin_logit[indices]


# ---------------------------------------------------------------------------
# 指标
# ---------------------------------------------------------------------------
def sigmoid(x: np.ndarray) -> np.ndarray:
    """数值稳定的 sigmoid。"""
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)

    positive = x >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-x[positive]))

    exp_x = np.exp(x[~positive])
    out[~positive] = exp_x / (1.0 + exp_x)
    return out


def rankdata_average(values: np.ndarray) -> np.ndarray:
    """平均秩，处理并列值。等价于 scipy.stats.rankdata 默认行为。"""
    n = values.size

    sorter = np.argsort(values, kind="mergesort")
    sorted_values = values[sorter]

    observed = np.r_[True, sorted_values[1:] != sorted_values[:-1]]
    group_starts = np.flatnonzero(observed)
    group_ends = np.r_[group_starts[1:], n]

    ranks_sorted = 0.5 * (group_starts + group_ends + 1.0)

    dense_group = observed.cumsum()[np.argsort(sorter, kind="mergesort")]
    return ranks_sorted[dense_group - 1]


def binary_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """
    Mann-Whitney U 形式的 AUC：
        AUC = P(正样本分数 > 负样本分数)
    并列分数使用平均秩。
    """
    y = labels.astype(bool, copy=False)

    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)

    if n_pos == 0 or n_neg == 0:
        return float("nan")

    ranks = rankdata_average(scores.astype(np.float64, copy=False))
    u = float(ranks[y].sum()) - n_pos * (n_pos + 1) / 2.0

    return u / (n_pos * n_neg)


def binary_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> Dict[str, float]:
    """计算 sigmoid(logit) >= threshold 下的二分类指标。"""
    prob = sigmoid(scores)
    pred = prob >= threshold

    tp = int(np.sum(pred & (labels == 1)))
    tn = int(np.sum((~pred) & (labels == 0)))
    fp = int(np.sum(pred & (labels == 0)))
    fn = int(np.sum((~pred) & (labels == 1)))

    total = tp + tn + fp + fn

    def div(num: float, den: float) -> float:
        return float(num) / float(den) if den else float("nan")

    accuracy = div(tp + tn, total)
    precision = div(tp, tp + fp)
    recall = div(tp, tp + fn)

    if math.isnan(precision) or math.isnan(recall):
        f1 = float("nan")
    elif precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2.0 * precision * recall / (precision + recall)

    specificity = div(tn, tn + fp)
    auc = binary_auc(labels, scores)

    return {
        "n": total,
        "pos": int(np.sum(labels == 1)),
        "neg": int(np.sum(labels == 0)),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": auc,
        "specificity": specificity,
    }


# ---------------------------------------------------------------------------
# 公共位点数据
# ---------------------------------------------------------------------------
@dataclass
class EvalData:
    """
    所有公共位点及其在每个样本中的记录。

    site_labels:     长度 N 的共同位点标签
    site_min_counts: 长度 N，每个位点跨样本的最小记录数
    counts[name]:    长度 N，该样本每个位点的记录数
    offsets[name]:   长度 N+1，每个位点在 values 中的区间
    values[name]:    该样本所有观测的 logit，按位点顺序拼接
    """

    site_labels: np.ndarray
    site_min_counts: np.ndarray
    counts: Dict[str, np.ndarray]
    offsets: Dict[str, np.ndarray]
    values: Dict[str, np.ndarray]

    @property
    def n_sites(self) -> int:
        return int(self.site_labels.size)

    @property
    def capacity(self) -> int:
        """所有位点按 min(记录数) 可抽取的最大观测数。"""
        return int(self.site_min_counts.sum())

    @property
    def positive_capacity(self) -> int:
        mask = self.site_labels == 1
        return int(self.site_min_counts[mask].sum())

    @property
    def negative_capacity(self) -> int:
        mask = self.site_labels == 0
        return int(self.site_min_counts[mask].sum())


def build_eval_data(
    truth: Dict[str, TruthChrom],
    samples: Sequence[Sample],
    min_support: int,
    invert_logit: bool,
) -> Tuple[EvalData, Dict[str, int]]:
    counts_stats = {
        "answer_sites": int(sum(t.pos.size for t in truth.values())),
        "labelled_sites": 0,
        "coverage_sites": 0,
        "common_sites": 0,
        "chroms_used": 0,
        "chroms_missing_in_sample": 0,
    }

    label_parts: List[np.ndarray] = []
    count_parts: Dict[str, List[np.ndarray]] = {s.name: [] for s in samples}
    value_parts: Dict[str, List[np.ndarray]] = {s.name: [] for s in samples}

    for chrom, t in truth.items():
        labelled = (t.label == 1) | (t.label == 0)
        covered = labelled & ((t.support + t.reject) >= min_support)

        counts_stats["labelled_sites"] += int(labelled.sum())
        counts_stats["coverage_sites"] += int(covered.sum())

        if not covered.any():
            continue

        query_pos = t.pos[covered]

        # 交集按位点判断：该位点必须在所有样本中至少出现一次
        valid = np.ones(query_pos.shape, dtype=bool)
        ranges: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        bin_logits: Dict[str, np.ndarray] = {}
        missing = False

        for sample in samples:
            bin_path = sample.bin_for_chrom(chrom)
            if bin_path is None:
                missing = True
                break

            loaded = load_bin(bin_path)
            if loaded is None:
                missing = True
                break

            bin_pos, bin_logit = loaded
            left, n_copy, found = match_ranges(bin_pos, query_pos)

            valid &= found
            ranges[sample.name] = (left, n_copy)
            bin_logits[sample.name] = bin_logit

        if missing:
            # 只要一个样本缺少该染色体，该染色体上的位点就不参与评测
            counts_stats["chroms_missing_in_sample"] += 1
            continue

        if not valid.any():
            continue

        counts_stats["chroms_used"] += 1
        counts_stats["common_sites"] += int(valid.sum())

        site_labels = t.label[covered][valid]
        label_parts.append(site_labels)

        for sample in samples:
            left, n_copy = ranges[sample.name]

            left_valid = left[valid]
            counts_valid = n_copy[valid]

            scores = expand_matches(bin_logits[sample.name], left_valid, counts_valid)

            count_parts[sample.name].append(counts_valid)
            value_parts[sample.name].append(scores)

        del ranges, bin_logits

    if label_parts:
        site_labels = np.concatenate(label_parts).astype(np.int8, copy=False)
    else:
        site_labels = np.empty(0, dtype=np.int8)

    n_sites = int(site_labels.size)
    counts_stats["common_sites"] = n_sites

    sample_counts: Dict[str, np.ndarray] = {}
    sample_offsets: Dict[str, np.ndarray] = {}
    sample_values: Dict[str, np.ndarray] = {}

    for sample in samples:
        if count_parts[sample.name]:
            counts = np.concatenate(count_parts[sample.name]).astype(
                np.int64, copy=False
            )
        else:
            counts = np.empty(0, dtype=np.int64)

        if value_parts[sample.name]:
            values = np.concatenate(value_parts[sample.name]).astype(
                np.float64, copy=False
            )
        else:
            values = np.empty(0, dtype=np.float64)

        offsets = np.empty(n_sites + 1, dtype=np.int64)
        offsets[0] = 0
        if n_sites:
            np.cumsum(counts, out=offsets[1:])

        if int(offsets[-1]) != int(values.size):
            raise ValueError(
                f"样本 {sample.name} 的记录数与展开后的观测数不一致: "
                f"{offsets[-1]} != {values.size}"
            )
        if np.any(counts < 1):
            raise ValueError(f"样本 {sample.name} 存在 0 条记录的公共位点")

        if invert_logit:
            values = -values

        sample_counts[sample.name] = counts
        sample_offsets[sample.name] = offsets
        sample_values[sample.name] = values

    # 每个位点跨样本的最小记录数
    if samples and n_sites:
        min_counts = sample_counts[samples[0].name].copy()
        for sample in samples[1:]:
            np.minimum(
                min_counts,
                sample_counts[sample.name],
                out=min_counts,
            )
    else:
        min_counts = np.empty(0, dtype=np.int64)

    data = EvalData(
        site_labels=site_labels,
        site_min_counts=min_counts,
        counts=sample_counts,
        offsets=sample_offsets,
        values=sample_values,
    )
    return data, counts_stats


# ---------------------------------------------------------------------------
# 抽样与多轮评估
# ---------------------------------------------------------------------------
def gather_all_observations(
    data: EvalData,
    sample_name: str,
    site_idx: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """取出指定位点在一个样本中的全部记录。"""
    counts = data.counts[sample_name][site_idx]
    starts = data.offsets[sample_name][site_idx]

    total = int(counts.sum())
    if total == 0:
        return (
            np.empty(0, dtype=np.int8),
            np.empty(0, dtype=np.float64),
        )

    group_offsets = np.cumsum(counts, dtype=np.int64) - counts
    group_offsets = np.repeat(group_offsets, counts)

    within = np.arange(total, dtype=np.int64) - group_offsets
    record_idx = np.repeat(starts, counts) + within

    labels = np.repeat(data.site_labels[site_idx], counts)
    return labels, data.values[sample_name][record_idx]


def select_balanced_records(
    data: EvalData,
    sample_name: str,
    site_idx: np.ndarray,
    k_values: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    对每个选中位点，从该样本记录中随机选 k_i 条。

    如果该样本记录数正好等于 k_i，则全部保留；
    如果多于 k_i，则不放回随机抽 k_i 条。
    """
    total = int(k_values.sum())
    if total == 0:
        return np.empty(0, dtype=np.float64)

    counts = data.counts[sample_name]
    offsets = data.offsets[sample_name]
    values = data.values[sample_name]

    out = np.empty(total, dtype=np.float64)
    cursor = 0

    for i, k in zip(site_idx, k_values):
        i = int(i)
        k = int(k)
        c = int(counts[i])
        start = int(offsets[i])

        if k == c:
            out[cursor:cursor + k] = values[start:start + k]
        elif k == 1:
            j = int(rng.random() * c)
            out[cursor] = values[start + j]
        else:
            picked = rng.choice(c, size=k, replace=False)
            out[cursor:cursor + k] = values[start + picked]

        cursor += k

    return out


def choose_class_targets(
    total_obs: int,
    cap_pos: int,
    cap_neg: int,
    rng: np.random.Generator,
) -> Tuple[int, int]:
    """
    选择正负样本目标数，尽量 1:1。

    - 正负容量都足够时，尽量各取一半。
    - 某一类容量不足时，用尽该类，剩余从另一类补。
    """
    if total_obs > cap_pos + cap_neg:
        raise ValueError(
            f"目标观测数 {total_obs} 超过总容量 {cap_pos + cap_neg}"
        )

    target_pos = total_obs // 2
    if total_obs % 2 == 1 and rng.random() < 0.5:
        target_pos += 1

    # 可行范围
    low = max(0, total_obs - cap_neg)
    high = min(cap_pos, total_obs)
    target_pos = min(max(target_pos, low), high)
    target_neg = total_obs - target_pos

    return int(target_pos), int(target_neg)


def sample_class_sites(
    data: EvalData,
    target_obs: int,
    candidate_sites: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    在某一类（正或负）的候选位点内随机抽样。

    按 k_i = min(各样本记录数) 累加，最后一个位点只取差额。
    """
    if target_obs <= 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
        )

    if candidate_sites.size == 0:
        raise ValueError("候选位点为空，无法抽样")

    min_counts = data.site_min_counts[candidate_sites]
    capacity = int(min_counts.sum())

    if target_obs > capacity:
        raise ValueError(
            f"目标观测数 {target_obs} 超过该类容量 {capacity}"
        )

    perm = rng.permutation(candidate_sites.size)
    cumulative = np.cumsum(min_counts[perm], dtype=np.int64)

    stop = int(np.searchsorted(cumulative, target_obs, side="left"))
    selected_local = perm[:stop + 1]

    selected_sites = candidate_sites[selected_local].astype(
        np.int64, copy=False
    )
    k_values = min_counts[selected_local].astype(np.int64, copy=True)

    previous = int(cumulative[stop] - min_counts[selected_local[-1]])
    partial = int(target_obs - previous)

    if partial < 1 or partial > int(k_values[-1]):
        raise ValueError(
            f"最后一位点切分错误: partial={partial}, k={int(k_values[-1])}"
        )

    k_values[-1] = partial

    if int(k_values.sum()) != target_obs:
        raise ValueError(
            f"抽样后总观测数 {int(k_values.sum())} != {target_obs}"
        )

    return selected_sites, k_values


def run_rounds(
    data: EvalData,
    samples: Sequence[Sample],
    sample_observations: Optional[int],
    rounds: int,
    threshold: float,
    seed: int,
) -> List[Dict[str, object]]:
    n_sites = data.n_sites
    if n_sites == 0:
        return []

    round_rows: List[Dict[str, object]] = []

    if sample_observations is None:
        # 不抽样：全部公共位点，全部记录
        for round_idx in range(rounds):
            site_idx = np.arange(n_sites, dtype=np.int64)

            for sample in samples:
                labels, scores = gather_all_observations(
                    data=data,
                    sample_name=sample.name,
                    site_idx=site_idx,
                )
                metrics = binary_metrics(labels, scores, threshold)
                metrics["sample"] = sample.name
                metrics["round"] = round_idx + 1
                round_rows.append(metrics)

        return round_rows

    # 正负分层候选位点
    pos_candidates = np.flatnonzero(data.site_labels == 1).astype(np.int64)
    neg_candidates = np.flatnonzero(data.site_labels == 0).astype(np.int64)

    cap_pos = int(data.site_min_counts[pos_candidates].sum())
    cap_neg = int(data.site_min_counts[neg_candidates].sum())

    for round_idx in range(rounds):
        # 每轮独立随机
        rng_sites = np.random.default_rng((seed, round_idx, 0))

        target_pos, target_neg = choose_class_targets(
            total_obs=sample_observations,
            cap_pos=cap_pos,
            cap_neg=cap_neg,
            rng=rng_sites,
        )

        pos_sites, pos_k = sample_class_sites(
            data=data,
            target_obs=target_pos,
            candidate_sites=pos_candidates,
            rng=rng_sites,
        )
        neg_sites, neg_k = sample_class_sites(
            data=data,
            target_obs=target_neg,
            candidate_sites=neg_candidates,
            rng=rng_sites,
        )

        site_idx = np.concatenate([pos_sites, neg_sites])
        k_values = np.concatenate([pos_k, neg_k])

        if int(k_values.sum()) != sample_observations:
            raise ValueError(
                f"内部错误: 抽样总数 {int(k_values.sum())} "
                f"!= {sample_observations}"
            )

        obs_labels = np.repeat(data.site_labels[site_idx], k_values)

        # 检查正负数量
        n_pos = int(np.sum(obs_labels == 1))
        n_neg = int(np.sum(obs_labels == 0))
        if n_pos != target_pos or n_neg != target_neg:
            raise ValueError(
                f"内部错误: 正负抽样数量 {n_pos}/{n_neg} "
                f"!= 目标 {target_pos}/{target_neg}"
            )

        for sample_idx, sample in enumerate(samples):
            # 每个样本独立随机选择位点内记录
            rng_obs = np.random.default_rng((seed, round_idx, sample_idx + 1))

            scores = select_balanced_records(
                data=data,
                sample_name=sample.name,
                site_idx=site_idx,
                k_values=k_values,
                rng=rng_obs,
            )

            if scores.size != obs_labels.size:
                raise ValueError(
                    f"内部错误: scores.size={scores.size}, "
                    f"labels.size={obs_labels.size}"
                )

            metrics = binary_metrics(obs_labels, scores, threshold)
            metrics["sample"] = sample.name
            metrics["round"] = round_idx + 1
            round_rows.append(metrics)

    return round_rows


def _finite_mean_std(values: Sequence[float]) -> Tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]

    if finite.size == 0:
        return float("nan"), float("nan")

    mean = float(finite.mean())
    if finite.size > 1:
        std = float(finite.std(ddof=1))
    else:
        std = 0.0
    return mean, std


def aggregate_rounds(
    round_rows: Sequence[Dict[str, object]],
    samples: Sequence[Sample],
) -> List[Dict[str, object]]:
    results: List[Dict[str, object]] = []

    for sample in samples:
        rows = [r for r in round_rows if r["sample"] == sample.name]

        result: Dict[str, object] = {
            "sample": sample.name,
            "path": str(sample.path),
            "n_rounds": len(rows),
        }

        for key in ALL_KEYS:
            values = [float(r[key]) for r in rows]
            mean, std = _finite_mean_std(values)
            result[f"{key}_mean"] = mean
            result[f"{key}_std"] = std

        results.append(result)

    return results


def empty_results(samples: Sequence[Sample]) -> List[Dict[str, object]]:
    results: List[Dict[str, object]] = []

    for sample in samples:
        result: Dict[str, object] = {
            "sample": sample.name,
            "path": str(sample.path),
            "n_rounds": 0,
        }
        for key in ALL_KEYS:
            result[f"{key}_mean"] = float("nan")
            result[f"{key}_std"] = float("nan")
        results.append(result)

    return results


# ---------------------------------------------------------------------------
# 输出
# ---------------------------------------------------------------------------
def format_float(value: float, digits: int = 6) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "nan"
    return f"{value:.{digits}f}"


def format_pm(
    mean: float,
    std: float,
    digits: int = 4,
    commas: bool = False,
) -> str:
    if not math.isfinite(mean):
        return "nan"

    if commas:
        mean_s = f"{mean:,.{digits}f}"
        std_s = "nan" if not math.isfinite(std) else f"{std:,.{digits}f}"
    else:
        mean_s = f"{mean:.{digits}f}"
        std_s = "nan" if not math.isfinite(std) else f"{std:.{digits}f}"

    return f"{mean_s} ± {std_s}"


def print_summary(
    results: Sequence[Dict[str, object]],
    counts: Dict[str, int],
    data: EvalData,
    threshold: float,
    rounds: int,
    sample_observations: Optional[int],
) -> None:
    print()
    print("=" * 120)
    print("评测集合统计")
    print("-" * 120)
    print(f"答案 BED 位点总数（去重后）    : {counts['answer_sites']}")
    print(f"分数为 100/0 的位点            : {counts['labelled_sites']}")
    print(f"满足 support+reject 阈值       : {counts['coverage_sites']}")
    print(f"所有样本共同位点数             : {data.n_sites}")
    print(f"可平衡抽取总观测数             : {data.capacity}")
    print(f"正样本可平衡容量               : {data.positive_capacity}")
    print(f"负样本可平衡容量               : {data.negative_capacity}")
    print(f"每轮重复次数                   : {rounds}")
    print(f"参与计算的染色体数             : {counts['chroms_used']}")

    if sample_observations is None:
        print("抽样方式                       : 不抽样，使用全部公共位点和全部记录")
    else:
        print(f"每轮目标观测数                 : {sample_observations}")
        print(
            "抽样方式                       : 正负分层抽样，尽量 1:1；"
            "每个位点取各样本记录数的最小值，多出的样本随机抽"
        )

        half_low = sample_observations // 2
        half_high = sample_observations - half_low
        cap_pos = data.positive_capacity
        cap_neg = data.negative_capacity
        feasible = (
            (cap_pos >= half_low and cap_neg >= sample_observations - half_low)
            or (cap_pos >= half_high and cap_neg >= sample_observations - half_high)
        )
        if not feasible:
            print(
                "[提示] 某一类容量不足，无法严格接近 1:1，"
                "剩余部分会从另一类补足"
            )

    if counts["chroms_missing_in_sample"]:
        print(
            f"[提示] {counts['chroms_missing_in_sample']} 条染色体至少在一个样本中"
            f"缺少 bin 文件，相关位点未参与评测"
        )

    print("-" * 120)
    print("说明：每轮独立随机抽取；表中的数值为多轮 mean ± std")
    print("      std 为样本标准差（ddof=1）。")
    print("=" * 120)
    print(f"二分类阈值: sigmoid(logit) >= {threshold:g}")
    print()

    headers = [
        "Sample", "N", "Pos", "Neg",
        "Acc", "Precision", "Recall", "F1", "AUC", "Specificity",
    ]

    rows: List[List[str]] = []
    for r in results:
        rows.append([
            str(r["sample"]),
            format_pm(float(r["n_mean"]), float(r["n_std"]), 1, commas=True),
            format_pm(float(r["pos_mean"]), float(r["pos_std"]), 1, commas=True),
            format_pm(float(r["neg_mean"]), float(r["neg_std"]), 1, commas=True),
            format_pm(float(r["accuracy_mean"]), float(r["accuracy_std"])),
            format_pm(float(r["precision_mean"]), float(r["precision_std"])),
            format_pm(float(r["recall_mean"]), float(r["recall_std"])),
            format_pm(float(r["f1_mean"]), float(r["f1_std"])),
            format_pm(float(r["auc_mean"]), float(r["auc_std"])),
            format_pm(float(r["specificity_mean"]), float(r["specificity_std"])),
        ])

    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt(row: Sequence[str]) -> str:
        return "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row))

    print(fmt(headers))
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print(fmt(row))

    print()
    print("混淆矩阵（mean ± std）")
    cm_headers = ["Sample", "TP", "TN", "FP", "FN"]
    cm_rows: List[List[str]] = []

    for r in results:
        cm_rows.append([
            str(r["sample"]),
            format_pm(float(r["tp_mean"]), float(r["tp_std"]), 1, commas=True),
            format_pm(float(r["tn_mean"]), float(r["tn_std"]), 1, commas=True),
            format_pm(float(r["fp_mean"]), float(r["fp_std"]), 1, commas=True),
            format_pm(float(r["fn_mean"]), float(r["fn_std"]), 1, commas=True),
        ])

    cm_widths = [len(h) for h in cm_headers]
    for row in cm_rows:
        for i, cell in enumerate(row):
            cm_widths[i] = max(cm_widths[i], len(cell))

    def fmt_cm(row: Sequence[str]) -> str:
        return "  ".join(cell.ljust(cm_widths[i]) for i, cell in enumerate(row))

    print(fmt_cm(cm_headers))
    print("  ".join("-" * w for w in cm_widths))
    for row in cm_rows:
        print(fmt_cm(row))


def _ensure_parent(path: Path) -> None:
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)


def write_summary_csv(
    path: str,
    results: Sequence[Dict[str, object]],
    threshold: float,
    rounds: int,
    sample_observations: Optional[int],
    n_common: int,
    capacity: int,
    capacity_pos: int,
    capacity_neg: int,
) -> None:
    out = Path(path)
    _ensure_parent(out)

    fields = [
        "sample", "n_rounds", "n_common", "capacity",
        "capacity_pos", "capacity_neg",
    ]
    for key in ALL_KEYS:
        fields.extend([f"{key}_mean", f"{key}_std"])
    fields.extend(["threshold", "sample_observations", "path"])

    with open(out, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()

        for r in results:
            row: Dict[str, object] = {
                "sample": r["sample"],
                "n_rounds": r["n_rounds"],
                "n_common": n_common,
                "capacity": capacity,
                "capacity_pos": capacity_pos,
                "capacity_neg": capacity_neg,
                "threshold": f"{threshold:g}",
                "sample_observations": (
                    "" if sample_observations is None else sample_observations
                ),
                "path": r["path"],
            }
            for key in ALL_KEYS:
                row[f"{key}_mean"] = r[f"{key}_mean"]
                row[f"{key}_std"] = r[f"{key}_std"]
            writer.writerow(row)


def write_rounds_csv(
    path: str,
    round_rows: Sequence[Dict[str, object]],
) -> None:
    if not round_rows:
        return

    out = Path(path)
    _ensure_parent(out)

    fields = ["round", "sample"] + list(ALL_KEYS)

    with open(out, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()

        for r in round_rows:
            row = {"round": r["round"], "sample": r["sample"]}
            for key in ALL_KEYS:
                row[key] = r[key]
            writer.writerow(row)


def rounds_csv_path(path: str) -> str:
    p = Path(path)
    return str(p.with_name(f"{p.stem}.rounds{p.suffix}"))


# ---------------------------------------------------------------------------
# 命令行
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="基于 bam2modbam.py 的 .bin 位点文件计算二分类指标",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
示例：
  # 全部公共位点，全部记录，单轮
  python evaluate_sites.py -a truth.bed -c 10 \\
      /data/exp1/modelA:exp1 /data/exp2/modelB:exp2

  # 每轮独立随机抽 X 条观测，正负尽量 1:1，每个样本 N=X
  python evaluate_sites.py -a truth.bed -c 10 \\
      --sample-observations 100000 --rounds 5 \\
      /data/exp1/modelA:exp1 /data/exp2/modelB:exp2

抽样细节：
  正负样本分别独立抽样，目标各约 X/2。
  每个位点 k_i = min(各样本在该位点的记录数)。
  某样本记录数多于 k_i 时，随机抽 k_i 条。
  最后一个位点只取差额，保证每个样本最终 N=X。

PATH 可以是包含 <chrom>.bin 的目录，也可以是单个 <chrom>.bin 文件。
""",
    )

    parser.add_argument(
        "-a", "--answer",
        required=True,
        help="答案 BED 文件，可 gzip 压缩",
    )
    parser.add_argument(
        "-c", "--min-support",
        required=True,
        type=int,
        help="过滤条件：答案中的 support + reject >= 该值",
    )
    parser.add_argument(
        "-s", "--sample",
        action="append",
        default=[],
        metavar="PATH:NAME",
        help="实验样本，可重复",
    )
    parser.add_argument(
        "samples",
        nargs="*",
        metavar="PATH:NAME",
        help="实验样本位置参数，格式 PATH:NAME",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="二分类阈值，作用于 sigmoid(logit)，默认 0.5",
    )
    parser.add_argument(
        "--invert-logit",
        action="store_true",
        help="反转 logit 方向（正样本对应更小 logit 时使用）",
    )
    parser.add_argument(
        "--sample-observations",
        "--sample-obs",
        "--n-obs",
        dest="sample_observations",
        type=int,
        default=None,
        metavar="X",
        help=(
            "每轮目标观测数。每个样本最终都恰好贡献 X 条观测，"
            "且正负样本尽量各占一半。"
            "不指定则使用全部公共位点和全部记录。"
        ),
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=1,
        help="独立重复评估轮次，默认 1",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1234,
        help="随机种子",
    )
    parser.add_argument(
        "--output-csv",
        default=None,
        help="将汇总 mean/std 写入 CSV；同时会写一份逐轮 CSV",
    )

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not (0.0 < args.threshold < 1.0):
        parser.error("--threshold 必须位于 (0, 1) 开区间内")
    if args.min_support < 0:
        parser.error("--min-support 不能为负数")
    if args.rounds < 1:
        parser.error("--rounds 必须 >= 1")
    if args.sample_observations is not None and args.sample_observations < 1:
        parser.error("--sample-observations 必须 >= 1")
    if args.seed < 0:
        parser.error("--seed 不能为负数")

    specs = list(args.sample) + list(args.samples)
    if not specs:
        parser.error("至少需要一个实验样本，格式为 PATH:NAME")

    try:
        samples = [parse_sample_spec(spec) for spec in specs]
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))

    if len({s.name for s in samples}) != len(samples):
        parser.error("样本名必须唯一，请检查 PATH:NAME 中的 NAME")

    print(f"读取答案 BED: {args.answer}", file=sys.stderr)

    try:
        truth, bed_stats = load_truth_bed(args.answer)
    except Exception as exc:
        print(f"读取答案失败: {exc}", file=sys.stderr)
        return 1

    if not truth:
        print("答案 BED 中没有可用位点", file=sys.stderr)
        return 1

    print(
        f"答案载入完成: {len(truth)} 条染色体, "
        f"{bed_stats['lines']} 行有效记录"
        + (f", {bed_stats['malformed']} 行跳过" if bed_stats["malformed"] else ""),
        file=sys.stderr,
    )

    for sample in samples:
        print(f"  样本 {sample.name}: {sample.path}", file=sys.stderr)

    try:
        data, counts = build_eval_data(
            truth=truth,
            samples=samples,
            min_support=args.min_support,
            invert_logit=args.invert_logit,
        )
    except Exception as exc:
        print(f"构建评测数据失败: {exc}", file=sys.stderr)
        return 1

    if data.n_sites == 0:
        results = empty_results(samples)
        print_summary(
            results=results,
            counts=counts,
            data=data,
            threshold=args.threshold,
            rounds=args.rounds,
            sample_observations=args.sample_observations,
        )
        print(
            "\n[错误] 没有可评测位点。请检查：\n"
            "  1. 答案与样本的染色体名称是否一致；\n"
            "  2. PATH 目录下是否存在 <chrom>.bin；\n"
            "  3. 坐标是否确实都是 BED 的 start；\n"
            "  4. --min-support 是否过高。",
            file=sys.stderr,
        )
        return 2

    if args.sample_observations is not None:
        if args.sample_observations > data.capacity:
            print(
                f"[错误] --sample-observations={args.sample_observations} "
                f"超过可平衡抽取总容量 {data.capacity}。\n"
                f"总容量 = 所有公共位点的 min(各样本记录数) 之和。\n"
                f"请降低 X，或检查各样本 bin 的覆盖是否有明显差异。",
                file=sys.stderr,
            )
            return 2

        half_low = args.sample_observations // 2
        half_high = args.sample_observations - half_low
        cap_pos = data.positive_capacity
        cap_neg = data.negative_capacity
        feasible = (
            (cap_pos >= half_low and cap_neg >= args.sample_observations - half_low)
            or (cap_pos >= half_high and cap_neg >= args.sample_observations - half_high)
        )
        if not feasible:
            print(
                "[提示] 某一类可平衡容量不足，无法严格接近 1:1；"
                "会用尽该类容量，剩余从另一类补足。",
                file=sys.stderr,
            )

    if (
        args.rounds > 1
        and args.sample_observations is None
    ):
        print(
            "[提示] 未设置 --sample-observations，每轮都会使用全部数据，"
            "各轮结果相同，std 将为 0",
            file=sys.stderr,
        )

    round_rows = run_rounds(
        data=data,
        samples=samples,
        sample_observations=args.sample_observations,
        rounds=args.rounds,
        threshold=args.threshold,
        seed=args.seed,
    )

    results = aggregate_rounds(round_rows, samples)

    print_summary(
        results=results,
        counts=counts,
        data=data,
        threshold=args.threshold,
        rounds=args.rounds,
        sample_observations=args.sample_observations,
    )

    if args.output_csv:
        write_summary_csv(
            path=args.output_csv,
            results=results,
            threshold=args.threshold,
            rounds=args.rounds,
            sample_observations=args.sample_observations,
            n_common=data.n_sites,
            capacity=data.capacity,
            capacity_pos=data.positive_capacity,
            capacity_neg=data.negative_capacity,
        )
        print(f"\n汇总 mean/std 已写入: {args.output_csv}")

        per_round_path = rounds_csv_path(args.output_csv)
        write_rounds_csv(per_round_path, round_rows)
        print(f"逐轮指标已写入: {per_round_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())