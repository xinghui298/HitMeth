#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
evaluate_regression.py

评测多个样本的回归指标：
    Pearson r
    Spearman rho
    R2
    RMSE
    MAE

答案 BED 格式（至少 6 列）：
    chrom  start  end  score  support  reject

    score 直接使用，不做 0/100 过滤。
    覆盖度 = support + reject。

样本支持三种格式，自动识别：

1. HitMeth / 5 列：
       chrom  start  end  score  coverage
       score 按 0-1 处理。

2. CCSMETH aggregate / 11 列：
       chrom start end . coverage strand start end . coverage score
       使用第 5 列 coverage，第 11 列 score。
       score 按 0-100 处理。

3. Jasmine combined / 9 列：
       chrom begin end mod_score type cov est_mod_count est_unmod_count
       discretized_mod_score
       使用第 4 列 mod_score，第 6 列 cov。
       score 按 0-100 处理。

位点逻辑：
    1. 样本位点 coverage >= --sample-cov。
    2. 答案位点 coverage = support + reject >= --answer-cov。
    3. 所有样本和答案取 (chrom, pos) 交集。
    4. 交集位点每轮随机抽 X 个，所有样本共享同一批位点。
    5. 每轮独立随机，重复 --rounds 轮，输出 mean ± std。

分数单位：
    默认 --score-unit fraction，统一到 0-1 计算。
    --score-unit percent 时统一到 0-100，RMSE/MAE 单位为百分点。

依赖：
    pip install numpy

示例：
    python evaluate_regression.py \
        -a truth.bed \
        --answer-cov 5 \
        --sample-cov 5 \
        -s result/HitMeth/5x.bed:HitMeth \
        -s result/CCSMETH/5x.bed:CCSMETH \
        -s result/Jasmine/5x.bed:Jasmine \
        --sample-sites 100000 \
        --rounds 10 \
        --output-csv regression.csv
"""

from __future__ import annotations

import argparse
import csv
import gzip
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------
@dataclass
class SiteChrom:
    """单个染色体的位点，pos 已去重并排序。"""

    pos: np.ndarray    # int64
    score: np.ndarray  # float64


@dataclass(frozen=True)
class Sample:
    path: Path
    name: str


# ---------------------------------------------------------------------------
# 文件读取
# ---------------------------------------------------------------------------
def _open_text(path: str):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def parse_sample_spec(spec: str) -> Sample:
    """
    解析 PATH:NAME。
    使用 rsplit(':', 1)，兼容 Windows 的 C:\\data\\sample.bed:name。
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


def detect_sample_format(fields: Sequence[str]) -> str:
    """
    根据第一行数据判断样本格式。

    CCSMETH 至少 11 列，且第 6 列是 strand。
    Jasmine 至少 9 列。
    HitMeth 5 列。
    """
    n = len(fields)

    if n >= 10 and len(fields) > 5 and fields[5] in ("+", "-", ".", "*"):
        return "ccsmeth"

    if n >= 9:
        return "jasmine"

    if n >= 5:
        return "tag"

    raise ValueError(f"无法识别样本格式，列数={n}")


def _finalize_site_dict(
    raw: Dict[str, Tuple[List[int], List[float]]],
    score_unit: str,
) -> Tuple[Dict[str, SiteChrom], Dict[str, int]]:
    """
    把 {chrom: (pos_list, score_list)} 转成排序去重后的 SiteChrom。
    """
    result: Dict[str, SiteChrom] = {}
    stats = {
        "chroms": 0,
        "sites": 0,
        "duplicates": 0,
    }

    for chrom, (pos_list, score_list) in raw.items():
        if not pos_list:
            continue

        pos = np.asarray(pos_list, dtype=np.int64)
        score = np.asarray(score_list, dtype=np.float64)

        order = np.argsort(pos, kind="stable")
        pos = pos[order]
        score = score[order]

        uniq_pos, first_idx = np.unique(pos, return_index=True)
        dup = int(pos.size - uniq_pos.size)
        if dup:
            stats["duplicates"] += dup

        score = score[first_idx]

        if score_unit == "percent":
            score = score * 100.0

        result[chrom] = SiteChrom(
            pos=uniq_pos.astype(np.int64, copy=False),
            score=score.astype(np.float64, copy=False),
        )
        stats["chroms"] += 1
        stats["sites"] += int(uniq_pos.size)

    return result, stats


def load_sample_file(
    path: Path,
    fmt: str,
    sample_cov: float,
    score_unit: str,
) -> Tuple[Dict[str, SiteChrom], Dict[str, object]]:
    """
    读取一个样本文件。

    fmt: auto / tag / ccsmeth / jasmine
    """
    raw: Dict[str, Tuple[List[int], List[float]]] = {}
    stats: Dict[str, object] = {
        "format": fmt,
        "lines": 0,
        "kept": 0,
        "bad": 0,
        "chroms": 0,
        "sites": 0,
        "duplicates": 0,
    }

    current_fmt: Optional[str] = None if fmt == "auto" else fmt

    with _open_text(str(path)) as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.lstrip("\ufeff").strip()
            if not line:
                continue
            if line.startswith("#") or line.startswith("track") or line.startswith("browser"):
                continue

            fields = line.split()

            if current_fmt is None:
                try:
                    current_fmt = detect_sample_format(fields)
                except Exception as exc:
                    raise ValueError(
                        f"{path} 第 {line_no} 行无法识别格式: {exc}"
                    ) from exc
                stats["format"] = current_fmt

            stats["lines"] += 1

            try:
                if current_fmt == "tag":
                    if len(fields) < 5:
                        raise ValueError("HitMeth 列数不足 5")
                    chrom = fields[0]
                    pos = int(fields[1])
                    score_raw = float(fields[3])
                    cov = float(fields[4])
                    score = score_raw  # 0-1

                elif current_fmt == "ccsmeth":
                    if len(fields) < 11:
                        raise ValueError("CCSMETH 列数不足 11")
                    chrom = fields[0]
                    pos = int(fields[1])
                    cov = float(fields[4])
                    score_raw = float(fields[10])
                    score = score_raw / 100.0  # 0-100 -> 0-1

                elif current_fmt == "jasmine":
                    if len(fields) < 9:
                        raise ValueError("Jasmine 列数不足 9")
                    chrom = fields[0]
                    pos = int(fields[1])
                    score_raw = float(fields[3])
                    cov = float(fields[5])
                    score = score_raw / 100.0  # 0-100 -> 0-1

                else:
                    raise ValueError(f"未知格式: {current_fmt}")

            except (ValueError, IndexError) as exc:
                stats["bad"] += 1
                if stats["bad"] <= 5:
                    print(
                        f"[警告] {path} 第 {line_no} 行解析失败，已跳过: {line!r} ({exc})",
                        file=sys.stderr,
                    )
                continue

            if (
                pos < 0
                or not math.isfinite(score)
                or not math.isfinite(cov)
            ):
                stats["bad"] += 1
                continue

            if cov < sample_cov:
                continue

            if chrom not in raw:
                raw[chrom] = ([], [])
            raw[chrom][0].append(pos)
            raw[chrom][1].append(score)
            stats["kept"] += 1

    result, final_stats = _finalize_site_dict(raw, score_unit)
    stats.update(final_stats)
    return result, stats


def load_answer_file(
    path: str,
    answer_cov: float,
    score_unit: str,
) -> Tuple[Dict[str, SiteChrom], Dict[str, object]]:
    """
    读取答案 BED。

    格式：
        chrom start end score support reject

    score 按 0-100 处理。
    coverage = support + reject。
    """
    raw: Dict[str, Tuple[List[int], List[float]]] = {}
    stats: Dict[str, object] = {
        "lines": 0,
        "kept": 0,
        "bad": 0,
        "chroms": 0,
        "sites": 0,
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
                stats["bad"] += 1
                if stats["bad"] <= 5:
                    print(
                        f"[警告] 答案第 {line_no} 行列数不足 6，已跳过: {line!r}",
                        file=sys.stderr,
                    )
                continue

            stats["lines"] += 1

            try:
                chrom = fields[0]
                pos = int(fields[1])
                score = float(fields[3]) / 100.0  # 0-100 -> 0-1
                support = float(fields[4])
                reject = float(fields[5])
            except (ValueError, IndexError) as exc:
                stats["bad"] += 1
                if stats["bad"] <= 5:
                    print(
                        f"[警告] 答案第 {line_no} 行解析失败，已跳过: {line!r} ({exc})",
                        file=sys.stderr,
                    )
                continue

            cov = support + reject

            if (
                pos < 0
                or not math.isfinite(score)
                or not math.isfinite(cov)
            ):
                stats["bad"] += 1
                continue

            if cov < answer_cov:
                continue

            if chrom not in raw:
                raw[chrom] = ([], [])
            raw[chrom][0].append(pos)
            raw[chrom][1].append(score)
            stats["kept"] += 1

    result, final_stats = _finalize_site_dict(raw, score_unit)
    stats.update(final_stats)
    return result, stats


# ---------------------------------------------------------------------------
# 公共位点交集
# ---------------------------------------------------------------------------
def build_common_sites(
    answer: Dict[str, SiteChrom],
    samples: Sequence[Sample],
    sample_data: Sequence[Dict[str, SiteChrom]],
) -> Tuple[np.ndarray, Dict[str, np.ndarray], Dict[str, int]]:
    """
    构建所有样本和答案的共同位点。

    返回：
        y_true:        答案分数
        pred_scores:   {sample_name: 预测分数}
        stats:         交集统计
    """
    true_parts: List[np.ndarray] = []
    pred_parts: Dict[str, List[np.ndarray]] = {s.name: [] for s in samples}

    stats = {
        "common_sites": 0,
        "chroms_used": 0,
        "chroms_missing": 0,
    }

    for chrom, ans in answer.items():
        missing = False
        for sdata in sample_data:
            if chrom not in sdata:
                missing = True
                break

        if missing:
            stats["chroms_missing"] += 1
            continue

        common = ans.pos
        for sdata in sample_data:
            common = np.intersect1d(
                common,
                sdata[chrom].pos,
                assume_unique=True,
            )
            if common.size == 0:
                break

        if common.size == 0:
            continue

        ans_idx = np.searchsorted(ans.pos, common)
        ans_score = ans.score[ans_idx]

        sample_scores: List[np.ndarray] = []
        valid = True

        for s in samples:
            sdata = sample_data[samples.index(s)] if False else None

        # 重新按 sample_data 取，避免上面残留
        for idx, sample in enumerate(samples):
            sdata = sample_data[idx][chrom]
            s_idx = np.searchsorted(sdata.pos, common)
            if not np.array_equal(sdata.pos[s_idx], common):
                valid = False
                break
            sample_scores.append(sdata.score[s_idx])

        if not valid:
            continue

        ans_i = np.searchsorted(ans.pos, common)
        if not np.array_equal(ans.pos[ans_i], common):
            continue

        true_parts.append(ans.score[ans_i])
        for idx, sample in enumerate(samples):
            pred_parts[sample.name].append(sample_scores[idx])

        stats["common_sites"] += int(common.size)
        stats["chroms_used"] += 1

    if true_parts:
        y_true = np.concatenate(true_parts).astype(np.float64, copy=False)
    else:
        y_true = np.empty(0, dtype=np.float64)

    pred_scores: Dict[str, np.ndarray] = {}
    for sample in samples:
        if pred_parts[sample.name]:
            pred_scores[sample.name] = np.concatenate(
                pred_parts[sample.name]
            ).astype(np.float64, copy=False)
        else:
            pred_scores[sample.name] = np.empty(0, dtype=np.float64)

    return y_true, pred_scores, stats


# ---------------------------------------------------------------------------
# 回归指标
# ---------------------------------------------------------------------------
def rankdata_average(values: np.ndarray) -> np.ndarray:
    """平均秩，处理并列值。"""
    n = values.size

    sorter = np.argsort(values, kind="mergesort")
    sorted_values = values[sorter]

    observed = np.r_[True, sorted_values[1:] != sorted_values[:-1]]
    group_starts = np.flatnonzero(observed)
    group_ends = np.r_[group_starts[1:], n]

    ranks_sorted = 0.5 * (group_starts + group_ends + 1.0)

    dense_group = observed.cumsum()[np.argsort(sorter, kind="mergesort")]
    return ranks_sorted[dense_group - 1]


def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2:
        return float("nan")
    if np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def spearman_r(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2:
        return float("nan")
    rx = rankdata_average(x)
    ry = rankdata_average(y)
    return pearson_r(rx, ry)


def regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """计算 Pearson、Spearman、R2、RMSE、MAE。"""
    n = int(y_true.size)

    if n < 2:
        return {
            "n": n,
            "pearson": float("nan"),
            "spearman": float("nan"),
            "r2": float("nan"),
            "rmse": float("nan"),
            "mae": float("nan"),
        }

    diff = y_pred - y_true
    rmse = float(np.sqrt(np.mean(diff * diff)))
    mae = float(np.mean(np.abs(diff)))

    ss_res = float(np.sum(diff * diff))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    if ss_tot == 0:
        r2 = float("nan")
    else:
        r2 = 1.0 - ss_res / ss_tot

    return {
        "n": n,
        "pearson": pearson_r(y_true, y_pred),
        "spearman": spearman_r(y_true, y_pred),
        "r2": float(r2),
        "rmse": rmse,
        "mae": mae,
    }


# ---------------------------------------------------------------------------
# 多轮抽样
# ---------------------------------------------------------------------------
def run_rounds(
    y_true: np.ndarray,
    pred_scores: Dict[str, np.ndarray],
    samples: Sequence[Sample],
    sample_sites: Optional[int],
    rounds: int,
    seed: int,
) -> List[Dict[str, object]]:
    n_sites = int(y_true.size)
    if n_sites == 0:
        return []

    if sample_sites is None:
        sample_sites = n_sites

    round_rows: List[Dict[str, object]] = []

    for round_idx in range(rounds):
        rng = np.random.default_rng((seed, round_idx))

        if sample_sites >= n_sites:
            site_idx = np.arange(n_sites, dtype=np.int64)
        else:
            site_idx = rng.choice(
                n_sites,
                size=sample_sites,
                replace=False,
            ).astype(np.int64, copy=False)
            site_idx.sort()

        true_sub = y_true[site_idx]

        for sample in samples:
            pred_sub = pred_scores[sample.name][site_idx]
            metrics = regression_metrics(true_sub, pred_sub)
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
    std = float(finite.std(ddof=1)) if finite.size > 1 else 0.0
    return mean, std


def aggregate_rounds(
    round_rows: Sequence[Dict[str, object]],
    samples: Sequence[Sample],
) -> List[Dict[str, object]]:
    keys = ("n", "pearson", "spearman", "r2", "rmse", "mae")
    results: List[Dict[str, object]] = []

    for sample in samples:
        rows = [r for r in round_rows if r["sample"] == sample.name]

        result: Dict[str, object] = {
            "sample": sample.name,
            "path": str(sample.path),
            "n_rounds": len(rows),
        }

        for key in keys:
            values = [float(r[key]) for r in rows]
            mean, std = _finite_mean_std(values)
            result[f"{key}_mean"] = mean
            result[f"{key}_std"] = std

        results.append(result)

    return results


# ---------------------------------------------------------------------------
# 输出
# ---------------------------------------------------------------------------
def format_pm(mean: float, std: float, digits: int = 4, commas: bool = False) -> str:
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
    answer_stats: Dict[str, object],
    sample_stats: Sequence[Dict[str, object]],
    common_stats: Dict[str, int],
    sample_sites: Optional[int],
    rounds: int,
    score_unit: str,
    answer_cov: float,
    sample_cov: float,
) -> None:
    n_common = common_stats["common_sites"]

    print()
    print("=" * 120)
    print("回归评测")
    print("-" * 120)
    print(f"答案位点（覆盖度过滤后）       : {answer_stats['sites']}")
    print(f"答案覆盖度阈值                 : {answer_cov:g}")
    print(f"样本覆盖度阈值                 : {sample_cov:g}")
    print(f"所有样本与答案共同位点数       : {n_common}")
    print(f"参与计算的染色体数             : {common_stats['chroms_used']}")
    print(f"每轮重复次数                   : {rounds}")
    print(f"分数单位                       : {score_unit}")

    if sample_sites is None:
        print("每轮抽样位点数                 : 全部共同位点")
    else:
        print(f"每轮抽样位点数                 : {sample_sites}")

    if common_stats["chroms_missing"]:
        print(
            f"[提示] {common_stats['chroms_missing']} 条染色体至少在一个样本或答案中缺失，"
            "相关位点未参与评测"
        )

    print("-" * 120)
    print("样本明细:")
    for s in sample_stats:
        print(
            f"  {s['name']}: format={s['format']}, "
            f"kept={s['kept']}, sites={s['sites']}, "
            f"duplicates={s['duplicates']}, path={s['path']}"
        )

    print("=" * 120)
    print("表中数值为多轮 mean ± std（样本标准差，ddof=1）")
    print()

    headers = ["Sample", "N", "Pearson", "Spearman", "R2", "RMSE", "MAE"]
    rows: List[List[str]] = []

    for r in results:
        rows.append([
            str(r["sample"]),
            format_pm(float(r["n_mean"]), float(r["n_std"]), 1, commas=True),
            format_pm(float(r["pearson_mean"]), float(r["pearson_std"])),
            format_pm(float(r["spearman_mean"]), float(r["spearman_std"])),
            format_pm(float(r["r2_mean"]), float(r["r2_std"])),
            format_pm(float(r["rmse_mean"]), float(r["rmse_std"]), 6),
            format_pm(float(r["mae_mean"]), float(r["mae_std"]), 6),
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


def _ensure_parent(path: Path) -> None:
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)


def write_summary_csv(
    path: str,
    results: Sequence[Dict[str, object]],
    n_common: int,
    sample_sites: Optional[int],
    rounds: int,
    score_unit: str,
    answer_cov: float,
    sample_cov: float,
) -> None:
    out = Path(path)
    _ensure_parent(out)

    keys = ("n", "pearson", "spearman", "r2", "rmse", "mae")
    fields = ["sample", "n_rounds", "n_common", "sample_sites", "rounds",
              "score_unit", "answer_cov", "sample_cov"]
    for key in keys:
        fields.extend([f"{key}_mean", f"{key}_std"])
    fields.append("path")

    with open(out, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()

        for r in results:
            row: Dict[str, object] = {
                "sample": r["sample"],
                "n_rounds": r["n_rounds"],
                "n_common": n_common,
                "sample_sites": "" if sample_sites is None else sample_sites,
                "rounds": rounds,
                "score_unit": score_unit,
                "answer_cov": answer_cov,
                "sample_cov": sample_cov,
                "path": r["path"],
            }
            for key in keys:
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

    fields = ["round", "sample", "n", "pearson", "spearman", "r2", "rmse", "mae"]

    with open(out, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()

        for r in round_rows:
            writer.writerow({
                "round": r["round"],
                "sample": r["sample"],
                "n": r["n"],
                "pearson": r["pearson"],
                "spearman": r["spearman"],
                "r2": r["r2"],
                "rmse": r["rmse"],
                "mae": r["mae"],
            })


def rounds_csv_path(path: str) -> str:
    p = Path(path)
    return str(p.with_name(f"{p.stem}.rounds{p.suffix}"))


# ---------------------------------------------------------------------------
# 命令行
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="评测多个样本的回归指标：Pearson / Spearman / R2 / RMSE / MAE",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
示例：
  python evaluate_regression.py \
      -a truth.bed \
      --answer-cov 5 \
      --sample-cov 5 \
      -s result/HitMeth/5x.bed:HitMeth \
      -s result/CCSMETH/5x.bed:CCSMETH \
      -s result/Jasmine/5x.bed:Jasmine \
      --sample-sites 100000 \
      --rounds 10 \
      --output-csv regression.csv

样本格式：
  HitMeth       chrom start end score coverage                  score=0-1
  CCSMETH   chrom start end . coverage strand ... score     使用第5列cov、第11列score
  Jasmine   chrom begin end mod_score type cov ...         使用第4列score、第6列cov

答案：
  chrom start end score support reject
  coverage = support + reject
  score 按 0-100 处理，所有分数都保留。
""",
    )

    parser.add_argument(
        "-a", "--answer",
        required=True,
        help="答案 BED 文件，可 gzip 压缩",
    )
    parser.add_argument(
        "--answer-cov",
        required=True,
        type=float,
        help="答案覆盖度阈值：support + reject >= 该值",
    )
    parser.add_argument(
        "--sample-cov",
        required=True,
        type=float,
        help="样本覆盖度阈值",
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
        "--format",
        "--sample-format",
        dest="format",
        choices=("auto", "tag", "ccsmeth", "jasmine"),
        default="auto",
        help="样本格式；auto 时每个文件自动识别",
    )
    parser.add_argument(
        "--sample-sites",
        "--sample-observations",
        dest="sample_sites",
        type=int,
        default=None,
        metavar="X",
        help=(
            "每轮从共同位点中不放回随机抽取 X 个位点。"
            "不指定则使用全部共同位点。"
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
        "--score-unit",
        choices=("fraction", "percent"),
        default="fraction",
        help=(
            "输出分数单位：fraction=0-1（默认），percent=0-100。"
            "RMSE/MAE 会随该单位变化。"
        ),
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

    if args.answer_cov < 0:
        parser.error("--answer-cov 不能为负数")
    if args.sample_cov < 0:
        parser.error("--sample-cov 不能为负数")
    if args.rounds < 1:
        parser.error("--rounds 必须 >= 1")
    if args.sample_sites is not None and args.sample_sites < 2:
        parser.error("--sample-sites 必须 >= 2")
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

    if not os.path.isfile(args.answer):
        print(f"答案 BED 不存在: {args.answer}", file=sys.stderr)
        return 1

    print(f"读取答案 BED: {args.answer}", file=sys.stderr)

    try:
        answer, answer_stats = load_answer_file(
            path=args.answer,
            answer_cov=args.answer_cov,
            score_unit=args.score_unit,
        )
    except Exception as exc:
        print(f"读取答案失败: {exc}", file=sys.stderr)
        return 1

    if not answer:
        print("答案 BED 中没有可用位点", file=sys.stderr)
        return 1

    sample_data: List[Dict[str, SiteChrom]] = []
    sample_stats: List[Dict[str, object]] = []

    for sample in samples:
        print(f"读取样本 {sample.name}: {sample.path}", file=sys.stderr)

        try:
            sdata, sstats = load_sample_file(
                path=sample.path,
                fmt=args.format,
                sample_cov=args.sample_cov,
                score_unit=args.score_unit,
            )
        except Exception as exc:
            print(f"读取样本 {sample.name} 失败: {exc}", file=sys.stderr)
            return 1

        if not sdata:
            print(f"样本 {sample.name} 没有可用位点", file=sys.stderr)
            return 1

        sstats["name"] = sample.name
        sstats["path"] = str(sample.path)
        sample_data.append(sdata)
        sample_stats.append(sstats)

        print(
            f"  format={sstats['format']}, sites={sstats['sites']:,}, "
            f"kept={sstats['kept']:,}",
            file=sys.stderr,
        )

    y_true, pred_scores, common_stats = build_common_sites(
        answer=answer,
        samples=samples,
        sample_data=sample_data,
    )

    n_common = int(y_true.size)

    if n_common < 2:
        print(
            f"\n[错误] 共同位点只有 {n_common} 个，无法计算回归指标。\n"
            "请检查染色体命名、坐标、覆盖度阈值以及样本格式。",
            file=sys.stderr,
        )
        return 2

    if args.sample_sites is not None and args.sample_sites > n_common:
        print(
            f"[错误] --sample-sites={args.sample_sites} "
            f"超过共同位点数 {n_common}",
            file=sys.stderr,
        )
        return 2

    if (
        args.rounds > 1
        and (args.sample_sites is None or args.sample_sites >= n_common)
    ):
        print(
            "[提示] 每轮使用全部共同位点，没有随机抽样，"
            "各轮结果会完全相同，std 将为 0",
            file=sys.stderr,
        )

    round_rows = run_rounds(
        y_true=y_true,
        pred_scores=pred_scores,
        samples=samples,
        sample_sites=args.sample_sites,
        rounds=args.rounds,
        seed=args.seed,
    )

    results = aggregate_rounds(round_rows, samples)

    print_summary(
        results=results,
        answer_stats=answer_stats,
        sample_stats=sample_stats,
        common_stats=common_stats,
        sample_sites=args.sample_sites,
        rounds=args.rounds,
        score_unit=args.score_unit,
        answer_cov=args.answer_cov,
        sample_cov=args.sample_cov,
    )

    if args.output_csv:
        write_summary_csv(
            path=args.output_csv,
            results=results,
            n_common=n_common,
            sample_sites=args.sample_sites,
            rounds=args.rounds,
            score_unit=args.score_unit,
            answer_cov=args.answer_cov,
            sample_cov=args.sample_cov,
        )
        print(f"\n汇总 mean/std 已写入: {args.output_csv}")

        per_round_path = rounds_csv_path(args.output_csv)
        write_rounds_csv(per_round_path, round_rows)
        print(f"逐轮指标已写入: {per_round_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())