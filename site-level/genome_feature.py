#!/usr/bin/env python3
"""
基因组特征提取器（按区域批量处理版）
支持任意参考基因组，通过 fasta_path 运行时注入
"""

import os
import numpy as np
from typing import List, Optional

try:
    from pyfaidx import Fasta
except ImportError:
    raise ImportError("请安装 pyfaidx: pip install pyfaidx")


class GenomeFeatureExtractor:
    def __init__(self, fasta_path: str, window: int = 100):
        """
        Args:
            fasta_path: 参考基因组 FASTA 文件路径（需已建立 .fai 索引）
            window: 提取序列的窗口半径（bp），默认 100
        """
        if not os.path.exists(fasta_path):
            raise FileNotFoundError(f"FASTA 文件不存在: {fasta_path}")
        fai_path = fasta_path + ".fai"
        if not os.path.exists(fai_path):
            raise FileNotFoundError(f"请先建立索引: samtools faidx {fasta_path}")

        self.fasta_path = fasta_path
        self.window = window
        self._genome = None

    @property
    def genome(self):
        if self._genome is None:
            self._genome = Fasta(self.fasta_path, as_raw=True, sequence_always_upper=True)
        return self._genome

    def _fetch_region(self, chrom: str, start: int, end: int) -> Optional[str]:
        """提取染色体上的一个区间（0-based，左闭右开）"""
        try:
            if start < 0:
                start = 0
            seq = self.genome[chrom][start:end]
            return str(seq) if seq else None
        except (KeyError, ValueError):
            return None

    def compute_batch(self, chrom: str, positions: List[int]) -> np.ndarray:
        if not positions:
            return np.empty((0, 4), dtype=np.float32)

        unique_pos, inverse_idx = np.unique(positions, return_inverse=True)
        positions = unique_pos.tolist()

        min_pos = min(positions)
        max_pos = max(positions)
        ext_start = min_pos - self.window
        ext_end = max_pos + self.window + 1

        seq_raw = self._fetch_region(chrom, ext_start, ext_end)

        # ============ 删除静默回退，改为强校验 ============
        if seq_raw is None:
            raise ValueError(
                f"染色体 '{chrom}' 在参考基因组 '{self.fasta_path}' 中不存在！\n"
                f"请检查：\n"
                f"  1. 染色体命名是否一致（如 'chr1' vs '1'）\n"
                f"  2. 训练和推理是否使用了同一版本的参考基因组\n"
                f"你可以运行以下命令查看 FASTA 中的染色体名称：\n"
                f"  samtools faidx {self.fasta_path} | cut -f1 | head -20"
            )

        seq_len = len(seq_raw)
        offset = ext_start
        features = np.zeros((len(positions), 4), dtype=np.float32)

        for i, pos in enumerate(positions):
            start = pos - self.window - offset
            end = pos + self.window + 1 - offset

            # 边界 clamp（染色体末端自动截断）
            if start < 0:
                start = 0
            if end > seq_len:
                end = seq_len

            sub_seq = seq_raw[start:end]
            sub_len = len(sub_seq)

            # 安全保护：理论上不可能为 0，因为至少有 pos 这个点
            if sub_len == 0:
                features[i] = [0.5, 0.0, 0.5, 0.5]
                continue

            # 1. GC 含量（N 不计入 GC，但计入分母，与 bedtools nuc 一致）
            gc_count = sub_seq.count('G') + sub_seq.count('C')
            gc_ratio = gc_count / sub_len

            # 2. CpG 密度
            cpg_count = sub_seq.count('CG')
            cpg_density = cpg_count / sub_len

            # 3. CpG O/E 值
            c_count = sub_seq.count('C')
            g_count = sub_seq.count('G')
            if c_count > 0 and g_count > 0:
                cpg_oe = (cpg_count * sub_len) / (c_count * g_count)
            else:
                cpg_oe = 0.0

            # 4. 序列复杂度（4-mer 多样性）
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
        """切换参考基因组时清空缓存"""
        self._genome = None