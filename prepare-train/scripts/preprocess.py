import os
import torch
import argparse
import json
from tqdm import tqdm

BASE2CODE = {'A': 0, 'C': 1, 'G': 2, 'T': 3, 'N': 4}

def preprocess_chunk(tsv_path, output_prefix, chunk_size=500000, label_col_idx=21):
    """
    将 TSV 文件分块预处理，每 chunk_size 行生成一个 .pt 文件。
    同时生成一个 manifest.json 记录所有分片的路径和样本数。
    文件名：output_prefix_part{idx}.pt
    返回生成的文件列表和清单。
    """
    print(f"Preprocessing {tsv_path} in chunks of {chunk_size} lines")
    
    # 第一遍扫描：获取总行数和序列长度
    total_lines = 0
    seq_len = None
    with open(tsv_path, 'r') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) < (label_col_idx + 1):
                continue
            cur_len = len(parts[5])
            if seq_len is None:
                seq_len = cur_len
            elif cur_len != seq_len:
                raise ValueError(f"Inconsistent sequence length: {seq_len} vs {cur_len}")
            total_lines += 1
    
    if total_lines == 0:
        raise ValueError("No valid samples found.")
    print(f"Total samples: {total_lines}, fixed sequence length: {seq_len}")

    # 分块处理
    chunk_id = 0
    processed = 0
    output_files = []
    manifest = []  # 记录每个分片的信息

    with open(tsv_path, 'r') as f:
        # 初始化当前块的数据
        f_seq = []
        f_pass = []
        f_ipd = []
        f_pw = []
        f_ipd_diff = []
        f_pw_diff = []
        cross_ipd_f = []
        cross_pw_f = []
        r_seq = []
        r_pass = []
        r_ipd = []
        r_pw = []
        r_ipd_diff = []
        r_pw_diff = []
        cross_ipd_r = []
        cross_pw_r = []
        labels = []

        for line in tqdm(f, total=total_lines, desc="Processing"):
            parts = line.strip().split('\t')
            if len(parts) < (label_col_idx + 1):
                continue

            # 提取数据（按原逻辑）
            f_seq.append(torch.tensor([BASE2CODE.get(ch, 4) for ch in parts[5]], dtype=torch.long))
            f_pass.append(torch.full((seq_len,), int(parts[6]), dtype=torch.long))
            f_ipd.append(torch.tensor([float(x) for x in parts[7].split(',')], dtype=torch.float32))
            f_pw.append(torch.tensor([float(x) for x in parts[8].split(',')], dtype=torch.float32))
            f_ipd_diff.append(torch.tensor([float(x) for x in parts[9].split(',')], dtype=torch.float32))
            f_pw_diff.append(torch.tensor([float(x) for x in parts[10].split(',')], dtype=torch.float32))
            cross_ipd_f.append(torch.tensor([float(x) for x in parts[11].split(',')], dtype=torch.float32))
            cross_pw_f.append(torch.tensor([float(x) for x in parts[12].split(',')], dtype=torch.float32))
            r_seq.append(torch.tensor([BASE2CODE.get(ch, 4) for ch in parts[13]], dtype=torch.long))
            r_pass.append(torch.full((seq_len,), int(parts[14]), dtype=torch.long))
            r_ipd.append(torch.tensor([float(x) for x in parts[15].split(',')], dtype=torch.float32))
            r_pw.append(torch.tensor([float(x) for x in parts[16].split(',')], dtype=torch.float32))
            r_ipd_diff.append(torch.tensor([float(x) for x in parts[17].split(',')], dtype=torch.float32))
            r_pw_diff.append(torch.tensor([float(x) for x in parts[18].split(',')], dtype=torch.float32))
            cross_ipd_r.append(torch.tensor([float(x) for x in parts[19].split(',')], dtype=torch.float32))
            cross_pw_r.append(torch.tensor([float(x) for x in parts[20].split(',')], dtype=torch.float32))
            label_value = float(parts[label_col_idx])
            labels.append(1 if label_value >= 0.5 else 0)

            processed += 1
            if processed % chunk_size == 0 or processed == total_lines:
                # 保存当前块
                data = {
                    'f_seq': torch.stack(f_seq),
                    'f_pass': torch.stack(f_pass),
                    'f_ipd': torch.stack(f_ipd),
                    'f_pw': torch.stack(f_pw),
                    'f_ipd_diff': torch.stack(f_ipd_diff),
                    'f_pw_diff': torch.stack(f_pw_diff),
                    'cross_ipd_f': torch.stack(cross_ipd_f),
                    'cross_pw_f': torch.stack(cross_pw_f),
                    'r_seq': torch.stack(r_seq),
                    'r_pass': torch.stack(r_pass),
                    'r_ipd': torch.stack(r_ipd),
                    'r_pw': torch.stack(r_pw),
                    'r_ipd_diff': torch.stack(r_ipd_diff),
                    'r_pw_diff': torch.stack(r_pw_diff),
                    'cross_ipd_r': torch.stack(cross_ipd_r),
                    'cross_pw_r': torch.stack(cross_pw_r),
                    'labels': torch.tensor(labels, dtype=torch.long)
                }
                out_path = f"{output_prefix}_part{chunk_id:04d}.pt"
                torch.save(data, out_path)
                output_files.append(out_path)
                # 记录清单
                manifest.append({
                    'path': os.path.abspath(out_path),
                    'length': len(labels)
                })
                print(f"Saved chunk {chunk_id} with {len(labels)} samples to {out_path}")

                # 清空列表
                f_seq.clear(); f_pass.clear(); f_ipd.clear(); f_pw.clear()
                f_ipd_diff.clear(); f_pw_diff.clear(); cross_ipd_f.clear(); cross_pw_f.clear()
                r_seq.clear(); r_pass.clear(); r_ipd.clear(); r_pw.clear()
                r_ipd_diff.clear(); r_pw_diff.clear(); cross_ipd_r.clear(); cross_pw_r.clear()
                labels.clear()
                chunk_id += 1

    # 保存清单文件
    manifest_path = f"{output_prefix}_manifest.json"
    with open(manifest_path, 'w') as mf:
        json.dump(manifest, mf, indent=2)
    print(f"Manifest saved to {manifest_path}")
    return output_files, manifest

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="分块预处理 TSV 数据为多个 .pt 分片，并生成清单")
    parser.add_argument('input_tsv', type=str, help='原始 TSV 文件路径')
    parser.add_argument('output_prefix', type=str, help='输出文件前缀（将生成 output_prefix_part????.pt 和 manifest.json）')
    parser.add_argument('--chunk-size', type=int, default=500000, help='每个分片的样本数（默认 500000）')
    parser.add_argument('--label_col_idx', type=int, default=21, help='标签列索引（默认 21）')
    args = parser.parse_args()
    
    # 确保输出目录存在
    os.makedirs(os.path.dirname(os.path.abspath(args.output_prefix)) or '.', exist_ok=True)
    
    preprocess_chunk(args.input_tsv, args.output_prefix, args.chunk_size, args.label_col_idx)