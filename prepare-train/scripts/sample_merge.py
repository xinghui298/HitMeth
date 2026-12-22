#!/usr/bin/env python3
"""
随机抽样合并工具（多进程并行，低内存版）
优先使用 shuf 进行高效抽样，回退到随机键排序。
"""

import argparse
import random
import os
import sys
import tempfile
import subprocess
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

# ---------- 检测 shuf 是否可用 ----------
def shuf_available():
    try:
        subprocess.run(['shuf', '--version'], capture_output=True, check=True)
        return True
    except (subprocess.SubprocessError, FileNotFoundError):
        return False

# ---------- 内存蓄水池抽样（适用于小 k） ----------
def sample_file(file_path, k, seed, use_bytes=False):
    """
    单次遍历文件，返回抽取的行列表。
    若 k 为 None 或 >= 总行数，返回所有行（内存占用大，请谨慎）。
    若 use_bytes=True，行以 bytes 存储（省内存，但后续需解码）。
    """
    rng = random.Random(seed)
    sample = []
    total = 0

    mode = 'rb' if use_bytes else 'r'
    with open(file_path, mode) as f:
        for line in f:
            total += 1
            if k is None:
                sample.append(line)
            elif total <= k:
                sample.append(line)
            else:
                r = rng.randint(0, total - 1)
                if r < k:
                    sample[r] = line
    return sample

# ---------- 外部抽样（使用 shuf 或随机键排序） ----------
def sample_file_external(file_path, k, seed, temp_dir=None, sort_memory='4G'):
    """
    使用 shuf（优先）或随机键排序进行抽样，返回临时文件路径。
    """
    # 优先尝试 shuf（快速、低内存）
    if shuf_available():
        fd, out_path = tempfile.mkstemp(suffix='.sampled', dir=temp_dir, text=True)
        try:
            cmd = ['shuf', '-n', str(k), file_path]
            with os.fdopen(fd, 'w') as out_f:
                subprocess.run(cmd, stdout=out_f, stderr=subprocess.DEVNULL, check=True)
            return out_path
        except Exception:
            os.unlink(out_path)  # 清理失败的临时文件
            # 继续回退到排序方案

    # 回退：随机键 + 排序（内存占用稍高）
    rng = random.Random(seed)
    fd, keyed_path = tempfile.mkstemp(suffix='.keyed', dir=temp_dir, text=True)
    try:
        with os.fdopen(fd, 'w') as keyed_f:
            with open(file_path, 'r') as inf:
                for line in inf:
                    key = f"{rng.getrandbits(64):016x}"
                    keyed_f.write(f"{key}\t{line}")
    except Exception:
        os.unlink(keyed_path)
        raise

    sorted_path = keyed_path + '.sorted'
    sort_cmd = ['sort', '-S', sort_memory, '-t', '\t', '-k1,1', '-o', sorted_path, keyed_path]
    try:
        subprocess.run(sort_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        os.unlink(keyed_path)
        if os.path.exists(sorted_path):
            os.unlink(sorted_path)
        raise
    os.unlink(keyed_path)

    # 取前 k 行并去除键列
    fd_out, out_path = tempfile.mkstemp(suffix='.sampled', dir=temp_dir, text=True)
    try:
        with os.fdopen(fd_out, 'w') as out_f:
            if k == 0:
                pass
            else:
                head_cmd = ['head', '-n', str(k), sorted_path]
                cut_cmd = ['cut', '-f2-']
                p1 = subprocess.Popen(head_cmd, stdout=subprocess.PIPE, text=True)
                p2 = subprocess.Popen(cut_cmd, stdin=p1.stdout, stdout=out_f, text=True)
                p1.stdout.close()
                p2.communicate()
                if p2.returncode != 0:
                    raise subprocess.CalledProcessError(p2.returncode, cut_cmd)
    except Exception:
        os.unlink(out_path)
        raise
    finally:
        if os.path.exists(sorted_path):
            os.unlink(sorted_path)
    return out_path

# ---------- 抽样 + 保存临时文件（智能路由） ----------
def sample_and_save_temp(file_path, k, seed, use_bytes, temp_dir, external_threshold, sort_memory='4G'):
    if k is None:
        # 不复制，直接返回原文件路径（节省磁盘空间）
        return file_path
    if k == 0:
        fd, path = tempfile.mkstemp(suffix='.sampled', dir=temp_dir, text=True)
        os.close(fd)
        return path
    if k > external_threshold:
        if use_bytes:
            print(f"警告：文件 {file_path} 使用了 --use-bytes，但外部抽样强制使用文本模式，将忽略该选项。", file=sys.stderr)
        return sample_file_external(file_path, k, seed, temp_dir, sort_memory)
    # 否则内存抽样
    lines = sample_file(file_path, k, seed, use_bytes)
    if use_bytes and lines and isinstance(lines[0], bytes):
        lines = [line.decode('utf-8') for line in lines]
    fd, path = tempfile.mkstemp(suffix='.sampled', dir=temp_dir, text=True)
    with os.fdopen(fd, 'w') as f:
        f.writelines(lines)
    del lines
    return path

# ---------- 外部打乱 ----------
def external_shuffle(input_files, output_file, seed, temp_dir=None, sort_memory='4G'):
    """
    将多个输入文件打乱并合并输出。
    输入文件可以是原始文件或临时文件，此函数不会删除任何输入文件（由调用者或Snakemake负责清理）。
    """
    try:
        subprocess.run(['sort', '--version'], capture_output=True, check=True)
    except:
        # 回退内存 shuffle（仅适合小数据集，这里保留但正常情况下不会触发）
        all_lines = []
        for fname in input_files:
            with open(fname, 'r') as f:
                all_lines.extend(f.readlines())
        random.Random(seed).shuffle(all_lines)
        os.makedirs(os.path.dirname(os.path.abspath(output_file)) or '.', exist_ok=True)
        with open(output_file, 'w') as f:
            f.writelines(all_lines)
        return

    rng = random.Random(seed)
    merged_tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode='w+', suffix='.merged', dir=temp_dir, delete=False) as mf:
            merged_tmp = mf.name
            for fname in input_files:
                with open(fname, 'r') as inf:
                    for line in inf:
                        key = f"{rng.getrandbits(64):016x}"
                        mf.write(f"{key}\t{line}")
                # 不删除输入文件，由外部负责清理
        sort_cmd = ['sort', '-S', sort_memory, '-t', '\t', '-k1,1', '-o', merged_tmp, merged_tmp]
        subprocess.run(sort_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with tempfile.NamedTemporaryFile(mode='w', dir=temp_dir, delete=False) as tmp_out:
            cut_cmd = ['cut', '-f2-', merged_tmp]
            subprocess.run(cut_cmd, stdout=tmp_out, check=True)
            tmp_out_path = tmp_out.name
        os.unlink(merged_tmp)
        os.makedirs(os.path.dirname(os.path.abspath(output_file)) or '.', exist_ok=True)
        shutil.move(tmp_out_path, output_file)
    except Exception as e:
        if merged_tmp and os.path.exists(merged_tmp):
            os.unlink(merged_tmp)
        raise e
    finally:
        if merged_tmp and os.path.exists(merged_tmp):
            os.unlink(merged_tmp)

# ---------- 解析参数 ----------
def parse_file_args(remaining_args):
    file_infos = []
    i = 0
    n = len(remaining_args)
    while i < n:
        arg = remaining_args[i]
        if arg.startswith('--f'):
            idx_str = arg[3:]
            try:
                idx = int(idx_str)
            except ValueError:
                print(f"错误：无效的文件索引 '{arg}'", file=sys.stderr)
                sys.exit(1)
            if i + 1 >= n or remaining_args[i+1].startswith('-'):
                print(f"错误：缺少文件路径 for {arg}", file=sys.stderr)
                sys.exit(1)
            file_path = remaining_args[i+1]
            num = None
            next_i = i + 2
            if i + 2 < n and remaining_args[i+2].startswith('--n') and remaining_args[i+2][3:] == idx_str:
                if i + 3 >= n or remaining_args[i+3].startswith('-'):
                    print(f"错误：缺少数值参数 for {remaining_args[i+2]}", file=sys.stderr)
                    sys.exit(1)
                try:
                    num = int(remaining_args[i+3])
                    if num < 0:
                        print(f"错误：抽取数量必须为非负整数，得到 {num}", file=sys.stderr)
                        sys.exit(1)
                except ValueError:
                    print(f"错误：无效的数值 '{remaining_args[i+3]}' for {remaining_args[i+2]}", file=sys.stderr)
                    sys.exit(1)
                next_i = i + 4
            file_infos.append((file_path, num))
            i = next_i
        else:
            print(f"错误：无法识别的参数 '{arg}'", file=sys.stderr)
            sys.exit(1)
    return file_infos

# ---------- 主函数 ----------
def main():
    parser = argparse.ArgumentParser(description='低内存版随机抽样合并')
    parser.add_argument('--output', '-o', required=True, help='输出文件路径')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--processes', type=int, default=2, help='并行进程数（默认2，建议不超过4）')
    parser.add_argument('--use-bytes', action='store_true', help='以 bytes 模式读取（仅内存抽样模式有效）')
    parser.add_argument('--external-shuffle', dest='external_shuffle', action='store_true', default=True,
                        help='使用外部排序打乱（默认开启）')
    parser.add_argument('--no-external-shuffle', dest='external_shuffle', action='store_false',
                        help='禁用外部排序，使用内存打乱（仅适合小数据集）')
    parser.add_argument('--temp-dir', default=None, help='临时文件目录（默认系统临时目录）')
    parser.add_argument('--external-threshold', type=int, default=5_000_000,
                        help='触发外部抽样的行数阈值（默认 5,000,000）')
    parser.add_argument('--sort-memory', default='4G', help='sort 命令的内存限制（默认 4G）')
    args, remaining = parser.parse_known_args()

    if not remaining:
        print("错误：未指定任何输入文件", file=sys.stderr)
        return 1

    random.seed(args.seed)
    print(f"主随机种子: {args.seed}")
    file_infos = parse_file_args(remaining)
    file_seeds = [random.randint(0, 2**32-1) for _ in range(len(file_infos))]

    if args.processes is None:
        args.processes = min(2, multiprocessing.cpu_count())
    print(f"使用 {args.processes} 个进程并行处理")
    print(f"外部抽样阈值: {args.external_threshold} 行, sort 内存限制: {args.sort_memory}")

    if args.external_shuffle:
        temp_files = []
        with ProcessPoolExecutor(max_workers=args.processes) as executor:
            future_to_info = {}
            for i, (file_path, num) in enumerate(file_infos):
                future = executor.submit(sample_and_save_temp, file_path, num, file_seeds[i],
                                         args.use_bytes, args.temp_dir, args.external_threshold, args.sort_memory)
                future_to_info[future] = file_path
            for future in as_completed(future_to_info):
                file_path = future_to_info[future]
                try:
                    tmp_path = future.result()
                    print(f"已完成 {file_path} -> 临时文件 {tmp_path}")
                    temp_files.append(tmp_path)
                except Exception as e:
                    print(f"处理文件 {file_path} 时出错: {e}", file=sys.stderr)
                    return 1
        print(f"所有文件抽样完成，共 {len(temp_files)} 个临时文件，开始外部打乱...")
        external_shuffle(temp_files, args.output, args.seed, args.temp_dir, args.sort_memory)
        print(f"完成！结果已写入 {args.output}")
    else:
        print("警告：使用内存打乱模式，可能内存不足。")
        all_lines = []
        with ProcessPoolExecutor(max_workers=args.processes) as executor:
            future_to_info = {}
            for i, (file_path, num) in enumerate(file_infos):
                future = executor.submit(sample_and_save_temp, file_path, num, file_seeds[i],
                                         args.use_bytes, args.temp_dir, args.external_threshold, args.sort_memory)
                future_to_info[future] = (file_path, num)
            for future in as_completed(future_to_info):
                file_path, num = future_to_info[future]
                try:
                    tmp_path = future.result()
                    with open(tmp_path, 'r') as f:
                        lines = f.readlines()
                    print(f"已读取 {file_path} -> {len(lines)} 行")
                    all_lines.extend(lines)
                    # 仅当临时文件不是原文件时才删除（此处无法判断，忽略删除，由系统清理）
                    # 若磁盘压力大，可在此处判断并删除临时文件，但会引入复杂性，暂不处理
                except Exception as e:
                    print(f"处理文件 {file_path} 时出错: {e}", file=sys.stderr)
                    return 1
        print(f"总计 {len(all_lines)} 行，正在内存打乱...")
        random.Random(args.seed).shuffle(all_lines)
        os.makedirs(os.path.dirname(os.path.abspath(args.output)) or '.', exist_ok=True)
        with open(args.output, 'w') as f:
            f.writelines(all_lines)
        print("完成。")

    return 0

if __name__ == '__main__':
    multiprocessing.freeze_support()
    sys.exit(main())