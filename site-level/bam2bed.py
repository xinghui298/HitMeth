#!/usr/bin/env python3
"""
Extract 5mC sites from BAM with MM/ML tags.
Multi-writer design to avoid queue overflow.
Graceful termination with signal handling.
"""

import argparse
import sys
import os
import re
import math
import time
import signal
import queue
from functools import lru_cache
from multiprocessing import Process, Queue, Event, cpu_count
import pysam


@lru_cache(maxsize=100000)
def reverse_complement_cached(seq):
    comp = {'A': 'T', 'C': 'G', 'G': 'C', 'T': 'A', 'N': 'N'}
    return ''.join(comp.get(b.upper(), 'N') for b in seq[::-1])


def reverse_complement(seq):
    return reverse_complement_cached(seq)


def parse_mm_tag(mm_str):
    entries = []
    if not mm_str:
        return entries
    for part in mm_str.split(';'):
        part = part.strip()
        if not part:
            continue
        m = re.match(r'^([ACGTUN])([+-])([a-z]+)(?:\?)?(?:,([\d,]*))?$', part)
        if not m:
            continue
        base, strand, code, nums = m.groups()
        deltas = [int(x) for x in nums.split(',')] if nums else []
        entries.append({'base': base, 'strand': strand, 'code': code, 'deltas': deltas})
    return entries


def parse_ml_tag(ml_vals):
    if ml_vals is None:
        return None
    if isinstance(ml_vals, (tuple, list)):
        return list(ml_vals)
    return list(ml_vals)


def compute_ref_positions_from_cigar(cigar, ref_start, read_len):
    positions = [-1] * read_len
    rpos = 0
    ref = ref_start
    for op, length in cigar:
        if op in (0, 7, 8):
            for i in range(length):
                if rpos + i < read_len:
                    positions[rpos + i] = ref + i
            rpos += length
            ref += length
        elif op == 1:
            rpos += length
        elif op in (2, 3):
            ref += length
        elif op == 4:
            rpos += length
        elif op in (5, 6):
            pass
        else:
            raise ValueError(f"Unknown CIGAR op: {op}")
    return positions


def process_record(record_tuple, tag_mode=False):
    qname, flag, ref_name, ref_start, cigar, seq, mm_str, ml_vals, fn_val, rn_val, np_val = record_tuple

    if mm_str is None or ml_vals is None:
        return []

    entries = parse_mm_tag(mm_str)
    if not entries:
        return []

    ml_list = parse_ml_tag(ml_vals)
    if ml_list is None:
        return []

    is_reverse = bool(flag & 0x10)
    original_seq = reverse_complement(seq) if is_reverse else seq
    orig_len = len(original_seq)
    seq_len = len(seq)

    if ref_name is not None:
        ref_positions = compute_ref_positions_from_cigar(cigar, ref_start, seq_len)
    else:
        ref_positions = [-1] * seq_len

    if fn_val is not None and rn_val is not None:
        depth_str = f"{fn_val},{rn_val}"
    else:
        if np_val is not None:
            try:
                n = int(np_val)
                depth_str = f"{n},{n}"
            except (ValueError, TypeError):
                depth_str = "1,1"
        else:
            depth_str = "1,1"

    all_sites = []
    ml_idx = 0
    for entry in entries:
        base = entry['base']
        code = entry['code']
        deltas = entry['deltas']
        base_positions = [i for i, ch in enumerate(original_seq) if ch == base]
        cum = 0
        for d in deltas:
            cum += d + 1
            if cum <= len(base_positions):
                orig_pos = base_positions[cum - 1]
            else:
                orig_pos = -1
            if orig_pos != -1:
                current_pos = (seq_len - 1 - orig_pos) if is_reverse else orig_pos
            else:
                current_pos = -1
            ref_pos = ref_positions[current_pos] if 0 <= current_pos < seq_len else -1
            all_sites.append({
                'base': base,
                'code': code,
                'orig_pos': orig_pos,
                'current_pos': current_pos,
                'ref_pos': ref_pos,
                'ml_idx': ml_idx
            })
            ml_idx += 1

    if len(all_sites) != len(ml_list):
        return []

    strand = '-' if is_reverse else '+'
    out_lines = []

    for site in all_sites:
        if site['base'] == 'C' and site['code'] == 'm':
            orig_pos = site['orig_pos']
            ref_pos = site['ref_pos']
            if orig_pos < 0 or ref_pos < 0:
                continue
            if not tag_mode:
                start = orig_pos - 2
                end = orig_pos + 3
                if start < 0 or end > orig_len:
                    continue
                context = original_seq[start:end].upper()
            ml_val = ml_list[site['ml_idx']]
            prob_1 = (ml_val + 0.5) / 256.0
            prob_0 = 1.0 - prob_1
            prob_0 = round(prob_0, 6)
            prob_1 = round(prob_1, 6)
            called = 1 if prob_1 >= 0.5 else 0
            chrom = ref_name if ref_name is not None else '*'

            if tag_mode:
                # 8-column format for feature extractor
                line = (f"{chrom}\t{ref_pos}\t{strand}\t{qname}\t"
                        f"{site['current_pos']}\t{called}\t{prob_0:.6f}\t{prob_1:.6f}")
            else:
                line = (f"{chrom}\t{ref_pos}\t{strand}\t{qname}\t{orig_pos}\t"
                        f"{depth_str}\t{prob_0:.6f}\t{prob_1:.6f}\t{called}\t{context}")
            out_lines.append(line)

    return out_lines


def reader_worker(bam_path, in_queue, stop_event, reader_threads):
    start_time = time.time()
    read_count = 0
    with pysam.AlignmentFile(bam_path, "rb", threads=reader_threads) as bam:
        for rec in bam:
            if stop_event.is_set():
                break
            read_count += 1
            if read_count % 100000 == 0:
                elapsed = time.time() - start_time
                rate = read_count / elapsed
                qsize = in_queue.qsize() if hasattr(in_queue, 'qsize') else -1
                sys.stderr.write(
                    f"[Reader] {read_count} reads, {rate:.0f} reads/s, in_queue size: {qsize}\n"
                )
            try:
                mm_str = rec.get_tag('MM')
            except KeyError:
                mm_str = None
            try:
                ml_vals = rec.get_tag('ML')
            except KeyError:
                ml_vals = None
            try:
                fn_val = rec.get_tag('fn')
            except KeyError:
                fn_val = None
            try:
                rn_val = rec.get_tag('rn')
            except KeyError:
                rn_val = None
            try:
                np_val = rec.get_tag('np')
            except KeyError:
                np_val = None

            in_queue.put((
                rec.query_name,
                rec.flag,
                rec.reference_name,
                rec.reference_start,
                rec.cigartuples,
                rec.query_sequence,
                mm_str,
                ml_vals,
                fn_val,
                rn_val,
                np_val
            ))
    in_queue.put(None)
    elapsed = time.time() - start_time
    sys.stderr.write(f"[Reader] Finished. Total {read_count} reads in {elapsed:.1f}s, "
                     f"avg {read_count/elapsed:.0f} reads/s\n")


def worker_process(in_queue, out_queue, stop_event, worker_id, tag_mode):
    start_time = time.time()
    processed = 0
    while not stop_event.is_set():
        try:
            item = in_queue.get(timeout=0.5)
        except queue.Empty:
            continue
        if item is None:
            break
        processed += 1
        if processed % 1000 == 0:
            elapsed = time.time() - start_time
            rate = processed / elapsed
            sys.stderr.write(f"[Worker {worker_id}] processed {processed} records, rate: {rate:.0f} rec/s\n")
        for line in process_record(item, tag_mode):
            out_queue.put(line)
    out_queue.put(None)   # signal end of this worker
    elapsed = time.time() - start_time
    sys.stderr.write(f"[Worker {worker_id}] Finished. Processed {processed} records in {elapsed:.1f}s, "
                     f"avg {processed/elapsed:.0f} rec/s\n")


def writer_worker(out_queue, tmp_file_path, expected_none_count, batch_size=10000):
    start_time = time.time()
    write_count = 0
    finished = 0
    buffer = []
    with open(tmp_file_path, 'w', buffering=1<<20) as fh:
        while True:
            try:
                item = out_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is None:
                finished += 1
                if finished == expected_none_count:
                    break
                continue
            buffer.append(item)
            write_count += 1
            if len(buffer) >= batch_size:
                fh.write('\n'.join(buffer) + '\n')
                buffer.clear()
            if write_count % 500000 == 0:
                elapsed = time.time() - start_time
                rate = write_count / elapsed
                qsize = out_queue.qsize() if hasattr(out_queue, 'qsize') else -1
                sys.stderr.write(
                    f"[Writer {os.path.basename(tmp_file_path)}] {write_count} lines, "
                    f"{rate:.0f} lines/s, out_queue size: {qsize}\n"
                )
        if buffer:
            fh.write('\n'.join(buffer) + '\n')
    elapsed = time.time() - start_time
    sys.stderr.write(f"[Writer {os.path.basename(tmp_file_path)}] Finished. Total {write_count} lines in {elapsed:.1f}s, "
                     f"avg {write_count/elapsed:.0f} lines/s\n")


def merge_temp_files(tmp_files, output_file):
    if output_file == '-':
        fh_out = sys.stdout
    else:
        fh_out = open(output_file, 'w', buffering=1<<20)
    try:
        for tmp in tmp_files:
            with open(tmp, 'r') as f_in:
                for line in f_in:
                    fh_out.write(line)
    finally:
        if output_file != '-':
            fh_out.close()
    # 删除临时文件
    for tmp in tmp_files:
        try:
            os.remove(tmp)
        except OSError:
            pass


def main():
    parser = argparse.ArgumentParser(description="Extract 5mC sites from BAM with MM/ML tags.")
    parser.add_argument("input_bam", help="Input BAM file")
    parser.add_argument("-o", "--output", default="-", help="Output file (default: stdout)")
    parser.add_argument("-p", "--processes", type=int, default=None,
                        help="Total processes (default: CPU count). 30% for reader threads, 10% for writers, rest for workers.")
    parser.add_argument("--batch", type=int, default=1000000,
                        help="Batch size for writer (default: 10000 lines)")
    parser.add_argument("--tag", action="store_true",
                        help="Output in 8-column tag format for feature extractor")
    parser.add_argument("--write-procs", type=int, default=None,
                        help="Number of writer processes (default: 20% of total processes).")
    args = parser.parse_args()

    if not os.path.isfile(args.input_bam):
        sys.stderr.write(f"Error: input file {args.input_bam} not found.\n")
        sys.exit(1)

    total_proc = args.processes or cpu_count()
    if total_proc < 2:
        total_proc = 2

    # Calculate resource allocation
    writer_count = max(1, args.write_procs if args.write_procs is not None else int(0.2 * total_proc))
    reader_threads = max(1, int(0.3 * total_proc))
    worker_count = total_proc - reader_threads - writer_count
    if worker_count < 1:
        writer_count = max(1, writer_count - (1 - worker_count))
        worker_count = total_proc - 1 - writer_count
        if worker_count < 1:
            worker_count = 1
            writer_count = total_proc - 2
            if writer_count < 1:
                writer_count = 1
                reader_threads = total_proc - writer_count - worker_count - 1
                if reader_threads < 1:
                    reader_threads = 1

    sys.stderr.write(f"Using {total_proc} total processes: "
                     f"1 reader (with {reader_threads} threads), "
                     f"{worker_count} workers, {writer_count} writers (batch {args.batch})\n")
    sys.stderr.write(f"Output mode: {'HitMeth (8 columns)' if args.tag else 'FULL (10 columns)'}\n")

    # Create queues and events
    in_queue = Queue(maxsize=200000)
    stop_event = Event()
    tmp_files = []

    # ---- Processes (to be defined) ----
    reader = None
    worker_procs = []
    writer_procs = []
    out_queues = []

    # ---- Signal handling (nested function to capture variables) ----
    def signal_handler(sig, frame):
        sys.stderr.write("\nInterrupt received. Forcing termination of all children...\n")
        stop_event.set()
        time.sleep(0.1)  # give a tiny chance for processes to notice (optional)

        # Terminate all child processes
        for p in worker_procs + writer_procs + [reader]:
            if p is not None and p.is_alive():
                p.terminate()
                p.join(timeout=0.5)
                if p.is_alive():
                    p.kill()   # force kill if needed
                    p.join()

        # Clean temporary files
        for tmp in tmp_files:
            try:
                os.remove(tmp)
            except OSError:
                pass

        sys.stderr.write("Cleanup done. Exiting.\n")
        sys.exit(1)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # ---- Start processes ----
    try:
        reader = Process(target=reader_worker, args=(args.input_bam, in_queue, stop_event, reader_threads))
        reader.start()

        # Create output queues and writer processes
        out_queues = []
        writer_procs = []

        # Distribute workers among writers
        workers_per_writer = [worker_count // writer_count] * writer_count
        for i in range(worker_count % writer_count):
            workers_per_writer[i] += 1

        for w_idx in range(writer_count):
            q = Queue(maxsize=50000000)
            out_queues.append(q)
            tmp_file = f"{args.output}.tmp.{w_idx}" if args.output != '-' else f"tmp_{w_idx}.txt"
            tmp_files.append(tmp_file)
            expected_none = workers_per_writer[w_idx]
            writer_p = Process(target=writer_worker, args=(q, tmp_file, expected_none, args.batch))
            writer_p.start()
            writer_procs.append(writer_p)

        # Start worker processes
        worker_procs = []
        worker_id = 0
        for w_idx in range(writer_count):
            for _ in range(workers_per_writer[w_idx]):
                p = Process(target=worker_process,
                            args=(in_queue, out_queues[w_idx], stop_event, worker_id, args.tag))
                p.start()
                worker_procs.append(p)
                worker_id += 1

        # ---- Main execution ----
        # Wait for reader to finish (it will put one None into in_queue)
        reader.join()

        # Send None to each worker to signal end of input
        for _ in range(worker_count):
            in_queue.put(None)

        # Wait for all workers to finish
        for p in worker_procs:
            p.join()

        # Wait for all writers to finish (they will exit after receiving expected None count)
        for p in writer_procs:
            p.join()

        # Merge temporary files
        if args.output != '-':
            sys.stderr.write("Merging temporary files...\n")
            merge_temp_files(tmp_files, args.output)
        else:
            # For stdout, write directly and delete temps
            merge_temp_files(tmp_files, '-')

    except Exception as e:
        sys.stderr.write(f"Error: {e}\n")
        # Use the same forced termination logic
        signal_handler(None, None)

    finally:
        # Ensure all child processes are terminated (in case signal handler didn't run)
        for p in worker_procs + writer_procs + [reader]:
            if p is not None and p.is_alive():
                p.terminate()
                p.join()
        # Remove temp files if they still exist (e.g., if merge failed)
        for tmp in tmp_files:
            try:
                os.remove(tmp)
            except OSError:
                pass

    sys.stderr.write("All processes finished.\n")


if __name__ == "__main__":
    main()