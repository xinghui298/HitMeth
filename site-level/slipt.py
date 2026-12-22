#!/usr/bin/env python3
"""
Split a CSV/TSV file by chromosome into train/valid/test sets.

Usage:
    python split_data.py -i input.csv -o output_dir

The input file must contain a header row with the first column being 'chrom'.
Rows with chromosomes other than chr1..chrY are ignored.
"""

import argparse
import csv
import os
import sys

def main():
    parser = argparse.ArgumentParser(description='Split data by chromosome into train/valid/test.')
    parser.add_argument('-i', '--input', required=True, help='Input CSV/TSV file path')
    parser.add_argument('-o', '--output_dir', required=True, help='Output directory')
    args = parser.parse_args()

    input_file = args.input
    output_dir = args.output_dir

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Chromosome definitions
    test_chrom = 'chr1'
    valid_chrom = 'chr2'
    train_chroms = {f'chr{i}' for i in range(3, 23)} | {'chrX', 'chrY'}

    # Output file paths
    test_path = os.path.join(output_dir, 'test.bed')
    valid_path = os.path.join(output_dir, 'valid.bed')
    train_path = os.path.join(output_dir, 'train.bed')

    # Read input and write to output files
    with open(input_file, 'r', newline='') as infile:
        # Auto-detect delimiter (comma or tab) based on first line
        first_line = infile.readline()
        infile.seek(0)
        delimiter = ',' if ',' in first_line else '\t'
        reader = csv.reader(infile, delimiter=delimiter)

        try:
            header = next(reader)
        except StopIteration:
            print("Error: Input file is empty or has no header.", file=sys.stderr)
            sys.exit(1)

        with open(test_path, 'w', newline='') as test_f, \
             open(valid_path, 'w', newline='') as valid_f, \
             open(train_path, 'w', newline='') as train_f:

            test_writer = csv.writer(test_f, delimiter=delimiter)
            valid_writer = csv.writer(valid_f, delimiter=delimiter)
            train_writer = csv.writer(train_f, delimiter=delimiter)

            # Write headers
            test_writer.writerow(header)
            valid_writer.writerow(header)
            train_writer.writerow(header)

            # Process rows
            for row_num, row in enumerate(reader, start=2):
                if not row:
                    continue
                chrom = row[0].strip()
                if chrom == test_chrom:
                    test_writer.writerow(row)
                elif chrom == valid_chrom:
                    valid_writer.writerow(row)
                elif chrom in train_chroms:
                    train_writer.writerow(row)
                # Other chromosomes (e.g., chrM) are ignored

    print(f"Successfully split data into:\n  {test_path}\n  {valid_path}\n  {train_path}")

if __name__ == '__main__':
    main()