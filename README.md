# HitMeth

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25533702.svg)](https://doi.org/10.5281/zenodo.25533702)

HitMeth is a two-stage deep-learning pipeline for CpG methylation (5mC) detection from PacBio HiFi/CCS reads.

1. **Read-level model** predicts 5mC at CpG sites on each read from DNA sequence and polymerase kinetics (IPD/PW), producing a modified BAM (MM/ML tags) and per-read site logits.
2. **Site-level model** aggregates the per-read logits together with local genomic and k-mer features to produce one methylation probability per CpG site.

```text
PacBio HiFi BAM
  │  read-level/inference.py
  ├── HitMeth.bam                 # modBAM with MM/ML tags
  └── HitMeth.sites/<chrom>.bin   # per-read logits
          │  site-level/inference.py --ref hg38.fa
          └── HitMeth.bed         # per-site methylation probabilities
```

## Repository layout

| Path | Description |
| --- | --- |
| `read-level/` | Read-level HitMeth model: feature extraction, inference, training, and optional `.bin` aggregation (`soft_vote.py`). |
| `site-level/` | Site-level feature extraction, training, inference, models, and helper scripts. |
| `prepare-train/` | Snakemake workflow that prepares read-level training shards from HiFi BAMs and bisulfite data. |
| `eval/` | Evaluation scripts and `modBAM` → `.bin` conversion. |
| `small_data/` | Small chr1 test dataset: 5x BAM, coordinate-preserving reference, and bisulfite truth BED. |

Included model weights:

- `read-level/read_level_model.pt` — read-level HitMeth model.
- `site-level/21_win_21kmer.pt` — site-level model trained with a 21-site window (`--window-size 10`), used in the Quick start command below.
- `site-level/11_win_21kmer.pt` — site-level checkpoint trained with an 11-site window (`--window-size 5`).

## Environment

The repository provides an `environment.yml` that defines the `HitMeth` environment. This environment is used for all stages except `prepare-train/`:

```bash
conda env create -f environment.yml
conda activate HitMeth
```

For the `prepare-train/` workflow, use the same environment and install Snakemake:

```bash
conda install -n HitMeth -c conda-forge -c bioconda snakemake
```

Run the workflow with `--use-conda`; the rule-specific environments are defined under `prepare-train/workflow/envs/`. Linux is recommended.

## Input data

### Read-level input BAM

The input is a coordinate-sorted, indexed PacBio HiFi/CCS BAM aligned to the reference genome. It must contain the kinetic tags `fi`, `fp`, `ri`, and `rp` (`fn`/`rn` are optional). If the BAM is not sorted yet:

```bash
samtools sort -@ 8 -o input.sorted.bam input.bam
samtools index input.sorted.bam
```

Read-level inference will create an index automatically if one is missing, but the BAM must still be coordinate-sorted.

### Reference FASTA

The same genome assembly and contig naming (`chr1` vs `1`) must be used for alignment and inference:

```bash
samtools faidx hg38.fa
```

The reference must have a `.fai` index; both site-level scripts check for it. Using the full reference genome is strongly recommended.

A small, coordinate-preserving subset can be used for testing, but a region name in the FASTA header (such as `>chr1:10000000-11000000`) is not understood by the code. If you slice a middle region, either use the full reference or preserve the original coordinates (for example by extracting the chromosome sequence from position 0 up to the region end, or by padding with `N`s). After any header change, remove the stale `.fai` and regenerate it:

```bash
samtools faidx hg38.fa chr1:1-11001000 \
  | sed '1s/^>.*/>chr1/' > chr1_prefix.fa
samtools faidx chr1_prefix.fa
```

## Quick start

Run the two core commands from the repository root (replace the input paths with your files):

```bash
# 1. Read-level inference: sorted BAM -> modBAM + per-read site logits
python read-level/inference.py \
  -i input.sorted.bam \
  -o HitMeth.bam \
  -t 40 \
  -m read-level/read_level_model.pt \
  --fp16 \
  --model-threads 8

# 2. Site-level inference: per-read logits + reference -> per-site BED
python site-level/inference.py \
  -i HitMeth.sites/ \
  -m site-level/21_win_21kmer.pt \
  -o HitMeth.bed \
  -t 20 \
  --window-size 10 \
  --ref hg38.fa
```

Notes on the arguments:

- Read-level `-t` is the total number of threads; `--model-threads` is the number of model inference worker processes. The pipeline uses the GPU when available unless `--force-cpu` is given. Remove `--fp16` on a CPU-only machine.
- Site-level inference runs on CPU; `-t` is the total number of cores used by the pipeline.
- `--window-size` is the **half-window** size in neighboring sites: total context is `2 * window_size + 1`. The Quick start uses `--window-size 10` (21 sites total) to match `21_win_21kmer.pt`; for `11_win_21kmer.pt`, use `--window-size 5` (11 sites total). The checkpoint’s feature dimension is checked at startup; keep `--window-size` and `--kmer-k` consistent with the values used to train the checkpoint. The example above uses `--window-size 10 --kmer-k 7`.
- The reference FASTA passed to `--ref` must have a matching `.fai` file and the same contig names and coordinates as the BAM.

## Included test data

`small_data/` contains a small test dataset for the chr1:10,000,000–11,000,000 region at about 5x coverage. It preserves the full-genome hg38 coordinates and can be run directly from the repository root:

| File | Description |
| --- | --- |
| `small_data/chr1_10M-11M_5x_sorted.bam` | Coordinate-sorted, indexed 5x BAM slice (~17.5 MB) |
| `small_data/chr1_10M-11M_5x_sorted.bam.bai` | BAM index |
| `small_data/chr1_1_11M.fa` | Coordinate-preserving chr1 reference (N-padded; ~11.2 MB) |
| `small_data/chr1_1_11M.fa.fai` | FASTA index |
| `small_data/bis_chr1_10M_11M.bed` | Bisulfite truth BED for the same region (six columns) |

Run the complete two-stage test from the repository root:

```bash
mkdir -p test_output

python read-level/inference.py \
  -i small_data/chr1_10M-11M_5x_sorted.bam \
  -o test_output/HitMeth.bam \
  -t 40 \
  -m read-level/read_level_model.pt \
  --fp16 \
  --model-threads 8

python site-level/inference.py \
  -i test_output/HitMeth.sites/ \
  -m site-level/21_win_21kmer.pt \
  -o test_output/HitMeth.bed \
  -t 20 \
  --window-size 10 \
  --ref small_data/chr1_1_11M.fa
```

Remove `--fp16` on a CPU-only machine. The final `test_output/HitMeth.bed` can be evaluated against `small_data/bis_chr1_10M_11M.bed` with `eval/site_eval.py`.

## Outputs

### `HitMeth.bam`

A modified BAM with per-read `MM`/`ML` tags (`C+m`) for 5mC. All reads are retained. Reads with no predicted CpG sites have no `MM`/`ML` tags. By default, the original pulse tags (`fi`/`fp`/`ri`/`rp`) are removed from the output; use `--keep-pulse` to keep them. The output is coordinate-sorted and indexed unless `--no-sort` is set.

### `HitMeth.sites/`

One binary file per chromosome, named `<chrom>.bin`. Each 12-byte record contains:

```text
<int64 pos> <float32 logit>
```

`pos` is 0-based; files are sorted by position. This directory is the input to the site-level stage. The default name is the BAM output path with `.bam` replaced by `.sites`; change it with `--extra-output`.

### `HitMeth.bed`

A sorted, 0-based, half-open BED-like file with five columns:

```text
chrom  start  end  prob  depth
```

- `prob`: final site-level methylation probability in `[0, 1]`.
- `depth`: number of read-level calls supporting the site.
- Sites that fail the depth check (`--min-depth`, default 4) or do not have enough neighboring sites are still emitted with the mean of the read-level probabilities as a fallback.

## Training

### Read-level stage

The `prepare-train/` Snakemake workflow builds PyTorch training shards. Edit `prepare-train/config/config.yaml` to point to the reference, BAMs, Bismark coverage file, chromosome splits, and sampling parameters, then run from the `prepare-train/` directory:

```bash
cd prepare-train
snakemake --snakefile workflow/Snakefile --use-conda --cores 32
```

The workflow writes `results/<experiment>/pt/train_parts/` and `valid_parts/`, each containing `.pt` shards and a `*_manifest.json`. `prepare-train/cluster.json` contains example cluster resource settings and placeholder log paths (`realpath/logs/...`); adapt it before submitting jobs to a cluster.

Return to the repository root and train the read-level model with those manifests (requires CUDA/NCCL):

```bash
cd ..
python read-level/train.py \
  --train_manifest prepare-train/results/<experiment>/pt/train_parts/train_manifest.json \
  --valid_manifest prepare-train/results/<experiment>/pt/valid_parts/valid_manifest.json \
  --save_path read-level/checkpoints \
  --ngpus_per_node 1
```

### Site-level stage

The site-level model is trained from per-read `.bin` files produced by read-level inference plus bisulfite truth labels:

```bash
# 1. Per-site features from read-level .bin files
python site-level/extract_kmer.py \
  -i HitMeth.sites/ -o site_features.csv --ref hg38.fa

# 2. Attach methylation-ratio labels from the bisulfite truth file
python site-level/label.py \
  -f site_features.csv -b bisulfite_truth.tsv -o site_features_labeled.csv

# 3. Split by chromosome: chr1 = test, chr2 = valid, chr3-22/X/Y = train
python site-level/slipt.py \
  -i site_features_labeled.csv -o site_split/

# 4. Window tensors and standardization (fit the scaler on train)
# This example builds 21-site windows, matching the 21_win checkpoint.
python site-level/preprocess_to_mmap_kmer.py \
  -i site_split/train.bed -o site_split/train.pt \
  --window-size 10 --scaler-path site_split/scaler.pkl

python site-level/preprocess_to_mmap_kmer.py \
  -i site_split/valid.bed -o site_split/valid.pt \
  --window-size 10 --scaler-path site_split/scaler.pkl --load-scaler

# 5. Train the site-level model
python site-level/train.py \
  -t site_split/train.pt \
  -v site_split/valid.pt \
  -s site_split/scaler.pkl \
  -o site_out \
  --seq-len 21
```

The bisulfite truth file is a tab-separated, headerless file with the columns `chrom, pos, end, methyl_percent, support, oppose`; `label.py` uses the methylation percentage and read counts. The checkpoint saved by `site-level/train.py` includes the scaler and model configuration required by `site-level/inference.py`. If you change the k-mer or window settings, pass the corresponding `--input-dim` and `--seq-len` values to `site-level/train.py`; `--seq-len` must equal `2 * window_size + 1` (for example, `--window-size 5` requires `--seq-len 11`).

If the site-level training tensors are produced as multiple `.pt` shards, `site-level/merge_pt.py` can merge and shuffle them before training.

## Evaluation

`eval/eval.py` evaluates per-read binary site files against a truth BED and reports binary metrics (accuracy, precision, recall, F1, AUC, specificity). The truth BED has at least the columns `chrom start end score support reject`, where `score == 100` is positive, `score == 0` is negative, and other scores are ignored.

```bash
python eval/eval.py \
  -a truth.bed \
  -c 10 \
  -s HitMeth.sites:HitMeth \
  --sample-observations 100000 \
  --rounds 5 \
  --output-csv read_eval.csv
```

`eval/site_eval.py` evaluates final site-level BED predictions with regression metrics (Pearson, Spearman, R², RMSE, MAE). The truth BED uses the same six-column format with a `score` in 0–100; sample BEDs in HitMeth (5-column), CCSMETH, and Jasmine formats are auto-detected.

```bash
python eval/site_eval.py \
  -a truth.bed \
  --answer-cov 5 \
  --sample-cov 1 \
  -s HitMeth.bed:HitMeth \
  --sample-sites 100000 \
  --rounds 5 \
  --output-csv site_eval.csv
```

`eval/modbam2bin.py` converts a modBAM with `MM`/`ML` tags into the `.bin` format used by `eval/eval.py`:

```bash
python eval/modbam2bin.py -i HitMeth.bam -o HitMeth.from_bam --threads 8
```

If you only want to aggregate per-read `.bin` logits without the site-level model, `read-level/soft_vote.py` supports soft and hard voting:

```bash
python read-level/soft_vote.py -i HitMeth.sites/ -o HitMeth.vote.bed --mode prob_soft
```

## Important notes

- **Reference compatibility:** the contig names and coordinates in the BAM, `.bin` files, reference FASTA, and truth BED must agree. A FASTA header such as `>chr1:10000000-11000000` is a single sequence name, not a region understood by the pipeline.
- **Stale `.fai`:** the code only checks that `<ref>.fai` exists. After editing a FASTA header or padding a reference, delete the old `.fai` and run `samtools faidx` again.
- **Model compatibility:** use the `--window-size`, `--kmer-k`, and model checkpoint combination that was used during training. Site-level inference rejects checkpoints whose `input_dim` does not match `15 + 4 * (2 * kmer_k + 1) + 1` and requires the checkpoint to contain the `scaler`.
- **Data scope:** the repository includes the small test dataset in `small_data/`. Full-scale training data (whole-genome reference, full BAMs, full bisulfite coverage files, and evaluation truth sets) must be supplied separately.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

## Citation

If you use HitMeth, please cite this release:

xinghui298. (2026). *HitMeth: two-stage deep learning for 5mC detection from PacBio HiFi reads* (Version 1.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25533703

For all versions, use the concept DOI: https://doi.org/10.5281/zenodo.25533702
