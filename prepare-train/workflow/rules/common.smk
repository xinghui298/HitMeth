# common.smk - 公共路径和函数

import os

# 获取实验输出根目录
def get_exp_root():
    return f"results/{config['experiment']}"

def get_aligned_dir():
    return f"tmp/aligned"

def get_feature_dir():
    return f"{get_exp_root()}/features"

def get_filter_dir():
    return f"{get_exp_root()}/filter"

def get_label_dir():
    return f"{get_exp_root()}/labels"

def get_merged_dir():
    return f"{get_exp_root()}/merged"

def get_pt_dir():
    return f"{get_exp_root()}/pt"

# 样本列表
SAMPLES = list(config["samples"].keys())

# 参考索引文件
REF_MMI = config["reference"] + ".mmi"

# 过滤后的参考文件（仅 train 和 valid）
filter_dir = get_filter_dir()
train_meth_file     = f"{filter_dir}/train_meth.bed"
train_unmeth_file   = f"{filter_dir}/train_unmeth.bed"
valid_meth_file     = f"{filter_dir}/valid_meth.bed"
valid_unmeth_file   = f"{filter_dir}/valid_unmeth.bed"

# 合并所有参考位点（train + valid），用于 HG002 特征提取时的白名单
ref_all_bed = f"{filter_dir}/ref_all.bed"

# 特征文件（每个样本）-- 这些将被标记为 temp()
feature_dir = get_feature_dir()
feature_files = {sample: f"{feature_dir}/{sample}.bed" for sample in SAMPLES}

# 标签文件（HG002 的完整标签）
label_dir = get_label_dir()
train_methylated_label   = f"{label_dir}/train_methylated.bed"
train_unmethylated_label = f"{label_dir}/train_unmethylated.bed"
valid_methylated_label   = f"{label_dir}/valid_methylated.bed"
valid_unmethylated_label = f"{label_dir}/valid_unmethylated.bed"

# PCR/MSssl 抽样后的带标签文件（由 label_and_sample.py 直接生成）
pcr_sampled_train   = f"{label_dir}/pcr_sampled_train.bed"
pcr_sampled_valid   = f"{label_dir}/pcr_sampled_valid.bed"
msssl_sampled_train = f"{label_dir}/msssl_sampled_train.bed"
msssl_sampled_valid = f"{label_dir}/msssl_sampled_valid.bed"

# 混合输出（临时文件）
merged_dir = get_merged_dir()
train_merged = f"{merged_dir}/train_merged.bed"
valid_merged = f"{merged_dir}/valid_merged.bed"

# 模型训练预处理分片目录
pt_dir = get_pt_dir()
train_pt_dir = f"{pt_dir}/train_parts"
valid_pt_dir = f"{pt_dir}/valid_parts"

# 染色体分组（从 config 读取）
AUTOSOMES = config["autosomes_chr1_22"]
SEX_CHROMS = config["sex_chromosomes"]

# 用于 awk 的正则模式
AUTOSOME_PATTERN = "|".join(AUTOSOMES)   # "chr1|chr2|...|chr22"
SEX_PATTERN = "|".join(SEX_CHROMS)       # "chrX|chrY"