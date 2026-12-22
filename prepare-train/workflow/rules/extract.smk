def get_extract_input(wildcards):
    inputs = [f"{get_aligned_dir()}/{wildcards.sample}.sorted.bam"]
    if wildcards.sample == "HG002":
        inputs.append(ref_all_bed)
    return inputs

def get_filter_args(wildcards):
    if wildcards.sample == "HG002":
        return f"--filter-bed {ref_all_bed}"
    else:
        chroms = config["autosomes_chr1_22"] + config["sex_chromosomes"]
        chrom_str = ",".join(chroms)
        return f"--chroms {chrom_str}"

rule extract_features:
    input:
        get_extract_input
    output:
        bed = temp(f"{get_feature_dir()}/{{sample}}.bed")
    params:
        filter_args = get_filter_args
    conda: "../envs/extract.yml"
    threads: config["threads"]["extract"]
    shell:
        "python scripts/extract.py -i {input[0]} -o {output.bed} "
        "-w {config[window_size]} -t {threads} "
        "--norm-method {config[norm_method]} {params.filter_args}"