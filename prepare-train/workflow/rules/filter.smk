# filter.smk - 甲基化参考文件筛选（仅保留 train/valid，删除 test）

rule filter_cov:
    input:
        cov = config["cov_file"]
    output:
        train_meth = train_meth_file,
        train_unmeth = train_unmeth_file,
        valid_meth = valid_meth_file,
        valid_unmeth = valid_unmeth_file
    conda: "../envs/extract.yml"
    threads: config["threads"]["filter"]
    params:
        train_include = "--include " + " ".join(config["train_chromosomes"]) if config["train_chromosomes"] else "",
        valid_chrom = config["valid_chromosome"],
        train_meth_opts = config["train_meth_filter"],
        train_unmeth_opts = config["train_unmeth_filter"],
        valid_meth_opts = config["valid_meth_filter"],
        valid_unmeth_opts = config["valid_unmeth_filter"]
    shell:
        """
        mkdir -p {filter_dir}
        python scripts/methyl_filter.py \
            --input {input.cov} --output {output.train_meth} \
            {params.train_include} \
            --min-total {params.train_meth_opts[min_total]} \
            --min-meth {params.train_meth_opts[min_meth]}

        python scripts/methyl_filter.py \
            --input {input.cov} --output {output.train_unmeth} \
            {params.train_include} \
            --min-total {params.train_unmeth_opts[min_total]} \
            --max-meth {params.train_unmeth_opts[max_meth]}

        python scripts/methyl_filter.py \
            --input {input.cov} --output {output.valid_meth} \
            --include {params.valid_chrom} \
            --min-total {params.valid_meth_opts[min_total]} \
            --min-meth {params.valid_meth_opts[min_meth]}

        python scripts/methyl_filter.py \
            --input {input.cov} --output {output.valid_unmeth} \
            --include {params.valid_chrom} \
            --min-total {params.valid_unmeth_opts[min_total]} \
            --max-meth {params.valid_unmeth_opts[max_meth]}
        """

rule merge_ref_all:
    input:
        train_meth = train_meth_file,
        train_unmeth = train_unmeth_file,
        valid_meth = valid_meth_file,
        valid_unmeth = valid_unmeth_file
    output:
        ref_all = ref_all_bed
    shell:
        "cat {input.train_meth} {input.train_unmeth} {input.valid_meth} {input.valid_unmeth} > {output.ref_all}"