# HG002 完整标签生成（输出为临时）
rule meth_train_train:
    input:
        ref_meth = train_meth_file,
        ref_unmeth = train_unmeth_file,
        exp = feature_files["HG002"]
    output:
        methylated = temp(train_methylated_label),
        unmethylated = temp(train_unmethylated_label)
    conda: "../envs/extract.yml"
    threads: config["threads"]["meth_train"]
    params:
        out_dir = f"{get_label_dir()}/train"
    shell:
        """
        mkdir -p {params.out_dir}
        python scripts/meth_train_all_feature.py \
            --ref1 {input.ref_meth} --ref2 {input.ref_unmeth} \
            --exp {input.exp} --output-dir {params.out_dir} \
            --threads {threads}
        mv {params.out_dir}/methylated.bed {output.methylated}
        mv {params.out_dir}/unmethylated.bed {output.unmethylated}
        """

rule meth_train_valid:
    input:
        ref_meth = valid_meth_file,
        ref_unmeth = valid_unmeth_file,
        exp = feature_files["HG002"]
    output:
        methylated = temp(valid_methylated_label),
        unmethylated = temp(valid_unmethylated_label)
    conda: "../envs/extract.yml"
    threads: config["threads"]["meth_train"]
    params:
        out_dir = f"{get_label_dir()}/valid"
    shell:
        """
        mkdir -p {params.out_dir}
        python scripts/meth_train_all_feature.py \
            --ref1 {input.ref_meth} --ref2 {input.ref_unmeth} \
            --exp {input.exp} --output-dir {params.out_dir} \
            --threads {threads}
        mv {params.out_dir}/methylated.bed {output.methylated}
        mv {params.out_dir}/unmethylated.bed {output.unmethylated}
        """

# ---- PCR 抽样加标签（标签 0） ----
rule label_pcr_sampled:
    input:
        exp = feature_files["PCR"]
    output:
        train = temp(pcr_sampled_train),
        valid = temp(pcr_sampled_valid)
    params:
        train_chr = " ".join(config["train_chromosomes"]),
        valid_chr = config["valid_chromosome"],
        train_n = config["train_sample_sizes"]["PCR"],
        valid_n = config["valid_sample_sizes"]["PCR"],
        label = 0
    conda: "../envs/extract.yml"
    threads: 1
    shell:
        """
        python scripts/label_and_sample.py \
            --input {input.exp} \
            --label {params.label} \
            --train-chr {params.train_chr} \
            --valid-chr {params.valid_chr} \
            --train-n {params.train_n} \
            --valid-n {params.valid_n} \
            --output-train {output.train} \
            --output-valid {output.valid}
        """

# ---- MSssl 抽样加标签（标签 1） ----
rule label_msssl_sampled:
    input:
        exp = feature_files["MSssl"]
    output:
        train = temp(msssl_sampled_train),
        valid = temp(msssl_sampled_valid)
    params:
        train_chr = " ".join(config["train_chromosomes"]),
        valid_chr = config["valid_chromosome"],
        train_n = config["train_sample_sizes"]["MSssl"],
        valid_n = config["valid_sample_sizes"]["MSssl"],
        label = 1
    conda: "../envs/extract.yml"
    threads: 1
    shell:
        """
        python scripts/label_and_sample.py \
            --input {input.exp} \
            --label {params.label} \
            --train-chr {params.train_chr} \
            --valid-chr {params.valid_chr} \
            --train-n {params.train_n} \
            --valid-n {params.valid_n} \
            --output-train {output.train} \
            --output-valid {output.valid}
        """