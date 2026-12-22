# pt.smk - 转换为 PyTorch 张量（分片输出）

rule preprocess_train:
    input:
        bed = train_merged
    output:
        out_dir = directory(train_pt_dir)
    params:
        prefix = f"{train_pt_dir}/train",
        chunk_size = config["chunk_size"]
    conda: "../envs/extract.yml"
    threads: config["threads"]["preprocess"]
    shell:
        """
        mkdir -p {output.out_dir}
        python scripts/preprocess.py {input.bed} {params.prefix} --chunk-size {params.chunk_size}
        """

rule preprocess_valid:
    input:
        bed = valid_merged
    output:
        out_dir = directory(valid_pt_dir)
    params:
        prefix = f"{valid_pt_dir}/valid",
        chunk_size = config["chunk_size"]
    conda: "../envs/extract.yml"
    threads: config["threads"]["preprocess"]
    shell:
        """
        mkdir -p {output.out_dir}
        python scripts/preprocess.py {input.bed} {params.prefix} --chunk-size {params.chunk_size}
        """