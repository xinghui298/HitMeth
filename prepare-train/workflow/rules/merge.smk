rule merge_train:
    input:
        train_meth = train_methylated_label,
        train_unmeth = train_unmethylated_label,
        pcr = pcr_sampled_train,
        msssl = msssl_sampled_train
    output:
        merged = temp(train_merged)
    conda: "../envs/extract.yml"
    threads: config["threads"]["sample_merge"]
    shell:
        """
        mkdir -p {merged_dir}
        python -u scripts/sample_merge.py \
            --output {output.merged} --seed 42 --processes {threads} --external-shuffle \
            --f1 {input.train_meth} \
            --f2 {input.train_unmeth} \
            --f3 {input.pcr} \
            --f4 {input.msssl}
        """

rule merge_valid:
    input:
        valid_meth = valid_methylated_label,
        valid_unmeth = valid_unmethylated_label,
        pcr = pcr_sampled_valid,
        msssl = msssl_sampled_valid
    output:
        merged = temp(valid_merged)
    conda: "../envs/extract.yml"
    threads: config["threads"]["sample_merge"]
    shell:
        """
        mkdir -p {merged_dir}
        python -u scripts/sample_merge.py \
            --output {output.merged} --seed 42 --processes {threads} --external-shuffle \
            --f1 {input.valid_meth} \
            --f2 {input.valid_unmeth} \
            --f3 {input.pcr} \
            --f4 {input.msssl}
        """