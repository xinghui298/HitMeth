# alignment.smk - pbmm2 索引和比对

rule pbmm2_index:
    input:
        ref = config["reference"]
    output:
        index = REF_MMI
    conda: "../envs/alignment.yml"
    threads: config["threads"]["pbmm2_index"]
    shell:
        "pbmm2 index --num-threads {threads} {input.ref} {output.index}"

rule process_bam:
    input:
        bam = lambda wc: config["samples"][wc.sample],
        ref_idx = REF_MMI
    output:
        bam_sorted = f"{get_aligned_dir()}/{{sample}}.sorted.bam",
        bai = f"{get_aligned_dir()}/{{sample}}.sorted.bam.bai"
    conda: "../envs/alignment.yml"
    threads: config["threads"]["pbmm2_align"]
    params:
        tmp_dir = lambda wc: f"{get_aligned_dir()}/tmp/{wc.sample}"
    shell:
        """
        set -e
        mkdir -p {params.tmp_dir}
        pbmm2 align -j {threads} {input.ref_idx} {input.bam} {params.tmp_dir}/aligned.bam
        samtools sort -@ {threads} -T {params.tmp_dir}/sort -o {output.bam_sorted} {params.tmp_dir}/aligned.bam
        samtools index {output.bam_sorted}
        rm -rf {params.tmp_dir}
        """