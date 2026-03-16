#!/usr/bin/env python3
"""
完整交叉测试配置 - 1B模型版本
7模型 × 30prompts = 210个测试
"""

# ======================== 模型Checkpoint配置 (1B版本) ========================

ALL_CHECKPOINTS = {
    "huasheng_1b": {
        "name": "huasheng_1b",
        "path": "/project/training_outputs/6datasets/peanut/results_1b_8k/evo2/checkpoints/epoch=0-step=4999-consumed_samples=40000.0-last/",
        "model_size": "1b",
        "species": "huasheng"
    },
    "xiandao63_1b": {
        "name": "xiandao63_1b",
        "path": "/project/training_outputs/6datasets/MH63/results_1b_8k/evo2/checkpoints/epoch=0-step=4999-consumed_samples=40000.0-last/",
        "model_size": "1b",
        "species": "xiandao63"
    },
    "xiandao97_1b": {
        "name": "xiandao97_1b",
        "path": "/project/training_outputs/6datasets/ZS97/results_1b_8k/evo2/checkpoints/epoch=0-step=4999-consumed_samples=40000.0-last/",
        "model_size": "1b",
        "species": "xiandao97"
    },
    "jingdao_1b": {
        "name": "jingdao_1b",
        "path": "/project/training_outputs/6datasets/nipponbare/results_1b_8k/evo2/checkpoints/epoch=0-step=4999-consumed_samples=40000.0-last/",
        "model_size": "1b",
        "species": "jingdao"
    },
    "xiaomai_1b": {
        "name": "xiaomai_1b",
        "path": "/project/training_outputs/6datasets/wheat/results_1b_8k/evo2/checkpoints/epoch=0-step=4999-consumed_samples=40000.0-last/",
        "model_size": "1b",
        "species": "xiaomai"
    },
    "merged_1b": {
        "name": "merged_1b",
        "path": "/project/training_outputs/6datasets/rice_merged/results_1b_8k/evo2/checkpoints/epoch=0-step=4999-consumed_samples=40000.0-last/",
        "model_size": "1b",
        "species": "merged"
    },
    "pretrained_1b": {
        "name": "pretrained_1b",
        "path": "/project/nemo2_evo2_1b_8k/",
        "model_size": "1b",
        "species": "pretrained"
    }
}

# ======================== Prompt CSV配置 ========================

ALL_PROMPTS = {
    # 花生 - 6种
    "huasheng_cds": {"name": "huasheng_CDS", "path": "/project/prompt/huasheng/huasheng_CDS_prompt.csv", "type": "CDS",
                     "species": "huasheng"},
    "huasheng_exon": {"name": "huasheng_exon", "path": "/project/prompt/huasheng/huasheng_exon_prompt.csv",
                      "type": "exon", "species": "huasheng"},
    "huasheng_intron": {"name": "huasheng_intron", "path": "/project/prompt/huasheng/huasheng_intron_prompt.csv",
                        "type": "introns", "species": "huasheng"},
    "huasheng_utr5": {"name": "huasheng_5UTR", "path": "/project/prompt/huasheng/huasheng_five_prime_UTR_prompt.csv",
                      "type": "five_prime_UTR", "species": "huasheng"},
    "huasheng_utr3": {"name": "huasheng_3UTR", "path": "/project/prompt/huasheng/huasheng_three_prime_UTR_prompt.csv",
                      "type": "three_prime_UTR", "species": "huasheng"},
    "huasheng_mrna": {"name": "huasheng_mRNA", "path": "/project/prompt/huasheng/huasheng_mRNA_prompt.csv",
                      "type": "mRNA", "species": "huasheng"},

    # 籼稻63 - 6种
    "xiandao63_cds": {"name": "xiandao63_CDS", "path": "/project/prompt/xiandao63/xiandao63_CDS_prompt.csv",
                      "type": "CDS", "species": "xiandao63"},
    "xiandao63_exon": {"name": "xiandao63_exon", "path": "/project/prompt/xiandao63/xiandao63_exon_prompt.csv",
                       "type": "exon", "species": "xiandao63"},
    "xiandao63_intron": {"name": "xiandao63_intron", "path": "/project/prompt/xiandao63/xiandao63_intron_prompt.csv",
                         "type": "introns", "species": "xiandao63"},
    "xiandao63_utr5": {"name": "xiandao63_5UTR",
                       "path": "/project/prompt/xiandao63/xiandao63_five_prime_UTR_prompt.csv",
                       "type": "five_prime_UTR", "species": "xiandao63"},
    "xiandao63_utr3": {"name": "xiandao63_3UTR",
                       "path": "/project/prompt/xiandao63/xiandao63_three_prime_UTR_prompt.csv",
                       "type": "three_prime_UTR", "species": "xiandao63"},
    "xiandao63_mrna": {"name": "xiandao63_mRNA", "path": "/project/prompt/xiandao63/xiandao63_mRNA_prompt.csv",
                       "type": "mRNA", "species": "xiandao63"},

    # 籼稻97 - 6种
    "xiandao97_cds": {"name": "xiandao97_CDS", "path": "/project/prompt/xiandao97/xiandao97_CDS_prompt.csv",
                      "type": "CDS", "species": "xiandao97"},
    "xiandao97_exon": {"name": "xiandao97_exon", "path": "/project/prompt/xiandao97/xiandao97_exon_prompt.csv",
                       "type": "exon", "species": "xiandao97"},
    "xiandao97_intron": {"name": "xiandao97_intron", "path": "/project/prompt/xiandao97/xiandao97_intron_prompt.csv",
                         "type": "introns", "species": "xiandao97"},
    "xiandao97_utr5": {"name": "xiandao97_5UTR",
                       "path": "/project/prompt/xiandao97/xiandao97_five_prime_UTR_prompt.csv",
                       "type": "five_prime_UTR", "species": "xiandao97"},
    "xiandao97_utr3": {"name": "xiandao97_3UTR",
                       "path": "/project/prompt/xiandao97/xiandao97_three_prime_UTR_prompt.csv",
                       "type": "three_prime_UTR", "species": "xiandao97"},
    "xiandao97_mrna": {"name": "xiandao97_mRNA", "path": "/project/prompt/xiandao97/xiandao97_mRNA_prompt.csv",
                       "type": "mRNA", "species": "xiandao97"},

    # 粳稻 - 6种
    "jingdao_cds": {"name": "jingdao_CDS", "path": "/project/prompt/jingdao/jingdao_CDS_prompt.csv", "type": "CDS",
                    "species": "jingdao"},
    "jingdao_exon": {"name": "jingdao_exon", "path": "/project/prompt/jingdao/jingdao_exon_prompt.csv", "type": "exon",
                     "species": "jingdao"},
    "jingdao_intron": {"name": "jingdao_intron", "path": "/project/prompt/jingdao/jingdao_intron_prompt.csv",
                       "type": "introns", "species": "jingdao"},
    "jingdao_utr5": {"name": "jingdao_5UTR", "path": "/project/prompt/jingdao/jingdao_five_prime_UTR_prompt.csv",
                     "type": "five_prime_UTR", "species": "jingdao"},
    "jingdao_utr3": {"name": "jingdao_3UTR", "path": "/project/prompt/jingdao/jingdao_three_prime_UTR_prompt.csv",
                     "type": "three_prime_UTR", "species": "jingdao"},
    "jingdao_mrna": {"name": "jingdao_mRNA", "path": "/project/prompt/jingdao/jingdao_mRNA_prompt.csv", "type": "mRNA",
                     "species": "jingdao"},

    # 小麦 - 6种
    "xiaomai_cds": {"name": "xiaomai_CDS", "path": "/project/prompt/xiaomai/xiaomai_CDS_prompt.csv", "type": "CDS",
                    "species": "xiaomai"},
    "xiaomai_exon": {"name": "xiaomai_exon", "path": "/project/prompt/xiaomai/xiaomai_exon_prompt.csv", "type": "exon",
                     "species": "xiaomai"},
    "xiaomai_intron": {"name": "xiaomai_intron", "path": "/project/prompt/xiaomai/xiaomai_intron_prompt.csv",
                       "type": "introns", "species": "xiaomai"},
    "xiaomai_utr5": {"name": "xiaomai_5UTR", "path": "/project/prompt/xiaomai/xiaomai_five_prime_UTR_prompt.csv",
                     "type": "five_prime_UTR", "species": "xiaomai"},
    "xiaomai_utr3": {"name": "xiaomai_3UTR", "path": "/project/prompt/xiaomai/xiaomai_three_prime_UTR_prompt.csv",
                     "type": "three_prime_UTR", "species": "xiaomai"},
    "xiaomai_mrna": {"name": "xiaomai_mRNA", "path": "/project/prompt/xiaomai/xiaomai_mRNA_prompt.csv", "type": "mRNA",
                     "species": "xiaomai"}
}


# ======================== 测试配置 ========================

def generate_transfer_matrix_config():
    """
    完整交叉测试：7模型 × 30prompts = 210个测试
    """
    all_models = [
        "xiandao63_1b", "xiandao97_1b", "jingdao_1b",
        "xiaomai_1b", "huasheng_1b", "merged_1b", "pretrained_1b"
    ]

    all_prompts = [
        # 籼稻63
        "xiandao63_cds", "xiandao63_exon", "xiandao63_intron",
        "xiandao63_utr5", "xiandao63_utr3", "xiandao63_mrna",
        # 籼稻97
        "xiandao97_cds", "xiandao97_exon", "xiandao97_intron",
        "xiandao97_utr5", "xiandao97_utr3", "xiandao97_mrna",
        # 粳稻
        "jingdao_cds", "jingdao_exon", "jingdao_intron",
        "jingdao_utr5", "jingdao_utr3", "jingdao_mrna",
        # 小麦
        "xiaomai_cds", "xiaomai_exon", "xiaomai_intron",
        "xiaomai_utr5", "xiaomai_utr3", "xiaomai_mrna",
        # 花生
        "huasheng_cds", "huasheng_exon", "huasheng_intron",
        "huasheng_utr5", "huasheng_utr3", "huasheng_mrna"
    ]

    test_pairs = []
    for model in all_models:
        for prompt in all_prompts:
            test_pairs.append((model, prompt))

    return test_pairs