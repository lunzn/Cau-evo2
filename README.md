# Cau-evo2: An Integrated Software System for Crop Genomic Element Generation and Analysis

<p align="center">
  <img src="docs/images/logo.png" alt="Cau-evo2 Logo" width="200"/>
</p>

<p align="center">
  <a href="https://github.com/lunzn/Cau-evo2/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"/></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.8%2B-brightgreen.svg" alt="Python 3.8+"/></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg" alt="PyTorch 2.0+"/></a>
  <img src="https://img.shields.io/badge/CUDA-11.8%2B-green.svg" alt="CUDA 11.8+"/>
  <a href="https://cau-evo2.shennong.cc/"><img src="https://img.shields.io/badge/Web-Live%20Demo-blueviolet.svg" alt="Web Demo"/></a>
</p>

<p align="center">
  <b>🌾 Online Platform: <a href="https://cau-evo2.shennong.cc/">https://cau-evo2.shennong.cc/</a></b>
</p>

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Fine-tuned Models](#fine-tuned-models)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Fine-tuning Pipeline](#fine-tuning-pipeline)
- [Evaluation Framework](#evaluation-framework)
- [Web Application](#web-application)
- [Dataset](#dataset)
- [Results](#results)
- [Citation](#citation)
- [License](#license)

---

## Overview

**Cau-evo2** (China Agricultural University Evo2) is an open-source SaaS platform that adapts the [Evo2](https://github.com/evo-design/evo) genomic foundation model for crop-specific DNA sequence generation. Built on the NVIDIA BioNeMo Framework (v2.6), it provides:

1. **Fine-tuned model weights** for six agriculturally important crop species across six genomic element types (CDS, Exon, Intron, 5′UTR, 3′UTR, mRNA).
2. **A standardized evaluation framework** with five complementary metrics.
3. **Three downstream application modules**: CDS completion, promoter extension, and intron insertion with splice site validation.
4. **A browser-accessible web interface** — no installation required for end users.

> **Key result**: The 1B fine-tuned model surpasses the 7B pre-trained baseline in crop-specific sequence generation (62.76% vs. 62.17% average sequence similarity), providing a computationally efficient solution for resource-limited research groups.

---

## Features

| Module | Description |
|--------|-------------|
| 🧬 **Gene Datasets** | Browse and download 36 curated CDS datasets for 6 crop species |
| ⚙️ **CDS Completion** | Reconstruct full-length coding sequences from partial inputs with frame/stop-codon validation |
| 🌱 **Promoter Extension** | Generate upstream regulatory regions with GC-content and ORF filters |
| 🔗 **Intron Insertion** | Produce candidate introns enforcing GT-AG splice sites and species-specific length constraints |
| 📊 **Sequence Analysis** | Compute similarity, alignment score, log-probability difference, and perplexity |

---

## Architecture

Cau-evo2 follows a three-layer design:

```
┌─────────────────────────────────────────────────────────────┐
│  PRESENTATION LAYER  (Vue 3 Web Interface)                  │
│  Gene Datasets │ DNA Generation │ Sequence Analysis          │
├─────────────────────────────────────────────────────────────┤
│  API LAYER  (Django REST Framework)                         │
│  Dataset API │ Generation Task API │ Analysis API            │
├─────────────────────────────────────────────────────────────┤
│  LOGIC LAYER  (Business Logic + FastAPI Inference Service)  │
│  BioNeMo Evo2 Model Inference │ Post-processing Validators  │
├─────────────────────────────────────────────────────────────┤
│  DATA LAYER                                                  │
│  Gene FASTA/GFF3 Files │ Fine-tuned Model Checkpoints       │
└─────────────────────────────────────────────────────────────┘
```

---

## Fine-tuned Models

Fine-tuned weights are available for the **1B parameter** configuration. The **7B model** is available upon request from the corresponding author due to file size constraints.

| Species | Common Name | ∆ Similarity (1B) | Download |
|---------|-------------|-------------------|----------|
| *Oryza sativa* Indica 63 | Indica rice 63 | +0.08 pp | [HuggingFace 🤗](#) |
| *Oryza sativa* Indica 97 | Indica rice 97 | +0.27 pp | [HuggingFace 🤗](#) |
| *Oryza sativa* Japonica | Japonica rice | +0.16 pp | [HuggingFace 🤗](#) |
| *Triticum aestivum* | Wheat | −0.17 pp | [HuggingFace 🤗](#) |
| *Arachis hypogaea* | Peanut | **+1.52 pp** | [HuggingFace 🤗](https://huggingface.co/LUNZN/Cau-evo2-peanut-1b) |
| *Solanum tuberosum* | Potato | **+1.43 pp** | [HuggingFace 🤗](#) |

> ∆ = fine-tuned minus pre-trained baseline. Negative values reflect marginal fluctuation for well-represented species.

**Archived version with DOI**: [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)

---

## Installation

### Prerequisites

- Linux (Ubuntu 20.04+ recommended)
- Python 3.8+
- CUDA 11.8+ with an NVIDIA GPU (required for fine-tuning and local inference)
- [NVIDIA BioNeMo Framework v2.6+](https://docs.nvidia.com/bionemo-framework/latest/)

### Option 1: Conda (Recommended)

```bash
git clone https://github.com/lunzn/Cau-evo2.git
cd Cau-evo2
conda env create -f environment.yaml
conda activate cau-evo2
```

### Option 2: pip

```bash
git clone https://github.com/lunzn/Cau-evo2.git
cd Cau-evo2
pip install -r requirements.txt
```

### Option 3: Docker

```bash
git clone https://github.com/lunzn/Cau-evo2.git
cd Cau-evo2
docker compose up --build
```

The web application will be available at `http://localhost:8080`.

---

## Quick Start

### Use the Online Platform (No Installation)

Visit **[https://cau-evo2.shennong.cc/](https://cau-evo2.shennong.cc/)** in any modern browser.  
Recommended: Chrome ≥ 90, Edge ≥ 90, Firefox ≥ 88.

### CDS Completion (Command Line)

```python
from inference.cds_completion import CDSCompletionModule

module = CDSCompletionModule(
    model_path="path/to/finetuned-1b-rice-japonica",
    species="oryza_sativa_japonica"
)

# Input: partial CDS starting with ATG (typically first half of CDS)
result = module.complete(
    seed_sequence="ATGGGCAAGTTCGATACCATCGTCGAC...",
    n_candidates=5,
    max_new_tokens=512
)

for candidate in result.candidates:
    print(f"Sequence: {candidate.sequence}")
    print(f"Valid: {candidate.is_valid}  |  Length: {len(candidate.sequence)} bp")
```

### Promoter Extension (Command Line)

```python
from inference.promoter_extension import PromoterExtensionModule

module = PromoterExtensionModule(
    model_path="path/to/finetuned-1b-wheat",
    species="triticum_aestivum"
)

result = module.extend(
    core_promoter="TATAATGCGTACGTAGCTAG...",  # 50–200 bp core promoter
    extension_length=300
)
print(result.extended_sequence)
```

### Intron Insertion (Command Line)

```python
from inference.intron_insertion import IntronInsertionModule

module = IntronInsertionModule(
    model_path="path/to/finetuned-1b-potato",
    species="solanum_tuberosum"
)

result = module.insert(
    exon_5prime="ATGCGATCGATCG...",
    exon_3prime="TAGCGATCGATCG...",
    n_candidates=3
)

for intron in result.candidates:
    print(f"Splice sites: {intron.donor_site}...{intron.acceptor_site}")
    print(f"GT-AG valid: {intron.splice_site_valid}  |  Length: {len(intron.sequence)} bp")
```

---

## Fine-tuning Pipeline

### Data Preparation

Reference genomes are obtained from [Ensembl Plants Release 61](https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-61/fasta/).

```bash
# Download and preprocess reference genome
python finetune/prepare_data.py \
    --species oryza_sativa_japonica \
    --genome_fasta data/raw/oryza_sativa_japonica.fa \
    --output_dir data/processed/oryza_sativa_japonica \
    --train_ratio 0.85 \
    --val_ratio 0.10 \
    --seed 12342
```

### Fine-tuning (1B Model)

```bash
python finetune/train_evo2.py \
    --config configs/finetune_1b_japonica.yaml \
    --pretrained_checkpoint path/to/evo2-1b-pretrained \
    --output_dir checkpoints/japonica-1b \
    --num_gpus 4
```

Key hyperparameters (see `configs/` for full YAML files):

| Parameter | 1B Model | 7B Model |
|-----------|----------|----------|
| Training Steps | 7,000 | 28,000 |
| Peak LR | 1.5 × 10⁻⁵ | 2.5 × 10⁻⁵ |
| Global Batch Size | 16 | 4 |
| Sequence Length | 8,192 bp | 8,192 bp |
| Hardware | 4 × H800 | 4 × H800 |

---

## Evaluation Framework

```bash
python evaluation/evaluate.py \
    --model_path checkpoints/japonica-1b \
    --species oryza_sativa_japonica \
    --element_type CDS \
    --n_eval 50 \
    --output_dir results/
```

Five metrics are reported:

| Metric | Description |
|--------|-------------|
| Perplexity Gen | Generation uncertainty (lower = better) |
| Perplexity Ref | Model fitness to real sequences (lower = better) |
| ∆ Score | Log-probability gap between generated and reference |
| Similarity (%) | Nucleotide identity at non-gap positions |
| Alignment Score | Needleman-Wunsch absolute match count |

---

## Web Application

The web application is built with **Vue 3** (frontend) + **Django REST Framework** (backend API) + **FastAPI** (model inference service).

### Local Deployment

```bash
# Backend
cd backend
pip install -r requirements.txt
python manage.py migrate
python manage.py runserver 0.0.0.0:8000

# Inference service
cd inference_service
uvicorn app:app --host 0.0.0.0 --port 8001

# Frontend
cd frontend
npm install
npm run serve
```

### Docker Compose (Recommended for Deployment)

```bash
docker compose up --build -d
```

---

## Dataset

The platform includes 36 curated CDS datasets:

- **Oryza sativa** (16 accessions): IRGSP-1.0, ir64, ketannangka, mh63, zs97, and more
- **Triticum aestivum** (20 accessions): IWGSC, arinalfor, cadenza, jagger, kariega, and more

Raw reference genomes are publicly available from Ensembl Plants Release 61. See `data/README.md` for download instructions and checksums.

---

## Results

The 1B fine-tuned model surpasses the 7B pre-trained baseline:

| Model | Avg. Similarity | Avg. Perplexity Gen |
|-------|----------------|----------------------|
| Pre-trained 1B | 62.21% | 3.89 |
| **Fine-tuned 1B** | **62.76%** | **3.60** |
| Pre-trained 7B | 62.17% | 3.62 |
| Fine-tuned 7B | 62.66% | 3.52 |

Best fine-tuning gains by species: *Arachis hypogaea* (+1.52 pp), *Solanum tuberosum* (+1.43 pp).

---

## Citation

If you use Cau-evo2 in your research, please cite:

```bibtex
@article{liu2026cauevo2,
  title     = {Cau-evo2: an integrated software system for crop genomic element generation and analysis},
  author    = {Liu, Longzheng and Ding, Kaifeng and He, Manman and Wang, Yaojun},
  journal   = {BMC Bioinformatics},
  year      = {2026},
  publisher = {BioMed Central}
}
```

---

## Contact

- Corresponding author: Yaojun Wang (wangyaojun@cau.edu.cn)
- College of Information and Electrical Engineering, China Agricultural University, Beijing 100083, China

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

The pre-trained Evo2 model weights are subject to the original [Evo2 license](https://github.com/evo-design/evo). Fine-tuned weights derived from Evo2 are provided for academic use; please review the upstream license before commercial use.
