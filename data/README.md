# Gene Datasets

This directory holds reference genome CDS files used by Cau-evo2.

Due to file size, raw FASTA files are **not included in this repository**.  
Download them from [Ensembl Plants Release 61](https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-61/fasta/)
using the script below, or access them directly via the [Cau-evo2 web platform](https://cau-evo2.shennong.cc/).

## Included Species

### *Oryza sativa* — 16 accessions

| Accession | Reference Genome |
|-----------|-----------------|
| IRGSP-1.0 | Standard Japonica |
| arc | Os117425RS1 |
| azucena | AzucenaRS1 |
| chaomeo | Os132278RS1 |
| gobolsailbalam | Os132424RS1 |
| ir64 | OsIR64RS1 |
| ketannangka | Os128077RS1 |
| khaoyaiguang | Os127518RS1 |
| larhammugad | Os125619RS1 |
| lima | Os127564RS1 |
| liuxu | Os125827RS1 |
| mh63 | MH63RS2 |
| n22 | OsN22RS2 |
| natelboro | Os127652RS1 |
| pr106 | Os127742RS1 |
| zs97 | ZS97RS3 |

### *Triticum aestivum* — 20 accessions

| Accession | Reference Genome |
|-----------|-----------------|
| IWGSC | IWGSC (standard) |
| alchemy | GCA951799155v1 |
| arinalfor | PGSBv2.1 |
| cadenza | EIv1.1 |
| claire | EIv1.1 |
| jagger | PGSBv2.1 |
| julius | PGSBv2.1 |
| kariega | Tae_Kariega_v1 |
| lancer | PGSBv2.1 |
| landmark | PGSBv2.1 |
| mace | PGSBv2.1 |
| mattis | PGSBv2.1 |
| norin61 | PGSBv2.1 |
| paragon | GCA949126075v1 |
| refseqv2 | IWGSC_RefSeq_v2.1 |
| renan | Triticum_aestivum_Renan_v2.1 |
| robigus | EIv1.1 |
| stanley | PGSBv2.2 |
| weebil | WeebilV1 |

## Download

```bash
bash scripts/download_data.sh
```

This script downloads and preprocesses all 36 CDS datasets (~50–60 MB each).
