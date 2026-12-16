# HCNet

**Transcriptomic pseudo-images and Mean Teacher learning for hepatocellular carcinoma prognosis**

HCNet maps a tumor expression profile to a shared gene layout, trains a student network with a focal classification loss and an EMA teacher, and exports a continuous score for survival analysis. This repository provides a runnable **reference implementation** and an audit of archived development partitions. It is intended for research.


## What can be reproduced

| Resource | Scope |
|---|---|
| Synthetic example | Generates source matrices, joins clinical records, prepares images, trains a model, reloads the best checkpoint and evaluates classification and survival. |
| Archived development assignments | The supplied hash table covers 770 profile keys across 539 training, 154 validation and 77 internal test records. It contains no expression values, labels, survival times or patient names. Public accessions can be linked to these hashes. |
| TCGA analysis | A separate R script reruns the paired AUC and optimism analyses from the corresponding local row-level clinical score archive. |
| Reconstructed workflow | The training loop, incomplete-coverage policy, ablation controls and optional comparator grids implement documented methods and explicit assumptions. Exact numerical replication of the manuscript remains unverified. |

Original training matrices, the final ordered gene manifest, training logs and original checkpoint are unavailable in this release. The archive audit identified three known technical replicate pairs and unverified event coding in GSE54236. The available saved classifications and score AUCs differ from the Figure 2 reference in all five groups. Do not substitute the archived predictions for the figure-generating run. [See the audit notes](docs/archive.md).

## Quick start

Use a 64-bit Python 3.11 environment. Extract the release or work from the directory that contains this README. The CPU example needs no patient data, remote database access or GPU.

```sh
python -m venv .venv
```

Activate the environment using the command for your shell.

| Shell | Command |
|---|---|
| Windows PowerShell | `.\.venv\Scripts\Activate.ps1` |
| Windows Command Prompt | `.venv\Scripts\activate.bat` |
| macOS or Linux | `source .venv/bin/activate` |

```sh
python -m pip install -r requirements.txt
python -m unittest -v test_reference
python demo.py --out ../hcnet-demo-python --python-only
```

The pinned direct dependencies describe the tested example environment. Load only trusted checkpoints. For a platform-specific build consult [PyTorch installation](https://pytorch.org/get-started/locally/). Capture package versions for any other environment and run the checks before using it.

For the survival analysis, install R and ensure the **survival** package is available. At the R console, run `install.packages("survival")` if needed. Then run the complete example in a fresh output directory.

```sh
python demo.py --out ../hcnet-demo
```

If Rscript is not on PATH, give the full path. For example, on Windows:

```powershell
python demo.py --out ../hcnet-demo --rscript "C:/Program Files/R/R-4.6.1/bin/Rscript.exe"
```

The example simulates 184 profiles from four sources with a 1,237-gene layout. It fits two epochs, reloads the selected checkpoint and checks that the exported predictions are identical. Expected completion is `PASS: simulated data only. These are not manuscript results.`

Inspect `classification/classification.tsv`, `survival/metrics.tsv`, `survival/cox.tsv` and `survival/km.pdf`. The file `commands.json` records the commands executed. The optional benchmark step in the demo checks inputs only. [Validation record](docs/verification.md).

## Run with study data

Keep study files in a separate, access-controlled directory. The commands below assume the repository root as the working directory. Each input is a UTF-8 TSV with a header. Paths are examples. Use `python SCRIPT.py --help` to inspect options.

### 1. Curate tumor profiles and clinical records

Obtain the seven GEO series [GSE14520](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE14520), [GSE27150](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE27150), [GSE144269](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE144269), [GSE76427](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE76427), [GSE54236](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE54236), [GSE116174](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE116174) and [GSE10141](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE10141), plus [E-TABM-36](https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-TABM-36). E-TABM-36 contributes 39 tumor profiles with its own follow-up. The external evaluation cohorts are [TCGA-LIHC](https://portal.gdc.cancer.gov/projects/TCGA-LIHC) and ICGC LIRI-JP. Follow each source's data-use terms.

Match the GSM accession or array-file stem to the source clinical record, curate tumor eligibility, and verify outcome units and patient-level identifiers. No adjacent non-tumor tissue is a standalone input. GSE27150 includes a paired tumor-to-nontumor log2 ratio. The ratio measures a different quantity from absolute abundance.

Prepare `clinical.tsv` using the [full field definitions](docs/pipeline.md). Each measurement column must match exactly one clinical record. If the historical archive is available, [archive.py](docs/archive.md) checks that development files match the saved split keys and can recover a private clinical manifest.

### 2. Map features to genes and build the input tensor

The [expression guide](docs/expression.md) specifies `sources.tsv`, source matrices, probe maps, optional Affymetrix CEL preparation with `rma.R`, gene length requirements and ambiguity handling. Use the same GRCh38 annotation release across platforms and the gene layout. Never apply a second logarithm to RMA or a supplied log2 ratio.

```sh
python prepare_expression.py --manifest input/sources.tsv --out mapped
python build_inputs.py --expression mapped/expression.tsv --clinical input/clinical.tsv --genes input/genes.tsv --layout listed --split fixed --combat numpy --out prepared
```

- `--layout listed` takes the exact ordered `gene_id` list. `--layout genius` reconstructs an order from `gene_id`, `chromosome` and `start` following the published [GENIUS](https://pmc.ncbi.nlm.nih.gov/articles/PMC10479962/) chromosome sequence. It does not recalculate a Hi-C contact matrix. Each row contains 100 positions.
- `--split fixed` respects supplied partitions. `--split grouped --seed 42` generates a new outcome-stratified patient split. Cross-partition patient overlap and unverified labels stop the normal workflow.
- After splitting, ComBat and per-gene standardization are fit independently within train, validation and internal test. **Internal evaluation profiles contribute to their own preprocessing parameters.** The external cohorts use training means and SDs without additional ComBat. Source-level array normalization may span internal partitions.
- `--combat numpy` uses a reconstructed parametric algorithm. `--combat sva` calls R/Bioconductor **sva** on eligible blocks. `--combat none` is a sensitivity analysis. Check every skipped gene block, the batch definition and the reference set in [preprocessing details](docs/pipeline.md).
- Missing values are encoded as zero after scaling. The independent audit mask identifies missing inputs but is not a model channel. Review `cohort_coverage.tsv`, `parameters.tsv`, `split_counts.tsv` and `repeated_profiles.tsv` before training.

### 3. Train and reload the selected checkpoint

The class weights in this example are illustrative. The reported scalar focal alpha of 0.25 does not establish the archived two-class weight mapping. Pass both weights explicitly.

```sh
python train.py --data prepared --out runs/full --seed 42 --device cpu --alpha0 0.75 --alpha1 0.25
python train.py --data prepared --checkpoint runs/full/best.pt --out runs/replay --device cpu
```

| Setting | Reference run |
|---|---|
| Student / teacher | Weak / strong augmentation, EMA decay 0.999 |
| CNN | 32, 64, 128 channels. Kernels 7, 5, 3 with initial stride 2. Attention reduction 16, dropout 0.3 |
| Objective | Focal gamma 2.0 plus consistency weight 1.0 times mean squared error on stage-three feature maps before global pooling. No explicit spatial alignment. |
| Optimization | AdamW, initial learning rate 0.0001, cosine annealing, batch size 32, maximum 200 epochs |
| Selection | Highest validation Harrell C-index, patience 20 epochs. Only training rows contribute gradient updates. |
| Randomness | Main seed 42. Additional example seeds 44, 46 and 2026. |

Training writes `history.tsv`, `best.pt`, `training.json` and `predictions.tsv`. The [training guide](docs/training.md) distinguishes manuscript settings from reconstructed implementation details.

Inspect `score_checks.tsv` before interpreting performance. It reports input magnitudes and score distributions by source. [The scale stress test](docs/verification.md#scale-sensitivity-check) demonstrates how mismatched abundance units can lead to nearly constant external predictions.

### 4. Evaluate classification and survival separately

The supervised label is 1 for observed death and 0 for survival at last contact. The focal objective has no time cutoff and does not model censoring. The class-1 softmax score ranks patients. It is not a calibrated fixed-horizon mortality probability.

```sh
python evaluate.py --predictions runs/full/predictions.tsv --rule cohort-median --out runs/classification
Rscript survival_analysis.R runs/full/predictions.tsv runs/survival 500
```

The classification rule above is illustrative. Choose the operating rule before evaluation and retain the threshold log. `recorded`, `fixed`, `train-youden` and `cohort-median` are supported. A published confusion matrix alone cannot identify the original threshold. [Classification and paired comparisons](docs/classification.md).

The R analysis uses verified OS times and right-censoring indicators. It reports event counts, exclusions, C-index, Kaplan–Meier curves, numbers at risk, log-rank tests, score-only and optional stage-adjusted Cox regression, and IPCW AUC at 36 and 60 months. KM grouping uses the within-set median among eligible observations. Unsupported time horizons return NA. [Survival analysis](docs/survival.md).

## Additional analyses

| Question | Code and documentation |
|---|---|
| How were archived samples linked and split? | [archive.py](archive.py) and [split audit](docs/archive.md) |
| Do saved predictions match Figure 2? | [audit_archive.py](audit_archive.py) and [classification checks](docs/verification.md) |
| Does performance depend on gene order, augmentation or the data split? | [experiments.py](experiments.py) with [repeated runs, ablations and held-out datasets](docs/experiments.md) |
| How are elastic-net Cox and random survival forests fit? | [benchmarks.R](benchmarks.R) with [optional tuning grids](docs/benchmarks.md) |
| How is the incremental performance of stage plus score assessed? | [tcga_validation.R](tcga_validation.R) with [paired bootstrap and optimism correction](docs/experiments.md) |

The package does not supply the original Nault score implementation, all historical comparator models, final publication artwork or an automated downloader. The score-generation run behind each published result must be verified independently. Never publish raw clinical files, patient-level predictions, access credentials or private execution logs.
