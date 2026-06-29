# iGRLDTI Adapted Baseline

This repository is an adapted baseline version of iGRLDTI for DTI benchmark
reproduction. It is based on the released implementation of:

> iGRLDTI: An Improved Graph Representation Learning Method for Predicting
> Drug-Target Interactions over Heterogeneous Biological Information Network.

The goal of this version is not to redesign iGRLDTI. It keeps the original
NDLS + DNN embedding + GBDT pipeline, while making the runner easier to use on
NASNet-style DrugBank/BioSNAP/BindingDB benchmark files and stricter evaluation
splits.

## What Changed

- Added command-line options for dataset path, split protocol, graph scope,
  classifier backend, GBDT preset, seeds, CUDA device, and output directory.
- Added fold-level metrics, summary metrics, and timing logs.
- Added support for NASNet-style benchmark directories.
- Added CV1/CV2/CV3-style split protocols for adapted baseline evaluation.
- Kept the original iGRLDTI model flow and GBDT paper parameters available.

This adapted version should be cited or described as a reproduction/adaptation,
not as the original authors' official release.

## Data Format

Dataset files are not included in this adapted repository. The reported adapted
checks use NASNet-style benchmark directories, for example:

```text
/path/to/NASNet-DTI/data/DrugBank
/path/to/NASNet-DTI/data/biosnap
/path/to/NASNet-DTI/data/bindingdb
```

Each dataset directory should contain:

```text
Allnode_DrPr.csv
AllNodeAttribute_DrPr.csv
DrPrNum_DrPr.csv
AllNegative_DrPr.csv
```

`DrPrNum_Drpr.csv` is also accepted for compatibility with existing NASNet-style
files.

Expected meanings:

- `Allnode_DrPr.csv`: all drug and target nodes.
- `AllNodeAttribute_DrPr.csv`: node feature matrix. A leading node-id column is
  accepted and removed when detected.
- `DrPrNum_DrPr.csv`: positive drug-target interaction pairs.
- `AllNegative_DrPr.csv`: candidate negative drug-target pairs.

The current reader has been checked on NASNet-style DrugBank, BioSNAP, and
BindingDB directories. BindingDB uses `DrPrNum_Drpr.csv`; this filename variant
is accepted.

## Environment

The original iGRLDTI code was tested with Python 3.6-era dependencies. This
adapted version is currently run in a local conda environment recorded in:

```text
env.yaml
```

Typical dependencies include PyTorch, numpy, pandas, scipy, and scikit-learn.

## Usage

Run from the repository root:

```bash
python src/main.py \
  --dataset-dir /path/to/NASNet-DTI/data/DrugBank \
  --split cv3 \
  --graph-scope train \
  --folds 2 \
  --classifier hist-gbdt \
  --gbdt-preset paper \
  --gpu-id 0
```

The default output directory is:

```text
results/<dataset>/<split>/<graph-scope>/
```

The runner writes:

- `*_metrics.csv`: per-fold metrics.
- `*_metric_summary.csv`: cross-fold mean and standard deviation.
- `*_timings.csv`: coarse runtime breakdown.

Result CSV files are generated artifacts and are not required for using the
code. For a clean public repository, prefer reporting selected summary tables in
the README or a separate results document.

## Split Protocols

```text
official  Random pair-level CV, close to the released-code protocol.
cv1       Random pair-level CV on the adapted dataset.
cv2       Cold-drug CV: test drugs are unseen in training pairs.
cv3       Cold-target CV: test targets are unseen in training pairs.
```

## Graph Scope

```text
full   Build graph embeddings with all positive DTI edges.
train  Build graph embeddings per fold using only train positive DTI edges.
```

For fair cold-start adapted baselines, prefer:

```text
--split cv2 --graph-scope train
--split cv3 --graph-scope train
```

`full` is mainly useful for reproducing the transductive style of the original
protocol and for diagnosing protocol differences.

## Classifier And GBDT Presets

The original iGRLDTI GBDT setting is:

```text
n_estimators = 499
max_depth    = 7
subsample    = 0.85
```

This is available as the default preset:

```bash
--gbdt-preset paper
```

For smoke tests and quick protocol checks:

```bash
--gbdt-preset fast
```

which uses:

```text
estimators/max_iter = 100
depth               = 3
```

The classifier backend can be selected with:

```bash
--classifier gbdt       # original sklearn GradientBoostingClassifier
--classifier hist-gbdt  # faster sklearn HistGradientBoostingClassifier
```

When reporting adapted results, state both the classifier backend and the GBDT
preset.

## Preliminary DrugBank Check

The following results are 2-fold sanity checks on NASNet-style DrugBank with
`--graph-scope train`, `--classifier hist-gbdt`, and `--gbdt-preset paper`.
They are intended to verify the adapted protocol before larger runs.

| Split | Setting | AUC | AUPR | F1 | Accuracy | Observation |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| CV2 | cold drug | 0.5904 +/- 0.0000 | 0.6087 +/- 0.0001 | 0.0006 +/- 0.0001 | 0.5002 +/- 0.0050 | Almost no positive predictions |
| CV3 | cold target | 0.5988 +/- 0.0055 | 0.6508 +/- 0.0044 | 0.4707 +/- 0.0024 | 0.5985 +/- 0.0033 | Weak but usable signal |

These preliminary results suggest that the original pair-level high-score
protocol is substantially easier than strict cold-start evaluation.

BioSNAP and BindingDB have passed dataset validation and small CV2/CV3 smoke
tests with reduced `k1` and pair count settings. Full paper-preset benchmark
runs should be reported separately.

## Reproduction Notes

- The official released-code reproduction should be reported separately from
  adapted benchmark results.
- The adapted runner preserves the original iGRLDTI learning procedure and only
  changes dataset loading, split control, logging, and evaluation bookkeeping.
- NASNet-specific multi-relation files such as `drug_edge.csv` and
  `prot_edge.csv` are not used in this iGRLDTI adapted baseline.

## Original Contact

The original README listed BoWei Zhao as contact for the released iGRLDTI code:
`stevejobwes@gmail.com`.
