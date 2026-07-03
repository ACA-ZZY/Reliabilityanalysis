# Random Field Analysis

Code and lightweight reproduction assets for the manuscript:

**Learning Rare Failures: Closed-Loop Surrogate Refinement for Low-Probability Landslide Reliability**

This repository organizes the computational workflow used for random-field slope reliability analysis. It includes the attention-enhanced 3D surrogate model, sliding-body reconstruction utilities, dual-conditional generalized-error-distribution (GED) calibration, pretrained weights, fitted probability parameters, and scripts for regenerating the bundled summary tables and figures.

The finite-element database is not bundled. The repository is intended as a public, code-first reproduction package: users can inspect the implementation, run smoke tests, regenerate archived summaries, use the supplied weights, and rerun training or calibration when the required local data are available.

## Method Overview

The workflow follows four main stages.

1. Random-field slope data generation

   Three-dimensional random fields are used to represent spatial variability in cohesion and friction angle. The manuscript data were generated for ten slope geometries using Karhunen-Loeve expansion, Latin hypercube sampling, and finite-element strength reduction analysis. The original finite-element outputs are treated as external data in this repository.

2. Attention-enhanced surrogate modelling

   The surrogate is a 3D ResUNet with a shared encoder and two output branches. The FOS branch predicts the factor of safety, while the displacement branch reconstructs the three-component displacement field. Spatial attention modules are used in both the displacement pathway and the FOS feature pooling pathway.

3. Rare-event refinement and sliding-body identification

   The surrogate can be coupled with subset-simulation candidates to identify rare low-FOS samples for model refinement. Displacement fields are also processed using a stable-zone growth procedure that combines two-class displacement clustering, basal stable-region connectivity, and complement-based sliding-body reconstruction.

4. Dual-conditional probability calibration

   Surrogate inference errors are modelled with a dual-conditional GED. The conditioning variables are slope identity and surrogate-predicted FOS. The fitted model converts deterministic surrogate outputs into calibrated failure probabilities and supports confidence-aware reliability estimation.

## Repository Layout

```text
configs/                     YAML configuration files
scripts/                     Command-line entry points
src/random_field_analysis/   Python package
source_data/                 Archived CSV inputs for lightweight reproduction
weights/                     Pretrained surrogate weights and fitted GED parameters
outputs/                     Regenerated summary tables, figures, and report
tests/                       Smoke tests for model, slip, and reliability modules
```

Important modules:

```text
src/random_field_analysis/models/resunet.py              3D ResUNet with spatial attention
src/random_field_analysis/training/kfold.py              10-fold surrogate training loop
src/random_field_analysis/slip/stablegrow.py             Sliding-body reconstruction
src/random_field_analysis/reliability/conditional_ged.py Dual-conditional GED calibration
```

## Installation

Clone the repository and create a Python environment:

```bash
git clone <repository-url>
cd random_field_analysis
python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# Linux/macOS
source .venv/bin/activate
```

Install the package:

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[test]"
```

For training or GPU inference, install the training extras:

```bash
python -m pip install -e ".[train,test]"
```

If the repository is published with Git LFS, fetch the large weight and figure files after cloning:

```bash
git lfs install
git lfs pull
```

## Quick Reproduction

Run smoke tests:

```bash
python -m pytest -q
```

Regenerate the lightweight reproduction outputs:

```bash
python scripts/reproduce_paper.py
```

This writes:

```text
outputs/reproduction_report.md
outputs/source_manifest.csv
outputs/tables/*.csv
outputs/figures/*.png
```

The bundled lightweight run regenerates manuscript-level summary tables and diagnostic figures from archived CSV outputs. It does not rerun finite-element simulations, full neural-network training, or the raw high-volume workflow.

## Data Layout for Full Runs

The training scripts expect external data under:

```text
data/external/datasets/Input/*.npy
data/external/datasets/Label/*.npy
data/external/datasets/Fs.txt
```

Input files contain voxelized random-field material parameters. Label files contain voxelized displacement fields. `Fs.txt` stores the corresponding FOS values in dataset order.

External files are intentionally ignored by Git:

```text
data/external/
*.npy
*.npz
*.odb
*.inp
*.sta
*.msg
*.dat
```

## Common Commands

Train the surrogate with the default 10-fold configuration:

```bash
python scripts/train_proxy.py --config configs/proxy_train.yaml
```

Run surrogate inference for one input sample:

```bash
python scripts/predict_proxy.py \
  --checkpoint weights/surrogate/5BUCN.pt \
  --input data/external/datasets/Input/<sample>.npy \
  --output outputs/predictions \
  --device cpu
```

Fit the dual-conditional GED model for one fold:

```bash
python scripts/fit_conditional_ged.py --config configs/conditional_ged.yaml
```

Apply fitted GED calibration to surrogate candidates:

```bash
python scripts/apply_conditional_pfail.py --config configs/surrogate_sus.yaml
```

Build a sliding-body mask from a predicted displacement field:

```bash
python scripts/build_slip_body.py --config configs/slip_body.yaml
```

## Reproduced Summary Values

The lightweight reproduction report currently regenerates:

```text
Surrogate FOS MAE: 0.03204 for the archived 2-TDUNet summary.
FE/proxy validation: 4572 valid pairs out of 5000, FS MAE = 0.06039.
10-fold displacement validation: rmse_vec = 0.01730 for the archived ALL row.
Sliding-body K=2 summary: body Dice = 0.84675, body IoU = 0.74103.
Sliding-body log-volume variance: 81.75% attributed to slope angle.
```

Some archived reliability values are below the resolved probability range and are retained as diagnostic lower-bound summaries rather than direct finite-element probability estimates.

## Weights and Calibration Files

The repository contains:

```text
weights/surrogate/5BUCN.pt
weights/surrogate/scal.txt
weights/kfold/base/fold_*/fold_*UCN.pt
weights/kfold/refinement/fold_*/fold_*UCN.pt
weights/conditional_ged/fold_*/Verify/slope_*/ged_params.txt
```

Legacy checkpoints are loaded through compatibility helpers in `src/random_field_analysis/models/checkpoints.py`. Only use legacy pickle loading for checkpoints that come from a trusted source.

## Scope and Limitations

This release is designed for public inspection and lightweight reproduction. It includes source code, pretrained weights, fitted probability parameters, and archived summary data. It does not include the full finite-element project files, raw simulation database, or complete high-volume training archive.

To reproduce the complete workflow from first principles, users must provide the finite-element data and voxelized datasets described above, then rerun training, subset-simulation candidate generation, GED fitting, and post-processing.