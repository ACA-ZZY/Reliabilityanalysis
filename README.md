# Random Field Analysis

Code release for the manuscript:

**Learning Rare Failures: Closed-Loop Surrogate Refinement for Low-Probability Landslide Reliability**

Random Field Analysis implements the computational components used for surrogate-assisted slope reliability analysis under spatially variable geomaterial properties. The release contains the 3D surrogate architecture, checkpoint utilities, sliding-body reconstruction, dual-conditional GED calibration, command-line scripts, pretrained surrogate weights, and fitted conditional-probability parameters.

## Scientific Workflow

The implementation is organized around three connected tasks.

1. Surrogate modelling for random-field slopes

   The surrogate maps voxelized random-field material inputs to two outputs: factor of safety (FOS) and a three-component displacement field. The network is a 3D ResUNet with a shared encoder, an FOS regression branch, and a displacement reconstruction branch.

2. Sliding-body reconstruction

   The displacement output is processed with a stable-zone growth procedure. The method combines two-class displacement clustering, basal stable-region connectivity, and complement-based sliding-body reconstruction to identify potential sliding masses from voxel fields.

3. Conditional reliability calibration

   Surrogate inference errors are represented by a dual-conditional generalized error distribution (GED). The conditioning variables are slope identity and surrogate-predicted FOS. The calibrated model converts deterministic surrogate predictions into conditional failure probabilities.

## Repository Layout

```text
configs/                     YAML configuration files
scripts/                     Command-line entry points
src/random_field_analysis/   Python package
weights/                     Surrogate checkpoints and fitted GED parameters
```

Core modules:

```text
src/random_field_analysis/models/resunet.py              3D ResUNet with spatial attention
src/random_field_analysis/models/checkpoints.py          Checkpoint loading and compatibility helpers
src/random_field_analysis/training/kfold.py              K-fold surrogate training workflow
src/random_field_analysis/slip/stablegrow.py             Sliding-body reconstruction
src/random_field_analysis/reliability/conditional_ged.py Dual-conditional GED calibration
```

Command-line scripts:

```text
scripts/train_proxy.py               Surrogate training
scripts/predict_proxy.py             Surrogate inference
scripts/build_slip_body.py           Sliding-body mask construction
scripts/fit_conditional_ged.py       Conditional GED fitting
scripts/apply_conditional_pfail.py   Conditional failure-probability correction
scripts/convert_legacy_checkpoint.py Legacy checkpoint conversion
```

## Model Architecture

The active surrogate is `ResUNet` with `SpatialAttention3D` and `SpatialAttentionPool3D`.

The encoder extracts multi-scale 3D features through convolution and down-sampling blocks. The displacement branch follows an encoder-decoder structure and reconstructs the three displacement components. The FOS branch fuses encoder-level features and applies spatial-attention pooling before scalar regression.

This implementation uses spatial attention. It does not implement an SEW module.

## Released Weights and Parameters

```text
weights/surrogate/5BUCN.pt
weights/surrogate/scal.txt
weights/kfold/base/fold_1/fold_1UCN.pt
weights/kfold/refinement/fold_1/fold_1UCN.pt
weights/conditional_ged/ged_analysis_all_folds_by_slope.txt
weights/conditional_ged/fold_1/Verify/slope_*/ged_params.txt
```

The conditional GED directory contains slope-wise calibration parameters for fold 1. The surrogate checkpoint loader is implemented in `src/random_field_analysis/models/checkpoints.py`.

## Installation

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
python -m pip install -e ".[train]"
```

## Entry Points

Show command options:

```bash
python scripts/train_proxy.py --help
python scripts/predict_proxy.py --help
python scripts/build_slip_body.py --help
python scripts/fit_conditional_ged.py --help
python scripts/apply_conditional_pfail.py --help
```

Run surrogate inference:

```bash
python scripts/predict_proxy.py \
  --checkpoint weights/surrogate/5BUCN.pt \
  --input <input-npy> \
  --output outputs/predictions \
  --device cpu
```

Build a sliding-body mask:

```bash
python scripts/build_slip_body.py --config configs/slip_body.yaml
```

Fit conditional GED parameters:

```bash
python scripts/fit_conditional_ged.py --config configs/conditional_ged.yaml
```

Apply conditional failure-probability correction:

```bash
python scripts/apply_conditional_pfail.py --config configs/surrogate_sus.yaml
```

## Configuration

The YAML files in `configs/` define the default paths and numerical settings for each workflow component.

```text
configs/proxy_train.yaml       Surrogate training configuration
configs/slip_body.yaml         Sliding-body reconstruction configuration
configs/conditional_ged.yaml   GED fitting configuration
configs/surrogate_sus.yaml     Conditional failure-probability correction configuration
```

## Datasets
https://zenodo.org/records/21181909?preview=1. <img width="468" height="22" alt="image" src="https://github.com/user-attachments/assets/c0463fcb-b071-4d52-96c5-ed5d300c2528" />


