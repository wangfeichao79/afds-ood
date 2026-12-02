# AFDS: Activation Fluctuation-Driven Scaling for Out-of-Distribution Detection in Medical Imaging

Official implementation of **AFDS** (Activation Fluctuation-Driven Scaling), a post-hoc
out-of-distribution (OOD) detection method for medical imaging built on top of the
[OpenOOD](https://github.com/Jingkang50/OpenOOD) evaluation framework.

## Method Overview

AFDS is a two-stage post-hoc scorer that requires no retraining:

1. **Activation fluctuation-driven scaling.** The penultimate activations `a` are scaled by a
   sample-level factor derived from their fluctuation statistics (percentile ratio `Q/Q_p`,
   mean deviation, and variance), producing a scaled logit vector `z' = W (a ∘ s_f(a)) + b`.
2. **Adaptive weighted logit scoring.** Two complementary signals are fused:
   - *Max-Item*: `max(z')`, the confidence of the dominant class;
   - *Gap-Item*: the mean gap between the top logit and the next `N-1` logits, a
     prediction-consistency measure.
   The fusion weight `α` is adaptive, obtained by a sigmoid gate on the difference between the
   two components, and the final score is
   `S_AFDS(x) = α · max(z') + (1 - α) · (1/(N-1)) Σ_{j=2..N} (z'_(1) - z'_(j))`.

The decision rule rejects a sample when `S_AFDS(x) < γ`.

## Repository Structure

```
openood/            # OpenOOD framework with the AFDS postprocessor
  postprocessors/
    afds_postprocessor.py    # AFDS implementation (core contribution)
configs/            # dataset / network / postprocessor configurations
  postprocessors/afds.yml    # AFDS hyperparameters
  datasets/medmnist/         # OrganAMNIST (ID) and OOD dataset configs
  datasets/midog/            # MIDOG multi-domain configs
scripts/
  eval_ood.py                # MedMNIST evaluation entry point
  eval_ood_midog.py          # MIDOG evaluation entry point
main.py             # OpenOOD training / evaluation entry point
```

## Installation

```bash
git clone <this-repo>
cd <repo>
conda create -n afds python=3.10 -y
conda activate afds
pip install -r requirements.txt
```

## Data

The experiments use two public medical-imaging benchmarks:

- **MedMNIST v2** (OrganAMNIST as ID; OrganC/OrganS/Chest/Pneumonia as near-OOD;
  Path/Derma/Retina/Blood as far-OOD): <https://medmnist.com/>
- **MIDOG** multi-domain mitotic-figure benchmark (OpenMIBOOD protocol):
  <https://github.com/gutbrod/openmibood>

Place the datasets and the corresponding benchmark image lists as expected by
`configs/datasets/*`.

## Reproducing the Main Results

MedMNIST (OrganAMNIST, ResNet-18):

```bash
python scripts/eval_ood.py --postprocessor afds --save-csv
```

MIDOG (multi-domain, ResNet-50):

```bash
python scripts/eval_ood_midog.py --postprocessor afds --save-csv
```

Baselines use the same entry points with `--postprocessor {msp, odin, temp_scaling, ebo,
maxlogit, LogitGapPostprocessor, react, ash, scale}`.

AFDS hyperparameters are frozen in `configs/postprocessors/afds.yml`
(`p = 0.85`, `β = 0.3`, `N = 5`, `τ = 17`, `fusion_weight = 0.85`).

## Notes

- This repository is built upon [OpenOOD](https://github.com/Jingkang50/OpenOOD)
  (MIT License, Copyright (c) 2021 Jingkang Yang). The OpenOOD license is retained in
  `LICENSE`.
- Code only; datasets, checkpoints and result files are not included.
