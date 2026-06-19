# DERMA-SERVO

Risk-aware perception-gated robotic laser dermatotherapy: phased validation (P0–P17) with
512-pixel nnU-Net precision segmentation, MedSAM expert refinement, selective clinical
authorization, and hardware bench validation.

**Paper:** *DERMA-SERVO: Risk-Aware Perception-Gated Robotic Laser Dermatotherapy with
Expert-Refined Segmentation, Selective Clinical Authorization, and Hardware-Validated
Fluence Delivery*

## Repository contents

| Path | Description |
|------|-------------|
| `derma_servo/` | Core analysis library (perception, clinical gates, integration, hardware) |
| `scripts/run_p*_pipeline.py` | Phase orchestrators P0–P17 |
| `config.yaml` | Locked hyperparameters and gate thresholds |
| `models/segmentation_precision_best.pt` | P12 512 px nnU-Net precision checkpoint |
| `models/segmentation_expert_best.pt` | P15 expert nnU-Net (ISIC clinician masks) |
| `models/medsam_expert_best.pt` | P15 MedSAM dermatology fine-tune |
| `models/failure_gate.pkl` | P16 logistic failure-risk gate |
| `outputs/` | Benchmark JSON reports reproduced in the manuscript |

Manuscript Word generation scripts are **not** included in this repository.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
# GPU (CUDA 12.4 example):
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

Download ISIC 2018 Task 1 holdout (n=500):

```bash
python -m derma_servo.data.download_all
```

## Reproduce key phases

```bash
python scripts/run_p12_precision_pipeline.py
python scripts/run_p15_clinical_pipeline.py
python scripts/run_p16_failure_gate_pipeline.py
python scripts/run_p17_hardware_bench_pipeline.py --max-sessions 5
```

## Data

Dermoscopic images and expert segmentations: [ISIC Archive](https://www.isic-archive.com)
(ISIC 2018 Task 1). Cite Codella et al. ([arXiv:1902.03368](https://arxiv.org/abs/1902.03368))
and Tschandl et al. ([doi:10.1038/sdata.2018.161](https://doi.org/10.1038/sdata.2018.161)).

## Citation

If you use this code, please cite the DERMA-SERVO manuscript and the ISIC/HAM10000 references above.

## License

Research code released for reproducibility. Model checkpoints inherit ISIC/HAM10000
non-commercial terms where applicable; verify ISIC Archive license before clinical use.
