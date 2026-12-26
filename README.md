# CARP-JEPA: Compact Role-Slot Prefix World Models for Efficient Pixel-Based Planning

**Author:** Viet Phong Nguyen (`phongviet2912@gmail.com`)

[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://phongviet.github.io/CARP-JEPA-Compact-Role-Slot-Prefix-World-Models-for-Efficient-Pixel-Based-Planning/)

<p align="center">
  <img src="docs/static/images/fig1_overview.png" alt="CARP-JEPA Architecture Overview" width="100%">
</p>

**CARP-JEPA** (*Control-Asymmetric Role-Slot Prefix JEPA*) is a compact, decoder-free pixel world model for zero-shot visual model-predictive control (MPC) with the Cross-Entropy Method (CEM).

## Highlights

- **Orientation-Preserving Role-Slot Bottleneck:** Pairs a register-augmented ViT-Tiny/14 encoder with two fixed-index role queries competing against a learnable background dustbin, 2D sinusoidal positional value injection, differentiable spatial moments $(\mu, \sigma)$, and across-batch normalization. Eliminates slot permutation matching while routing 80.6%–99.9% of static background patches to the omitted dustbin.
- **Sub-1.4M Control-Asymmetric $W{=}3$ Predictor:** Feeds external actions exclusively into actuated Slot 0 via a 2-layer causal action-prefix Transformer, couples passive Slot 1 via a soft proximity contact gate, and scans all $H{=}5$ horizon steps in a single causal Gated-Delta pass (**1.37–1.39M** predictor parameters — 8.5× smaller than LeWorldModel and 4.4× smaller than Fast-LeWM).
- **Fast Zero-Shot CEM Planning:** Runs pure CEM planning at **3.72 Hz** (**7.6× faster** than matched LeWorldModel's 0.49 Hz; **2.3× faster** end-to-end) on a single Tesla T4 under an unchanged Euclidean terminal-cost CEM planner.
- **Minimal Two-Term Objective:** Trained end-to-end with only multi-horizon prediction MSE and per-slot sketched isotropic Gaussian regularization ($\mathcal{L}_{\mathrm{pred}} + 0.09\,\mathcal{L}_{\mathrm{SIGReg}}$) — no pixel decoder, no EMA teacher, and no auxiliary slot penalties.

## Matched-Budget Results (224×224 RGB, Uniform Batch Size 48)

| Model | TwoRoom | Cube | Reacher | PushT | 3-Task Scratch | 4-Task Mean | Pred. Params | Pure Plan / E2E (T4) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CARP-JEPA (ours)** | **98.0 ± 3.5%** | **80.0 ± 9.2%** | **52.7 ± 3.1%** | 66.0% | **76.9%** | **74.2%** | **1.38M** | 3.72 Hz / 0.78 Hz |
| DeltaPrefix-W3 ($R{=}2$, no slots) | — | 70.0% | — | 62.0% | — | — | 2.03M | 4.23 Hz / 0.80 Hz |
| DeltaPrefix-W3 ($R{=}0$, no slots) | 96.0% | 70.0% | 44.0% | 50.0% | 70.0% | 65.0% | 2.03M | 4.23 Hz / 0.80 Hz |
| Fast-LeWM (matched) | 96.0% | 56.0% | 40.0% | **72.0%** | 64.0% | 66.0% | 6.04M | 3.80 Hz / 0.75 Hz |
| LeWM (matched) | 78.0% | 52.0% | 40.0% | 58.0% | 56.7% | 57.0% | 11.74M | 0.49 Hz / 0.34 Hz |
| *Released LeWM (upper-budget ref.)* | *88.0%* | *74.0%* | *76.0%* | *98.0%* | *79.3%* | *84.0%* | *11.74M* | *0.49 Hz / 0.34 Hz* |

## Repository Structure

```text
carp_jepa/
├── __init__.py          # Package exports
├── bottleneck.py        # RegisterViTEncoder, TypedSlotBottleneck, CLSProjectorHead
├── predictors.py        # CARPPredictor (Action-Prefix + Proximity Gate + Gated-Delta) & baselines
├── losses.py            # Multi-horizon MSE & SIGReg two-term objective
├── world_model.py       # ModularJEPAWorldModel, build_world_model, load_world_model
├── data_pipeline.py     # Disjoint clip store & page-cache-safe pread sampler
└── memory_guard.py      # Process RSS & page-cache safety utilities
train.py                 # Scratch and warm-started training entry point
eval_suite.py            # Offline probes, open-loop rollouts, and zero-shot CEM evaluation
tests/
└── test_carp_jepa.py    # Unit tests for shapes, action isolation, and gradients
docs/                    # GitHub Pages project website
```

## Quickstart

### 1. Instantiate CARP-JEPA in Python

```python
import torch
from carp_jepa import build_world_model

model = build_world_model(
    arch="carp_v2",
    action_dim=10,   # 10 for TwoRoom / Reacher / PushT; 25 for OGBench-Cube
)

# Encode a W=3 observation context (B, W, 3, 224, 224) and roll out H=5 action blocks
obs = torch.randn(2, 3, 3, 224, 224)
actions = torch.randn(2, 5, 10)
z_ctx = model.encode_frames(obs)             # (2, 3, 192)
z_pred = model.predict(z_ctx, actions)       # (2, 5, 192)
```

### 2. Run Unit Tests

```bash
pytest tests/test_carp_jepa.py
```

### 3. Train & Evaluate

```bash
# Train CARP-JEPA from scratch on OGBench-Cube (12k steps, batch size 48)
python3 train.py --task cube --arch carp_v2 --mode scratch --steps 12000 --batch_size 48 --seed 42

# Evaluate offline probes, open-loop rollouts, and closed-loop CEM planning
python3 eval_suite.py --task cube --checkpoint <path/to/checkpoint> --seed 42
```

## License

Code and documentation are released for academic research use. The project page under `docs/` is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
