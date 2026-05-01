# ICOWM: Occlusion-Invariant Causal World Models with Identifiability Guarantees

Anonymous code release for reproducing the experiments reported in the paper.

ICOWM treats occlusion as a causal intervention on the observation process.
An encoder splits each frame's latent code into three channels: amodal
(scene state that persists through occlusion), visible (appearance that
changes with visibility), and nuisance (observation noise). A training
objective derived from a structural causal model forces the amodal channel
to remain constant across paired clean and occluded frames. We call this
constraint **Occlusion Invariance Consistency (OIC)**.

## Repository Layout

```
.
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── icowm/                     # Source package
│   ├── __init__.py
│   ├── baselines/             # Vanilla / RSSM / Augmented / Contrastive WM
│   ├── data/                  # Synthetic dataset, occlusion interventions, transforms
│   ├── eval/                  # Evaluation protocol, metrics, latent visualisation
│   ├── losses/                # OIC, predictive, disentangle, reappearance, planning
│   ├── models/                # Encoder, dynamics, factor heads, memory bank, policy
│   ├── train/                 # Trainer, optimiser, checkpointing, training loops
│   └── utils/                 # Config, seeding, device, logging, masks, geometry
├── configs/                   # YAML configs (base, train_full, train_full_seed{43,44},
│                              #              train_stage1, train_stage2, baselines,
│                              #              ablation_configs, model_small, smoke_test,
│                              #              movic_experiment)
├── scripts/                   # Entry points (data gen, training, eval, ablations)
└── tests/                     # Unit tests (shapes, losses, interventions, rollouts)
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Tested with Python 3.11 and PyTorch 2.5+ on Linux. CUDA 11.8+ recommended for
training; CPU is sufficient for the smoke test below.

## Quick CPU Smoke Test

Runs one batch end-to-end (data → interventions → model → losses → metrics):

```bash
python scripts/debug_forward.py --config configs/smoke_test.yaml
pytest tests/ -v
```

## Dataset Generation (10K-clip synthetic benchmark, 3–8 objects per scene)

```bash
python scripts/generate_data.py \
  --output_dir ./data/icowm_synthetic \
  --num_train 10000 --num_val 2000 --num_test 2000 \
  --min_objects 3 --max_objects 8 \
  --seed 42
```

Each clip is 16 frames at 128×128 resolution with paired clean/occluded
observations and exact severity labels.

## Full Training (3-Seed Protocol)

The paper reports mean ± std across **three seeds: 42, 43, 44**.

```bash
# Seed 42 (default)
python scripts/train_stage1.py --config configs/train_stage1.yaml --seed 42
python scripts/train_stage2.py --config configs/train_stage2.yaml --seed 42

# Seed 43
python scripts/train_stage2.py --config configs/train_full_seed43.yaml --seed 43

# Seed 44
python scripts/train_stage2.py --config configs/train_full_seed44.yaml --seed 44
```

All three seeds use the same hyperparameters; only the global RNG seed
(Python, NumPy, PyTorch, CUDA, and the data sampler) changes.

## Baselines (3 Seeds Each)

Four baselines: Vanilla WM, RSSM, Augmented WM, Contrastive WM.

```bash
for SEED in 42 43 44; do
  for BASELINE in vanilla rssm augmented contrastive; do
    python scripts/train_baseline.py \
      --config configs/baselines.yaml \
      --baseline ${BASELINE} \
      --seed ${SEED} \
      --output_dir ./outputs/baselines_seed${SEED}/${BASELINE}
  done
done
```

## Eleven-Variant Ablation

The ablation study isolates the contribution of each loss term and
component. It is run on a single seed (42) due to compute budget.

```bash
python scripts/run_ablations.py --config configs/ablation_configs.yaml
```

The eleven variants are: full ICOWM, − OIC loss, − severity curriculum,
− visible sensitivity, − factorisation, − nuisance channel, small model
(3M params), − reappearance, OIC mode = MSE, − memory bank, − decoder/recon.

## Evaluation (Headline Metrics)

```bash
python scripts/eval_all.py \
  --checkpoint ./outputs/full_training/checkpoints/best.pt \
  --config configs/base.yaml
```

Computes OIC score, prediction MSE, hidden-state drift, reappearance
consistency, channel variances, and severity-binned OIC.

## Aggregating Results Across Seeds

Reads `./outputs/full_training`, `./outputs/full_training_seed43`,
`./outputs/full_training_seed44`, and the corresponding baselines/ablations
trees, and writes summary tables to `./outputs/tables/`:

```bash
python scripts/aggregate_seeds.py
```

## Expected Results (Headline Claims)

| Quantity | ICOWM (mean ± std, 3 seeds) | Best non-collapsed baseline (RSSM) | Margin |
|---|---|---|---|
| Amodal cosine similarity | 0.99999 ± 4×10⁻⁶ | 0.997 | — |
| Visible cosine similarity | 0.30 ± 0.26 | (collapses or stays high) | — |
| Prediction MSE | 1.47×10⁻⁶ ± 1.24×10⁻⁶ | 2.57×10⁻⁵ | **~17×** |
| Worst-seed prediction MSE | 2.82×10⁻⁶ (seed 43) | 2.61×10⁻⁵ | ~9.3× |
| 3M small model (single seed) | 1.06×10⁻⁶ | best baseline 2.57×10⁻⁵ | **≥24×** |
| Ablation: − OIC loss | 1.91×10⁻⁵ | (relative to full ICOWM) | 51.6× |

Channel variances stay above the 10⁻³ collapse threshold for both amodal
and visible channels on every seed, distinguishing ICOWM from collapsed
baselines.

## Hardware / Software Notes

- All experiments were run on NVIDIA V100-SXM2-32GB GPUs, FP16 mixed
  precision.
- Full ICOWM training: ~8 h walltime per seed at 200 epochs, ~5.8 GB
  peak GPU memory.
- Each baseline: 1.5–2 h per seed.
- Each ablation variant: 4–8 h.
- Total compute reported in the paper: ~140 GPU-hours.
- The smoke test and unit tests run on CPU.

## Code Availability

This repository: `https://anonymous.4open.science/r/icowm`
