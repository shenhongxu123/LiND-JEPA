<div align="center">

# LiND-JEPA: Structured Linear-Nonlinear Dynamics for Latent World Models

[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2611.40543)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-yellow)](https://huggingface.co/ShenHongxu/LiND-JEPA)

[Results](#results) · [Installation](#installation) · [Datasets](#datasets) · [Training and evaluation](#training-and-evaluation) · [Checkpoints](https://huggingface.co/ShenHongxu/LiND-JEPA)

</div>


![Framework of LiND-JEPA](assets/framework.png)

## Results

Image-goal planning success (%). Each protocol uses the same 50 tasks per environment across three training seeds. Per-environment results are mean ± standard deviation, and **Avg.** is the unweighted mean across environments. Both protocols use the same checkpoints.

### Short-range goals (25-step offset, 50-step execution budget)

| Method | Push-T | TwoRoom | Reacher | Cube | Avg. |
| --- | ---: | ---: | ---: | ---: | ---: |
| LeWM | **95.33 ± 2.31** | 86.67 ± 3.06 | 80.00 ± 2.00 | 68.00 ± 5.29 | 82.50 |
| SD-JEPA | 93.33 ± 3.06 | 86.67 ± 2.31 | 78.67 ± 5.03 | 68.00 ± 5.29 | 81.67 |
| DINO-WM | 78.67 ± 1.15 | **100.00 ± 0.00** | 71.33 ± 5.03 | 76.00 ± 5.29 | 81.50 |
| **LiND-JEPA** | 93.33 ± 1.15 | **100.00 ± 0.00** | **82.00 ± 5.29** | **92.00 ± 3.46** | **91.83** |

### Distant goals (100-step offset, 200-step execution budget)

| Method | Push-T | TwoRoom | Reacher | Cube | Avg. |
| --- | ---: | ---: | ---: | ---: | ---: |
| LeWM | **16.00 ± 4.00** | 22.00 ± 5.29 | 73.33 ± 2.31 | 58.00 ± 2.00 | 42.33 |
| SD-JEPA | 15.33 ± 3.06 | 22.00 ± 2.00 | 79.33 ± 1.15 | 62.67 ± 5.03 | 44.83 |
| DINO-WM | 10.67 ± 2.31 | 64.67 ± 5.03 | 96.00 ± 0.00 | 64.67 ± 6.43 | 59.00 |
| **LiND-JEPA** | 11.33 ± 3.06 | **94.00 ± 2.00** | **100.00 ± 0.00** | **72.67 ± 1.15** | **69.50** |

## Installation

The reference setup uses Linux, Python 3.12, PyTorch 2.11.0, torchvision 0.26.0, and CUDA 12.8. Run the following commands from the repository root.

```bash
conda create -n lind-jepa python=3.12 -y
conda activate lind-jepa
python -m pip install -r requirements.txt -e .
python -m lind_jepa doctor --simulator
```

## Datasets

Download and extract the original HDF5 archives from the [LeWM dataset collection](https://huggingface.co/collections/quentinll/lewm). Use the same unmodified files for training and evaluation.

| Environment | Path relative to `data/` |
| --- | --- |
| Push-T | `pusht_expert_train.h5` |
| TwoRoom | `tworoom.h5` |
| Reacher | `reacher.h5` |
| OGBench Cube | `ogbench/cube_single_expert.h5` |

For a different data directory, pass `--data-root` or set `LIND_JEPA_DATA_ROOT` when training or evaluating a checkpoint trained with a different data path.

## Training and evaluation

Train on Cube with seed 0. The final checkpoint is saved as `last.pt` in the output directory.

```bash
python -m lind_jepa train --env cube --seed 0 --device cuda:0 \
  --data-root data --output runs/models/cube/seed0
```

For the paper runs, use seeds `0`, `42`, and `3072` with separate output directories. The supported environment IDs are `pusht`, `tworoom`, `reacher`, and `cube`. The [default configuration](lind_jepa/configs/default.yaml) uses 10 epochs, batch size 128, BF16, three input frames, and a stride of five. The 192-dimensional latent is split into 24/168 linear/nonlinear dimensions for Push-T and 48/144 for the other environments.

Evaluate the same checkpoint under both protocols.

```bash
checkpoint=runs/models/cube/seed0/last.pt
python -m lind_jepa plan --checkpoint "$checkpoint" --data-root data \
  --device cuda:0 --goal-offset 25 --eval-budget 50 \
  --output runs/planning/offset25/cube/seed0
python -m lind_jepa plan --checkpoint "$checkpoint" --data-root data \
  --device cuda:0 --goal-offset 100 --eval-budget 200 \
  --output runs/planning/offset100/cube/seed0
```

Evaluation uses seed 42. CEM uses 300 samples, 30 iterations, and 30 elites. 
## License

LiND-JEPA's original code is released under the [MIT License](LICENSE). See [third-party notices](docs/NOTICE.md) for the LeWM attribution and license.
