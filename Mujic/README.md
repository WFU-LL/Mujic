# Mujic

Code release for **MuJIC**, **MuHiC**, and **LFCHD** — multimodal CT+clinical models for five-class EGFR / TP53 joint mutation prediction.

| Paper name | Role | Code flag / class |
|---|---|---|
| **MuJIC** | Multimodal direct (flat) 5-class classification head | `--joint_leaf b0` / `MuJICHead` (`DirectFiveClassHead`) |
| **MuHiC** | Hierarchical conditional head (root + 4-way positive joint), trained with **leaf NLL** | `--joint_leaf h1` / `MuHiCHead` (`HierarchicalJointHead`) |
| **LFCHD** | Leaf-First Consistent Hierarchical Decoding (post-hoc) | `mujic.lfchd` — does **not** change leaf argmax |

Label order (leaf indices `0..4`):

`negative`, `EGFR19`, `EGFR21`, `EGFR19_TP53`, `EGFR21_TP53`

## Repository layout

```
mujic/           # MuJIC / MuHiC heads, LFCHD, losses, adapter, metrics
utils/           # Multimodal backbone (DINOv3 image encoder + fusion)
dataset.py       # Multimodal dataset
train.py         # Training entry
training.py      # Train loop / diagnostics
eval.py          # Evaluation entry
scripts/         # Phase-2 helpers, checkpoint freeze, LFCHD CLI
tests/           # Unit tests (heads, LFCHD consistency)
examples/splits/ # CSV schema + split_manifest (no private images)
configs/         # Example YAML (copy to config.yaml and edit paths)
```

## Install

```bash
conda create -n mujic python=3.10 -y
conda activate mujic
pip install -r requirements.txt
```

GPU with CUDA-compatible PyTorch is required for full training. Head / LFCHD unit tests can run on CPU.

## Quick start — train MuJIC / MuHiC

1. Copy `configs/config.example.yaml` → `configs/config.yaml` and set `data_dir`, image/mask paths, and backbone checkpoints.
2. Prepare patient-level CSVs with the columns in `examples/splits/*.csv` (headers only shipped; data are private).
3. Train:

```bash
# MuJIC (direct 5-class)
python train.py --joint_leaf b0 --seed 42

# MuHiC (hierarchical conditional + leaf NLL)
python train.py --joint_leaf h1 --seed 42
```

Aliases `--joint_leaf mujic` / `--joint_leaf muhic` are also accepted by the adapter.

## LFCHD (post-hoc)

Given a CSV of leaf probabilities (`p0..p4` or named columns), apply LFCHD:

```bash
python scripts/apply_lfchd.py --input path/to/leaf_probs.csv --output path/to/lfchd_out.csv
```

Or in Python:

```python
from mujic import leaf_first_hierarchy
factors = leaf_first_hierarchy(p_leaf)  # p_leaf shape [N,5] or [5]
```

LFCHD reconstructs the leaf simplex exactly (up to float roundoff) and leaves argmax predictions unchanged; it is for hierarchical *interpretation*, not a second classifier.

## Tests

```bash
python -m unittest tests.test_lfchd -v
python -m unittest tests.test_hierarchical_joint -v
```

## Citation

If you use this code, please cite the accompanying paper (MuJIC / MuHiC / LFCHD).

## License

MIT (see `LICENSE`). Clinical images and labels are **not** redistributed.
