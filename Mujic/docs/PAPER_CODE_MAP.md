# Paper ↔ code map

| Paper | Implementation |
|---|---|
| MuJIC multimodal direct classification head | `mujic.heads.DirectFiveClassHead` / `MuJICHead`; train with `--joint_leaf b0` |
| MuHiC hierarchical conditional classification head | `mujic.heads.HierarchicalJointHead` / `MuHiCHead`; leaf log-prob from root × positive 4-way; train with `--joint_leaf h1` and leaf NLL (`mujic.losses.h1_loss`) |
| LFCHD leaf-first consistent hierarchical decoding | `mujic.lfchd.leaf_first_hierarchy`; CLI `scripts/apply_lfchd.py` |
| Drop-in classifier replacement | `mujic.adapter.JointLeafClassifier` + `attach_joint_leaf_classifier` |
| Patient-level metrics | `mujic.patient_metrics`, `mujic.decode` |

Legacy experiment IDs in checkpoints / logs: `B0_direct_5class` ≡ MuJIC, `H1_hierarchical_leaf_nll` ≡ MuHiC.
