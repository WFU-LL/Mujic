"""Optimizer membership, first-step update, feature stats, patient gather."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

HEAD_LR = 1e-3
FEATURE_LR = 1e-4
FUSION_LR = 2e-5


def reduce_mean_loss(loss_sum: float, sample_count: float, device: Optional[torch.device] = None) -> float:
    """Global mean loss = sum_i loss_i / sum_i n_i. Never average local means across ranks."""
    n = float(sample_count)
    s = float(loss_sum)
    if dist.is_available() and dist.is_initialized():
        if device is None:
            device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
        t = torch.tensor([s, n], dtype=torch.float64, device=device)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        s = float(t[0].item())
        n = float(t[1].item())
    if n <= 0:
        return float("inf")
    return s / n


def simulate_ddp_mean_loss(rank_loss_sums: Sequence[float], rank_counts: Sequence[float]) -> float:
    """Reference reduction used by unit tests (single-process 4-rank simulation)."""
    if len(rank_loss_sums) != len(rank_counts):
        raise ValueError("rank_loss_sums and rank_counts length mismatch")
    return float(sum(rank_loss_sums)) / float(max(sum(rank_counts), 1.0))


def param_group_lrs(optimizer) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for g in optimizer.param_groups:
        name = g.get("name")
        if name:
            out[str(name)] = float(g["lr"])
    return out


def snapshot_named_params(model, predicate) -> Dict[str, torch.Tensor]:
    return {
        n: p.detach().float().cpu().clone()
        for n, p in model.named_parameters()
        if predicate(n) and p.requires_grad
    }


def max_abs_delta(before: Dict[str, torch.Tensor], model, predicate) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for n, p in model.named_parameters():
        if n not in before or not predicate(n):
            continue
        out[n] = float((p.detach().float().cpu() - before[n]).abs().max().item())
    return out


def summarize_channel_deltas(deltas: Dict[str, float], key_substr: str) -> float:
    vals = [v for k, v in deltas.items() if key_substr in k]
    return float(max(vals)) if vals else 0.0


def _bare(name: str) -> str:
    return name.replace("module.", "")


def param_bucket(name: str) -> str:
    n = _bare(name)
    if "classifier.leaf_head" in n:
        return "head"
    if "classifier.feature_extractor" in n:
        return "feature_extractor"
    return "fusion_other"


def iter_trainable(model) -> List[Tuple[str, torch.nn.Parameter]]:
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


def assert_classifier_params_in_optimizer(model, optimizer) -> None:
    opt_ids = {id(p) for g in optimizer.param_groups for p in g["params"]}
    missing = []
    for name, param in model.named_parameters():
        if "classifier" not in _bare(name):
            continue
        if not param.requires_grad:
            continue
        if id(param) not in opt_ids:
            missing.append(name)
    if missing:
        raise RuntimeError(
            "requires_grad classifier params missing from optimizer: " + ", ".join(missing[:12])
        )


def build_joint_param_groups(model, head_lr: float = HEAD_LR, feature_lr: float = FEATURE_LR, fusion_lr: float = FUSION_LR):
    buckets: Dict[str, List[torch.nn.Parameter]] = {"head": [], "feature_extractor": [], "fusion_other": []}
    names: Dict[str, List[str]] = {k: [] for k in buckets}
    for name, param in iter_trainable(model):
        key = param_bucket(name)
        buckets[key].append(param)
        names[key].append(_bare(name))
    lrs = {"head": head_lr, "feature_extractor": feature_lr, "fusion_other": fusion_lr}
    groups = []
    report = []
    for key, params in buckets.items():
        if not params:
            continue
        groups.append({"params": params, "lr": lrs[key], "name": key})
        report.append({"name": key, "n_params": len(params), "lr": lrs[key], "examples": names[key][:3]})
    if not groups:
        raise RuntimeError("joint optimizer has no trainable parameters")
    return groups, report


def head_parameters(model) -> List[torch.nn.Parameter]:
    return [p for n, p in model.named_parameters() if param_bucket(n) == "head" and p.requires_grad]


def verify_first_step(head_params: Sequence[torch.nn.Parameter], before: Sequence[torch.Tensor], optimizer, group_name: str = "head") -> Dict[str, float]:
    if len(head_params) != len(before):
        raise RuntimeError("first-step snapshot length mismatch")
    named_lrs = {g.get("name", ""): float(g["lr"]) for g in optimizer.param_groups}
    lr = named_lrs.get(group_name)
    if lr is None:
        lr = float(optimizer.param_groups[0]["lr"])
    if lr == 0.0:
        raise RuntimeError(f"head learning rate is 0 (groups={named_lrs})")
    records = []
    max_gn = 0.0
    max_delta = 0.0
    for idx, (p, old) in enumerate(zip(head_params, before)):
        grad_is_none = p.grad is None
        gn = 0.0 if grad_is_none else float(p.grad.detach().float().norm().item())
        delta = float((p.detach() - old).abs().max().item())
        records.append(
            {
                "index": idx,
                "grad_is_none": grad_is_none,
                "grad_norm": gn,
                "max_abs_delta": delta,
                "lr": lr,
            }
        )
        if grad_is_none:
            raise RuntimeError(f"head parameter {idx} grad is None on first optimizer step; records={records}")
        max_gn = max(max_gn, gn)
        max_delta = max(max_delta, delta)
    if max_gn == 0.0:
        raise RuntimeError(f"all head gradients are zero on first step; records={records}")
    if max_delta == 0.0:
        raise RuntimeError(f"head parameters did not change on first optimizer step; records={records}")
    return {
        "lr": lr,
        "max_grad_norm": max_gn,
        "max_abs_delta": max_delta,
        "n_head": float(len(head_params)),
        "params": records,
    }


def summarize_h(h: torch.Tensor) -> Dict[str, float]:
    x = h.detach().float()
    finite = torch.isfinite(x)
    stats = {
        "ndim": float(x.ndim),
        "n": float(x.shape[0]) if x.ndim > 0 else 0.0,
        "d": float(x.shape[-1]) if x.ndim > 1 else float(x.numel()),
        "mean": float(x.mean().item()) if x.numel() else 0.0,
        "std": float(x.std(unbiased=False).item()) if x.numel() else 0.0,
        "min": float(x.min().item()) if x.numel() else 0.0,
        "max": float(x.max().item()) if x.numel() else 0.0,
        "nan": float((~torch.isfinite(x) & x.isnan()).sum().item()) if x.numel() else 0.0,
        "inf": float(torch.isinf(x).sum().item()) if x.numel() else 0.0,
        "n_nonfinite": float((~finite).sum().item()) if x.numel() else 0.0,
    }
    if x.ndim == 2 and x.shape[0] >= 2:
        centered = x - x.mean(dim=0, keepdim=True)
        # mean pairwise L2 on up to 32 rows
        take = centered[: min(32, centered.shape[0])]
        dist = torch.cdist(take, take, p=2)
        stats["mean_pairwise_l2"] = float(dist[dist > 0].mean().item()) if (dist > 0).any() else 0.0
    else:
        stats["mean_pairwise_l2"] = 0.0
    if stats["n_nonfinite"] > 0:
        raise RuntimeError(f"classifier input h has NaN/Inf: {stats}")
    if abs(stats["mean"]) < 1e-8 and stats["std"] < 1e-8:
        raise RuntimeError(f"classifier input h is zero/constant: {stats}")
    if stats["mean_pairwise_l2"] < 1e-6 and stats["n"] >= 2:
        raise RuntimeError(f"classifier input h has no sample variation: {stats}")
    return stats


def dedupe_and_patient_f1(
    sample_ids: Sequence[int],
    patient_ids: Sequence[str],
    labels: Sequence[int],
    probs,
    expected_patients: Optional[int] = None,
) -> Dict[str, float]:
    import numpy as np

    probs = np.asarray(probs, dtype=np.float64)
    seen = set()
    keep_p, keep_y, keep_pid = [], [], []
    for sid, pid, y, row in zip(sample_ids, patient_ids, labels, probs):
        key = int(sid)
        if key in seen:
            continue
        seen.add(key)
        keep_pid.append(str(pid))
        keep_y.append(int(y))
        keep_p.append(row)
    if not keep_y:
        raise RuntimeError("gathered validation set is empty")
    from .patient_metrics import patient_select_metrics

    metrics = patient_select_metrics(np.stack(keep_p, 0), np.asarray(keep_y), keep_pid)
    if expected_patients is not None and int(metrics["n_patients"]) != int(expected_patients):
        raise AssertionError(
            f"验证患者数 {int(metrics['n_patients'])} != {int(expected_patients)}"
        )
    return metrics


def should_replace_best(new_f1: float, best_f1: float, new_loss: float, best_loss: float) -> bool:
    """Best checkpoint follows patient Macro-F1 only. A lower val_loss cannot override a lower F1."""
    del new_loss, best_loss
    return float(new_f1) > float(best_f1)


def all_gather_rows(sample_ids, patient_ids, labels, probs, extras: Optional[Dict[str, object]] = None):
    """Concatenate eval rows across ranks. No-op when distributed is off.

    ``extras`` values may be 1D/2D tensors or python lists; tensors are cat'd on dim0.
    """
    payload = {
        "sample_ids": [int(x) for x in sample_ids],
        "patient_ids": [str(x) for x in patient_ids],
        "labels": [int(x) for x in labels],
        "probs": probs.detach().cpu() if torch.is_tensor(probs) else probs,
        "extras": {},
    }
    if extras:
        for key, value in extras.items():
            if torch.is_tensor(value):
                payload["extras"][key] = value.detach().cpu()
            else:
                payload["extras"][key] = value
    if not (dist.is_available() and dist.is_initialized()):
        out = {
            "sample_ids": payload["sample_ids"],
            "patient_ids": payload["patient_ids"],
            "labels": payload["labels"],
            "probs": payload["probs"],
        }
        out.update(payload["extras"])
        return out
    world = dist.get_world_size()
    bucket = [None for _ in range(world)]
    dist.all_gather_object(bucket, payload)
    out = {"sample_ids": [], "patient_ids": [], "labels": [], "probs": []}
    chunks = []
    extra_chunks: Dict[str, list] = {}
    for part in bucket:
        out["sample_ids"].extend(part["sample_ids"])
        out["patient_ids"].extend(part["patient_ids"])
        out["labels"].extend(part["labels"])
        chunks.append(part["probs"] if torch.is_tensor(part["probs"]) else torch.as_tensor(part["probs"]))
        for key, value in (part.get("extras") or {}).items():
            extra_chunks.setdefault(key, []).append(value)
    out["probs"] = torch.cat(chunks, dim=0)
    for key, parts in extra_chunks.items():
        if parts and torch.is_tensor(parts[0]):
            out[key] = torch.cat(parts, dim=0)
        else:
            merged = []
            for p in parts:
                merged.extend(list(p))
            out[key] = merged
    return out
