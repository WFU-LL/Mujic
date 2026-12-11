"""L1/L2/L3 层次指标与文献 3 类重映射。

5 类标签: 0 阴性, 1 EGFR19, 2 EGFR21, 3 EGFR19+TP53, 4 EGFR21+TP53
L1: 阴/阳; L2: 19/21 (仅阳性); L3: TP53± (仅阳性)
文献 3 类: 0 EGFR⁻, 1 EGFR⁺TP53⁻, 2 EGFR⁺TP53⁺
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

FIVE_CLASS_NAMES = ["阴性", "EGFR19", "EGFR21", "EGFR19+TP53", "EGFR21+TP53"]
THREE_CLASS_NAMES = ["EGFR⁻", "EGFR⁺TP53⁻", "EGFR⁺TP53⁺"]
L1_NAMES = ["阴性", "阳性"]
L2_NAMES = ["EGFR19", "EGFR21"]
L3_NAMES = ["无TP53", "有TP53"]


def labels_to_l1(y: np.ndarray) -> np.ndarray:
    return (np.asarray(y) > 0).astype(int)


def labels_to_l2(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y)
    out = np.zeros_like(y)
    out[(y == 2) | (y == 4)] = 1
    return out


def labels_to_l3(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y)
    out = np.zeros_like(y)
    out[(y == 3) | (y == 4)] = 1
    return out


def labels_to_three_class(y: np.ndarray) -> np.ndarray:
    """文献共突变 3 类: 0 EGFR⁻ / 1 EGFR⁺TP53⁻ / 2 EGFR⁺TP53⁺。"""
    y = np.asarray(y)
    out = np.zeros_like(y)
    out[(y == 1) | (y == 2)] = 1
    out[(y == 3) | (y == 4)] = 2
    return out


def probs5_to_l1(probs: np.ndarray) -> np.ndarray:
    p = np.asarray(probs, dtype=np.float64)
    pos = p[:, 1:].sum(axis=1, keepdims=True)
    return np.concatenate([p[:, :1], pos], axis=1)


def probs5_to_l2(probs: np.ndarray) -> np.ndarray:
    p = np.asarray(probs, dtype=np.float64)
    mass_19 = p[:, 1] + p[:, 3]
    mass_21 = p[:, 2] + p[:, 4]
    tot = np.clip(mass_19 + mass_21, 1e-8, None)
    return np.stack([mass_19 / tot, mass_21 / tot], axis=1)


def probs5_to_l3(probs: np.ndarray) -> np.ndarray:
    p = np.asarray(probs, dtype=np.float64)
    mass_no = p[:, 1] + p[:, 2]
    mass_yes = p[:, 3] + p[:, 4]
    tot = np.clip(mass_no + mass_yes, 1e-8, None)
    return np.stack([mass_no / tot, mass_yes / tot], axis=1)


def probs5_to_three_class(probs: np.ndarray) -> np.ndarray:
    p = np.asarray(probs, dtype=np.float64)
    return np.stack([p[:, 0], p[:, 1] + p[:, 2], p[:, 3] + p[:, 4]], axis=1)


def _safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if y_true.size == 0 or len(np.unique(y_true)) < 2:
        return float("nan")
    try:
        if y_score.ndim == 1:
            return float(roc_auc_score(y_true, y_score))
        if y_score.shape[1] == 2:
            return float(roc_auc_score(y_true, y_score[:, 1]))
        return float(roc_auc_score(y_true, y_score, multi_class="ovr", average="macro"))
    except ValueError:
        return float("nan")


def _specificity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return float("nan")
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    denom = tn + fp
    if denom == 0:
        return float("nan")
    return float(tn / denom)


def _binary_block(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    recall = float(recall_score(y_true, y_pred, zero_division=0)) if len(y_true) else float("nan")
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)) if len(y_true) else float("nan"),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)) if len(y_true) else float("nan"),
        "recall": recall,
        "sensitivity": recall,
        "specificity": _specificity(y_true, y_pred) if len(y_true) else float("nan"),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)) if len(y_true) else float("nan"),
        "auc": _safe_auc(y_true, y_prob[:, 1] if y_prob.ndim == 2 else y_prob),
    }


def _multiclass_block(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    names: Sequence[str],
) -> Dict[str, object]:
    n_cls = len(names)
    prec = precision_score(y_true, y_pred, average=None, labels=list(range(n_cls)), zero_division=0)
    rec = recall_score(y_true, y_pred, average=None, labels=list(range(n_cls)), zero_division=0)
    f1 = f1_score(y_true, y_pred, average=None, labels=list(range(n_cls)), zero_division=0)
    per_auc: List[float] = []
    for i in range(n_cls):
        per_auc.append(_safe_auc((y_true == i).astype(int), y_prob[:, i]))
    valid_auc = [a for a in per_auc if not np.isnan(a)]
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_auc": float(np.mean(valid_auc)) if valid_auc else float("nan"),
        "per_class": {
            names[i]: {
                "precision": float(prec[i]),
                "recall": float(rec[i]),
                "f1": float(f1[i]),
                "auc": float(per_auc[i]),
            }
            for i in range(n_cls)
        },
    }


def compute_level_metrics(
    y_true5: np.ndarray,
    y_pred5: np.ndarray,
    y_prob5: np.ndarray,
    head_probs: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, object]:
    """由 5 类结果计算 L1/L2/L3。若提供层次头概率则额外报告 head 路径。"""
    y_true5 = np.asarray(y_true5)
    y_pred5 = np.asarray(y_pred5)
    y_prob5 = np.asarray(y_prob5, dtype=np.float64)
    pos_mask = y_true5 > 0

    l1_true, l1_pred = labels_to_l1(y_true5), labels_to_l1(y_pred5)
    l1_prob = probs5_to_l1(y_prob5)
    l2_true, l2_pred = labels_to_l2(y_true5), labels_to_l2(y_pred5)
    l2_prob = probs5_to_l2(y_prob5)
    l3_true, l3_pred = labels_to_l3(y_true5), labels_to_l3(y_pred5)
    l3_prob = probs5_to_l3(y_prob5)

    result: Dict[str, object] = {
        "source": "remapped_from_5class",
        "five_class": _multiclass_block(y_true5, y_pred5, y_prob5, FIVE_CLASS_NAMES),
        "l1": _binary_block(l1_true, l1_pred, l1_prob),
        "l2_positive_only": _binary_block(l2_true[pos_mask], l2_pred[pos_mask], l2_prob[pos_mask]),
        "l3_positive_only": _binary_block(l3_true[pos_mask], l3_pred[pos_mask], l3_prob[pos_mask]),
        "three_class_literature": _multiclass_block(
            labels_to_three_class(y_true5),
            labels_to_three_class(y_pred5),
            probs5_to_three_class(y_prob5),
            THREE_CLASS_NAMES,
        ),
        "egfr_binary": _binary_block(l1_true, l1_pred, l1_prob),
    }

    if head_probs and all(k in head_probs for k in ("level1", "level2", "level3")):
        h1 = np.asarray(head_probs["level1"])
        h2 = np.asarray(head_probs["level2"])
        h3 = np.asarray(head_probs["level3"])
        result["head_native"] = {
            "source": "hierarchical_heads",
            "l1": _binary_block(l1_true, h1.argmax(axis=1), h1),
            "l2_positive_only": _binary_block(
                l2_true[pos_mask], h2.argmax(axis=1)[pos_mask], h2[pos_mask]
            ),
            "l3_positive_only": _binary_block(
                l3_true[pos_mask], h3.argmax(axis=1)[pos_mask], h3[pos_mask]
            ),
        }
    return result


def aggregate_patient_level(
    y_true5: np.ndarray,
    y_prob5: np.ndarray,
    patient_ids: Sequence,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """同一患者切片概率平均后取 argmax。"""
    ids = np.asarray(patient_ids)
    y_true5 = np.asarray(y_true5)
    y_prob5 = np.asarray(y_prob5, dtype=np.float64)
    uniq, inv = np.unique(ids, return_inverse=True)
    n_cls = y_prob5.shape[1]
    mean_prob = np.zeros((len(uniq), n_cls), dtype=np.float64)
    counts = np.zeros(len(uniq), dtype=int)
    for i, p in zip(inv, y_prob5):
        mean_prob[i] += p
        counts[i] += 1
    mean_prob /= np.clip(counts[:, None], 1, None)
    mode_true = np.zeros(len(uniq), dtype=int)
    for i, uid in enumerate(uniq):
        vals = y_true5[ids == uid]
        mode_true[i] = int(np.bincount(vals.astype(int)).argmax())
    pred = mean_prob.argmax(axis=1)
    return mode_true, pred, mean_prob


def _fmt(v: object) -> str:
    if v is None:
        return "NA"
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v)
    if np.isnan(x):
        return "NA"
    return f"{x:.4f}"


def _md_binary(title: str, block: Dict[str, float]) -> List[str]:
    return [
        f"### {title}",
        "",
        f"- Samples: `{block.get('n', 0)}`",
        f"- Accuracy: `{_fmt(block.get('accuracy'))}`",
        f"- Precision / Recall / F1: `{_fmt(block.get('precision'))}` / `{_fmt(block.get('recall'))}` / `{_fmt(block.get('f1'))}`",
        f"- Sensitivity / Specificity: `{_fmt(block.get('sensitivity'))}` / `{_fmt(block.get('specificity'))}`",
        f"- AUC: `{_fmt(block.get('auc'))}`",
        "",
    ]


def _md_multiclass(title: str, block: Dict[str, object], names: Sequence[str]) -> List[str]:
    lines = [
        f"### {title}",
        "",
        f"- Samples: `{block.get('n', 0)}`",
        f"- Overall Accuracy: `{_fmt(block.get('accuracy'))}`",
        f"- Macro Precision/Recall/F1: `{_fmt(block.get('macro_precision'))}` / `{_fmt(block.get('macro_recall'))}` / `{_fmt(block.get('macro_f1'))}`",
        f"- Macro AUC (OvR): `{_fmt(block.get('macro_auc'))}`",
        "",
        "| 类别 | Precision | Recall | F1 | AUC |",
        "|------|-----------|--------|----|-----|",
    ]
    per = block.get("per_class") or {}
    for name in names:
        row = per.get(name, {}) if isinstance(per, dict) else {}
        lines.append(
            f"| {name} | `{_fmt(row.get('precision'))}` | `{_fmt(row.get('recall'))}` | "
            f"`{_fmt(row.get('f1'))}` | `{_fmt(row.get('auc'))}` |"
        )
    lines.append("")
    return lines


def render_markdown(metrics: Dict[str, object], title: str = "Hierarchical / 3-class report") -> str:
    lines = [f"# {title}", ""]
    five = metrics.get("five_class")
    if isinstance(five, dict):
        lines.extend(_md_multiclass("五分类（主任务）", five, FIVE_CLASS_NAMES))
    l1 = metrics.get("l1")
    if isinstance(l1, dict):
        lines.extend(_md_binary("L1 突变状态（阴/阳，全体样本）", l1))
    l2 = metrics.get("l2_positive_only")
    if isinstance(l2, dict):
        lines.extend(_md_binary("L2 EGFR 亚型（19 vs 21，仅阳性）", l2))
    l3 = metrics.get("l3_positive_only")
    if isinstance(l3, dict):
        lines.extend(_md_binary("L3 TP53 共突变（仅阳性）", l3))
    three = metrics.get("three_class_literature")
    if isinstance(three, dict):
        lines.extend(_md_multiclass("文献 3 类（EGFR⁻ / EGFR⁺TP53⁻ / EGFR⁺TP53⁺）", three, THREE_CLASS_NAMES))
    egfr = metrics.get("egfr_binary")
    if isinstance(egfr, dict):
        lines.extend(_md_binary("EGFR 二分类（与已发 CT 文外部验证口径对齐）", egfr))
    head = metrics.get("head_native")
    if isinstance(head, dict):
        lines.append("## 层次头原生概率（非 5 类重映射）")
        lines.append("")
        for key, title_h in (
            ("l1", "Head L1"),
            ("l2_positive_only", "Head L2（仅阳性）"),
            ("l3_positive_only", "Head L3（仅阳性）"),
        ):
            block = head.get(key)
            if isinstance(block, dict):
                lines.extend(_md_binary(title_h, block))
    patient = metrics.get("patient_level")
    if isinstance(patient, dict):
        lines.append("## 患者级（切片概率平均）")
        lines.append("")
        five_p = patient.get("five_class")
        if isinstance(five_p, dict):
            lines.extend(_md_multiclass("患者级五分类", five_p, FIVE_CLASS_NAMES))
        three_p = patient.get("three_class_literature")
        if isinstance(three_p, dict):
            lines.extend(_md_multiclass("患者级文献 3 类", three_p, THREE_CLASS_NAMES))
    return "\n".join(lines) + "\n"


def _row_five(block: Dict[str, object]) -> List[str]:
    return [
        _fmt(block.get("accuracy")),
        _fmt(block.get("macro_precision")),
        _fmt(block.get("macro_recall")),
        _fmt(block.get("macro_f1")),
        _fmt(block.get("macro_auc")),
    ]


def render_paper_tables(metrics: Dict[str, object], run_name: str = "") -> str:
    """投稿用紧凑表：5 类 / L1-L3 / 文献 3 类 / EGFR 二分类。"""
    title = f"HiKnow 分层评估表" + (f"（{run_name}）" if run_name else "")
    lines = [
        f"# {title}",
        "",
        "口径：5 类为主任务；L1 全体样本阴/阳；L2/L3 仅阳性；文献 3 类将 {1,2} 合为 EGFR⁺TP53⁻、{3,4} 合为 EGFR⁺TP53⁺。",
        "已发表 CT 文（刘海仙等）为扁平五分类 + 七通道 MedicalDINOv3，下表不可当作该文的重复结果。",
        "",
        "## 表 1  五分类主任务",
        "",
        "| 级别 | Accuracy | Macro-P | Macro-R | Macro-F1 | Macro-AUC |",
        "|------|----------|---------|---------|----------|-----------|",
    ]
    five = metrics.get("five_class") if isinstance(metrics.get("five_class"), dict) else {}
    lines.append("| 切片级 | " + " | ".join(_row_five(five)) + " |")
    patient = metrics.get("patient_level") if isinstance(metrics.get("patient_level"), dict) else {}
    five_p = patient.get("five_class") if isinstance(patient.get("five_class"), dict) else None
    if five_p:
        lines.append("| 患者级 | " + " | ".join(_row_five(five_p)) + " |")
    per = five.get("per_class") if isinstance(five.get("per_class"), dict) else {}
    lines.extend(["", "## 表 2  五分类各类别（切片级）", "",
                  "| 类别 | Precision | Recall | F1 | AUC |",
                  "|------|-----------|--------|----|-----|"])
    for name in FIVE_CLASS_NAMES:
        row = per.get(name, {}) if isinstance(per, dict) else {}
        lines.append(
            f"| {name} | `{_fmt(row.get('precision'))}` | `{_fmt(row.get('recall'))}` | "
            f"`{_fmt(row.get('f1'))}` | `{_fmt(row.get('auc'))}` |"
        )

    def _bin_row(name: str, block: object) -> str:
        b = block if isinstance(block, dict) else {}
        return (
            f"| {name} | `{b.get('n', 0)}` | `{_fmt(b.get('accuracy'))}` | "
            f"`{_fmt(b.get('sensitivity'))}` | `{_fmt(b.get('specificity'))}` | "
            f"`{_fmt(b.get('f1'))}` | `{_fmt(b.get('auc'))}` |"
        )

    lines.extend([
        "",
        "## 表 3  L1 / L2 / L3（相对已发表扁平五分类的方法差）",
        "",
        "| 层次 | n | Accuracy | Sensitivity | Specificity | F1 | AUC |",
        "|------|---|----------|-------------|-------------|----|-----|",
        _bin_row("L1 阴/阳（全体）", metrics.get("l1")),
        _bin_row("L2 19 vs 21（仅阳性）", metrics.get("l2_positive_only")),
        _bin_row("L3 TP53±（仅阳性）", metrics.get("l3_positive_only")),
    ])
    head = metrics.get("head_native") if isinstance(metrics.get("head_native"), dict) else None
    if head:
        lines.extend([
            "",
            "层次头原生概率（非 5 类重映射）：",
            "",
            "| 层次 | n | Accuracy | Sensitivity | Specificity | F1 | AUC |",
            "|------|---|----------|-------------|-------------|----|-----|",
            _bin_row("Head L1", head.get("l1")),
            _bin_row("Head L2（仅阳性）", head.get("l2_positive_only")),
            _bin_row("Head L3（仅阳性）", head.get("l3_positive_only")),
        ])

    three = metrics.get("three_class_literature") if isinstance(metrics.get("three_class_literature"), dict) else {}
    lines.extend([
        "",
        "## 表 4  文献 3 类（EGFR⁻ / EGFR⁺TP53⁻ / EGFR⁺TP53⁺）",
        "",
        "| 级别 | Accuracy | Macro-P | Macro-R | Macro-F1 | Macro-AUC |",
        "|------|----------|---------|---------|----------|-----------|",
        "| 切片级 | " + " | ".join(_row_five(three)) + " |",
    ])
    three_p = patient.get("three_class_literature") if isinstance(patient.get("three_class_literature"), dict) else None
    if three_p:
        lines.append("| 患者级 | " + " | ".join(_row_five(three_p)) + " |")
    tper = three.get("per_class") if isinstance(three.get("per_class"), dict) else {}
    lines.extend(["", "| 类别 | Precision | Recall | F1 | AUC |",
                  "|------|-----------|--------|----|-----|"])
    for name in THREE_CLASS_NAMES:
        row = tper.get(name, {}) if isinstance(tper, dict) else {}
        lines.append(
            f"| {name} | `{_fmt(row.get('precision'))}` | `{_fmt(row.get('recall'))}` | "
            f"`{_fmt(row.get('f1'))}` | `{_fmt(row.get('auc'))}` |"
        )
    egfr = metrics.get("egfr_binary") if isinstance(metrics.get("egfr_binary"), dict) else {}
    lines.extend([
        "",
        "## 表 5  EGFR 二分类（与已发 CT 文公共数据集外部验证口径对齐）",
        "",
        "| Accuracy | Sensitivity | Specificity | F1 | AUC |",
        "|----------|-------------|-------------|----|-----|",
        f"| `{_fmt(egfr.get('accuracy'))}` | `{_fmt(egfr.get('sensitivity'))}` | "
        f"`{_fmt(egfr.get('specificity'))}` | `{_fmt(egfr.get('f1'))}` | `{_fmt(egfr.get('auc'))}` |",
        "",
    ])
    return "\n".join(lines)


def _pick_json(path: Path) -> Path:
    p = Path(path)
    if p.is_file():
        return p
    cand = p / "hierarchical_report.json"
    if cand.exists():
        return cand
    raise FileNotFoundError(f"未找到 hierarchical_report.json: {path}")


def compare_runs(run_dirs: Sequence[Path], labels: Optional[Sequence[str]] = None) -> str:
    """把 M0–M3 的 hierarchical_report.json 合成一张对照表。"""
    rows = []
    names = list(labels) if labels else []
    for i, d in enumerate(run_dirs):
        data = json.loads(_pick_json(Path(d)).read_text(encoding="utf-8"))
        name = names[i] if i < len(names) else Path(d).name
        five = data.get("five_class") or {}
        three = data.get("three_class_literature") or {}
        l1 = data.get("l1") or {}
        l2 = data.get("l2_positive_only") or {}
        l3 = data.get("l3_positive_only") or {}
        rows.append({
            "name": name,
            "acc": _fmt(five.get("accuracy")),
            "f1": _fmt(five.get("macro_f1")),
            "auc": _fmt(five.get("macro_auc")),
            "l1": _fmt(l1.get("auc")),
            "l2": _fmt(l2.get("accuracy")),
            "l3": _fmt(l3.get("auc")),
            "t_f1": _fmt(three.get("macro_f1")),
            "t_auc": _fmt(three.get("macro_auc")),
        })
    lines = [
        "# HiKnow M0–M3 对照（同一骨干，只改决策头）",
        "",
        "M0 扁平 5 类头 = 已发表 CT 文的分类器形态；M1 去对齐；M2 完整层次+门控；M3 关门控。",
        "增益必须看 M2 对 M0，不能拿 M2 去和刘海仙等的纯 CT 数字横比。",
        "",
        "| 模型 | 5类 Acc | 5类 Macro-F1 | 5类 Macro-AUC | L1 AUC | L2 Acc（阳性） | L3 AUC（阳性） | 3类 Macro-F1 | 3类 Macro-AUC |",
        "|------|---------|--------------|---------------|--------|----------------|----------------|--------------|---------------|",
    ]
    for r in rows:
        lines.append(
            f"| {r['name']} | {r['acc']} | {r['f1']} | {r['auc']} | {r['l1']} | {r['l2']} | {r['l3']} | {r['t_f1']} | {r['t_auc']} |"
        )
    lines.append("")
    return "\n".join(lines)


def plot_hierarchical_roc(
    y_true5: np.ndarray,
    y_prob5: np.ndarray,
    save_dir: Path,
    prefix: str = "roc",
) -> List[Path]:
    """L1 / 阳性子集 L2、L3 / 文献 3 类 ROC。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    y_true5 = np.asarray(y_true5)
    y_prob5 = np.asarray(y_prob5, dtype=np.float64)
    written: List[Path] = []

    def _plot_bin(y, score, title, fname):
        if len(y) == 0 or len(np.unique(y)) < 2:
            return
        fpr, tpr, _ = roc_curve(y, score)
        auc_v = _safe_auc(y, score)
        fig, ax = plt.subplots(figsize=(5.5, 5))
        ax.plot(fpr, tpr, lw=2, label=f"AUC={auc_v:.3f}")
        ax.plot([0, 1], [0, 1], "--", color="0.6", lw=1)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(title)
        ax.legend(loc="lower right")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        fig.tight_layout()
        path = save_dir / fname
        fig.savefig(path, dpi=200)
        plt.close(fig)
        written.append(path)

    l1_true = labels_to_l1(y_true5)
    l1_prob = probs5_to_l1(y_prob5)
    _plot_bin(l1_true, l1_prob[:, 1], "L1 EGFR positive vs wild-type", f"{prefix}_l1.png")

    pos = y_true5 > 0
    l2_true = labels_to_l2(y_true5)
    l2_prob = probs5_to_l2(y_prob5)
    _plot_bin(l2_true[pos], l2_prob[pos, 1], "L2 exon 21 vs 19 (EGFR+ only)", f"{prefix}_l2.png")
    l3_true = labels_to_l3(y_true5)
    l3_prob = probs5_to_l3(y_prob5)
    _plot_bin(l3_true[pos], l3_prob[pos, 1], "L3 TP53 co-mutation (EGFR+ only)", f"{prefix}_l3.png")

    y3 = labels_to_three_class(y_true5)
    p3 = probs5_to_three_class(y_prob5)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for i, name in enumerate(THREE_CLASS_NAMES):
        yt = (y3 == i).astype(int)
        if len(np.unique(yt)) < 2:
            continue
        fpr, tpr, _ = roc_curve(yt, p3[:, i])
        ax.plot(fpr, tpr, lw=2, label=f"{name} AUC={_safe_auc(yt, p3[:, i]):.3f}")
    ax.plot([0, 1], [0, 1], "--", color="0.6", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Literature 3-class (one-vs-rest)")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    fig.tight_layout()
    path = save_dir / f"{prefix}_three_class.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    written.append(path)
    return written


def _json_ready(obj):
    if isinstance(obj, dict):
        return {k: _json_ready(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_ready(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, float)):
        x = float(obj)
        return None if np.isnan(x) else x
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def write_reports(
    metrics: Dict[str, object],
    save_dir: Path,
    stem: str = "hierarchical_report",
    run_name: str = "",
) -> Path:
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    md_path = save_dir / f"{stem}.md"
    json_path = save_dir / f"{stem}.json"
    paper_path = save_dir / "paper_tables.md"
    md_path.write_text(render_markdown(metrics), encoding="utf-8")
    json_path.write_text(json.dumps(_json_ready(metrics), ensure_ascii=False, indent=2), encoding="utf-8")
    paper_path.write_text(render_paper_tables(metrics, run_name=run_name), encoding="utf-8")
    return md_path


def evaluate_and_write(
    y_true5: np.ndarray,
    y_pred5: np.ndarray,
    y_prob5: np.ndarray,
    save_dir: Path,
    patient_ids: Optional[Sequence] = None,
    head_probs: Optional[Dict[str, np.ndarray]] = None,
    stem: str = "hierarchical_report",
    run_name: str = "",
    plot: bool = True,
) -> Dict[str, object]:
    metrics = compute_level_metrics(y_true5, y_pred5, y_prob5, head_probs=head_probs)
    if patient_ids is not None and len(patient_ids) == len(y_true5):
        t, p, pr = aggregate_patient_level(y_true5, y_prob5, patient_ids)
        metrics["patient_level"] = compute_level_metrics(t, p, pr)
    write_reports(metrics, save_dir, stem=stem, run_name=run_name)
    if plot:
        try:
            plot_hierarchical_roc(y_true5, y_prob5, Path(save_dir))
        except Exception:
            pass
    return metrics


def metrics_from_predictions_csv(csv_path: Path, save_dir: Optional[Path] = None) -> Dict[str, object]:
    import pandas as pd

    df = pd.read_csv(csv_path)
    y_true = df["true_label"].to_numpy()
    if "pred_label" in df.columns:
        y_pred = df["pred_label"].to_numpy()
    else:
        prob_cols = [c for c in df.columns if c.startswith("prob_")]
        y_pred = df[prob_cols].to_numpy().argmax(axis=1)
    prob_cols = [f"prob_{i}" for i in range(5)]
    if not all(c in df.columns for c in prob_cols):
        raise ValueError(f"{csv_path} 需要列 true_label 与 prob_0..prob_4")
    y_prob = df[prob_cols].to_numpy(dtype=np.float64)
    pids = df["patient_id"].astype(str).tolist() if "patient_id" in df.columns else None
    out = Path(save_dir) if save_dir else Path(csv_path).parent
    return evaluate_and_write(y_true, y_pred, y_prob, out, patient_ids=pids, run_name=Path(csv_path).parent.name)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="L1/L2/L3 与文献 3 类出表")
    parser.add_argument("--predictions", default="", help="含 true_label, prob_0..prob_4 的 CSV")
    parser.add_argument("--save_dir", default="", help="输出目录，默认与 CSV 同目录")
    parser.add_argument(
        "--compare",
        nargs="*",
        default=None,
        help="若干 hierarchical_report.json 或其所在目录，生成 M0–M3 对照表",
    )
    parser.add_argument("--labels", nargs="*", default=None, help="对照表行名，如 M0 M1 M2 M3")
    args = parser.parse_args()
    if args.compare:
        text = compare_runs(args.compare, labels=args.labels)
        dest = Path(args.save_dir) if args.save_dir else Path(args.compare[0])
        dest = dest if dest.is_dir() else dest.parent
        dest.mkdir(parents=True, exist_ok=True)
        outp = dest / "m0_m3_comparison.md"
        outp.write_text(text, encoding="utf-8")
        print(text)
        print(f"写入 {outp}")
    elif args.predictions:
        dest = Path(args.save_dir) if args.save_dir else None
        result = metrics_from_predictions_csv(Path(args.predictions), dest)
        print(render_paper_tables(result))
        five = result.get("five_class", {})
        if isinstance(five, dict):
            print(f"Macro-F1={five.get('macro_f1')}  Macro-AUC={five.get('macro_auc')}")
    else:
        parser.error("需要 --predictions 或 --compare")
