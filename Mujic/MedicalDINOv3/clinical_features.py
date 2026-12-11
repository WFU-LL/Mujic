"""16维结构化临床特征提取（与主项目 dataset.py 口径一致）。"""

from __future__ import annotations

import math
import re
from typing import Any, Dict

import torch


def parse_overlay_position(overlay_filename: str) -> Dict[str, Any]:
    m = re.match(r"(\d+)_Im(\d+)_(\d+)_overlay\.png", str(overlay_filename))
    if not m:
        return {"slice_num": None, "total_slices": None, "position_ratio": None}
    _, s, t = m.groups()
    s_i, t_i = int(s), int(t)
    ratio = float(s_i) / float(t_i) if t_i > 0 else None
    return {"slice_num": s_i, "total_slices": t_i, "position_ratio": ratio}


def extract_clinical_features_16(row: Any) -> torch.Tensor:
    """
    [age, HU, size, gender(2), smoke(3), CEA, bias, pos_ratio, region(5)] => 16
    """
    case_desc = str(row.get("case_description", ""))

    age = row.get("age", 60)
    try:
        age_num = float(age)
        if age_num <= 0 or age_num > 120:
            age_num = 60.0
    except Exception:
        m = re.search(r"(\d{2,3})岁", case_desc)
        age_num = float(m.group(1)) if m else 60.0
    age_feat = age_num / 100.0

    raw_bmi = str(row.get("bmi", ""))
    m = re.search(r"(-?\d+)\s*Hounsfield", raw_bmi, re.IGNORECASE)
    if not m:
        m = re.search(r"密度.*?(-?\d+)H", case_desc)
    if not m:
        m = re.search(r"密度测量值为\s*(-?\d+)", case_desc)
    if m:
        try:
            hu = float(m.group(1))
        except Exception:
            hu = 0.0
    else:
        hu = 0.0
    hu = max(-1000.0, min(1000.0, hu))
    hu_feat = (hu + 1000.0) / 2000.0

    size_str = str(row.get("tumor_size", ""))
    max_d = None
    m = re.search(r"(\d+(?:\.\d+)?)[xX*](\d+(?:\.\d+)?)", size_str)
    if m:
        d1, d2 = float(m.group(1)), float(m.group(2))
        max_d = max(d1, d2)
        if "mm" in size_str.lower():
            max_d /= 10.0
    else:
        try:
            val = float(re.sub(r"[^\d\.]", "", size_str))
            max_d = val / 10.0 if "mm" in size_str else val
        except Exception:
            m = re.search(r"大小为(\d+)[xX*](\d+)mm", case_desc)
            if m:
                max_d = max(float(m.group(1)), float(m.group(2))) / 10.0
    if max_d is None:
        max_d = 3.0
    size_feat = min(10.0, float(max_d)) / 10.0

    gender = str(row.get("gender", "")).lower()
    if gender in ["male", "m", "男", "男性"]:
        g = [1.0, 0.0]
    elif gender in ["female", "f", "女", "女性"]:
        g = [0.0, 1.0]
    else:
        g = [0.0, 0.0]

    smoking = str(row.get("smoking_status", "")).lower()
    if smoking in ["never", "从不", "无"]:
        sm = [1.0, 0.0, 0.0]
    elif smoking in ["former", "曾经", "戒烟"]:
        sm = [0.0, 1.0, 0.0]
    elif smoking in ["current", "当前", "吸烟"]:
        sm = [0.0, 0.0, 1.0]
    else:
        sm = [0.0, 0.0, 0.0]

    cea = 0.0
    m = re.search(r"cea数值[：:]\s*(\d+(?:\.\d+)?)", case_desc, re.IGNORECASE)
    if m:
        try:
            cea = min(1.0, math.log1p(float(m.group(1))) / 6.0)
        except Exception:
            cea = 0.0

    pos = parse_overlay_position(str(row.get("overlays_image", "")))
    ratio = float(pos["position_ratio"]) if pos.get("position_ratio") is not None else 0.5
    region = [0.0, 0.0, 0.0, 0.0, 0.0]
    if ratio < 0.15:
        region[0] = 1.0
    elif ratio < 0.35:
        region[1] = 1.0
    elif ratio < 0.55:
        region[2] = 1.0
    elif ratio < 0.75:
        region[3] = 1.0
    else:
        region[4] = 1.0

    feats = [age_feat, hu_feat, size_feat] + g + sm + [cea, 1.0, ratio] + region
    if len(feats) != 16:
        raise RuntimeError(f"clinical feature length != 16: {len(feats)}")
    return torch.tensor(feats, dtype=torch.float32)
