"""Allowlist of numeric input fields. No study observations are embedded here."""
from pathlib import Path

import numpy as np
import pandas as pd

from .model import FEATURES, FPG, HBA1C, OUTCOME

# Preserve historical candidate order for tie breaking during screening.
COLUMNS = {
    "age": "年龄",
    "male": "性别_男",
    "han": "民族_汉",
    "height": "身高",
    "weight": "体重",
    "bmi": "BMI",
    "hypertension": "高血压",
    "coronary_heart_disease": "冠心病",
    "copd": "COPD（慢性阻塞性肺疾病）",
    "ckd_stage": "CKD分期（慢性肾病）",
    "cancer_history": "过往肿瘤史",
    "surgery_history": "既往手术史",
    "smoking": "吸烟",
    "alcohol": "饮酒",
    "child_pugh": "ChildPugh",
    "systolic_bp": "收缩压",
    "diastolic_bp": "舒张压",
    "wbc": "白细胞计数（10^9/L）",
    "rbc": "红细胞计数（10^12/L）",
    "hemoglobin": "血红蛋白（g/L）",
    "hematocrit": "红细胞比容（%）",
    "platelets": "血小板计数（10^9/L）",
    "neutrophil_pct": "中性粒细胞百分数",
    "lymphocyte_pct": "淋巴细胞百分数（%）",
    "monocyte_pct": "单核细胞百分数（%）",
    "eosinophil_pct": "嗜酸性粒细胞百分数（%）",
    "basophil_pct": "嗜碱性粒细胞百分数（%）",
    "luc_pct": "未染色大细胞百分数（%）",
    "neutrophils": "中性粒细胞绝对值（10^9/L）",
    "lymphocytes": "淋巴细胞绝对值（10^9/L）",
    "monocytes": "单核细绝对值（10^9/L）",
    "eosinophils": "嗜酸性粒细胞绝对值（10^9/L）",
    "basophils": "嗜碱性粒细胞绝对值（10^9/L）",
    "luc": "未染色大细胞绝对数（10^9/L）",
    "mcv": "平均红细胞体积（fL）",
    "mch": "平均红细胞血红蛋白含量（pg）",
    "mchc": "平均红细胞血红蛋白浓度（g/L）",
    "hemoglobin_concentration_mean": "血红蛋白浓度均值（g/L）",
    "hemoglobin_content_mean": "血红蛋白含量均值（pg）",
    "rdw_cv": "红细胞体积分布宽度变异度（%）",
    "hdw": "血红蛋白浓度分布宽度（g/L）",
    "mpv": "平均血小板体积（fL）",
    "pdw": "血小板体积分布宽度（fL）",
    "plateletcrit": "血小板比容（%）",
    "lobularity_index": "分叶指数（%）",
    "fpg": "葡萄糖",
    "hba1c": "糖化血红蛋白",
    "c_peptide": "C肽",
    "insulin": "胰岛素",
    "total_protein": "总蛋白",
    "albumin": "白蛋白",
    "globulin": "球蛋白",
    "albumin_globulin_ratio": "白蛋白/球蛋白",
    "alt": "丙氨酸氨基转移酶",
    "mitochondrial_ast": "AST线粒体同工酶",
    "alp": "碱性磷酸酶",
    "ggt": "r-谷氨酰转肽酶",
    "total_bilirubin": "总胆红素",
    "conjugated_bilirubin": "结合胆红素",
    "unconjugated_bilirubin": "游离胆红素",
    "total_bile_acids": "总胆汁酸",
    "cholinesterase": "胆碱脂酶",
    "prealbumin": "前白蛋白",
    "urea": "尿素",
    "creatinine": "肌酐",
    "uric_acid": "尿酸",
    "retinol_binding_protein": "视黄醇结合蛋白",
    "beta2_microglobulin": "β2微球蛋白",
    "cystatin_c": "胱抑素C",
    "egfr": "肾小球滤过率(估算值)",
    "sodium": "钠",
    "potassium": "钾",
    "chloride": "氯",
    "carbon_dioxide": "二氧化碳",
    "anion_gap": "阴离子间隙",
    "total_calcium": "总钙",
    "magnesium": "镁",
    "phosphate": "无机磷",
    "prothrombin_activity": "血浆凝血酶原活动度",
    "inr": "国际正常化(凝血活酶时间)比值",
    "pt_ratio": "凝血酶原时间比值",
    "pt": "血浆凝血酶原时间",
    "aptt": "活化部分凝血活酶时间",
    "aptt_ratio": "活化部分凝血活酶时间比值",
    "fibrinogen": "血浆纤维蛋白原含量测定",
    "fibrinogen_time": "血浆纤维蛋白原测定时间",
    "thrombin_time": "血浆凝血酶时间",
    "thrombin_time_ratio": "血浆凝血酶时间比值",
    "antithrombin_activity": "抗凝血酶活性测定",
    "d_dimer": "D-二聚体测定",
    "scc_antigen": "鳞状上皮细胞癌抗原",
    "ca19_9": "糖类抗原19-9",
    "afp": "甲胎蛋白",
    "cea": "癌胚抗原",
    "ca72_4": "糖类抗原72-4",
    "crp": "CRP",
}
DESCRIPTIVE = [COLUMNS[k] for k in (
    "male", "hypertension", "child_pugh", "hemoglobin", "platelets",
    "albumin", "total_bilirubin", "inr"
)]
IDENTIFIER = "StudyID"
ALIASES = {**COLUMNS, "outcome": OUTCOME, "study_id": IDENTIFIER}
CORE = [*FEATURES, FPG]
FULL_TASKS = {"development", "model-screen", "missingness"}


def demo_frame():
    """Artificial software fixture. No study values or fitted weights."""
    rng = np.random.default_rng(813)
    n = 160
    x = pd.DataFrame(rng.normal(size=(n, len(COLUMNS))), columns=list(COLUMNS))
    for col in ("male", "hypertension", "smoking", "alcohol", "han", "cancer_history",
                "surgery_history", "copd", "coronary_heart_disease"):
        x[col] = rng.integers(0, 2, n)
    x["child_pugh"] = rng.integers(1, 4, n)
    x["age"] = rng.integers(30, 80, n)
    x["hba1c"] = rng.uniform(4, 6.4, n)
    x["fpg"] = rng.uniform(4, 6.9, n)
    for col in ("creatinine", "pdw", "conjugated_bilirubin", "unconjugated_bilirubin",
                "anion_gap", "platelets", "hemoglobin", "albumin", "inr", "total_bilirubin"):
        x[col] = np.exp(2 + 0.4 * x[col])
    score = (x.hba1c - 5) + 0.03 * (x.age - 55) + rng.normal(size=n)
    x["outcome"] = (score > 0.8).astype(int)
    for col in ("pdw", "creatinine", "albumin", "conjugated_bilirubin",
                "unconjugated_bilirubin", "anion_gap", "child_pugh", "bmi"):
        x.loc[rng.random(n) < 0.1, col] = np.nan
    return x


def read_input(path: Path, sheet: str):
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, encoding="utf-8-sig")
    if path.suffix.lower() == ".xlsx":
        return pd.read_excel(path, sheet_name=sheet, engine="openpyxl")
    raise ValueError("Supply one UTF-8 CSV or an XLSX workbook.")


def prepare(data, tasks, *, demo=False):
    """Keep optional pseudonyms separate and preserve input order for splitting."""
    frame = data.rename(columns=ALIASES)
    if not frame.columns.is_unique:
        raise ValueError("Duplicate alias. Supply only one header per variable.")
    allowed = set(COLUMNS.values()) | {IDENTIFIER, OUTCOME, "组别"}
    if set(frame.columns) - allowed:
        raise ValueError("Unexpected fields. Remove identifiers, extra outcomes and free text.")
    required = set(CORE + [OUTCOME])
    if FULL_TASKS.intersection(tasks):
        required.update(COLUMNS.values())
    if "descriptive" in tasks:
        required.update(DESCRIPTIVE)
    if not required.issubset(frame.columns):
        missing = [k for k, v in ALIASES.items() if v in required - set(frame.columns)]
        raise ValueError("Missing analysis fields: " + ", ".join(missing))
    fields = [v for v in COLUMNS.values() if v in frame.columns]
    numeric = frame[fields + [OUTCOME]].reset_index(drop=True)
    if any(not pd.api.types.is_numeric_dtype(c) for c in numeric.dtypes):
        raise ValueError("Use numeric columns and blanks for missing values.")
    if np.isinf(numeric.to_numpy(dtype=float)).any():
        raise ValueError("Infinite values in analysis fields.")
    y = numeric.pop(OUTCOME)
    if y.isna().any() or set(y.unique()) != {0, 1}:
        raise ValueError("The outcome must be complete with both 0 and 1 present.")
    if not demo and (len(y) != 119 or y.sum() != 35):
        raise ValueError("The manuscript reproduction requires 119 rows and 35 positive outcomes.")
    if not numeric[FPG].lt(7).all() or not numeric[HBA1C].lt(6.5).all():
        raise ValueError("Both fasting markers must be observed and below eligibility cutoffs.")
    if not numeric["年龄"].ge(18).all():
        raise ValueError("Eligibility requires a recorded age of at least 18 years.")
    if numeric[CORE].notna().sum().min() < 2:
        raise ValueError("Insufficient observations in a required predictor.")
    order = np.arange(len(y))
    if IDENTIFIER in frame:
        ids = frame[IDENTIFIER]
        if (not pd.api.types.is_numeric_dtype(ids) or ids.isna().any()
                or not np.isfinite(ids).all() or not ids.mod(1).eq(0).all()
                or ids.duplicated().any()):
            raise ValueError("Optional study_id must be a unique integer research code.")
        order = np.argsort(ids.to_numpy())
    return numeric, y.astype(int), order

