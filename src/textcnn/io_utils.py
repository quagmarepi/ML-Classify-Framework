from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
from src.fasttext.preprocess import tokenize_mixed

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_PREPROCESS_CONFIG_PATH = _PROJECT_ROOT / "config" / "textcnn_preprocess_config.json"


def load_preprocess_config() -> Dict[str, Any]:
    if not _PREPROCESS_CONFIG_PATH.exists():
        raise FileNotFoundError(f"未找到TextCNN预处理配置文件：{_PREPROCESS_CONFIG_PATH}")
    return json.loads(_PREPROCESS_CONFIG_PATH.read_text(encoding="utf-8"))


def _normalize_cell_value(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if not text:
        return ""
    # collapse internal whitespace to single space but keep token boundaries
    return re.sub(r"\s+", " ", text)


def normalize_label(value: object) -> str:
    # mimic fastText label normalization: normalize and remove spaces
    text = _normalize_cell_value(value)
    return text.replace(" ", "")


def normalize_column_length(value: object) -> str:
    text = _normalize_cell_value(value)
    if not text:
        return ""
    if re.fullmatch(r"\d+\.0", text):
        return text[:-2]
    return text


def read_source_dataframe(excel_path: Path) -> pd.DataFrame:
    cfg = load_preprocess_config()
    columns = cfg["columns"]
    raw_df = pd.read_excel(excel_path, dtype=str, header=0)

    idx_map = {
        "schema": columns["schema_idx"],
        "table_name": columns["table_name_idx"],
        "table_comment": columns["table_comment_idx"],
        "column_name": columns["column_name_idx"],
        "column_comment": columns["column_comment_idx"],
        "label": columns["label_idx"],
        "column_type": columns["column_type_idx"],
        "column_length": columns["column_length_idx"],
    }

    max_idx = max(idx_map.values())
    if raw_df.shape[1] <= max_idx:
        raise ValueError(f"Excel列数不足，至少需要到第{max_idx + 1}列。")

    result = pd.DataFrame(
        {key: raw_df.iloc[:, idx].map(_normalize_cell_value) for key, idx in idx_map.items()}
    )
    result["column_length"] = result["column_length"].map(normalize_column_length)
    result["label"] = result["label"].map(normalize_label)
    return result


def build_feature_text(row: pd.Series, cfg: Optional[Dict[str, Any]] = None) -> str:
    cfg = cfg or load_preprocess_config()
    prefixes = cfg["prefixes"]
    normalize_cfg = cfg.get("normalize", {})
    lowercase_english = bool(normalize_cfg.get("lowercase_english", True))

    def _field_token(prefix_key: str, value: object) -> str:
        # tokenize the field using fastText tokenizer (jieba + wordninja)
        tokens = tokenize_mixed(value)
        if not tokens:
            return ""
        if lowercase_english:
            tokens = [t.lower() for t in tokens]
        return " ".join(f"{prefixes[prefix_key]}{t}" for t in tokens)

    # build token lists for each field and join with spaces
    field_parts = [
        _field_token("db", row.get("schema", "")),
        _field_token("tbl", row.get("table_name", "")),
        _field_token("tbl_cmt", row.get("table_comment", "")),
        _field_token("col", row.get("column_name", "")),
        _field_token("col_cmt", row.get("column_comment", "")),
    ]
    tokens = [part for part in field_parts if part]

    column_type = _normalize_cell_value(row.get("column_type", ""))
    if column_type:
        if lowercase_english:
            column_type = column_type.lower()
        tokens.append(f"{prefixes['typ']}{column_type}")

    column_length = normalize_column_length(row.get("column_length", ""))
    if column_length:
        tokens.append(f"{prefixes['len']}{column_length}")

    # tokens may contain sub-phrases (space-separated); ensure single flattened string
    flat_tokens = []
    for part in tokens:
        flat_tokens.extend(part.split())
    return " ".join(flat_tokens)


def build_training_line(row: pd.Series, cfg: Optional[Dict[str, Any]] = None) -> str:
    feature_text = build_feature_text(row, cfg=cfg)
    label_text = normalize_label(row.get("label", ""))
    if not feature_text or not label_text:
        return ""
    return f"{feature_text}\t{label_text}"


def build_prediction_line(row: pd.Series, cfg: Optional[Dict[str, Any]] = None) -> str:
    return build_feature_text(row, cfg=cfg)


def write_lines(path: Path, lines: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for line in lines:
            handle.write(line.rstrip() + "\n")
    return path


def write_json(path: Path, payload: Dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path

