"""FastText preprocessing.

This module reads the raw Excel file, extracts the known columns by position,
normalizes mixed Chinese/English text, and writes a fastText supervised
training file.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Union

import jieba
import pandas as pd
import wordninja
import json

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_PREPROCESS_CONFIG_PATH = _PROJECT_ROOT / "config" / "fasttext_preprocess_config.json"

def _load_preprocess_config() -> dict:
    try:
        with open(_PREPROCESS_CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}

_PREPROCESS_CFG = _load_preprocess_config()

# Map config indexes into a name->index mapping used in the module
_COL_CFG = _PREPROCESS_CFG.get("columns", {})
COLUMN_INDEXES = {
    "schema": _COL_CFG.get("schema_idx", 0),
    "table_name": _COL_CFG.get("table_name_idx", 1),
    "table_comment": _COL_CFG.get("table_comment_idx", 6),
    "column_name": _COL_CFG.get("column_name_idx", 7),
    "column_comment": _COL_CFG.get("column_comment_idx", 13),
    "label": _COL_CFG.get("label_idx", 14),
    "column_type": _COL_CFG.get("column_type_idx", 17),
    "column_length": _COL_CFG.get("column_length_idx", 18),
}

_TOKEN_CFG = _PREPROCESS_CFG.get("tokenization", {"lowercase_english": True, "use_jieba": True, "use_wordninja": True})
_PREFIXES = _PREPROCESS_CFG.get("prefixes", {
    "db": "db__",
    "tbl": "tbl__",
    "tbl_cmt": "tbl_cmt__",
    "col": "col__",
    "col_cmt": "col_cmt__",
    "typ": "typ__",
    "len": "len__",
})

from src.fasttext.io_utils import ensure_dirs, read_excel, write_lines


SOURCE_COLUMN_INDEXES = {
    "schema": 0,
    "table_name": 1,
    "table_comment": 6,
    "column_name": 7,
    "column_comment": 13,
    "label": 14,
    "column_type": 17,
    "column_length": 18,
}


def _is_missing(value: object) -> bool:
    return value is None or (isinstance(value, float) and pd.isna(value)) or pd.isna(value)


def _stringify(value: object) -> str:
    if _is_missing(value):
        return ""
    return str(value).strip()


def _normalize_text(value: object) -> str:
    text = _stringify(value)
    # only lowercase English if configured
    if _TOKEN_CFG.get("lowercase_english", True):
        text = text.lower()
    if not text:
        return ""
    text = re.sub(r"[_/\\\-]+", " ", text)
    text = re.sub(r"[^\u4e00-\u9fff0-9a-zA-Z]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _tokenize_chunk(chunk: str) -> list[str]:
    tokens: list[str] = []
    for part in re.findall(r"[\u4e00-\u9fff]+|[a-zA-Z]+|\d+", chunk):
        if re.fullmatch(r"[\u4e00-\u9fff]+", part):
            tokens.extend(token for token in jieba.lcut(part) if token.strip())
        elif re.fullmatch(r"[a-zA-Z]+", part):
            tokens.extend(token for token in wordninja.split(part) if token.strip())
        else:
            tokens.append(part)
    return tokens


def tokenize_mixed(value: object) -> list[str]:
    """Tokenize mixed Chinese/English text into a flat token list."""

    normalized = _normalize_text(value)
    if not normalized:
        return []

    tokens: list[str] = []
    for chunk in normalized.split():
        tokens.extend(_tokenize_chunk(chunk))
    return tokens


def _prefixed_tokens(prefix: str, value: object) -> list[str]:
    return [f"{prefix}{token}" for token in tokenize_mixed(value)]


def _normalize_label(value: object) -> str:
    label = _normalize_text(value).replace(" ", "")
    return label


def _format_length(value: object) -> str:
    text = _stringify(value)
    if not text:
        return ""
    if re.fullmatch(r"\d+\.0", text):
        return text[:-2]
    return text


def _build_source_dataframe(excel_path: Path) -> pd.DataFrame:
    raw_df = read_excel(excel_path)
    if raw_df.shape[1] <= max(COLUMN_INDEXES.values()):
        raise ValueError(
            "Excel列数不足，无法按固定位置读取schema/tableName/tableComment/columnName/columnComment/label/columnType/columnLength。"
        )

    # If the configured label column appears mostly empty, attempt to auto-detect
    # a better label column by choosing the column with the largest number of
    # distinct non-empty string values.
    default_label_idx = COLUMN_INDEXES["label"]
    total_rows = len(raw_df)
    non_empty_label = raw_df.iloc[:, default_label_idx].notna().sum()
    if total_rows > 0 and non_empty_label < max(1, int(total_rows * 0.1)):
        # Try to find a candidate label column
        best_idx = default_label_idx
        best_count = non_empty_label
        for idx in range(raw_df.shape[1]):
            col = raw_df.iloc[:, idx].dropna().astype(str).str.strip()
            col = col[col != ""]
            unique_count = col.nunique()
            if unique_count > best_count:
                best_count = unique_count
                best_idx = idx

        if best_idx != default_label_idx:
            print(f"[preprocess] default label column {default_label_idx} mostly empty ({non_empty_label}/{total_rows}); using column {best_idx} as label instead.")
            COLUMN_INDEXES["label"] = best_idx

    return pd.DataFrame(
        {
            "schema": raw_df.iloc[:, COLUMN_INDEXES["schema"]],
            "table_name": raw_df.iloc[:, COLUMN_INDEXES["table_name"]],
            "table_comment": raw_df.iloc[:, COLUMN_INDEXES["table_comment"]],
            "column_name": raw_df.iloc[:, COLUMN_INDEXES["column_name"]],
            "column_comment": raw_df.iloc[:, COLUMN_INDEXES["column_comment"]],
            "label": raw_df.iloc[:, COLUMN_INDEXES["label"]],
            "column_type": raw_df.iloc[:, COLUMN_INDEXES["column_type"]],
            "column_length": raw_df.iloc[:, COLUMN_INDEXES["column_length"]],
        }
    )


def build_fasttext_line(row: pd.Series) -> str:
    """Build a single fastText supervised line from a normalized row."""

    label = _normalize_label(row.get("label")) or "unknown"
    tokens = [f"__label__{label}"]

    schema_tokens = _prefixed_tokens(_PREFIXES.get("db", "db__"), row.get("schema"))
    table_tokens = _prefixed_tokens(_PREFIXES.get("tbl", "tbl__"), row.get("table_name"))
    table_comment_tokens = _prefixed_tokens(_PREFIXES.get("tbl_cmt", "tbl_cmt__"), row.get("table_comment"))
    column_name_tokens = _prefixed_tokens(_PREFIXES.get("col", "col__"), row.get("column_name"))
    column_comment_tokens = _prefixed_tokens(_PREFIXES.get("col_cmt", "col_cmt__"), row.get("column_comment"))

    tokens.extend(schema_tokens)
    tokens.extend(table_tokens)
    tokens.extend(table_comment_tokens)
    tokens.extend(column_name_tokens)
    tokens.extend(column_comment_tokens)

    column_type = _stringify(row.get("column_type")).lower()
    if column_type:
        tokens.append(f"{_PREFIXES.get('typ','typ__')}{column_type}")

    column_length = _format_length(row.get("column_length"))
    if column_length:
        tokens.append(f"{_PREFIXES.get('len','len__')}{column_length}")

    return " ".join(tokens)


def process_excel_to_fasttext(
    input_path: Union[str, Path], output_path: Union[str, Path], include_label: bool = True
) -> Path:
    """Process the Excel into fastText lines.

    If include_label is True (default) each line begins with __label__... (for training).
    If False, the label prefix is omitted (for prediction/inference input).
    """
    excel_path = Path(input_path)
    output_path = Path(output_path)

    dataframe = _build_source_dataframe(excel_path)
    if include_label:
        lines = [build_fasttext_line(row) for _, row in dataframe.iterrows()]
    else:
        # Build lines without the leading label token
        def _line_no_label(row: pd.Series) -> str:
            full = build_fasttext_line(row)
            # remove leading __label__... token if present
            parts = full.split()
            if parts and parts[0].startswith("__label__"):
                return " ".join(parts[1:])
            return full

        lines = [_line_no_label(row) for _, row in dataframe.iterrows()]

    ensure_dirs([output_path.parent])
    write_lines(output_path, lines)
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="input excel file")
    parser.add_argument("--output", required=True, help="output txt file")
    parser.add_argument("--no-label", dest="include_label", action="store_false", help="Do not include __label__ prefix (for prediction).")
    args = parser.parse_args()

    output_file = process_excel_to_fasttext(args.input, args.output, include_label=bool(getattr(args, 'include_label', True)))
    print("wrote", output_file)


