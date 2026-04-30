from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, Iterable, List, cast

import numpy as np
import pandas as pd

try:
    import jieba
except ImportError:  # pragma: no cover - optional dependency fallback
    jieba = None

_TOKEN_PATTERN = re.compile(r"[\w\u4e00-\u9fff]+", re.UNICODE)
_CAMEL_BOUNDARY_PATTERN = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_ALNUM_BOUNDARY_PATTERN = re.compile(r"(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])")
_NON_WORD_PATTERN = re.compile(r"[^0-9A-Za-z\u4e00-\u9fff]+", re.UNICODE)


def _jieba_cut(text: str) -> List[str]:
    if jieba is None:
        return []

    jieba_module = cast(Any, jieba)
    return list(jieba_module.lcut(text))


def _tokenize(text: str) -> List[str]:
    if not text:
        return []

    normalized = str(text).strip()
    if not normalized:
        return []

    normalized = normalized.replace("_", " ")
    normalized = normalized.replace("-", " ")
    normalized = _CAMEL_BOUNDARY_PATTERN.sub(" ", normalized)
    normalized = _ALNUM_BOUNDARY_PATTERN.sub(" ", normalized)
    normalized = _NON_WORD_PATTERN.sub(" ", normalized)

    tokens: List[str] = []
    for chunk in normalized.split():
        if not chunk:
            continue
        if re.search(r"[\u4e00-\u9fff]", chunk):
            jieba_tokens = _jieba_cut(chunk)
            tokens.extend(jieba_tokens if jieba_tokens else _TOKEN_PATTERN.findall(chunk))
        else:
            tokens.append(chunk)

    return [token.lower() for token in tokens if token and token.strip()]


def _signed_hash(token: str, field_alias: str, seed: str, dim: int) -> tuple[int, int]:
    base = f"{seed}|{field_alias}|{token}".encode("utf-8")
    digest = hashlib.blake2b(base, digest_size=8).digest()
    hashed = int.from_bytes(digest, byteorder="big", signed=False)
    idx = hashed % dim
    sign = 1 if (hashed >> 1) & 1 else -1
    return idx, sign


def build_hashed_feature_dataframe(
    dataframe: pd.DataFrame,
    text_features: Iterable[Dict[str, str]],
    hash_dim: int,
    seed: str,
) -> pd.DataFrame:
    feature_frames = []

    for feature in text_features:
        source_column = feature["source"]
        alias = feature["alias"]
        matrix = np.zeros((len(dataframe), hash_dim), dtype=np.float32)

        for row_index, value in enumerate(dataframe[source_column]):
            if pd.isna(value) or not str(value).strip():
                matrix[row_index, :] = np.nan
                continue

            for token in _tokenize(str(value).strip()):
                idx, sign = _signed_hash(token=token, field_alias=alias, seed=seed, dim=hash_dim)
                matrix[row_index, idx] += sign

        column_names = [f"hasher_{alias}_{i}" for i in range(hash_dim)]
        feature_frames.append(pd.DataFrame(matrix, columns=column_names))

    return pd.concat(feature_frames, axis=1)

