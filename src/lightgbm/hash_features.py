from __future__ import annotations

import hashlib
import re
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd

_TOKEN_PATTERN = re.compile(r"[\w\u4e00-\u9fff]+", re.UNICODE)


def _tokenize(text: str) -> List[str]:
    tokens = _TOKEN_PATTERN.findall(text.lower())
    return tokens if tokens else [text.lower()] if text else []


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
        matrix = np.zeros((len(dataframe), hash_dim), dtype=np.int32)

        for row_index, value in enumerate(dataframe[source_column].fillna("").astype(str)):
            for token in _tokenize(value.strip()):
                idx, sign = _signed_hash(token=token, field_alias=alias, seed=seed, dim=hash_dim)
                matrix[row_index, idx] += sign

        column_names = [f"hasher_{alias}_{i}" for i in range(hash_dim)]
        feature_frames.append(pd.DataFrame(matrix, columns=column_names))

    return pd.concat(feature_frames, axis=1)

