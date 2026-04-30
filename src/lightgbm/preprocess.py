from __future__ import annotations

import json
import re
from importlib import metadata
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from src.lightgbm.hash_features import build_hashed_feature_dataframe
from src.lightgbm.io_utils import write_outputs


MIN_OPENPYXL_VERSION = "3.1.5"
_SAMPLE_SPLIT_PATTERN = re.compile(r"[,，]")
_CHINESE_PATTERN = re.compile(r"[\u4e00-\u9fff]")
_CHINESE_ONLY_PATTERN = re.compile(r"^[\u4e00-\u9fff]+$")
_ENGLISH_PATTERN = re.compile(r"[A-Za-z]")
_ENGLISH_ONLY_PATTERN = re.compile(r"^[A-Za-z]+$")
_NUMBER_PATTERN = re.compile(r"\d")
_NUMBER_ONLY_PATTERN = re.compile(r"^\d+$")


SAMPLE_FEATURE_NAMES = [
    "sample_f1_min_length",
    "sample_f2_max_length",
    "sample_f3_length_range",
    "sample_f4_has_chinese",
    "sample_f5_only_chinese",
    "sample_f6_has_english",
    "sample_f7_only_english",
    "sample_f8_has_number",
    "sample_f9_only_number",
    "sample_f10_has_duplicate",
    "sample_f11_has_dot",
    "sample_f12_has_slash",
    "sample_f13_has_backslash",
    "sample_f14_has_hyphen",
    "sample_f15_has_underscore",
    "sample_f16_has_colon",
    "sample_f17_has_space",
]


def _normalize_cell_value(value: object) -> object:
    if pd.isna(value):
        return pd.NA

    text = str(value).strip()
    if not text:
        return pd.NA
    return text


def _version_tuple(version_text: str) -> Tuple[int, int, int]:
    numbers = [int(item) for item in re.findall(r"\d+", version_text)[:3]]
    while len(numbers) < 3:
        numbers.append(0)
    return numbers[0], numbers[1], numbers[2]


def _ensure_openpyxl_version() -> None:
    try:
        installed = metadata.version("openpyxl")
    except metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            "缺少依赖 openpyxl，请执行：python -m pip install -U \"openpyxl>=3.1.5\""
        ) from exc

    if _version_tuple(installed) < _version_tuple(MIN_OPENPYXL_VERSION):
        raise RuntimeError(
            f"openpyxl版本过低（当前 {installed}，要求 >= {MIN_OPENPYXL_VERSION}）。"
            "请执行：python -m pip install -U \"openpyxl>=3.1.5\""
        )


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_config() -> Dict:
    config_path = _project_root() / "config" / "lightgbm_preprocess_config.json"
    return json.loads(config_path.read_text(encoding="utf-8"))


def _load_train_config(project_root: Path) -> Dict:
    config_path = project_root / "config" / "lightgbm_train_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"未找到训练配置文件：{config_path}")
    return json.loads(config_path.read_text(encoding="utf-8"))


def _load_columns(excel_path: Path, column_config: Dict[str, int]) -> pd.DataFrame:
    _ensure_openpyxl_version()
    # Excel first row is treated as header; data starts from the second row.
    dataframe = pd.read_excel(excel_path, dtype=str, header=0)
    idx_map = {
        "schema": column_config["schema_idx"],
        "table_name": column_config["table_name_idx"],
        "table_comment": column_config["table_comment_idx"],
        "column_name": column_config["column_name_idx"],
        "column_comment": column_config["column_comment_idx"],
        "label": column_config["label_idx"],
        "column_type": column_config["column_type_idx"],
        "column_length": column_config["column_length_idx"],
        "sample_data": column_config["sample_data_idx"],
    }

    max_idx = max(idx_map.values())
    if dataframe.shape[1] <= max_idx:
        raise ValueError(f"Excel列数不足，至少需要到第{max_idx + 1}列。")

    result = pd.DataFrame({
        key: dataframe.iloc[:, idx].map(_normalize_cell_value) for key, idx in idx_map.items()
    })
    return result


def _encode_series(series: pd.Series) -> Tuple[pd.Series, Dict[str, str]]:
    value_to_id: Dict[str, int] = {}
    encoded_values = []

    for raw_value in series:
        if pd.isna(raw_value):
            encoded_values.append(pd.NA)
            continue

        value = str(raw_value).strip()
        if not value:
            encoded_values.append(pd.NA)
            continue

        if value not in value_to_id:
            value_to_id[value] = len(value_to_id)
        encoded_values.append(value_to_id[value])

    id_to_value = {str(idx): value for value, idx in value_to_id.items()}
    return pd.Series(encoded_values, index=series.index, dtype="Int64"), id_to_value


def _parse_column_length_value(raw_value: str) -> int | float | None:
    text = str(raw_value).strip()
    if not text:
        return None

    # Treat one comma between digits as a decimal separator, e.g. "5,2" -> "5.2".
    if re.fullmatch(r"[+-]?\d+,\d+", text):
        text = text.replace(",", ".")
    elif "," in text:
        return None

    parsed = pd.to_numeric(text, errors="coerce")
    if pd.isna(parsed):
        return None

    parsed_float = float(parsed)
    if parsed_float.is_integer():
        return int(parsed_float)
    return parsed_float


def _parse_column_length_series(series: pd.Series) -> pd.Series:
    return series.apply(_parse_column_length_value)


def _split_sample_values(raw_value: str) -> List[str]:
    text = str(raw_value).strip()
    if not text:
        return []
    return [item.strip() for item in _SAMPLE_SPLIT_PATTERN.split(text) if item and item.strip()]


def _build_sample_data_features(series: pd.Series) -> pd.DataFrame:
    rows = []

    for raw_value in series:
        if pd.isna(raw_value) or not str(raw_value).strip():
            rows.append({
                "sample_f1_min_length": pd.NA,
                "sample_f2_max_length": pd.NA,
                "sample_f3_length_range": pd.NA,
                "sample_f4_has_chinese": pd.NA,
                "sample_f5_only_chinese": pd.NA,
                "sample_f6_has_english": pd.NA,
                "sample_f7_only_english": pd.NA,
                "sample_f8_has_number": pd.NA,
                "sample_f9_only_number": pd.NA,
                "sample_f10_has_duplicate": pd.NA,
                "sample_f11_has_dot": pd.NA,
                "sample_f12_has_slash": pd.NA,
                "sample_f13_has_backslash": pd.NA,
                "sample_f14_has_hyphen": pd.NA,
                "sample_f15_has_underscore": pd.NA,
                "sample_f16_has_colon": pd.NA,
                "sample_f17_has_space": pd.NA,
            })
            continue

        items = _split_sample_values(raw_value)
        if not items:
            rows.append({
                "sample_f1_min_length": pd.NA,
                "sample_f2_max_length": pd.NA,
                "sample_f3_length_range": pd.NA,
                "sample_f4_has_chinese": pd.NA,
                "sample_f5_only_chinese": pd.NA,
                "sample_f6_has_english": pd.NA,
                "sample_f7_only_english": pd.NA,
                "sample_f8_has_number": pd.NA,
                "sample_f9_only_number": pd.NA,
                "sample_f10_has_duplicate": pd.NA,
                "sample_f11_has_dot": pd.NA,
                "sample_f12_has_slash": pd.NA,
                "sample_f13_has_backslash": pd.NA,
                "sample_f14_has_hyphen": pd.NA,
                "sample_f15_has_underscore": pd.NA,
                "sample_f16_has_colon": pd.NA,
                "sample_f17_has_space": pd.NA,
            })
            continue

        lengths = [len(item) for item in items]
        has_chinese = any(_CHINESE_PATTERN.search(item) for item in items)
        only_chinese = any(_CHINESE_ONLY_PATTERN.fullmatch(item) for item in items)
        has_english = any(_ENGLISH_PATTERN.search(item) for item in items)
        only_english = any(_ENGLISH_ONLY_PATTERN.fullmatch(item) for item in items)
        has_number = any(_NUMBER_PATTERN.search(item) for item in items)
        only_number = any(_NUMBER_ONLY_PATTERN.fullmatch(item) for item in items)

        rows.append(
            {
                "sample_f1_min_length": min(lengths) if lengths else 0,
                "sample_f2_max_length": max(lengths) if lengths else 0,
                "sample_f3_length_range": (max(lengths) - min(lengths)) if lengths else 0,
                "sample_f4_has_chinese": int(has_chinese),
                "sample_f5_only_chinese": int(only_chinese),
                "sample_f6_has_english": int(has_english),
                "sample_f7_only_english": int(only_english),
                "sample_f8_has_number": int(has_number),
                "sample_f9_only_number": int(only_number),
                "sample_f10_has_duplicate": int(bool(items) and len(set(items)) < len(items)),
                "sample_f11_has_dot": int(any("." in item for item in items)),
                "sample_f12_has_slash": int(any("/" in item for item in items)),
                "sample_f13_has_backslash": int(any("\\" in item for item in items)),
                "sample_f14_has_hyphen": int(any("-" in item for item in items)),
                "sample_f15_has_underscore": int(any("_" in item for item in items)),
                "sample_f16_has_colon": int(any(":" in item for item in items)),
                "sample_f17_has_space": int(any(" " in item for item in items)),
            }
        )

    return pd.DataFrame(rows, index=series.index).astype("Int64")


def _load_mission_log(project_root: Path, missioncode: str) -> Dict:
    log_path = project_root / "logs" / f"lightgbm_{missioncode}.txt"
    if not log_path.exists():
        raise FileNotFoundError(f"未找到任务日志：{log_path}")
    return json.loads(log_path.read_text(encoding="utf-8"))


def _encode_series_with_mapping(series: pd.Series, id_to_value: Dict[str, str], field_name: str) -> pd.Series:
    value_to_id = {str(value): int(idx) for idx, value in id_to_value.items()}
    encoded_values = []
    unknown_values = set()

    for raw_value in series:
        if pd.isna(raw_value):
            encoded_values.append(pd.NA)
            continue

        value = str(raw_value).strip()
        if not value:
            encoded_values.append(pd.NA)
            continue

        if value not in value_to_id:
            unknown_values.add(value)
            encoded_values.append(None)
            continue
        encoded_values.append(value_to_id[value])

    if unknown_values:
        sample = ", ".join(repr(item) for item in sorted(unknown_values)[:5])
        raise ValueError(f"字段 {field_name} 存在映射外取值：{sample}")

    return pd.Series(encoded_values, index=series.index, dtype="Int64")


def _decode_label_ids(label_ids: pd.Series, id_to_value: Dict[str, str]) -> pd.Series:
    decoded = []
    for label_id in label_ids.astype("int64"):
        key = str(int(label_id))
        if key not in id_to_value:
            raise ValueError(f"预测label编码 {key} 不在任务映射表中。")
        decoded.append(id_to_value[key])
    return pd.Series(decoded, index=label_ids.index, dtype="object")


def _build_feature_dataframe(
    base_df: pd.DataFrame,
    cfg: Dict,
    encoding_mapping: Dict[str, Dict[str, str]],
    require_label_mapping: bool = True,
) -> pd.DataFrame:
    # Prediction mode does not require input label mapping; labels are filled by model outputs later.
    if require_label_mapping:
        label_encoded = _encode_series_with_mapping(base_df["label"], encoding_mapping["label"], "label")
    else:
        label_encoded = pd.Series([pd.NA] * len(base_df), index=base_df.index, dtype="Int64")
    schema_encoded = _encode_series_with_mapping(base_df["schema"], encoding_mapping["schema"], "schema")
    type_encoded = _encode_series_with_mapping(base_df["column_type"], encoding_mapping["column_type"], "column_type")

    base_features = pd.DataFrame(
        {
            "label": label_encoded,
            "schema": schema_encoded,
            "column_type": type_encoded,
            "column_length": _parse_column_length_series(base_df["column_length"]),
        }
    )
    sample_features = _build_sample_data_features(base_df["sample_data"])

    hash_dim = int(cfg["hash"]["dimension_per_field"])
    hash_seed = str(cfg["hash"]["seed"])
    hash_features = build_hashed_feature_dataframe(
        dataframe=base_df,
        text_features=cfg["text_features"],
        hash_dim=hash_dim,
        seed=hash_seed,
    )

    output_df = pd.concat([base_features, sample_features, hash_features], axis=1)
    expected_columns = base_features.shape[1] + sample_features.shape[1] + hash_features.shape[1]
    if output_df.shape[1] != expected_columns:
        raise ValueError(
            f"输出列数错误，期望{expected_columns}列，实际为{output_df.shape[1]}列。"
        )
    return output_df


def _build_balanced_sample_weight(label_series: pd.Series) -> pd.Series:
    label_counts = label_series.value_counts()
    class_count = int(label_counts.shape[0])
    sample_count = int(label_series.shape[0])
    if class_count < 2:
        return pd.Series([1.0] * sample_count, index=label_series.index, dtype="float64")

    weight_map = {
        label: sample_count / (class_count * count)
        for label, count in label_counts.items()
        if count > 0
    }
    return label_series.map(weight_map).astype("float64")


def run_lightgbm_train(csv_path: Path, missioncode: str, project_root: Path | None = None) -> Dict[str, str]:
    root = project_root or _project_root()
    train_cfg = _load_train_config(root)

    try:
        import lightgbm as lgb
    except ImportError as exc:
        raise RuntimeError(
            '缺少依赖 lightgbm，请执行：python -m pip install -U "lightgbm>=4.0.0"'
        ) from exc

    dataframe = pd.read_csv(csv_path)
    if dataframe.shape[1] < 4:
        raise ValueError("训练数据列数不足，至少需要4列（A为label，BCD为特征）。")

    dataframe["_label_num"] = pd.to_numeric(dataframe.iloc[:, 0], errors="coerce")
    dataframe = dataframe.dropna(subset=["_label_num"]).copy()

    if dataframe.empty:
        raise ValueError("label列无法解析为有效数值，无法训练模型。")

    label_series = dataframe["_label_num"]
    features = dataframe.iloc[:, 1:].drop(columns=["_label_num"]).copy()

    categorical_columns = list(features.columns[:3])
    for column in categorical_columns:
        features[column] = features[column].astype("category")

    params = {
        "objective": train_cfg["objective"],
        "metric": train_cfg["metric"],
        "learning_rate": float(train_cfg["learning_rate"]),
        "num_leaves": int(train_cfg["num_leaves"]),
        "feature_fraction": float(train_cfg["feature_fraction"]),
        "bagging_fraction": float(train_cfg["bagging_fraction"]),
        "bagging_freq": int(train_cfg["bagging_freq"]),
        "min_data_in_leaf": int(train_cfg["min_data_in_leaf"]),
        "seed": int(train_cfg["seed"]),
        "verbosity": int(train_cfg.get("verbosity", -1)),
    }


    if str(params["objective"]).lower() in {"multiclass", "multiclassova", "ova", "ovr"}:
        num_class = int(label_series.nunique())
        if num_class < 2:
            raise ValueError("multiclass任务至少需要2个类别。")
        params["num_class"] = num_class

    validation_fraction = float(train_cfg.get("validation_fraction", 0.0))
    min_validation_rows = int(train_cfg.get("min_validation_rows", 100))
    num_boost_round = int(train_cfg["num_boost_round"])
    early_stopping_rounds = int(train_cfg.get("early_stopping_rounds", 0))

    valid_set = None
    valid_rows = 0
    valid_count = 0
    has_validation_split = False

    if validation_fraction > 0 and len(features) >= min_validation_rows:
        valid_count = max(1, int(len(features) * validation_fraction))
        train_features = features.iloc[valid_count:]
        train_label = label_series.iloc[valid_count:]
        has_validation_split = True

        if train_features.empty:
            train_features = features
            train_label = label_series
    else:
        train_features = features
        train_label = label_series

    class_weight_mode = str(train_cfg.get("class_weight", "none")).lower()
    balanced_weight = _build_balanced_sample_weight(train_label) if class_weight_mode == "balanced" else None

    train_set = lgb.Dataset(
        train_features,
        label=train_label,
        weight=balanced_weight.loc[train_features.index] if balanced_weight is not None else None,
        categorical_feature=categorical_columns,
    )

    if has_validation_split and not train_features.empty:
        valid_set = lgb.Dataset(
            features.iloc[:valid_count],
            label=label_series.iloc[:valid_count],
            reference=train_set,
            categorical_feature=categorical_columns,
        )
        valid_rows = valid_count

    if valid_set is not None and early_stopping_rounds > 0:
        model = lgb.train(
            params=params,
            train_set=train_set,
            num_boost_round=num_boost_round,
            valid_sets=[train_set, valid_set],
            valid_names=["train", "valid"],
            callbacks=[lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)],
        )
    else:
        model = lgb.train(
            params=params,
            train_set=train_set,
            num_boost_round=num_boost_round,
            valid_sets=[train_set],
            valid_names=["train"],
        )

    model_path = root / "models" / f"lightgbm_{missioncode}.txt"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    # Avoid Windows Unicode-path write failures in LightGBM native save_model.
    model_path.write_text(model.model_to_string(), encoding="utf-8")

    return {
        "model_path": str(model_path),
        "train_rows": str(len(train_features)),
        "valid_rows": str(valid_rows),
        "categorical_columns": ",".join(categorical_columns),
        "class_weight": class_weight_mode,
    }


def run_lightgbm_predict_validate(excel_path: Path, missioncode: str, project_root: Path | None = None) -> Dict[str, str]:
    root = project_root or _project_root()
    cfg = _load_config()
    mission_log = _load_mission_log(project_root=root, missioncode=missioncode)
    encoding_mapping = mission_log.get("encoding_mapping", {})

    for key in ["label", "schema", "column_type"]:
        if key not in encoding_mapping:
            raise ValueError(f"任务日志缺少编码映射：{key}")

    base_df = _load_columns(excel_path=excel_path, column_config=cfg["columns"])
    features_df = _build_feature_dataframe(
        base_df=base_df,
        cfg=cfg,
        encoding_mapping=encoding_mapping,
        require_label_mapping=False,
    )

    try:
        import lightgbm as lgb
    except ImportError as exc:
        raise RuntimeError(
            '缺少依赖 lightgbm，请执行：python -m pip install -U "lightgbm>=4.0.0"'
        ) from exc

    model_path = root / "models" / f"lightgbm_{missioncode}.txt"
    if not model_path.exists():
        raise FileNotFoundError(f"未找到模型文件：{model_path}")

    booster = lgb.Booster(model_str=model_path.read_text(encoding="utf-8"))
    input_features = features_df.iloc[:, 1:].copy()
    categorical_columns = list(input_features.columns[:3])
    for column in categorical_columns:
        input_features[column] = input_features[column].astype("category")

    # Persist encoded+hashed validation features so prediction flow is auditable.
    validate_input_csv_path = root / "data" / "processed" / f"lightgbm_{missioncode}_validate_input.csv"
    validate_input_csv_path.parent.mkdir(parents=True, exist_ok=True)
    features_df.to_csv(validate_input_csv_path, index=False, encoding="utf-8-sig", na_rep="")

    raw_prediction = booster.predict(input_features)

    if getattr(raw_prediction, "ndim", 1) == 2:
        pred_label_ids = pd.Series(raw_prediction.argmax(axis=1), index=features_df.index, dtype="int64")
    else:
        pred_label_ids = pd.Series((raw_prediction >= 0.5).astype("int64"), index=features_df.index, dtype="int64")

    pred_labels = _decode_label_ids(pred_label_ids, encoding_mapping["label"])
    pred_distribution = pred_label_ids.value_counts().sort_index().to_dict()
    true_labels = base_df["label"].fillna("").astype(str).str.strip()
    compare_mask = true_labels != ""
    if not compare_mask.any():
        raise ValueError("验证数据中未找到可用于计算正确率的label列。")

    accuracy = float((true_labels[compare_mask] == pred_labels[compare_mask]).mean())
    accuracy_suffix = f"acc{accuracy:.4f}"

    output_df = features_df.drop(columns=["label"]).copy()
    output_df.insert(0, "label_true", true_labels)
    output_df.insert(1, "label_pred", pred_labels)

    output_csv_path = root / "data" / "processed" / f"lightgbm_{missioncode}_validate_pred_{accuracy_suffix}.csv"
    output_log_path = root / "logs" / f"lightgbm_{missioncode}_validate_pred_{accuracy_suffix}.txt"
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    output_log_path.parent.mkdir(parents=True, exist_ok=True)

    output_df.to_csv(output_csv_path, index=False, encoding="utf-8-sig", na_rep="")
    output_log_path.write_text(
        json.dumps(
            {
                "missioncode": missioncode,
                "input_excel": str(excel_path),
                "input_model": str(model_path),
                "validate_input_csv": validate_input_csv_path.name,
                "output_csv": output_csv_path.name,
                "accuracy": accuracy,
                "correct_rows": int((true_labels[compare_mask] == pred_labels[compare_mask]).sum()),
                "compared_rows": int(compare_mask.sum()),
                "prediction_distribution": {str(key): int(value) for key, value in pred_distribution.items()},
                "rows": int(output_df.shape[0]),
                "columns": int(output_df.shape[1]),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "validate_input_csv_path": str(validate_input_csv_path),
        "csv_path": str(output_csv_path),
        "log_path": str(output_log_path),
        "accuracy": f"{accuracy:.4f}",
        "rows": str(output_df.shape[0]),
        "columns": str(output_df.shape[1]),
    }


def run_lightgbm_preprocess(excel_path: Path, missioncode: str) -> Dict[str, str]:
    cfg = _load_config()
    base_df = _load_columns(excel_path=excel_path, column_config=cfg["columns"])

    label_encoded, label_mapping = _encode_series(base_df["label"])
    schema_encoded, schema_mapping = _encode_series(base_df["schema"])
    type_encoded, type_mapping = _encode_series(base_df["column_type"])

    output_df = _build_feature_dataframe(
        base_df=base_df,
        cfg=cfg,
        encoding_mapping={
            "label": label_mapping,
            "schema": schema_mapping,
            "column_type": type_mapping,
        },
    )

    hash_dim = int(cfg["hash"]["dimension_per_field"])
    hash_seed = str(cfg["hash"]["seed"])

    log_payload = {
        "missioncode": missioncode,
        "input_excel": str(excel_path),
        "output_csv": f"lightgbm_{missioncode}.csv",
        "output_log": f"lightgbm_{missioncode}.txt",
        "rows": int(output_df.shape[0]),
        "columns": int(output_df.shape[1]),
        "base_columns": ["label", "schema", "column_type", "column_length"],
        "sample_data_features": SAMPLE_FEATURE_NAMES,
        "sample_data_non_missing_count": int(base_df["sample_data"].notna().sum()),
        "hash": {
            "dimension_per_field": hash_dim,
            "fields": [feature["alias"] for feature in cfg["text_features"]],
            "total_hash_columns": int(len(cfg.get("text_features", [])) * hash_dim),
            "seed": hash_seed,
        },
        "encoding_mapping": {
            "label": label_mapping,
            "schema": schema_mapping,
            "column_type": type_mapping,
        },
    }

    csv_path, log_path = write_outputs(
        dataframe=output_df,
        log_payload=log_payload,
        missioncode=missioncode,
        project_root=_project_root(),
    )

    return {
        "csv_path": str(csv_path),
        "log_path": str(log_path),
        "rows": str(output_df.shape[0]),
        "columns": str(output_df.shape[1]),
    }

