"""Predict using a trained fastText model."""

from __future__ import annotations

import argparse
import importlib
import json
import shutil
import tempfile
import warnings
from pathlib import Path
from typing import Optional

import pandas as pd

from src.fasttext.io_utils import save_df_csv
from src.fasttext.preprocess import COLUMN_INDEXES, _normalize_label

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_TRAIN_CONFIG_PATH = _PROJECT_ROOT / "config" / "fasttext_train_config.json"


def _load_train_config() -> dict:
    try:
        with open(_TRAIN_CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


_TRAIN_CFG = _load_train_config()
_RUNTIME_CFG = _TRAIN_CFG.get("runtime", {})


def _read_true_labels(excel_path: Path) -> list[str]:
    df = pd.read_excel(excel_path)
    label_idx = int(COLUMN_INDEXES.get("label", 14))
    if label_idx >= df.shape[1]:
        raise ValueError(f"配置的label列索引 {label_idx} 超出Excel列数 {df.shape[1]}")
    return [_normalize_label(v) for v in df.iloc[:, label_idx].fillna("").astype(str).tolist()]


def _load_fasttext_model(model_path: Path):
    try:
        fasttext = importlib.import_module("fasttext")
    except ImportError:
        return None

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r".*load_model.*WordVectorModel or SupervisedModel.*",
        )
        return fasttext.load_model(str(model_path))


def predict(model_path, input_txt, output_csv, k=1, excel_path: Optional[str] = None):
    model_path = Path(model_path)
    input_txt = Path(input_txt)
    output_csv = Path(output_csv)
    excel_path = Path(excel_path) if excel_path else None

    tmp_prefix = _RUNTIME_CFG.get("temp_prefix_predict", "ft_predict_")
    predict_k = int(_RUNTIME_CFG.get("predict_k", k))
    true_labels = _read_true_labels(excel_path) if excel_path is not None else None
    if true_labels:
        predict_k = max(predict_k, len({label for label in true_labels if label}))

    with tempfile.TemporaryDirectory(prefix=tmp_prefix) as tmp_dir:
        tmp_dir_path = Path(tmp_dir)
        safe_model = tmp_dir_path / "model.bin"
        safe_input = tmp_dir_path / "input.txt"
        safe_output = tmp_dir_path / "output.csv"
        shutil.copyfile(model_path, safe_model)
        shutil.copyfile(input_txt, safe_input)

        lines = safe_input.read_text(encoding="utf-8").splitlines()
        print(f"[fastText predict] input lines: {len(lines)}, unique lines: {len(set(lines))}")
        for sample in lines[:5]:
            print(f"[fastText predict] sample: {sample}")

        rows: list[dict[str, object]] = []
        model = _load_fasttext_model(safe_model)

        if model is not None:
            for idx, line in enumerate(lines):
                labels, probs = model.predict(line, k=predict_k)
                has_labels = len(labels) > 0
                has_probs = len(probs) > 0
                pred_label = labels[0].replace("__label__", "") if has_labels else ""
                pred_prob = float(probs[0]) if has_probs else 0.0
                true_label = true_labels[idx] if true_labels is not None and idx < len(true_labels) else ""
                true_prob = 0.0
                if true_label:
                    prob_map = {lbl.replace("__label__", ""): float(prob) for lbl, prob in zip(labels, probs)}
                    true_prob = float(prob_map.get(true_label, 0.0))
                loss = None if not true_label else float(1.0 - true_prob)
                rows.append(
                    {
                        "line": line,
                        "true_label": true_label,
                        "pred_label": pred_label,
                        "pred_prob": pred_prob,
                        "loss": loss,
                    }
                )
        else:
            import subprocess

            fasttext_cmd = shutil.which("fasttext") or shutil.which("fasttext.exe")
            if not fasttext_cmd:
                raise RuntimeError("fasttext python package not available and fasttext CLI not found in PATH")

            for idx, line in enumerate(lines):
                proc = subprocess.Popen(
                    [fasttext_cmd, "predict-prob", str(safe_model), "-", str(predict_k)],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                out, err = proc.communicate(line + "\n")
                if proc.returncode != 0:
                    raise RuntimeError(f"fasttext predict-prob failed: {err}")
                parts = out.strip().split()
                if parts:
                    pred_label = parts[0].replace("__label__", "")
                    pred_prob = float(parts[1]) if len(parts) > 1 else 0.0
                else:
                    pred_label = ""
                    pred_prob = 0.0
                true_label = true_labels[idx] if true_labels is not None and idx < len(true_labels) else ""
                loss = None
                if true_label:
                    loss = float(1.0 - (pred_prob if _normalize_label(pred_label) == true_label else 0.0))
                rows.append(
                    {
                        "line": line,
                        "true_label": true_label,
                        "pred_label": pred_label,
                        "pred_prob": pred_prob,
                        "loss": loss,
                    }
                )

        if not rows:
            raise ValueError("未生成任何预测结果。")

        output_df = pd.DataFrame(rows, columns=["line", "true_label", "pred_label", "pred_prob", "loss"])

        final_output = output_csv
        if excel_path is not None:
            compared_rows = [row for row in rows if str(row.get("true_label", "")).strip()]
            compare_len = len(compared_rows)
            if compare_len == 0:
                print("[fastText predict] no non-empty true labels found in provided Excel; skipping accuracy/loss stats")
            else:
                matches = sum(
                    1
                    for row in compared_rows
                    if _normalize_label(str(row.get("pred_label", ""))) == _normalize_label(str(row.get("true_label", "")))
                )
                accuracy = float(matches) / float(compare_len)
                avg_loss = float(
                    sum(float(row.get("loss", 0.0) or 0.0) for row in compared_rows) / float(compare_len)
                )
                final_output = output_csv.with_name(
                    f"{output_csv.stem}_acc{accuracy:.4f}_loss{avg_loss:.4f}{output_csv.suffix}"
                )
                print(f"[fastText predict] accuracy={accuracy:.4f} (compared {compare_len} rows)")
                print(f"[fastText predict] avg_loss={avg_loss:.4f} (compared {compare_len} rows)")

        final_output.parent.mkdir(parents=True, exist_ok=True)
        save_df_csv(safe_output, output_df)
        shutil.copyfile(safe_output, final_output)

        from collections import Counter

        counter = Counter(output_df["pred_label"].astype(str).tolist())
        print(f"[fastText predict] predicted label distribution (top 20): {counter.most_common(20)}")
        print(f"[fastText predict] output saved to: {final_output}")
        return final_output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="fasttext .bin model path")
    parser.add_argument("--input", required=True, help="input processed txt file")
    parser.add_argument("--output", required=True, help="output csv path")
    parser.add_argument("--excel", required=False, help="original excel file path for accuracy calculation")
    args = parser.parse_args()
    out = predict(args.model, args.input, args.output, excel_path=args.excel)
    print("wrote", out)
