from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import pandas as pd

from src.textcnn.io_utils import build_prediction_line, load_preprocess_config, normalize_label, read_source_dataframe, write_json, write_lines
from src.textcnn.train import TextCNNModule, _encode_text, _load_torch, _project_root


def _load_checkpoint(model_path: Path) -> tuple[Dict[str, Any], Any, Any]:
    torch, nn, _, _ = _load_torch()
    checkpoint = torch.load(model_path, map_location="cpu")
    return checkpoint, torch, nn


def _rebuild_model(checkpoint: Dict[str, Any], nn: Any) -> Any:
    model = TextCNNModule(
        nn_module=nn,
        vocab_size=len(checkpoint["vocab"]),
        embedding_dim=int(checkpoint["embedding_dim"]),
        num_classes=len(checkpoint["label_to_id"]),
        kernel_sizes=[int(item) for item in checkpoint["kernel_sizes"]],
        num_filters=int(checkpoint["num_filters"]),
        dropout=float(checkpoint["dropout"]),
        pad_idx=int(checkpoint["pad_idx"]),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def predict_textcnn(
    model_path: Union[str, Path],
    excel_path: Union[str, Path],
    output_csv: Union[str, Path],
    project_root: Optional[Path] = None,
) -> Dict[str, str]:
    root = project_root or _project_root()
    model_path = Path(model_path)
    excel_path = Path(excel_path)
    output_csv = Path(output_csv)

    cfg = load_preprocess_config()
    dataframe = read_source_dataframe(excel_path)
    feature_lines = [build_prediction_line(row, cfg=cfg) for _, row in dataframe.iterrows()]
    if not any(line.strip() for line in feature_lines):
        raise ValueError("未生成任何TextCNN预测特征，请检查Excel内容与列配置。")

    input_txt_path = root / "data" / "processed" / f"{output_csv.stem}.txt"
    write_lines(input_txt_path, feature_lines)

    checkpoint, torch, nn = _load_checkpoint(model_path)
    model = _rebuild_model(checkpoint, nn)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    vocab = checkpoint["vocab"]
    label_to_id = checkpoint["label_to_id"]
    id_to_label = {int(idx): label for idx, label in checkpoint["id_to_label"].items()}
    max_len = int(checkpoint["max_len"])
    batch_size = int(checkpoint.get("train_config", {}).get("batch_size", 32))

    sequences = [_encode_text(text, vocab, max_len) for text in feature_lines]
    features = torch.tensor(np.asarray(sequences, dtype=np.int64), dtype=torch.long)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(features), batch_size=batch_size, shuffle=False)

    rows: list[dict[str, object]] = []
    true_labels = [normalize_label(value) for value in dataframe["label"].tolist()]

    with torch.no_grad():
        cursor = 0
        for (batch_x,) in loader:
            batch_x = batch_x.to(device)
            logits = model(batch_x)
            probs = torch.softmax(logits, dim=1)
            pred_ids = probs.argmax(dim=1)
            pred_probs = probs.max(dim=1).values

            batch_size_actual = int(batch_x.size(0))
            for offset in range(batch_size_actual):
                row_index = cursor + offset
                pred_id = int(pred_ids[offset].item())
                pred_label = id_to_label[pred_id]
                pred_prob = float(pred_probs[offset].item())

                true_label = true_labels[row_index] if row_index < len(true_labels) else ""
                loss_value = None
                if true_label and true_label in label_to_id:
                    true_id = int(label_to_id[true_label])
                    true_prob = float(probs[offset, true_id].item())
                    loss_value = float(1.0 - true_prob)

                rows.append(
                    {
                        "line": feature_lines[row_index],
                        "true_label": true_label,
                        "pred_label": pred_label,
                        "pred_prob": pred_prob,
                        "loss": loss_value,
                    }
                )
            cursor += batch_size_actual

    if not rows:
        raise ValueError("未生成任何预测结果。")

    output_df = pd.DataFrame(rows, columns=["line", "true_label", "pred_label", "pred_prob", "loss"])
    final_output = output_csv
    accuracy = None
    avg_loss = None
    compared_rows = 0
    correct_rows = 0
    loss_sum = 0.0
    for row in rows:
        true_label = str(row.get("true_label", "")).strip()
        pred_label = str(row.get("pred_label", "")).strip()
        loss_value = row.get("loss")
        if true_label and true_label in label_to_id:
            compared_rows += 1
            if loss_value is not None:
                # only attempt to convert common numeric-like types to float
                if isinstance(loss_value, (int, float, str)):
                    try:
                        loss_sum += float(loss_value)
                    except (ValueError, TypeError):
                        # non-numeric loss values are ignored
                        pass
            if true_label == pred_label:
                correct_rows += 1
    if compared_rows > 0:
        accuracy = float(correct_rows) / float(compared_rows)
        avg_loss = float(loss_sum) / float(compared_rows) if compared_rows > 0 else None
        # append accuracy and average loss to filename
        if avg_loss is not None:
            final_output = output_csv.with_name(f"{output_csv.stem}_acc{accuracy:.4f}_loss{avg_loss:.4f}{output_csv.suffix}")
        else:
            final_output = output_csv.with_name(f"{output_csv.stem}_acc{accuracy:.4f}{output_csv.suffix}")

    final_output.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(final_output, index=False, encoding="utf-8-sig", na_rep="")

    prediction_distribution = Counter(output_df["pred_label"].astype(str).tolist())
    log_payload = {
        "input_excel": str(excel_path),
        "input_model": str(model_path),
        "input_txt": str(input_txt_path),
        "output_csv": str(final_output),
        "rows": int(output_df.shape[0]),
        "columns": int(output_df.shape[1]),
        "prediction_distribution": {str(key): int(value) for key, value in prediction_distribution.items()},
        "compared_rows": int(compared_rows),
        "unmapped_true_label_rows": int(sum(1 for item in true_labels if item) - compared_rows),
    }
    if accuracy is not None:
        log_payload["accuracy"] = f"{accuracy:.4f}"
    if avg_loss is not None:
        log_payload["avg_loss"] = f"{avg_loss:.4f}"

    log_path = root / "logs" / f"{final_output.stem}.txt"
    write_json(log_path, log_payload)

    return {
        "input_txt_path": str(input_txt_path),
        "csv_path": str(final_output),
        "log_path": str(log_path),
        "accuracy": "" if accuracy is None else f"{accuracy:.4f}",
        "avg_loss": "" if avg_loss is None else f"{avg_loss:.4f}",
        "rows": str(output_df.shape[0]),
        "columns": str(output_df.shape[1]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="trained TextCNN .pt model path")
    parser.add_argument("--input", required=True, help="input excel file")
    parser.add_argument("--output", required=True, help="output csv path")
    args = parser.parse_args()

    result = predict_textcnn(args.model, args.input, args.output)
    print(f"wrote {result['csv_path']}")


if __name__ == "__main__":
    main()

