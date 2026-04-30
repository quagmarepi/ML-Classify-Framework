from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Union

from src.textcnn.io_utils import (
    build_prediction_line,
    build_training_line,
    load_preprocess_config,
    read_source_dataframe,
    write_lines,
)


def process_excel_to_textcnn(
    input_path: Union[str, Path],
    output_path: Union[str, Path],
    include_label: bool = True,
) -> Dict[str, str]:
    excel_path = Path(input_path)
    output_path = Path(output_path)
    cfg = load_preprocess_config()
    dataframe = read_source_dataframe(excel_path)

    lines: list[str] = []
    skipped_rows = 0
    for _, row in dataframe.iterrows():
        line = build_training_line(row, cfg=cfg) if include_label else build_prediction_line(row, cfg=cfg)
        if not line:
            skipped_rows += 1
            continue
        lines.append(line)

    if not lines:
        raise ValueError("未生成任何TextCNN文本，请检查Excel内容与列配置。")

    write_lines(output_path, lines)
    return {
        "txt_path": str(output_path),
        "rows": str(len(lines)),
        "skipped_rows": str(skipped_rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="input excel file")
    parser.add_argument("--output", required=True, help="output txt file")
    parser.add_argument("--no-label", dest="include_label", action="store_false", help="Do not append the label column")
    args = parser.parse_args()

    result = process_excel_to_textcnn(args.input, args.output, include_label=bool(getattr(args, "include_label", True)))
    print(f"wrote {result['txt_path']}")


if __name__ == "__main__":
    main()

