from __future__ import annotations

from pathlib import Path

from src.fasttext.preprocess import process_excel_to_fasttext
from src.fasttext.predict import predict
from src.fasttext.train import train_fasttext


def _list_excel_files(raw_dir: Path) -> list[Path]:
    excel_files = sorted(raw_dir.glob("*.xlsx")) + sorted(raw_dir.glob("*.xls"))
    if not excel_files:
        raise FileNotFoundError(f"未在目录 {raw_dir} 中找到Excel文件。")
    return excel_files


def _choose_excel_file(raw_dir: Path) -> Path:
    excel_files = _list_excel_files(raw_dir)
    print("可用Excel文件：")
    for idx, file_path in enumerate(excel_files, start=1):
        print(f"{idx}. {file_path.name}")

    choice = input("请输入序号或文件名：").strip()
    if choice.isdigit():
        number = int(choice)
        if 1 <= number <= len(excel_files):
            return excel_files[number - 1]
        raise ValueError("输入序号超出范围。")

    direct_path = raw_dir / choice
    if direct_path.exists() and direct_path.suffix.lower() in {".xlsx", ".xls"}:
        return direct_path

    raise ValueError("未匹配到Excel文件，请检查输入。")


def _list_model_files(model_dir: Path) -> list[Path]:
    model_files = sorted(model_dir.glob("*.bin"))
    if not model_files:
        raise FileNotFoundError(f"未在目录 {model_dir} 中找到fastText模型文件（.bin）。")
    return model_files


def _choose_model_file(model_dir: Path) -> Path:
    model_files = _list_model_files(model_dir)
    print("可用模型文件：")
    for idx, file_path in enumerate(model_files, start=1):
        print(f"{idx}. {file_path.name}")

    choice = input("请输入序号或文件名：").strip()
    if choice.isdigit():
        number = int(choice)
        if 1 <= number <= len(model_files):
            return model_files[number - 1]
        raise ValueError("输入序号超出范围。")

    direct_path = model_dir / choice
    if direct_path.exists() and direct_path.suffix.lower() == ".bin":
        return direct_path

    raise ValueError("未匹配到模型文件，请检查输入。")


def run_main_menu() -> None:
    project_root = Path(__file__).resolve().parents[2]
    raw_dir = project_root / "data" / "raw"
    processed_dir = project_root / "data" / "processed"
    model_dir = project_root / "models"

    print("请选择运行模式：")
    print("1. 预处理 + 训练")
    print("2. 预测")
    mode = input("请输入序号：").strip()

    if mode == "1":
        excel_path = _choose_excel_file(raw_dir)
        output_txt = processed_dir / f"fasttext_{excel_path.stem}.txt"
        model_prefix = model_dir / f"fasttext_{excel_path.stem}"

        print(f"开始预处理：{excel_path.name}")
        # For training include the label prefix so fastText learns from labels
        process_excel_to_fasttext(excel_path, output_txt)
        print(f"预处理完成，输出TXT：{output_txt}")

        print("开始训练fastText模型...")
        model_path = train_fasttext(str(output_txt), str(model_prefix))
        print(f"模型训练完成，输出模型：{model_path}")
        return

    if mode == "2":
        excel_path = _choose_excel_file(raw_dir)
        model_path = _choose_model_file(model_dir)
        output_txt = processed_dir / f"fasttext_predict_{excel_path.stem}.txt"
        output_csv = processed_dir / f"fasttext_predict_{excel_path.stem}.csv"

        print(f"开始预处理：{excel_path.name}")
        # For prediction do NOT include labels in input lines
        process_excel_to_fasttext(excel_path, output_txt, include_label=False)
        print(f"预处理完成，输出TXT：{output_txt}")

        print(f"开始预测，使用模型：{model_path.name}")
        final_csv = predict(str(model_path), str(output_txt), str(output_csv), excel_path=str(excel_path))
        print(f"预测完成，输出CSV：{final_csv}")
        return

    raise ValueError("无效模式，请输入1或2。")

