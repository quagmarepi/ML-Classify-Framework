from __future__ import annotations

from pathlib import Path

from src.fasttext.predict import predict as fasttext_predict
from src.fasttext.preprocess import process_excel_to_fasttext
from src.fasttext.train import train_fasttext
from src.lightgbm.preprocess import (
    run_lightgbm_predict_validate,
    run_lightgbm_preprocess,
    run_lightgbm_train,
)


def _project_root() -> Path:
    return Path(__file__).resolve().parent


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


def _list_fasttext_model_files(model_dir: Path) -> list[Path]:
    model_files = sorted(model_dir.glob("*.bin"))
    if not model_files:
        raise FileNotFoundError(f"未在目录 {model_dir} 中找到fastText模型文件（.bin）。")
    return model_files


def _choose_fasttext_model_file(model_dir: Path) -> Path:
    model_files = _list_fasttext_model_files(model_dir)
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


def _list_textcnn_model_files(model_dir: Path) -> list[Path]:
    model_files = sorted(model_dir.glob("textcnn_*.pt"))
    if not model_files:
        raise FileNotFoundError(f"未在目录 {model_dir} 中找到TextCNN模型文件（.pt）。")
    return model_files


def _choose_textcnn_model_file(model_dir: Path) -> Path:
    model_files = _list_textcnn_model_files(model_dir)
    print("可用TextCNN模型文件：")
    for idx, file_path in enumerate(model_files, start=1):
        print(f"{idx}. {file_path.name}")

    choice = input("请输入序号或文件名：").strip()
    if choice.isdigit():
        number = int(choice)
        if 1 <= number <= len(model_files):
            return model_files[number - 1]
        raise ValueError("输入序号超出范围。")

    direct_path = model_dir / choice
    if direct_path.exists() and direct_path.suffix.lower() == ".pt":
        return direct_path

    raise ValueError("未匹配到TextCNN模型文件，请检查输入。")


def _list_lightgbm_missions(project_root: Path) -> list[str]:
    model_dir = project_root / "models"
    log_dir = project_root / "logs"

    model_missions = {
        path.stem.replace("lightgbm_", "", 1)
        for path in model_dir.glob("lightgbm_*.txt")
        if path.stem.startswith("lightgbm_")
    }
    log_missions = {
        path.stem.replace("lightgbm_", "", 1)
        for path in log_dir.glob("lightgbm_*.txt")
        if path.stem.startswith("lightgbm_") and not path.stem.endswith("_validate_pred")
    }
    return sorted(model_missions & log_missions)


def _choose_lightgbm_mission(project_root: Path) -> str:
    missions = _list_lightgbm_missions(project_root)
    if not missions:
        raise FileNotFoundError("未找到可用LightGBM任务，请先完成训练。")

    print("可用任务：")
    for idx, mission in enumerate(missions, start=1):
        print(f"{idx}. {mission}")

    choice = input("请选择任务（序号或missioncode）：").strip()
    if choice.isdigit():
        number = int(choice)
        if 1 <= number <= len(missions):
            return missions[number - 1]
        raise ValueError("任务序号超出范围。")

    if choice in missions:
        return choice
    raise ValueError("未匹配到任务，请检查输入。")


def _choose_framework() -> str:
    print("请选择模型框架：")
    print("1. LightGBM")
    print("2. FastText")
    print("3. TextCNN")
    framework = input("请输入序号：").strip()
    if framework in {"1", "2", "3"}:
        return framework
    raise ValueError("无效框架，请输入1、2或3。")


def _choose_action() -> str:
    print("请选择运行模式：")
    print("1. 预处理 + 训练")
    print("2. 预测")
    action = input("请输入序号：").strip()
    if action in {"1", "2"}:
        return action
    raise ValueError("无效模式，请输入1或2。")


def _choose_textcnn_action() -> str:
    print("请选择TextCNN运行模式：")
    print("3.1 预处理 + 训练")
    print("3.2 预测")
    action = input("请输入序号（1/2或3.1/3.2）：").strip()
    if action in {"1", "3.1"}:
        return "1"
    if action in {"2", "3.2"}:
        return "2"
    raise ValueError("无效模式，请输入1、2、3.1或3.2。")


def _run_fasttext_preprocess_train(project_root: Path, raw_dir: Path, processed_dir: Path, model_dir: Path) -> None:
    excel_path = _choose_excel_file(raw_dir)
    output_txt = processed_dir / f"fasttext_{excel_path.stem}.txt"
    model_prefix = model_dir / f"fasttext_{excel_path.stem}"

    print(f"开始预处理：{excel_path.name}")
    # For training include the label token so fastText can learn from labels
    process_excel_to_fasttext(excel_path, output_txt)
    print(f"预处理完成，输出TXT：{output_txt}")

    print("开始训练fastText模型...")
    model_path = train_fasttext(str(output_txt), str(model_prefix))
    print(f"模型训练完成，输出模型：{model_path}")


def _run_fasttext_predict(raw_dir: Path, processed_dir: Path, model_dir: Path) -> None:
    excel_path = _choose_excel_file(raw_dir)
    model_path = _choose_fasttext_model_file(model_dir)
    output_txt = processed_dir / f"fasttext_predict_{excel_path.stem}.txt"
    output_csv = processed_dir / f"fasttext_predict_{excel_path.stem}.csv"

    print(f"开始预处理：{excel_path.name}")
    # For prediction do not include labels in the fastText input
    process_excel_to_fasttext(excel_path, output_txt, include_label=False)
    print(f"预处理完成，输出TXT：{output_txt}")

    print(f"开始预测，使用模型：{model_path.name}")
    final_csv = fasttext_predict(str(model_path), str(output_txt), str(output_csv), excel_path=str(excel_path))
    print(f"预测完成，输出CSV：{final_csv}")


def _run_textcnn_preprocess_train(project_root: Path, raw_dir: Path, processed_dir: Path, model_dir: Path) -> None:
    from src.textcnn.preprocess import process_excel_to_textcnn
    from src.textcnn.train import train_textcnn

    excel_path = _choose_excel_file(raw_dir)
    missioncode = input("请输入missioncode：").strip()
    if not missioncode:
        raise ValueError("missioncode不能为空。")

    output_txt = processed_dir / f"textcnn_{missioncode}.txt"
    model_prefix = model_dir / f"textcnn_{missioncode}"

    print(f"开始预处理：{excel_path.name}")
    preprocess_result = process_excel_to_textcnn(excel_path, output_txt, include_label=True)
    print(f"预处理完成，输出TXT：{preprocess_result['txt_path']}")
    print(f"预处理行数：{preprocess_result['rows']}，跳过行数：{preprocess_result['skipped_rows']}")

    print("开始训练TextCNN模型...")
    train_result = train_textcnn(output_txt, model_prefix, project_root=project_root)
    print(f"模型训练完成，输出模型：{train_result['model_path']}")
    print(f"训练日志：{train_result['log_path']}")
    print(f"训练行数：{train_result['train_rows']}，验证行数：{train_result['valid_rows']}")
    print(f"词表大小：{train_result['vocab_size']}，标签数：{train_result['label_size']}")
    print(f"最佳轮次：{train_result['best_epoch']}，最佳验证准确率：{train_result['best_valid_acc']}")


def _run_textcnn_predict(project_root: Path, raw_dir: Path, processed_dir: Path, model_dir: Path) -> None:
    from src.textcnn.predict import predict_textcnn

    model_path = _choose_textcnn_model_file(model_dir)
    excel_path = _choose_excel_file(raw_dir)
    output_csv = processed_dir / f"textcnn_predict_{excel_path.stem}.csv"

    print(f"开始预测，使用模型：{model_path.name}")
    predict_result = predict_textcnn(
        model_path=model_path,
        excel_path=excel_path,
        output_csv=output_csv,
        project_root=project_root,
    )
    print(f"验证特征TXT：{predict_result['input_txt_path']}")
    print(f"预测完成，输出CSV：{predict_result['csv_path']}")
    print(f"预测完成，输出日志：{predict_result['log_path']}")
    if predict_result["accuracy"]:
        print(f"预测准确率：{predict_result['accuracy']}")
    print(f"输出维度：{predict_result['rows']}行 x {predict_result['columns']}列")


def _run_lightgbm_preprocess_train(project_root: Path, raw_dir: Path, missioncode: str) -> None:
    excel_path = _choose_excel_file(raw_dir)

    result = run_lightgbm_preprocess(excel_path=excel_path, missioncode=missioncode)
    print(f"处理完成，输出CSV：{result['csv_path']}")
    print(f"处理完成，输出日志：{result['log_path']}")
    print(f"输出维度：{result['rows']}行 x {result['columns']}列")

    train_result = run_lightgbm_train(
        csv_path=Path(result["csv_path"]),
        missioncode=missioncode,
        project_root=project_root,
    )
    print(f"模型训练完成，输出模型：{train_result['model_path']}")
    print(f"训练行数：{train_result['train_rows']}，验证行数：{train_result['valid_rows']}")
    print(f"显式类别特征（BCD）：{train_result['categorical_columns']}")


def _run_lightgbm_predict(project_root: Path, raw_dir: Path) -> None:
    missioncode = _choose_lightgbm_mission(project_root)
    excel_path = _choose_excel_file(raw_dir)
    predict_result = run_lightgbm_predict_validate(
        excel_path=excel_path,
        missioncode=missioncode,
        project_root=project_root,
    )
    print(f"验证特征CSV：{predict_result['validate_input_csv_path']}")
    print(f"预测完成，输出CSV：{predict_result['csv_path']}")
    print(f"预测完成，输出日志：{predict_result['log_path']}")
    print(f"预测准确率：{predict_result['accuracy']}")
    print(f"输出维度：{predict_result['rows']}行 x {predict_result['columns']}列")


def main() -> None:
    project_root = _project_root()
    raw_dir = project_root / "data" / "raw"
    processed_dir = project_root / "data" / "processed"
    model_dir = project_root / "models"

    framework = _choose_framework()
    action = _choose_textcnn_action() if framework == "3" else _choose_action()

    if framework == "1" and action == "1":
        missioncode = input("请输入missioncode：").strip()
        if not missioncode:
            raise ValueError("missioncode不能为空。")
        _run_lightgbm_preprocess_train(project_root, raw_dir, missioncode)
        return

    if framework == "1" and action == "2":
        _run_lightgbm_predict(project_root, raw_dir)
        return

    if framework == "2" and action == "1":
        _run_fasttext_preprocess_train(project_root, raw_dir, processed_dir, model_dir)
        return

    if framework == "2" and action == "2":
        _run_fasttext_predict(raw_dir, processed_dir, model_dir)
        return

    if framework == "3" and action == "1":
        _run_textcnn_preprocess_train(project_root, raw_dir, processed_dir, model_dir)
        return

    if framework == "3" and action == "2":
        _run_textcnn_predict(project_root, raw_dir, processed_dir, model_dir)
        return

    raise ValueError("未匹配到有效的框架/模式组合。")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"运行失败：{exc}")
        raise SystemExit(1)

