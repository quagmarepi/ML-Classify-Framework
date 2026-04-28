from __future__ import annotations

from pathlib import Path

from src.lightgbm.preprocess import (
    run_lightgbm_predict_validate,
    run_lightgbm_preprocess,
    run_lightgbm_train,
)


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


def _list_available_missions(project_root: Path) -> list[str]:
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


def _choose_mission(project_root: Path) -> str:
    missions = _list_available_missions(project_root)
    if not missions:
        raise FileNotFoundError("未找到可用任务，请先完成训练（需同时存在models与logs）。")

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


def run_main_menu() -> None:
    project_root = Path(__file__).resolve().parents[2]
    raw_dir = project_root / "data" / "raw"

    print("请选择运行模式：")
    print("1. 预处理 + 训练")
    print("2. 预测验证")
    mode = input("请输入序号：").strip()

    if mode == "1":
        excel_path = _choose_excel_file(raw_dir)
        missioncode = input("请输入missioncode：").strip()
        if not missioncode:
            raise ValueError("missioncode不能为空。")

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
        return

    if mode == "2":
        missioncode = _choose_mission(project_root)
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
        return

    raise ValueError("无效模式，请输入1或2。")

