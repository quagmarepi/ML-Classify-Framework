# LightGBM Preprocess + Train

## What this script does
- Reads an Excel file from `data/raw`.
- Creates 4 base columns: `label`, `schema`, `column_type`, `column_length`.
- Encodes `label/schema/column_type` into integer IDs and saves mapping in logs.
- Hashes text fields (`tn`, `tc`, `cn`, `cc`) into `4 x 256 = 1024` features.
- Exports a `1028`-column CSV to `data/processed` and a JSON-formatted log `.txt` to `logs`.
- Trains a LightGBM model after preprocessing and saves it to `models`.
- Supports prediction validation mode: choose a trained mission and a validation Excel, then output decoded label predictions.

## Training behavior
- Column A is used as `label`.
- Columns B/C/D are explicitly treated as categorical features.
- Remaining columns are used as default numeric/hash features.
- `class_weight: balanced` in `config/lightgbm_train_config.json` is implemented as balanced sample weights during training.
- Training params are read from `config/lightgbm_train_config.json`.

## Run
```bash
python main.py
```

Run modes:
- `1` 预处理 + 训练
- `2` 预测验证（使用任务日志映射编码，预测后将 `label` 还原为标签文本）
- 预测验证输出 CSV 会把原始 Excel 的 `label` 放在第一列、预测结果放在第二列，并在文件名末尾追加准确率。

Generated outputs for mission code `m1`:
- `data/processed/lightgbm_m1.csv`
- `logs/lightgbm_m1.txt`
- `models/lightgbm_m1.txt`
- `data/processed/lightgbm_m1_validate_pred.csv`
- `data/processed/lightgbm_m1_validate_pred_acc0.9134.csv`
- `logs/lightgbm_m1_validate_pred_acc0.9134.txt`

## Dependencies
```bash
pip install -r requirements.txt
```

