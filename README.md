# LightGBM / FastText / TextCNN Preprocess + Train

## What this script does
- Reads an Excel file from `data/raw`.
- Creates 4 base columns: `label`, `schema`, `column_type`, `column_length`.
- Encodes `label/schema/column_type` into integer IDs and saves mapping in logs.
- Hashes text fields (`tn`, `tc`, `cn`, `cc`) into `4 x 256 = 1024` features.
- Exports a `1028`-column CSV to `data/processed` and a JSON-formatted log `.txt` to `logs`.
- Trains a LightGBM model after preprocessing and saves it to `models`.
- Supports prediction validation mode: choose a trained mission and a validation Excel, then output decoded label predictions.
- FastText mode tokenizes Chinese with `jieba` and English with `wordninja`, then writes supervised lines with prefixes like `db__`, `tbl__`, `tbl_cmt__`, `col__`, `col_cmt__`, `typ__`, and `len__`.
- TextCNN mode reads the same Excel schema, exports whitespace-tokenized feature strings like `db__mysql tbl__customer ... len__50\t客户证件号码`, trains a PyTorch TextCNN model, and saves checkpoints under `models`.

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

Menu flow:
- First choose the framework: `LightGBM`, `FastText`, or `TextCNN`.
- Then choose the action: `1` 预处理 + 训练, `2` 预测.
- TextCNN is available as framework `3`; its menu shows `3.1` 预处理 + 训练 and `3.2` 预测.

Run modes for LightGBM:
- `1` 预处理 + 训练
- `2` 预测验证（使用任务日志映射编码，预测后将 `label` 还原为标签文本）
- 预测验证输出 CSV 会把原始 Excel 的 `label` 放在第一列、预测结果放在第二列，并在文件名末尾追加准确率。

Run modes for FastText:
- `1` 预处理 + 训练（输出 fastText supervised `.txt` 和 `.bin` 模型）
- `2` 预测（先生成 fastText `.txt`，再使用已训练的 `.bin` 模型输出预测 CSV）

Run modes for TextCNN:
- `1` 预处理 + 训练（输出训练 TXT、`.pt` 模型和 JSON 训练日志）
- `2` 预测（生成预测 TXT，加载已训练的 `.pt` 模型，输出预测 CSV 和日志；如原始 Excel 含 label，则自动计算准确率）

Generated outputs for mission code `m1`:
- `data/processed/lightgbm_m1.csv`
- `logs/lightgbm_m1.txt`
- `models/lightgbm_m1.txt`
- `data/processed/lightgbm_m1_validate_pred.csv`
- `data/processed/lightgbm_m1_validate_pred_acc0.9134.csv`
- `logs/lightgbm_m1_validate_pred_acc0.9134.txt`
- `data/processed/textcnn_m1.txt`
- `models/textcnn_m1.pt`
- `logs/textcnn_m1.txt`
- `data/processed/textcnn_predict_预测数据集_人工数据集.csv`
- `data/processed/textcnn_predict_预测数据集_人工数据集_acc0.XXXX.csv`

## Dependencies
```bash
pip install -r requirements.txt
```

FastText on Windows uses `fasttext-wheel`, which still imports as `fasttext` but avoids local C++ compilation.

