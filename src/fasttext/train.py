"""Train a fastText supervised model from processed training file."""

from __future__ import annotations

import argparse
import importlib
import os
import shutil
import tempfile
from pathlib import Path

from src.fasttext.io_utils import ensure_dirs
import json

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_TRAIN_CONFIG_PATH = _PROJECT_ROOT / "config" / "fasttext_train_config.json"

def _load_train_config() -> dict:
    try:
        with open(_TRAIN_CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}

_TRAIN_CFG = _load_train_config()
_TRAIN_PARAMS = _TRAIN_CFG.get("train", {})
_RUNTIME_CFG = _TRAIN_CFG.get("runtime", {})


def train_fasttext(input_path, model_out_prefix, epoch=5, lr=0.1, wordNgrams=2):
    input_path = Path(input_path)
    model_out_prefix = Path(model_out_prefix)
    ensure_dirs([str(model_out_prefix.parent)])

    # fastText on Windows is sensitive to Unicode paths. Use ASCII temporary
    # files for the actual training command, then copy the resulting model back.
    tmp_prefix = _RUNTIME_CFG.get("temp_prefix_train", "ft_train_")
    with tempfile.TemporaryDirectory(prefix=tmp_prefix) as tmp_dir:
        tmp_dir_path = Path(tmp_dir)
        safe_input = tmp_dir_path / "train.txt"
        safe_prefix = tmp_dir_path / "model"
        shutil.copyfile(input_path, safe_input)

        try:
            fasttext = importlib.import_module('fasttext')
        except ImportError:
            import subprocess

            fasttext_cmd = shutil.which('fasttext') or shutil.which('fasttext.exe')
            if not fasttext_cmd:
                raise RuntimeError(
                    'fasttext Python binding not available and fasttext CLI not found in PATH. '
                    'On Windows, install the wheel package: pip install fasttext-wheel'
                )

            cmd = [
                fasttext_cmd,
                'supervised',
                '-input', str(safe_input),
                '-output', str(safe_prefix),
                '-epoch', str(_TRAIN_PARAMS.get("epoch", epoch)),
                '-lr', str(_TRAIN_PARAMS.get("lr", lr)),
                '-wordNgrams', str(_TRAIN_PARAMS.get("wordNgrams", wordNgrams)),
            ]
            try:
                subprocess.run(cmd, check=True)
            except subprocess.CalledProcessError as e:
                raise RuntimeError(f'fasttext CLI failed: {e}') from e
        else:
            model = fasttext.train_supervised(
                input=str(safe_input),
                epoch=_TRAIN_PARAMS.get("epoch", epoch),
                lr=_TRAIN_PARAMS.get("lr", lr),
                wordNgrams=_TRAIN_PARAMS.get("wordNgrams", wordNgrams),
            )
            model.save_model(str(safe_prefix) + '.bin')

        temp_model_path = safe_prefix.with_suffix('.bin')
        if not temp_model_path.exists():
            raise FileNotFoundError(f'fastText训练完成但未生成模型文件：{temp_model_path}')

        final_model_path = model_out_prefix.with_suffix('.bin')
        shutil.copyfile(temp_model_path, final_model_path)
        return str(final_model_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, help='processed training file (txt)')
    parser.add_argument('--output', required=True, help='model output prefix (e.g., models/fasttext_model)')
    parser.add_argument('--epoch', type=int, default=5)
    parser.add_argument('--lr', type=float, default=0.1)
    args = parser.parse_args()
    ensure_dirs([os.path.dirname(args.output)])
    model_path = train_fasttext(args.input, args.output, epoch=args.epoch, lr=args.lr)
    print('saved model to', model_path)


