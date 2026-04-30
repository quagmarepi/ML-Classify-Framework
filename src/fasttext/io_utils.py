"""I/O utilities for fasttext module.
Provides Excel reading, directory preparation and simple file writing helpers.
"""
import os
import pandas as pd


def ensure_dirs(paths):
    for p in paths:
        if not p:
            continue
        os.makedirs(p, exist_ok=True)


def read_excel(path, sheet_name=0, dtype=None):
    """Read an excel file into a DataFrame."""
    return pd.read_excel(path, sheet_name=sheet_name, dtype=dtype)


def write_lines(path, lines):
    """Write list of strings to a text file, one per line."""
    with open(path, 'w', encoding='utf-8') as f:
        for line in lines:
            f.write(line.rstrip() + '\n')


def save_df_csv(path, df):
    df.to_csv(path, index=False, encoding='utf-8-sig')

