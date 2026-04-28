from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd


def write_outputs(
    dataframe: pd.DataFrame,
    log_payload: Dict[str, Any],
    missioncode: str,
    project_root: Path,
) -> Tuple[Path, Path]:
    processed_path = project_root / "data" / "processed" / f"lightgbm_{missioncode}.csv"
    log_path = project_root / "logs" / f"lightgbm_{missioncode}.txt"

    processed_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    dataframe.to_csv(processed_path, index=False, encoding="utf-8-sig", na_rep="")
    log_path.write_text(json.dumps(log_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return processed_path, log_path

