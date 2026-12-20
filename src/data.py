"""Загрузка и разбор диалогов."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

# корень репозитория / datasets
DATA_DIR = Path(__file__).resolve().parents[1] / "datasets"


def load_split(name: str, data_dir: Path | str = DATA_DIR) -> pd.DataFrame:
    """Читает {name}.csv (train / val / test) и разбирает payload.
    
    dtype=str             -> chat_id остаётся строкой ("007", а не 7)
    keep_default_na=False -> pandas не превращает строки вроде "NA" в пропуски
    Новая колонка `messages` -- список словарей {"side": bool, "text": str}.
    """
    path = Path(data_dir) / f"{name}.csv"
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    df["messages"] = df["payload"].apply(json.loads)
    return df


def buyer_texts(messages: list[dict]) -> list[str]:
    """Реплики покупателя (side == False)."""
    return [m["text"] for m in messages if m["side"] is False]


def seller_texts(messages: list[dict]) -> list[str]:
    """Реплики продавца (side == True)."""
    return [m["text"] for m in messages if m["side"] is True]