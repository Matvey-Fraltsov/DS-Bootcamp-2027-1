"""Генерация итогового файла сабмита submissions/answer.csv."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.data import load_split
from src.metric import VERTICALS
from src.ranker import PriceRanker


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate submissions/answer.csv")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("submissions/answer.csv"),
        help="Путь к выходному CSV",
    )
    parser.add_argument(
        "--tune-on-val",
        action="store_true",
        help="Подобрать пороги по вертикалям на val (если не заданы через --thresholds)",
    )
    parser.add_argument(
        "--thresholds",
        type=str,
        default=None,
        help='JSON-строка порогов по вертикалям, напр. \'{"Goods":0.525,"Transport":0.575,"Realty":0.6,"Services":0.325}\'',
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    train_df = load_split("train")
    test_df = load_split("test")

    ranker = PriceRanker.fit(train_df, df_val=None)

    if args.thresholds:
        parsed = json.loads(args.thresholds)
        ranker.thresholds = {v: float(parsed.get(v, 0.5)) for v in VERTICALS}
    elif args.tune_on_val:
        val_df = load_split("val")
        ranker.thresholds = ranker.tune_thresholds(val_df)

    preds = ranker.predict_dataframe(test_df)

    chat_ids = test_df["chat_id"].astype(str).tolist()
    cleaned_preds = [
        p.strip() if isinstance(p, str) and p.strip() else "NONE"
        for p in preds
    ]

    out_df = pd.DataFrame({
        "chat_id": chat_ids,
        "target_price": cleaned_preds,
    })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output, index=False, encoding="utf-8")

    print(f"Saved: {args.output} ({len(out_df)} rows)")
    print("Thresholds:", {k: round(v, 4) for k, v in ranker.thresholds.items()})
    print(f"NONE share: {(out_df['target_price'] == 'NONE').mean():.4f}")


if __name__ == "__main__":
    main()