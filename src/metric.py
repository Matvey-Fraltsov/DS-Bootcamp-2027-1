"""Метрика соревнования: макро-F1 по точному совпадению цены по вертикалям."""
from __future__ import annotations

from collections.abc import Iterable

VERTICALS: tuple[str, ...] = ("Goods", "Transport", "Realty", "Services")
NONE_TOKEN = "NONE"


def _normalize_target(value: object) -> str:
    if value is None:
        return NONE_TOKEN
    text = str(value)
    return NONE_TOKEN if text == "" else text


def compute_vertical_f1(
    y_true: Iterable[str],
    y_pred: Iterable[str],
) -> dict[str, float | int]:
    """Считает P, T, C и F1 для одной вертикали."""
    true_list = [_normalize_target(v) for v in y_true]
    pred_list = [_normalize_target(v) for v in y_pred]

    if len(true_list) != len(pred_list):
        raise ValueError(f"Длины не совпадают: {len(true_list)} != {len(pred_list)}")

    t_count = 0
    p_count = 0
    c_count = 0

    for truth, pred in zip(true_list, pred_list):
        truth_has_price = truth != NONE_TOKEN
        pred_has_price = pred != NONE_TOKEN

        if truth_has_price:
            t_count += 1
        if pred_has_price:
            p_count += 1
        if truth_has_price and pred_has_price and truth == pred:
            c_count += 1

    denom = p_count + t_count
    f1 = (2.0 * c_count / denom) if denom > 0 else 0.0
    return {"f1": f1, "P": p_count, "T": t_count, "C": c_count}


def evaluate_predictions(
    verticals: Iterable[str],
    y_true: Iterable[str],
    y_pred: Iterable[str],
    expected_verticals: Iterable[str] = VERTICALS,
) -> dict[str, object]:
    """Возвращает macro_f1 и детализацию по вертикалям."""
    buckets: dict[str, tuple[list[str], list[str]]] = {
        v: ([], []) for v in expected_verticals
    }

    for v, truth, pred in zip(verticals, y_true, y_pred):
        if v not in buckets:
            buckets[v] = ([], [])
        buckets[v][0].append(truth)
        buckets[v][1].append(pred)

    per_vertical: dict[str, dict[str, float | int]] = {}
    for v, (t_vals, p_vals) in buckets.items():
        per_vertical[v] = compute_vertical_f1(t_vals, p_vals)

    scores = [float(per_vertical[v]["f1"]) for v in expected_verticals]
    macro_f1 = sum(scores) / len(scores) if scores else 0.0

    return {
        "macro_f1": macro_f1,
        "per_vertical": per_vertical,
    }