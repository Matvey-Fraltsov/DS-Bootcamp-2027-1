"""Поиск кандидатов на цену в репликах покупателя и простое правило выбора."""
from __future__ import annotations

from dataclasses import dataclass
import re

from src.data import buyer_texts


NOISE_PATTERN = re.compile(
    r"<[A-Z_]+(?:-#\d+)?>|\\u[0-9A-Fa-f]{4}"
)

UNIT_MULTIPLIERS: dict[str, float] = {
    "млн": 1_000_000.0,
    "м": 1_000_000.0,
    "тыс": 1_000.0,
    "тыщ": 1_000.0,
    "т.р": 1_000.0,
    "тч": 1_000.0,
    "тр": 1_000.0,
    "к": 1_000.0,
    "k": 1_000.0,
    "т": 1_000.0,
}

NUMBER_PATTERN = (
    r"(?:"
    r"\d{1,3}(?:[ \u00a0\u202f.]\d{3})+(?:[.,]\d+)?"
    r"|"
    r"\d+(?:[.,]\d+)?"
    r")"
)

# Денежные обозначения.
UNIT_PATTERN = (
    r"(?:млн|тыс\.?|тыщ|т\.р\.?|тч|тр|к|k|т)"
)

CURRENCY_PATTERN = (
    r"(?:₽|руб(?:лей|ля|ль)?|р\.?)"
)

CANDIDATE_PATTERN = re.compile(
    r"(?<!\w)"
    r"(?P<num>" + NUMBER_PATTERN + r")"
    r"(?P<suffix>"
    r"(?:[ \t\u00a0\u202f]*"
    r"(?:" + UNIT_PATTERN + r")"
    r"(?:[ \t]*(?:" + CURRENCY_PATTERN + r"))?"
    r"|"
    r"[ \t\u00a0\u202f]*(?:" + CURRENCY_PATTERN + r")"
    r")?"
    r")"
    r"(?!\w)",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class Candidate:
    text: str
    value: float
    msg_idx: int
    start: int
    end: int


def mask_noise_same_len(text: str) -> str:
    """Заменяет токены анонимизации и \\uXXXX пробелами той же длины."""
    return NOISE_PATTERN.sub(
        lambda m: " " * (m.end() - m.start()),
        text,
    )


def _parse_number(raw_num: str) -> float | None:
    """Преобразует числовую часть цены в число."""

    cleaned = raw_num.replace("\u00a0", " ").replace("\u202f", " ").strip()

    # Разделители тысяч: 12 500, 12.500, 1 700 000.
    if re.fullmatch(r"\d{1,3}(?:[ .]\d{3})+", cleaned):
        return float(re.sub(r"[ .]", "", cleaned))

    # Десятичная дробь: 12,5 или 12.5.
    if re.fullmatch(r"\d+[.,]\d+", cleaned):
        return float(cleaned.replace(",", "."))

    # Целое число любой длины.
    if cleaned.isdigit():
        return float(cleaned)

    return None


def _parse_multiplier(suffix: str) -> float:
    """Определяет денежный множитель."""

    s = suffix.strip().lower()

    if not s:
        return 1.0

    # Убираем пробелы перед обозначением множителя.
    for token, multiplier in UNIT_MULTIPLIERS.items():
        pattern = (
            r"^" + re.escape(token)
            + r"(?=$|[\s₽])"
        )

        if re.search(pattern, s):
            return multiplier

    return 1.0


def extract_candidates_from_messages(
    messages: list[dict],
) -> list[Candidate]:
    """Ищет кандидатов на цену только в репликах покупателя."""

    buyer_msgs = buyer_texts(messages)
    candidates: list[Candidate] = []

    for msg_idx, text in enumerate(buyer_msgs):
        masked = mask_noise_same_len(text)

        for match in CANDIDATE_PATTERN.finditer(masked):
            start, end = match.span()

            raw_text = text[start:end].strip(" \t\r\n?")

            if not raw_text:
                continue

            num_val = _parse_number(match.group("num"))

            if num_val is None:
                continue

            multiplier = _parse_multiplier(
                match.group("suffix") or ""
            )

            candidates.append(
                Candidate(
                    text=raw_text,
                    value=num_val * multiplier,
                    msg_idx=msg_idx,
                    start=start,
                    end=end,
                )
            )

    return candidates


def predict_max_rule(messages: list[dict]) -> str:
    """Бейзлайн: максимальная числовая цена покупателя или NONE."""

    candidates = extract_candidates_from_messages(messages)

    if not candidates:
        return "NONE"

    best = max(
        candidates,
        key=lambda c: (c.value, c.msg_idx, c.end),
    )

    return best.text
