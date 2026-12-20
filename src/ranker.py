"""Ранжирование кандидатов на цену и подбор порогов NONE по вертикалям."""
from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.candidates import Candidate, extract_candidates_from_messages, mask_noise_same_len
from src.data import buyer_texts
from src.metric import VERTICALS, evaluate_predictions

PRICE_WORDS = re.compile(r"\b(за|до|от|бюджет|торг|скидк\w*|дам|готов|потолок|цена)\b", re.I)
TRAP_WORDS = re.compile(r"\b(год\w*|г\.|км|пробег\w*|м2|кв\.?|этаж\w*|комнат\w*|тел\w*|номер\w*)\b", re.I)
CURRENCY_RE = re.compile(r"(₽|руб\w*|р\.?|млн|тыс\w*|тыщ|т\.р\.?|к|k)\b", re.I)



def candidate_features(
    messages: list[dict],
    vertical: str,
    cand: Candidate,
    total_cands: int,
    max_value: float,
    value_rank: float,
) -> list[float]:
    buyer_msgs = buyer_texts(messages)
    n_msgs = max(1, len(buyer_msgs))
    text = buyer_msgs[cand.msg_idx] if cand.msg_idx < len(buyer_msgs) else ""
    masked = mask_noise_same_len(text)

    left = masked[max(0, cand.start - 35):cand.start]
    right = masked[cand.end:min(len(masked), cand.end + 35)]
    ctx = f"{left} {right}"

    val = max(0.0, float(cand.value))
    v_idx = VERTICALS.index(vertical) if vertical in VERTICALS else 0
    v_onehot = [1.0 if i == v_idx else 0.0 for i in range(len(VERTICALS))]

    return [
        float(np.log1p(val)),
        float(val > 0),
        float(len(cand.text)),
        float(cand.msg_idx),
        float(cand.msg_idx / n_msgs),
        float(cand.start),
        float(total_cands),

        # Новые признаки
        float(val == max_value),
        float(value_rank),

        float(bool(CURRENCY_RE.search(cand.text + " " + right[:12]))),
        float(bool(PRICE_WORDS.search(ctx))),
        float(bool(TRAP_WORDS.search(ctx))),
        *v_onehot,
    ]



@dataclass
class PriceRanker:
    model: object
    thresholds: dict[str, float]

    @classmethod
    def fit(cls, df_train, df_val=None) -> "PriceRanker":
        X, y = [], []
        for _, row in df_train.iterrows():
            msgs = row["messages"]
            vert = row["vertical"]
            target = row["target"]
            cands = extract_candidates_from_messages(msgs)
            if not cands:
                continue
            has_pos = target != "NONE" and any(c.text == target for c in cands)

            max_value = max(c.value for c in cands)

            for c in cands:
                label = 1 if (has_pos and c.text == target) else 0

                value_rank = (
                    sum(other.value > c.value for other in cands)
                    / max(1, len(cands) - 1)
                )

                X.append(
                    candidate_features(
                        msgs,
                        vert,
                        c,
                        len(cands),
                        max_value,
                        value_rank,
                    )
                )
                y.append(label)


        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
        clf.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=int))

        thresholds = {v: 0.5 for v in VERTICALS}
        ranker = cls(model=clf, thresholds=thresholds)
        if df_val is not None:
            ranker.thresholds = ranker.tune_thresholds(df_val)
        return ranker

    def score_candidates(
        self,
        messages: list[dict],
        vertical: str,
        cands: list[Candidate],
    ) -> np.ndarray:
        if not cands:
            return np.array([], dtype=float)

        max_value = max(c.value for c in cands)

        X = np.asarray([
            candidate_features(
                messages,
                vertical,
                c,
                len(cands),
                max_value,
                sum(other.value > c.value for other in cands)
                / max(1, len(cands) - 1),
            )
            for c in cands
        ], dtype=float)

        return self.model.predict_proba(X)[:, 1]


    def predict_one(self, messages: list[dict], vertical: str) -> str:
        cands = extract_candidates_from_messages(messages)
        if not cands:
            return "NONE"
        probs = self.score_candidates(messages, vertical, cands)
        best_idx = int(np.argmax(probs))
        tau = self.thresholds.get(vertical, 0.5)
        if probs[best_idx] < tau:
            return "NONE"
        return cands[best_idx].text

    def predict_dataframe(self, df) -> list[str]:
        return [self.predict_one(row["messages"], row["vertical"]) for _, row in df.iterrows()]

    def tune_thresholds(self, df_val) -> dict[str, float]:
        # Предварительно считаем кандидатов и вероятности один раз
        cached = []
        for _, row in df_val.iterrows():
            cands = extract_candidates_from_messages(row["messages"])
            probs = self.score_candidates(row["messages"], row["vertical"], cands)
            best = max(zip(probs, cands), key=lambda x: x[0]) if cands else (0.0, None)
            cached.append((row["vertical"], row["target"], best[0], best[1].text if best[1] else "NONE"))

        grid = np.linspace(0.15, 0.85, 29)
        best_tau = {v: 0.5 for v in VERTICALS}

        for v in VERTICALS:
            best_f1 = -1.0
            for t in grid:
                verts, y_true, y_pred = [], [], []
                for rv, rt, p_max, p_text in cached:
                    if rv != v:
                        continue
                    verts.append(rv)
                    y_true.append(rt)
                    y_pred.append(p_text if p_max >= t else "NONE")
                res = evaluate_predictions(verts, y_true, y_pred, expected_verticals=(v,))
                f1 = res["per_vertical"][v]["f1"]
                if f1 > best_f1:
                    best_f1 = f1
                    best_tau[v] = float(t)
        return best_tau